"""Smart-camera integration: run detection over one or many IP/RTSP/USB
cameras concurrently, sharing a single loaded model.

"Smart camera" here covers anything that exposes a network video stream —
ONVIF-compliant NVR/DVR channels, generic RTSP IP cameras (Hikvision, Dahua,
Reolink, TP-Link, Wyze-via-RTSP-firmware, ...), USB webcams, or an existing
video file for testing. Each camera gets its own background thread doing
capture + detection + alerting, so a slow or disconnected camera never blocks
the others.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional
from urllib.parse import quote

import cv2
import imutils
import numpy as np

from .alerts import AlertManager
from .detector import Detection, ObjectDetector, WeaponDetector
from .incidents import IncidentEngine
from .overlay import FPSMeter, draw_detections, draw_hud
from .recording import ClipRecorder, estimate_fps
from .tracker import StreakConfirmer
from .video_stream import VideoStream

logger = logging.getLogger(__name__)


@dataclass
class ConnectionTestResult:
    ok: bool
    width: int = 0
    height: int = 0
    fps: float = 0.0
    error: Optional[str] = None
    preview_frame: Optional[np.ndarray] = None


def check_camera_connection(source: str, timeout: float = 6.0) -> ConnectionTestResult:
    """Try to open a camera/CCTV source and grab one frame, with a hard timeout.

    ``cv2.VideoCapture.open()`` can hang for a long time (well past any
    sane UI timeout) against an unreachable RTSP host, so the actual
    connect-and-read happens on a background thread that we simply stop
    waiting on if it doesn't finish in time - handy for a "Test connection"
    button when wiring up a new CCTV camera.
    """
    result_holder: Dict[str, ConnectionTestResult] = {}

    def _worker():
        cap = None
        try:
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                result_holder["result"] = ConnectionTestResult(ok=False, error="Could not open source.")
                return
            ok, frame = cap.read()
            if not ok or frame is None:
                result_holder["result"] = ConnectionTestResult(ok=False, error="Opened, but no frame could be read.")
                return
            h, w = frame.shape[:2]
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            result_holder["result"] = ConnectionTestResult(ok=True, width=w, height=h, fps=fps, preview_frame=frame)
        except Exception as exc:  # Broad: many possible backend/codec/network failures.
            result_holder["result"] = ConnectionTestResult(ok=False, error=str(exc))
        finally:
            if cap is not None:
                cap.release()

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join(timeout=timeout)

    if "result" in result_holder:
        return result_holder["result"]
    return ConnectionTestResult(ok=False, error=f"Timed out after {timeout:.0f}s - check the address/credentials/network.")


def build_rtsp_url(
    host: str,
    username: str = "",
    password: str = "",
    port: int = 554,
    path: str = "/stream1",
) -> str:
    """Build an RTSP URL for a typical IP camera, escaping credentials safely.

    Example: ``build_rtsp_url("192.168.1.50", "admin", "S3cr3t!", path="/h264/ch1/main/av_stream")``
    """
    auth = ""
    if username:
        auth = f"{quote(username, safe='')}:{quote(password, safe='')}@"
    if not path.startswith("/"):
        path = f"/{path}"
    return f"rtsp://{auth}{host}:{port}{path}"


@dataclass
class CameraConfig:
    name: str
    source: str
    location: str = ""
    enabled: bool = True
    zones: List[dict] = field(default_factory=list)


@dataclass
class CameraState:
    """Latest snapshot of a camera worker's status, safe to read from any thread."""

    name: str
    connected: bool = False
    fps: float = 0.0
    last_frame: Optional[np.ndarray] = None
    last_detections: List[Detection] = field(default_factory=list)
    last_alert_at: Optional[str] = None
    last_clip_path: Optional[str] = None
    last_incident_type: Optional[str] = None
    use_cases: List[str] = field(default_factory=list)
    error: Optional[str] = None


FrameCallback = Callable[[str, np.ndarray, List[Detection]], None]


class CameraWorker:
    """Runs capture + detection + alerting for a single camera on its own thread."""

    def __init__(
        self,
        camera: CameraConfig,
        detector: WeaponDetector,
        alerts: AlertManager,
        resize_width: int = 640,
        process_every_n_frames: int = 1,
        consecutive_frames_to_confirm: int = 2,
        queue_size: int = 4,
        on_frame: Optional[FrameCallback] = None,
        record_clips: bool = False,
        clip_dir: str = "data/clips",
        clip_pre_seconds: float = 3.0,
        clip_post_seconds: float = 5.0,
        object_detector: Optional[ObjectDetector] = None,
    ) -> None:
        self.camera = camera
        self.detector = detector
        self.alerts = alerts
        self.resize_width = resize_width
        self.process_every_n_frames = max(1, process_every_n_frames)
        self.on_frame = on_frame

        self.confirmer = StreakConfirmer(consecutive_frames_to_confirm)
        self.fps_meter = FPSMeter()
        self.state = CameraState(name=camera.name)

        self.recorder: Optional[ClipRecorder] = (
            ClipRecorder(output_dir=clip_dir, pre_seconds=clip_pre_seconds, post_seconds=clip_post_seconds)
            if record_clips
            else None
        )

        self.incident_engine = IncidentEngine.from_zone_dicts(camera.zones) if camera.zones else None
        self.object_detector = object_detector
        if self.incident_engine and not self.incident_engine.is_empty and self.object_detector is None:
            logger.warning(
                "Camera '%s' has zones configured but no object_detector was provided; "
                "zone-based use cases (illegal parking, restricted area, overcrowding, ...) "
                "will be skipped for this camera.",
                camera.name,
            )
        self.state.use_cases = [z.use_case for z in (self.incident_engine.zones if self.incident_engine else [])]

        self._queue_size = queue_size
        self._stream: Optional[VideoStream] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "CameraWorker":
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"camera:{self.camera.name}")
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        if self._stream is not None:
            self._stream.stop()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self.recorder is not None:
            self.recorder.close()

    def _run(self) -> None:
        frame_idx = 0
        alert_active_until = 0.0

        while not self._stop_event.is_set():
            try:
                self._stream = VideoStream(source=self.camera.source, queue_size=self._queue_size).start()
                self.state.connected = True
                self.state.error = None
                logger.info("Camera '%s' connected (%s).", self.camera.name, self.camera.source)
                if self.recorder is not None:
                    self.recorder.set_fps_estimate(estimate_fps(self._stream.fps, 0, fallback=self.recorder.fps_estimate))
            except IOError as exc:
                self.state.connected = False
                self.state.error = str(exc)
                logger.warning("Camera '%s' unavailable (%s); retrying in 5s.", self.camera.name, exc)
                time.sleep(5.0)
                continue

            while not self._stop_event.is_set():
                frame = self._stream.read(timeout=5.0)
                if frame is None:
                    self.state.connected = False
                    break  # File ended, or the stream died - reconnect from the top.

                frame_idx += 1
                if self.resize_width:
                    frame = imutils.resize(frame, width=self.resize_width)

                detections: List[Detection] = []
                if frame_idx % self.process_every_n_frames == 0:
                    detections = self.detector.detect(frame)

                draw_detections(frame, detections, self.detector)

                confirmed = self.confirmer.update(bool(detections))
                if confirmed:
                    alert_info = self.alerts.notify(frame, detections, camera_name=self.camera.name)
                    if alert_info:
                        alert_active_until = time.time() + 2.5
                        self.state.last_alert_at = alert_info["timestamp"]
                        self.state.last_incident_type = alert_info["incident_type"]
                    if self.recorder is not None:
                        clip_path = self.recorder.trigger(self.camera.name)
                        if clip_path:
                            self.state.last_clip_path = clip_path

                if self.incident_engine is not None and self.object_detector is not None:
                    self.incident_engine.draw_zones(frame)
                    if frame_idx % self.process_every_n_frames == 0:
                        object_detections = self.object_detector.detect_classes(
                            frame, self.incident_engine.watched_classes
                        )
                        for incident in self.incident_engine.evaluate(
                            object_detections, frame.shape[1], frame.shape[0]
                        ):
                            draw_detections(frame, incident.detections, self.object_detector)
                            alert_info = self.alerts.notify(
                                frame,
                                incident.detections,
                                camera_name=self.camera.name,
                                incident_type=incident.label,
                            )
                            if alert_info:
                                alert_active_until = time.time() + 2.5
                                self.state.last_alert_at = alert_info["timestamp"]
                                self.state.last_incident_type = alert_info["incident_type"]
                            if self.recorder is not None:
                                clip_path = self.recorder.trigger(self.camera.name)
                                if clip_path:
                                    self.state.last_clip_path = clip_path

                draw_hud(frame, self.fps_meter.tick(), time.time() < alert_active_until, show_fps=True)

                if self.recorder is not None:
                    self.recorder.add_frame(frame)

                self.state.fps = self.fps_meter.fps
                self.state.last_frame = frame
                self.state.last_detections = detections

                if self.on_frame:
                    try:
                        self.on_frame(self.camera.name, frame, detections)
                    except Exception:  # A UI callback must never kill the worker.
                        logger.exception("on_frame callback failed for camera '%s'", self.camera.name)

            self._stream.stop()
            if not self._stop_event.is_set():
                time.sleep(2.0)  # Brief pause before attempting to reconnect.


class MultiCameraManager:
    """Owns and supervises one :class:`CameraWorker` per configured camera."""

    def __init__(
        self,
        cameras: List[CameraConfig],
        detector: WeaponDetector,
        alerts: AlertManager,
        object_detector: Optional[ObjectDetector] = None,
        **worker_kwargs,
    ) -> None:
        self.detector = detector
        self.alerts = alerts
        self.object_detector = object_detector
        self.workers: Dict[str, CameraWorker] = {
            cam.name: CameraWorker(cam, detector, alerts, object_detector=object_detector, **worker_kwargs)
            for cam in cameras
            if cam.enabled
        }

    @classmethod
    def from_config(cls, cfg, detector: Optional[WeaponDetector] = None, alerts: Optional[AlertManager] = None) -> "MultiCameraManager":
        detector = detector or WeaponDetector.from_config(cfg)
        alerts = alerts or AlertManager.from_config(cfg)
        cameras = [CameraConfig(**cam) for cam in cfg.camera_list()]

        object_detector = None
        if any(cam.zones for cam in cameras):
            try:
                object_detector = ObjectDetector.from_config(cfg)
            except Exception as exc:
                logger.warning(
                    "Zones are configured but the object detector could not be loaded (%s). "
                    "Run `python download_weights.py --object-detector`. Zone-based use cases "
                    "will be skipped.",
                    exc,
                )

        return cls(
            cameras,
            detector,
            alerts,
            object_detector=object_detector,
            resize_width=cfg.resize_width,
            process_every_n_frames=cfg.process_every_n_frames,
            consecutive_frames_to_confirm=cfg.consecutive_frames_to_confirm,
            queue_size=cfg.queue_size,
            record_clips=cfg.record_clips,
            clip_dir=cfg.clip_dir,
            clip_pre_seconds=cfg.clip_pre_seconds,
            clip_post_seconds=cfg.clip_post_seconds,
        )

    def start(self) -> "MultiCameraManager":
        for worker in self.workers.values():
            worker.start()
        return self

    def stop(self) -> None:
        for worker in self.workers.values():
            worker.stop()

    def states(self) -> Dict[str, CameraState]:
        return {name: worker.state for name, worker in self.workers.items()}

    def build_grid(self, tile_width: int = 480) -> Optional[np.ndarray]:
        """Compose every camera's latest frame into a single grid image."""
        frames = []
        for name, worker in self.workers.items():
            frame = worker.state.last_frame
            if frame is None:
                frame = np.zeros((int(tile_width * 9 / 16), tile_width, 3), dtype=np.uint8)
                cv2.putText(
                    frame,
                    f"{name}: connecting...",
                    (10, frame.shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )
            else:
                frame = imutils.resize(frame, width=tile_width)
            frames.append(frame)

        if not frames:
            return None

        cols = int(np.ceil(np.sqrt(len(frames))))
        rows = int(np.ceil(len(frames) / cols))
        tile_h = max(f.shape[0] for f in frames)
        tile_w = max(f.shape[1] for f in frames)

        canvas = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
        for idx, frame in enumerate(frames):
            r, c = divmod(idx, cols)
            h, w = frame.shape[:2]
            canvas[r * tile_h : r * tile_h + h, c * tile_w : c * tile_w + w] = frame
        return canvas
