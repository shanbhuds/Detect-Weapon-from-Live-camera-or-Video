"""Real-time weapon detection CLI application.

Replaces ``app.py`` / ``app_without_box.py`` / ``weapon_detection.py`` and
their many timestamped variants with a single, configurable, bug-free
implementation.

Example
-------
    python -m weapon_detector.cli --source 0
    python -m weapon_detector.cli --source ak47.mp4 --confidence 0.6
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import cv2
import imutils

from .alerts import AlertManager
from .config import load_config
from .detector import ModelLoadError, ObjectDetector, WeaponDetector
from .incidents import IncidentEngine
from .overlay import FPSMeter, draw_detections, draw_hud
from .recording import ClipRecorder, estimate_fps
from .tracker import StreakConfirmer
from .video_stream import VideoStream

logger = logging.getLogger("weapon_detector.cli")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Real-time weapon detection")
    parser.add_argument("--config", default=None, help="Path to a YAML config file.")
    parser.add_argument(
        "--source",
        default=None,
        help="Webcam index (e.g. 0), video file path, or RTSP/HTTP stream URL.",
    )
    parser.add_argument("--weights", dest="weights_path", default=None)
    parser.add_argument("--cfg", dest="config_path", default=None, help="YOLO .cfg path.")
    parser.add_argument("--confidence", dest="confidence_threshold", type=float, default=None)
    parser.add_argument("--nms", dest="nms_threshold", type=float, default=None)
    parser.add_argument("--resize-width", dest="resize_width", type=int, default=None)
    parser.add_argument("--no-sound", dest="enable_sound_alert", action="store_false", default=None)
    parser.add_argument("--no-snapshots", dest="save_snapshots", action="store_false", default=None)
    parser.add_argument("--record-clips", dest="record_clips", action="store_true", default=None)
    parser.add_argument("--no-display", action="store_true", help="Run headless (no OpenCV window).")
    parser.add_argument("--cpu", dest="use_cuda", action="store_false", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    overrides = {
        "source": args.source,
        "weights_path": args.weights_path,
        "config_path": args.config_path,
        "confidence_threshold": args.confidence_threshold,
        "nms_threshold": args.nms_threshold,
        "resize_width": args.resize_width,
        "enable_sound_alert": args.enable_sound_alert,
        "save_snapshots": args.save_snapshots,
        "record_clips": args.record_clips,
        "use_cuda": args.use_cuda,
    }
    cfg = load_config(args.config, overrides)

    try:
        detector = WeaponDetector.from_config(cfg)
    except ModelLoadError as exc:
        logger.error(str(exc))
        return 1

    alerts = AlertManager.from_config(cfg)
    camera_name = cfg.camera_list()[0]["name"]
    confirmer = StreakConfirmer(cfg.consecutive_frames_to_confirm)
    fps_meter = FPSMeter()

    incident_engine = IncidentEngine.from_zone_dicts(cfg.zones) if cfg.zones else None
    object_detector = None
    if incident_engine is not None:
        try:
            object_detector = ObjectDetector.from_config(cfg)
            logger.info(
                "Zone-based use cases active: %s",
                ", ".join(sorted({z.label for z in incident_engine.zones})),
            )
        except ModelLoadError as exc:
            logger.warning(
                "Zones configured but object detector unavailable (%s); zone-based use cases "
                "will be skipped. Run `python download_weights.py --object-detector`.",
                exc,
            )
            incident_engine = None

    try:
        stream = VideoStream(source=cfg.source, queue_size=cfg.queue_size).start()
    except IOError as exc:
        logger.error(str(exc))
        return 1

    logger.info("Video source opened: %s (%sx%s @ ~%.1f FPS)", cfg.source, *stream.frame_size, stream.fps)
    logger.info("Press 'q' to quit, 's' to save a manual snapshot, 'p' to pause.")

    recorder = None
    if cfg.record_clips:
        recorder = ClipRecorder(
            output_dir=cfg.clip_dir,
            pre_seconds=cfg.clip_pre_seconds,
            post_seconds=cfg.clip_post_seconds,
        )
        recorder.set_fps_estimate(estimate_fps(stream.fps, 0, fallback=recorder.fps_estimate))

    frame_idx = 0
    paused = False
    alert_active_until = 0.0
    last_frame = None

    try:
        while True:
            if not paused:
                frame = stream.read(timeout=5.0)
                if frame is None:
                    logger.info("Video source ended.")
                    break

                frame_idx += 1
                if cfg.resize_width:
                    frame = imutils.resize(frame, width=cfg.resize_width)

                detections = []
                if frame_idx % max(1, cfg.process_every_n_frames) == 0:
                    detections = detector.detect(frame)

                draw_detections(frame, detections, detector)

                confirmed = confirmer.update(bool(detections))
                if confirmed:
                    # Snapshot/log the frame *with* boxes burned in so the
                    # saved evidence is self-explanatory.
                    alert_info = alerts.notify(frame, detections, camera_name=camera_name)
                    if alert_info:
                        alert_active_until = time.time() + 2.5
                    if recorder is not None:
                        recorder.trigger(camera_name)

                if incident_engine is not None and object_detector is not None:
                    incident_engine.draw_zones(frame)
                    if frame_idx % max(1, cfg.process_every_n_frames) == 0:
                        object_detections = object_detector.detect_classes(frame, incident_engine.watched_classes)
                        for incident in incident_engine.evaluate(object_detections, frame.shape[1], frame.shape[0]):
                            draw_detections(frame, incident.detections, object_detector)
                            alert_info = alerts.notify(
                                frame, incident.detections, camera_name=camera_name, incident_type=incident.label
                            )
                            if alert_info:
                                alert_active_until = time.time() + 2.5
                            if recorder is not None:
                                recorder.trigger(camera_name)

                draw_hud(frame, fps_meter.tick(), time.time() < alert_active_until, cfg.show_fps)

                if recorder is not None:
                    recorder.add_frame(frame)

                last_frame = frame

            if not args.no_display:
                cv2.imshow(cfg.window_name, last_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                if key == ord("p"):
                    paused = not paused
                if key == ord("s"):
                    from datetime import datetime

                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    cv2.imwrite(str(alerts.snapshot_dir / f"manual_{ts}.jpg"), last_frame)
                    logger.info("Manual snapshot saved.")
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        stream.stop()
        if recorder is not None:
            recorder.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
