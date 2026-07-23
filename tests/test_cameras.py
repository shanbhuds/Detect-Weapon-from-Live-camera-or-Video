import time
from pathlib import Path

import numpy as np
import pytest

from weapon_detector.alerts import AlertManager
from weapon_detector.cameras import (
    CameraConfig,
    CameraWorker,
    MultiCameraManager,
    build_rtsp_url,
    check_camera_connection,
)
from weapon_detector.config import load_config
from weapon_detector.detector import ObjectDetector, WeaponDetector

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_VIDEO = REPO_ROOT / "sample_media" / "pistol.mp4"
SAMPLE_VIDEO_2 = REPO_ROOT / "sample_media" / "ak47.mp4"
SAMPLE_CCTV_VIDEO = REPO_ROOT / "sample_media" / "cctv.mp4"  # has cars, bicycles, and a person
WEIGHTS_PATH = REPO_ROOT / "models" / "yolov3_training_2000.weights"
OBJECT_WEIGHTS_PATH = REPO_ROOT / "models" / "yolov3-tiny.weights"
requires_sample = pytest.mark.skipif(not SAMPLE_VIDEO.exists(), reason="Sample video not present.")
requires_weights = pytest.mark.skipif(not WEIGHTS_PATH.exists(), reason="Model weights not downloaded.")
requires_object_model = pytest.mark.skipif(
    not (OBJECT_WEIGHTS_PATH.exists() and SAMPLE_CCTV_VIDEO.exists()),
    reason="Object detector weights or CCTV sample video not downloaded.",
)


class StubDetector:
    """A zero-cost stand-in for WeaponDetector so camera-worker tests don't
    need the real (~246MB) model weights."""

    def detect(self, frame):
        return []

    def color_for(self, label):
        return (0, 255, 0)


@pytest.fixture
def alerts(tmp_path):
    return AlertManager(
        sound_path=None,
        enable_sound=False,
        cooldown_seconds=1.0,
        save_snapshots=False,
        snapshot_dir=str(tmp_path / "snapshots"),
        log_path=str(tmp_path / "logs" / "detections.csv"),
    )


def test_build_rtsp_url_without_credentials():
    url = build_rtsp_url("192.168.1.50", path="/stream1")
    assert url == "rtsp://192.168.1.50:554/stream1"


def test_build_rtsp_url_escapes_special_characters_in_credentials():
    url = build_rtsp_url("192.168.1.50", username="admin", password="p@ss:w/ord!", port=8554, path="ch1")
    assert url.startswith("rtsp://admin:")
    assert "192.168.1.50:8554/ch1" in url
    assert "p@ss:w/ord!" not in url  # Must be percent-encoded, not embedded raw.


@requires_sample
def test_camera_worker_connects_and_updates_state(alerts):
    camera = CameraConfig(name="Test Cam", source=str(SAMPLE_VIDEO))
    worker = CameraWorker(camera, StubDetector(), alerts, resize_width=320)
    worker.start()
    try:
        for _ in range(50):
            if worker.state.last_frame is not None:
                break
            time.sleep(0.1)
        assert worker.state.last_frame is not None
        assert isinstance(worker.state.last_frame, np.ndarray)
    finally:
        worker.stop()


class DetectorThatAlwaysFindsAWeapon:
    """Forces every frame to be a detection, so alert/clip-recording logic
    in CameraWorker gets exercised deterministically."""

    def detect(self, frame):
        from weapon_detector.detector import Detection

        return [Detection(label="Weapon", confidence=0.99, box=(1, 1, 10, 10))]

    def color_for(self, label):
        return (0, 0, 255)


@requires_sample
def test_camera_worker_records_a_clip_on_confirmed_alert(tmp_path, alerts):
    camera = CameraConfig(name="Recorded Cam", source=str(SAMPLE_VIDEO))
    worker = CameraWorker(
        camera,
        DetectorThatAlwaysFindsAWeapon(),
        alerts,
        resize_width=320,
        consecutive_frames_to_confirm=1,
        record_clips=True,
        clip_dir=str(tmp_path / "clips"),
        clip_pre_seconds=0.5,
        clip_post_seconds=0.5,
    )
    worker.start()
    try:
        for _ in range(50):
            if worker.state.last_clip_path is not None:
                break
            time.sleep(0.1)
        assert worker.state.last_clip_path is not None
        assert Path(worker.state.last_clip_path).exists()
    finally:
        worker.stop()


def test_camera_worker_reports_error_for_invalid_source(alerts):
    camera = CameraConfig(name="Broken Cam", source="definitely_not_a_real_file.mp4")
    worker = CameraWorker(camera, StubDetector(), alerts)
    worker.start()
    try:
        time.sleep(0.5)
        assert worker.state.connected is False
        assert worker.state.error is not None
    finally:
        worker.stop()


@requires_sample
def test_multi_camera_manager_builds_a_grid(alerts):
    cameras = [
        CameraConfig(name="Cam A", source=str(SAMPLE_VIDEO)),
        CameraConfig(name="Cam B", source=str(SAMPLE_VIDEO)),
    ]
    manager = MultiCameraManager(cameras, StubDetector(), alerts, resize_width=320)
    manager.start()
    try:
        for _ in range(50):
            if all(s.last_frame is not None for s in manager.states().values()):
                break
            time.sleep(0.1)
        grid = manager.build_grid(tile_width=160)
        assert grid is not None
        assert grid.ndim == 3
    finally:
        manager.stop()


@requires_sample
@requires_weights
def test_shared_detector_is_thread_safe_across_camera_workers(alerts):
    """Regression test: cv2.dnn.Net.forward() is not thread-safe. Sharing one
    WeaponDetector across multiple camera workers (the whole point of
    MultiCameraManager - one loaded model, many cameras) used to corrupt
    detections and crash cv2.rectangle() with garbage box coordinates when
    two cameras ran inference concurrently without a lock."""
    cfg = load_config()
    detector = WeaponDetector.from_config(cfg)
    cameras = [
        CameraConfig(name="Cam A", source=str(SAMPLE_VIDEO)),
        CameraConfig(name="Cam B", source=str(SAMPLE_VIDEO_2)),
    ]
    manager = MultiCameraManager(cameras, detector, alerts, resize_width=320)
    manager.start()
    try:
        time.sleep(6.0)  # Let both workers run inference concurrently for a while.
        for name, worker in manager.workers.items():
            assert worker._thread.is_alive(), f"{name}'s worker thread died (see stderr for a traceback)"
    finally:
        manager.stop()


@requires_sample
def test_camera_connection_succeeds_for_a_valid_source():
    result = check_camera_connection(str(SAMPLE_VIDEO), timeout=5.0)
    assert result.ok is True
    assert result.width > 0 and result.height > 0
    assert result.preview_frame is not None


def test_camera_connection_fails_fast_for_a_missing_file():
    result = check_camera_connection("this_file_definitely_does_not_exist.mp4", timeout=5.0)
    assert result.ok is False
    assert result.error


@requires_object_model
def test_camera_worker_raises_a_zone_incident_using_the_real_object_detector(alerts):
    """End-to-end: a restricted-area zone covering the whole frame should
    fire once a person has been continuously detected for `dwell_seconds`,
    using the real general-purpose object detector (no weapon involved)."""
    cfg = load_config()
    object_detector = ObjectDetector.from_config(cfg)

    camera = CameraConfig(
        name="Lobby Cam",
        source=str(SAMPLE_CCTV_VIDEO),
        zones=[
            {
                "name": "Restricted Area",
                "use_case": "restricted_area",
                "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                "mode": "dwell",
                "dwell_seconds": 0.3,
            }
        ],
    )
    worker = CameraWorker(
        camera,
        StubDetector(),  # No real weapon model needed for this test.
        alerts,
        resize_width=480,
        object_detector=object_detector,
    )
    worker.start()
    try:
        for _ in range(100):
            if worker.state.last_incident_type is not None:
                break
            time.sleep(0.1)
        assert worker.state.last_incident_type == "Restricted Area Intrusion"
    finally:
        worker.stop()


def test_camera_worker_without_object_detector_skips_zones_gracefully(alerts):
    camera = CameraConfig(
        name="No Object Model",
        source="0",
        zones=[{"name": "Z", "use_case": "restricted_area", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}],
    )
    # No object_detector passed - should log a warning and simply not evaluate zones, never raise.
    worker = CameraWorker(camera, StubDetector(), alerts)
    assert worker.incident_engine is not None
    assert worker.object_detector is None
    worker.stop()


def test_multi_camera_manager_skips_disabled_cameras(alerts):
    cameras = [
        CameraConfig(name="Enabled Cam", source="0", enabled=True),
        CameraConfig(name="Disabled Cam", source="0", enabled=False),
    ]
    manager = MultiCameraManager(cameras, StubDetector(), alerts)
    assert list(manager.workers.keys()) == ["Enabled Cam"]
    manager.stop()
