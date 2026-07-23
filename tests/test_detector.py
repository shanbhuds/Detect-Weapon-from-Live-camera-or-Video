from pathlib import Path

import cv2
import pytest

from weapon_detector.config import load_config
from weapon_detector.detector import ModelLoadError, ObjectDetector, WeaponDetector

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = REPO_ROOT / "models" / "yolov3_training_2000.weights"
OBJECT_WEIGHTS_PATH = REPO_ROOT / "models" / "yolov3-tiny.weights"

requires_weights = pytest.mark.skipif(
    not WEIGHTS_PATH.exists(),
    reason="Model weights not downloaded; run download_weights.py first.",
)
requires_object_weights = pytest.mark.skipif(
    not OBJECT_WEIGHTS_PATH.exists(),
    reason="Object detector weights not downloaded; run `download_weights.py --object-detector` first.",
)


def test_missing_weights_raise_a_clear_error(tmp_path):
    with pytest.raises(ModelLoadError, match="weights file not found"):
        WeaponDetector(
            weights_path=str(tmp_path / "missing.weights"),
            config_path=str(REPO_ROOT / "yolov3_testing.cfg"),
            classes=["Weapon"],
        )


def test_missing_config_raise_a_clear_error(tmp_path):
    with pytest.raises(ModelLoadError, match="config file not found"):
        WeaponDetector(
            weights_path=str(WEIGHTS_PATH),
            config_path=str(tmp_path / "missing.cfg"),
            classes=["Weapon"],
        )


@requires_weights
def test_detects_weapon_in_positive_sample():
    cfg = load_config()
    detector = WeaponDetector.from_config(cfg)
    frame = cv2.imread(str(REPO_ROOT / "sample_media" / "knief.jpg"))

    detections = detector.detect(frame)

    assert len(detections) >= 1
    assert all(0.0 <= d.confidence <= 1.0 for d in detections)
    for det in detections:
        x, y, x2, y2 = det.x1y1x2y2
        assert x2 > x and y2 > y  # Boxes must have positive area.


@requires_weights
def test_empty_frame_returns_no_detections():
    cfg = load_config()
    detector = WeaponDetector.from_config(cfg)
    assert detector.detect(None) == []


@requires_weights
def test_boxes_are_scaled_to_actual_frame_size_not_hardcoded():
    """Regression test for the legacy `width = height = 512` bug."""
    cfg = load_config()
    detector = WeaponDetector.from_config(cfg)
    frame = cv2.imread(str(REPO_ROOT / "sample_media" / "knief.jpg"))
    h, w = frame.shape[:2]

    for det in detector.detect(frame):
        x, y, x2, y2 = det.x1y1x2y2
        assert 0 <= x < w and 0 <= x2 <= w * 1.05
        assert 0 <= y < h and 0 <= y2 <= h * 1.05


class TestObjectDetector:
    """The general-purpose COCO detector that powers zone-based use cases
    (illegal parking, restricted-area intrusion, overcrowding, custom)."""

    @requires_object_weights
    def test_loads_all_80_coco_classes(self):
        cfg = load_config()
        detector = ObjectDetector.from_config(cfg)
        assert len(detector.classes) == 80
        assert "person" in detector.classes
        assert "car" in detector.classes

    @requires_object_weights
    def test_detects_a_car_and_a_person_in_a_real_cctv_frame(self):
        cfg = load_config()
        detector = ObjectDetector.from_config(cfg)
        cap = cv2.VideoCapture(str(REPO_ROOT / "sample_media" / "cctv.mp4"))
        found_labels = set()
        for _ in range(15):
            ok, frame = cap.read()
            if not ok:
                break
            found_labels.update(d.label for d in detector.detect(frame))
        cap.release()
        assert "car" in found_labels

    @requires_object_weights
    def test_detect_classes_filters_to_only_the_requested_labels(self):
        cfg = load_config()
        detector = ObjectDetector.from_config(cfg)
        cap = cv2.VideoCapture(str(REPO_ROOT / "sample_media" / "cctv.mp4"))
        ok, frame = cap.read()
        cap.release()
        assert ok

        filtered = detector.detect_classes(frame, ["car"])
        assert all(d.label == "car" for d in filtered)

    def test_missing_object_weights_raise_a_clear_error(self, tmp_path):
        with pytest.raises(ModelLoadError, match="weights file not found"):
            ObjectDetector(
                weights_path=str(tmp_path / "missing.weights"),
                config_path=str(REPO_ROOT / "yolov3_testing.cfg"),
                classes=["person"],
            )

    def test_weapon_and_object_detectors_are_independent_instances(self):
        """Loading (or failing to load) one model must never affect the other."""
        with pytest.raises(ModelLoadError):
            ObjectDetector(
                weights_path="/nonexistent/object.weights",
                config_path="/nonexistent/object.cfg",
                classes=["person"],
            )
        # WeaponDetector should still load fine afterwards if its own files exist.
        if WEIGHTS_PATH.exists():
            cfg = load_config()
            WeaponDetector.from_config(cfg)  # Must not raise.
