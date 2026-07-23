from pathlib import Path

import cv2
import pytest

from weapon_detector.config import load_config
from weapon_detector.detector import ModelLoadError, WeaponDetector

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = REPO_ROOT / "models" / "yolov3_training_2000.weights"

requires_weights = pytest.mark.skipif(
    not WEIGHTS_PATH.exists(),
    reason="Model weights not downloaded; run download_weights.py first.",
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
