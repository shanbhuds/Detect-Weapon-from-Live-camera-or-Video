import csv
import time

import numpy as np
import pytest

from weapon_detector.alerts import AlertManager
from weapon_detector.detector import Detection


@pytest.fixture
def blank_frame():
    return np.zeros((100, 100, 3), dtype=np.uint8)


@pytest.fixture
def manager(tmp_path):
    return AlertManager(
        sound_path=None,
        enable_sound=False,
        cooldown_seconds=0.2,
        save_snapshots=True,
        snapshot_dir=str(tmp_path / "snapshots"),
        log_path=str(tmp_path / "logs" / "detections.csv"),
    )


def test_no_detections_produces_no_alert(manager, blank_frame):
    assert manager.notify(blank_frame, []) is None


def test_first_detection_creates_snapshot_and_log_row(manager, blank_frame):
    detections = [Detection(label="Weapon", confidence=0.9, box=(1, 2, 3, 4))]
    result = manager.notify(blank_frame, detections)

    assert result is not None
    assert result["top_label"] == "Weapon"
    assert (manager.snapshot_dir).exists()
    saved = list(manager.snapshot_dir.glob("*.jpg"))
    assert len(saved) == 1

    with open(manager.log_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["timestamp", "camera", "label", "confidence", "box", "snapshot"]
    assert rows[1][1] == "Camera 1"
    assert rows[1][2] == "Weapon"


def test_cooldown_suppresses_rapid_repeat_alerts(manager, blank_frame):
    detections = [Detection(label="Weapon", confidence=0.9, box=(1, 2, 3, 4))]
    assert manager.notify(blank_frame, detections) is not None
    assert manager.notify(blank_frame, detections) is None  # Still within cooldown.

    time.sleep(0.25)
    assert manager.notify(blank_frame, detections) is not None  # Cooldown elapsed.
