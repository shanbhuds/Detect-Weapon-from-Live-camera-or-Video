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
    assert rows[0] == ["timestamp", "camera", "incident_type", "label", "confidence", "box", "snapshot"]
    assert rows[1][1] == "Camera 1"
    assert rows[1][2] == "Weapon Detected"
    assert rows[1][3] == "Weapon"


def test_cooldown_suppresses_rapid_repeat_alerts(manager, blank_frame):
    detections = [Detection(label="Weapon", confidence=0.9, box=(1, 2, 3, 4))]
    assert manager.notify(blank_frame, detections) is not None
    assert manager.notify(blank_frame, detections) is None  # Still within cooldown.

    time.sleep(0.25)
    assert manager.notify(blank_frame, detections) is not None  # Cooldown elapsed.


def test_different_incident_types_have_independent_cooldowns(manager, blank_frame):
    weapon_dets = [Detection(label="Weapon", confidence=0.9, box=(1, 2, 3, 4))]
    parking_dets = [Detection(label="car", confidence=0.8, box=(5, 6, 7, 8))]

    assert manager.notify(blank_frame, weapon_dets, incident_type="Weapon Detected") is not None
    # A different incident type on the same camera must NOT be suppressed by
    # the weapon alert's cooldown - a parking violation should never mask (or
    # be masked by) an unrelated weapon alert.
    assert manager.notify(blank_frame, parking_dets, incident_type="Illegal Parking") is not None
    # But a second weapon alert immediately after is still within its own cooldown.
    assert manager.notify(blank_frame, weapon_dets, incident_type="Weapon Detected") is None


def test_incident_type_appears_in_log_and_result(manager, blank_frame):
    detections = [Detection(label="car", confidence=0.8, box=(1, 2, 3, 4))]
    result = manager.notify(blank_frame, detections, camera_name="Lot 2", incident_type="Illegal Parking")

    assert result["incident_type"] == "Illegal Parking"
    with open(manager.log_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[1][2] == "Illegal Parking"
