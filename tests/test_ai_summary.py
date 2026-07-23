import pytest

from weapon_detector.ai_summary import generate_incident_summary, severity_for
from weapon_detector.detector import Detection


@pytest.fixture(autouse=True)
def no_llm_keys(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def test_severity_levels():
    assert severity_for(0.95) == "CRITICAL"
    assert severity_for(0.7) == "HIGH"
    assert severity_for(0.3) == "MODERATE"


def test_empty_detections_produce_empty_summary():
    assert generate_incident_summary("Camera 1", []) == ""


def test_template_summary_mentions_camera_and_confidence():
    detections = [Detection(label="Weapon", confidence=0.91, box=(1, 2, 3, 4))]
    summary = generate_incident_summary("Front Entrance", detections, use_ai=False)
    assert "Front Entrance" in summary
    assert "Weapon" in summary
    assert "91%" in summary
    assert "CRITICAL" in summary


def test_falls_back_to_template_without_any_llm_configured():
    detections = [Detection(label="Weapon", confidence=0.7, box=(1, 2, 3, 4))]
    summary = generate_incident_summary("Camera 2", detections, use_ai=True)
    assert "Camera 2" in summary
    assert "HIGH" in summary


def test_multiple_detections_are_pluralized():
    detections = [
        Detection(label="Weapon", confidence=0.5, box=(1, 2, 3, 4)),
        Detection(label="Weapon", confidence=0.7, box=(5, 6, 7, 8)),
    ]
    summary = generate_incident_summary("Camera 3", detections, use_ai=False)
    assert "2 weapons detected" in summary
