import pytest

from weapon_detector.detector import Detection
from weapon_detector.incidents import (
    DEFAULT_CLASSES_BY_USE_CASE,
    IncidentEngine,
    Zone,
    ZoneMonitor,
    humanize_use_case,
)

FULL_FRAME_POLYGON = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
CORNER_POLYGON = [(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]  # top-left quadrant only


def person(x=100, y=100, w=20, h=20, conf=0.9):
    return Detection(label="person", confidence=conf, box=(x, y, w, h))


def car(x=100, y=100, w=20, h=20, conf=0.9):
    return Detection(label="car", confidence=conf, box=(x, y, w, h))


class TestZone:
    def test_requires_at_least_three_polygon_points(self):
        with pytest.raises(ValueError):
            Zone(name="Z", polygon=[(0, 0), (1, 1)])

    def test_rejects_an_invalid_mode(self):
        with pytest.raises(ValueError):
            Zone(name="Z", polygon=FULL_FRAME_POLYGON, mode="bogus")

    def test_fills_in_default_classes_for_known_use_cases(self):
        zone = Zone(name="Z", polygon=FULL_FRAME_POLYGON, use_case="illegal_parking")
        assert zone.classes == DEFAULT_CLASSES_BY_USE_CASE["illegal_parking"]

    def test_explicit_classes_override_the_default(self):
        zone = Zone(name="Z", polygon=FULL_FRAME_POLYGON, use_case="illegal_parking", classes=["bicycle"])
        assert zone.classes == ["bicycle"]

    def test_label_is_humanized(self):
        zone = Zone(name="Z", polygon=FULL_FRAME_POLYGON, use_case="overcrowding")
        assert zone.label == "Overcrowding"

    def test_from_dict_round_trips(self):
        zone = Zone.from_dict(
            {"name": "Z", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]], "use_case": "custom", "classes": ["dog"]}
        )
        assert zone.polygon == [(0, 0), (1, 0), (1, 1), (0, 1)]
        assert zone.classes == ["dog"]


class TestHumanizeUseCase:
    def test_known_use_cases_get_a_friendly_label(self):
        assert humanize_use_case("illegal_parking") == "Illegal Parking"

    def test_unknown_use_case_is_title_cased(self):
        assert humanize_use_case("abandoned_object") == "Abandoned Object"


class TestZoneMonitorDwellMode:
    def test_does_not_trigger_before_the_dwell_threshold(self):
        zone = Zone(name="Z", polygon=FULL_FRAME_POLYGON, classes=["person"], mode="dwell", dwell_seconds=10.0)
        monitor = ZoneMonitor(zone)
        t0 = 1000.0
        assert monitor.evaluate([person()], 1000, 1000, now=t0) is None
        assert monitor.evaluate([person()], 1000, 1000, now=t0 + 5.0) is None

    def test_triggers_exactly_once_when_the_threshold_is_crossed(self):
        zone = Zone(name="Z", polygon=FULL_FRAME_POLYGON, classes=["person"], mode="dwell", dwell_seconds=10.0)
        monitor = ZoneMonitor(zone)
        t0 = 1000.0
        assert monitor.evaluate([person()], 1000, 1000, now=t0) is None
        result = monitor.evaluate([person()], 1000, 1000, now=t0 + 10.0)
        assert result is not None and len(result) == 1
        # Still present past the threshold - must not re-trigger every frame.
        assert monitor.evaluate([person()], 1000, 1000, now=t0 + 11.0) is None

    def test_rearms_after_the_zone_clears_and_can_trigger_again(self):
        zone = Zone(name="Z", polygon=FULL_FRAME_POLYGON, classes=["person"], mode="dwell", dwell_seconds=5.0)
        monitor = ZoneMonitor(zone)
        t0 = 1000.0
        monitor.evaluate([person()], 1000, 1000, now=t0)
        assert monitor.evaluate([person()], 1000, 1000, now=t0 + 5.0) is not None

        # Person leaves - timer resets.
        assert monitor.evaluate([], 1000, 1000, now=t0 + 6.0) is None

        # Person comes back - needs a fresh 5s dwell before triggering again.
        monitor.evaluate([person()], 1000, 1000, now=t0 + 7.0)
        assert monitor.evaluate([person()], 1000, 1000, now=t0 + 11.0) is None
        assert monitor.evaluate([person()], 1000, 1000, now=t0 + 12.0) is not None

    def test_ignores_detections_of_unwatched_classes(self):
        zone = Zone(name="Z", polygon=FULL_FRAME_POLYGON, classes=["car"], mode="dwell", dwell_seconds=1.0)
        monitor = ZoneMonitor(zone)
        t0 = 1000.0
        assert monitor.evaluate([person()], 1000, 1000, now=t0) is None
        assert monitor.evaluate([person()], 1000, 1000, now=t0 + 5.0) is None  # Still no car.

    def test_ignores_detections_outside_the_polygon(self):
        zone = Zone(name="Z", polygon=CORNER_POLYGON, classes=["person"], mode="dwell", dwell_seconds=1.0)
        monitor = ZoneMonitor(zone)
        outside = person(x=800, y=800, w=10, h=10)  # center far outside the top-left quadrant
        t0 = 1000.0
        assert monitor.evaluate([outside], 1000, 1000, now=t0) is None
        assert monitor.evaluate([outside], 1000, 1000, now=t0 + 5.0) is None

    def test_disabled_zone_never_triggers(self):
        zone = Zone(name="Z", polygon=FULL_FRAME_POLYGON, classes=["person"], mode="dwell", dwell_seconds=0.0, enabled=False)
        monitor = ZoneMonitor(zone)
        assert monitor.evaluate([person()], 1000, 1000, now=1000.0) is None

    def test_reset_clears_state(self):
        zone = Zone(name="Z", polygon=FULL_FRAME_POLYGON, classes=["person"], mode="dwell", dwell_seconds=5.0)
        monitor = ZoneMonitor(zone)
        monitor.evaluate([person()], 1000, 1000, now=1000.0)
        monitor.reset()
        assert monitor._present_since is None
        assert monitor._armed is True


class TestZoneMonitorCountMode:
    def test_triggers_once_the_count_threshold_is_met(self):
        zone = Zone(name="Z", polygon=FULL_FRAME_POLYGON, classes=["person"], mode="count", count_threshold=3)
        monitor = ZoneMonitor(zone)
        two_people = [person(x=10), person(x=200)]
        three_people = [person(x=10), person(x=200), person(x=400)]

        assert monitor.evaluate(two_people, 1000, 1000) is None
        result = monitor.evaluate(three_people, 1000, 1000)
        assert result is not None and len(result) == 3

    def test_does_not_re_trigger_every_frame_while_still_over_threshold(self):
        zone = Zone(name="Z", polygon=FULL_FRAME_POLYGON, classes=["person"], mode="count", count_threshold=2)
        monitor = ZoneMonitor(zone)
        crowd = [person(x=10), person(x=200)]
        assert monitor.evaluate(crowd, 1000, 1000) is not None
        assert monitor.evaluate(crowd, 1000, 1000) is None

    def test_rearms_once_the_count_drops_back_below_threshold(self):
        zone = Zone(name="Z", polygon=FULL_FRAME_POLYGON, classes=["person"], mode="count", count_threshold=2)
        monitor = ZoneMonitor(zone)
        crowd = [person(x=10), person(x=200)]
        assert monitor.evaluate(crowd, 1000, 1000) is not None
        assert monitor.evaluate([person(x=10)], 1000, 1000) is None  # Drops below threshold.
        assert monitor.evaluate(crowd, 1000, 1000) is not None  # Crosses again - re-triggers.


class TestIncidentEngine:
    def test_from_zone_dicts_and_evaluate_end_to_end(self):
        engine = IncidentEngine.from_zone_dicts(
            [
                {
                    "name": "No-Parking",
                    "use_case": "illegal_parking",
                    "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
                    "mode": "dwell",
                    "dwell_seconds": 0.0,
                }
            ]
        )
        incidents = engine.evaluate([car()], 1000, 1000)
        assert len(incidents) == 1
        assert incidents[0].use_case == "illegal_parking"
        assert incidents[0].label == "Illegal Parking"
        assert incidents[0].zone_name == "No-Parking"

    def test_watched_classes_is_the_union_across_all_zones(self):
        engine = IncidentEngine.from_zone_dicts(
            [
                {"name": "A", "use_case": "illegal_parking", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]},
                {"name": "B", "use_case": "restricted_area", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]},
            ]
        )
        assert engine.watched_classes == sorted(set(DEFAULT_CLASSES_BY_USE_CASE["illegal_parking"]) | {"person"})

    def test_is_empty_when_no_zones_configured(self):
        assert IncidentEngine.from_zone_dicts([]).is_empty is True
        assert IncidentEngine.from_zone_dicts([{"name": "A", "use_case": "restricted_area", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}]).is_empty is False

    def test_draw_zones_does_not_raise_and_returns_a_frame(self):
        import numpy as np

        engine = IncidentEngine.from_zone_dicts(
            [{"name": "A", "use_case": "restricted_area", "polygon": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]}]
        )
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        result = engine.draw_zones(frame)
        assert result.shape == frame.shape
