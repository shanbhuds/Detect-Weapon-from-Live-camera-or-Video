"""Zone-based incident rules: illegal parking, restricted-area intrusion /
loitering, overcrowding, and any custom "object class + area" rule.

Weapon detection (see :mod:`weapon_detector.detector`) looks at the *whole*
frame and fires on presence alone. Many other real CCTV use cases are
naturally expressed differently: "a vehicle parked in this area for too
long", "a person present in this restricted area", "too many people in this
area at once". Those all reduce to the same two primitives:

* **dwell** - an object of the watched class(es) is continuously present
  inside a polygon for at least ``dwell_seconds`` (illegal parking,
  loitering/restricted-area intrusion, abandoned-object-style rules).
* **count** - at least ``count_threshold`` objects of the watched class(es)
  are present inside a polygon at once (overcrowding, queue-length rules).

This module implements exactly those two primitives against detections from
a general-purpose :class:`weapon_detector.detector.ObjectDetector` (COCO
classes: person, car, truck, bus, motorbike, bicycle, ...), so adding a new
"use case" is just adding a zone with the right class list and mode - no new
model or code required. True fine-grained behavior recognition (e.g.
distinguishing a fight from a handshake) needs a specialized action model;
that's a natural extension point (add another detector + rule type here)
rather than something a generic object detector can do on its own.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .detector import Detection

Point = Tuple[float, float]

USE_CASE_LABELS: Dict[str, str] = {
    "illegal_parking": "Illegal Parking",
    "restricted_area": "Restricted Area Intrusion",
    "overcrowding": "Overcrowding",
    "loitering": "Loitering",
    "custom": "Zone Rule Violation",
}

DEFAULT_CLASSES_BY_USE_CASE: Dict[str, List[str]] = {
    "illegal_parking": ["car", "truck", "bus", "motorbike"],
    "restricted_area": ["person"],
    "loitering": ["person"],
    "overcrowding": ["person"],
}

DEFAULT_DWELL_SECONDS_BY_USE_CASE: Dict[str, float] = {
    "illegal_parking": 15.0,
    "restricted_area": 3.0,
    "loitering": 20.0,
}


def humanize_use_case(use_case: str) -> str:
    return USE_CASE_LABELS.get(use_case, use_case.replace("_", " ").title())


@dataclass
class Zone:
    name: str
    polygon: List[Point]  # >= 3 points, normalized to [0, 1] so it's resolution-independent
    use_case: str = "custom"
    classes: List[str] = field(default_factory=list)
    mode: str = "dwell"  # "dwell" or "count"
    dwell_seconds: float = 10.0
    count_threshold: int = 5
    enabled: bool = True

    def __post_init__(self) -> None:
        if len(self.polygon) < 3:
            raise ValueError(f"Zone '{self.name}' needs at least 3 polygon points, got {len(self.polygon)}.")
        if not self.classes:
            self.classes = list(DEFAULT_CLASSES_BY_USE_CASE.get(self.use_case, []))
        if self.mode not in ("dwell", "count"):
            raise ValueError(f"Zone '{self.name}': mode must be 'dwell' or 'count', got {self.mode!r}.")

    @property
    def label(self) -> str:
        return humanize_use_case(self.use_case)

    def pixel_polygon(self, frame_width: int, frame_height: int) -> np.ndarray:
        return np.array(
            [[x * frame_width, y * frame_height] for x, y in self.polygon], dtype=np.int32
        )

    @classmethod
    def from_dict(cls, data: dict) -> "Zone":
        data = dict(data)
        data["polygon"] = [tuple(p) for p in data["polygon"]]
        return cls(**data)


@dataclass
class Incident:
    zone_name: str
    use_case: str
    label: str
    detections: List[Detection]


class ZoneMonitor:
    """Tracks one zone's dwell-timer/count state across frames."""

    def __init__(self, zone: Zone) -> None:
        self.zone = zone
        self._present_since: Optional[float] = None
        self._armed = True  # False right after triggering, until the zone clears.

    def _detections_inside(self, detections: Sequence[Detection], frame_w: int, frame_h: int) -> List[Detection]:
        classes = set(self.zone.classes) if self.zone.classes else None
        polygon = self.zone.pixel_polygon(frame_w, frame_h)
        inside = []
        for det in detections:
            if classes is not None and det.label not in classes:
                continue
            cx, cy = det.center
            if cv2.pointPolygonTest(polygon, (float(cx), float(cy)), False) >= 0:
                inside.append(det)
        return inside

    def evaluate(
        self, detections: Sequence[Detection], frame_w: int, frame_h: int, now: Optional[float] = None
    ) -> Optional[List[Detection]]:
        """Feed in this frame's detections. Returns the offending detections
        exactly once per continuous violation (re-arms once the zone clears)."""
        if not self.zone.enabled:
            return None
        now = now if now is not None else time.time()
        inside = self._detections_inside(detections, frame_w, frame_h)

        if self.zone.mode == "count":
            violating = len(inside) >= self.zone.count_threshold
            if violating and self._armed:
                self._armed = False
                return inside
            if not violating:
                self._armed = True
            return None

        # dwell mode
        if inside:
            if self._present_since is None:
                self._present_since = now
            elapsed = now - self._present_since
            if elapsed >= self.zone.dwell_seconds and self._armed:
                self._armed = False
                return inside
            return None
        else:
            self._present_since = None
            self._armed = True
            return None

    def reset(self) -> None:
        self._present_since = None
        self._armed = True


class IncidentEngine:
    """Evaluates every configured zone for one camera against one frame's detections."""

    def __init__(self, zones: List[Zone]) -> None:
        self.zones = zones
        self.monitors = [ZoneMonitor(z) for z in zones]

    @classmethod
    def from_zone_dicts(cls, zone_dicts: List[dict]) -> "IncidentEngine":
        zones = [Zone.from_dict(z) for z in zone_dicts]
        return cls(zones)

    @property
    def is_empty(self) -> bool:
        return not self.monitors

    @property
    def watched_classes(self) -> List[str]:
        """Union of every zone's target classes - what to ask the object detector for."""
        classes: set = set()
        for zone in self.zones:
            classes.update(zone.classes)
        return sorted(classes)

    def evaluate(self, detections: Sequence[Detection], frame_w: int, frame_h: int) -> List[Incident]:
        now = time.time()
        incidents: List[Incident] = []
        for monitor in self.monitors:
            triggered = monitor.evaluate(detections, frame_w, frame_h, now=now)
            if triggered:
                incidents.append(
                    Incident(
                        zone_name=monitor.zone.name,
                        use_case=monitor.zone.use_case,
                        label=monitor.zone.label,
                        detections=triggered,
                    )
                )
        return incidents

    def draw_zones(self, frame: np.ndarray) -> np.ndarray:
        """Overlay every zone's polygon + name/use-case for live monitoring."""
        h, w = frame.shape[:2]
        for zone in self.zones:
            if not zone.enabled:
                continue
            pts = zone.pixel_polygon(w, h)
            color = (0, 200, 255) if zone.use_case == "illegal_parking" else (255, 140, 0)
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
            cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
            label_pos = tuple(pts[0])
            cv2.putText(frame, f"{zone.name}", label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return frame
