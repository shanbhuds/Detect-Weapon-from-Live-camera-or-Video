"""Drawing helpers for bounding boxes, FPS counters and alert banners."""

from __future__ import annotations

import time
from datetime import datetime
from typing import Iterable

import cv2
import numpy as np

from .detector import Detection, WeaponDetector


class FPSMeter:
    """Exponential-moving-average FPS counter (smoother than raw 1/dt)."""

    def __init__(self, alpha: float = 0.9) -> None:
        self.alpha = alpha
        self._last_time = time.time()
        self.fps = 0.0

    def tick(self) -> float:
        now = time.time()
        dt = max(now - self._last_time, 1e-6)
        instant_fps = 1.0 / dt
        self.fps = self.alpha * self.fps + (1 - self.alpha) * instant_fps
        self._last_time = now
        return self.fps


def draw_detections(frame: np.ndarray, detections: Iterable[Detection], detector: WeaponDetector) -> np.ndarray:
    for det in detections:
        x, y, x2, y2 = det.x1y1x2y2
        color = detector.color_for(det.label)
        cv2.rectangle(frame, (x, y), (x2, y2), color, 2)
        label = f"{det.label} {det.confidence * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x, max(0, y - th - 10)), (x + tw + 6, y), color, -1)
        cv2.putText(
            frame, label, (x + 3, max(12, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
        )
    return frame


def draw_hud(frame: np.ndarray, fps: float, alert_active: bool, show_fps: bool = True) -> np.ndarray:
    h, w = frame.shape[:2]
    timestamp = datetime.now().strftime("%A %d %B %Y %I:%M:%S %p")
    cv2.putText(frame, timestamp, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

    if show_fps:
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    if alert_active:
        banner_h = 34
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (0, 0, 200), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        text = "!!! WEAPON DETECTED - THREAT ALERT !!!"
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.putText(
            frame, text, ((w - tw) // 2, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
        )
    return frame
