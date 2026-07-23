"""Alerting: non-blocking sound alarms, snapshots and a structured event log.

The legacy scripts called ``os.system(sound)`` directly inside the detection
loop. That blocks the whole video loop until the audio player process exits,
freezing the "real-time" feed for the duration of the alert, and it fires on
*every single frame* a weapon appears in (multiple alerts per second).

:class:`AlertManager` fixes both problems: audio playback runs on a
background thread, and a cooldown timer guarantees at most one alert per
``cooldown_seconds`` regardless of how many frames trigger a detection.
"""

from __future__ import annotations

import csv
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import cv2

from .ai_summary import generate_incident_summary
from .detector import Detection
from .notifications import NotificationCenter

logger = logging.getLogger(__name__)


class AlertManager:
    def __init__(
        self,
        sound_path: Optional[str] = None,
        enable_sound: bool = True,
        cooldown_seconds: float = 8.0,
        save_snapshots: bool = True,
        snapshot_dir: str = "data/snapshots",
        log_path: str = "data/logs/detections.csv",
        notifications: Optional[NotificationCenter] = None,
        ai_incident_summary: bool = True,
    ) -> None:
        self.sound_path = sound_path
        self.enable_sound = enable_sound and bool(sound_path) and Path(str(sound_path)).exists()
        self.cooldown_seconds = cooldown_seconds
        self.save_snapshots = save_snapshots
        self.snapshot_dir = Path(snapshot_dir)
        self.log_path = Path(log_path)
        self.notifications = notifications
        self.ai_incident_summary = ai_incident_summary

        # Cooldowns are tracked per (camera, incident_type) so, e.g., an
        # "Illegal Parking" alert on one camera can never suppress a
        # "Weapon Detected" alert on the same or another camera.
        self._last_alert_at: Dict[Tuple[str, str], float] = {}
        self._lock = threading.Lock()

        if self.save_snapshots:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_path.exists():
            with open(self.log_path, "w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(
                    ["timestamp", "camera", "incident_type", "label", "confidence", "box", "snapshot"]
                )

    @classmethod
    def from_config(cls, cfg, notifications: Optional[NotificationCenter] = None) -> "AlertManager":
        return cls(
            sound_path=cfg.sound_path,
            enable_sound=cfg.enable_sound_alert,
            cooldown_seconds=cfg.alert_cooldown_seconds,
            save_snapshots=cfg.save_snapshots,
            snapshot_dir=cfg.snapshot_dir,
            log_path=cfg.log_path,
            notifications=notifications if notifications is not None else NotificationCenter.from_config(cfg),
            ai_incident_summary=cfg.ai_incident_summary,
        )

    def _cooldown_elapsed(self, key: Tuple[str, str]) -> bool:
        return (time.time() - self._last_alert_at.get(key, 0.0)) >= self.cooldown_seconds

    def _play_sound_async(self) -> None:
        def _worker():
            try:
                from playsound import playsound

                playsound(self.sound_path)
            except Exception as exc:  # pragma: no cover - depends on audio HW
                logger.debug("Sound alert skipped (%s).", exc)

        threading.Thread(target=_worker, daemon=True).start()

    def notify(
        self,
        frame,
        detections: Iterable[Detection],
        camera_name: str = "Camera 1",
        incident_type: str = "Weapon Detected",
    ) -> Optional[dict]:
        """Handle a batch of detections for one frame.

        ``incident_type`` labels what kind of incident this is - "Weapon
        Detected" (the default), "Illegal Parking", "Restricted Area
        Intrusion", "Overcrowding", or any custom zone-rule label from
        :mod:`weapon_detector.incidents`. This one alerting pipeline (cooldown,
        snapshot, clip trigger, CSV log, notifications, AI summary) is shared
        by every use case; only the label and detections change.

        Saves a snapshot + log entry and fans the event out to every
        configured notification channel (email/SMS/alarm). Returns a dict
        describing the alert that was raised, or ``None`` if this
        (camera, incident_type) pair is still within its cooldown window -
        cooldowns are independent per incident type, so e.g. an ongoing
        "Illegal Parking" alert can never suppress a "Weapon Detected" one.
        """
        detections = list(detections)
        if not detections:
            return None

        cooldown_key = (camera_name, incident_type)
        with self._lock:
            if not self._cooldown_elapsed(cooldown_key):
                return None
            self._last_alert_at[cooldown_key] = time.time()

        top = max(detections, key=lambda d: d.confidence)
        timestamp = datetime.now()
        snapshot_path = ""

        if self.save_snapshots and frame is not None:
            filename = f"{timestamp.strftime('%Y%m%d_%H%M%S_%f')}_{top.label}.jpg"
            snapshot_path = str(self.snapshot_dir / filename)
            cv2.imwrite(snapshot_path, frame)

        self._append_log(timestamp, camera_name, incident_type, detections, snapshot_path)

        if self.enable_sound:
            self._play_sound_async()

        summary = generate_incident_summary(
            camera_name, detections, timestamp, use_ai=self.ai_incident_summary, incident_type=incident_type
        )
        if self.notifications is not None:
            try:
                self.notifications.notify(camera_name, summary, snapshot_path or None, incident_type=incident_type)
            except Exception as exc:  # Notifications must never break detection.
                logger.error("Failed to dispatch notifications: %s", exc)

        logger.warning(
            "ALERT [%s / %s]: %d detection(s), top=%s (%.0f%%)",
            camera_name,
            incident_type,
            len(detections),
            top.label,
            top.confidence * 100,
        )
        return {
            "timestamp": timestamp.isoformat(),
            "camera": camera_name,
            "incident_type": incident_type,
            "count": len(detections),
            "top_label": top.label,
            "top_confidence": top.confidence,
            "snapshot": snapshot_path,
            "summary": summary,
        }

    def _append_log(
        self, timestamp, camera_name: str, incident_type: str, detections, snapshot_path: str
    ) -> None:
        with open(self.log_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            for det in detections:
                writer.writerow(
                    [
                        timestamp.isoformat(),
                        camera_name,
                        incident_type,
                        det.label,
                        f"{det.confidence:.4f}",
                        det.box,
                        snapshot_path,
                    ]
                )
