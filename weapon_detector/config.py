"""Centralized, typed configuration for the weapon detection pipeline.

All of the legacy scripts hard-coded model paths, thresholds and Windows-only
absolute paths directly in the code. This module replaces that with a single
dataclass that can be populated from a YAML file, environment variables or
CLI flags, with sane cross-platform defaults.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

# Loads a local .env file (if present) into os.environ for convenience during
# local development. On Cursor Cloud Agents / most PaaS deployments, secrets
# are already injected as real environment variables, so this is a no-op
# there. Never put real secrets in `.env` when it might get committed -
# `.env` is gitignored for exactly this reason.
try:
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    pass


@dataclass
class AppConfig:
    # --- Model ---
    weights_path: str = str(REPO_ROOT / "models" / "yolov3_training_2000.weights")
    config_path: str = str(REPO_ROOT / "yolov3_testing.cfg")
    classes: List[str] = field(default_factory=lambda: ["Weapon"])
    input_size: int = 416
    confidence_threshold: float = 0.5
    nms_threshold: float = 0.4
    use_cuda: bool = True  # Automatically falls back to CPU if unavailable.

    # --- General-purpose object detector (person/vehicle/...) ---
    # Powers the zone-based use cases below (illegal parking, restricted-area
    # intrusion/loitering, overcrowding, custom). Separate model from the
    # weapon detector above; only loaded if at least one zone is configured.
    # Get it with `python download_weights.py --object-detector`.
    object_weights_path: str = str(REPO_ROOT / "models" / "yolov3-tiny.weights")
    object_config_path: str = str(REPO_ROOT / "models" / "yolov3-tiny.cfg")
    object_classes_path: str = str(REPO_ROOT / "models" / "coco.names")
    object_classes: List[str] = field(default_factory=list)  # non-empty overrides object_classes_path
    object_input_size: int = 416
    object_confidence_threshold: float = 0.5
    object_nms_threshold: float = 0.4

    # --- Zone-based incident use cases ---
    # Each zone: {name, use_case, polygon: [[x,y], ...] (normalized 0-1),
    # classes: [...], mode: "dwell"|"count", dwell_seconds, count_threshold}.
    # See weapon_detector.incidents and cameras.yaml.example. Used directly
    # in single-camera mode; per-camera zones (under `cameras:`) take
    # precedence when `cameras` is non-empty.
    zones: List[Dict[str, Any]] = field(default_factory=list)

    # --- Video source ---
    source: str = "0"  # "0" for default webcam, path/URL otherwise.
    resize_width: int = 640
    process_every_n_frames: int = 1  # >1 skips frames for extra throughput.
    queue_size: int = 4

    # --- Alerting ---
    enable_sound_alert: bool = True
    sound_path: str = str(REPO_ROOT / "assets" / "Police.mp3")
    alert_cooldown_seconds: float = 8.0
    save_snapshots: bool = True
    snapshot_dir: str = str(REPO_ROOT / "data" / "snapshots")
    log_path: str = str(REPO_ROOT / "data" / "logs" / "detections.csv")
    consecutive_frames_to_confirm: int = 2  # Reduces false-positive flicker.

    # --- CCTV event clip recording (video evidence, not just a snapshot) ---
    record_clips: bool = False
    clip_dir: str = str(REPO_ROOT / "data" / "clips")
    clip_pre_seconds: float = 3.0
    clip_post_seconds: float = 5.0

    # --- Notifications ---
    # Only non-secret settings live here (this file is committed to git).
    # Credentials (SMTP_USERNAME/PASSWORD, TWILIO_*, etc.) are read straight
    # from the environment by weapon_detector.notifications - see .env.example.
    enable_email_alert: bool = False
    email_to: List[str] = field(default_factory=list)
    enable_sms_alert: bool = False
    sms_to: List[str] = field(default_factory=list)
    enable_alarm_trigger: bool = False
    alarm_webhook_url: str = ""
    alarm_mqtt_topic: str = ""
    ai_incident_summary: bool = True  # Uses an LLM if configured, else a template.

    # --- Multi-camera ("smart camera") support ---
    # Each entry: {name, source, location, enabled}. When empty, the single
    # `source` field above is used as the only camera.
    cameras: List[Dict[str, Any]] = field(default_factory=list)

    # --- Display ---
    show_fps: bool = True
    window_name: str = "Real-Time Weapon Detection"

    def camera_list(self) -> List[Dict[str, Any]]:
        """Return the configured cameras, defaulting to the single `source`."""
        if self.cameras:
            return [
                {
                    "name": cam.get("name", f"Camera {i + 1}"),
                    "source": cam["source"],
                    "location": cam.get("location", ""),
                    "enabled": cam.get("enabled", True),
                    "zones": cam.get("zones", []),
                }
                for i, cam in enumerate(self.cameras)
            ]
        return [
            {
                "name": "Camera 1",
                "source": self.source,
                "location": "",
                "enabled": True,
                "zones": self.zones,
            }
        ]

    def resolved(self) -> "AppConfig":
        """Return a copy with all paths made absolute/expanded.

        Relative paths (as used throughout the default `config.yaml`) are
        resolved against the repository root rather than the process's
        current working directory, so the app behaves the same regardless of
        where it's launched from.
        """
        data = asdict(self)
        for key in (
            "weights_path",
            "config_path",
            "sound_path",
            "snapshot_dir",
            "log_path",
            "clip_dir",
            "object_weights_path",
            "object_config_path",
            "object_classes_path",
        ):
            expanded = Path(os.path.expanduser(data[key]))
            data[key] = str(expanded if expanded.is_absolute() else (REPO_ROOT / expanded).resolve())
        return AppConfig(**data)


DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"


def load_config(path: Optional[str] = None, overrides: Optional[dict] = None) -> AppConfig:
    """Load configuration from a YAML file, then apply CLI/programmatic overrides.

    If ``path`` is not given, ``config.yaml`` at the repo root is used when it
    exists; otherwise built-in defaults apply so the app still works out of
    the box with zero configuration.
    """
    resolved_path = Path(path) if path else DEFAULT_CONFIG_PATH
    data: dict = {}
    if resolved_path.exists():
        with open(resolved_path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}

    if overrides:
        data.update({k: v for k, v in overrides.items() if v is not None})

    return AppConfig(**data).resolved()
