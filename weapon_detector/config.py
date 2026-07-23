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
from typing import List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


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

    # --- Display ---
    show_fps: bool = True
    window_name: str = "Real-Time Weapon Detection"

    def resolved(self) -> "AppConfig":
        """Return a copy with all paths made absolute/expanded."""
        data = asdict(self)
        for key in (
            "weights_path",
            "config_path",
            "sound_path",
            "snapshot_dir",
            "log_path",
        ):
            data[key] = str(Path(os.path.expanduser(data[key])).resolve())
        return AppConfig(**data)


def load_config(path: Optional[str] = None, overrides: Optional[dict] = None) -> AppConfig:
    """Load configuration from a YAML file, then apply CLI/programmatic overrides.

    Falls back to built-in defaults when no file is provided so the app works
    out of the box with zero configuration.
    """
    data: dict = {}
    if path and Path(path).exists():
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}

    if overrides:
        data.update({k: v for k, v in overrides.items() if v is not None})

    return AppConfig(**data).resolved()
