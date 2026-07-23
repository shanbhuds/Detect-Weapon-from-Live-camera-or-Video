"""Pre/post-event video clip recording — CCTV-style evidence, not just a
single JPEG snapshot.

:class:`AlertManager` already saves a single-frame snapshot per alert. For
CCTV integration that's often not enough to review an incident: security
teams usually want a short clip showing what happened *before* the weapon
became visible (approach, gesture) and *after* (confirmation, response).

:class:`ClipRecorder` keeps a small rolling buffer of the last few seconds of
frames in memory per camera; when a detection is confirmed it writes that
buffer plus a few more seconds of live frames out to an .mp4 file. It's
designed to be fed one frame at a time from a capture loop (see
``weapon_detector.cameras.CameraWorker``) and never blocks that loop for more
than a single ``VideoWriter.write()`` call.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ClipRecorder:
    output_dir: str
    pre_seconds: float = 3.0
    post_seconds: float = 5.0
    fps_estimate: float = 15.0
    fourcc: str = "mp4v"

    def __post_init__(self) -> None:
        self._buffer: deque = deque(maxlen=max(1, int(self.pre_seconds * self.fps_estimate)))
        self._writer: Optional[cv2.VideoWriter] = None
        self._post_frames_remaining = 0
        self._active_path: Optional[str] = None
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

    @property
    def is_recording(self) -> bool:
        return self._writer is not None

    def set_fps_estimate(self, fps: float) -> None:
        """Refine the assumed FPS (e.g. once the real stream FPS is known),
        resizing the pre-roll buffer to still hold ``pre_seconds`` of frames."""
        if fps <= 0 or abs(fps - self.fps_estimate) < 0.5:
            return
        self.fps_estimate = fps
        new_maxlen = max(1, int(self.pre_seconds * fps))
        self._buffer = deque(self._buffer, maxlen=new_maxlen)

    def add_frame(self, frame: np.ndarray) -> None:
        """Feed the latest frame in. Call this on every processed frame."""
        self._buffer.append(frame.copy())
        if self._writer is not None:
            self._writer.write(frame)
            self._post_frames_remaining -= 1
            if self._post_frames_remaining <= 0:
                self._finalize()

    def trigger(self, camera_name: str) -> Optional[str]:
        """Start (or extend) a clip covering the buffered pre-roll + upcoming frames.

        Returns the output path once recording *starts* (not once it's
        finished - the clip keeps growing as more frames arrive via
        :meth:`add_frame`). Returns ``None`` if a clip is already being
        recorded (the post-event window is simply extended instead of
        starting a second overlapping file).
        """
        self._post_frames_remaining = max(
            self._post_frames_remaining, int(self.post_seconds * self.fps_estimate)
        )
        if self._writer is not None:
            return None  # Already recording; just extended the tail above.

        if not self._buffer:
            return None

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_name = "".join(c if c.isalnum() else "_" for c in camera_name)
        path = str(Path(self.output_dir) / f"{safe_name}_{timestamp}.mp4")

        h, w = self._buffer[-1].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*self.fourcc)
        writer = cv2.VideoWriter(path, fourcc, self.fps_estimate, (w, h))
        if not writer.isOpened():
            logger.error("Could not open video writer for clip at %s", path)
            return None

        for buffered_frame in self._buffer:
            writer.write(buffered_frame)

        self._writer = writer
        self._active_path = path
        logger.info("Recording event clip for '%s' -> %s", camera_name, path)
        return path

    def _finalize(self) -> None:
        if self._writer is not None:
            self._writer.release()
            logger.info("Finished event clip: %s", self._active_path)
        self._writer = None
        self._active_path = None
        self._post_frames_remaining = 0

    def close(self) -> None:
        """Flush and release any in-progress recording (call on shutdown)."""
        if self._writer is not None:
            self._finalize()


def estimate_fps(stream_fps: float, measured_fps: float, fallback: float = 15.0) -> float:
    """Pick the most trustworthy FPS figure for sizing the clip buffer/writer.

    Camera-reported FPS (`stream_fps`) is often wrong or 0 for RTSP sources;
    the live, measured processing FPS is usually more representative of what
    actually gets written, but can be noisy in the first second. Falls back
    to a sane default when both are unusable.
    """
    for candidate in (measured_fps, stream_fps):
        if candidate and 1.0 <= candidate <= 60.0:
            return candidate
    return fallback
