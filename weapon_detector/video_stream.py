"""Threaded video capture for low-latency, real-time processing.

Every legacy script called ``cap.read()`` synchronously in the same loop that
also ran YOLO inference and rendered the UI. On a live camera/RTSP source
this causes frames to queue up inside OpenCV's internal buffer, so by the
time a frame is displayed it can be seconds old ("real-time" in name only).

``VideoStream`` grabs frames on a dedicated background thread and always
exposes the *most recent* frame, so inference/display always work on fresh
data and slow inference no longer stalls frame acquisition.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Optional, Tuple, Union

import cv2

logger = logging.getLogger(__name__)


def _coerce_source(source: Union[str, int]):
    """Webcam indices arrive as strings (CLI/YAML); files/URLs stay strings."""
    if isinstance(source, int):
        return source
    if isinstance(source, str) and source.isdigit():
        return int(source)
    return source


class VideoStream:
    """Background-threaded ``cv2.VideoCapture`` reader.

    Usage::

        with VideoStream(source=0) as stream:
            for frame in stream:
                ...
    """

    def __init__(
        self,
        source: Union[str, int] = 0,
        queue_size: int = 4,
        reconnect: bool = True,
        reconnect_delay: float = 2.0,
    ) -> None:
        self.source = _coerce_source(source)
        self.reconnect = reconnect
        self.reconnect_delay = reconnect_delay
        self._queue: "queue.Queue" = queue.Queue(maxsize=max(1, queue_size))
        self._cap: Optional[cv2.VideoCapture] = None
        self._stopped = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.fps: float = 0.0
        self.frame_size: Tuple[int, int] = (0, 0)

    def start(self) -> "VideoStream":
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise IOError(f"Unable to open video source: {self.source!r}")

        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 0.0
        self.frame_size = (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

        self._stopped.clear()
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()
        return self

    def _update(self) -> None:
        while not self._stopped.is_set():
            if self._cap is None or not self._cap.isOpened():
                if not self.reconnect:
                    break
                time.sleep(self.reconnect_delay)
                self._cap = cv2.VideoCapture(self.source)
                continue

            ok, frame = self._cap.read()
            if not ok:
                is_file = isinstance(self.source, str)
                if is_file:
                    # End of a video file: signal completion, don't spin.
                    self._queue.put(None)
                    break
                if self.reconnect:
                    logger.warning("Lost connection to %s, retrying...", self.source)
                    self._cap.release()
                    self._cap = None
                    time.sleep(self.reconnect_delay)
                    continue
                break

            if self._queue.full():
                try:
                    self._queue.get_nowait()  # Drop the stale frame, keep it fresh.
                except queue.Empty:
                    pass
            self._queue.put(frame)

    def read(self, timeout: float = 5.0):
        """Return the next frame, or ``None`` once the source is exhausted."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def is_active(self) -> bool:
        return not self._stopped.is_set()

    def stop(self) -> None:
        self._stopped.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "VideoStream":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def __iter__(self):
        while self.is_active():
            frame = self.read()
            if frame is None:
                break
            yield frame
