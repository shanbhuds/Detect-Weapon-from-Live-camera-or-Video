"""Lightweight temporal confirmation to reduce single-frame false positives.

A single noisy frame triggering a full alert (siren + snapshot + log entry)
is a common complaint with naive per-frame YOLO demos. ``StreakConfirmer``
only reports a detection as "confirmed" once it has appeared in at least
``required_streak`` consecutive processed frames, and clears immediately once
a clean frame is seen.
"""

from __future__ import annotations


class StreakConfirmer:
    def __init__(self, required_streak: int = 2) -> None:
        self.required_streak = max(1, required_streak)
        self._streak = 0

    def update(self, detected: bool) -> bool:
        """Feed in whether *any* weapon was found this frame.

        Returns ``True`` once the streak requirement has just been met (i.e.
        this call is the one that "confirms" the detection), so callers can
        distinguish "still ongoing" from "just crossed the threshold" if they
        want to fire an alert exactly once per event.
        """
        if detected:
            self._streak += 1
        else:
            self._streak = 0
        return self._streak >= self.required_streak

    @property
    def streak(self) -> int:
        return self._streak

    def reset(self) -> None:
        self._streak = 0
