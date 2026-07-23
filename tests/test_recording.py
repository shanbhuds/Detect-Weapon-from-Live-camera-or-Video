import cv2
import numpy as np
import pytest

from weapon_detector.recording import ClipRecorder, estimate_fps


def make_frame(value: int = 0, size=(64, 96)) -> np.ndarray:
    h, w = size
    return np.full((h, w, 3), value, dtype=np.uint8)


class TestEstimateFps:
    def test_prefers_measured_fps_when_sane(self):
        assert estimate_fps(stream_fps=30.0, measured_fps=24.5) == 24.5

    def test_falls_back_to_stream_fps_when_measured_is_unusable(self):
        assert estimate_fps(stream_fps=25.0, measured_fps=0.0) == 25.0

    def test_falls_back_to_default_when_both_unusable(self):
        assert estimate_fps(stream_fps=0.0, measured_fps=0.0, fallback=12.0) == 12.0

    def test_rejects_absurd_values(self):
        assert estimate_fps(stream_fps=9999.0, measured_fps=0.0, fallback=15.0) == 15.0


class TestClipRecorder:
    def test_trigger_without_any_buffered_frames_returns_none(self, tmp_path):
        recorder = ClipRecorder(output_dir=str(tmp_path), pre_seconds=1, post_seconds=1, fps_estimate=10)
        assert recorder.trigger("Camera 1") is None

    def test_full_record_cycle_produces_a_playable_clip(self, tmp_path):
        recorder = ClipRecorder(output_dir=str(tmp_path), pre_seconds=0.5, post_seconds=0.5, fps_estimate=10)

        # Pre-roll: a few frames before any detection.
        for i in range(5):
            recorder.add_frame(make_frame(i))

        path = recorder.trigger("Front Door")
        assert path is not None
        assert recorder.is_recording

        # Post-roll: keep feeding frames until the recorder finalizes itself.
        for i in range(20):
            recorder.add_frame(make_frame(100 + i))
            if not recorder.is_recording:
                break

        assert not recorder.is_recording

        cap = cv2.VideoCapture(path)
        assert cap.isOpened()
        frame_count = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            frame_count += 1
        cap.release()
        assert frame_count > 0

    def test_trigger_while_already_recording_extends_instead_of_starting_new_file(self, tmp_path):
        recorder = ClipRecorder(output_dir=str(tmp_path), pre_seconds=0.5, post_seconds=2.0, fps_estimate=10)
        recorder.add_frame(make_frame(1))

        first_path = recorder.trigger("Cam")
        assert first_path is not None

        second_path = recorder.trigger("Cam")
        assert second_path is None  # No second file - just extends the post-roll window.

        recorder.close()

    def test_set_fps_estimate_resizes_preroll_buffer(self, tmp_path):
        recorder = ClipRecorder(output_dir=str(tmp_path), pre_seconds=1.0, post_seconds=1.0, fps_estimate=5)
        assert recorder._buffer.maxlen == 5

        recorder.set_fps_estimate(20.0)
        assert recorder._buffer.maxlen == 20

    def test_close_finalizes_an_in_progress_recording(self, tmp_path):
        recorder = ClipRecorder(output_dir=str(tmp_path), pre_seconds=0.5, post_seconds=5.0, fps_estimate=10)
        recorder.add_frame(make_frame(1))
        recorder.trigger("Cam")
        assert recorder.is_recording

        recorder.close()
        assert not recorder.is_recording


@pytest.fixture(autouse=True)
def _no_leftover_writers():
    yield
    cv2.destroyAllWindows()
