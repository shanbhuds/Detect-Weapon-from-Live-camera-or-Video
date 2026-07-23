import time
from pathlib import Path

import cv2
import pytest

from weapon_detector.video_stream import VideoStream, _is_finite_source

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_VIDEO = REPO_ROOT / "sample_media" / "pistol.mp4"

requires_sample = pytest.mark.skipif(not SAMPLE_VIDEO.exists(), reason="Sample video not present.")


class TestIsFiniteSource:
    def test_webcam_index_is_not_finite(self):
        assert _is_finite_source(0) is False

    def test_local_file_path_is_finite(self):
        assert _is_finite_source("sample_media/pistol.mp4") is True

    def test_rtsp_url_is_not_finite(self):
        assert _is_finite_source("rtsp://admin:pass@192.168.1.50:554/stream1") is False

    def test_http_mjpeg_url_is_not_finite(self):
        assert _is_finite_source("http://192.168.1.50/video.mjpg") is False


@requires_sample
def test_reads_frames_and_reports_metadata():
    with VideoStream(source=str(SAMPLE_VIDEO)) as stream:
        assert stream.fps > 0
        assert stream.frame_size[0] > 0 and stream.frame_size[1] > 0

        frame = stream.read(timeout=5.0)
        assert frame is not None
        assert frame.shape[0] == stream.frame_size[1]
        assert frame.shape[1] == stream.frame_size[0]


@requires_sample
def test_iterates_until_end_of_file_without_hanging():
    frame_count = 0
    with VideoStream(source=str(SAMPLE_VIDEO)) as stream:
        for _ in stream:
            frame_count += 1
            if frame_count > 5000:  # Safety valve against an infinite loop bug.
                break
    assert frame_count > 0


@requires_sample
def test_file_source_delivers_every_frame_not_just_the_last_few():
    """Regression test: the background reader thread decodes a file far
    faster than any consumer processes frames. Naively dropping the oldest
    queued frame once the queue fills (correct for *live* sources) meant a
    slow-ish consumer against a file source would only ever see the last
    ``queue_size`` frames - silently skipping over virtually the whole file.
    """
    direct_cap = cv2.VideoCapture(str(SAMPLE_VIDEO))
    expected_frames = 0
    while True:
        ok, _ = direct_cap.read()
        if not ok:
            break
        expected_frames += 1
    direct_cap.release()
    assert expected_frames > 10  # Sanity check on the fixture itself.

    delivered = 0
    with VideoStream(source=str(SAMPLE_VIDEO), queue_size=4) as stream:
        for _ in stream:
            delivered += 1
            time.sleep(0.01)  # Simulate a consumer slower than raw decode speed.

    assert delivered == expected_frames


def test_invalid_source_raises_ioerror():
    with pytest.raises(IOError):
        VideoStream(source="not_a_real_file_1234.mp4").start()


@requires_sample
def test_stop_cleanly_joins_even_if_the_file_still_has_buffered_frames():
    """A file-source reader blocks on a full queue by design (see the test
    above); .stop() must still be able to interrupt that block and join."""
    stream = VideoStream(source=str(SAMPLE_VIDEO), queue_size=2).start()
    stream.read(timeout=5.0)  # Read exactly one frame, then stop without draining the rest.
    stream.stop()  # Must return promptly, not hang forever on a blocked put().
    assert not stream.is_active()
