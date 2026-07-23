from pathlib import Path

import pytest

from weapon_detector.video_stream import VideoStream

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_VIDEO = REPO_ROOT / "sample_media" / "pistol.mp4"

requires_sample = pytest.mark.skipif(not SAMPLE_VIDEO.exists(), reason="Sample video not present.")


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


def test_invalid_source_raises_ioerror():
    with pytest.raises(IOError):
        VideoStream(source="not_a_real_file_1234.mp4").start()
