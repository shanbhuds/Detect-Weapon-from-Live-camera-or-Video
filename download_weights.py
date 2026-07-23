"""Fetch the pre-trained YOLOv3 weapon-detector weights.

The trained ``.weights`` file is ~246 MB, well over GitHub's non-LFS file
size limit, so it is not committed to this repository. This script downloads
it from the Google Drive link that the original project author published and
places it where :mod:`weapon_detector.config` expects it
(``models/yolov3_training_2000.weights``).

If you have trained your own model, just copy your ``.weights`` file to that
path (or point ``--out`` / ``weights_path`` in ``config.yaml`` at it) and
skip this script entirely.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_FILE_ID = "10uJEsUpQI3EmD98iwrwzbD4e19Ps-LHZ"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "models" / "yolov3_training_2000.weights"
EXPECTED_MIN_SIZE_BYTES = 200 * 1024 * 1024  # Sanity check: a truncated/HTML download will be tiny.


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file-id", default=DEFAULT_FILE_ID, help="Google Drive file ID.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="Destination path.")
    parser.add_argument("--force", action="store_true", help="Re-download even if the file already exists.")
    args = parser.parse_args()

    if args.out.exists() and args.out.stat().st_size >= EXPECTED_MIN_SIZE_BYTES and not args.force:
        print(f"Weights already present at {args.out} ({args.out.stat().st_size / 1e6:.1f} MB). Skipping.")
        return 0

    try:
        import gdown
    except ImportError:
        print("Missing dependency 'gdown'. Install it with: pip install gdown", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/uc?id={args.file_id}"
    print(f"Downloading weapon-detector weights to {args.out} ...")
    gdown.download(url, str(args.out), quiet=False)

    if not args.out.exists() or args.out.stat().st_size < EXPECTED_MIN_SIZE_BYTES:
        print(
            "Download looks incomplete or invalid. Try again, or download manually from:\n"
            f"https://drive.google.com/file/d/{args.file_id}/view",
            file=sys.stderr,
        )
        return 1

    print(f"Done. Saved {args.out.stat().st_size / 1e6:.1f} MB to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
