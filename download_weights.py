"""Fetch pre-trained model weights used by this app.

Two independent models are involved, each optional except that weapon
detection needs the first one:

1. **Weapon detector** (~246 MB) - the custom-trained YOLOv3 model that
   powers weapon detection. Downloaded from the Google Drive link the
   original project author published, into
   ``models/yolov3_training_2000.weights``.
2. **General object detector** (~35 MB, optional) - a standard YOLOv3-tiny
   model trained on COCO (person/car/truck/bus/motorbike/bicycle/...). This
   powers the zone-based use cases in :mod:`weapon_detector.incidents`
   (illegal parking, restricted-area intrusion/loitering, overcrowding, and
   any custom object+zone rule). Only needed if you configure `zones:` in
   `config.yaml`. Downloaded straight from the original darknet author's
   site into ``models/yolov3-tiny.weights`` / ``.cfg`` / ``coco.names``.

Usage:

    python download_weights.py                    # weapon detector only (default)
    python download_weights.py --object-detector   # general object detector only
    python download_weights.py --all               # both

If you have trained your own model(s), just copy the `.weights`/`.cfg` files
to the expected paths (or point `weights_path`/`object_weights_path` etc. in
`config.yaml` at your own files) and skip this script entirely.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests

MODELS_DIR = Path(__file__).resolve().parent / "models"

WEAPON_FILE_ID = "10uJEsUpQI3EmD98iwrwzbD4e19Ps-LHZ"
WEAPON_OUTPUT = MODELS_DIR / "yolov3_training_2000.weights"
WEAPON_MIN_SIZE_BYTES = 200 * 1024 * 1024  # Sanity check: a truncated/HTML download will be tiny.

OBJECT_WEIGHTS_URL = "https://pjreddie.com/media/files/yolov3-tiny.weights"
OBJECT_CFG_URL = "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3-tiny.cfg"
OBJECT_NAMES_URL = "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names"
OBJECT_WEIGHTS_OUTPUT = MODELS_DIR / "yolov3-tiny.weights"
OBJECT_CFG_OUTPUT = MODELS_DIR / "yolov3-tiny.cfg"
OBJECT_NAMES_OUTPUT = MODELS_DIR / "coco.names"
OBJECT_WEIGHTS_MIN_SIZE_BYTES = 30 * 1024 * 1024


def _already_present(path: Path, min_size_bytes: int, force: bool) -> bool:
    return path.exists() and path.stat().st_size >= min_size_bytes and not force


def download_weapon_detector(file_id: str, out: Path, force: bool) -> bool:
    if _already_present(out, WEAPON_MIN_SIZE_BYTES, force):
        print(f"Weapon detector weights already present at {out} ({out.stat().st_size / 1e6:.1f} MB). Skipping.")
        return True

    try:
        import gdown
    except ImportError:
        print("Missing dependency 'gdown'. Install it with: pip install gdown", file=sys.stderr)
        return False

    out.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/uc?id={file_id}"
    print(f"Downloading weapon-detector weights to {out} ...")
    gdown.download(url, str(out), quiet=False)

    if not out.exists() or out.stat().st_size < WEAPON_MIN_SIZE_BYTES:
        print(
            "Download looks incomplete or invalid. Try again, or download manually from:\n"
            f"https://drive.google.com/file/d/{file_id}/view",
            file=sys.stderr,
        )
        return False

    print(f"Done. Saved {out.stat().st_size / 1e6:.1f} MB to {out}")
    return True


def _download_file(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=30) as response:
        response.raise_for_status()
        with open(out, "wb") as fh:
            for chunk in response.iter_content(chunk_size=1024 * 256):
                fh.write(chunk)


def download_object_detector(force: bool) -> bool:
    if _already_present(OBJECT_WEIGHTS_OUTPUT, OBJECT_WEIGHTS_MIN_SIZE_BYTES, force) and OBJECT_CFG_OUTPUT.exists() and OBJECT_NAMES_OUTPUT.exists():
        print(f"Object detector already present at {OBJECT_WEIGHTS_OUTPUT}. Skipping.")
        return True

    try:
        print(f"Downloading general object detector (~35 MB) to {MODELS_DIR} ...")
        print("  - class names ...")
        _download_file(OBJECT_NAMES_URL, OBJECT_NAMES_OUTPUT)
        print("  - network config ...")
        _download_file(OBJECT_CFG_URL, OBJECT_CFG_OUTPUT)
        print("  - weights ...")
        _download_file(OBJECT_WEIGHTS_URL, OBJECT_WEIGHTS_OUTPUT)
    except requests.RequestException as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return False

    if OBJECT_WEIGHTS_OUTPUT.stat().st_size < OBJECT_WEIGHTS_MIN_SIZE_BYTES:
        print("Download looks incomplete or invalid. Try again.", file=sys.stderr)
        return False

    print(f"Done. Saved {OBJECT_WEIGHTS_OUTPUT.stat().st_size / 1e6:.1f} MB to {OBJECT_WEIGHTS_OUTPUT}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file-id", default=WEAPON_FILE_ID, help="Google Drive file ID for the weapon detector.")
    parser.add_argument("--out", type=Path, default=WEAPON_OUTPUT, help="Destination path for the weapon detector.")
    parser.add_argument("--object-detector", action="store_true", help="Download the general object detector instead.")
    parser.add_argument("--all", action="store_true", help="Download both models.")
    parser.add_argument("--force", action="store_true", help="Re-download even if already present.")
    args = parser.parse_args()

    ok = True
    if args.all or not args.object_detector:
        ok = download_weapon_detector(args.file_id, args.out, args.force) and ok
    if args.all or args.object_detector:
        ok = download_object_detector(args.force) and ok

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
