"""Real-time weapon detection across multiple smart/IP cameras at once.

This is the "smart camera integration" entry point: point it at any number
of RTSP/ONVIF/USB camera sources (defined in ``config.yaml`` under
``cameras:``) and it will monitor all of them concurrently with a single
loaded model, tiling their feeds into one grid window, and firing
email/SMS/alarm notifications (see ``.env.example``) labeled with whichever
camera saw the weapon.

Example ``config.yaml`` snippet::

    cameras:
      - name: "Front Entrance"
        source: "rtsp://admin:password@192.168.1.50:554/stream1"
        location: "Main entrance"
      - name: "Parking Lot"
        source: "rtsp://admin:password@192.168.1.51:554/stream1"
        location: "Parking lot"
      - name: "Demo (file)"
        source: "sample_media/pistol.mp4"

Usage:
    python multi_camera_app.py
    python multi_camera_app.py --config config.yaml --no-display
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import cv2

from weapon_detector.alerts import AlertManager
from weapon_detector.cameras import MultiCameraManager
from weapon_detector.config import load_config
from weapon_detector.detector import ModelLoadError, WeaponDetector

logger = logging.getLogger("multi_camera_app")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to a YAML config file.")
    parser.add_argument("--no-display", action="store_true", help="Run headless (no grid window).")
    parser.add_argument("--tile-width", type=int, default=480)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = load_config(args.config)

    try:
        detector = WeaponDetector.from_config(cfg)
    except ModelLoadError as exc:
        logger.error(str(exc))
        return 1

    alerts = AlertManager.from_config(cfg)
    manager = MultiCameraManager.from_config(cfg, detector=detector, alerts=alerts)

    camera_names = list(manager.workers.keys())
    if not camera_names:
        logger.error("No enabled cameras configured. Add a `cameras:` list to config.yaml.")
        return 1

    logger.info("Starting %d camera(s): %s", len(camera_names), ", ".join(camera_names))
    manager.start()

    try:
        while True:
            if not args.no_display:
                grid = manager.build_grid(tile_width=args.tile_width)
                if grid is not None:
                    cv2.imshow("Smart Camera Weapon Detection", grid)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            else:
                time.sleep(1.0)
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        manager.stop()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
