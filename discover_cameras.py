"""Discover ONVIF-compliant CCTV/IP cameras on the local network.

Run this on a machine that's on the same network segment as your cameras
(most cloud VMs are *not*, since discovery relies on UDP multicast, which
generally doesn't cross into/out of a cloud provider's network - run it on
an on-prem box, NVR, or a Raspberry Pi near the cameras instead).

    python discover_cameras.py
    python discover_cameras.py --timeout 8 --username admin --password secret

If a discovered camera's ONVIF stream URI can't be fetched automatically
(e.g. the optional `onvif-zeep` package isn't installed, or the camera needs
different credentials), the discovered IP address is still printed so you
can build the RTSP URL manually - see ``cameras.yaml.example`` for
brand-specific path patterns and ``weapon_detector.cameras.build_rtsp_url``.
"""

from __future__ import annotations

import argparse
import sys

from weapon_detector.onvif_discovery import discover_onvif_devices, get_stream_uri


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=5.0, help="Seconds to wait for responses.")
    parser.add_argument("--username", default="", help="ONVIF username, to also try fetching each RTSP stream URI.")
    parser.add_argument("--password", default="", help="ONVIF password.")
    args = parser.parse_args(argv)

    print(f"Sending WS-Discovery probe (waiting {args.timeout:.0f}s for responses)...")
    devices = discover_onvif_devices(timeout=args.timeout)

    if not devices:
        print(
            "\nNo ONVIF devices responded. This is expected if:\n"
            "  - you're not on the same network/subnet as the cameras (e.g. running from\n"
            "    a cloud VM instead of an on-prem box near the cameras), or\n"
            "  - your network blocks UDP multicast, or\n"
            "  - the cameras aren't ONVIF-compliant.\n\n"
            "You can still add cameras manually in config.yaml - see cameras.yaml.example\n"
            "for RTSP URL patterns by brand, and weapon_detector.cameras.build_rtsp_url()\n"
            "to construct one safely."
        )
        return 0

    print(f"\nFound {len(devices)} device(s):\n")
    suggested_yaml = ["cameras:"]
    for i, device in enumerate(devices, start=1):
        print(f"{i}. {device.ip}")
        print(f"   Device service: {device.device_service_url}")
        if device.scopes:
            print(f"   Scopes: {device.scopes}")

        rtsp_uri = None
        if args.username and device.device_service_url:
            rtsp_uri = get_stream_uri(device.device_service_url, args.username, args.password)

        if rtsp_uri:
            print(f"   RTSP stream: {rtsp_uri}")
            suggested_yaml.append(f'  - name: "Camera {i} ({device.ip})"')
            suggested_yaml.append(f'    source: "{rtsp_uri}"')
        else:
            print("   RTSP stream: unknown - build manually (see cameras.yaml.example) or pass --username/--password.")
            suggested_yaml.append(f'  - name: "Camera {i} ({device.ip})"')
            suggested_yaml.append(f'    source: "rtsp://USER:PASS@{device.ip}:554/PATH"  # fill in the real path')
        print()

    print("Suggested cameras.yaml entry:\n")
    print("\n".join(suggested_yaml))
    return 0


if __name__ == "__main__":
    sys.exit(main())
