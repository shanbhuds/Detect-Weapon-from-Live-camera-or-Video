"""Auto-discover CCTV/IP cameras on the local network via WS-Discovery.

Most commercial CCTV cameras and NVRs (Hikvision, Dahua, Axis, Reolink,
Bosch, ...) implement ONVIF, which includes a standard "WS-Discovery"
mechanism: send a UDP multicast probe and every ONVIF device on the same
network segment answers with its service address. That means we can find
CCTV hardware automatically instead of requiring the installer to already
know each camera's IP address and RTSP path.

This module implements the discovery probe/response with nothing but the
standard library (``socket`` + ``xml.etree``), so it works with zero extra
dependencies. Going one step further - actually asking a discovered camera
for its RTSP stream URI - requires speaking full ONVIF SOAP (with WS-Security
digest auth), which *is* worth an optional dependency:  if the `onvif-zeep`
package is installed, :func:`get_stream_uri` uses it; otherwise callers get
a clear message pointing at ``cameras.yaml.example`` to build the RTSP URL
manually for their camera brand.

Note: multicast UDP discovery only works when this process runs on the same
network as the cameras (e.g. an edge box / NVR-adjacent server on the LAN),
not from an arbitrary cloud VM — which is exactly why every failure mode
here degrades to "found nothing" rather than raising.
"""

from __future__ import annotations

import logging
import socket
import time
import uuid
from dataclasses import dataclass, field
from typing import List, Optional
from xml.etree import ElementTree

logger = logging.getLogger(__name__)

WS_DISCOVERY_MULTICAST_ADDR = "239.255.255.250"
WS_DISCOVERY_PORT = 3702

_NAMESPACES = {
    "e": "http://www.w3.org/2003/05/soap-envelope",
    "w": "http://schemas.xmlsoap.org/ws/2004/08/addressing",
    "d": "http://schemas.xmlsoap.org/ws/2005/04/discovery",
}

_PROBE_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope"
            xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"
            xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"
            xmlns:dn="http://www.onvif.org/ver10/network/wsdl">
  <e:Header>
    <w:MessageID>uuid:{message_id}</w:MessageID>
    <w:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>
    <w:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action>
  </e:Header>
  <e:Body>
    <d:Probe>
      <d:Types>dn:NetworkVideoTransmitter</d:Types>
    </d:Probe>
  </e:Body>
</e:Envelope>"""


@dataclass
class OnvifDevice:
    """A CCTV/IP camera (or NVR) that answered a WS-Discovery probe."""

    ip: str
    xaddrs: List[str] = field(default_factory=list)
    types: str = ""
    scopes: str = ""

    @property
    def device_service_url(self) -> Optional[str]:
        return self.xaddrs[0] if self.xaddrs else None


def build_probe_message() -> str:
    return _PROBE_TEMPLATE.format(message_id=uuid.uuid4())


def parse_probe_match(xml_bytes: bytes, sender_ip: str) -> Optional[OnvifDevice]:
    """Parse a WS-Discovery ProbeMatch response into an :class:`OnvifDevice`."""
    try:
        root = ElementTree.fromstring(xml_bytes)
    except ElementTree.ParseError:
        return None

    match = root.find(".//d:ProbeMatch", _NAMESPACES)
    if match is None:
        return None

    xaddrs_el = match.find("d:XAddrs", _NAMESPACES)
    types_el = match.find("d:Types", _NAMESPACES)
    scopes_el = match.find("d:Scopes", _NAMESPACES)

    xaddrs = (xaddrs_el.text or "").split() if xaddrs_el is not None else []
    return OnvifDevice(
        ip=sender_ip,
        xaddrs=xaddrs,
        types=(types_el.text or "") if types_el is not None else "",
        scopes=(scopes_el.text or "") if scopes_el is not None else "",
    )


def discover_onvif_devices(timeout: float = 4.0) -> List[OnvifDevice]:
    """Send a WS-Discovery probe and collect responses for ``timeout`` seconds.

    Returns an empty list (never raises) if there's no network access, no
    multicast support in this environment, or simply no ONVIF devices
    present - all expected outcomes when not running on a camera's LAN.
    """
    devices: dict[str, OnvifDevice] = {}
    sock = None
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 4)
        sock.settimeout(0.5)

        message = build_probe_message().encode("utf-8")
        sock.sendto(message, (WS_DISCOVERY_MULTICAST_ADDR, WS_DISCOVERY_PORT))

        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                data, (ip, _port) = sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError as exc:
                logger.debug("WS-Discovery socket error: %s", exc)
                break

            device = parse_probe_match(data, ip)
            if device is not None:
                devices[ip] = device
    except OSError as exc:
        # Common on sandboxed/cloud environments without multicast routing.
        logger.info("ONVIF discovery unavailable in this network environment: %s", exc)
    finally:
        if sock is not None:
            sock.close()

    return list(devices.values())


def get_stream_uri(
    device_service_url: str,
    username: str = "",
    password: str = "",
    profile_index: int = 0,
) -> Optional[str]:
    """Ask a discovered ONVIF device for its RTSP stream URI.

    Requires the optional `onvif-zeep` package (``pip install onvif-zeep``).
    Returns ``None`` (logging why) on any failure - missing dependency, wrong
    credentials, unreachable device - so callers can fall back to manually
    building the RTSP URL (see cameras.yaml.example) instead.
    """
    try:
        from onvif import ONVIFCamera
    except ImportError:
        logger.warning(
            "get_stream_uri requires the optional `onvif-zeep` package: pip install onvif-zeep"
        )
        return None

    try:
        host_port = device_service_url.split("//", 1)[-1].split("/", 1)[0]
        host, _, port = host_port.partition(":")
        camera = ONVIFCamera(host, int(port or 80), username, password)
        media_service = camera.create_media_service()
        profiles = media_service.GetProfiles()
        if not profiles:
            return None
        token = profiles[min(profile_index, len(profiles) - 1)].token

        request = media_service.create_type("GetStreamUri")
        request.ProfileToken = token
        request.StreamSetup = {
            "Stream": "RTP-Unicast",
            "Transport": {"Protocol": "RTSP"},
        }
        response = media_service.GetStreamUri(request)
        return response.Uri
    except Exception as exc:  # Broad: many possible SOAP/network failure modes.
        logger.error("Failed to fetch ONVIF stream URI from %s: %s", device_service_url, exc)
        return None
