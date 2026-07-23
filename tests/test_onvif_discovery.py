from weapon_detector.onvif_discovery import (
    OnvifDevice,
    build_probe_message,
    discover_onvif_devices,
    parse_probe_match,
)

SAMPLE_PROBE_MATCH = b"""<?xml version="1.0" encoding="UTF-8"?>
<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope"
            xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"
            xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"
            xmlns:dn="http://www.onvif.org/ver10/network/wsdl">
  <e:Body>
    <d:ProbeMatches>
      <d:ProbeMatch>
        <w:EndpointReference><w:Address>urn:uuid:1234-5678</w:Address></w:EndpointReference>
        <d:Types>dn:NetworkVideoTransmitter</d:Types>
        <d:Scopes>onvif://www.onvif.org/type/video_encoder onvif://www.onvif.org/name/MyCam</d:Scopes>
        <d:XAddrs>http://192.168.1.50:80/onvif/device_service</d:XAddrs>
        <d:MetadataVersion>1</d:MetadataVersion>
      </d:ProbeMatch>
    </d:ProbeMatches>
  </e:Body>
</e:Envelope>"""


def test_build_probe_message_is_well_formed_xml_with_a_fresh_uuid():
    msg1 = build_probe_message()
    msg2 = build_probe_message()
    assert "<d:Probe>" in msg1
    assert "NetworkVideoTransmitter" in msg1
    assert msg1 != msg2  # Each probe gets a unique MessageID.


def test_parse_probe_match_extracts_device_fields():
    device = parse_probe_match(SAMPLE_PROBE_MATCH, sender_ip="192.168.1.50")
    assert device is not None
    assert device.ip == "192.168.1.50"
    assert device.xaddrs == ["http://192.168.1.50:80/onvif/device_service"]
    assert device.device_service_url == "http://192.168.1.50:80/onvif/device_service"
    assert "video_encoder" in device.scopes


def test_parse_probe_match_returns_none_for_garbage_input():
    assert parse_probe_match(b"not xml at all", sender_ip="10.0.0.1") is None
    assert parse_probe_match(b"<not/><a/><probematch/>", sender_ip="10.0.0.1") is None


def test_onvif_device_with_no_xaddrs_has_no_device_service_url():
    device = OnvifDevice(ip="10.0.0.5", xaddrs=[])
    assert device.device_service_url is None


def test_discover_returns_empty_list_quickly_when_nothing_responds():
    # In this sandboxed test environment there are no real ONVIF cameras, so
    # this exercises (and bounds the runtime of) the "found nothing" path.
    devices = discover_onvif_devices(timeout=1.0)
    assert devices == []
