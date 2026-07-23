"""Real-time weapon detection toolkit.

This package consolidates the experimental scripts that used to live at the
root of this repository into a single, well-tested, production-oriented
pipeline for detecting weapons (guns / knives) in live camera feeds, RTSP
streams and recorded video files.
"""

from .config import AppConfig, load_config
from .detector import Detection, WeaponDetector
from .video_stream import VideoStream
from .alerts import AlertManager
from .notifications import AlarmNotifier, EmailNotifier, NotificationCenter, SmsNotifier
from .cameras import (
    CameraConfig,
    CameraWorker,
    ConnectionTestResult,
    MultiCameraManager,
    build_rtsp_url,
    check_camera_connection,
)
from .onvif_discovery import OnvifDevice, discover_onvif_devices, get_stream_uri
from .recording import ClipRecorder

__all__ = [
    "AppConfig",
    "load_config",
    "Detection",
    "WeaponDetector",
    "VideoStream",
    "AlertManager",
    "AlarmNotifier",
    "EmailNotifier",
    "NotificationCenter",
    "SmsNotifier",
    "CameraConfig",
    "CameraWorker",
    "ConnectionTestResult",
    "MultiCameraManager",
    "build_rtsp_url",
    "check_camera_connection",
    "OnvifDevice",
    "discover_onvif_devices",
    "get_stream_uri",
    "ClipRecorder",
]

__version__ = "1.0.0"
