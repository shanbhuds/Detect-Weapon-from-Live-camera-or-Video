"""Real-time CCTV incident detection web app (Streamlit).

Consolidates ``web_app.py``, ``web_app_without_box.py``, ``st_app.py`` and
``web_stu.py`` into a single working dashboard with five modes:

1. **Live camera** - true real-time detection streamed straight from the
   viewer's browser webcam via ``streamlit-webrtc`` (WebRTC), so it also
   works when the app is deployed remotely (Streamlit Cloud, Docker, etc.)
   and not just on the machine running the server.
2. **Smart cameras (multi)** - server-side monitoring of any number of
   RTSP/ONVIF/IP cameras defined in ``config.yaml``, tiled into a live grid.
   Every camera always watches for weapons, and can additionally watch any
   number of zone-based use cases (illegal parking, restricted-area
   intrusion/loitering, overcrowding, or a fully custom object+zone rule).
3. **Manage cameras** - a UI for adding/testing CCTV cameras (RTSP URL
   builder, "test connection" before saving, ONVIF network discovery) and
   for adding use-case zones to them (drawn as a rectangle over a live
   preview frame) - all without hand-editing YAML.
4. **Video upload** - frame-by-frame detection over an uploaded file.
5. **Image upload** - single-frame detection for quick spot checks.

Email / SMS / alarm notifications (see ``.env.example``) fire automatically
from every mode whenever any incident (weapon, illegal parking, restricted
area, overcrowding, ...) is confirmed.

Run with:

    streamlit run streamlit_app.py
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from weapon_detector.alerts import AlertManager
from weapon_detector.cameras import MultiCameraManager, build_rtsp_url, check_camera_connection
from weapon_detector.config import DEFAULT_CONFIG_PATH, load_config
from weapon_detector.detector import ModelLoadError, WeaponDetector
from weapon_detector.incidents import DEFAULT_CLASSES_BY_USE_CASE, DEFAULT_DWELL_SECONDS_BY_USE_CASE, USE_CASE_LABELS
from weapon_detector.notifications import AlarmNotifier, EmailNotifier, NotificationCenter, SmsNotifier
from weapon_detector.onvif_discovery import discover_onvif_devices
from weapon_detector.overlay import FPSMeter, draw_detections, draw_hud
from weapon_detector.tracker import StreakConfirmer

st.set_page_config(page_title="CCTV Incident Detection", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner="Loading YOLOv3 weapon-detection model...")
def get_detector(confidence: float, nms: float):
    cfg = load_config(overrides={"confidence_threshold": confidence, "nms_threshold": nms})
    return WeaponDetector.from_config(cfg), cfg


def get_alert_manager(
    cfg, enable_sound: bool, save_snapshots: bool, enable_email: bool, enable_sms: bool, enable_alarm: bool
) -> AlertManager:
    notifications = NotificationCenter(
        email=EmailNotifier.from_env(enable_email, cfg.email_to or None),
        sms=SmsNotifier.from_env(enable_sms, cfg.sms_to or None),
        alarm=AlarmNotifier.from_env(enable_alarm, cfg.alarm_webhook_url or None, cfg.alarm_mqtt_topic or None),
    )
    return AlertManager(
        sound_path=cfg.sound_path,
        enable_sound=enable_sound,
        cooldown_seconds=cfg.alert_cooldown_seconds,
        save_snapshots=save_snapshots,
        snapshot_dir=cfg.snapshot_dir,
        log_path=cfg.log_path,
        notifications=notifications,
        ai_incident_summary=cfg.ai_incident_summary,
    )


@st.cache_resource
def get_multi_camera_manager(_detector, _alerts, _cfg):
    return MultiCameraManager.from_config(_cfg, detector=_detector, alerts=_alerts).start()


def sidebar_controls():
    st.sidebar.title("⚙️ Settings")
    mode = st.sidebar.radio(
        "Mode",
        ["Live camera", "Smart cameras (multi)", "Manage cameras", "Upload video", "Upload image"],
        index=0,
    )
    confidence = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.5, 0.05)
    nms = st.sidebar.slider("NMS (overlap) threshold", 0.05, 0.95, 0.4, 0.05)

    st.sidebar.markdown("#### Alerts")
    enable_sound = st.sidebar.checkbox("🔊 Local sound alert", value=True)
    save_snapshots = st.sidebar.checkbox("📸 Save snapshots on detection", value=True)
    enable_email = st.sidebar.checkbox("📧 Email alert", value=True)
    enable_sms = st.sidebar.checkbox("📱 SMS alert", value=True)
    enable_alarm = st.sidebar.checkbox("🚨 Physical alarm trigger", value=True)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "⚠️ For research/security-assistance use only. Always keep a human "
        "in the loop before acting on an automated alert."
    )
    return mode, confidence, nms, enable_sound, save_snapshots, enable_email, enable_sms, enable_alarm


def render_notification_status(alerts: AlertManager):
    notifications = alerts.notifications
    if notifications is None:
        return
    status = notifications.status()
    st.sidebar.markdown("#### Channel status")
    for channel, configured in status.items():
        icon = "✅" if configured else "⚪"
        st.sidebar.caption(f"{icon} {channel.capitalize()} {'configured' if configured else 'not configured (see .env.example)'}")

    if st.sidebar.button("Send test alert"):
        with st.sidebar:
            with st.spinner("Sending test notifications..."):
                notifications.send_test_alert()
        st.sidebar.success("Test alert dispatched to every configured channel.")


def render_alert_log(cfg):
    log_file = Path(cfg.log_path)
    if not log_file.exists():
        return
    try:
        df = pd.read_csv(log_file)
    except Exception:
        return
    if df.empty:
        return
    st.subheader("📋 Recent detection log")
    st.dataframe(df.tail(20).iloc[::-1], use_container_width=True, hide_index=True)


def run_live_camera(detector, cfg, alerts: AlertManager):
    try:
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
    except ImportError:
        st.error(
            "`streamlit-webrtc` is not installed. Run `pip install streamlit-webrtc av` "
            "to enable real-time browser-webcam detection, or use 'Upload video' instead."
        )
        return

    confirmer = StreakConfirmer(cfg.consecutive_frames_to_confirm)
    fps_meter = FPSMeter()
    alert_banner = st.empty()

    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        detections = detector.detect(img)
        draw_detections(img, detections, detector)

        confirmed = confirmer.update(bool(detections))
        if confirmed:
            alerts.notify(img, detections)

        draw_hud(img, fps_meter.tick(), confirmed, cfg.show_fps)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    webrtc_streamer(
        key="weapon-detection-live",
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=video_frame_callback,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    alert_banner.info("Live detection runs entirely in your browser session; grant camera access above.")


def run_video_upload(detector, cfg, alerts: AlertManager):
    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv", "webm"])
    if uploaded is None:
        st.info("Upload a video file to start real-time detection over it.")
        return

    tmp_path = Path(tempfile.gettempdir()) / f"upload_{int(time.time())}_{uploaded.name}"
    tmp_path.write_bytes(uploaded.read())

    cap = cv2.VideoCapture(str(tmp_path))
    if not cap.isOpened():
        st.error("Could not open this video file.")
        return

    frame_slot = st.empty()
    status_slot = st.empty()
    stop = st.button("Stop")

    confirmer = StreakConfirmer(cfg.consecutive_frames_to_confirm)
    fps_meter = FPSMeter()

    while cap.isOpened() and not stop:
        ok, frame = cap.read()
        if not ok:
            status_slot.success("Finished processing video.")
            break

        detections = detector.detect(frame)
        draw_detections(frame, detections, detector)

        confirmed = confirmer.update(bool(detections))
        if confirmed:
            alerts.notify(frame, detections)

        draw_hud(frame, fps_meter.tick(), confirmed, cfg.show_fps)
        frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")

        if confirmed:
            status_slot.error("⚠️ Weapon detected!")

    cap.release()
    tmp_path.unlink(missing_ok=True)


def run_image_upload(detector, alerts: AlertManager):
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Upload an image for a single-frame detection check.")
        return

    file_bytes = np.frombuffer(uploaded.read(), np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if frame is None:
        st.error("Could not decode this image.")
        return

    detections = detector.detect(frame)
    draw_detections(frame, detections, detector)
    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

    if detections:
        alerts.notify(frame, detections)
        st.error(f"⚠️ {len(detections)} weapon(s) detected!")
        for det in detections:
            st.write(f"- **{det.label}** — {det.confidence * 100:.1f}% confidence")
    else:
        st.success("No weapons detected.")


def run_multi_camera(detector, cfg, alerts: AlertManager):
    cameras = cfg.camera_list()
    st.caption(
        f"Monitoring {len(cameras)} camera(s) defined under `cameras:` in `config.yaml`. "
        "Add RTSP/ONVIF URLs there to plug in real smart cameras — see the README."
    )

    manager = get_multi_camera_manager(detector, alerts, cfg)
    st.caption(
        "Note: camera workers are started once per session with the alert settings "
        "active at that time. Restart the app to apply changed alert toggles to them."
    )
    refresh_ms = st.slider("Refresh interval (ms)", 200, 3000, 500, 100)
    auto_refresh = st.checkbox("Auto-refresh this page", value=True)

    grid = manager.build_grid()
    if grid is not None:
        st.image(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
    else:
        st.warning("No cameras connected yet.")

    rows = [
        {
            "Camera": name,
            "Connected": "🟢" if state.connected else "🔴",
            "FPS": f"{state.fps:.1f}",
            "Use cases": ", ".join(USE_CASE_LABELS.get(u, u) for u in state.use_cases) or "Weapon Detected only",
            "Last incident": state.last_incident_type or "-",
            "Last alert": state.last_alert_at or "-",
            "Error": state.error or "",
        }
        for name, state in manager.states().items()
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.caption(
        "Camera workers run continuously on background threads, independent of this "
        "dashboard — they keep watching (and alerting) even while this page isn't open."
    )
    if auto_refresh:
        time.sleep(refresh_ms / 1000)
        st.rerun()


def _load_raw_yaml(path: Path) -> dict:
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    return {}


def save_cameras_to_yaml(cameras: list, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Persist the `cameras:` list into config.yaml, preserving every other key."""
    data = _load_raw_yaml(config_path)
    data["cameras"] = cameras
    with open(config_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, default_flow_style=False)


_FALLBACK_OBJECT_CLASSES = [
    "person", "bicycle", "car", "motorbike", "bus", "truck", "backpack", "handbag", "suitcase",
]


def list_object_classes(cfg) -> list:
    path = Path(cfg.object_classes_path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            return [line.strip() for line in fh if line.strip()]
    return _FALLBACK_OBJECT_CLASSES


def draw_zone_preview(frame, rect):
    """Draw a single normalized [x1, y1, x2, y2] rectangle on a preview frame."""
    preview = frame.copy()
    h, w = preview.shape[:2]
    x1, y1, x2, y2 = rect
    pt1, pt2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
    overlay = preview.copy()
    cv2.rectangle(overlay, pt1, pt2, (0, 165, 255), -1)
    cv2.addWeighted(overlay, 0.25, preview, 0.75, 0, preview)
    cv2.rectangle(preview, pt1, pt2, (0, 165, 255), 2)
    return preview


def render_zone_editor(cfg, camera: dict, all_cameras: list):
    """Add/remove zone-based use cases (illegal parking, restricted area,
    overcrowding, custom) for one camera, drawn as a rectangle over a live
    preview frame so placement is visually obvious before saving."""
    zones = camera.get("zones", [])
    with st.expander(f"🗺️ Use cases / zones for '{camera['name']}' ({len(zones)} configured)"):
        for i, zone in enumerate(zones):
            col1, col2 = st.columns([5, 1])
            col1.write(f"**{zone['name']}** — {USE_CASE_LABELS.get(zone['use_case'], zone['use_case'])} "
                       f"({zone.get('mode', 'dwell')}, classes: {', '.join(zone.get('classes', [])) or 'default'})")
            if col2.button("Remove", key=f"remove_zone_{camera['name']}_{i}"):
                new_zones = [z for j, z in enumerate(zones) if j != i]
                updated_cameras = [
                    {**c, "zones": new_zones} if c["name"] == camera["name"] else c for c in all_cameras
                ]
                save_cameras_to_yaml(updated_cameras, DEFAULT_CONFIG_PATH)
                st.cache_resource.clear()
                st.rerun()

        st.markdown("**Add a use case**")
        use_case = st.selectbox(
            "Use case",
            list(USE_CASE_LABELS.keys()),
            format_func=lambda k: USE_CASE_LABELS[k],
            key=f"usecase_{camera['name']}",
        )
        default_classes = DEFAULT_CLASSES_BY_USE_CASE.get(use_case, [])
        available_classes = list_object_classes(cfg)
        classes = st.multiselect(
            "Target object classes",
            available_classes,
            default=[c for c in default_classes if c in available_classes],
            key=f"classes_{camera['name']}",
        )
        mode = st.radio(
            "Trigger mode",
            ["dwell", "count"],
            horizontal=True,
            help="'dwell' = present continuously for N seconds (parking, loitering, intrusion). "
                 "'count' = at least N objects present at once (overcrowding).",
            key=f"mode_{camera['name']}",
        )
        if mode == "dwell":
            threshold_value = st.slider(
                "Dwell time before it counts as a violation (seconds)",
                1, 120, int(DEFAULT_DWELL_SECONDS_BY_USE_CASE.get(use_case, 10)),
                key=f"dwell_{camera['name']}",
            )
        else:
            threshold_value = st.slider("Object count threshold", 2, 50, 5, key=f"count_{camera['name']}")

        st.caption("Drag the sliders to position the rectangular zone (normalized 0-1 coordinates).")
        col1, col2 = st.columns(2)
        x1 = col1.slider("Left (x1)", 0.0, 1.0, 0.1, key=f"x1_{camera['name']}")
        y1 = col2.slider("Top (y1)", 0.0, 1.0, 0.1, key=f"y1_{camera['name']}")
        col3, col4 = st.columns(2)
        x2 = col3.slider("Right (x2)", 0.0, 1.0, 0.9, key=f"x2_{camera['name']}")
        y2 = col4.slider("Bottom (y2)", 0.0, 1.0, 0.9, key=f"y2_{camera['name']}")

        if st.button("Preview zone on camera", key=f"preview_{camera['name']}"):
            with st.spinner("Grabbing a frame..."):
                result = check_camera_connection(camera["source"])
            if result.ok and result.preview_frame is not None:
                preview = draw_zone_preview(result.preview_frame, (x1, y1, x2, y2))
                st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), channels="RGB", width=400)
            else:
                st.error(f"Could not grab a preview frame: {result.error}")

        zone_name = st.text_input("Zone name", value=USE_CASE_LABELS[use_case], key=f"zonename_{camera['name']}")
        if st.button("➕ Add this zone", key=f"add_zone_{camera['name']}"):
            new_zone = {
                "name": zone_name,
                "use_case": use_case,
                "polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                "classes": classes,
                "mode": mode,
                **({"dwell_seconds": float(threshold_value)} if mode == "dwell" else {"count_threshold": int(threshold_value)}),
            }
            updated_cameras = [
                {**c, "zones": c.get("zones", []) + [new_zone]} if c["name"] == camera["name"] else c
                for c in all_cameras
            ]
            save_cameras_to_yaml(updated_cameras, DEFAULT_CONFIG_PATH)
            st.cache_resource.clear()
            st.success(f"Added zone '{zone_name}' to '{camera['name']}'.")
            st.rerun()


def run_manage_cameras(cfg):
    st.caption(
        "Add, test, and save CCTV/IP cameras here instead of hand-editing `config.yaml`. "
        "Changes take effect the next time cameras are (re)started."
    )

    st.subheader("📷 Configured cameras")
    cameras = cfg.camera_list() if cfg.cameras else []
    if not cameras:
        st.info("No cameras configured yet (falling back to the single `source` in config.yaml).")
    else:
        for cam in cameras:
            col1, col2 = st.columns([4, 1])
            with col1:
                st.write(f"**{cam['name']}** — `{cam['source']}`" + (f" · {cam['location']}" if cam["location"] else ""))
            with col2:
                if st.button("Test", key=f"test_{cam['name']}"):
                    with st.spinner(f"Connecting to {cam['name']}..."):
                        result = check_camera_connection(cam["source"])
                    if result.ok:
                        st.success(f"✅ {result.width}x{result.height} @ {result.fps:.1f} FPS")
                    else:
                        st.error(f"❌ {result.error}")
            render_zone_editor(cfg, cam, cameras)
        if st.button("🗑️ Remove all cameras", type="secondary"):
            save_cameras_to_yaml([], DEFAULT_CONFIG_PATH)
            st.cache_resource.clear()
            st.rerun()

    st.markdown("---")
    st.subheader("➕ Add a camera")

    add_mode = st.radio("How do you want to specify the source?", ["RTSP URL builder", "Raw source string"], horizontal=True)
    with st.form("add_camera_form"):
        name = st.text_input("Camera name", placeholder="Front Entrance")
        location = st.text_input("Location (optional)", placeholder="Main entrance")

        if add_mode == "RTSP URL builder":
            col1, col2 = st.columns(2)
            host = col1.text_input("Camera IP / hostname", placeholder="192.168.1.50")
            port = col2.number_input("RTSP port", value=554, min_value=1, max_value=65535)
            col3, col4 = st.columns(2)
            username = col3.text_input("Username", value="admin")
            password = col4.text_input("Password", type="password")
            path = st.text_input(
                "Stream path",
                value="/Streaming/Channels/101",
                help="See cameras.yaml.example for common paths by brand (Hikvision, Dahua, Reolink, ONVIF).",
            )
            source = build_rtsp_url(host, username, password, int(port), path) if host else ""
            if host:
                st.code(source.split("@")[-1] if "@" in source else source, language=None)
        else:
            source = st.text_input(
                "Source",
                placeholder="rtsp://user:pass@192.168.1.50:554/stream1, an HTTP MJPEG URL, or a USB index like 0",
            )

        test_clicked = st.form_submit_button("Test connection")
        save_clicked = st.form_submit_button("Save camera", type="primary")

        if test_clicked and source:
            with st.spinner("Connecting..."):
                result = check_camera_connection(source)
            if result.ok:
                st.success(f"✅ Connected: {result.width}x{result.height} @ {result.fps:.1f} FPS")
                if result.preview_frame is not None:
                    st.image(cv2.cvtColor(result.preview_frame, cv2.COLOR_BGR2RGB), channels="RGB", width=320)
            else:
                st.error(f"❌ {result.error}")

        if save_clicked:
            if not name or not source:
                st.error("Both a camera name and a source are required.")
            else:
                updated = cameras + [{"name": name, "source": source, "location": location, "enabled": True}]
                save_cameras_to_yaml(updated, DEFAULT_CONFIG_PATH)
                st.cache_resource.clear()
                st.success(f"Saved '{name}'. Switch to 'Smart cameras (multi)' to start watching it.")
                st.rerun()

    st.markdown("---")
    st.subheader("🔍 Discover ONVIF cameras on this network")
    st.caption(
        "Only finds cameras reachable via UDP multicast from wherever this app is running "
        "(typically only works on-prem / on the camera's LAN, not from most cloud servers)."
    )
    discover_timeout = st.slider("Scan duration (seconds)", 2, 15, 5)
    if st.button("Scan network"):
        with st.spinner(f"Scanning for {discover_timeout}s..."):
            devices = discover_onvif_devices(timeout=discover_timeout)
        if not devices:
            st.warning("No ONVIF devices responded. See `discover_cameras.py` for troubleshooting tips.")
        else:
            st.success(f"Found {len(devices)} device(s):")
            st.dataframe(
                pd.DataFrame([{"IP": d.ip, "Device service": d.device_service_url or ""} for d in devices]),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "Use the RTSP URL builder above with each IP to add it as a camera "
                "(check the camera's admin page or cameras.yaml.example for its exact stream path)."
            )


def main():
    st.markdown(
        "<h1 style='text-align: center;'>🛡️ Real-Time CCTV Incident Detection System</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align: center; color: gray;'>Weapon detection · Illegal parking · "
        "Restricted-area intrusion · Overcrowding · custom use cases</p>",
        unsafe_allow_html=True,
    )
    (
        mode,
        confidence,
        nms,
        enable_sound,
        save_snapshots,
        enable_email,
        enable_sms,
        enable_alarm,
    ) = sidebar_controls()

    try:
        detector, cfg = get_detector(confidence, nms)
    except ModelLoadError as exc:
        st.error(str(exc))
        st.code("python download_weights.py", language="bash")
        st.stop()

    alerts = get_alert_manager(cfg, enable_sound, save_snapshots, enable_email, enable_sms, enable_alarm)
    render_notification_status(alerts)

    if mode == "Live camera":
        run_live_camera(detector, cfg, alerts)
    elif mode == "Smart cameras (multi)":
        run_multi_camera(detector, cfg, alerts)
    elif mode == "Manage cameras":
        run_manage_cameras(cfg)
    elif mode == "Upload video":
        run_video_upload(detector, cfg, alerts)
    else:
        run_image_upload(detector, alerts)

    st.markdown("---")
    render_alert_log(cfg)


if __name__ == "__main__":
    main()
