"""Real-time weapon detection web app (Streamlit).

Consolidates ``web_app.py``, ``web_app_without_box.py``, ``st_app.py`` and
``web_stu.py`` into a single working dashboard with four modes:

1. **Live camera** - true real-time detection streamed straight from the
   viewer's browser webcam via ``streamlit-webrtc`` (WebRTC), so it also
   works when the app is deployed remotely (Streamlit Cloud, Docker, etc.)
   and not just on the machine running the server.
2. **Smart cameras (multi)** - server-side monitoring of any number of
   RTSP/ONVIF/IP cameras defined in ``config.yaml``, tiled into a live grid.
3. **Video upload** - frame-by-frame detection over an uploaded file.
4. **Image upload** - single-frame detection for quick spot checks.

Email / SMS / alarm notifications (see ``.env.example``) fire automatically
from every mode whenever a weapon is confirmed.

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

from weapon_detector.alerts import AlertManager
from weapon_detector.cameras import MultiCameraManager
from weapon_detector.config import load_config
from weapon_detector.detector import ModelLoadError, WeaponDetector
from weapon_detector.notifications import AlarmNotifier, EmailNotifier, NotificationCenter, SmsNotifier
from weapon_detector.overlay import FPSMeter, draw_detections, draw_hud
from weapon_detector.tracker import StreakConfirmer

st.set_page_config(page_title="Real-Time Weapon Detection", page_icon="🛡️", layout="wide")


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
        "Mode", ["Live camera", "Smart cameras (multi)", "Upload video", "Upload image"], index=0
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


def main():
    st.markdown(
        "<h1 style='text-align: center;'>🛡️ Real-Time Weapon Detection System</h1>",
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
    elif mode == "Upload video":
        run_video_upload(detector, cfg, alerts)
    else:
        run_image_upload(detector, alerts)

    st.markdown("---")
    render_alert_log(cfg)


if __name__ == "__main__":
    main()
