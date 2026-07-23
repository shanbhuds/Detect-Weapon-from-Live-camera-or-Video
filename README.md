# Real-Time Weapon Detection

A production-oriented, real-time weapon (gun/knife) detection system built on
a custom-trained YOLOv3 model. It watches a live webcam, one or many
RTSP/ONVIF **smart/IP cameras**, or a recorded video file, draws bounding
boxes around detected weapons, and raises a de-duplicated alert — sound,
**email**, **SMS**, and a **physical alarm/siren trigger** — with an
AI-written incident summary, whenever a weapon is confirmed across multiple
consecutive frames.

This repository used to contain ~20 ad-hoc, overlapping prototype scripts
(`app.py`, `app_6_10_22.py`, `weapon_detection.py`, `st_app.py`, ...) written
while experimenting in notebooks. They've been consolidated into the single,
tested package below; the originals are preserved for reference in
[`legacy/`](legacy/README.md).

## What was actually wrong with the old code

The prototypes shared the same handful of bugs, which meant weapon alerts
essentially never fired correctly and boxes were drawn in the wrong place:

| Bug | Where | Fix |
|---|---|---|
| Boxes rescaled with a hard-coded `512x512` instead of the real frame size | `app.py`, `weapon_detection.py`, `web_app.py`, ... | `detector.py` scales by the actual frame `width`/`height` |
| `if indexes == 0:` to check "any detection" — always false/ambiguous depending on OpenCV version | almost every script | Proper `len(detections) > 0` semantics via a typed `Detection` list |
| `os.system(sound)` called **inside** the capture loop — blocks the whole video feed on every detection | `app_16.py`, `weapon_detection.py` | Sound plays on a background thread in `alerts.py` |
| No cooldown — an alert (and a snapshot, and a sound) fired on *every single frame* a weapon was visible | all scripts | `AlertManager` cooldown + `StreakConfirmer` |
| Synchronous `cap.read()` in the same loop as inference — frames queue up, feed lags behind real time | all scripts | `VideoStream` reads on a dedicated thread and always serves the newest frame |
| Hard-coded Windows paths (`C:/Users/103077/...`) | several scripts | Cross-platform config with sane defaults |
| Silent crash if the `.weights` file was missing | all scripts | Clear `ModelLoadError` with setup instructions |

## Architecture

```
weapon_detector/
  config.py        Typed AppConfig (YAML + CLI overrides), cross-platform paths
  detector.py       YOLOv3 wrapper (cv2.dnn) — correct box scaling, NMS, CUDA auto-detect,
                    thread-safe (a shared model can serve multiple cameras concurrently)
  video_stream.py   Threaded, always-fresh-frame video/camera/RTSP reader
  tracker.py        StreakConfirmer — requires N consecutive frames before alerting
  alerts.py         Cooldown de-duplication, snapshot saving, CSV event log, fans out to...
  notifications.py  Email (SMTP), SMS (Twilio), and alarm (webhook/MQTT) channels —
                    each non-blocking, independently optional, failure-isolated
  ai_summary.py     Human-readable incident summary for alerts — offline template by
                    default, upgraded to an LLM (OpenAI/Anthropic) if configured
  cameras.py        Multi-camera ("smart camera") manager: one model, many RTSP/ONVIF/
                    USB camera threads, auto-reconnect, live grid compositing,
                    check_camera_connection() for a "test before you save" UX
  onvif_discovery.py  WS-Discovery network scan to auto-find ONVIF CCTV cameras/NVRs,
                    plus an optional full ONVIF stream-URI lookup
  recording.py      ClipRecorder — pre/post-event .mp4 recording (video evidence,
                    not just a snapshot), one instance per camera
  overlay.py        Bounding-box drawing, FPS meter, alert banner
  cli.py            Real-time desktop app for a single camera (OpenCV window)
multi_camera_app.py Real-time desktop app for many cameras at once (grid view)
discover_cameras.py CLI: scan the local network for ONVIF cameras, print a
                    ready-to-paste cameras: YAML block
streamlit_app.py    Real-time web dashboard: live browser webcam, multi-camera grid,
                    camera management UI (add/test/discover), video/image upload,
                    notification settings + test-alert button
download_weights.py One-time fetch of the trained .weights file
config.yaml         Default runtime configuration (cameras, thresholds, alert toggles)
cameras.yaml.example  Example multi-camera / RTSP URL configuration
.env.example        Every notification/AI secret this app understands
tests/              pytest suite covering config, tracker, alerts, notifications,
                    ai_summary, detector, cameras, onvif_discovery, recording,
                    video stream (60 tests)
```

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the trained model weights (~246 MB, not committed to git)
python download_weights.py

# 3a. Run the real-time desktop app against your webcam
python -m weapon_detector.cli --source 0

#     ...or against a video file
python -m weapon_detector.cli --source sample_media/pistol.mp4

# 3b. Or launch the web dashboard (live browser webcam, multi-camera grid, upload modes)
streamlit run streamlit_app.py

# 3c. Or monitor several smart/IP cameras at once (grid view)
python multi_camera_app.py --config config.yaml
```

Desktop app controls: `q` to quit, `p` to pause/resume, `s` to save a manual
snapshot.

## CCTV / smart camera integration

Point the system at real CCTV/IP cameras instead of (or alongside) a webcam.
There are three ways to add one:

1. **UI (easiest)** — in the Streamlit dashboard, open **"Manage cameras"**:
   fill in the camera's IP/credentials/stream path (or paste a raw RTSP/HTTP
   URL), click **"Test connection"** to confirm it actually connects and
   preview a frame before saving, then **"Save camera"** — it's written into
   `config.yaml` for you, no YAML editing required.
2. **Auto-discovery** — if this app runs on the same network as your
   cameras/NVR (most CCTV setups; not a typical cloud VM), run:

   ```bash
   python discover_cameras.py                       # find ONVIF cameras via WS-Discovery
   python discover_cameras.py --username admin --password secret  # also fetch each RTSP stream URI
   ```

   or use **"Discover ONVIF cameras on this network"** in the "Manage
   cameras" page. It prints a ready-to-paste `cameras:` YAML block.
3. **Manual YAML** — add entries directly under `cameras:` in `config.yaml`;
   see [`cameras.yaml.example`](cameras.yaml.example) for the full format and
   common RTSP URL patterns by brand (Hikvision, Dahua, Reolink, generic
   ONVIF), and `weapon_detector.cameras.build_rtsp_url()` to construct one
   without hand-rolling credential escaping:

   ```yaml
   cameras:
     - name: "Front Entrance"
       source: "rtsp://admin:password@192.168.1.50:554/Streaming/Channels/101"
       location: "Main entrance"
     - name: "Parking Lot"
       source: "rtsp://admin:password@192.168.1.51:554/Streaming/Channels/101"
   ```

Then run `python multi_camera_app.py` or pick **"Smart cameras (multi)"** in
the Streamlit dashboard. A single loaded model serves every camera
concurrently (each camera gets its own thread, is safe to run inference on
concurrently, and auto-reconnects if the stream drops), and alerts are
labeled with whichever camera saw the weapon.

### Video evidence (event clip recording)

CCTV review usually needs more than a single JPEG. Set `record_clips: true`
in `config.yaml` (or pass `--record-clips` to `weapon_detector.cli`) to also
save a short `.mp4` per alert — a rolling few seconds *before* the weapon was
confirmed plus a few seconds *after* — under `data/clips/`. Tune
`clip_pre_seconds` / `clip_post_seconds` to taste. This runs entirely
in-process (no extra service), one recorder per camera.

## Alerts: email, SMS, and a physical alarm

Every alert channel is optional, independently toggled, and never blocks
detection or crashes the app if misconfigured or unreachable:

1. Copy `.env.example` to `.env` and fill in only the channels you want (on
   Cursor Cloud Agents, set these under **Dashboard → Secrets** instead — see
   `.env.example` for the full variable list). Credentials never live in
   `config.yaml`, which is committed to git.
2. Flip the matching toggle in `config.yaml` (`enable_email_alert`,
   `enable_sms_alert`, `enable_alarm_trigger`) or in the Streamlit sidebar.
3. Use **"Send test alert"** in the sidebar (or
   `NotificationCenter.send_test_alert()`) to verify wiring before relying on
   it — it fires a harmless test message on every configured channel.

| Channel | Backend | Notes |
|---|---|---|
| Email | Any SMTP server (Gmail, Outlook, SES, self-hosted) | Snapshot image attached automatically |
| SMS | [Twilio](https://www.twilio.com/) | Supports multiple recipients |
| Alarm | HTTP webhook and/or MQTT publish | Wire to a smart plug, siren, relay, Home Assistant automation, IFTTT, ESPHome/Tasmota device, or anything else that accepts a callback |

Each confirmed detection is also written through
[`ai_summary.py`](weapon_detector/ai_summary.py) into a short, human-readable
incident description (severity + camera + confidence + guidance to verify
before acting) that's used as the email/SMS/webhook message body. This is a
deterministic offline template by default; set `OPENAI_API_KEY` or
`ANTHROPIC_API_KEY` to have an LLM write a more natural version instead — it
silently falls back to the template on any API error, so a flaky provider
can never break alerting.

## Configuration

Everything is controlled by [`config.yaml`](config.yaml) and can be
overridden per-run from the CLI, e.g.:

```bash
python -m weapon_detector.cli \
  --source rtsp://camera.local/stream \
  --confidence 0.6 \
  --resize-width 800 \
  --no-sound
```

Key options:

- `confidence_threshold` / `nms_threshold` — detection sensitivity vs. noise.
- `consecutive_frames_to_confirm` — how many consecutive frames must contain
  a weapon before an alert fires (reduces single-frame false positives).
- `alert_cooldown_seconds` — minimum time between two alerts.
- `process_every_n_frames` — skip frames to trade accuracy for throughput on
  slower hardware.
- `use_cuda` — automatically falls back to CPU if the OpenCV build/GPU
  doesn't support CUDA.
- `enable_email_alert` / `enable_sms_alert` / `enable_alarm_trigger` — turn
  each notification channel on (credentials come from the environment, see
  above).
- `cameras` — list of `{name, source, location}` for multi-camera monitoring;
  falls back to the single `source` field when empty.
- `ai_incident_summary` — write alert text with an LLM when configured,
  otherwise use the built-in offline template.
- `record_clips` / `clip_pre_seconds` / `clip_post_seconds` / `clip_dir` —
  save a short pre/post-event `.mp4` per alert (CCTV-style video evidence).

## Model

The bundled `yolov3_testing.cfg` defines a single-class (`Weapon`) YOLOv3
network trained by the original project author. `download_weights.py` fetches
the matching `yolov3_training_2000.weights` file. If you'd rather train your
own detector (e.g. to add a `Knife` class, improve recall, or use a lighter
backbone such as YOLOv3-tiny/YOLOv8), point `weights_path` / `config_path` in
`config.yaml` at your own files — everything else in the pipeline is
model-agnostic as long as it's a Darknet-format network OpenCV's `cv2.dnn`
can load.

## Testing

```bash
pip install -r requirements.txt
python download_weights.py   # a few tests are skipped without this
pytest -v
```

60 tests cover config resolution, streak confirmation, alert cooldown/logging,
notification channels (email/SMS/alarm — using mocked/local servers, never
real credentials or network calls), AI-summary fallback behavior, the
detector (including a regression test for the legacy box-scaling bug),
ONVIF WS-Discovery message building/parsing, event clip recording, the
threaded video reader, and multi-camera concurrency (including a regression
test ensuring a single shared model stays correct when driven by multiple
camera threads at once — `cv2.dnn.Net` is not thread-safe by default, which
is exactly the kind of bug that only shows up under real multi-camera load).

## Responsible use

This is a decision-support tool, not an autonomous security system. Detection
models can miss weapons (false negatives) and misfire on look-alike objects
(false positives). Always keep a trained human in the loop before acting on
an alert — including alerts that trigger email/SMS/a physical siren — and
evaluate accuracy on footage representative of your real deployment
(lighting, camera angle, distance, camera brand/codec) before relying on it.
Treat SMS/email recipients and any alarm webhook as part of your incident
response process, not a replacement for it.

## Sample assets

[`sample_media/`](sample_media/) contains sample images/videos (armed and
unarmed scenes) useful for manually exercising both the CLI and the web app.
