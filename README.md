# Real-Time CCTV Incident Detection

A production-oriented, real-time CCTV incident detection platform. It
watches a live webcam, one or many RTSP/ONVIF **smart/IP cameras**, or a
recorded video file, and raises a de-duplicated alert — sound, **email**,
**SMS**, and a **physical alarm/siren trigger** — with an AI-written
incident summary, whenever something worth a human's attention happens.

It ships with weapon detection (gun/knife, custom-trained YOLOv3 model) as
the flagship use case, plus a general **zone-based rule engine** that covers
practically every other common CCTV use case out of the box - no new model
or code required to add one:

| Use case | How | Example |
|---|---|---|
| 🔫 **Weapon detection** | Whole-frame, custom-trained model | Gun/knife anywhere in view |
| 🚗 **Illegal parking** | Vehicle present in a zone too long | Car/truck parked in a fire lane for 20s+ |
| 🚷 **Restricted-area intrusion / "misbehavior"** | Person present in a zone too long | Someone loitering in a staff-only corridor |
| 👥 **Overcrowding** | Too many people in a zone at once | More than N people in a lobby |
| 🧩 **Custom** | Any object class + zone + dwell/count rule | Anything the above three primitives can express |

Each camera always watches for weapons, and can additionally watch any
number of these zone-based use cases specific to its own field of view -
add them visually in the Streamlit dashboard, no code required.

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
  detector.py       YoloDetector (cv2.dnn wrapper - correct box scaling, NMS,
                    CUDA auto-detect, thread-safe) + two model-specific subclasses:
                    WeaponDetector (custom weapon model) and ObjectDetector
                    (general-purpose COCO model: person/car/truck/bus/...)
  incidents.py      Zone/rule engine: Zone (polygon + classes + dwell/count rule),
                    ZoneMonitor (per-zone timer/state), IncidentEngine (evaluates
                    every zone for one camera) - this is what turns "detect a car"
                    into "illegal parking", "detect a person" into "restricted-area
                    intrusion" or "overcrowding", or any custom object+zone rule
  video_stream.py   Threaded, always-fresh-frame video/camera/RTSP reader; for
                    finite sources (files) every frame is delivered via
                    backpressure instead of being dropped like a live feed would be
  tracker.py        StreakConfirmer — requires N consecutive frames before alerting
  alerts.py         Cooldown de-duplication (independent per camera+incident-type),
                    snapshot saving, CSV event log, fans out to...
  notifications.py  Email (SMTP), SMS (Twilio), and alarm (webhook/MQTT) channels —
                    each non-blocking, independently optional, failure-isolated,
                    carries an incident_type ("Weapon Detected", "Illegal Parking", ...)
  ai_summary.py     Human-readable incident summary for alerts — offline template by
                    default, upgraded to an LLM (OpenAI/Anthropic) if configured
  cameras.py        Multi-camera ("smart camera") manager: one weapon model + one
                    shared object model, many RTSP/ONVIF/USB camera threads, each
                    running its own IncidentEngine for its own zones, auto-reconnect,
                    live grid compositing, check_camera_connection() for a
                    "test before you save" UX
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
                    camera management UI (add/test/discover cameras, add/remove
                    use-case zones with a visual rectangle preview), video/image
                    upload, notification settings + test-alert button
download_weights.py Fetches the weapon model (default) and/or the general object
                    model (--object-detector / --all)
config.yaml         Default runtime configuration (models, zones, cameras, alerts)
cameras.yaml.example  Example multi-camera config with a zone for each use case
.env.example        Every notification/AI secret this app understands
tests/              pytest suite covering config, tracker, alerts, notifications,
                    ai_summary, detector (both models), incidents (zone engine),
                    cameras, onvif_discovery, recording, video stream,
                    download_weights (108 tests)
```

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the trained weapon-detector weights (~246 MB, not committed to git)
python download_weights.py
#    ...and, if you want illegal parking / restricted-area / overcrowding /
#    custom zone use cases too, also grab the general object detector (~35 MB):
python download_weights.py --object-detector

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

**Seeing `SSLCertVerificationError: self-signed certificate in certificate
chain` when downloading?** You're behind a corporate proxy/VPN (Zscaler,
Netskope, Fortinet, etc.) that intercepts HTTPS with its own certificate,
which Python doesn't trust by default even though your browser does. Fix
it properly with `pip install pip-system-certs` (makes Python trust what
your OS already trusts) and re-run, or add `--insecure` to the
`download_weights.py` command as a quick (less secure) workaround. See
`python download_weights.py --help` for details.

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

## Use cases (zone-based rules): illegal parking, restricted areas, overcrowding, custom

Weapon detection looks at the whole frame. Most other CCTV use cases are
naturally about *where* something is and *for how long* - that's exactly
what the zone engine (`weapon_detector/incidents.py`) does, using a
general-purpose object detector (person/car/truck/bus/motorbike/bicycle/...)
that's completely separate from the weapon model:

* **`dwell`** mode - triggers once an object of the watched class(es) has
  been continuously present inside a polygon for `dwell_seconds`. Covers
  illegal parking, loitering, and restricted-area intrusion ("misbehavior"
  in the sense of "someone present somewhere they shouldn't be").
* **`count`** mode - triggers once at least `count_threshold` objects are
  present inside a polygon at once. Covers overcrowding / queue-length rules.

Because both primitives just need "an object class + a zone + a rule", you
get illegal parking, restricted areas, and overcrowding for free, and can
define a **custom** use case for anything else the same way (e.g. "bicycle
left in a no-bike zone for 5 minutes", "more than 3 dogs in a play area").

**Easiest way to set one up:** Streamlit dashboard -> **"Manage cameras"** ->
expand a camera's "Use cases / zones" section -> pick a use case, target
classes, dwell/count threshold, and drag four sliders to position the zone
rectangle over a live preview frame -> **"Add this zone"**. No YAML, no
polygon coordinates to guess.

**Or edit YAML directly** - each camera can have its own `zones:` list (see
[`cameras.yaml.example`](cameras.yaml.example) for one example per use case):

```yaml
cameras:
  - name: "Parking Lot"
    source: "rtsp://admin:password@192.168.1.51:554/Streaming/Channels/101"
    zones:
      - name: "Fire Lane - No Parking"
        use_case: "illegal_parking"
        polygon: [[0.1, 0.5], [0.9, 0.5], [0.9, 0.95], [0.1, 0.95]]  # normalized 0-1 coords
        classes: ["car", "truck", "bus", "motorbike"]
        mode: "dwell"
        dwell_seconds: 20.0
```

Each zone gets fully independent alerting: its own cooldown, its own
`incident_type` label ("Illegal Parking", "Restricted Area Intrusion",
"Overcrowding", or your custom zone's name) in the CSV log, snapshots,
clips, email/SMS subject line, and AI summary - so an ongoing parking
violation on one camera can never suppress or be confused with a weapon
alert on the same or a different camera.

You'll need the general object detector for this (separate, smaller model
from the weapon detector): `python download_weights.py --object-detector`.

**What this doesn't cover:** fine-grained behavior recognition (e.g.
distinguishing an actual fight from two people talking, or a fall from
someone bending down) needs a specialized action-recognition model looking
at motion/pose over time, not just object presence. The architecture has a
clear extension point for that (add another detector + a new rule type in
`incidents.py`) if/when you have such a model; the zone engine here covers
everything expressible as "where" and "how long/many", which is most of
what a rule-based CCTV system watches for in practice.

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
- `cameras` — list of `{name, source, location, zones}` for multi-camera
  monitoring; falls back to the single `source`/`zones` fields when empty.
- `zones` — list of `{name, use_case, polygon, classes, mode, dwell_seconds |
  count_threshold}` for illegal parking / restricted area / overcrowding /
  custom use cases (single-camera mode; use per-camera `zones:` for multi-camera).
- `ai_incident_summary` — write alert text with an LLM when configured,
  otherwise use the built-in offline template.
- `record_clips` / `clip_pre_seconds` / `clip_post_seconds` / `clip_dir` —
  save a short pre/post-event `.mp4` per alert (CCTV-style video evidence).
- `object_weights_path` / `object_config_path` / `object_classes_path` /
  `object_confidence_threshold` — the general object detector that powers
  zone-based use cases; only loaded if at least one zone is configured.

## Models

Two independent models, each optional except the first:

1. **Weapon detector** - the bundled `yolov3_testing.cfg` defines a
   single-class (`Weapon`) YOLOv3 network trained by the original project
   author; `download_weights.py` fetches the matching
   `yolov3_training_2000.weights`. If you'd rather train your own (e.g. to
   add a `Knife` class, improve recall, or use a lighter backbone), point
   `weights_path` / `config_path` at your own files.
2. **General object detector** - a standard YOLOv3-tiny model trained on
   COCO (80 classes: person, car, truck, bus, motorbike, bicycle, ...),
   fetched with `download_weights.py --object-detector`. Powers every
   zone-based use case. Swap in `object_weights_path` / `object_config_path`
   for a different/better general detector (e.g. YOLOv8) if you want higher
   accuracy - `weapon_detector.detector.ObjectDetector` works with any
   Darknet-format network `cv2.dnn` can load.

Both are loaded independently, so weapon detection keeps working even if the
object detector is never downloaded/configured (and vice versa).

## Testing

```bash
pip install -r requirements.txt
python download_weights.py --all   # a few tests are skipped without this
pytest -v
```

108 tests cover config resolution, streak confirmation, alert cooldown/logging
(including independent cooldowns per incident type), notification channels
(email/SMS/alarm — using mocked/local servers, never real credentials or
network calls), AI-summary fallback behavior, both detectors (including a
regression test for the legacy box-scaling bug), the zone/rule engine
(dwell and count modes, re-arming, polygon containment), ONVIF WS-Discovery
message building/parsing, event clip recording, the threaded video reader
(including a regression test ensuring file sources deliver every frame
instead of racing ahead and dropping most of them), the weights-download
script (SSL-error detection, `--insecure` flag wiring - see the
troubleshooting note above), and multi-camera concurrency (including a
regression test ensuring a single shared model stays correct when driven
by multiple camera threads at once — `cv2.dnn.Net` is not thread-safe by
default, which is exactly the kind of
bug that only shows up under real multi-camera load).

## Responsible use

This is a decision-support tool, not an autonomous security system. Detection
models can miss things (false negatives) and misfire on look-alike objects
(false positives) - for zone-based use cases in particular, get the polygon
placement and dwell/count thresholds right for your actual camera angle
before relying on them (use "Preview zone on camera" in the dashboard).
Always keep a trained human in the loop before acting on an alert —
including alerts that trigger email/SMS/a physical siren — and evaluate
accuracy on footage representative of your real deployment (lighting,
camera angle, distance, camera brand/codec) before relying on it. Treat
SMS/email recipients and any alarm webhook as part of your incident response
process, not a replacement for it.

## Sample assets

[`sample_media/`](sample_media/) contains sample images/videos useful for
manually exercising both the CLI and the web app: armed/unarmed scenes for
weapon detection, and `cctv.mp4` (cars, bicycles, and a person on a street)
for trying out the zone-based use cases.
