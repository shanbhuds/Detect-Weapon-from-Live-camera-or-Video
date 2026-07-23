# Real-Time Weapon Detection

A production-oriented, real-time weapon (gun/knife) detection system built on
a custom-trained YOLOv3 model. It watches a live webcam, an RTSP/IP camera
stream, or a recorded video file, draws bounding boxes around detected
weapons, and raises a de-duplicated alert (sound + snapshot + logged event)
when a weapon is confirmed across multiple consecutive frames.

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
  config.py      Typed AppConfig (YAML + CLI overrides), cross-platform paths
  detector.py     YOLOv3 wrapper (cv2.dnn) — correct box scaling, NMS, CUDA auto-detect
  video_stream.py Threaded, always-fresh-frame video/camera/RTSP reader
  tracker.py      StreakConfirmer — requires N consecutive frames before alerting
  alerts.py       Non-blocking sound alert (cooldown), snapshot saving, CSV event log
  overlay.py      Bounding-box drawing, FPS meter, alert banner
  cli.py          Real-time desktop app (OpenCV window)
streamlit_app.py  Real-time web dashboard (live browser webcam, video/image upload)
download_weights.py  One-time fetch of the trained .weights file
config.yaml       Default runtime configuration
tests/            pytest suite covering config, tracker, alerts, detector, video stream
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

# 3b. Or launch the web dashboard (live browser webcam + upload modes)
streamlit run streamlit_app.py
```

Desktop app controls: `q` to quit, `p` to pause/resume, `s` to save a manual
snapshot.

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

## Responsible use

This is a decision-support tool, not an autonomous security system. Detection
models can miss weapons (false negatives) and misfire on look-alike objects
(false positives). Always keep a trained human in the loop before acting on
an alert, and evaluate accuracy on footage representative of your real
deployment (lighting, camera angle, distance) before relying on it.

## Sample assets

[`sample_media/`](sample_media/) contains sample images/videos (armed and
unarmed scenes) useful for manually exercising both the CLI and the web app.
