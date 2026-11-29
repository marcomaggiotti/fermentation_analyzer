# Fermentation Bubble Analyzer

A web app that **detects, counts and tracks the gas bubbles** in a video of a fermenting
liquid (beer, wine, cider, kombucha, a sparkling drink…) and turns them into measurements:
bubble production rate, sizes, rise velocities, nucleation sites, CO₂ flux and bubble
hydrodynamics.

Detection runs on [detect_image_engine](https://github.com/marcomaggiotti/detect_image_engine):
the built-in bubble detector is an engine backend, the analysis calls the engine's
`DetectionService`, and any engine model, such as a YOLO network fine-tuned on bubbles,
can replace the built-in detector without code changes.

![Results: counts, gas release, size, motion and hydrodynamics](docs/results.jpg)

## Quick start

Python 3.10 or newer, and [Git](https://git-scm.com/downloads) (pip fetches the detection
engine from GitHub).

Linux / macOS:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m uvicorn fermentation_analyzer.web.app:app --port 8080
```

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m uvicorn fermentation_analyzer.web.app:app --port 8080
```

Calling `python -m uvicorn` rather than `uvicorn` works even when pip's script folder is
not on the PATH, which is the default with the Microsoft Store Python. In PyCharm, select
`.venv` as the project interpreter and its terminal will use it.

Open http://localhost:8080, click **Use a demo video** (a synthetic fermentation with known
ground truth) or drop your own video, then:

1. **Set up**: drag the region to analyse, click to place the counting line, and calibrate
   the scale by clicking the two ends of something of known length. **Test detection**
   shows what the detector finds on the current frame.
2. **Analyse**: detection, tracking and measurement run in the background with a progress bar.
3. **Explore**: summary figures, the tracked video frame by frame, a trajectory map,
   charts, a nucleation-site table and a per-bubble table. **Outline** draws each bubble's
   detected **contour**, its fitted ellipse, or nothing.
4. **Export video**: every analysed frame with the drawings (outlines, numbers, paths,
   region, counting line, time and count) as an H.264 MP4 that plays in browsers, Windows,
   macOS, PowerPoint and phones. It is drawn as the viewer shows it, at the original size
   or downscaled.
5. **Recompute**: change the scale, capture fps, counting line, tracking or liquid
   properties. The stored detections are reused, so this takes a fraction of a second.
6. **Download**: per-bubble CSV, per-detection CSV, full JSON, and a YOLO training set.

The **Synthetic training images** card at the bottom makes labelled bubble images for
training a detection model ([below](#synthetic-training-images)).

Command line, without the web app:

```bash
python -m fermentation_analyzer.cli analyze my_video.mp4 --px-per-mm 12.5 --out results/ --annotated-video
python -m fermentation_analyzer.cli training-set bubbles-synthetic.zip --images 2000 --size 640x480
python -m fermentation_analyzer.cli demo-video demo.mp4 --duration 10
python -m fermentation_analyzer.cli serve --port 8080
```

`--annotated-video` also writes `results/annotated.mp4` (`--outline contour|ellipse|none`).

(`fermentation-analyzer …` is the same command when pip's script folder is on the PATH.)

## How it uses detect_image_engine

```
 video ──► frames (ROI crop, downscale) ──► engine DetectionService ──► detections per frame
                                                   │  Detector interface
                     ┌─────────────────────────────┼──────────────────────────────┐
           OpenCVBubbleDetector          engine backend in-process       RemoteEngineDetector
           (built in, no training)       ultralytics / torchvision       POST {url}/v1/detect
                                         e.g. YOLO fine-tuned on bubbles
                                                   │
 detections ──► tracker (flow prior + Hungarian) ──► tracks ──► metrics ──► web UI / CSV / JSON
```

| Detector (in the UI: *Model*) | When to use it |
| --- | --- |
| **Built-in bubble detector** (`opencv`) | Works out of the box. Subtracts the temporal median frame (static camera; only moving bubbles) or a local background (also finds bubbles stuck to the glass). Then it thresholds the contrast at *n* robust noise sigmas, fills bubble rims, splits touching bubbles, and measures sub-pixel centroids and moment-based sizes. |
| **Engine model in-process** (`engine`) | A detect_image_engine backend and weights, e.g. `ultralytics` + `runs/bubbles-v1/weights/best.pt`. Needs `pip install -e ".[yolo]"`. |
| **Remote engine** (`remote`) | A running detect_image_engine service. Raise its `DETECT_MAX_DETECTIONS` (100 by default) for dense bubble streams. |

The built-in detector is a regular engine backend, so the engine can serve it with
configuration alone:

```bash
DETECT_BACKEND=fermentation_analyzer.detection.opencv_bubbles:OpenCVBubbleDetector \
DETECT_MODEL_WEIGHTS="opencv-bubbles?min_diameter=3&max_diameter=60" \
DETECT_TARGET_CLASSES=bubble DETECT_MAX_DETECTIONS=2000 DETECT_LAB_ENABLED=false \
uvicorn app.main:app
```

The web app also mounts the engine's API with this detector at `/engine`
(`POST /engine/v1/detect`, page at `/engine/ui/`) for single images.

### From the built-in detector to a fine-tuned YOLO model

**Download → YOLO training set** writes the analysed frames with the *tracked* bubbles as
labels (one-frame noise is left out) in the layout the engine's `training/prepare.py`
expects. Correct the labels, then in a checkout of detect_image_engine:

```bash
python -m training.prepare --source bubbles-dataset/ --out datasets/bubbles
python -m training.finetune --data datasets/bubbles/dataset.yaml --base yolo11n.pt \
    --epochs 80 --name bubbles-v1
```

Then pick **Engine model in-process** with weights `runs/bubbles-v1/weights/best.pt`.
A trained model helps with foam, cloudy liquids, uneven lighting or a moving camera,
where background subtraction struggles. Small bubbles need a larger input size (`--imgsz 960`).

### Synthetic training images

**Generate training set** (web page, bottom card), the `training-set` command or
`POST /api/training-sets` produces bubble images with **exact** labels, because they come
from the simulation itself. The output is a ready Ultralytics dataset:

```
dataset.yaml  classes.txt  README.txt  scenes.json
images/train/*.jpg  labels/train/*.txt   images/val/*.jpg  labels/val/*.txt
```

Each scene is randomised, so a model learns bubbles rather than one video:

- **Liquid:** colour (amber, pale, dark beer, red and white wine, cider, kombucha, clear),
  brightness, haze.
- **Glass:** shading and reflections.
- **Bubbles:** rim darkness, highlight and core brightness, sizes within your pixel range,
  density (nucleation trains and free bubbles), overlaps.
- **Camera:** defocus, sensor noise, flicker and JPEG quality.
- **Labels:** bubbles cut by the image edge are labelled when at least 40% is visible.
- **Empty images** (5% by default) teach what is not a bubble.
- **Train / validation:** split by scene, so validation shows how the model generalises.

Train with the engine, in a checkout of detect_image_engine:

```bash
python -m training.finetune --data bubbles-synthetic/dataset.yaml --base yolo11n.pt \
    --epochs 60 --name bubbles-syn
```

Then continue from `runs/bubbles-syn/weights/best.pt` on a few hundred of your own frames
(**YOLO training set** download, corrected). Synthetic pre-training plus a little real
data usually beats either alone.

## What is measured

Lengths are in mm once a scale is set (px otherwise). Each value is also available per
bubble in the CSV.

| Setup: region, counting line, scale, detection test | Trajectory map: paths coloured by rise velocity, nucleation sites |
| --- | --- |
| ![Setup](docs/setup.jpg) | ![Trajectory map](docs/trajectories.jpg) |

![Charts](docs/charts.jpg)

| Group | Characteristic | Definition |
| --- | --- | --- |
| **Count & activity** | Bubbles counted | Tracks lasting at least *min track length* frames; split into *moving* and *attached* (stuck to the glass, net displacement < 1 diameter). |
| | New bubbles / s | Tracks that start during the clip, whether they nucleated in view or entered through an edge. |
| | Line crossings / s | Bubbles crossing the counting line upwards: the most robust activity rate (each bubble counts once). |
| | In view per frame | Tracked bubbles per frame: mean, max, time series. |
| | Activity trend | Change of the crossing rate over the clip, %/min (clips ≥ 20 s). |
| **Gas release** | Gas flux | Σ volume of the bubbles crossing the line / time → mL/min. |
| | CO₂ released | Gas flux × CO₂ density at the set temperature and pressure (ideal gas) → mg/min. |
| | Sugar fermented | CO₂ × 180.16 / (2 × 44.01) (C₆H₁₂O₆ → 2 C₂H₅OH + 2 CO₂), mg/min. An estimate for the observed region only. |
| | Void fraction | Projected bubble area / region area (gas hold-up seen by the camera). |
| | Number density | Bubbles in view per cm² of region. |
| **Size & shape** | Diameter | Area-equivalent √(w·h) per bubble (median over its track); mean, p10/p50/p90, **Sauter mean d₃₂** = Σd³/Σd² (the size that matters for mass transfer), d₄₃. |
| | Volume | Axisymmetric ellipsoid π/6·w²·h. |
| | Aspect ratio | w/h: 1 = sphere, > 1 = flattened (ellipsoidal regime). |
| | Growth while rising | d(diameter)/dt along the track: CO₂ diffusing in from the supersaturated liquid, plus decompression. |
| **Motion** | Rise velocity | Linear fit of the vertical position vs time per bubble; mean, median, p90, distribution. |
| | Acceleration | Quadratic fit; positive right after detachment. |
| | Lateral drift, straightness | Mean horizontal velocity; net / travelled distance. |
| | Wobble | Amplitude and frequency of the lateral oscillation of larger bubbles (zig-zag / spiral paths). |
| | Residence time | Time each bubble stays in the region. |
| | Velocity–size law | Fit v = a·dᵇ over all bubbles. |
| | Profiles along the height | Median rise velocity and diameter vs height: acceleration zone, growth. |
| **Nucleation** | Sites | Births inside the region clustered by position. Per site: bubbles, emission frequency (Hz), interval CV (bubble-train regularity), mean size. Sites are where CO₂ leaves the liquid: fibres, scratches, yeast and protein aggregates. |
| | Origin & fate | Present at start / nucleated / entered from an edge; exited top / side / bottom / vanished in view (dissolved, merged, out of focus) / still in view. |
| **Hydrodynamics** | Reynolds, Eötvös, Weber numbers | From diameter, velocity and the liquid's density, viscosity and surface tension; shape regime (spherical / ellipsoidal / cap). |
| | Drag coefficient | From the force balance of a bubble rising steadily. |
| | Measured / model velocity | Ratio to the terminal velocity of the Tomiyama (1998) correlation for a contaminated liquid. Proteins and polyphenols make the bubble interface rigid. The *pure liquid* curve is also plotted. |
| | Effective viscosity *(experimental)* | The viscosity that best explains the measured velocities of the small, viscous-regime bubbles. |

### Characteristics proposed for later

- **Foam head**: height and collapse rate of the foam layer at the surface (vigour, protein content).
- **Coalescence and break-up events**: two tracks merging into a larger one, or one splitting.
- **Long-term monitoring**: time-lapse clips over days, with a fermentation curve
  (Gompertz / logistic fit of the CO₂ rate) to estimate lag phase, peak activity and end of fermentation.
- **Fusion with other sensors**: hydrometer / gravity readings (Tilt, iSpindel),
  temperature, airlock bubble counts (audio), pressure in closed fermenters.
- **Depth**: a second camera (stereo) or a narrow light sheet, so that volumes and fluxes
  are per volume of liquid rather than per projected area.
- **Bubble surface quality**: rim contrast and shape oscillations as an indicator of surfactants (foam stability).

## Accuracy

The synthetic videos (`fermentation_analyzer/synthetic.py`) have exact ground truth.
Bubbles rise at the Tomiyama terminal velocity, grow, wobble, accelerate after detaching
and overlap. The scene adds an amber liquid, a glass reflection, dirt specks, noise and
flicker. 8-second clips at 640×480, 60 fps:

| Scene | Bubbles (truth) | Line crossings | Mean rise velocity | Median diameter | Sites |
| --- | --- | --- | --- | --- | --- |
| 5 sites, ~14 in view | 270 (269) | 259 (259) | 65.9 (66.0) mm/s | 0.589 (0.607) mm | 5 / 5 |
| 8 sites, ~26 in view | 587 (583) | 560 (563) | 70.7 (70.9) mm/s | 0.737 (0.743) mm | 8 / 8 |

Analysis runs at about 130 frames/s at this size on one CPU core. The tests
(`pytest`) check these figures on a 3-second clip.

## Filming tips and limits

- **Tripod, fixed exposure and focus.** The default background mode assumes a static camera.
- **Back-light the vessel** (a diffuse LED panel behind it): bubbles get dark rims and
  sharp edges. Avoid reflections of windows on the glass.
- **Frame rate**: a bubble should move less than its own diameter (or less than half the
  spacing in a bubble train) between frames. Use slow motion for fast or small bubbles,
  and enter the real capture fps (phone slow-motion files often play back at 30 fps).
- **Scale**: film a ruler or measure the vessel's width, then use *Calibrate*.
- **Region**: leave out the foam, labels and vessel edges.
- What a single camera sees is a projection: overlapping bubbles at different depths can
  merge, and the gas flux is for the bubbles in view, not the whole vessel. Compare runs
  filmed the same way rather than reading the absolute numbers as vessel totals.

## API

Interactive docs at `/docs`. Main endpoints:

| Method | Path | |
| --- | --- | --- |
| `POST` | `/api/videos` | Upload (multipart field `file`) |
| `POST` | `/api/videos/demo?duration_s=6` | Generate a synthetic demo video |
| `GET` | `/api/videos/{id}/frame?index=` | One frame (JPEG) |
| `POST` | `/api/videos/{id}/preview` | Detect on one frame: `{"frame": 60, "params": {...}}` |
| `POST` | `/api/jobs` | Start an analysis: `{"video_id": "...", "params": {...}}` |
| `GET` | `/api/jobs/{id}` | Status and progress |
| `GET` | `/api/jobs/{id}/result` | Full result (summary, series, timeline, histograms, profiles, sites, tracks) |
| `POST` | `/api/jobs/{id}/reanalyze` | New scale / timing / tracking / liquid on the stored detections |
| `GET` | `/api/jobs/{id}/frames/{step}.jpg` | Annotated frame (`outline=contour\|ellipse\|none`, `trail`, `labels`, `untracked`) |
| `GET` | `/api/jobs/{id}/trajectories.jpg` | Trajectory map |
| `GET` | `/api/jobs/{id}/export/{tracks.csv, detections.csv, result.json, yolo_dataset.zip}` | Downloads |
| `POST` | `/api/jobs/{id}/video` | Render the annotated video: `{"outline": "contour", "trail": 20, "labels": true, "untracked": false, "hud": true, "guides": true, "max_width": 1920}` |
| `GET` | `/api/jobs/{id}/video`, `/api/jobs/{id}/video/file` | Export progress; the video file (`?download=true` to save it) |
| `POST` | `/api/training-sets` | Generate synthetic training images (`TrainingSetOptions`) |
| `GET` | `/api/training-sets/{id}`, `/api/training-sets/{id}/file` | Progress; the dataset zip |

`params` is an `AnalysisParams` object (`fermentation_analyzer/params.py`). Any field left
out takes its default: `roi`, `counting_line_y`, `calibration`, `detector`, `sampling`,
`tracking`, `liquid`.

## Configuration

| Variable | Default | |
| --- | --- | --- |
| `FERMENT_DATA_DIR` | `data` | Uploaded videos and analyses |
| `FERMENT_MAX_UPLOAD_MB` | `2048` | Upload limit |
| `FERMENT_WORKERS` | `1` | Analyses running at the same time |
| `FERMENT_ENGINE_URL` | `http://localhost:8000` | Default URL for the remote engine |
| `FERMENT_MOUNT_ENGINE` | `true` | Serve the engine API at `/engine` |
| `FERMENT_CORS_ORIGINS` | – | Comma-separated origins |

## Docker

```bash
docker build -t fermentation-analyzer .
docker run -p 8080:8080 -v "$PWD/data:/data" fermentation-analyzer
```

## Code structure

```
fermentation_analyzer/
  detection/        opencv_bubbles.py (engine backend, returns contours), remote.py, factory.py
  video.py          probing, sequential frame sampling, temporal-median background
  tracking.py       flow estimate (displacement histogram) + constant-velocity Hungarian tracker
  metrics.py        per-bubble and aggregate characteristics, nucleation sites, timeline, profiles
  physics.py        Reynolds / Eötvös / drag, Tomiyama terminal velocity, CO₂ density, viscosity fit
  pipeline.py       video → stored detections (+ contours) → tracks → metrics
  outlines.py       bubble contours stored next to the detections
  render.py         annotated frames (contour / ellipse), trajectory map
  video_export.py   annotated video: ffmpeg H.264 (imageio-ffmpeg), OpenCV fallback
  synthetic.py      synthetic fermentation scenes and videos with ground truth
  training_data.py  randomised synthetic training images with exact YOLO labels
  export.py         CSV, YOLO dataset from an analysis
  jobs.py           videos, analysis jobs, exports and training sets on disk (background threads)
  web/              FastAPI app and the single-page UI (vanilla JS, Chart.js vendored)
  cli.py
tests/              detector, tracker, physics, pipeline vs ground truth, outlines, video export,
                    training data, API, remote engine
```

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

Note: the engine's `app.main` builds a default app on import with its lab enabled, and
the lab imports the engine's `training` package, which its `pyproject.toml` does not
install. This project sets `DETECT_LAB_ENABLED=false` before importing it.

Chart.js 4.4.1 (MIT) is vendored in `web/static/vendor/` so the app works offline.
