# Calibration-Aware Safety Events

**How much does a sloppy camera calibration change the safety alarms, and how does that compare with detection and tracking errors?**

Camera-based safety rules are written in meters ("stay 1.5 m apart", "don't enter this area"), but a camera only sees pixels. A planar homography *H*, estimated from four hand-picked image-to-floor correspondences, converts foot pixels to ground-plane positions. Deployed systems treat *H* as exact. This project measures how calibration error propagates to **event-level** precision, recall, and F1 for three event types (zone entry, dwell, proximity), and compares it with the errors introduced by off-the-shelf detectors and trackers.

Course project for PRCV (CS 5330), Northeastern University.
Dhanya Kini Bailoor and Tejaswini Sarikonda.

**Live demo:** https://safety-demo-385602882375.us-east1.run.app
Streamlit app hosted on Google Cloud Run (Docker container). The first load can take 10–30 s while a container starts. See [Deployment](#deployment-docker--google-cloud-run).

## Quick demo (no dataset needed)

```bash
python demo.py
```

Runs pretrained YOLO11n (no training; weights download automatically on first use) on two committed C1 frames under `demo/`, maps foot points with the true homography *H\**, applies a 1° pitch bump, and writes side-by-side camera / bird's-eye figures to `demo_output/`. For the full interactive demo (needs the WILDTRACK download), use `streamlit run app/demo.py`.

The same app is also hosted online, with nothing to install: [live demo](https://safety-demo-385602882375.us-east1.run.app).

---

## Status

The full pipeline is built and verified on WILDTRACK camera **C1**, and the calibration study is repeated on camera **C6**:

```
video → detection → tracking → foot point → homography → event logic → scoring
```

Completed experiments:

1. Calibration sweep on ground-truth tracks (5 noise levels × 200 trials).
2. Detection (YOLO11n, YOLO11x) and tracking (ByteTrack, DeepSORT), scored on the ground plane.
3. A perception error budget: foot points, detector vs tracker, and boundary effects.
4. Event F1 on predicted tracks under perfect calibration.
5. Calibration sweep on predicted tracks (5 models × 5 noise levels × 100 trials).
6. Mitigations: more calibration points (4, 6, 8, 12) and RANSAC against a badly clicked point.
7. Calibration layouts: where the points are placed.
8. Camera bump: small rotations after calibration (pitch, yaw, roll).
9. A second camera (C6), and a camera-independent guideline in meters.

## Main findings

1. **Perception error dominates calibration error.** With perfect calibration, the best tracker (YOLO11x + DeepSORT) reaches zone / dwell / proximity F1 of only 0.54 / 0.37 / 0.36. With perfect tracks and 10 px of calibration noise, the same events still score 0.93 / 0.65 / 0.96.
2. **Missed events, not false alarms, are the problem.** When a zone alarm fires it is almost always real (anonymous precision 0.93–0.96), but recall is only 0.35–0.49. Detectors and trackers find fewer than half the people per frame in this crowded, 2 fps setting.
3. **Calibration and perception errors overlap rather than stack up.** With real trackers, 10 px of calibration noise costs zone alarms almost nothing (97–100% of F1 kept) and dwell about 15%.
4. **Proximity is the most robust event and dwell the most fragile,** with perfect tracks and with real ones. Homography error is spatially smooth, so two nearby people are shifted almost identically. Dwell stacks a space and a time threshold, and most visits last only 2–3 s.
5. **Distance from the camera dominates position error,** more than extrapolating outside the calibration rectangle (at 10 px: 0.22 m near, 0.63 m far).
6. **More calibration points are a cheap fix.** Going from 4 to 12 points halves position error and makes zone alarms tolerate twice the clicking error; dwell goes from 1 px to 3 px.
7. **RANSAC removes a badly clicked point,** but only with redundancy. One point 50 px off among 12 drops dwell F1 to 0.80 with least squares; RANSAC restores it to 0.98 and catches the outlier in all trials from 20 px.
8. **Where you click matters as much as how many points.** With 4 points at 5 px, position error ranges from 0.21 m (points spread across the plaza) to 0.80 m (points only at the far end).
9. **A camera bump hurts more than random clicking errors.** A 0.25° tilt (about 7.6 px) drops dwell F1 to 0.56, worse than 10 px of random noise, because every point moves the same way. Pitch is far more damaging than yaw or roll.
10. **The findings generalize across cameras when error is measured in meters.** C6's pixel tolerances are tighter, but F1 against ground position error nearly coincides for both cameras: keep ground error below about 0.4 m for proximity, 0.25 m for zone, and 0.06 m for dwell.

## Results

### 1. Calibration error on ground-truth tracks

| ε (px) | Zone F1 | Dwell F1 | Proximity F1 | Mean position error |
|---:|---:|---:|---:|---:|
| 0 | 1.000 | 1.000 | 1.000 | 0.000 m |
| 1 | 0.990 (0.982–0.996) | 0.969 (0.941–0.988) | 0.996 (0.989–1.000) | 0.042 m |
| 3 | 0.974 (0.957–0.989) | 0.905 (0.823–0.961) | 0.988 (0.972–0.997) | 0.127 m |
| 5 | 0.961 (0.936–0.984) | 0.829 (0.715–0.934) | 0.979 (0.961–0.996) | 0.212 m |
| 10 | 0.932 (0.889–0.965) | 0.651 (0.417–0.868) | 0.957 (0.917–0.985) | 0.427 m |

Mean over 200 trials; brackets show the 5th–95th percentile.

![Event F1 vs calibration noise](docs/figures/f1_vs_eps_C1.png)

**Calibration-tolerance guideline (F1 ≥ 0.95, perfect tracks)**

| Event | On average | Worst 5% of trials |
|---|---|---|
| Proximity | ≥ 10 px | 5 px |
| Zone | 5 px | 3 px |
| Dwell | 1 px | < 1 px |

This is the target for when perception is good; with today's detectors and trackers, calibration within about 5 px costs almost nothing extra (section 4).

### 2. Detection and tracking (ground-plane scoring, 1 m boundary margin)

| Model | Precision | Recall | ID switches | MOTA |
|---|---:|---:|---:|---:|
| YOLO11n + ByteTrack | 0.775 | 0.410 | 442 | 0.229 |
| YOLO11n + DeepSORT | 0.749 | 0.452 | 329 | 0.254 |
| YOLO11x + ByteTrack | 0.719 | 0.412 | 472 | 0.186 |
| YOLO11x + DeepSORT | 0.700 | 0.446 | 296 | 0.214 |

The larger detector does not help on the ground plane: its extra detections are mostly partly hidden people, whose box bottoms give poor foot points. DeepSORT has the fewest ID switches.

**Perception error budget**

| Stage | Finding |
|---|---|
| Foot point with perfect boxes (oracle) | 98.6% recall within 0.5 m: the bottom-center convention itself works |
| Foot-point bias with detector boxes | 0.13–0.17 m toward the camera (median) |
| Detector alone (YOLO11x, conf 0.1) | 57.8% recall |
| Tracker | loses a further 9–16 points of recall by design (it filters low-confidence boxes); loosening settings does not recover it without adding false positives |
| Missed people | about half had a detected box with a wrong foot point (mostly at 10–20 m) |
| Apparent false positives | 85% are real, unannotated people just outside the annotated area (left edge) |

### 3. Event F1 on predicted tracks (perfect calibration)

| Model | Zone F1 | Dwell F1 | Proximity F1 | Anonymous zone F1 (P / R) |
|---|---:|---:|---:|---|
| Oracle (GT boxes) | 0.975 | 0.874 | 0.965 | 0.975 (0.986 / 0.964) |
| YOLO11n + ByteTrack | 0.415 | 0.244 | 0.252 | 0.579 (0.958 / 0.414) |
| YOLO11n + DeepSORT | 0.531 | 0.350 | 0.366 | 0.643 (0.932 / 0.491) |
| YOLO11x + ByteTrack | 0.353 | 0.229 | 0.266 | 0.510 (0.929 / 0.351) |
| YOLO11x + DeepSORT | 0.540 | 0.368 | 0.360 | 0.635 (0.930 / 0.482) |

*Identity* scoring requires the alarm to name the right person; *anonymous* scoring only requires the right zone (or place) and time. The gap between them (about 0.1–0.14 F1) is the cost of ID switches; the rest is events never seen. Zone alarms fire about 0.5 s late (median); proximity alarms 1–3 s late, since both people must be tracked at once.

### 4. Calibration error on predicted tracks

Relative F1 at 10 px = F1(10 px) / F1(0 px). Zone and dwell use anonymous scoring; proximity uses identity scoring (see the note below).

| Model | Zone | Dwell | Proximity |
|---|---:|---:|---:|
| Perfect tracks (section 1) | 0.93 | 0.65 | 0.96 |
| Oracle (GT boxes) | 0.94 | 0.77 | 0.97 |
| YOLO11n + DeepSORT | 0.99 | 0.84 | 0.97 |
| YOLO11x + DeepSORT | 0.97 | 0.86 | 0.97 |
| YOLO11n + ByteTrack | 0.97 | 0.84 | 1.01 |
| YOLO11x + ByteTrack | 1.01 | 0.83 | 0.97 |

Values slightly above 1 are trial-to-trial noise. Anonymous proximity scoring drops more (0.89–0.92) because it requires the pair's midpoint within 1 m of the true one; widening that gate to 2 m restores the oracle to 0.98. So proximity alarms still fire under calibration error, but the reported location can be off by about 1 m.
![F1 vs calibration noise on predicted tracks](docs/figures/f1_vs_eps_pred_tracks_C1.png)

### 5. Mitigation: more calibration points

Adding calibration correspondences is a cheap and effective mitigation. Moving from the minimal 4 points to 12 points spread across the plaza halves the mean position error at a given click noise (0.43 m → 0.22 m at 10 px), roughly in line with least-squares averaging. At the event level, this raises the tolerated click error from 5 px to at least 10 px for zone alarms and from 1 px to 3 px for dwell alarms (mean F1 ≥ 0.95). In practical terms, clicking three times as many points is worth about as much as halving the clicking error. Dwell remains the event that most constrains calibration quality.

**Calibration-tolerance guideline (F1 ≥ 0.95, perfect tracks)**

| Event | 4 points: average | 4 points: worst 5% | 12 points: average | 12 points: worst 5% |
|---|---:|---:|---:|---:|
| Proximity | ≥ 10 px | 5 px | ≥ 10 px | ≥ 10 px |
| Zone | 5 px | 3 px | ≥ 10 px | 5 px |
| Dwell | 1 px | < 1 px | 3 px | 1 px |

Tested noise levels: 0, 1, 2, 3, 5 and 10 px, 100 trials each. Layouts n4, n6, n8 and n12 all lie inside the same rectangle (`scripts/run_sweep_npoints.py`).

### 6. Mitigation: RANSAC against a badly clicked point

Every one of 12 points gets 1 px of click noise, and one random point additionally gets an outlier error of 0–50 px (100 trials each). Our RANSAC evaluates all 495 minimal subsets with a 3 px transfer-error threshold, then refits on the inliers; OpenCV's RANSAC is the reference.

| Estimator (outlier 50 px) | Zone F1 | Dwell F1 | Proximity F1 | Position error | Outlier detected |
|---|---:|---:|---:|---:|---:|
| Least-squares DLT | 0.955 | 0.802 | 0.965 | 0.280 m | — |
| Our RANSAC | 0.994 | 0.982 | 0.998 | 0.024 m | 100% |
| OpenCV RANSAC | 0.992 | 0.974 | 0.996 | 0.035 m | 100% |

Our RANSAC detects the outlier in at least 96% of trials from 10 px and in all trials from 20 px. With only 4 points the fit is exact, so an outlier cannot be detected; extra points help twice, by averaging noise and by making bad clicks detectable. OpenCV's threshold is in meters here (3 px × 0.0523 m/px = 0.157 m), which may explain its slightly weaker result.

### 7. Calibration layouts

| Layout (4 points, 5 px) | Zone F1 | Dwell F1 | Proximity F1 | Position error |
|---|---:|---:|---:|---:|
| Wide (whole plaza) | 0.961 | 0.826 | 0.979 | 0.214 m |
| Near only | 0.952 | 0.732 | 0.969 | 0.312 m |
| Narrow (small, central) | 0.921 | 0.709 | 0.932 | 0.433 m |
| Far only | 0.872 | 0.638 | 0.927 | 0.798 m |

Widely spread points act as a long lever, so click noise tilts the fit less. Far-only points extrapolate badly toward the camera (Near-zone error about 1.8 m at 5 px). Twelve points help every layout (wide dwell 0.826 → 0.922) but do not make up for poor coverage.

### 8. Camera bump after calibration

The camera is rotated by a small angle after calibration, and the system keeps using the original *H\**. At the image centre, 0.1° ≈ 3.0 px, 0.25° ≈ 7.6 px and 1° ≈ 30.4 px.

| Axis | F1 at 0.25° (zone / dwell / prox) | Position error at 0.25° | F1 at 1° (zone / dwell / prox) | Position error at 1° |
|---|---|---:|---|---:|
| Pitch | 0.92 / 0.56 / 0.97 | 0.55 m | 0.45 / 0.17 / 0.85 | 2.27 m |
| Yaw | 0.98 / 0.91 / 1.00 | 0.09 m | 0.90 / 0.66 / 0.99 | 0.38 m |
| Roll | 0.97 / 0.86 / 0.99 | 0.14 m | 0.90 / 0.43 / 0.95 | 0.57 m |

Pitch is by far the most harmful: far ground points lie near the horizon, where small tilts move their back-projection greatly (at 1°: Near 0.29 m, Far 4.34 m). A bump moves every point the same way, so it hurts more than random noise of the same size.

### 9. Second camera (C6) and a guideline in meters

C6 zones lie at 8.0, 24.7 and 32.5 m from the camera (C1: 6.6, 18.0, 26.3 m). Its answer key has 219 zone, 119 dwell and 371 proximity events.

| Layout | ε | C1 F1 (zone / dwell / prox) | C6 F1 (zone / dwell / prox) | C1 position error | C6 position error |
|---|---:|---|---|---:|---:|
| 4 points | 5 px | 0.96 / 0.83 / 0.98 | 0.93 / 0.73 / 0.97 | 0.21 m | 0.33 m |
| 4 points | 10 px | 0.93 / 0.65 / 0.96 | 0.85 / 0.54 / 0.93 | 0.43 m | 0.67 m |
| 12 points | 5 px | 0.98 / 0.92 / 0.99 | 0.97 / 0.84 / 0.98 | 0.11 m | 0.19 m |
| 12 points | 10 px | 0.96 / 0.84 / 0.97 | 0.92 / 0.69 / 0.96 | 0.22 m | 0.39 m |

The ranking holds on both cameras. C6 is stricter in pixels because its zones are farther away, where each pixel spans more ground, and a pitch bump hurts it more (zone F1 at 0.5°: C6 0.32, C1 0.84).

Plotted against ground position error instead of pixels, the curves for both cameras and both layouts nearly coincide (`scripts/compare_C1_C6.py`). This gives a **camera-independent guideline**:

| Event | Largest mean position error with mean F1 ≥ 0.95 (C1 / C6) | Guideline |
|---|---|---:|
| Proximity | 0.431 m / 0.439 m | ≤ 0.4 m |
| Zone | 0.299 m / 0.260 m | ≤ 0.25 m |
| Dwell | 0.072 m / 0.061 m | ≤ 0.06 m |

An installation can be checked against these limits by measuring the reprojection error of a few surveyed floor points. The limits depend on our event settings (1.5 m proximity threshold, 0.1 m hysteresis, 3 m zones, 2 s dwell) and on pedestrian motion in this scene.

![F1 vs ground position error, C1 and C6](docs/figures/f1_vs_position_error_C1_C6.png)

---

## Dataset

[WILDTRACK](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/) (Chavdarova et al., CVPR 2018): 7 synchronized, calibrated cameras, 1920 × 1080, 400 annotated frames at 2 fps (about 200 s), 313 people. Ground positions lie on a 480 × 1440 grid with 2.5 cm cells and origin (−3.0 m, −9.0 m). We use **one camera at a time**; the calibration provides the true homography *H\**.

### Download

Only the frames-and-annotations zip is needed (about 6.3 GB).

```bash
mkdir -p data && cd data
curl -L -C - -o Wildtrack_dataset_full.zip \
  "http://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/Wildtrack/Wildtrack_dataset_full.zip"
# If the download stops, run the same command again; -C - resumes it.
ditto -x -k Wildtrack_dataset_full.zip .   # macOS; the original zip can fail with other unzip tools
cd ..
```

The code expects the dataset at `data/Wildtrack_dataset` (set in one config variable, `DATA_ROOT`).

### Conventions (verified)

| Item | Convention |
|---|---|
| World coordinates | Meters everywhere in our code |
| Calibration `tvec` | Centimeters in the XML; divided by 100 on load |
| Intrinsics | `intrinsic_zero` (images are already undistorted) |
| Rotation | `rvec` converted with `cv2.Rodrigues` |
| Camera mapping | C1–C4 = CVLab1–4, C5–C7 = IDIAP1–3 (checked visually on all 7) |
| View index | `viewNum` is 0-based, so C1 = 0; a box of −1 means not visible |
| Time | Annotation file numbers step by 5; consecutive annotated frames are 0.5 s apart |
| Ground-truth boxes | Projected cylinders, not tight person boxes, so tracks are scored on the ground plane |

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.10+ with numpy, opencv-python, pandas, matplotlib, pyyaml, scipy, tqdm, and pytest. Detection and tracking also use `ultralytics` (YOLO, which installs PyTorch), `supervision` (ByteTrack), and `deep-sort-realtime` (DeepSORT). `setuptools<81` is pinned because `deep-sort-realtime` still imports `pkg_resources`. The heavy libraries are imported only inside the functions that use them, so the rest of the code and the tests run without them. On a Mac, pass `--device mps` to the detection script to use the GPU.

`requirements-lock.txt` records the exact versions used for the report; install it with `pip install -r requirements-lock.txt` to reproduce perception results as closely as possible (detection can still vary slightly across devices).

## Repository layout

```
configs/events.yaml     C1 zones, thresholds, hysteresis, debounce, dwell time
configs/events_C6.yaml  C6 zones (same thresholds)
src/
  data.py             annotation loading, position ID → meters
  geometry.py         calibration, H* = K [r1 r2 t], projection, normalized DLT, RANSAC
  events.py           shared hysteresis function; zone, dwell, proximity detection
  evaluation.py       event matching and precision / recall / F1
  perturb.py          calibration points, pixel perturbation, single trial
  tracking.py         frame list, detection/track CSV format, tracker wrappers, tracking scores,
                      pose-based foot points (ankle midpoint, box fallback)
scripts/              runnable checks and experiments (below)
demo/                 two C1 frames + C1 calibration for the standalone demo
demo.py               quick demo script (no full dataset)
tests/                pytest suite
data/                 dataset (gitignored)
results/              detection and track CSVs, id maps, tracking summary (committed, small);
                      optional pose runs go to results/detections_pose/, results/tracks_pose/,
                      and results/tracks_pose_boxfeet/
outputs/              results and plots (gitignored)
demo_output/          figures from demo.py (gitignored)
app/demo.py           interactive Streamlit demo (the app deployed on Cloud Run)
Dockerfile            container recipe for the Streamlit demo (Cloud Run, port 8080)
requirements-app.txt  slim app-only requirements (no PyTorch / YOLO)
.dockerignore         allow-list of files the Docker build may copy
.gcloudignore         allow-list of files uploaded to Cloud Build
deploy/
  prepare_data.py     trims the dataset to cameras C1 and C6 → deploy_data/
  DEPLOY.md           step-by-step deployment guide
deploy_data/          trimmed C1/C6 data baked into the image (created by prepare_data.py)
docs/figures/         selected plots committed for this README
```

## Reproduce everything

From the repository root, with the dataset at `data/Wildtrack_dataset` and the venv activated (or present at `.venv/`):

```bash
./run_all.sh --skip-perception          # reuse results/ detections and tracks
./run_all.sh --device mps               # full run, including YOLO + trackers
./run_all.sh --skip-perception --device cpu
./run_all.sh --skip-perception --resume # also keep sweep_C1_pred_tracks.csv checkpoint
```

On Windows (or anywhere without bash), use `python run_all.py` with the same flags; it uses `--device mps` automatically on a Mac.

`run_all.sh` runs tests, checks, C1/C6 zones and answer keys, all calibration sweeps, perception (unless skipped), track scoring and predicted-track sweeps, then report figures. It uses `set -euo pipefail`, writes each step’s stdout/stderr to `outputs/logs/<step>.log`, prints a one-line PASS/FAIL with timing per step, and ends with a summary table. `--skip-perception` reuses the committed CSVs in `results/` so you can skip YOLO and DeepSORT (~9 min per detector). By default it passes `--force` to `run_sweep_tracks.py` so the predicted-track sweep recomputes from scratch; `--resume` keeps the checkpoint and only fills missing trials.

## Running the pipeline

Run from the repository root. The steps below are the same order as `run_all.sh` (grouped for reading); prefer `./run_all.sh` when you want a full rebuild.

```bash
# 1. Checks: dataset, calibration, geometry on all 7 cameras
python scripts/inspect_dataset.py
python scripts/check_annotations.py
python scripts/check_calibration.py
python scripts/check_homography.py        # overlays → outputs/check_homography_C{1..7}.png

# 2. Zones and the answer key (ground-truth events)
python scripts/show_zones.py
python scripts/make_gt_events.py          # → outputs/gt_events_C1.csv (+ no-hysteresis version)
python scripts/check_scoring.py           # answer key vs itself: every F1 must be 1.0

# 3. End-to-end sanity check: 0 px noise must give F1 = 1.0 on every seed
python scripts/check_zero_noise.py

# 4. Calibration sweep on ground-truth tracks (5 noise levels × 200 trials)
python scripts/run_sweep.py               # → outputs/sweep_C1_gt_tracks.csv and plots
python scripts/run_sweep_npoints.py       # → outputs/sweep_C1_npoints.csv, tolerance_npoints_C1.csv and plots
python scripts/run_sweep_outlier.py       # → outputs/sweep_C1_outlier.csv (DLT vs RANSAC)
python scripts/run_sweep_layouts.py       # → outputs/sweep_C1_layouts.csv (wide, narrow, near-only, far-only)
python scripts/run_sweep_bump.py          # → outputs/sweep_C1_bump.csv (pitch, yaw, roll)

# 5. Detection and tracking
python scripts/run_detection.py --device mps   # → results/detections/det_C1_{yolo11n,yolo11x}.csv
python scripts/run_tracking.py                 # → results/tracks/tracks_C1_<detector>_<tracker>.csv (4 files)
python scripts/check_tracks.py                 # → results/tracks/tracking_summary_C1.csv, idmap_*.csv
                                               #   overlays → outputs/tracks/
python scripts/diagnose_foot_points.py         # perception error budget → outputs/tracks/

# 5b. Optional: pose-based foot points (own folders, so the main results above are untouched)
python scripts/run_pose_detection.py           # → results/detections_pose/det_C1_{yolo11n,yolo11x}-pose.csv
python scripts/run_tracking.py --det-dir results/detections_pose --out-dir results/tracks_pose
python scripts/check_tracks.py --tracks-dir results/tracks_pose
python scripts/run_events_on_tracks.py --tracks-dir results/tracks_pose --out outputs/events_on_tracks_C1_pose.csv

# 6. Events on predicted tracks, then the calibration sweep on them
python scripts/run_events_on_tracks.py    # → outputs/events_on_tracks_C1.csv
python scripts/run_sweep_tracks.py        # → outputs/sweep_C1_pred_tracks.csv and plots (checks eps = 0 against step 6)

# 7. Second camera (ground-truth tracks): pass --cam C6
python scripts/show_zones.py --cam C6
python scripts/make_gt_events.py --cam C6
python scripts/run_sweep_npoints.py --cam C6
python scripts/run_sweep_bump.py --cam C6
python scripts/save_calib_points_C6.py    # → outputs/calib_points_C6.png (wide 4-point layout and 12-point grid)
python scripts/compare_C1_C6.py           # → outputs/compare_C1_C6.csv, f1_vs_eps_C1_vs_C6.png, f1_vs_bump_C1_vs_C6.png,
                                          #   f1_vs_position_error_C1_C6.png, tolerance_meters_C1_C6.csv

# 8. All report figures and tables from the saved CSVs → outputs/report/
python scripts/make_report_figures.py

# Tests (87)
python -m pytest
```

A quick detection test on a few frames: `python scripts/run_detection.py --limit 20 --device mps`. DeepSORT runs on the CPU on a Mac and takes about 9 minutes per detector.

## Deployment (Docker + Google Cloud Run)

The interactive Streamlit demo (`app/demo.py`) is hosted on Google Cloud Run as a Docker container, so anyone can open it from a link without installing anything or downloading WILDTRACK.

**Live URL:** https://safety-demo-385602882375.us-east1.run.app

### How it works

```
repo folder ──gcloud builds submit──▶ Cloud Build ──▶ image in Artifact Registry ──▶ Cloud Run service ──▶ public URL
             (.gcloudignore filters     (follows the    (safety-alarms-demo/          (starts containers
              the upload)                Dockerfile;     safety-demo:v1)               on demand, scales
                                         .dockerignore                                 to zero when idle)
                                         filters COPY)
```

| Piece | Role |
|---|---|
| `Dockerfile` | Recipe: Python base image, installs `requirements-app.txt`, copies `app/`, `src/`, `configs/`, `outputs/` (the two answer-key CSVs), `results/` (saved tracks) and `deploy_data/`, and starts Streamlit on port 8080. |
| `requirements-app.txt` | App-only libraries. No PyTorch, Ultralytics or trackers, which keeps the image small and the build fast. Installed once at build time. |
| `.gcloudignore` | Decides what is **uploaded** to Cloud Build (ignore everything, then allow the folders above). Keeps the full dataset, tests and `*.pt` weights on your machine. |
| `.dockerignore` | Decides what the Dockerfile may **copy** during the build (same allow-list idea, one step later). |
| `deploy/prepare_data.py` | Copies only the C1 and C6 frames, annotations and calibration into `deploy_data/`. |
| Cloud Build | Builds the image once per version. Only needed again when you rebuild. |
| Artifact Registry | Stores the built images (the "shelf"). |
| Cloud Run | Serves the image at the URL. Each deployment or settings change creates a new **revision**; the URL belongs to the service and always points to the revision with traffic. |

**Why no YOLO in the cloud.** The app never runs a detector. Choosing a detector + tracker loads that combination's saved CSV from `results/tracks/` (made offline by `run_detection.py` / `run_tracking.py`). Everything the user changes live (click noise, number of points, RANSAC, camera bump, camera C1/C6) is fast geometry: re-estimate *H*, project foot points, rerun the event rules and scoring. So the image needs no weights and no GPU.

**Why session affinity and a long timeout.** Streamlit runs the Python on the server and keeps a live WebSocket to the browser; every slider move and every Play frame goes over it. Session affinity keeps a visitor on the same container, and the 3600 s request timeout stops the connection being cut every 5 minutes (the default 300 s still works, but the page briefly shows "connecting").

### Current configuration

| Setting | Value |
|---|---|
| GCP project | `prcv-fall-2026` (education billing account) |
| Region | `us-east1` (South Carolina) for everything |
| Artifact Registry repo | `safety-alarms-demo` (format Docker, mode Standard) |
| Image | `us-east1-docker.pkg.dev/prcv-fall-2026/safety-alarms-demo/safety-demo:v1` |
| Cloud Run service | `safety-demo`, public (unauthenticated) access |
| Resources | 2 GiB memory, 1 CPU, container port 8080 |
| Scaling | min 0 instances (scales to zero, no cost when idle), max 2 |
| Session affinity | On |
| Request timeout | 3600 s (set from Cloud Shell; not shown on the console's Containers tab) |
| APIs enabled | Cloud Build, Artifact Registry, Cloud Run Admin (plus Google's defaults) |

The service was first created by clicking through the console; the commands below reproduce the same setup.

### First-time setup (new project)

1. Create a GCP project and link a billing account (Billing → Account management → My projects → Change billing). Cloud Run needs billing even on the free tier.
2. Enable the services (or click **Enable** when the console asks):
   ```bash
   gcloud services enable cloudbuild.googleapis.com artifactregistry.googleapis.com run.googleapis.com
   ```
3. Create the image repository (names may use hyphens, not dots):
   ```bash
   gcloud artifacts repositories create safety-alarms-demo \
     --repository-format=docker --location=us-east1
   ```
4. Optional but recommended: Billing → Budgets & alerts → a $5 budget (email warning only; it does not stop the app).

### Build and deploy

**1. Prepare the data** on the machine that has the full dataset at `data/Wildtrack_dataset`:

```bash
python deploy/prepare_data.py     # → deploy_data/ (C1 and C6 only)
```

**2. Get the repo into Cloud Shell.** No local gcloud install is needed: in the console, open **Cloud Shell** (terminal icon, top right), use **Upload** to send a zip of the repo (without `data/`), then:

```bash
unzip yourfile.zip -d project && cd project
ls -a     # must show Dockerfile, .gcloudignore, .dockerignore, requirements-app.txt, deploy_data, app, src, ...
```

All folders named in the Dockerfile must sit next to it. Zips often drop the hidden `.gcloudignore`; without it the build still works but uploads far more (our first upload was 1,406 files / 328 MB).

**3. Build the image** (from the folder with the Dockerfile):

```bash
gcloud builds submit --tag \
  us-east1-docker.pkg.dev/prcv-fall-2026/safety-alarms-demo/safety-demo:v1
```

The tag reads: Artifact Registry in `us-east1` / project / repository / image name `:version`.

**4. Deploy** (console: Cloud Run → Deploy container → Service → select the image; or):

```bash
gcloud run deploy safety-demo --region us-east1 \
  --image us-east1-docker.pkg.dev/prcv-fall-2026/safety-alarms-demo/safety-demo:v1 \
  --memory 2Gi --cpu 1 --port 8080 --timeout 3600 \
  --session-affinity --min-instances 0 --max-instances 2 \
  --allow-unauthenticated
```

**5. Check** the timeout and open the URL:

```bash
gcloud run services describe safety-demo --region us-east1 \
  --format="value(spec.template.spec.timeoutSeconds)"     # → 3600
```

Once the image is built, Cloud Run never needs the uploaded folder again; it can be deleted from Cloud Shell (`rm -rf ~/project`). Keep the copy on your own machine for future builds.

### Updating the app

1. Change the code, rerun `deploy/prepare_data.py` if the data changed, and upload the folder again.
2. Build with a **new tag** (`:v2`, `:v3`, …) and deploy it to the **same service**:
   ```bash
   gcloud builds submit --tag us-east1-docker.pkg.dev/prcv-fall-2026/safety-alarms-demo/safety-demo:v2
   gcloud run deploy safety-demo --region us-east1 \
     --image us-east1-docker.pkg.dev/prcv-fall-2026/safety-alarms-demo/safety-demo:v2
   ```
   Settings not passed are kept from the previous revision.
3. The URL stays the same. If v2 breaks, open the service's **Revision History** and send 100% of traffic back to the previous revision.

Changing only settings (memory, timeout, scaling) in the console also creates a new revision with the same image: click **View diff & redeploy** after editing, or the changes are not applied.

**Save or restore the full service configuration:**

```bash
gcloud run services describe safety-demo --region us-east1 --format export > service.yaml
gcloud run services replace service.yaml
```

The YAML holds the image address and all settings, but not the image itself; that must still exist in Artifact Registry.

### Run the container locally

```bash
docker build -t safety-demo .
docker run -p 8080:8080 safety-demo     # open http://localhost:8080
```

### Costs

With scale to zero and occasional visits, Cloud Run and a few builds stay within the free tier. The only ongoing cost is image storage in Artifact Registry (usually cents per month); delete old image versions to reduce it. Check Billing → Reports (costs appear with up to a day's delay). Enabled APIs cost nothing when unused.

**Taking the demo down:**

```bash
gcloud run services delete safety-demo --region us-east1
gcloud artifacts repositories delete safety-alarms-demo --location us-east1
```

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Build fails with `NOT_FOUND` right after enabling Cloud Build | API not ready yet or repository missing. Check `gcloud artifacts repositories list --location=us-east1`, wait a minute, rebuild. |
| Build cannot find a folder | The folder is not next to the Dockerfile, or `deploy_data/` was not created. |
| Upload is hundreds of MB | `.gcloudignore` missing from the uploaded folder. |
| Console timeout field only allows 240 s | That is the **startup probe** under Health checks; leave it. Set the request timeout with `gcloud run services update safety-demo --region us-east1 --timeout 3600` or in the service's YAML tab (`timeoutSeconds`). |
| Console edits have no effect | Click **View diff & redeploy**. |
| App stuck on "connecting" | Check session affinity is on and the timeout is set; then service page → Observability → Logs. |
| Custom domain wanted | Cloud Run → Domain mappings with a subdomain you own, or use a link shortener. Avoid Firebase Hosting in front of the app: it does not handle Streamlit's WebSocket well. |

## Method

**Events.** Each event becomes one number per frame, the *margin*: signed distance inside the zone (zone), or `threshold − distance` between two people (proximity). One shared state machine turns margins into intervals:

- on when the margin ≥ +h for `debounce_frames` consecutive frames
- off when the margin ≤ −h for `debounce_frames` consecutive frames
- a track may be missing for up to `max_gap_frames` without ending an open event

Dwell fires when a zone visit lasts at least `dwell_seconds`; the alarm starts at entry + `dwell_seconds`.

| Parameter | Value |
|---|---|
| Zones | 3 m × 3 m squares: Near (6.0, 0.0), Medium (7.0, 12.0), Far (4.0, 20.0), at 6.6, 18.0 and 26.3 m from the camera |
| Zone hysteresis | 0.1 m |
| Proximity threshold / hysteresis | 1.5 m / 0.1 m |
| Dwell time | 2.0 s (lowered from 3.0 s: 129 events instead of 32) |
| Debounce | 2 frames |
| Max gap | 1 frame |

**Answer key (C1).** 222 zone, 129 dwell, and 350 proximity events. Without hysteresis, the same perfect positions give 277, 133, and 562, so 25% of zone and 61% of proximity alarms would be flicker.

**Calibration perturbation.** The four calibration points form a 10.5 m × 24 m rectangle ("wide" layout); the Near zone lies outside it. For each trial, each of the four calibration pixels is moved by exactly ε ∈ {0, 1, 3, 5, 10} px in a uniformly random direction. *H* is re-estimated with our own normalized DLT (Hartley–Zisserman, verified against OpenCV), every foot pixel is re-projected, and events are re-detected and scored. Each level uses the same seeds.

**Event matching.** *Identity* scoring: events match when they share a type and identity (zone + person, or person pair) and overlap in time, one-to-one by temporal IoU. *Anonymous* scoring: zone and dwell events match by zone and time; proximity events by time and a pair midpoint within 1 m.

**Detection and tracking.** Two detectors (YOLO11n and YOLO11x, person class only, confidence ≥ 0.1, image size 1280) run on the 400 annotated C1 frames. Each detection file is tracked with ByteTrack (motion and box overlap; also uses low-score boxes) and DeepSORT (adds an appearance embedding; receives boxes with score ≥ 0.3 and confirms a track after 2 frames). Both keep a lost track for 2 s (4 frames at 2 fps). Loosened tracker settings (results/tracks/tracks_C1_yolo11x_*_loose.csv) were run only as a sensitivity check for the perception error budget; they did not recover recall without adding false positives.

**Track CSV format.** One row per tracked person per frame, boxes in original 1920 × 1080 pixels:

| Column | Meaning |
|---|---|
| `frame_idx` | 0–399, same as `load_annotations` |
| `frame_number` | annotation file number (steps of 5) |
| `time_sec` | `frame_idx / 2` |
| `track_id` | tracker's ID for the person (not a ground-truth `person_id`) |
| `xmin, ymin, xmax, ymax` | box corners in pixels |
| `score` | detector confidence of the matched box |
| `foot_u, foot_v, foot_source` | optional, pose runs only: foot pixel and whether it came from the `ankles` or the `box` |

**Scoring tracks.** The foot point is the bottom-center of the box, `((xmin + xmax) / 2, ymax)`, projected with *H\**. Predictions are matched to ground-truth positions per frame (Hungarian, ≤ 0.5 m). Matching uses the full annotated area, but counts use an inner area shrunk by 1 m (`--boundary-margin`), because real but unannotated people stand just outside the area. Box IoU (≥ 0.5) is reported as a secondary score.

**Pose-based foot points (optional).** `run_pose_detection.py` runs YOLO11n-pose and YOLO11x-pose with the same detection settings. The foot point is the midpoint of the two ankle keypoints (COCO 15 and 16) when both have confidence ≥ 0.5 (`--ankle-conf`), and the box bottom-center otherwise. The trackers pass boxes only, so `run_tracking.py` links each track box back to its detection (IoU ≥ 0.9) to keep its foot point. Ankles sit a few centimeters above the floor, so the plain midpoint lands slightly too far from the camera; `--ankle-shift` moves it down by a fraction of the box height (default 0). `--ankle-conf 1.1` forces the box fallback for every person, which separates the pose detector's own effect from the foot point's.

Result (C1, YOLO11x + DeepSORT, perfect calibration). An ablation keeps the pose tracks but drops the ankle columns, so every person uses the box bottom-center (results/tracks_pose_boxfeet/, outputs/events_on_tracks_C1_pose_boxfeet.csv). The pose detector alone lowers tracking recall from 0.446 to 0.371 (identity F1 zone / dwell / proximity 0.540 / 0.368 / 0.360 → 0.436 / 0.329 / 0.274). Ankle feet then lower it further (identity F1 0.218 / 0.188 / 0.127) and raise the mean ground distance from 0.22 m to about 0.36 m. The likely cause is that the ankles sit about 10 cm above the floor while the homography assumes points on the floor, so they project too far from the camera, more so for distant people; --ankle-shift is meant to correct this but was not tuned.

**Linking tracks to people.** `idmap_C1_<detector>_<tracker>.csv` maps each track to the person it matched most often, with its purity. Tracks that never match get a unique negative `person_id` (`-track_id`). `relabel_tracks` keeps the higher-score row when two tracks map to the same person in one frame. The id map stays fixed during the calibration sweep.

**Proximity on predicted tracks** is computed on the 1 m inner area for both predictions and ground truth (`outputs/gt_events_C1_proximity_inner.csv`, 310 events), so unannotated people near the edge do not create false pairs. Zone and dwell use the full answer key.

## Verification

| Check | Result |
|---|---|
| Annotations vs the paper | 400 frames, 313 people, 30.41 frames/person |
| *H\** for C1 | Camera height 2.889 m; round trip ≈ 1e-13 m |
| Geometry tests, all 7 cameras | Round trip < 1e-6 m; matches `cv2.projectPoints` within 0.01 px |
| Hysteresis jitter test | ±5 cm jitter: 0 events with hysteresis, 20 without |
| Scoring self-check | F1 = 1.0 on every row, including one-frame events |
| Own DLT, 0 px | Recovers *H\** to ≈ 1.7e-9 |
| Full pipeline, 0 px | F1 = 1.0 on all seeds; largest foot shift 2.5e-14 m |
| True positions through the track path | F1 = 1.0 |
| Predicted-track sweep at 0 px | Matches `events_on_tracks_C1.csv` exactly for all models and both scorings |
| New sweeps (points, outlier, layouts, bump, C6) at zero noise | F1 = 1.0 for every layout, estimator and axis |
| Own RANSAC | Finds a synthetic 30 px outlier; keeps all 12 points when there is none |

## Design choices to note

- **Duration** is `end − start`, so "dwell ≥ 2 s" means seen inside for at least 5 frames at 2 fps.
- **Matching is frame-inclusive:** an event covers `[start, end + 0.5 s)`, so one-frame events can match.
- **A missing frame resets a debounce run**, even within the allowed gap, so single missed detections can delay or remove alarms.
- **Entering a zone** requires being 10 cm inside its edge.
- **Re-projected positions are rounded to 6 decimals** (1 µm) before detection, because positions, zone edges and the 0.1 m band all fall on the 2.5 cm grid.
- **The proximity pre-filter** (2.1 m) uses the positions being evaluated, never the ground truth, so false alarms caused by a bad *H* stay visible.
- **Tracker inputs differ:** ByteTrack receives every box down to 0.1 confidence, DeepSORT only ≥ 0.3, so the tracker comparison includes that threshold difference.

## Limitations

- Two cameras (C1, C6); perception experiments on C1 only.
- Short clip (200 s), so the Near zone (33 zone, 17 dwell events) is noisier.
- 2 fps limits timing resolution to 0.5 s and makes tracking harder than at video frame rates.
- Click noise has the same size at every point; the bump model covers rotations only, not translations.
- Detectors are used off the shelf, without fine-tuning on WILDTRACK.

## Roadmap

- [x] Calibration sweep on ground-truth tracks
- [x] Detection (YOLO11n, YOLO11x) and tracking (ByteTrack, DeepSORT) on C1, scored on the ground plane
- [x] Perception error budget (foot points, detector vs tracker, boundary effects)
- [x] Event F1 on predicted tracks (identity and anonymous scoring)
- [x] Calibration sweep on predicted tracks
- [ ] Threshold-distance analysis and dwell-failure breakdown
- [x] Add ε = 2 px for a finer guideline (more-points sweep)
- [x] Foot point: box bottom-center vs pose-model ankles
- [x] Camera bump (small rotations) and calibration-layout experiments
- [x] More than 4 points as a mitigation
- [x] RANSAC against a badly clicked point
- [x] A second camera (C6) and a camera-independent guideline in meters
- [x] Interactive Streamlit demo deployed with Docker on Google Cloud Run

## Third-party code and data

| Component | Role in this project | License (typical upstream) |
|---|---|---|
| [OpenCV](https://opencv.org/) (`opencv-python`) | Calibration XML, Rodrigues, image I/O, overlays | Apache-2.0 |
| [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) | Person detection (YOLO11n / YOLO11x) | AGPL-3.0 |
| [supervision](https://github.com/roboflow/supervision) | ByteTrack multi-object tracking | MIT |
| [deep-sort-realtime](https://github.com/levan92/deep_sort_realtime) | DeepSORT tracking | MIT |
| [NumPy](https://numpy.org/) / [SciPy](https://scipy.org/) | Geometry, DLT, RANSAC, numerics | BSD-3-Clause |
| [pandas](https://pandas.pydata.org/) | Tracks, events, and sweep tables | BSD-3-Clause |
| [Matplotlib](https://matplotlib.org/) | Experiment and report plots | PSF-based |
| [Streamlit](https://streamlit.io/) | Interactive demo (`app/demo.py`) | Apache-2.0 |
| [Docker](https://www.docker.com/) | Container image for the hosted demo | Apache-2.0 (Engine) |
| [Google Cloud](https://cloud.google.com/) (Cloud Build, Artifact Registry, Cloud Run) | Building, storing and hosting the demo | Commercial service (Google Cloud terms) |
| [WILDTRACK](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/) (Chavdarova et al., CVPR 2018) | Multi-camera video, annotations, and calibrations | Dataset terms of use (EPFL CVLab); cite the paper |

Weights downloaded by Ultralytics (e.g. `yolo11n.pt`) are not committed; see `.gitignore` (`*.pt`).

## References

1. R. Hartley and A. Zisserman. *Multiple View Geometry in Computer Vision*, 2nd ed. Cambridge University Press, 2003.
2. A. Criminisi, I. Reid, and A. Zisserman. A plane measuring device. *Image and Vision Computing*, 17(8):625–634, 1999.
3. N. S. Punn et al. Monitoring COVID-19 social distancing with person detection and tracking via fine-tuned YOLO v3 and Deepsort techniques. arXiv:2005.01385, 2020.
4. D. Yang et al. A vision-based social distancing and critical density detection system for COVID-19. *Sensors*, 21(13):4608, 2021.
5. T. Chavdarova et al. WILDTRACK: A multi-camera HD dataset for dense unscripted pedestrian detection. *CVPR*, 2018.
6. Y. Zhang et al. ByteTrack: Multi-object tracking by associating every detection box. *ECCV*, 2022.
7. N. Wojke, A. Bewley, and D. Paulus. Simple online and realtime tracking with a deep association metric. *ICIP*, 2017.