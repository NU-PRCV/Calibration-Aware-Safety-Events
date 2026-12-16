# Deploying the Streamlit demo to Google Cloud Run

This puts `app/demo.py` on a permanent web address
(`https://safety-demo-xxxxx.us-east1.run.app`). The service starts when someone
opens the page and scales to zero when nobody is using it.

## What goes into the container

| Included | Why |
|---|---|
| `app/`, `src/` | the demo and the code it imports |
| `configs/` | zones and thresholds |
| `outputs/gt_events_C1.csv`, `outputs/gt_events_C6.csv` | answer keys |
| `results/tracks/` | saved YOLO + tracker outputs (C1) |
| `deploy_data/Wildtrack_dataset/` | C1 and C6 frames (JPEG), annotations, calibrations |

Left out: scripts, tests, docs, YOLO weights, PyTorch, and the other 5 cameras.
The demo reads saved tracks, so it never runs YOLO.

## Files in this kit (unzip into the repo's top folder)

- `Dockerfile`: the container recipe
- `requirements-app.txt`: slim dependencies (no torch, no ultralytics)
- `.dockerignore`, `.gcloudignore`: upload and copy only what's needed
- `deploy/prepare_data.py`: makes the small dataset copy
- `deploy/DEPLOY.md`: this guide

## Step 0: cap the image cache (one-line edit)

In `app/demo.py`, find the decorator above `def cached_image(` and change

```python
@st.cache_data(show_spinner=False)
def cached_image(cam_id: str, frame_idx: int) -> np.ndarray:
```

to

```python
@st.cache_data(show_spinner=False, max_entries=60)
def cached_image(cam_id: str, frame_idx: int) -> np.ndarray:
```

Each frame is about 6 MB in memory, and there are 800 frames. Without a limit,
pressing Play on both cameras would fill the container's memory and crash it.

## Step 1: make the small dataset (once, on your laptop)

```powershell
python deploy/prepare_data.py
```

This writes `deploy_data/Wildtrack_dataset/` (about 200-300 MB of JPEGs).

## Step 2: one-time GCP setup

```powershell
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
gcloud artifacts repositories create demo --repository-format=docker --location=us-east1
```

## Step 3: build the image in the cloud

You don't need Docker on your laptop:

```powershell
gcloud builds submit --tag us-east1-docker.pkg.dev/YOUR_PROJECT_ID/demo/safety-demo:v1
```

## Step 4: deploy as a Cloud Run service

Use a service, not a job.

```powershell
gcloud run deploy safety-demo `
  --image us-east1-docker.pkg.dev/YOUR_PROJECT_ID/demo/safety-demo:v1 `
  --region us-east1 `
  --memory 2Gi --cpu 1 `
  --min-instances 0 --max-instances 2 `
  --session-affinity `
  --timeout 3600 `
  --allow-unauthenticated
```

(PowerShell uses a backtick to continue a line. On Mac/Linux use `\`.)

At the end it prints the Service URL, which is your permanent address.

What the flags do:
- `--session-affinity`: Streamlit keeps a live connection per visitor, so a visitor stays on the same instance.
- `--timeout 3600`: lets that connection stay open for up to an hour.
- `--min-instances 0`: no cost when idle. The first visit after a quiet spell takes about 10-20 s to start. Use `--min-instances 1` to avoid that, but you pay for it all the time.
- `--allow-unauthenticated`: anyone with the link can open it. Leave this flag out to keep the app private to Google accounts you grant access to.

## Updating the app later

Rebuild with a new tag (`:v2`) and run the same `gcloud run deploy` with that
tag. The URL stays the same.

## Test locally first (optional, needs Docker Desktop)

```powershell
docker build -t safety-demo .
docker run -p 8080:8080 safety-demo
```

Then open http://localhost:8080.

## Notes

- **Dataset license.** A public URL puts WILDTRACK frames on the internet. Check
  the dataset's terms before you share it widely. If you're unsure, deploy
  without `--allow-unauthenticated`.
- **Costs.** With scale-to-zero, a class demo usually stays within Cloud Run's
  free monthly allowance. Set a budget alert in Billing to be safe.
