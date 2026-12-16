#!/usr/bin/env python3
"""Streamlit demo: calibration noise, camera bump, and event scoring on WILDTRACK.

Interactive sidebar for camera, tracks, click noise, a bad click, and bump.
Two columns compare perfect calibration (true H*) with your calibration: each
shows the camera frame, the bird's-eye ground plane and the event scores. A
shared timeline below compares the answer key with both.

Inputs:  data/Wildtrack_dataset, configs/events*.yaml, outputs/gt_events_*.csv,
         results/tracks/ (optional predicted tracks for C1)
Outputs: interactive UI only (no files written)

Example:
    streamlit run app/demo.py
"""

from __future__ import annotations

import base64
import io
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import (
    DATA_ROOT,
    load_annotations,
    normalize_cam_id,
    project_root,
    resolve_dataset_root,
)
from src.evaluation import score_events
from src.events import (
    detect_dwell_events,
    detect_proximity_events,
    detect_zone_events,
    event_config_path,
    load_event_config,
)
from src.geometry import (
    ground_homography,
    image_to_world,
    invert_homography,
    load_camera_calibration,
    normalized_dlt,
    ransac_homography_exhaustive,
    world_to_image,
)
from src.perturb import choose_calibration_points, perturb_pixels
from src.tracking import annotated_frames, camera_ground_xy, relabel_tracks, validate_tracks

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ZONE_COLORS = {
    "near": (0.95, 0.45, 0.10),
    "medium": (0.15, 0.65, 0.30),
    "far": (0.20, 0.40, 0.85),
}
EVENT_COLORS = {
    "zone": "#e07a2f",
    "dwell": "#2e9b4f",
    "proximity": "#3d6fd8",
}
AXIS_VECTORS = {
    "pitch": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "yaw": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "roll": np.array([0.0, 0.0, 1.0], dtype=np.float64),
}
PRED_TRACKS = {
    "yolo11n + ByteTrack": "yolo11n_bytetrack",
    "yolo11n + DeepSORT": "yolo11n_deepsort",
    "yolo11x + ByteTrack": "yolo11x_bytetrack",
    "yolo11x + DeepSORT": "yolo11x_deepsort",
}
TRANSFER_THRESH_PX = 3.0
PROX_CIRCLE_R_M = 0.75
# Display height of each bird's-eye view; it keeps its true shape and is centred.
BIRDSEYE_HEIGHT_PX = 620
# Display height of the camera frame (your calibration only), centred.
CAMERA_HEIGHT_PX = 560


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def cached_frames(cam_id: str) -> pd.DataFrame:
    return annotated_frames(DATA_ROOT, cam_id)


@st.cache_data(show_spinner=False)
def cached_annotations(cam_id: str) -> pd.DataFrame:
    return load_annotations(resolve_dataset_root(DATA_ROOT), cam_id)


@st.cache_data(show_spinner=False)
def cached_config(cam_id: str) -> dict[str, Any]:
    return load_event_config(event_config_path(cam_id))


@st.cache_data(show_spinner=False)
def cached_pose(cam_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    K, R, t = load_camera_calibration(DATA_ROOT, cam_id)
    H_w2i = ground_homography(K, R, t)
    H_i2w = invert_homography(H_w2i)
    return K, R, t, H_w2i, H_i2w


@st.cache_data(show_spinner=False)
def cached_calib_points(cam_id: str, n_points: int) -> tuple[np.ndarray, np.ndarray]:
    layout = "n4" if int(n_points) == 4 else "n12"
    world, pixels = choose_calibration_points(cam_id, layout=layout)
    return world, pixels


@st.cache_data(show_spinner=False)
def cached_gt_events(cam_id: str) -> pd.DataFrame:
    path = project_root() / "outputs" / f"gt_events_{cam_id}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run scripts/make_gt_events.py --cam {cam_id}")
    return pd.read_csv(path)


@st.cache_data(show_spinner=False, max_entries=60)
def cached_image(cam_id: str, frame_idx: int) -> np.ndarray:
    frames = cached_frames(cam_id)
    row = frames.loc[frames["frame_idx"] == int(frame_idx)]
    if row.empty:
        raise ValueError(f"No frame_idx {frame_idx} for {cam_id}")
    path = Path(str(row.iloc[0]["image_path"]))
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


@st.cache_data(show_spinner=False)
def cached_pred_feet(model_key: str) -> pd.DataFrame:
    """Bottom-center pixels with H*-matched person_id for one C1 tracker."""
    tracks_dir = project_root() / "results" / "tracks"
    tracks = pd.read_csv(tracks_dir / f"tracks_C1_{model_key}.csv")
    idmap = pd.read_csv(tracks_dir / f"idmap_C1_{model_key}.csv")
    validate_tracks(tracks)
    relabeled, _dropped = relabel_tracks(tracks, idmap)
    u = (relabeled["xmin"].to_numpy(dtype=float) + relabeled["xmax"].to_numpy(dtype=float)) / 2.0
    v = relabeled["ymax"].to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "time_sec": relabeled["time_sec"].to_numpy(dtype=float),
            "person_id": relabeled["person_id"].to_numpy(dtype=int),
            "u": u,
            "v": v,
        }
    )


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def bump_homography(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    axis: str,
    angle_deg: float,
    seed: int,
) -> np.ndarray:
    """World-to-image H after a small camera-frame rotation (or H* if none/0°)."""
    if axis == "none" or float(angle_deg) <= 0.0:
        return ground_homography(K, R, t)
    rng = np.random.default_rng(int(seed))
    sign = float(rng.choice([-1.0, 1.0]))
    rvec = AXIS_VECTORS[axis] * (sign * math.radians(float(angle_deg)))
    R_delta, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    R_bumped = R_delta @ np.asarray(R, dtype=np.float64)
    t_bumped = R_delta @ np.asarray(t, dtype=np.float64).reshape(3, 1)
    return ground_homography(K, R_bumped, t_bumped)


def clicked_pixels(
    exact_pixels: np.ndarray,
    eps_px: float,
    outlier_px: float,
    seed: int,
) -> tuple[np.ndarray, int | None]:
    """Perturb every point by eps_px; optionally shove one point by outlier_px."""
    rng = np.random.default_rng(int(seed))
    clicked = perturb_pixels(exact_pixels, float(eps_px), rng)
    outlier_index: int | None = None
    if float(outlier_px) > 0.0:
        outlier_index = int(rng.integers(0, len(exact_pixels)))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        clicked[outlier_index] = clicked[outlier_index] + float(outlier_px) * np.array(
            [math.cos(angle), math.sin(angle)], dtype=np.float64
        )
    return clicked, outlier_index


def estimate_H_system(
    pixels: np.ndarray,
    world_pts: np.ndarray,
    estimator: str,
) -> np.ndarray:
    if estimator == "RANSAC":
        return ransac_homography_exhaustive(pixels, world_pts, threshold_px=TRANSFER_THRESH_PX)["H"]
    return normalized_dlt(pixels, world_pts)


def detect_all(tracks: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    zone = detect_zone_events(tracks, cfg["zones"], cfg)
    dwell = detect_dwell_events(zone, cfg)
    prox = detect_proximity_events(tracks, cfg)
    return pd.concat([zone, dwell, prox], ignore_index=True)


def _rgb(color: tuple[float, float, float]) -> tuple[int, int, int]:
    return tuple(int(round(c * 255)) for c in color)  # type: ignore[return-value]


def _bgr(color: tuple[float, float, float]) -> tuple[int, int, int]:
    r, g, b = _rgb(color)
    return b, g, r


# ---------------------------------------------------------------------------
# Scenario compute (cached — rerun only when calibration settings change)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Recomputing calibration / events…")
def compute_scenario(
    cam_id: str,
    track_source: str,
    n_points: int,
    eps_px: float,
    seed: int,
    outlier_px: float,
    estimator: str,
    bump_axis: str,
    bump_angle: float,
) -> dict[str, Any]:
    """Estimate H, lift feet for the whole clip, detect events, and score."""
    cfg = cached_config(cam_id)
    annotations = cached_annotations(cam_id)
    K, R, t, H_star_w2i, H_star_i2w = cached_pose(cam_id)
    world_pts, exact_pixels = cached_calib_points(cam_id, n_points)
    gt_events = cached_gt_events(cam_id)

    clicked, outlier_index = clicked_pixels(exact_pixels, eps_px, outlier_px, seed)
    H_system = estimate_H_system(clicked, world_pts, estimator)
    inlier_mask = None
    if estimator == "RANSAC":
        inlier_mask = ransac_homography_exhaustive(
            clicked, world_pts, threshold_px=TRANSFER_THRESH_PX
        )["inlier_mask"]
    H_project = bump_homography(K, R, t, bump_axis, bump_angle, seed)

    visible = annotations.loc[
        annotations["visible"], ["time_sec", "person_id", "X_m", "Y_m", "frame_idx"]
    ].copy()
    true_xy = visible[["X_m", "Y_m"]].to_numpy(dtype=np.float64)

    if track_source == "ground_truth":
        # True image feet under (possibly bumped) pose; lift with the system H.
        true_uv = world_to_image(H_project, true_xy)
        est_xy = image_to_world(H_system, true_uv)
        est_uv = true_uv.copy()
        persons = visible["person_id"].to_numpy(dtype=int)
        times = visible["time_sec"].to_numpy(dtype=float)
        frame_idxs = visible["frame_idx"].to_numpy(dtype=int)
        true_xy_aligned = true_xy
    else:
        feet = cached_pred_feet(track_source)
        # Align predicted feet to GT by (time, person) for error / green markers.
        est_uv = feet[["u", "v"]].to_numpy(dtype=np.float64)
        est_xy = image_to_world(H_system, est_uv)
        pred = pd.DataFrame(
            {
                "time_sec": feet["time_sec"].to_numpy(dtype=float),
                "person_id": feet["person_id"].to_numpy(dtype=int),
                "X_est": est_xy[:, 0],
                "Y_est": est_xy[:, 1],
                "u": est_uv[:, 0],
                "v": est_uv[:, 1],
            }
        )
        # Round times to match annotation grid (2 fps).
        pred["_t"] = np.round(pred["time_sec"] * 2.0) / 2.0
        gt = visible.copy()
        gt["_t"] = np.round(gt["time_sec"] * 2.0) / 2.0
        merged = pred.merge(
            gt[["_t", "person_id", "X_m", "Y_m", "frame_idx", "time_sec"]],
            on=["_t", "person_id"],
            how="inner",
            suffixes=("", "_gt"),
        )
        if merged.empty:
            raise RuntimeError("No overlapping predicted/GT feet after idmap matching.")
        true_xy_aligned = merged[["X_m", "Y_m"]].to_numpy(dtype=np.float64)
        est_xy = merged[["X_est", "Y_est"]].to_numpy(dtype=np.float64)
        est_uv = merged[["u", "v"]].to_numpy(dtype=np.float64)
        true_uv = world_to_image(H_star_w2i, true_xy_aligned)
        persons = merged["person_id"].to_numpy(dtype=int)
        times = merged["time_sec"].to_numpy(dtype=float)
        frame_idxs = merged["frame_idx"].to_numpy(dtype=int)

    positions = pd.DataFrame(
        {
            "frame_idx": frame_idxs,
            "time_sec": times,
            "person_id": persons,
            "X_true": true_xy_aligned[:, 0],
            "Y_true": true_xy_aligned[:, 1],
            "X_est": np.round(est_xy[:, 0], 6),
            "Y_est": np.round(est_xy[:, 1], 6),
            "u_true": true_uv[:, 0],
            "v_true": true_uv[:, 1],
            "u_est": est_uv[:, 0],
            "v_est": est_uv[:, 1],
        }
    )
    err = np.linalg.norm(
        positions[["X_est", "Y_est"]].to_numpy() - positions[["X_true", "Y_true"]].to_numpy(),
        axis=1,
    )
    mean_pos_error = float(np.mean(err)) if len(err) else float("nan")

    est_tracks = positions[["time_sec", "person_id", "X_est", "Y_est"]].rename(
        columns={"X_est": "X_m", "Y_est": "Y_m"}
    )
    pred_events = detect_all(est_tracks, cfg)
    scores, _matches = score_events(gt_events, pred_events, cfg)
    score_all = scores.loc[
        scores["zone_id"] == "all", ["event_type", "tp", "fp", "fn", "precision", "recall", "f1"]
    ].copy()

    return {
        "positions": positions,
        "pred_events": pred_events,
        "gt_events": gt_events,
        "scores": score_all,
        "mean_pos_error": mean_pos_error,
        "world_pts": world_pts,
        "exact_pixels": exact_pixels,
        "clicked_pixels": clicked,
        "outlier_index": outlier_index,
        "inlier_mask": inlier_mask,
        "H_star_w2i": H_star_w2i,
        "cfg": cfg,
    }


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def draw_camera_panel(
    image_bgr: np.ndarray,
    scenario: dict[str, Any],
    frame_idx: int,
) -> np.ndarray:
    canvas = image_bgr.copy()
    H = scenario["H_star_w2i"]
    cfg = scenario["cfg"]
    # Zones with true H*.
    for zone in cfg["zones"]:
        poly = np.asarray(zone["polygon"], dtype=np.float64)
        uv = world_to_image(H, poly)
        pts = np.round(uv).astype(np.int32).reshape(-1, 1, 2)
        color = _bgr(ZONE_COLORS.get(str(zone["id"]), (0.8, 0.8, 0.8)))
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [pts], color)
        canvas = cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0)
        cv2.polylines(canvas, [pts], True, color, 2, cv2.LINE_AA)

    # Calibration points: true green, clicked red.
    exact = np.round(scenario["exact_pixels"]).astype(np.int32)
    clicked = np.round(scenario["clicked_pixels"]).astype(np.int32)
    for i, (t_pt, c_pt) in enumerate(zip(exact, clicked)):
        cv2.circle(canvas, (int(t_pt[0]), int(t_pt[1])), 7, (0, 200, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, (int(c_pt[0]), int(c_pt[1])), 7, (0, 0, 220), 2, cv2.LINE_AA)
        cv2.line(
            canvas,
            (int(t_pt[0]), int(t_pt[1])),
            (int(c_pt[0]), int(c_pt[1])),
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        if scenario["outlier_index"] is not None and i == scenario["outlier_index"]:
            cv2.circle(canvas, (int(c_pt[0]), int(c_pt[1])), 12, (0, 0, 255), 2, cv2.LINE_AA)
        mask = scenario.get("inlier_mask")
        if mask is not None and not bool(mask[i]):
            # Click rejected by RANSAC: cross it out.
            x, y = int(c_pt[0]), int(c_pt[1])
            for dx, dy in ((14, 14), (14, -14)):
                start, end = (x - dx, y - dy), (x + dx, y + dy)
                cv2.line(canvas, start, end, (255, 255, 255), 5, cv2.LINE_AA)
                cv2.line(canvas, start, end, (0, 0, 255), 3, cv2.LINE_AA)

    # Feet for this frame.
    frame_rows = scenario["positions"].loc[scenario["positions"]["frame_idx"] == int(frame_idx)]
    for row in frame_rows.itertuples(index=False):
        tu, tv = int(round(row.u_true)), int(round(row.v_true))
        eu, ev = int(round(row.u_est)), int(round(row.v_est))
        cv2.circle(canvas, (tu, tv), 5, (0, 220, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, (eu, ev), 5, (0, 0, 220), -1, cv2.LINE_AA)
        cv2.line(canvas, (tu, tv), (eu, ev), (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        f"{cfg['camera']}  frame {frame_idx}",
        (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"{cfg['camera']}  frame {frame_idx}",
        (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def draw_birdseye(
    scenario: dict[str, Any],
    frame_idx: int,
    cam_id: str,
    title: str = "Bird's-eye (current frame)",
    limits: tuple[float, float, float, float] | None = None,
) -> plt.Figure:
    cfg = scenario["cfg"]
    positions = scenario["positions"]
    frame_rows = positions.loc[positions["frame_idx"] == int(frame_idx)]
    t_now = float(frame_rows["time_sec"].iloc[0]) if len(frame_rows) else frame_idx / 2.0

    fig, ax = plt.subplots(figsize=(4.4, 5.6))
    for zone in cfg["zones"]:
        poly = np.asarray(zone["polygon"], dtype=np.float64)
        color = ZONE_COLORS.get(str(zone["id"]), (0.7, 0.7, 0.7))
        closed = np.vstack([poly, poly[0]])
        ax.fill(poly[:, 0], poly[:, 1], color=color, alpha=0.25)
        ax.plot(closed[:, 0], closed[:, 1], color=color, linewidth=2)
        center = poly.mean(axis=0)
        ax.text(center[0], center[1], str(zone["name"]), ha="center", va="center", fontsize=8)

    if len(frame_rows):
        xt = frame_rows["X_true"].to_numpy()
        yt = frame_rows["Y_true"].to_numpy()
        xe = frame_rows["X_est"].to_numpy()
        ye = frame_rows["Y_est"].to_numpy()
        ax.scatter(xt, yt, c="green", s=28, zorder=3, label="true")
        ax.scatter(xe, ye, c="red", s=28, zorder=3, label="estimated")
        for x0, y0, x1, y1 in zip(xt, yt, xe, ye):
            ax.plot([x0, x1], [y0, y1], color="0.45", linewidth=0.8, zorder=2)

    # Active proximity alarms (estimated).
    prox = scenario["pred_events"]
    if not prox.empty:
        active = prox.loc[
            (prox["event_type"] == "proximity")
            & (prox["start_time"] <= t_now)
            & (prox["end_time"] >= t_now)
        ]
        est = frame_rows.set_index("person_id")
        for row in active.itertuples(index=False):
            a, b = int(row.person_a), int(row.person_b)
            if a not in est.index or b not in est.index:
                continue
            pa = est.loc[a]
            pb = est.loc[b]
            if isinstance(pa, pd.DataFrame):
                pa = pa.iloc[0]
            if isinstance(pb, pd.DataFrame):
                pb = pb.iloc[0]
            mx = 0.5 * (float(pa["X_est"]) + float(pb["X_est"]))
            my = 0.5 * (float(pa["Y_est"]) + float(pb["Y_est"]))
            circle = plt.Circle(
                (mx, my), PROX_CIRCLE_R_M, fill=False, color="red", linewidth=1.8, zorder=4
            )
            ax.add_patch(circle)

    cam_xy = camera_ground_xy(cam_id)
    ax.scatter([cam_xy[0]], [cam_xy[1]], c="black", marker="^", s=60, zorder=5, label="camera")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    if title:
        ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    ax.grid(True, alpha=0.3)
    if limits is not None:
        ax.set_xlim(limits[0], limits[1])
        ax.set_ylim(limits[2], limits[3])
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", fontsize=6, frameon=True)
    fig.tight_layout()
    return fig


def birdseye_limits(
    scenarios: list[dict[str, Any]], frame_idx: int, cam_id: str
) -> tuple[float, float, float, float]:
    """Shared axis limits so both bird's-eye panels use the same scale."""
    xs: list[float] = []
    ys: list[float] = []
    for zone in scenarios[0]["cfg"]["zones"]:
        poly = np.asarray(zone["polygon"], dtype=np.float64)
        xs.extend(poly[:, 0])
        ys.extend(poly[:, 1])
    for scenario in scenarios:
        rows = scenario["positions"].loc[scenario["positions"]["frame_idx"] == int(frame_idx)]
        xs.extend(rows["X_true"].to_numpy())
        ys.extend(rows["Y_true"].to_numpy())
        xs.extend(rows["X_est"].to_numpy())
        ys.extend(rows["Y_est"].to_numpy())
    cam_xy = camera_ground_xy(cam_id)
    xs.append(float(cam_xy[0]))
    ys.append(float(cam_xy[1]))
    pad = 1.0
    return min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad


def draw_timeline(rows: list[tuple[str, pd.DataFrame, float]], frame_idx: int) -> plt.Figure:
    """One panel per event type, one bar row per source (label, events, alpha)."""
    t_now = frame_idx / 2.0
    n_rows = len(rows)
    fig, axes = plt.subplots(3, 1, figsize=(12, 1.0 + 0.85 * n_rows), sharex=True)
    for ax, event_type in zip(axes, ("zone", "dwell", "proximity")):
        color = EVENT_COLORS[event_type]
        for index, (_label, table, alpha) in enumerate(rows):
            y0 = n_rows - 1 - index
            if table.empty:
                continue
            subset = table.loc[table["event_type"] == event_type]
            ax.broken_barh(
                [(float(r.start_time), max(float(r.duration), 0.25)) for r in subset.itertuples()],
                (y0 + 0.15, 0.7),
                facecolors=color,
                alpha=alpha,
                edgecolors="none",
            )
        ax.axvline(t_now, color="black", linewidth=1.2)
        ax.set_ylim(0, n_rows)
        ax.set_yticks([n_rows - 1 - i + 0.5 for i in range(n_rows)])
        ax.set_yticklabels([label for label, _table, _alpha in rows], fontsize=8)
        ax.set_ylabel(event_type)
        ax.grid(True, axis="x", alpha=0.25)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    return fig


def centered_image(png: bytes, height_px: int) -> None:
    """Show a PNG centred at a fixed height, keeping its aspect ratio."""
    encoded = base64.b64encode(png).decode("ascii")
    st.markdown(
        f'<div style="text-align:center"><img src="data:image/png;base64,{encoded}"'
        f' style="height:{height_px}px;width:auto;max-width:100%;object-fit:contain"></div>',
        unsafe_allow_html=True,
    )


def figure_png(fig: plt.Figure) -> bytes:
    """Render a figure to PNG so it can be shown at a fixed size."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def event_scores(scenario: dict[str, Any]) -> pd.DataFrame:
    """Precision, recall and F1 per event type (rows Zone, Dwell, Proximity)."""
    scores = scenario["scores"].set_index("event_type")
    table = pd.DataFrame(
        {
            "Precision": scores["precision"],
            "Recall": scores["recall"],
            "F1": scores["f1"],
        }
    ).reindex(["zone", "dwell", "proximity"])
    table.index = ["Zone", "Dwell", "Proximity"]
    return table


def event_counts(scenario: dict[str, Any]) -> pd.DataFrame:
    """True, false and missed alarms per event type (rows Zone, Dwell, Proximity)."""
    scores = scenario["scores"].set_index("event_type")
    table = pd.DataFrame(
        {
            "True alarms": scores["tp"],
            "False alarms": scores["fp"],
            "Missed alarms": scores["fn"],
        }
    ).reindex(["zone", "dwell", "proximity"])
    table.index = ["Zone", "Dwell", "Proximity"]
    return table.astype(int)


def answer_key_note(scenario: dict[str, Any]) -> str:
    """Number of answer-key alarms per event type (true + missed)."""
    counts = event_counts(scenario)
    total = counts["True alarms"] + counts["Missed alarms"]
    return "Answer key: " + ", ".join(f"{int(n)} {name.lower()}" for name, n in total.items())


def show_counts(scenario: dict[str, Any], reference: dict[str, Any] | None = None) -> None:
    """Alarm counts; red/green where they are worse/better than reference."""
    table = event_counts(scenario)
    styler = table.style
    if reference is not None:
        diff = (table - event_counts(reference)).to_numpy()
        # More true alarms is better; more false or missed alarms is worse.
        sign = np.array([1, -1, -1])
        better = diff * sign
        worse_style, better_style = "color: #d03b3b", "color: #2e9b4f"
        colors = np.where(better < 0, worse_style, np.where(better > 0, better_style, ""))
        styles = pd.DataFrame(colors, index=table.index, columns=table.columns)
        styler = styler.apply(lambda _df: styles, axis=None)
    st.dataframe(styler, use_container_width=True, height=35 * (len(table) + 1) + 3)


def show_scores(
    scenario: dict[str, Any], heading: str, reference: dict[str, Any] | None = None
) -> None:
    """One score table; cells are red/green where they are worse/better than reference."""
    table = event_scores(scenario)
    styler = table.style.format("{:.2f}")
    if reference is not None:
        diff = (table - event_scores(reference)).to_numpy()
        worse, better = "color: #d03b3b", "color: #2e9b4f"
        colors = np.where(diff < -0.005, worse, np.where(diff > 0.005, better, ""))
        styles = pd.DataFrame(colors, index=table.index, columns=table.columns)
        styler = styler.apply(lambda _df: styles, axis=None)
    st.markdown(f"**{heading}**")
    st.dataframe(styler, use_container_width=True, height=35 * (len(table) + 1) + 3)
    error = scenario["mean_pos_error"]
    note = f"Position error {error:.2f} m"
    if reference is not None:
        note += f" ({error - reference['mean_pos_error']:+.2f} m)"
    st.caption(note)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


# Default value of every sidebar control. "Reset" puts all of them back.
DEFAULTS: dict[str, Any] = {
    "cam_id": "C1",
    "track_label": "ground truth",
    "n_points": 4,
    "eps_px": 0.0,
    "seed": 0,
    "outlier_px": 0.0,
    "estimator": "DLT",
    "bump_axis": "none",
    "bump_angle": 0.0,
    "frame_slider": 0,
    "playing": False,
}


# Runs when "Reset" is clicked, before the page redraws, so it can set every
# control's stored value back to its default and stop playback.
def reset_all() -> None:
    for key, value in DEFAULTS.items():
        st.session_state[key] = value
    st.session_state.pop("_next_frame", None)


def sidebar() -> dict[str, Any]:
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)
    st.sidebar.header("Settings")
    cam_id = st.sidebar.selectbox("Camera", ["C1", "C6"], key="cam_id")

    track_labels = ["ground truth"]
    if cam_id == "C1":
        track_labels.extend(PRED_TRACKS.keys())
    if st.session_state.track_label not in track_labels:
        st.session_state.track_label = "ground truth"
    track_label = st.sidebar.selectbox("Tracks", track_labels, key="track_label")
    track_source = "ground_truth" if track_label == "ground truth" else PRED_TRACKS[track_label]
    if cam_id == "C6" and track_source != "ground_truth":
        st.sidebar.warning("Predicted tracks are only available for C1.")
        track_source = "ground_truth"

    st.sidebar.subheader("Calibration")
    n_points = st.sidebar.selectbox("Number of points", [4, 12], key="n_points")
    eps_px = st.sidebar.slider("Click noise ε (px)", 0.0, 10.0, step=0.5, key="eps_px")
    seed = st.sidebar.number_input("Random seed", min_value=0, max_value=10_000, step=1, key="seed")
    outlier_px = st.sidebar.slider("One bad point (px)", 0.0, 50.0, step=1.0, key="outlier_px")
    estimator = st.sidebar.selectbox(
        "Estimator",
        ["DLT", "RANSAC"],
        key="estimator",
        disabled=int(n_points) == 4,
        help="DLT uses every click (least squares). RANSAC finds and drops a bad click, "
        "which needs more than 4 points: with 4 there is nothing to check a click against.",
    )
    if int(n_points) == 4:
        st.sidebar.caption("RANSAC needs 12 points")
        estimator = "DLT"

    st.sidebar.subheader("Camera bump")
    bump_axis = st.sidebar.selectbox("Axis", ["none", "pitch", "yaw", "roll"], key="bump_axis")
    bump_angle = st.sidebar.slider("Angle (deg)", 0.0, 1.0, step=0.05, key="bump_angle")

    st.sidebar.subheader("Frame")
    frames = cached_frames(cam_id)
    n_frames = int(frames["frame_idx"].max())
    # Play mode stores the next frame here; it is applied before the slider is drawn,
    # because Streamlit does not allow changing a slider's value after it is drawn.
    if "_next_frame" in st.session_state:
        st.session_state.frame_slider = st.session_state.pop("_next_frame")
    if st.session_state.frame_slider > n_frames:
        st.session_state.frame_slider = 0
    frame_idx = st.sidebar.slider("Frame", 0, n_frames, step=1, key="frame_slider")

    cols = st.sidebar.columns(2)
    playing = cols[0].checkbox("Play", key="playing")
    cols[1].button("Reset", on_click=reset_all, help="Put every setting back to its default")

    return {
        "cam_id": normalize_cam_id(cam_id),
        "track_source": track_source,
        "n_points": int(n_points),
        "eps_px": float(eps_px),
        "seed": int(seed),
        "outlier_px": float(outlier_px),
        "estimator": estimator,
        "bump_axis": bump_axis,
        "bump_angle": float(bump_angle),
        "frame_idx": int(frame_idx),
        "playing": playing,
        "n_frames": n_frames,
    }


def main() -> None:
    st.set_page_config(page_title="Calibration-Aware Safety Events", layout="wide")
    # Streamlit fades the page while it reruns after every change, which looks
    # like a blink during the demo. Keep the old content fully visible instead.
    st.markdown(
        "<style>.stale-element, [data-stale='true'] "
        "{opacity: 1 !important; transition: none !important;}</style>",
        unsafe_allow_html=True,
    )
    st.markdown("### Calibration-Aware Safety Events")
    st.caption(
        "Left: perfect calibration (true H*). Right: your calibration settings. "
        "Zones are drawn with the true H* in both."
    )

    opts = sidebar()
    # Exact clicks, no bad click, no bump: DLT reproduces H*.
    perfect = compute_scenario(
        opts["cam_id"], opts["track_source"], opts["n_points"], 0.0, 0, 0.0, "DLT", "none", 0.0
    )
    yours = compute_scenario(
        opts["cam_id"],
        opts["track_source"],
        opts["n_points"],
        opts["eps_px"],
        opts["seed"],
        opts["outlier_px"],
        opts["estimator"],
        opts["bump_axis"],
        opts["bump_angle"],
    )

    frame_idx = opts["frame_idx"]
    image = cached_image(opts["cam_id"], frame_idx)
    limits = birdseye_limits([perfect, yours], frame_idx, opts["cam_id"])

    settings = f"{opts['n_points']} pts · ε={opts['eps_px']:g} px"
    if opts["outlier_px"] > 0:
        settings += f" · bad click {opts['outlier_px']:g} px"
    if opts["estimator"] == "RANSAC":
        settings += " · RANSAC"
    if opts["bump_axis"] != "none" and opts["bump_angle"] > 0:
        settings += f" · {opts['bump_axis']} {opts['bump_angle']:g}°"

    panels = (
        (perfect, "Perfect calibration", "true H*", None),
        (yours, "Your calibration", settings, perfect),
    )
    camera_tab, bird_tab, scores_tab, timeline_tab = st.tabs(
        ["Camera", "Bird's-eye", "Scores", "Event timeline"]
    )
    with camera_tab:
        # Only your calibration: with perfect calibration the estimated feet sit
        # exactly on the true ones, so that image adds nothing.
        st.markdown(f"**Your calibration** · {settings}")
        st.caption(
            "Green: true feet and exact calibration points. Red: estimated feet and your clicks."
        )
        rgb = draw_camera_panel(image, yours, frame_idx)
        ok, buffer = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if ok:
            centered_image(buffer.tobytes(), CAMERA_HEIGHT_PX)
    with bird_tab:
        # Side by side on the same scale.
        for column, (scenario, heading, note, _reference) in zip(st.columns(2), panels):
            with column:
                st.markdown(f"**{heading}** · {note}")
                bird = draw_birdseye(scenario, frame_idx, opts["cam_id"], title="", limits=limits)
                # Centred in its half at a fixed height, keeping its true shape.
                centered_image(figure_png(bird), BIRDSEYE_HEIGHT_PX)
    with scores_tab:
        st.caption(
            f"Whole clip. Red: worse than perfect calibration; green: better. "
            f"{answer_key_note(perfect)} alarms."
        )
        for column, (scenario, heading, _note, reference) in zip(st.columns(2), panels):
            with column:
                show_scores(scenario, heading, reference)
                show_counts(scenario, reference)
    with timeline_tab:
        st.caption("Whole clip; the black line marks the current frame.")
        timeline = draw_timeline(
            [
                ("answer key", perfect["gt_events"], 0.9),
                ("perfect", perfect["pred_events"], 0.65),
                ("yours", yours["pred_events"], 0.45),
            ],
            frame_idx,
        )
        st.image(figure_png(timeline), use_container_width=True)

    if opts["playing"]:
        time.sleep(0.15)
        st.session_state["_next_frame"] = (frame_idx + 1) % (opts["n_frames"] + 1)
        st.rerun()


if __name__ == "__main__":
    main()