#!/usr/bin/env python3
"""Standalone demo: detect people on two C1 frames and show a 1° pitch bump.

Runs without the full WILDTRACK dataset. Uses the two frames and C1
calibration under demo/, pretrained YOLO11n (weights download on first
run), the C1 zones in configs/events.yaml, and the same camera-bump math
as scripts/run_sweep_bump.py.

Example:
    python demo.py
    python demo.py --device mps --limit 1
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.events import load_event_config, signed_distance_to_polygon
from src.geometry import (
    ground_homography,
    image_to_world,
    invert_homography,
    load_camera_calibration,
)
from src.tracking import PERSON_CLASS_ID

# Same camera-frame axes and bump as scripts/run_sweep_bump.bump_pose
# (src/perturb.py covers click noise only).
_AXIS_VECTORS = {
    "pitch": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "yaw": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "roll": np.array([0.0, 0.0, 1.0], dtype=np.float64),
}

ZONE_FACE = {
    "near": (0.95, 0.55, 0.20, 0.28),
    "medium": (0.20, 0.70, 0.35, 0.28),
    "far": (0.25, 0.45, 0.90, 0.28),
}
ZONE_EDGE = {
    "near": (0.90, 0.40, 0.10),
    "medium": (0.10, 0.55, 0.25),
    "far": (0.15, 0.35, 0.80),
}


def bump_pose(
    R: np.ndarray,
    t: np.ndarray,
    axis: str,
    angle_deg: float,
    sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate the camera about its optical centre: R' = RΔ R, t' = RΔ t."""
    if axis not in _AXIS_VECTORS:
        raise ValueError(f"Unknown axis {axis!r}")
    rvec = _AXIS_VECTORS[axis] * (float(sign) * math.radians(float(angle_deg)))
    R_delta, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    R_bumped = R_delta @ np.asarray(R, dtype=np.float64)
    t_bumped = R_delta @ np.asarray(t, dtype=np.float64).reshape(3, 1)
    return R_bumped, t_bumped


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--demo-dir",
        type=Path,
        default=ROOT / "demo",
        help="folder with frames/ and calibrations/ (default: ./demo)",
    )
    parser.add_argument(
        "--events",
        type=Path,
        default=ROOT / "configs" / "events.yaml",
        help="C1 event config (default: configs/events.yaml)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "demo_output",
        help="where to write frame_*.png (default: ./demo_output)",
    )
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument(
        "--device",
        default="cpu",
        help="ultralytics device (default: cpu; pass mps or 0 for GPU)",
    )
    parser.add_argument(
        "--bump-deg",
        type=float,
        default=1.0,
        help="pitch bump in degrees (default: 1)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="only the first N frames (for a quick test)",
    )
    return parser.parse_args(argv)


def list_frames(demo_dir: Path) -> list[Path]:
    frames_dir = demo_dir / "frames"
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"No frames directory: {frames_dir}")
    frames = sorted(
        path
        for path in frames_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.is_file()
    )
    if not frames:
        raise FileNotFoundError(f"No images in {frames_dir}")
    return frames


def detect_people(
    model,
    image_bgr: np.ndarray,
    *,
    conf: float,
    imgsz: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return xyxy boxes (N, 4) and confidences (N,) for the person class."""
    result = model.predict(
        image_bgr,
        classes=[PERSON_CLASS_ID],
        conf=conf,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )[0]
    if result.boxes is None or len(result.boxes) == 0:
        return np.zeros((0, 4), dtype=np.float64), np.zeros(0, dtype=np.float64)
    boxes = result.boxes.xyxy.cpu().numpy().astype(np.float64)
    scores = result.boxes.conf.cpu().numpy().astype(np.float64)
    return boxes, scores


def foot_points_from_boxes(boxes: np.ndarray) -> np.ndarray:
    """Box bottom-centre in pixel coordinates, shape (N, 2)."""
    if len(boxes) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    u = 0.5 * (boxes[:, 0] + boxes[:, 2])
    v = boxes[:, 3]
    return np.column_stack([u, v])


def zones_for_points(xy: np.ndarray, zones: list[dict]) -> list[str]:
    """Zone id for each ground point, or 'outside'."""
    labels: list[str] = []
    for point in xy:
        label = "outside"
        for zone in zones:
            if float(signed_distance_to_polygon(point.reshape(1, 2), zone["polygon"])[0]) >= 0.0:
                label = str(zone["id"])
                break
        labels.append(label)
    return labels


def format_zone_summary(labels: list[str]) -> str:
    inside = [(index, zone) for index, zone in enumerate(labels) if zone != "outside"]
    if not inside:
        return "nobody inside a zone"
    parts = [f"det {index} in {zone}" for index, zone in inside]
    return "; ".join(parts)


def draw_camera_panel(
    ax,
    image_bgr: np.ndarray,
    boxes: np.ndarray,
    feet: np.ndarray,
) -> None:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    ax.imshow(rgb)
    for box, foot in zip(boxes, feet):
        x1, y1, x2, y2 = box
        ax.add_patch(
            plt.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor="lime",
                linewidth=1.5,
            )
        )
        ax.plot(foot[0], foot[1], "o", color="yellow", markersize=4)
    ax.set_title("Camera (boxes + feet)", fontsize=10)
    ax.set_axis_off()


def draw_birdseye_panel(
    ax,
    zones: list[dict],
    xy_star: np.ndarray,
    xy_bump: np.ndarray,
) -> None:
    for zone in zones:
        poly = np.asarray(zone["polygon"], dtype=np.float64)
        closed = np.vstack([poly, poly[0]])
        face = ZONE_FACE.get(str(zone["id"]), (0.7, 0.7, 0.7, 0.25))
        edge = ZONE_EDGE.get(str(zone["id"]), (0.4, 0.4, 0.4))
        ax.fill(poly[:, 0], poly[:, 1], color=face)
        ax.plot(closed[:, 0], closed[:, 1], color=edge, linewidth=2)
        center = poly.mean(axis=0)
        ax.text(center[0], center[1], str(zone["name"]), ha="center", va="center", fontsize=8)

    if len(xy_star):
        ax.scatter(
            xy_star[:, 0],
            xy_star[:, 1],
            c="green",
            s=36,
            zorder=3,
            label="H*",
        )
    if len(xy_bump):
        ax.scatter(
            xy_bump[:, 0],
            xy_bump[:, 1],
            c="red",
            s=36,
            zorder=3,
            label="1° pitch bump",
        )
    for a, b in zip(xy_star, xy_bump):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="0.45", linewidth=0.8, zorder=2)

    xs = [float(v) for zone in zones for v in zone["polygon"][:, 0]]
    ys = [float(v) for zone in zones for v in zone["polygon"][:, 1]]
    if len(xy_star):
        xs.extend(xy_star[:, 0].tolist())
        ys.extend(xy_star[:, 1].tolist())
    if len(xy_bump):
        xs.extend(xy_bump[:, 0].tolist())
        ys.extend(xy_bump[:, 1].tolist())
    pad = 2.0
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Bird's-eye (green = H*, red = bump)", fontsize=10)
    ax.legend(loc="upper left", fontsize=7, frameon=True)


def save_frame_figure(
    path: Path,
    image_bgr: np.ndarray,
    boxes: np.ndarray,
    feet: np.ndarray,
    zones: list[dict],
    xy_star: np.ndarray,
    xy_bump: np.ndarray,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2))
    draw_camera_panel(axes[0], image_bgr, boxes, feet)
    draw_birdseye_panel(axes[1], zones, xy_star, xy_bump)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_demo(args: argparse.Namespace) -> list[Path]:
    demo_dir = Path(args.demo_dir)
    frames = list_frames(demo_dir)
    if args.limit is not None:
        frames = frames[: max(0, int(args.limit))]
    if not frames:
        raise ValueError("--limit left no frames to process")

    cfg = load_event_config(args.events)
    zones = cfg["zones"]
    K, R, t = load_camera_calibration(demo_dir, "C1")
    H_star_i2w = invert_homography(ground_homography(K, R, t))
    R_bumped, t_bumped = bump_pose(R, t, "pitch", args.bump_deg, sign=1.0)
    H_bump_i2w = invert_homography(ground_homography(K, R_bumped, t_bumped))

    from ultralytics import YOLO

    model = YOLO(args.model)
    # Warm-up so the first timed frame is not dominated by weight load.
    warm = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
    if warm is None:
        raise FileNotFoundError(f"Could not read {frames[0]}")
    model.predict(
        warm,
        classes=[PERSON_CLASS_ID],
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        verbose=False,
    )

    out_dir = Path(args.out_dir)
    written: list[Path] = []
    start = time.perf_counter()
    for index, frame_path in enumerate(frames):
        image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read {frame_path}")
        boxes, _scores = detect_people(
            model,
            image,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
        )
        feet = foot_points_from_boxes(boxes)
        xy_star = image_to_world(H_star_i2w, feet) if len(feet) else np.zeros((0, 2))
        xy_bump = image_to_world(H_bump_i2w, feet) if len(feet) else np.zeros((0, 2))
        labels_star = zones_for_points(xy_star, zones)
        labels_bump = zones_for_points(xy_bump, zones)
        if len(xy_star):
            mean_shift = float(np.mean(np.linalg.norm(xy_bump - xy_star, axis=1)))
        else:
            mean_shift = float("nan")

        out_path = out_dir / f"frame_{index}.png"
        save_frame_figure(out_path, image, boxes, feet, zones, xy_star, xy_bump)
        written.append(out_path)

        print(f"{frame_path.name}: {len(boxes)} people detected")
        print(f"  H*: {format_zone_summary(labels_star)}")
        print(f"  bump ({args.bump_deg:g}° pitch): {format_zone_summary(labels_bump)}")
        if math.isnan(mean_shift):
            print("  mean shift: n/a (no detections)")
        else:
            print(f"  mean shift: {mean_shift:.3f} m")
        print(f"  wrote {out_path}")

    elapsed = time.perf_counter() - start
    print(f"Done in {elapsed:.1f} s ({len(frames)} frame(s)).")
    return written


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_demo(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
