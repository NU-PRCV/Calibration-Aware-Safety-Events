"""End-to-end check for the standalone demo script."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

ultralytics = importlib.util.find_spec("ultralytics")
pytestmark = pytest.mark.skipif(ultralytics is None, reason="ultralytics is not installed")


def test_demo_runs_one_frame(tmp_path: Path) -> None:
    """demo.py should detect, map, bump, and write one side-by-side figure."""
    from demo import parse_args, run_demo

    out_dir = tmp_path / "demo_output"
    args = parse_args(
        [
            "--demo-dir",
            str(ROOT / "demo"),
            "--events",
            str(ROOT / "configs" / "events.yaml"),
            "--out-dir",
            str(out_dir),
            "--limit",
            "1",
            "--device",
            "cpu",
        ]
    )
    written = run_demo(args)
    assert len(written) == 1
    assert written[0].is_file()
    assert written[0].stat().st_size > 0
    assert (out_dir / "frame_0.png").is_file()
