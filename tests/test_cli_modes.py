"""End-to-end CLI tests for profile_video.py modes and entry points."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from profile_video import build_parser, main


def test_cli_parser_accepts_all_modes() -> None:
    parser = build_parser()
    a1 = parser.parse_args(["run", "clip.mp4", "--mode", "drop", "--estimate-drag", "--ppm", "800"])
    assert a1.mode == "drop"
    assert a1.estimate_drag is True

    a2 = parser.parse_args(
        ["run", "clip.mp4", "--mode", "flat-slide", "--plane-aruco-mm", "80", "--hfov-deg", "64.6"]
    )
    assert a2.mode == "flat-slide"
    assert a2.plane_aruco_mm == 80.0
    assert a2.hfov_deg == 64.6

    a3 = parser.parse_args(["run", "clip.mp4", "--mode", "oblique", "--ppm", "800"])
    assert a3.mode == "oblique"


def test_cli_flat_slide_end_to_end_synthetic_video(tmp_path: Path) -> None:
    """Render a synthetic Coulomb-decelerating object video and profile it via CLI --mode flat-slide."""
    fps = 60.0
    ppm = 400.0
    mu_true = 0.32
    g = 9.81
    v0 = 1.6  # m/s -> stops at t_stop = 1.6 / (0.32 * 9.81) = 0.510 s
    w, h = 640, 240
    n_frames = 40

    vid_path = tmp_path / "flat_slide.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n_frames):
        t = i / fps
        t_eff = min(t, v0 / (mu_true * g))
        x_m = 0.15 + v0 * t_eff - 0.5 * mu_true * g * (t_eff**2)
        u = int(round(x_m * ppm))
        v = h // 2
        frame = np.full((h, w, 3), 235, dtype=np.uint8)
        cv2.circle(frame, (u, v), 14, (20, 20, 20), -1)
        writer.write(frame)
    writer.release()

    out_dir = tmp_path / "out"
    rc = main(
        [
            "run",
            str(vid_path),
            "--mode",
            "flat-slide",
            "--ppm",
            str(ppm),
            "--geom",
            "box",
            "--box-half-extents",
            "0.04,0.03,0.01",
            "--mass-kg",
            "0.094",
            "--name",
            "synth_slide",
            "-o",
            str(out_dir),
        ]
    )
    assert rc == 0

    report = json.loads((out_dir / "synth_slide_report.json").read_text(encoding="utf-8"))
    assert abs(float(report["mu_kinetic"]) - mu_true) < 0.04
    assert report["contact_mode"] == "coulomb_slide"

    xml_path = out_dir / "synth_slide.xml"
    assert xml_path.exists()
    xml_text = xml_path.read_text(encoding="utf-8")
    assert 'cone="elliptic"' in xml_text
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.nbody >= 2
