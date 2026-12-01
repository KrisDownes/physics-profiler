"""End-to-end tests for the real-video CLI (ArUco marker generation + video -> MJCF + debug MP4)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from profile_video import generate_printable_marker, main
from tests.synthetic_val import generate_vertical_drop


def test_generate_printable_marker_detectable_at_exact_scale(tmp_path: Path) -> None:
    png_path, pdf_path = generate_printable_marker(
        tmp_path / "marker_80mm.png", marker_id=0, marker_size_mm=80.0, dpi=150
    )
    assert png_path.exists()
    assert pdf_path is not None and pdf_path.exists()

    img = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
    assert img is not None
    from tracker.aruco_calib import calibrate_frame

    cal = calibrate_frame(img, marker_size_m=0.08, target_marker_id=0)
    assert cal is not None
    # At 150 DPI, expected scale is 150 / 0.0254 = 5905.5 px/m
    expected_ppm = 150.0 / 0.0254
    assert cal.pixels_per_meter == pytest.approx(expected_ppm, rel=0.02)


def test_real_video_cli_drop_end_to_end_with_aruco(tmp_path: Path) -> None:
    """Render a realistic MP4 with an ArUco marker on the wall + MuJoCo bouncing sphere, then run CLI."""
    drop = generate_vertical_drop(
        geom_type="sphere",
        h0_m=1.2,
        solref=(0.004, 0.18),
        duration_s=2.0,
        fps=60.0,
        pos_noise_std_m=0.0,
        seed=42,
    )

    width, height = 640, 480
    ppm = 300.0
    marker_size_m = 0.08
    marker_px = int(round(marker_size_m * ppm))
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_gray = cv2.aruco.generateImageMarker(aruco_dict, 0, marker_px)
    marker_bgr = cv2.cvtColor(marker_gray, cv2.COLOR_GRAY2BGR)

    video_path = tmp_path / "phone_drop.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (width, height))
    assert writer.isOpened()

    r_px = max(5, int(round(0.05 * ppm)))
    try:
        for z_m in drop.z_m:
            frame = np.full((height, width, 3), 235, dtype=np.uint8)
            # Place ArUco marker statically on the left wall
            frame[60 : 60 + marker_px, 40 : 40 + marker_px] = marker_bgr
            # Draw bouncing ball at metric height z_m above floor line at v = height - 40
            u = 360
            v = int(round((height - 40) - z_m * ppm))
            if 0 <= v < height:
                cv2.circle(frame, (u, v), r_px, (30, 50, 210), -1, lineType=cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()

    out_dir = tmp_path / "out"
    rc = main(
        [
            "run",
            str(video_path),
            "--mode",
            "drop",
            "--marker-size-m",
            "0.08",
            "--marker-id",
            "0",
            "--mass-kg",
            "0.2",
            "--geom",
            "sphere",
            "--radius-m",
            "0.05",
            "--roi",
            "200,0,320,480",
            "-o",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "phone_drop.xml").exists()
    assert (out_dir / "phone_drop_overlay.png").exists()
    assert (out_dir / "phone_drop_debug.mp4").exists()
    assert (out_dir / "phone_drop_keyframes.png").exists()
    assert (out_dir / "phone_drop_report.json").exists()


def test_real_video_cli_drop_markerless_gravity_calibration(tmp_path: Path) -> None:
    """Verify --auto-scale-gravity recovers scale & physics with zero ArUco marker in the video."""
    import json

    drop = generate_vertical_drop(
        geom_type="sphere",
        h0_m=1.2,
        solref=(0.004, 0.20),
        duration_s=2.0,
        fps=60.0,
        pos_noise_std_m=0.0,
        seed=7,
    )
    width, height = 640, 480
    true_ppm = 300.0
    video_path = tmp_path / "markerless_drop.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (width, height))
    assert writer.isOpened()
    r_px = max(5, int(round(0.05 * true_ppm)))
    try:
        for z_m in drop.z_m:
            frame = np.full((height, width, 3), 235, dtype=np.uint8)
            v = int(round((height - 40) - z_m * true_ppm))
            if 0 <= v < height:
                cv2.circle(frame, (320, v), r_px, (30, 50, 210), -1, lineType=cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()

    out_dir = tmp_path / "out_markerless"
    rc = main(
        [
            "run",
            str(video_path),
            "--mode",
            "drop",
            "--auto-scale-gravity",
            "--mass-kg",
            "0.2",
            "--geom",
            "sphere",
            "--radius-m",
            "0.05",
            "-o",
            str(out_dir),
        ]
    )
    assert rc == 0
    report = json.loads((out_dir / "markerless_drop_report.json").read_text(encoding="utf-8"))
    assert report["pixels_per_meter"] == pytest.approx(true_ppm, rel=0.025)
    assert report["sim_vs_real_rmse_m"] < 0.025
