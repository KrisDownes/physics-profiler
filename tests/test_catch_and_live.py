"""Verification tests for the closed-loop Catching MPC benchmark and live webcam stream demo."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from benchmarks.catch_mpc import TrialSpec, run_catch_trial
from live_webcam import run_live_demo
from tests.synthetic_val import generate_vertical_drop


def test_online_adaptive_mpc_beats_default_on_unseen_materials() -> None:
    """Prove closed-loop adaptive PMPC catches both low-e and high-e unseen balls where default misses."""
    trials = [
        TrialSpec(0, 1.0, 1.4, (0.005, 0.12), (0.95, 0.99, 0.001), 0.35),  # high bounce e~0.70
        TrialSpec(1, 1.2, 1.3, (0.007, 0.21), (0.98, 0.80, 0.003), 0.35),  # real golf ball e~0.56
        TrialSpec(2, 1.1, 1.5, (0.006, 0.45), (0.95, 0.99, 0.001), 0.35),  # low bounce e~0.33
    ]
    def_catches = sum(int(run_catch_trial(t, "default", seed=10 + i)[0]) for i, t in enumerate(trials))
    onl_catches = sum(
        int(run_catch_trial(t, "online_adaptive", seed=10 + i)[0]) for i, t in enumerate(trials)
    )
    pmpc_catches = sum(
        int(run_catch_trial(t, "risk_sensitive_pmpc", seed=10 + i)[0]) for i, t in enumerate(trials)
    )
    assert def_catches == 0
    assert onl_catches >= 2
    assert pmpc_catches == 3


def test_live_webcam_demo_headless_replay_and_recording(tmp_path: Path) -> None:
    """Verify live_webcam.py streams a video, runs online inference < 1 ms/frame, and records MP4."""
    drop = generate_vertical_drop(solref=(0.004, 0.18), duration_s=1.8, pos_noise_std_m=0.0, seed=5)
    w, h, ppm = 480, 480, 300.0
    v_floor = h - 40
    in_mp4 = tmp_path / "stream.mp4"
    out_mp4 = tmp_path / "live_annotated.mp4"

    writer = cv2.VideoWriter(str(in_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (w, h))
    try:
        for z_m in drop.z_m:
            fr = np.full((h, w, 3), 230, dtype=np.uint8)
            v = int(round(v_floor - (z_m - 0.05) * ppm))
            cv2.circle(fr, (240, v), 15, (30, 50, 210), -1, lineType=cv2.LINE_AA)
            writer.write(fr)
    finally:
        writer.release()

    stats = run_live_demo(
        source=str(in_mp4),
        ppm=ppm,
        floor_v_px=v_floor,
        ball_radius_m=0.05,
        record_path=out_mp4,
        headless=True,
        seed=42,
    )
    assert out_mp4.exists() and out_mp4.stat().st_size > 1000
    assert stats["n_impacts"] >= 1
    assert stats["mean_infer_us"] < 1000.0  # < 1 ms/frame
    assert 0.45 <= stats["final_e_mean"] <= 0.75
