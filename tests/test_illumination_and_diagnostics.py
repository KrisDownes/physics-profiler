"""Tests for illumination-invariant NCC tracking and planar contact-mode diagnostics."""

from __future__ import annotations

import cv2
import numpy as np

from physics.diagnostics import diagnose_planar_motion
from tracker.motion_track import track_frames_illumination_invariant


def test_ncc_tracker_survives_hard_sunbeam_and_cast_shadow() -> None:
    """Object slides through a 2.2x sunbeam stripe while casting a moving shadow -> <1.5 px error."""
    rng = np.random.default_rng(11)
    h, w = 240, 480
    fps = 60.0
    n_frames = 45

    # Textured warm wood background with a hard bright sunlight stripe in x in [210, 310]
    bg = np.zeros((h, w, 3), dtype=np.float32)
    bg[:, :, 0] = 55.0 + rng.normal(0.0, 4.0, (h, w))
    bg[:, :, 1] = 85.0 + rng.normal(0.0, 4.0, (h, w))
    bg[:, :, 2] = 125.0 + rng.normal(0.0, 4.0, (h, w))
    bg[:, 210:310, :] *= 1.85
    bg_u8 = np.clip(bg, 0, 255).astype(np.uint8)

    # Textured sliding object patch (card box lookalike)
    obj_w, obj_h = 36, 26
    obj_tex = np.full((obj_h, obj_w, 3), 210.0, dtype=np.float32)
    obj_tex[4:-4, 4:-4, :] = np.array([170.0, 45.0, 40.0], dtype=np.float32)
    obj_tex[10:-10, 10:-10, :] = np.array([235.0, 235.0, 235.0], dtype=np.float32)

    true_cx = np.empty(n_frames, dtype=np.float64)
    true_cy = np.full(n_frames, 120.0, dtype=np.float64)
    frames: list[np.ndarray] = []

    for k in range(n_frames):
        t_s = k / fps
        # Constant Coulomb deceleration from x=95 to x~385
        tau = min(t_s, 0.55)
        cx = 95.0 + 700.0 * tau - 0.5 * 950.0 * tau * tau
        true_cx[k] = cx
        frame = bg.copy()

        # Cast a large moving dark shadow (alpha = 0.55) offset below-left of object
        sx0 = max(0, int(round(cx - obj_w / 2 - 22)))
        sy0 = max(0, int(round(120 - obj_h / 2 + 16)))
        sx1 = min(w, sx0 + obj_w + 18)
        sy1 = min(h, sy0 + obj_h + 10)
        frame[sy0:sy1, sx0:sx1, :] *= 0.55

        # Composite object with sunbeam brightness scaling when inside x in [210, 310]
        ox0 = int(round(cx - obj_w / 2))
        oy0 = int(round(120 - obj_h / 2))
        patch = obj_tex.copy()
        for col in range(obj_w):
            if 210 <= ox0 + col < 310:
                patch[:, col, :] *= 1.35
        frame[oy0 : oy0 + obj_h, ox0 : ox0 + obj_w, :] = np.clip(patch, 0, 255)
        frames.append(np.clip(frame, 0, 255).astype(np.uint8))

    trk = track_frames_illumination_invariant(
        frames, fps=fps, min_area_px=150.0, border_margin_px=60
    )
    assert len(trk.t) >= 35
    idx_tracked = np.round(trk.t * fps).astype(int)
    err_x = np.abs(trk.uv_px[:, 0] - true_cx[idx_tracked])
    err_y = np.abs(trk.uv_px[:, 1] - true_cy[idx_tracked])
    assert float(np.median(err_x)) < 1.5
    assert float(np.median(err_y)) < 1.5


def test_diagnose_planar_motion_distinguishes_slide_roll_and_slosh() -> None:
    rng = np.random.default_rng(77)
    fps = 60.0
    t = np.arange(65, dtype=np.float64) / fps
    g = 9.81

    # 1. Clean rigid Coulomb slide (mu_k = 0.42)
    mu_true = 0.42
    v0 = 1.6
    tau_eff = np.minimum(t, v0 / (mu_true * g))
    s_slide = v0 * tau_eff - 0.5 * mu_true * g * tau_eff**2 + rng.normal(0.0, 0.001, len(t))
    d_slide = diagnose_planar_motion(t, s_slide, auto_trim_push=False)
    assert d_slide.mode == "coulomb_slide"
    assert abs(d_slide.mu_kinetic - mu_true) < 0.015
    assert 0.0 < d_slide.mu_kinetic_std < 0.015
    assert d_slide.warning == ""

    # 2. Rolling cylinder (low effective deceleration mu_eff = 0.09, radius = 0.032 m)
    mu_roll_eff = 0.09
    v0_r = 1.0
    tau_r = np.minimum(t, v0_r / (mu_roll_eff * g))
    s_roll = v0_r * tau_r - 0.5 * mu_roll_eff * g * tau_r**2 + rng.normal(0.0, 0.001, len(t))
    d_roll = diagnose_planar_motion(t, s_roll, auto_trim_push=False, radius_m=0.032, gyration_ratio=0.5)
    assert d_roll.mode == "rolling_or_low_friction"
    assert d_roll.rolling_friction_equiv is not None
    expected_mu_r = mu_roll_eff * 0.032 * 1.5
    assert abs(d_roll.rolling_friction_equiv - expected_mu_r) / expected_mu_r < 0.10

    # 3. Non-Coulomb residual / sloshing body (deceleration changes strongly over time)
    t_sl = np.arange(55, dtype=np.float64) / fps
    # Internal slosh transfers momentum back and forth: strong jerk + oscillatory accel
    s_slosh = (
        1.5 * t_sl
        - 0.5 * 3.5 * t_sl**2
        + 2.2 * t_sl**3
        + 0.012 * np.sin(14.0 * t_sl)
        + rng.normal(0.0, 0.0008, len(t_sl))
    )
    d_slosh = diagnose_planar_motion(t_sl, s_slosh, auto_trim_push=False)
    assert d_slosh.mode == "non_coulomb_residual"
    assert d_slosh.non_coulomb_delta_bic < -10.0
    assert d_slosh.mu_kinetic_std > 0.05
    assert "Non-Coulomb" in d_slosh.warning


def test_posterior_dr_fuses_trials_and_accelerates_policy_transfer() -> None:
    from benchmarks.policy_training_dr import REAL_OBJECTS, train_and_evaluate_regime
    from physics.posterior_dr import fit_planar_posterior_dr

    rng = np.random.default_rng(31)
    t = np.arange(60, dtype=np.float64) / 60.0
    g = 9.81
    diags = []
    for mu_obs in (0.44, 0.48):
        tau = np.minimum(t, 1.4 / (mu_obs * g))
        s = 1.4 * tau - 0.5 * mu_obs * g * tau**2 + rng.normal(0.0, 0.0008, len(t))
        diags.append(diagnose_planar_motion(t, s, auto_trim_push=False))

    post = fit_planar_posterior_dr(
        diags, object_name="airpods", surface_name="tablecloth", mass_kg=0.046
    )
    assert abs(post.mu_kinetic.mean - 0.46) < 0.02
    assert post.mu_kinetic.std >= 0.02  # preserves between-trial aleatoric spread
    samples_a = post.sample_envs(8, seed=12)
    samples_b = post.sample_envs(8, seed=12)
    assert samples_a == samples_b  # deterministic seeding

    # Fast 2-object policy transfer regression (both center-of-box cloth & low-mu laminate)
    subset = (REAL_OBJECTS[0], REAL_OBJECTS[3])
    res_wide = train_and_evaluate_regime(
        "wide_blind_dr", tasks=subset, n_iterations=8, pop_size=16, seed=2026
    )
    res_cal = train_and_evaluate_regime(
        "calibrated_posterior_dr", tasks=subset, n_iterations=8, pop_size=16, seed=2026
    )
    assert res_cal.final_success_rate >= 0.85
    assert res_cal.final_success_rate > res_wide.final_success_rate + 0.50
    assert res_cal.final_mean_err_cm < 0.25 * res_wide.final_mean_err_cm


def test_auto_hfov_plane_calibration_and_trial_segmentation() -> None:
    from tests.test_plane_calib_and_flat_friction import _look_at_extrinsics, _project_world_pts
    from tracker.motion_track import segment_motion_trials
    from tracker.plane_calib import approximate_intrinsics, calibrate_plane_auto_hfov

    # 1. Recover unknown camera HFOV (62 deg) + 3D pose from a tilted US Letter rectangle
    w, h = 1080, 1920
    true_hfov = 62.0
    intr = approximate_intrinsics(w, h, hfov_deg=true_hfov)
    cam_pos = np.array([-0.03, -0.55, 0.26], dtype=np.float64)
    R_cw, t_cw = _look_at_extrinsics(cam_pos, np.array([0.0, 0.0, 0.0]))
    w_xy = np.array([[-0.1397, 0.10795], [0.1397, 0.10795], [0.1397, -0.10795], [-0.1397, -0.10795]])
    uv = _project_world_pts(np.column_stack([w_xy, np.zeros(4)]), R_cw, t_cw, intr)

    cal, hfov_est = calibrate_plane_auto_hfov(uv, w_xy, w, h)
    assert abs(hfov_est - true_hfov) < 0.5
    assert cal.reproj_rmse_px < 0.1
    assert float(np.linalg.norm(cal.cam_pos_world - cam_pos)) < 0.01

    # 2. Automatic multi-trial segmentation splits 2 separate motion bursts cleanly
    fps = 60.0
    bg = np.full((120, 200), 100, dtype=np.uint8)
    frames: list[np.ndarray] = []
    for k in range(180):
        fr = bg.copy()
        if 15 <= k <= 45:
            x = 20 + (k - 15) * 4
            fr[50:75, x : x + 22] = 230
        elif 115 <= k <= 145:
            x = 20 + (k - 115) * 4
            fr[50:75, x : x + 22] = 230
        frames.append(fr)
    trials = segment_motion_trials(frames, fps=fps)
    assert len(trials) == 2
    assert trials[0][0] <= 15 and trials[0][1] >= 45
    assert trials[1][0] <= 115 and trials[1][1] >= 145


def test_online_filter_rejects_glare_outliers_and_latency_floors_pmpc() -> None:
    from physics.online_filter import OnlineBouncePhysicsFilter

    pf = OnlineBouncePhysicsFilter(floor_z_m=0.02, obs_noise_std_m=0.004, seed=42)
    g = 9.81
    fps = 60.0
    e_true = 0.65
    h0 = 1.0
    t_imp = float(np.sqrt(2.0 * (h0 - 0.02) / g))
    v_in = g * t_imp
    v_out = e_true * v_in

    for f in range(55):
        t = f / fps
        if t <= t_imp:
            z = h0 - 0.5 * g * t * t
        else:
            dt = t - t_imp
            z = max(0.02, 0.02 + v_out * dt - 0.5 * g * dt * dt)
        x = 1.2 * t
        # Inject 3 giant 18 cm glare teleports mid-flight
        if f in (8, 16, 36):
            z += 0.18
            x -= 0.18
        post = pf.update(t, z, x)

    assert pf.n_outliers_rejected >= 3
    assert post.n_impacts_observed >= 1
    assert abs(post.e_mean - e_true) < 0.08

    # Latency-floored PMPC stages higher (less extreme floor bias) under high reaction delay
    _, z_fast = pf.risk_sensitive_intercept(x_imp_m=0.5, v_in_mag_mps=4.5, vx_in_mps=1.5, reaction_delay_s=0.02)
    pf_blind = OnlineBouncePhysicsFilter(floor_z_m=0.02, seed=42)
    _, z_low_lag = pf_blind.risk_sensitive_intercept(x_imp_m=0.5, v_in_mag_mps=4.5, vx_in_mps=1.5, reaction_delay_s=0.02)
    _, z_hi_lag = pf_blind.risk_sensitive_intercept(x_imp_m=0.5, v_in_mag_mps=4.5, vx_in_mps=1.5, reaction_delay_s=0.10)
    assert z_hi_lag > z_low_lag
    assert z_fast > 0.02


