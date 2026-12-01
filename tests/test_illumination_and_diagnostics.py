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


def test_transparent_object_triggers_silhouette_fallback() -> None:
    """Semi-transparent object sliding over periodic stripes falls back cleanly from NCC to silhouette."""
    h, w = 180, 420
    fps = 60.0
    n_frames = 40
    # Periodic horizontal/vertical striped tablecloth background
    bg = np.full((h, w, 3), 180, dtype=np.uint8)
    for x in range(0, w, 24):
        bg[:, x : x + 12, :] = np.array([70, 60, 175], dtype=np.uint8)
    for y in range(0, h, 24):
        bg[y : y + 8, :, :] = np.array([220, 220, 220], dtype=np.uint8)

    true_cx = np.empty(n_frames, dtype=np.float64)
    frames: list[np.ndarray] = []
    for k in range(n_frames):
        cx = 100.0 + 6.5 * k
        true_cx[k] = cx
        fr = bg.copy().astype(np.float32)
        x0, x1 = int(round(cx - 18)), int(round(cx + 18))
        y0, y1 = 60, 120
        # Translucent bottle refracting 75% of the striped background + 25% bright tint (locks NCC on stripes -> fallback!)
        fr[y0:y1, x0:x1, :] = 0.75 * fr[y0:y1, x0:x1, :] + 0.25 * np.array([255.0, 255.0, 240.0])
        frames.append(np.clip(fr, 0, 255).astype(np.uint8))

    trk = track_frames_illumination_invariant(
        frames, fps=fps, min_area_px=200.0, border_margin_px=60, allow_silhouette_fallback=True
    )
    assert len(trk.t) >= 25
    assert float(np.ptp(trk.uv_px[:, 0])) > 180.0
    idx = np.round(trk.t * fps).astype(int)
    assert float(np.median(np.abs(trk.uv_px[:, 0] - true_cx[idx]))) < 8.0


def test_spinning_planar_friction_eliminates_spin_bias_in_mujoco() -> None:
    """Fast-spinning MuJoCo box: naive friction is biased low, limit-surface solver recovers mu_k."""
    import math
    import mujoco
    from export.mjcf_writer import MJCFBodySpec, write_mjcf
    from physics.friction import estimate_spinning_planar_friction

    m = 0.094
    hx, hy, hz = 0.0455, 0.03275, 0.00875
    ix = m * (4.0 * hy**2 + 4.0 * hz**2) / 12.0
    iy = m * (4.0 * hx**2 + 4.0 * hz**2) / 12.0
    iz = m * (4.0 * hx**2 + 4.0 * hy**2) / 12.0
    true_mu = 0.45

    spec = MJCFBodySpec(
        name="spin_box",
        geom_type="box",
        size=(hx, hy, hz),
        mass=m,
        diaginertia=(ix, iy, iz),
        friction=(true_mu, 0.005, 0.0001),
        solref=(0.004, 1.0),
        cone="elliptic",
        initial_pos=(0.0, 0.0, hz),
        timestep=1.0 / 6000.0,
    )
    mod = mujoco.MjModel.from_xml_string(write_mjcf(spec, include_ground=True))
    dat = mujoco.MjData(mod)
    dat.qvel[0] = 1.20
    dat.qvel[1] = 0.40
    dat.qvel[5] = 22.0
    mujoco.mj_forward(mod, dat)

    fps = 60.0
    n = 48
    t = np.arange(n, dtype=np.float64) / fps
    xy = np.empty((n, 2), dtype=np.float64)
    yaw = np.empty(n, dtype=np.float64)
    for k in range(n):
        xy[k] = dat.xpos[1, :2]
        qw, qx, qy, qz = dat.xquat[1]
        yaw[k] = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        mujoco.mj_step(mod, dat, nstep=100)

    rng = np.random.default_rng(7)
    xy_n = xy + rng.normal(0.0, 0.0015, xy.shape)
    yaw_n = np.unwrap(yaw) + rng.normal(0.0, 0.015, len(yaw))

    est = estimate_spinning_planar_friction(
        t, xy_n, yaw_n, half_extents_m=(hx, hy), footprint="box_corners"
    )
    # Naive translational model underestimates mu_k by > 8%; limit-surface solver fixes it
    assert est.naive_mu_kinetic < true_mu - 0.035
    assert abs(est.mu_kinetic - true_mu) < 0.025
    assert est.spin_bias_correction > 0.03
    assert math.degrees(est.fit_rmse_yaw_rad) < 12.0


def test_live_webcam_3d_aruco_plane_calibration_headless(tmp_path) -> None:
    """live_webcam.py auto-calibrates 3D tilted floor plane from an ArUco marker on frame 1."""
    from live_webcam import run_live_demo
    from tests.test_plane_calib_and_flat_friction import _look_at_extrinsics, _project_world_pts
    from tracker.plane_calib import approximate_intrinsics

    w, h = 640, 480
    intr = approximate_intrinsics(w, h, hfov_deg=65.0)
    cam_pos = np.array([0.15, -0.95, 0.72], dtype=np.float64)
    R_cw, t_cw = _look_at_extrinsics(cam_pos, np.array([0.0, 0.10, 0.0]))

    marker_size_m = 0.12
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_px = 180
    border_px = 30
    marker_img = cv2.aruco.generateImageMarker(aruco_dict, 0, marker_px)
    patch = np.full((marker_px + 2 * border_px, marker_px + 2 * border_px), 255, dtype=np.uint8)
    patch[border_px : border_px + marker_px, border_px : border_px + marker_px] = marker_img
    full_half = 0.5 * marker_size_m * (marker_px + 2 * border_px) / marker_px
    patch_w = np.array(
        [[-full_half, full_half, 0.0], [full_half, full_half, 0.0], [full_half, -full_half, 0.0], [-full_half, -full_half, 0.0]],
        dtype=np.float64,
    )
    dst = _project_world_pts(patch_w, R_cw, t_cw, intr).astype(np.float32)
    s = float(patch.shape[0] - 1)
    src = np.array([[0.0, 0.0], [s, 0.0], [s, s], [0.0, s]], dtype=np.float32)
    H_warp = cv2.getPerspectiveTransform(src, dst)
    base_gray = np.full((h, w), 200, dtype=np.uint8)
    cv2.warpPerspective(patch, H_warp, (w, h), dst=base_gray, borderMode=cv2.BORDER_TRANSPARENT)
    base_bgr = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2BGR)

    vid_path = tmp_path / "tilted_aruco_live.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    for k in range(15):
        fr = base_bgr.copy()
        cv2.circle(fr, (100 + k * 15, 360), 14, (20, 40, 220), -1)
        writer.write(fr)
    writer.release()

    stats = run_live_demo(
        source=str(vid_path),
        aruco_plane_size_m=marker_size_m,
        hfov_deg=65.0,
        headless=True,
    )
    assert stats["plane_calibrated"] == 1.0
    assert abs(stats["cam_height_m"] - float(cam_pos[2])) < 0.05



