"""Inverse-physics friction identification from inclined-plane slip trajectories."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import median_filter
from scipy.optimize import least_squares, minimize, minimize_scalar
from scipy.signal import savgol_filter
from scipy.special import huber


@dataclass(frozen=True)
class FrictionEstimate:
    """Estimated static and kinetic Coulomb friction coefficients."""

    mu_static: float
    mu_kinetic: float
    slip_onset_time_s: float
    slip_onset_angle_rad: float
    fit_rmse_m: float


@dataclass(frozen=True)
class FlatFrictionEstimate:
    """Estimated kinetic Coulomb friction from a flat-table push/flick deceleration trajectory."""

    mu_kinetic: float
    initial_speed_mps: float
    release_time_s: float
    stop_time_s: float
    slide_distance_m: float
    slide_dir_xy: tuple[float, float]
    fit_rmse_m: float


ContactFootprint = Literal["box_corners", "box_uniform", "disk"]


@dataclass(frozen=True)
class SpinningFrictionEstimate:
    """Estimated kinetic friction from a coupled translating + spinning 2D planar slide."""

    mu_kinetic: float
    initial_vel_xy_mps: tuple[float, float]
    initial_omega_rps: float
    fit_rmse_pos_m: float
    fit_rmse_yaw_rad: float
    naive_mu_kinetic: float
    spin_bias_correction: float


def _validate_inputs(
    t: NDArray[np.float64],
    theta_rad: NDArray[np.float64],
    x_ramp_m: NDArray[np.float64],
    gravity: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    if gravity <= 0.0 or not np.isfinite(gravity):
        raise ValueError("gravity must be finite and strictly positive")

    t_arr = np.asarray(t, dtype=np.float64)
    th_arr = np.asarray(theta_rad, dtype=np.float64)
    x_arr = np.asarray(x_ramp_m, dtype=np.float64)

    if t_arr.ndim != 1 or th_arr.ndim != 1 or x_arr.ndim != 1:
        raise ValueError("t, theta_rad, and x_ramp_m must be 1D arrays")
    if not (len(t_arr) == len(th_arr) == len(x_arr)):
        raise ValueError("t, theta_rad, and x_ramp_m must have identical lengths")
    if len(t_arr) < 12:
        raise ValueError("At least 12 samples are required for inclined-plane friction estimation")
    if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(th_arr)) and np.all(np.isfinite(x_arr))):
        raise ValueError("Input arrays must not contain NaN or Inf")
    if np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("Timestamps t must be strictly monotonically increasing")

    return t_arr, th_arr, x_arr


def _smooth_ramp_kinematics(
    t: NDArray[np.float64], theta_obs: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Fit a robust degree-3 polynomial to theta(t) and return (theta, omega, alpha)."""
    dt = t - t[0]
    span = max(float(dt[-1]), 1e-6)
    tau = dt / span
    deg = min(3, len(t) - 1)
    p0 = np.polyfit(tau, median_filter(theta_obs, size=min(5, len(t))), deg=deg)

    res = least_squares(
        lambda p: np.polyval(p, tau) - theta_obs,
        p0,
        loss="soft_l1",
        f_scale=0.005,
    )
    p = res.x
    dp = np.polyder(p, 1)
    ddp = np.polyder(p, 2)

    th = np.polyval(p, tau)
    omega = np.polyval(dp, tau) / span
    alpha = np.polyval(ddp, tau) / (span * span)
    return th, omega, alpha


def _savgol_initial_guess(
    t: NDArray[np.float64],
    th: NDArray[np.float64],
    x_obs: NDArray[np.float64],
    gravity: float,
    sigma_x: float,
) -> tuple[float, float]:
    """Use Savitzky-Golay filtered derivatives to initialize (slip_onset_time_s, frac_k).

    Avoids the O(sigma / dt^2) noise blowup of raw finite differences by fitting local
    cubic polynomials over a wide smoothing window on a uniform resampled grid, then
    evaluating mu_k(t) = tan(theta(t)) - a_sg(t) / (g * cos(theta(t))) post-slip.
    """
    n_grid = max(len(t), 60)
    t_u = np.linspace(float(t[0]), float(t[-1]), n_grid, dtype=np.float64)
    dt_u = float(t_u[1] - t_u[0])
    x_med = median_filter(x_obs, size=min(5, len(x_obs)))
    x_u = np.interp(t_u, t, x_med)
    th_u = np.interp(t_u, t, th)

    win = min(len(t_u) if len(t_u) % 2 == 1 else len(t_u) - 1, max(11, int(round(0.25 / dt_u)) | 1))
    poly = min(3, win - 2)
    v_sg = savgol_filter(x_u, window_length=win, polyorder=poly, deriv=1, delta=dt_u)
    a_sg = savgol_filter(x_u, window_length=win, polyorder=poly, deriv=2, delta=dt_u)

    # Slip onset: earliest sustained positive velocity & displacement above baseline
    x_base = float(np.median(x_u[: max(4, n_grid // 20)]))
    disp_thresh = max(0.008, 4.5 * sigma_x)
    moving = np.where((x_u - x_base > disp_thresh) & (v_sg > 0.03))[0]
    if len(moving) == 0:
        return float(0.5 * (t[0] + t[-1])), 1.0

    # Backtrack from first moving sample to where velocity crossed near zero
    idx_move = int(moving[0])
    pre_zero = np.where(v_sg[:idx_move] <= 0.005)[0]
    idx_onset = int(pre_zero[-1]) if len(pre_zero) > 0 else max(3, idx_move - 3)
    ts_guess = float(np.clip(t_u[idx_onset], t[3], t[-4]))

    # Pointwise Savitzky-Golay kinetic friction: mu_k = tan(theta) - a / (g * cos(theta))
    post_slice = slice(min(idx_move + 2, n_grid - 1), n_grid - max(2, win // 4))
    if post_slice.stop > post_slice.start + 3:
        th_post = th_u[post_slice]
        a_post = a_sg[post_slice]
        mu_k_pts = np.tan(th_post) - a_post / (gravity * np.cos(th_post))
        mu_s_guess = max(1e-3, float(np.tan(np.interp(ts_guess, t_u, th_u))))
        mu_k_med = float(np.clip(np.median(mu_k_pts), 0.0, mu_s_guess))
        frac_guess = float(np.clip(mu_k_med / mu_s_guess, 0.1, 1.0))
    else:
        frac_guess = 1.0

    return ts_guess, frac_guess


def _simulate_rotating_ramp_slide(
    t: NDArray[np.float64],
    th: NDArray[np.float64],
    omega: NDArray[np.float64],
    alpha: NDArray[np.float64],
    ts_val: float,
    mu_k: float,
    gravity: float,
) -> NDArray[np.float64]:
    """Integrate exact piecewise rotating-frame Newton-Euler sliding kinematics from ts_val.

    In the ramp frame rotating at angular velocity omega(t) and angular acceleration alpha(t):
        N / m = max(0, g * cos(theta) - 2 * v * omega - x * alpha)
        a_x   = g * sin(theta) + x * omega^2 - mu_k * (N / m)
    When omega == 0, this is identically a_x = g * (sin(theta) - mu_k * cos(theta)),
    i.e., mu_k = tan(theta) - a_x / (g * cos(theta)).
    """
    x_sim = np.zeros_like(t)
    idx0 = int(np.searchsorted(t, ts_val, side="right"))
    if idx0 >= len(t):
        return x_sim

    th_s = float(np.interp(ts_val, t, th))
    h0 = float(t[idx0] - ts_val)
    n0 = max(0.0, gravity * float(np.cos(th_s)))
    a0 = max(0.0, gravity * float(np.sin(th_s)) - mu_k * n0)
    v = a0 * h0
    x = 0.5 * a0 * h0 * h0
    x_sim[idx0] = x

    for i in range(idx0, len(t) - 1):
        h = float(t[i + 1] - t[i])
        ni = max(0.0, gravity * float(np.cos(th[i])) - 2.0 * v * float(omega[i]) - x * float(alpha[i]))
        ai = gravity * float(np.sin(th[i])) + x * float(omega[i] ** 2) - mu_k * ni

        x_pred = x + v * h + 0.5 * ai * h * h
        v_pred = max(0.0, v + ai * h)

        ni1 = max(
            0.0,
            gravity * float(np.cos(th[i + 1]))
            - 2.0 * v_pred * float(omega[i + 1])
            - x_pred * float(alpha[i + 1]),
        )
        ai1 = gravity * float(np.sin(th[i + 1])) + x_pred * float(omega[i + 1] ** 2) - mu_k * ni1

        x = x + 0.5 * h * (v + v_pred)
        v = max(0.0, v + 0.5 * h * (ai + ai1))
        x_sim[i + 1] = x

    return x_sim


def estimate_inclined_plane_friction(
    t: NDArray[np.float64],
    theta_rad: NDArray[np.float64],
    x_ramp_m: NDArray[np.float64],
    *,
    gravity: float = 9.81,
    max_slide_m: float = 0.8,
) -> FrictionEstimate:
    """Identify static and kinetic friction from a ramp tilt-until-slip trajectory.

    Combines Savitzky-Golay filtered derivative initialization
    (``mu_k = tan(theta) - a / (g * cos(theta))``) with piecewise rotating-frame
    kinematic trajectory optimization so pixel measurement noise is never amplified
    by raw numerical differentiation.
    """
    t_arr, th_obs, x_obs = _validate_inputs(t, theta_rad, x_ramp_m, gravity)
    th, omega, alpha = _smooth_ramp_kinematics(t_arr, th_obs)

    if np.any(th <= -0.5 * np.pi + 0.02) or np.any(th >= 0.5 * np.pi - 0.02):
        raise ValueError("Inclined-plane angle must remain strictly within (-pi/2, pi/2)")
    if float(th[-1] - th[0]) <= 0.01:
        raise ValueError("Ramp angle must increase monotonically to observe static slip onset")

    # Estimate sensor noise on uniform interpolated grid via 2nd differences
    t_unif = np.linspace(float(t_arr[0]), float(t_arr[-1]), len(t_arr))
    d2x = np.diff(np.interp(t_unif, t_arr, x_obs), n=2)
    sigma_x = float(np.median(np.abs(d2x))) * (1.4826 / np.sqrt(6.0))
    noise_floor = max(0.0015, 4.0 * sigma_x)

    x_med = median_filter(x_obs, size=min(5, len(x_obs)))
    n_init = min(8, max(4, len(t_arr) // 20))

    init_disp = float(x_med[n_init] - x_med[0])
    v_init = init_disp / max(float(t_arr[n_init] - t_arr[0]), 1e-6)
    if v_init > 0.08 and init_disp > max(0.015, 5.0 * noise_floor):
        raise ValueError("Object is already slipping at start of trajectory")

    x_init = float(np.median(x_med[:n_init]))
    total_slide = float(np.max(x_med) - x_init)
    if total_slide < max(0.025, 5.5 * noise_floor):
        raise ValueError("No slip event detected in trajectory")

    # Truncate at first sustained crossing of max_slide_m to avoid finite-ramp edge drop-off
    exceed = np.where((x_med - x_init) > max_slide_m)[0]
    end_idx = int(exceed[0]) + 1 if len(exceed) > 0 else len(t_arr)
    end_idx = max(end_idx, min(len(t_arr), 16))

    t_f = t_arr[:end_idx]
    th_f = th[:end_idx]
    om_f = omega[:end_idx]
    al_f = alpha[:end_idx]
    x_f = x_obs[:end_idx]
    huber_delta = max(0.005, 3.0 * max(sigma_x, 0.001))

    def _fit_baseline_and_residuals(ts_val: float, mu_k: float) -> tuple[NDArray[np.float64], float]:
        th_s = float(np.interp(ts_val, t_f, th_f))
        xs = _simulate_rotating_ramp_slide(t_f, th_f, om_f, al_f, ts_val, mu_k, gravity)
        pre = np.minimum(th_f - th_s, 0.0)
        rem = x_f - xs
        pre_mask = t_f <= ts_val
        if int(np.sum(pre_mask)) >= 4:
            A_pre = np.column_stack([np.ones(int(np.sum(pre_mask))), pre[pre_mask]])
            c_init, _, _, _ = np.linalg.lstsq(A_pre, rem[pre_mask], rcond=None)
            c_init[1] = float(np.clip(c_init[1], -0.04, 0.04))
        else:
            c_init = np.array([float(np.median(rem)), 0.0])

        x0_val = float(np.median(rem - c_init[1] * pre))
        pred = xs + x0_val + float(c_init[1]) * pre
        res = x_f - pred
        loss_val = float(np.mean(huber(huber_delta, res)))
        return res, loss_val

    t_lo = float(t_f[2])
    t_hi = float(t_f[-4])

    def _objective(params: NDArray[np.float64]) -> float:
        ts_val = float(params[0])
        frac_k = float(params[1])
        if not (t_lo <= ts_val <= t_hi) or not (0.0 <= frac_k <= 1.0):
            return 1e9
        th_s = float(np.interp(ts_val, t_f, th_f))
        if th_s <= 1e-3 or th_s >= 0.5 * np.pi - 0.02:
            return 1e9
        mu_s = float(np.tan(th_s))
        _, loss_val = _fit_baseline_and_residuals(ts_val, frac_k * mu_s)
        return loss_val

    # 1. Fit parsimonious 1-parameter Coulomb model (mu_k == mu_s, frac_k = 1.0),
    # which eliminates first-order collinearity d(x)/d(ts)|_{mu_k=mu_s} == 0.
    grid_1d = np.linspace(t_lo, t_hi, 60)
    best_ts_1d = float(min(grid_1d, key=lambda s: _objective(np.array([s, 1.0]))))
    step_1d = (t_hi - t_lo) / 60.0
    opt_1d = minimize_scalar(
        lambda s: _objective(np.array([float(s), 1.0])),
        bounds=(max(t_lo, best_ts_1d - 2.0 * step_1d), min(t_hi, best_ts_1d + 2.0 * step_1d)),
        method="bounded",
        options={"xatol": 1e-5},
    )
    ts_1d = float(np.clip(opt_1d.x, t_lo, t_hi))
    loss_1d = _objective(np.array([ts_1d, 1.0]))

    # 2. Fit 2-parameter stiction model (0 <= mu_k <= mu_s), seeded from Savitzky-Golay + grid
    ts_sg, fk_sg = _savgol_initial_guess(t_f, th_f, x_f, gravity, sigma_x)
    best_params = np.array([ts_1d, 1.0], dtype=np.float64)
    best_loss = loss_1d
    for cand in [
        np.array([np.clip(ts_sg, t_lo, t_hi), fk_sg], dtype=np.float64),
        *(
            np.array([ts_cand, fk_cand], dtype=np.float64)
            for ts_cand in np.linspace(t_lo, t_hi, 40)
            for fk_cand in (0.9, 0.75, 0.55)
        ),
    ]:
        val = _objective(cand)
        if val < best_loss:
            best_loss = val
            best_params = cand

    opt_2d = minimize(
        _objective,
        best_params,
        method="Nelder-Mead",
        options={"xatol": 1e-5, "fatol": 1e-11, "maxiter": 400},
    )
    ts_2d = float(np.clip(opt_2d.x[0], t_lo, t_hi))
    fk_2d = float(np.clip(opt_2d.x[1], 0.0, 1.0))
    loss_2d = _objective(np.array([ts_2d, fk_2d]))

    # Accept distinct stiction drop (mu_k < mu_s) only when statistically significant
    sigma_eff = max(sigma_x, 0.001)
    if loss_2d < 0.75 * loss_1d and (loss_1d - loss_2d) > 0.5 * sigma_eff * sigma_eff:
        ts_hat, fk_hat = ts_2d, fk_2d
    else:
        ts_hat, fk_hat = ts_1d, 1.0

    th_slip = float(np.interp(ts_hat, t_f, th_f))
    mu_static = float(np.tan(th_slip))
    mu_kinetic = float(fk_hat * mu_static)

    res_final, _ = _fit_baseline_and_residuals(ts_hat, mu_kinetic)
    inlier_scale = max(0.01, 4.0 * float(np.median(np.abs(res_final))) * 1.4826)
    inliers = np.abs(res_final) <= inlier_scale
    rmse = (
        float(np.sqrt(np.mean(res_final[inliers] ** 2)))
        if np.any(inliers)
        else float(np.sqrt(np.mean(res_final**2)))
    )

    return FrictionEstimate(
        mu_static=mu_static,
        mu_kinetic=mu_kinetic,
        slip_onset_time_s=ts_hat,
        slip_onset_angle_rad=th_slip,
        fit_rmse_m=rmse,
    )


def estimate_flat_surface_friction(
    t: NDArray[np.float64],
    xy_m: NDArray[np.float64],
    *,
    gravity: float = 9.81,
    auto_trim_push: bool = True,
) -> FlatFrictionEstimate:
    """Identify kinetic Coulomb friction ``mu_k`` from a flat-surface push/flick slide.

    Accepts either 2D tabletop metric coordinates ``(N, 2)`` (e.g., from
    ``tracker.plane_calib.project_pixels_to_plane``) or 1D displacement ``(N,)``.
    Automatically trims any initial hand/actuator push acceleration phase (when
    ``auto_trim_push=True``) and fits the exact C1 piecewise-parabolic Coulomb stopping
    law ``s(tau) = s0 + v0 * tau_eff - 0.5 * mu_k * g * tau_eff^2`` with
    ``tau_eff = min(tau, v0 / (mu_k * g))`` directly in position space via Huber loss.
    """
    if gravity <= 0.0 or not np.isfinite(gravity):
        raise ValueError("gravity must be finite and strictly positive")

    t_arr = np.asarray(t, dtype=np.float64)
    pos_arr = np.asarray(xy_m, dtype=np.float64)
    if t_arr.ndim != 1 or len(t_arr) < 10:
        raise ValueError("t must be a 1D array with at least 10 samples")
    if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(pos_arr))):
        raise ValueError("Input arrays must not contain NaN or Inf")
    if np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("Timestamps t must be strictly monotonically increasing")

    if pos_arr.ndim == 1:
        if len(pos_arr) != len(t_arr):
            raise ValueError("t and xy_m must have identical lengths")
        s_raw = pos_arr - float(pos_arr[0])
        if float(np.median(s_raw[-max(3, len(s_raw) // 6) :])) < 0.0:
            s_raw = -s_raw
            slide_dir = (-1.0, 0.0)
        else:
            slide_dir = (1.0, 0.0)
    elif pos_arr.ndim == 2 and pos_arr.shape[1] == 2 and pos_arr.shape[0] == len(t_arr):
        centered = pos_arr - np.mean(pos_arr, axis=0, keepdims=True)
        _, svals, vt = np.linalg.svd(centered, full_matrices=False)
        if float(svals[0]) < 1e-4:
            raise ValueError("No sliding motion detected on flat surface")
        u = vt[0].copy()
        disp_vec = np.median(pos_arr[-max(3, len(pos_arr) // 6) :], axis=0) - np.median(
            pos_arr[: max(3, len(pos_arr) // 6)], axis=0
        )
        if float(np.dot(disp_vec, u)) < 0.0:
            u = -u
        s_raw = (pos_arr - pos_arr[0]) @ u
        slide_dir = (float(u[0]), float(u[1]))
    else:
        raise ValueError("xy_m must have shape (N,) or (N, 2) matching len(t)")

    # Estimate sensor noise via 2nd differences on uniform grid
    t_u = np.linspace(float(t_arr[0]), float(t_arr[-1]), len(t_arr), dtype=np.float64)
    dt_u = float(t_u[1] - t_u[0])
    s_u = np.interp(t_u, t_arr, s_raw)
    d2s = np.diff(s_u, n=2)
    sigma_s = float(np.median(np.abs(d2s))) * (1.4826 / np.sqrt(6.0))

    # Locate release index (strictly after peak push velocity if an initial push occurred)
    release_idx = 0
    if auto_trim_push and len(t_arr) >= 14:
        win = min(
            len(t_u) if len(t_u) % 2 == 1 else len(t_u) - 1,
            max(7, int(round(0.14 / max(dt_u, 1e-4))) | 1),
        )
        poly = min(3, win - 2)
        v_sg = savgol_filter(s_u, window_length=win, polyorder=poly, deriv=1, delta=dt_u)
        pk_u = int(np.argmax(v_sg))
        v_max = float(v_sg[pk_u])
        if pk_u >= 3 and v_max > 0.05 and float(v_sg[0]) < 0.85 * v_max:
            t_pk = float(t_u[pk_u])
            release_idx = min(len(t_arr) - 8, int(np.searchsorted(t_arr, t_pk)) + 2)

    t_fit = t_arr[release_idx:]
    s_fit = s_raw[release_idx:]
    if len(t_fit) < 8:
        raise ValueError("Insufficient samples after push release to estimate kinetic friction")

    total_disp = float(np.max(s_fit) - s_fit[0])
    if total_disp < max(0.02, 5.0 * sigma_s):
        raise ValueError("Post-release sliding displacement is too small to identify friction")

    t_rel = float(t_fit[0])
    tau = t_fit - t_rel

    # Warm-start (s0, v0, mu_k) from active moving prefix
    v_grad = np.gradient(median_filter(s_fit, size=min(5, len(s_fit))), t_fit)
    v0_guess = max(0.15, float(np.median(v_grad[: min(4, len(v_grad))])))
    active = v_grad >= max(0.03, 0.12 * v0_guess)
    if int(np.sum(active)) >= 5:
        stop_pos = np.where(~active)[0]
        n_act = int(stop_pos[0]) if (len(stop_pos) > 0 and int(stop_pos[0]) >= 5) else len(tau)
        p_q = np.polyfit(tau[:n_act], s_fit[:n_act], 2)
        mu_guess = float(np.clip(-2.0 * float(p_q[0]) / gravity, 0.02, 2.0))
        v0_guess = float(np.clip(float(p_q[1]), 0.05, 30.0))
        s0_guess = float(p_q[2])
    else:
        mu_guess = float(np.clip((v0_guess * v0_guess) / (2.0 * gravity * max(total_disp, 0.02)), 0.02, 2.0))
        s0_guess = float(s_fit[0])

    def _model_s(params: NDArray[np.float64]) -> NDArray[np.float64]:
        s0_v, v0_v, mu_v = float(params[0]), float(params[1]), float(params[2])
        t_stop_rel = v0_v / (mu_v * gravity)
        tau_eff = np.minimum(tau, t_stop_rel)
        return s0_v + v0_v * tau_eff - 0.5 * mu_v * gravity * tau_eff * tau_eff

    opt = least_squares(
        lambda p: _model_s(p) - s_fit,
        x0=np.array([s0_guess, v0_guess, mu_guess], dtype=np.float64),
        bounds=([-np.inf, 0.01, 0.005], [np.inf, 50.0, 3.0]),
        loss="soft_l1",
        f_scale=max(0.004, 2.5 * sigma_s),
    )

    s0_hat, v0_hat, mu_hat = float(opt.x[0]), float(opt.x[1]), float(opt.x[2])
    res = s_fit - _model_s(opt.x)
    rmse = float(np.sqrt(np.mean(res * res)))
    t_stop_abs = t_rel + v0_hat / (mu_hat * gravity)
    slide_dist = (v0_hat * v0_hat) / (2.0 * mu_hat * gravity)

    return FlatFrictionEstimate(
        mu_kinetic=mu_hat,
        initial_speed_mps=v0_hat,
        release_time_s=t_rel,
        stop_time_s=t_stop_abs,
        slide_distance_m=slide_dist,
        slide_dir_xy=slide_dir,
        fit_rmse_m=rmse,
    )


def _footprint_quadrature(
    footprint: ContactFootprint, half_extents_m: tuple[float, float]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return body-frame contact quadrature points ``(xi, eta, weights)`` summing to 1."""
    hx, hy = float(half_extents_m[0]), float(half_extents_m[1])
    if hx <= 0.0 or hy <= 0.0 or not (math.isfinite(hx) and math.isfinite(hy)):
        raise ValueError("half_extents_m must be finite and strictly positive")
    if footprint == "box_corners":
        xi = np.array([-hx, hx, hx, -hx], dtype=np.float64)
        eta = np.array([-hy, -hy, hy, hy], dtype=np.float64)
        w = np.full(4, 0.25, dtype=np.float64)
        return xi, eta, w
    if footprint == "box_uniform":
        pts_1d, w_1d = np.polynomial.legendre.leggauss(5)
        gx, gy = np.meshgrid(pts_1d * hx, pts_1d * hy, indexing="ij")
        gw = np.outer(w_1d, w_1d)
        gw = gw / float(np.sum(gw))
        return gx.ravel(), gy.ravel(), gw.ravel()
    if footprint == "disk":
        r_max = 0.5 * (hx + hy)
        u_r, w_r = np.polynomial.legendre.leggauss(4)
        # Map [-1, 1] -> r in [0, r_max] with area Jacobian r dr
        r_nodes = 0.5 * r_max * (u_r + 1.0)
        r_weights = w_r * r_nodes
        angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        rr, aa = np.meshgrid(r_nodes, angles, indexing="ij")
        ww = np.broadcast_to(r_weights[:, None], rr.shape)
        ww = ww / float(np.sum(ww))
        return (rr * np.cos(aa)).ravel(), (rr * np.sin(aa)).ravel(), ww.ravel()
    raise ValueError(f"Unknown contact footprint: {footprint}")


def _integrate_spinning_slide(
    t: NDArray[np.float64],
    state0: NDArray[np.float64],
    mu_k: float,
    gravity: float,
    rho_g_sq: float,
    xi: NDArray[np.float64],
    eta: NDArray[np.float64],
    weights: NDArray[np.float64],
    is_axisymmetric: bool,
) -> NDArray[np.float64]:
    """RK4 integrate exact planar limit-surface coupled translation + yaw spin-down."""
    n = len(t)
    out = np.empty((n, 3), dtype=np.float64)
    x, y, psi, vx, vy, om = [float(v) for v in state0]
    out[0] = (x, y, psi)
    eps_sq = 1e-8
    mug = mu_k * gravity
    inv_rho2 = 1.0 / rho_g_sq

    def _deriv(p_psi: float, p_vx: float, p_vy: float, p_om: float) -> tuple[float, float, float, float, float, float]:
        if is_axisymmetric:
            rx, ry = xi, eta
        else:
            c, s = math.cos(p_psi), math.sin(p_psi)
            rx = xi * c - eta * s
            ry = xi * s + eta * c
        vsx = p_vx - p_om * ry
        vsy = p_vy + p_om * rx
        sp = np.sqrt(vsx * vsx + vsy * vsy + eps_sq)
        if float(np.max(sp)) < 2e-3:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        inv_sp = weights / sp
        ax = -mug * float(np.sum(inv_sp * vsx))
        ay = -mug * float(np.sum(inv_sp * vsy))
        alpha = -mug * inv_rho2 * float(np.sum(inv_sp * (rx * vsy - ry * vsx)))
        return p_vx, p_vy, p_om, ax, ay, alpha

    for i in range(n - 1):
        h_tot = float(t[i + 1] - t[i])
        n_sub = max(1, int(math.ceil(h_tot / 0.005)))
        h = h_tot / n_sub
        for _ in range(n_sub):
            k1 = _deriv(psi, vx, vy, om)
            if k1[0] == 0.0 and k1[1] == 0.0 and k1[2] == 0.0:
                vx = vy = om = 0.0
                break
            k2 = _deriv(psi + 0.5 * h * k1[2], vx + 0.5 * h * k1[3], vy + 0.5 * h * k1[4], om + 0.5 * h * k1[5])
            k3 = _deriv(psi + 0.5 * h * k2[2], vx + 0.5 * h * k2[3], vy + 0.5 * h * k2[4], om + 0.5 * h * k2[5])
            k4 = _deriv(psi + h * k3[2], vx + h * k3[3], vy + h * k3[4], om + h * k3[5])
            v_prev = math.hypot(vx, vy)
            om_prev = abs(om)
            x += (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            y += (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            psi += (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
            vx_n = vx + (h / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
            vy_n = vy + (h / 6.0) * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])
            om_n = om + (h / 6.0) * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])
            # Arrest numerical overshoot past zero-velocity rest
            if (vx * vx_n + vy * vy_n) <= 0.0 and v_prev < 0.06:
                vx_n = vy_n = 0.0
            if (om * om_n) <= 0.0 and om_prev < 0.3:
                om_n = 0.0
            vx, vy, om = vx_n, vy_n, om_n
        out[i + 1] = (x, y, psi)
    return out


def estimate_spinning_planar_friction(
    t: NDArray[np.float64],
    xy_m: NDArray[np.float64],
    yaw_rad: NDArray[np.float64],
    *,
    half_extents_m: tuple[float, float],
    footprint: ContactFootprint = "box_corners",
    gyration_radius_m: float | None = None,
    gravity: float = 9.81,
) -> SpinningFrictionEstimate:
    """Identify true Coulomb ``mu_k`` from a coupled translating + spinning 2D planar slide.

    When an asymmetric or off-center object spins while sliding on a flat surface, local
    contact slip velocity ``v + omega x r`` reduces net translational deceleration, biasing
    purely translational estimators low by 15-40%. Integrating the exact planar limit-surface
    friction integral over the contact footprint recovers unbiased ``mu_k``.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    xy_arr = np.asarray(xy_m, dtype=np.float64)
    psi_arr = np.unwrap(np.asarray(yaw_rad, dtype=np.float64))
    if t_arr.ndim != 1 or xy_arr.ndim != 2 or xy_arr.shape != (len(t_arr), 2) or len(psi_arr) != len(t_arr):
        raise ValueError("t (N,), xy_m (N, 2), and yaw_rad (N,) must have matching shapes")
    if len(t_arr) < 10:
        raise ValueError("At least 10 samples are required for spinning planar friction estimation")
    if np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("Timestamps t must be strictly monotonically increasing")

    xi, eta, weights = _footprint_quadrature(footprint, half_extents_m)
    if gyration_radius_m is None:
        if footprint == "disk":
            r_eff = 0.5 * (half_extents_m[0] + half_extents_m[1])
            rho_g = r_eff / math.sqrt(2.0)
        else:
            rho_g = math.sqrt((half_extents_m[0] ** 2 + half_extents_m[1] ** 2) / 3.0)
    else:
        if gyration_radius_m <= 0.0 or not math.isfinite(gyration_radius_m):
            raise ValueError("gyration_radius_m must be finite and strictly positive")
        rho_g = float(gyration_radius_m)

    # Naive translational baseline (shows exact spin-induced bias)
    naive_est = estimate_flat_surface_friction(t_arr, xy_arr, gravity=gravity, auto_trim_push=False)
    k_q = min(8, len(t_arr))
    dt_q = t_arr[:k_q] - t_arr[0]
    vx0_g = float(np.polyfit(dt_q, xy_arr[:k_q, 0], 2)[1])
    vy0_g = float(np.polyfit(dt_q, xy_arr[:k_q, 1], 2)[1])
    om0_g = float(np.polyfit(dt_q, psi_arr[:k_q], 2)[1])
    mu0_g = float(np.clip(naive_est.mu_kinetic * 1.15, 0.02, 2.0))

    p0 = np.array([xy_arr[0, 0], xy_arr[0, 1], psi_arr[0], vx0_g, vy0_g, om0_g, mu0_g], dtype=np.float64)
    is_axi = footprint == "disk"
    rho_g_sq = rho_g * rho_g

    def _residuals(params: NDArray[np.float64]) -> NDArray[np.float64]:
        sim = _integrate_spinning_slide(
            t_arr, params[:6], float(params[6]), gravity, rho_g_sq, xi, eta, weights, is_axi
        )
        rx = sim[:, 0] - xy_arr[:, 0]
        ry = sim[:, 1] - xy_arr[:, 1]
        rpsi = rho_g * (sim[:, 2] - psi_arr)
        return np.concatenate([rx, ry, rpsi])

    opt = least_squares(
        _residuals,
        x0=p0,
        bounds=(
            [-np.inf, -np.inf, -np.inf, -30.0, -30.0, -80.0, 0.01],
            [np.inf, np.inf, np.inf, 30.0, 30.0, 80.0, 2.5],
        ),
        loss="soft_l1",
        f_scale=0.02,
        max_nfev=200,
    )

    best = opt.x
    sim_best = _integrate_spinning_slide(
        t_arr, best[:6], float(best[6]), gravity, rho_g_sq, xi, eta, weights, is_axi
    )
    rmse_pos = float(np.sqrt(np.mean(np.sum((sim_best[:, :2] - xy_arr) ** 2, axis=1))))
    rmse_yaw = float(np.sqrt(np.mean((sim_best[:, 2] - psi_arr) ** 2)))
    mu_hat = float(best[6])

    return SpinningFrictionEstimate(
        mu_kinetic=mu_hat,
        initial_vel_xy_mps=(float(best[3]), float(best[4])),
        initial_omega_rps=float(best[5]),
        fit_rmse_pos_m=rmse_pos,
        fit_rmse_yaw_rad=rmse_yaw,
        naive_mu_kinetic=naive_est.mu_kinetic,
        spin_bias_correction=mu_hat - naive_est.mu_kinetic,
    )
