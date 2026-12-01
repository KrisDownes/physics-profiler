"""Inverse-physics friction identification from inclined-plane slip trajectories."""

from __future__ import annotations

from dataclasses import dataclass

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
