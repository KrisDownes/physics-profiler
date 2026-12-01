"""Automatic planar contact-mode classification, Jacobian uncertainty, and residual diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from physics.friction import FlatFrictionEstimate, estimate_flat_surface_friction

PlanarContactMode = Literal[
    "coulomb_slide",
    "rolling_or_low_friction",
    "non_coulomb_residual",
]


@dataclass(frozen=True)
class PlanarContactDiagnosis:
    """Physics regime diagnosis, calibrated parameter uncertainty, and residual telemetry."""

    mode: PlanarContactMode
    mu_kinetic: float
    mu_kinetic_std: float
    rolling_friction_equiv: float | None
    fit_rmse_m: float
    normalized_rmse: float
    non_coulomb_delta_bic: float
    residual_accel_rms_mps2: float
    slide_estimate: FlatFrictionEstimate
    warning: str = ""


def _project_along_dir(
    xy_m: NDArray[np.float64], slide_dir_xy: tuple[float, float]
) -> NDArray[np.float64]:
    pos = np.asarray(xy_m, dtype=np.float64)
    if pos.ndim == 1:
        sign = 1.0 if slide_dir_xy[0] >= 0.0 else -1.0
        return sign * (pos - float(pos[0]))
    u = np.asarray(slide_dir_xy, dtype=np.float64)
    return (pos - pos[0]) @ u


def _jacobian_mu_std(
    tau: NDArray[np.float64],
    s_obs: NDArray[np.float64],
    v0: float,
    mu_k: float,
    gravity: float,
) -> float:
    """Compute exact 1-sigma Gauss-Newton standard error of ``mu_k`` from ``(J^T J)^-1 s^2``."""
    n = len(tau)
    if n <= 3 or mu_k <= 1e-6 or v0 <= 1e-6:
        return float("nan")

    t_stop = v0 / (mu_k * gravity)
    active = tau < t_stop
    tau_eff = np.minimum(tau, t_stop)

    # Exact piecewise C1 derivatives of s(tau) = s0 + v0*tau_eff - 0.5*mu_k*g*tau_eff^2
    ds_ds0 = np.ones(n, dtype=np.float64)
    ds_dv0 = np.where(active, tau, v0 / (mu_k * gravity))
    ds_dmu = np.where(active, -0.5 * gravity * tau * tau, -(v0 * v0) / (2.0 * mu_k * mu_k * gravity))

    s_pred = float(s_obs[0]) + v0 * tau_eff - 0.5 * mu_k * gravity * tau_eff * tau_eff
    # Optimal s0 offset for residuals
    s0_opt = float(np.mean(s_obs - (v0 * tau_eff - 0.5 * mu_k * gravity * tau_eff * tau_eff)))
    res = s_obs - (s0_opt + v0 * tau_eff - 0.5 * mu_k * gravity * tau_eff * tau_eff)
    rss = float(np.sum(res * res))
    dof = max(1, n - 3)
    sigma2 = rss / float(dof)

    J = np.column_stack([ds_ds0, ds_dv0, ds_dmu])
    jtj = J.T @ J + 1e-12 * np.eye(3, dtype=np.float64)
    try:
        cov = sigma2 * np.linalg.inv(jtj)
        var_mu = max(0.0, float(cov[2, 2]))
        return math.sqrt(var_mu)
    except np.linalg.LinAlgError:
        return float("nan")


def diagnose_planar_motion(
    t: NDArray[np.float64],
    xy_m: NDArray[np.float64],
    *,
    gravity: float = 9.81,
    auto_trim_push: bool = True,
    radius_m: float | None = None,
    gyration_ratio: float = 0.5,
) -> PlanarContactDiagnosis:
    """Fit planar deceleration and automatically classify slide vs. roll vs. non-Coulomb residual.

    Distinguishes clean rigid Coulomb sliding (``coulomb_slide``) from rolling bodies
    (``rolling_or_low_friction``, e.g., cylinders/spheres) and time-varying residual dynamics
    (``non_coulomb_residual``, e.g., liquid slosh, snagging, or non-uniform surfaces) using
    exact BIC model comparison between constant and time-varying deceleration on the active
    moving phase plus Gauss-Newton parameter uncertainty.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    pos_arr = np.asarray(xy_m, dtype=np.float64)
    est = estimate_flat_surface_friction(
        t_arr, pos_arr, gravity=gravity, auto_trim_push=auto_trim_push
    )

    s_all = _project_along_dir(pos_arr, est.slide_dir_xy)
    post_mask = t_arr >= est.release_time_s - 1e-9
    t_post = t_arr[post_mask]
    s_post = s_all[post_mask]
    tau_post = t_post - est.release_time_s

    mu_std = _jacobian_mu_std(tau_post, s_post, est.initial_speed_mps, est.mu_kinetic, gravity)
    if not math.isfinite(mu_std):
        mu_std = 0.05
    mu_std = min(mu_std, 2.0)

    # Active decelerating phase (strictly before stopping) for constant vs. time-varying accel BIC
    act_mask = t_post <= est.stop_time_s - 0.02
    tau_act = tau_post[act_mask]
    s_act = s_post[act_mask]

    delta_bic = 0.0
    res_accel_rms = 0.0
    if len(tau_act) >= 8 and float(tau_act[-1] - tau_act[0]) >= 0.12:
        p2 = np.polyfit(tau_act, s_act, 2)
        p3 = np.polyfit(tau_act, s_act, 3)
        rss2 = max(1e-12, float(np.sum((s_act - np.polyval(p2, tau_act)) ** 2)))
        rss3 = max(1e-12, float(np.sum((s_act - np.polyval(p3, tau_act)) ** 2)))
        n_act = len(tau_act)
        delta_bic = float(n_act * math.log(rss3 / rss2) + math.log(n_act))
        # Instantaneous jerk variation around mean acceleration: da(t) = 6 * c3 * (t - t_mean)
        c3 = float(p3[0])
        da = 6.0 * c3 * (tau_act - float(np.mean(tau_act)))
        res_accel_rms = float(np.sqrt(np.mean(da * da)))

    observed_disp = max(1e-3, float(np.max(s_post) - s_post[0]))
    norm_rmse = est.fit_rmse_m / observed_disp

    rolling_equiv: float | None = None
    if radius_m is not None and radius_m > 0.0:
        rolling_equiv = float(est.mu_kinetic * radius_m * (1.0 + gyration_ratio))

    a_coulomb = est.mu_kinetic * gravity
    # Classify physical regime cleanly without silent mislabeling
    if norm_rmse > 0.05 or (delta_bic < -10.0 and res_accel_rms > max(0.45, 0.30 * a_coulomb)):
        mode: PlanarContactMode = "non_coulomb_residual"
        # Inflate reported uncertainty to reflect unmodeled residual acceleration
        mu_std = max(mu_std, res_accel_rms / gravity, norm_rmse * est.mu_kinetic)
        warning = (
            f"Non-Coulomb residual dynamics detected (delta_BIC={delta_bic:.1f}, "
            f"residual_accel={res_accel_rms:.2f} m/s^2, norm_RMSE={norm_rmse*100:.1f}%): "
            "possible internal liquid slosh, surface snag, or lighting/tracking artifact."
        )
    elif est.mu_kinetic < 0.16:
        mode = "rolling_or_low_friction"
        warning = (
            f"Low effective deceleration (mu_eff={est.mu_kinetic:.3f}): object likely rolling "
            "rather than pure sliding (use condim=6 rolling_friction_equiv if cylindrical/spherical)."
        )
    else:
        mode = "coulomb_slide"
        warning = ""

    return PlanarContactDiagnosis(
        mode=mode,
        mu_kinetic=est.mu_kinetic,
        mu_kinetic_std=mu_std,
        rolling_friction_equiv=rolling_equiv,
        fit_rmse_m=est.fit_rmse_m,
        normalized_rmse=norm_rmse,
        non_coulomb_delta_bic=delta_bic,
        residual_accel_rms_mps2=res_accel_rms,
        slide_estimate=est,
        warning=warning,
    )
