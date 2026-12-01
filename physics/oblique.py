"""Joint 2D oblique-impact and rolling-resistance contact system identification."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares, minimize
from scipy.special import huber

from export.mjcf_writer import FrictionCone, MJCFBodySpec, write_mjcf
from physics.restitution import (
    ballistic_drag_state,
    detect_bounce_apexes,
    drag_coeff_to_mujoco_density,
    restitution_to_solref,
    solref_to_restitution,
)


@dataclass(frozen=True)
class ObliqueContactEstimate:
    """Jointly calibrated restitution, sliding friction, and rolling resistance from 2D (t, x, z)."""

    restitution: float
    solref: tuple[float, float]
    sliding_friction: float
    sliding_friction_is_lower_bound: bool
    rolling_friction: float
    rolling_observed: bool
    drag_coeff_m_inv: float
    n_bounces: int
    fit_rmse_x_m: float
    fit_rmse_z_m: float
    initial_pos_xz: tuple[float, float]
    initial_vel_xz: tuple[float, float]
    mjcf_friction: tuple[float, float, float]


def _fit_linear_x(
    t_seg: NDArray[np.float64], x_seg: NDArray[np.float64]
) -> tuple[float, float, float]:
    """Robustly fit x(t) = x0 + vx * (t - t0) via soft-L1 least squares."""
    t0 = float(t_seg[0])
    dt = t_seg - t0
    p_init = np.polyfit(dt, x_seg, 1)
    opt = least_squares(
        lambda p: (p[1] + p[0] * dt) - x_seg,
        p_init,
        loss="soft_l1",
        f_scale=0.008,
    )
    return t0, float(opt.x[0]), float(opt.x[1])


def _fit_rolling_deceleration(
    t_roll: NDArray[np.float64], x_roll: NDArray[np.float64]
) -> tuple[float, float] | None:
    """Estimate signed initial rolling velocity and deceleration magnitude ``|a_roll|`` [m/s^2]."""
    if len(t_roll) < 8:
        return None
    dt = t_roll - float(t_roll[0])
    if float(dt[-1]) < 0.12:
        return None

    # Trim stationary tail if the body comes to rest within the clip
    vx_raw = np.gradient(x_roll, t_roll)
    speed_init = float(np.median(np.abs(vx_raw[: min(5, len(vx_raw))])))
    if speed_init < 0.08:
        return None
    moving = np.abs(vx_raw) >= max(0.04, 0.12 * speed_init)
    if int(np.sum(moving)) < 8:
        return None
    # Keep longest prefix of active motion
    stop_indices = np.where(~moving)[0]
    if len(stop_indices) > 0 and int(stop_indices[0]) >= 8:
        end_idx = int(stop_indices[0])
        dt = dt[:end_idx]
        x_roll = x_roll[:end_idx]

    p_init = np.polyfit(dt, x_roll, 2)
    opt = least_squares(
        lambda p: (p[2] + p[1] * dt + p[0] * dt * dt) - x_roll,
        p_init,
        loss="soft_l1",
        f_scale=0.008,
    )
    a_roll = 2.0 * float(opt.x[0])
    v_roll0 = float(opt.x[1])
    if abs(v_roll0) < 0.08:
        return None
    # Rolling resistance must oppose velocity
    decel = -a_roll * (1.0 if v_roll0 > 0.0 else -1.0)
    return v_roll0, max(0.0, decel)


def estimate_oblique_contact(
    t: NDArray[np.float64],
    x_m: NDArray[np.float64],
    z_m: NDArray[np.float64],
    *,
    mass_kg: float = 0.04593,
    radius_m: float | None = None,
    gyration_ratio: float = 0.4,
    gravity: float = 9.81,
    solref_timeconst: float = 0.004,
    solimp: tuple[float, float, float] = (0.95, 0.99, 0.001),
    cone: FrictionCone = "elliptic",
    estimate_drag: bool = False,
    use_mujoco_oracle: bool = True,
) -> ObliqueContactEstimate:
    """Jointly identify ``(solref, sliding_mu, rolling_mu)`` from a single 2D oblique toss ``(t, x, z)``.

    Stage 1 extracts analytical warm-starts from segmented airborne arcs (normal restitution
    ``e`` and rigid-body oblique Coulomb impulse ``mu``) and any post-bounce rolling phase
    (``mu_roll = |a_roll| * r * (1 + kappa) / g``).
    Stage 2 refines ``(dampratio, sliding_mu, rolling_mu)`` jointly against a headless
    ``condim="6"`` MuJoCo forward oracle so friction-cone coupling and soft-contact spin
    dynamics match the simulator exactly.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    x_arr = np.asarray(x_m, dtype=np.float64)
    z_arr = np.asarray(z_m, dtype=np.float64)
    if t_arr.ndim != 1 or x_arr.ndim != 1 or z_arr.ndim != 1:
        raise ValueError("t, x_m, and z_m must be 1D arrays")
    if not (len(t_arr) == len(x_arr) == len(z_arr)):
        raise ValueError("t, x_m, and z_m must have identical lengths")
    if mass_kg <= 0.0 or not math.isfinite(mass_kg):
        raise ValueError("mass_kg must be finite and strictly positive")
    if gyration_ratio <= 0.0 or not math.isfinite(gyration_ratio):
        raise ValueError("gyration_ratio must be finite and strictly positive")
    if solref_timeconst <= 0.0 or not math.isfinite(solref_timeconst):
        raise ValueError("solref_timeconst must be finite and strictly positive")

    profile = detect_bounce_apexes(t_arr, z_arr, gravity=gravity, estimate_drag=estimate_drag)
    r_eff = float(radius_m) if radius_m is not None else max(0.005, profile.floor_z_m)
    if r_eff <= 0.0 or not math.isfinite(r_eff):
        raise ValueError("radius_m must be finite and strictly positive")

    # Shift z so resting contact center is at r_eff for exact MuJoCo correspondence
    z_shift = r_eff - profile.floor_z_m
    z_cal = z_arr + z_shift
    z0_init = max(r_eff + 1e-4, profile.h0_m + z_shift)
    vz0_init = profile.v0_mps

    # Stage 1a: Pre-impact and post-first-impact horizontal velocities
    imp_times = profile.impact_times_s
    t_imp1 = imp_times[0] if len(imp_times) > 0 else float(t_arr[-1])
    pre_mask = t_arr < t_imp1 - 0.012
    if int(np.sum(pre_mask)) < 3:
        pre_mask = np.arange(len(t_arr)) < max(4, int(np.searchsorted(t_arr, t_imp1)))
    t0_pre, vx0_init, x0_pre = _fit_linear_x(t_arr[pre_mask], x_arr[pre_mask])
    x0_init = x0_pre + vx0_init * (float(t_arr[0]) - t0_pre)

    # First-bounce sliding friction analytical warm-start
    mu_slide_init = 0.35
    mu_is_lower_bound = False
    if len(imp_times) > 0 and abs(vx0_init) > 0.05:
        t_imp2 = imp_times[1] if len(imp_times) > 1 else profile.settling_time_s
        post1_mask = (t_arr > t_imp1 + 0.015) & (t_arr < t_imp2 - 0.015)
        if int(np.sum(post1_mask)) >= 3:
            _, vx_post1, _ = _fit_linear_x(t_arr[post1_mask], x_arr[post1_mask])
            _, v_in_arr = ballistic_drag_state(
                t_imp1 - float(t_arr[0]),
                z0_init,
                vz0_init,
                gravity,
                profile.drag_coeff_m_inv,
            )
            v_in_mag = abs(float(v_in_arr[0]))
            if v_in_mag > 0.1:
                dv_x = max(0.0, abs(vx0_init) - abs(vx_post1))
                stick_ratio = 1.0 / (1.0 + gyration_ratio)
                e_init = profile.ballistic_restitution
                mu_est = dv_x / max(1e-6, (1.0 + e_init) * v_in_mag)
                if abs(vx_post1) / abs(vx0_init) <= stick_ratio + 0.03:
                    mu_is_lower_bound = True
                    mu_min_stick = (gyration_ratio / (1.0 + gyration_ratio)) * abs(vx0_init) / max(
                        1e-6, (1.0 + e_init) * v_in_mag
                    )
                    mu_est = max(mu_est, mu_min_stick)
                mu_slide_init = float(np.clip(mu_est, 0.02, 1.5))

    # Stage 1b: Post-bounce rolling phase detection and analytical warm-start
    roll_mask = (t_arr >= profile.settling_time_s + 0.02) & (z_cal <= r_eff + 0.02)
    rolling_observed = False
    mu_roll_init = 0.0001
    if int(np.sum(roll_mask)) >= 8:
        roll_fit = _fit_rolling_deceleration(t_arr[roll_mask], x_arr[roll_mask])
        if roll_fit is not None:
            _, decel_roll = roll_fit
            rolling_observed = True
            mu_roll_init = float(
                np.clip(decel_roll * r_eff * (1.0 + gyration_ratio) / gravity, 1e-5, 0.05)
            )

    _, dr_init = restitution_to_solref(profile.ballistic_restitution, solref_timeconst)
    dr_init = float(np.clip(dr_init, 0.02, 5.0))

    if not use_mujoco_oracle:
        return ObliqueContactEstimate(
            restitution=profile.ballistic_restitution,
            solref=(solref_timeconst, dr_init),
            sliding_friction=mu_slide_init,
            sliding_friction_is_lower_bound=mu_is_lower_bound,
            rolling_friction=mu_roll_init,
            rolling_observed=rolling_observed,
            drag_coeff_m_inv=profile.drag_coeff_m_inv,
            n_bounces=len(profile.apex_z_m),
            fit_rmse_x_m=0.0,
            fit_rmse_z_m=profile.ballistic_rmse_m,
            initial_pos_xz=(x0_init, z0_init),
            initial_vel_xz=(vx0_init, vz0_init),
            mjcf_friction=(mu_slide_init, 0.005, mu_roll_init),
        )

    # Stage 2: Joint headless MuJoCo condim="6" forward-oracle refinement
    dt_sim = 1.0 / 6000.0
    inertia = gyration_ratio * mass_kg * r_eff * r_eff
    density_mj = drag_coeff_to_mujoco_density(
        profile.drag_coeff_m_inv, mass_kg, (inertia, inertia, inertia)
    )
    spec = MJCFBodySpec(
        name="oblique_oracle",
        geom_type="sphere",
        size=(r_eff,),
        mass=mass_kg,
        diaginertia=(inertia, inertia, inertia),
        friction=(mu_slide_init, 0.005, mu_roll_init),
        solref=(solref_timeconst, dr_init),
        solimp=solimp,
        condim=6,
        cone=cone,
        density=density_mj,
        initial_pos=(x0_init, 0.0, z0_init),
        gravity=(0.0, 0.0, -gravity),
        timestep=dt_sim,
    )
    model = mujoco.MjModel.from_xml_string(write_mjcf(spec, include_ground=True))
    data = mujoco.MjData(model)
    body_id = 1
    t_start = float(t_arr[0])
    step_targets = np.round((t_arr - t_start) / dt_sim).astype(int)
    huber_delta = max(0.008, 2.5 * max(profile.ballistic_rmse_m, 0.0015))

    def _rollout_2d(
        dr: float, mu_s: float, mu_r: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        model.geom_solref[:, 0] = solref_timeconst
        model.geom_solref[:, 1] = dr
        model.geom_friction[:, 0] = mu_s
        model.geom_friction[:, 2] = mu_r
        mujoco.mj_resetData(model, data)
        data.qpos[0] = x0_init
        data.qpos[2] = z0_init
        data.qvel[0] = vx0_init
        data.qvel[2] = vz0_init
        mujoco.mj_forward(model, data)

        x_sim = np.empty(len(t_arr), dtype=np.float64)
        z_sim = np.empty(len(t_arr), dtype=np.float64)
        cur_step = 0
        for idx, tgt in enumerate(step_targets):
            n_adv = int(tgt) - cur_step
            if n_adv > 0:
                mujoco.mj_step(model, data, nstep=n_adv)
                cur_step = int(tgt)
            x_sim[idx] = float(data.xpos[body_id, 0])
            z_sim[idx] = float(data.xpos[body_id, 2])
        return x_sim, z_sim

    if rolling_observed:
        def _loss_3d(p: NDArray[np.float64]) -> float:
            dr_v = float(np.clip(p[0], 0.02, 5.0))
            mu_s_v = float(np.clip(p[1], 0.01, 1.5))
            mu_r_v = float(np.clip(math.exp(float(p[2])), 1e-6, 0.08))
            xs, zs = _rollout_2d(dr_v, mu_s_v, mu_r_v)
            return float(np.mean(huber(huber_delta, zs - z_cal))) + float(
                np.mean(huber(huber_delta, xs - x_arr))
            )

        x0_opt = np.array([dr_init, mu_slide_init, math.log(max(1e-5, mu_roll_init))], dtype=np.float64)
        opt = minimize(
            _loss_3d,
            x0=x0_opt,
            method="Nelder-Mead",
            bounds=[(0.02, 5.0), (0.01, 1.5), (math.log(1e-6), math.log(0.08))],
            options={"maxfev": 65, "xatol": 5e-4, "fatol": 1e-7},
        )
        dr_opt = float(opt.x[0])
        mu_s_opt = float(opt.x[1])
        mu_r_opt = float(math.exp(float(opt.x[2])))
    else:
        def _loss_2d(p: NDArray[np.float64]) -> float:
            dr_v = float(np.clip(p[0], 0.02, 5.0))
            mu_s_v = float(np.clip(p[1], 0.01, 1.5))
            xs, zs = _rollout_2d(dr_v, mu_s_v, mu_roll_init)
            return float(np.mean(huber(huber_delta, zs - z_cal))) + float(
                np.mean(huber(huber_delta, xs - x_arr))
            )

        x0_opt = np.array([dr_init, mu_slide_init], dtype=np.float64)
        opt = minimize(
            _loss_2d,
            x0=x0_opt,
            method="Nelder-Mead",
            bounds=[(0.02, 5.0), (0.01, 1.5)],
            options={"maxfev": 48, "xatol": 5e-4, "fatol": 1e-7},
        )
        dr_opt = float(opt.x[0])
        mu_s_opt = float(opt.x[1])
        mu_r_opt = mu_roll_init

    x_best, z_best = _rollout_2d(dr_opt, mu_s_opt, mu_r_opt)
    rmse_x = float(np.sqrt(np.mean((x_best - x_arr) ** 2)))
    rmse_z = float(np.sqrt(np.mean((z_best - z_cal) ** 2)))

    return ObliqueContactEstimate(
        restitution=solref_to_restitution((solref_timeconst, dr_opt)),
        solref=(solref_timeconst, dr_opt),
        sliding_friction=mu_s_opt,
        sliding_friction_is_lower_bound=mu_is_lower_bound,
        rolling_friction=mu_r_opt,
        rolling_observed=rolling_observed,
        drag_coeff_m_inv=profile.drag_coeff_m_inv,
        n_bounces=len(profile.apex_z_m),
        fit_rmse_x_m=rmse_x,
        fit_rmse_z_m=rmse_z,
        initial_pos_xz=(x0_init, z0_init),
        initial_vel_xz=(vx0_init, vz0_init),
        mjcf_friction=(mu_s_opt, 0.005, mu_r_opt),
    )
