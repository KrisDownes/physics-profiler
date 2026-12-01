"""Multi-trajectory joint MuJoCo contact identification over (solref, solimp).

Standard single-clip calibration with fixed ``solimp`` produces velocity-independent
restitution. By jointly optimizing ``solref=(timeconst, dampratio)`` AND MuJoCo's
depth-dependent impedance ramp ``solimp=(d0, dwidth, width)`` across multiple drop
heights / impact speeds simultaneously, MuJoCo captures real-world velocity-dependent
viscoelastic contact dissipation (e.g., hardwood plank flex + polymer hysteresis).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import huber

from export.mjcf_writer import MJCFBodySpec, write_mjcf
from physics.restitution import ApexProfile, detect_bounce_apexes, restitution_to_solref


@dataclass(frozen=True)
class DropObservation:
    """Single tracked vertical drop/bounce trajectory for multi-clip joint SysID."""

    name: str
    t: NDArray[np.float64]
    z_m: NDArray[np.float64]
    h0_override: float | None = None
    v0_override: float | None = None


@dataclass(frozen=True)
class JointContactEstimate:
    """Jointly calibrated MuJoCo contact parameters across multiple impact speeds."""

    solref: tuple[float, float]
    solimp: tuple[float, float, float]
    per_clip_rmse_m: dict[str, float]
    mean_rmse_m: float
    solref_dr_range: tuple[float, float]
    n_clips: int


def _prepare_clip(
    obs: DropObservation, gravity: float
) -> tuple[ApexProfile, float, float, NDArray[np.int64], list[tuple[int, int]], NDArray[np.float64]]:
    t_arr = np.asarray(obs.t, dtype=np.float64)
    z_arr = np.asarray(obs.z_m, dtype=np.float64)
    prof = detect_bounce_apexes(t_arr, z_arr, gravity=gravity)

    h0 = float(obs.h0_override) if obs.h0_override is not None else prof.h0_m
    v0 = float(obs.v0_override) if obs.v0_override is not None else prof.v0_mps

    dt_sim = 1.0 / 12000.0
    step_targets = np.round((t_arr - t_arr[0]) / dt_sim).astype(np.int64)

    win_bounds: list[tuple[int, int]] = []
    win_edges = [*prof.impact_times_s, prof.settling_time_s + 0.02]
    for k in range(len(prof.apex_z_m)):
        w_lo = int(np.searchsorted(t_arr, win_edges[k], side="left"))
        w_hi = int(np.searchsorted(t_arr, win_edges[k + 1], side="right"))
        if w_hi - w_lo >= 2:
            win_bounds.append((w_lo, w_hi))
    target_apexes = np.asarray(prof.apex_z_m[: len(win_bounds)], dtype=np.float64)
    return prof, h0, v0, step_targets, win_bounds, target_apexes


def fit_joint_contact_model(
    observations: list[DropObservation],
    *,
    mass_kg: float,
    radius_m: float,
    gravity: float = 9.81,
    optimize_solimp: bool = True,
    seed: int = 42,
) -> JointContactEstimate:
    """Jointly optimize MuJoCo ``(solref, solimp)`` across multiple drop heights/speeds.

    Parameters
    ----------
    observations:
        Non-empty list of ``DropObservation`` trajectories for the same object/surface pair.
    mass_kg:
        Object mass in kilograms.
    radius_m:
        Object sphere radius in meters.
    gravity:
        Gravitational acceleration magnitude in m/s^2.
    optimize_solimp:
        If ``True``, jointly fits ``solimp=(d0, dwidth, width)`` alongside ``solref=(tc, dr)``
        to capture velocity-dependent viscoelastic energy loss across impact speeds.
    seed:
        Deterministic RNG seed for multi-start perturbations.
    """
    if not observations:
        raise ValueError("observations must be non-empty")
    if mass_kg <= 0.0 or radius_m <= 0.0 or gravity <= 0.0:
        raise ValueError("mass_kg, radius_m, and gravity must be strictly positive")

    prepared = [_prepare_clip(obs, gravity) for obs in observations]
    dt_sim = 1.0 / 12000.0
    inertia = 0.4 * mass_kg * radius_m * radius_m

    spec = MJCFBodySpec(
        name="joint_sysid_body",
        geom_type="sphere",
        size=(radius_m,),
        mass=mass_kg,
        diaginertia=(inertia, inertia, inertia),
        solref=(0.005, 0.22),
        solimp=(0.95, 0.99, 0.001),
        initial_pos=(0.0, 0.0, 1.0),
        gravity=(0.0, 0.0, -gravity),
        timestep=dt_sim,
    )
    model = mujoco.MjModel.from_xml_string(write_mjcf(spec, include_ground=True))
    data = mujoco.MjData(model)
    body_id = 1

    def _rollout_clip(
        idx: int,
        solref: tuple[float, float],
        solimp: tuple[float, float, float],
    ) -> NDArray[np.float64]:
        _, h0, v0, step_targets, _, _ = prepared[idx]
        model.geom_solref[:, 0] = solref[0]
        model.geom_solref[:, 1] = solref[1]
        model.geom_solimp[:, 0] = solimp[0]
        model.geom_solimp[:, 1] = solimp[1]
        model.geom_solimp[:, 2] = solimp[2]

        mujoco.mj_resetData(model, data)
        data.qpos[2] = h0
        data.qvel[2] = v0
        mujoco.mj_forward(model, data)

        z_sim = np.empty(len(step_targets), dtype=np.float64)
        cur_step = 0
        for j, tgt in enumerate(step_targets):
            n_adv = int(tgt) - cur_step
            if n_adv > 0:
                mujoco.mj_step(model, data, nstep=n_adv)
                cur_step = int(tgt)
            z_sim[j] = float(data.xpos[body_id, 2])
        return z_sim

    def _clip_loss(idx: int, solref: tuple[float, float], solimp: tuple[float, float, float]) -> float:
        prof, _, _, _, win_bounds, target_apexes = prepared[idx]
        z_obs = np.asarray(observations[idx].z_m, dtype=np.float64)
        z_sim = _rollout_clip(idx, solref, solimp)
        delta = max(0.008, 2.5 * max(prof.ballistic_rmse_m, 0.001))
        traj_term = float(np.mean(huber(delta, z_sim - z_obs)))

        if len(win_bounds) == 0:
            return traj_term
        sim_ap = np.array(
            [float(np.max(z_sim[lo:hi])) for lo, hi in win_bounds], dtype=np.float64
        )
        rel_ap_mse = float(np.mean(((sim_ap - target_apexes) / np.maximum(target_apexes, 0.02)) ** 2))
        return traj_term + 0.08 * rel_ap_mse

    # Warm-start from median ballistic restitution across clips
    e_vals = [p[0].ballistic_restitution for p in prepared]
    e_med = float(np.median(e_vals))
    _, dr_warm = restitution_to_solref(e_med, 0.005)
    dr_warm = float(np.clip(dr_warm, 0.03, 3.0))

    if optimize_solimp:
        bounds = [
            (0.002, 0.025),   # timeconst
            (0.03, 2.5),      # dampratio
            (0.50, 0.995),    # solimp d0 (shallow penetration impedance)
            (0.60, 0.999),    # solimp dwidth (deep penetration impedance)
            (0.0002, 0.015),  # solimp width (penetration transition scale in m)
        ]

        def _obj_5d(x: NDArray[np.float64]) -> float:
            tc, dr, d0, dw, width = [float(v) for v in x]
            sref = (tc, dr)
            simp = (d0, dw, width)
            return float(np.mean([_clip_loss(i, sref, simp) for i in range(len(observations))]))

        rng = np.random.default_rng(seed)
        starts = [
            np.array([0.005, dr_warm, 0.95, 0.99, 0.001], dtype=np.float64),
            np.array([0.006, dr_warm * 0.95, 0.80, 0.99, 0.003], dtype=np.float64),
            np.array([0.008, dr_warm * 1.05, 0.98, 0.80, 0.003], dtype=np.float64),
        ]
        # One deterministic random restart around warm start
        starts.append(
            np.clip(
                np.array([0.006, dr_warm, 0.90, 0.95, 0.002])
                * rng.uniform(0.85, 1.15, size=5),
                [b[0] for b in bounds],
                [b[1] for b in bounds],
            )
        )
        best_x = min(starts, key=_obj_5d)
        opt = minimize(
            _obj_5d,
            best_x,
            method="Nelder-Mead",
            bounds=bounds,
            options={"maxfev": 75, "xatol": 5e-4, "fatol": 1e-6},
        )
        best_solref = (float(opt.x[0]), float(opt.x[1]))
        best_solimp = (float(opt.x[2]), float(opt.x[3]), float(opt.x[4]))
    else:
        bounds_2d = [(0.002, 0.025), (0.03, 2.5)]
        fixed_simp = (0.95, 0.99, 0.001)

        def _obj_2d(x: NDArray[np.float64]) -> float:
            sref = (float(x[0]), float(x[1]))
            return float(np.mean([_clip_loss(i, sref, fixed_simp) for i in range(len(observations))]))

        opt2 = minimize(
            _obj_2d,
            np.array([0.005, dr_warm], dtype=np.float64),
            method="Nelder-Mead",
            bounds=bounds_2d,
            options={"maxfev": 45, "xatol": 5e-4, "fatol": 1e-6},
        )
        best_solref = (float(opt2.x[0]), float(opt2.x[1]))
        best_solimp = fixed_simp

    per_clip_rmse: dict[str, float] = {}
    for i, obs in enumerate(observations):
        z_sim = _rollout_clip(i, best_solref, best_solimp)
        z_obs = np.asarray(obs.z_m, dtype=np.float64)
        per_clip_rmse[obs.name] = float(np.sqrt(np.mean((z_sim - z_obs) ** 2)))

    # Empirical dampratio spread from per-clip ballistic restitution estimates
    clip_drs = [restitution_to_solref(e, best_solref[0])[1] for e in e_vals]
    dr_lo = min(best_solref[1], min(clip_drs)) * 0.92
    dr_hi = max(best_solref[1], max(clip_drs)) * 1.08

    return JointContactEstimate(
        solref=best_solref,
        solimp=best_solimp,
        per_clip_rmse_m=per_clip_rmse,
        mean_rmse_m=float(np.mean(list(per_clip_rmse.values()))),
        solref_dr_range=(float(max(0.01, dr_lo)), float(dr_hi)),
        n_clips=len(observations),
    )
