"""Verification tests for quadratic aerodynamic drag and 2D oblique + rolling SysID."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from export.mjcf_writer import MJCFBodySpec, write_mjcf
from physics.oblique import estimate_oblique_contact
from physics.restitution import (
    ballistic_drag_state,
    drag_coeff_to_mujoco_density,
    estimate_vertical_restitution,
    solref_to_restitution,
)


def _rk4_vertical_drag(
    t: np.ndarray, z0: float, v0: float, gravity: float, drag_coeff: float
) -> tuple[np.ndarray, np.ndarray]:
    z_out = np.empty_like(t)
    v_out = np.empty_like(t)
    z, v = z0, v0
    z_out[0], v_out[0] = z, v
    for k in range(1, len(t)):
        dt_total = float(t[k] - t[k - 1])
        n_sub = max(1, int(math.ceil(abs(dt_total) * 4000.0)))
        h = dt_total / n_sub
        for _ in range(n_sub):
            def acc(vv: float) -> float:
                return -gravity - drag_coeff * vv * abs(vv)

            k1z, k1v = v, acc(v)
            k2z, k2v = v + 0.5 * h * k1v, acc(v + 0.5 * h * k1v)
            k3z, k3v = v + 0.5 * h * k2v, acc(v + 0.5 * h * k2v)
            k4z, k4v = v + h * k3v, acc(v + h * k3v)
            z += h * (k1z + 2.0 * k2z + 2.0 * k3z + k4z) / 6.0
            v += h * (k1v + 2.0 * k2v + 2.0 * k3v + k4v) / 6.0
        z_out[k], v_out[k] = z, v
    return z_out, v_out


def test_ballistic_drag_state_matches_rk4_and_vacuum_limit() -> None:
    g = 9.81
    kd = 0.24
    t_fwd = np.linspace(0.0, 0.75, 46)

    # Ascending -> apex -> descending
    z_an, v_an = ballistic_drag_state(t_fwd, 0.02, 3.6, g, kd)
    z_rk, v_rk = _rk4_vertical_drag(t_fwd, 0.02, 3.6, g, kd)
    assert float(np.max(np.abs(z_an - z_rk))) < 1e-9
    assert float(np.max(np.abs(v_an - v_rk))) < 1e-8

    # Pure descending from negative v0
    z_dn, v_dn = ballistic_drag_state(t_fwd, 2.0, -1.5, g, kd)
    z_rk2, v_rk2 = _rk4_vertical_drag(t_fwd, 2.0, -1.5, g, kd)
    assert float(np.max(np.abs(z_dn - z_rk2))) < 1e-9
    assert float(np.max(np.abs(v_dn - v_rk2))) < 1e-8

    # Vacuum limit k_d = 0
    z_vac, v_vac = ballistic_drag_state(t_fwd, 1.2, 2.5, g, 0.0)
    assert float(np.max(np.abs(z_vac - (1.2 + 2.5 * t_fwd - 0.5 * g * t_fwd**2)))) < 1e-12
    assert float(np.max(np.abs(v_vac - (2.5 - g * t_fwd)))) < 1e-12


def test_drag_coeff_to_mujoco_density_exact_force_match() -> None:
    m = 0.0027
    r = 0.02
    inertia = 0.4 * m * r * r
    kd_target = 0.25
    density = drag_coeff_to_mujoco_density(kd_target, m, (inertia, inertia, inertia))

    spec = MJCFBodySpec(
        name="drag_check",
        geom_type="sphere",
        size=(r,),
        mass=m,
        diaginertia=(inertia, inertia, inertia),
        density=density,
        initial_pos=(0.0, 0.0, 5.0),
        timestep=0.001,
    )
    model = mujoco.MjModel.from_xml_string(write_mjcf(spec, include_ground=False))
    data = mujoco.MjData(model)
    vz = -4.2
    data.qvel[2] = vz
    mujoco.mj_forward(model, data)

    expected_force = -m * kd_target * vz * abs(vz)
    assert math.isclose(float(data.qfrc_passive[2]), expected_force, rel_tol=1e-12)


def test_quadratic_drag_recovers_pingpong_restitution_and_rejects_heavy_ball_noise() -> None:
    # 1. Ping-pong ball in real air (density = 1.225 kg/m^3)
    m, r = 0.0027, 0.02
    inertia = 0.4 * m * r * r
    true_sr = (0.004, 0.08)
    true_e = solref_to_restitution(true_sr)
    true_kd = 1.2 * 1.225 * (r**2) / m  # exact MuJoCo inertia-box drag coeff

    spec = MJCFBodySpec(
        name="pingpong",
        geom_type="sphere",
        size=(r,),
        mass=m,
        diaginertia=(inertia, inertia, inertia),
        solref=true_sr,
        density=1.225,
        initial_pos=(0.0, 0.0, 1.8),
        timestep=1.0 / 12000.0,
    )
    model = mujoco.MjModel.from_xml_string(write_mjcf(spec, include_ground=True))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    fps = 60.0
    t_arr = np.arange(150, dtype=np.float64) / fps
    z_clean = np.empty(150, dtype=np.float64)
    for k in range(150):
        z_clean[k] = float(data.xpos[1, 2])
        mujoco.mj_step(model, data, nstep=200)

    rng = np.random.default_rng(7)
    z_noisy = z_clean + rng.normal(0.0, 0.002, size=len(z_clean))

    est_vac = estimate_vertical_restitution(t_arr, z_noisy, solref_timeconst=0.004, estimate_drag=False)
    est_drag = estimate_vertical_restitution(t_arr, z_noisy, solref_timeconst=0.004, estimate_drag=True)

    # Vacuum model suffers >10% restitution error and >12 mm RMSE; drag model fixes both
    assert abs(est_vac.restitution - true_e) > 0.08
    assert est_vac.fit_rmse_m > 0.012
    assert abs(est_drag.restitution - true_e) < 0.025
    assert abs(est_drag.drag_coeff_m_inv - true_kd) / true_kd < 0.10
    assert est_drag.fit_rmse_m < 0.004

    # 2. Heavy ball in vacuum (density = 0.0): BIC must reject spurious drag
    spec_heavy = MJCFBodySpec(
        name="heavy",
        geom_type="sphere",
        size=(0.02134,),
        mass=0.04593,
        diaginertia=(8.37e-6, 8.37e-6, 8.37e-6),
        solref=(0.004, 0.20),
        density=0.0,
        initial_pos=(0.0, 0.0, 1.2),
        timestep=1.0 / 12000.0,
    )
    m_h = mujoco.MjModel.from_xml_string(write_mjcf(spec_heavy, include_ground=True))
    d_h = mujoco.MjData(m_h)
    mujoco.mj_forward(m_h, d_h)
    t_h = np.arange(110, dtype=np.float64) / fps
    z_h = np.empty(110, dtype=np.float64)
    for k in range(110):
        z_h[k] = float(d_h.xpos[1, 2])
        mujoco.mj_step(m_h, d_h, nstep=200)
    z_h_noisy = z_h + rng.normal(0.0, 0.002, size=len(z_h))
    est_heavy = estimate_vertical_restitution(t_h, z_h_noisy, solref_timeconst=0.004, estimate_drag=True)
    assert est_heavy.drag_coeff_m_inv == 0.0


def test_oblique_contact_recovers_solref_sliding_and_rolling_friction() -> None:
    m, r = 0.04593, 0.02134
    inertia = 0.4 * m * r * r
    true_dr = 0.25
    true_e = solref_to_restitution((0.004, true_dr))
    true_mu_s = 0.14
    true_mu_r = 0.0025

    spec = MJCFBodySpec(
        name="oblique_gt",
        geom_type="sphere",
        size=(r,),
        mass=m,
        diaginertia=(inertia, inertia, inertia),
        friction=(true_mu_s, 0.005, true_mu_r),
        solref=(0.004, true_dr),
        condim=6,
        cone="elliptic",
        initial_pos=(0.0, 0.0, 0.55),
        timestep=1.0 / 6000.0,
    )
    model = mujoco.MjModel.from_xml_string(write_mjcf(spec, include_ground=True))
    data = mujoco.MjData(model)
    data.qvel[0] = 2.4
    mujoco.mj_forward(model, data)

    fps = 60.0
    n_frames = 160
    t_arr = np.arange(n_frames, dtype=np.float64) / fps
    x_clean = np.empty(n_frames, dtype=np.float64)
    z_clean = np.empty(n_frames, dtype=np.float64)
    for k in range(n_frames):
        x_clean[k] = float(data.xpos[1, 0])
        z_clean[k] = float(data.xpos[1, 2])
        mujoco.mj_step(model, data, nstep=100)

    rng = np.random.default_rng(42)
    x_noisy = x_clean + rng.normal(0.0, 0.002, size=n_frames)
    z_noisy = z_clean + rng.normal(0.0, 0.002, size=n_frames)

    est = estimate_oblique_contact(t_arr, x_noisy, z_noisy, mass_kg=m, radius_m=r)

    assert abs(est.restitution - true_e) < 0.04
    assert not est.sliding_friction_is_lower_bound
    assert abs(est.sliding_friction - true_mu_s) < 0.03
    assert est.rolling_observed
    assert abs(est.rolling_friction - true_mu_r) / true_mu_r < 0.35
    assert est.fit_rmse_z_m < 0.008
    assert est.fit_rmse_x_m < 0.015

    # Exported condim=6 MJCF must load cleanly in MuJoCo
    xml_out = write_mjcf(
        MJCFBodySpec(
            name="calibrated_oblique",
            geom_type="sphere",
            size=(r,),
            mass=m,
            diaginertia=(inertia, inertia, inertia),
            friction=est.mjcf_friction,
            solref=est.solref,
            condim=6,
        )
    )
    reloaded = mujoco.MjModel.from_xml_string(xml_out)
    assert int(reloaded.geom_condim[1]) == 6


def test_oblique_contact_detects_sticking_lower_bound() -> None:
    m, r = 0.04593, 0.02134
    inertia = 0.4 * m * r * r
    spec = MJCFBodySpec(
        name="oblique_stick",
        geom_type="sphere",
        size=(r,),
        mass=m,
        diaginertia=(inertia, inertia, inertia),
        friction=(0.30, 0.005, 0.0005),
        solref=(0.004, 0.20),
        condim=6,
        initial_pos=(0.0, 0.0, 0.70),
        timestep=1.0 / 6000.0,
    )
    model = mujoco.MjModel.from_xml_string(write_mjcf(spec, include_ground=True))
    data = mujoco.MjData(model)
    data.qvel[0] = 1.2
    mujoco.mj_forward(model, data)

    fps = 60.0
    n_frames = 90
    t_arr = np.arange(n_frames, dtype=np.float64) / fps
    x_arr = np.empty(n_frames, dtype=np.float64)
    z_arr = np.empty(n_frames, dtype=np.float64)
    for k in range(n_frames):
        x_arr[k] = float(data.xpos[1, 0])
        z_arr[k] = float(data.xpos[1, 2])
        mujoco.mj_step(model, data, nstep=100)

    est = estimate_oblique_contact(
        t_arr, x_arr, z_arr, mass_kg=m, radius_m=r, use_mujoco_oracle=False
    )
    assert est.sliding_friction_is_lower_bound
    assert est.sliding_friction >= 0.05
