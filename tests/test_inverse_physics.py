"""Ground-truth parameter recovery tests under realistic measurement noise."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from export.mjcf_writer import MJCFBodySpec, write_mjcf
from export.verify_overlay import verify_sim_vs_real
from physics.friction import estimate_inclined_plane_friction
from physics.inertia import _integrate_nonlinear_pendulum, estimate_rigid_body_inertia
from physics.restitution import (
    estimate_vertical_restitution,
    restitution_to_solref,
    solref_to_restitution,
)
from tests.synthetic_val import (
    generate_compound_pendulum,
    generate_inclined_plane_slip,
    generate_vertical_drop,
)


@pytest.mark.parametrize("mu_true", [0.25, 0.45, 0.65])
def test_inclined_plane_friction_recovery_across_seeds(mu_true: float) -> None:
    """Recover MuJoCo Coulomb friction across multiple values and noisy seeds."""
    theta_max = max(0.70, math.atan(mu_true) + 0.25)
    errors_s: list[float] = []
    errors_k: list[float] = []

    for seed in (11, 22, 33, 44, 55):
        data = generate_inclined_plane_slip(
            friction=mu_true,
            theta_max_rad=theta_max,
            duration_s=4.0,
            theta_noise_std_rad=0.003,  # ~0.17 deg ArUco angle noise
            pos_noise_std_m=0.002,  # 2 mm centroid noise
            seed=seed,
        )
        est = estimate_inclined_plane_friction(data.t, data.theta_rad, data.x_ramp_m)
        errors_s.append(abs(est.mu_static - mu_true))
        errors_k.append(abs(est.mu_kinetic - mu_true))
        assert est.fit_rmse_m < 0.006

    assert float(np.mean(errors_s)) < 0.015
    assert float(np.max(errors_s)) < 0.03
    assert float(np.mean(errors_k)) < 0.015
    assert float(np.max(errors_k)) < 0.03


def test_distinct_static_and_kinetic_friction_recovery() -> None:
    """Recover distinct mu_static > mu_kinetic from exact rotating-ramp dynamics."""
    mu_s_true = 0.55
    mu_k_true = 0.34
    omega = 0.20
    g = 9.81
    t = np.linspace(0.0, 4.0, 241, dtype=np.float64)
    th_true = omega * t
    ts_true = math.atan(mu_s_true) / omega

    # Integrate exact rotating-ramp equations with sudden drop from mu_s to mu_k at ts_true
    x_true = np.zeros_like(t)
    v = 0.0
    x = 0.0
    for i in range(len(t) - 1):
        if t[i + 1] <= ts_true:
            continue
        h = float(t[i + 1] - max(t[i], ts_true))
        th_m = 0.5 * (float(th_true[i]) + float(th_true[i + 1]))
        n_m = max(0.0, g * math.cos(th_m) - 2.0 * v * omega)
        a = g * math.sin(th_m) + x * omega * omega - mu_k_true * n_m
        x += v * h + 0.5 * a * h * h
        v += a * h
        x_true[i + 1] = x

    rng = np.random.default_rng(2026)
    th_noisy = th_true + rng.normal(0.0, 0.002, size=len(t))
    x_noisy = x_true + rng.normal(0.0, 0.0015, size=len(t))

    est = estimate_inclined_plane_friction(t, th_noisy, x_noisy, gravity=g)
    assert est.mu_static == pytest.approx(mu_s_true, abs=0.02)
    assert est.mu_kinetic == pytest.approx(mu_k_true, abs=0.02)
    assert est.slip_onset_time_s == pytest.approx(ts_true, abs=0.05)


def test_solref_unilateral_roundtrip() -> None:
    """Verify exact analytical inversion of MuJoCo's unilateral spring-damper contact law."""
    for e_target in (0.02, 0.13533528, 0.25, 0.50, 0.72, 0.90, 0.98):
        solref = restitution_to_solref(e_target, timeconst=0.005)
        assert solref[0] == pytest.approx(0.005)
        assert solref[1] > 0.0
        e_recovered = solref_to_restitution(solref)
        assert e_recovered == pytest.approx(e_target, abs=1e-9)


@pytest.mark.parametrize("dampratio", [0.12, 0.25, 0.50, 0.85])
def test_vertical_restitution_recovery_across_regimes(dampratio: float) -> None:
    """Recover both restitution e and MuJoCo solref dampratio under 2 mm Gaussian noise."""
    true_solref = (0.004, dampratio)
    true_e = solref_to_restitution(true_solref)

    for seed in (101, 202, 303):
        drop = generate_vertical_drop(
            solref=true_solref,
            duration_s=2.5,
            pos_noise_std_m=0.002,
            seed=seed,
        )
        est = estimate_vertical_restitution(drop.t, drop.z_m, solref_timeconst=0.004)
        assert est.restitution == pytest.approx(true_e, abs=0.02)
        assert est.fit_rmse_m < 0.005
        # Verify solref dampratio is accurately recovered
        assert est.solref[1] == pytest.approx(dampratio, rel=0.08, abs=0.015)


@pytest.mark.parametrize("theta0_rad", [0.22, 1.15])
def test_compound_pendulum_inertia_small_and_large_angle(theta0_rad: float) -> None:
    """Recover true COM inertia at both small (13 deg) and strongly nonlinear (66 deg) swings."""
    for seed in (7, 19, 31):
        pend = generate_compound_pendulum(
            mass_kg=1.2,
            pivot_to_com_m=0.40,
            icom_kgm2=0.065,
            joint_damping=0.04,
            theta0_rad=theta0_rad,
            duration_s=4.5,
            theta_noise_std_rad=0.004,
            seed=seed,
        )
        est = estimate_rigid_body_inertia(
            pend.t,
            pend.theta_rad,
            mass_kg=pend.mass_kg,
            pivot_to_com_m=pend.pivot_to_com_m,
        )
        assert est.diaginertia_kgm2[1] == pytest.approx(0.065, rel=0.03)
        assert est.com_m == pytest.approx((0.0, 0.0, -0.40))
        assert est.fit_rmse < 0.008


def test_3axis_asymmetric_rigid_body_inertia() -> None:
    """Identify distinct (I_xx, I_yy, I_zz) of a 3D rectangular block from 3 orthogonal swings."""
    mass = 2.0
    lx, ly, lz = 0.30, 0.20, 0.10
    ix_true = (mass / 12.0) * (ly**2 + lz**2)
    iy_true = (mass / 12.0) * (lx**2 + lz**2)
    iz_true = (mass / 12.0) * (lx**2 + ly**2)
    d = 0.25
    g = 9.81

    t = np.linspace(0.0, 4.0, 241, dtype=np.float64)
    rng = np.random.default_rng(808)
    swings = []
    for icom in (ix_true, iy_true, iz_true):
        omega0_sq = (mass * g * d) / (icom + mass * d * d)
        th_clean = _integrate_nonlinear_pendulum(t, 0.75, 0.0, 0.08, omega0_sq, 0.0)
        swings.append(th_clean + rng.normal(0.0, 0.003, size=len(t)))

    theta_3d = np.column_stack(swings)
    est = estimate_rigid_body_inertia(t, theta_3d, mass_kg=mass, pivot_to_com_m=d, gravity=g)
    assert est.diaginertia_kgm2[0] == pytest.approx(ix_true, rel=0.03)
    assert est.diaginertia_kgm2[1] == pytest.approx(iy_true, rel=0.03)
    assert est.diaginertia_kgm2[2] == pytest.approx(iz_true, rel=0.03)


def test_end_to_end_calibrated_mjcf_rollout_overlay(tmp_path: Path) -> None:
    """Close the Sim-to-Real-to-Sim loop: noisy drop -> calibrate -> export MJCF -> rollout overlay."""
    drop = generate_vertical_drop(
        geom_type="sphere",
        h0_m=1.1,
        solref=(0.004, 0.20),
        duration_s=2.0,
        pos_noise_std_m=0.0015,
        seed=515,
    )
    est = estimate_vertical_restitution(drop.t, drop.z_m, solref_timeconst=0.004)

    radius = 0.05
    mass = 0.2
    inertia = 0.4 * mass * radius * radius
    spec = MJCFBodySpec(
        name="calibrated_sphere",
        geom_type="sphere",
        size=(radius,),
        mass=mass,
        diaginertia=(inertia, inertia, inertia),
        solref=est.solref,
        initial_pos=(0.0, 0.0, drop.h0_m),
        timestep=1.0 / 12000.0,
    )
    xml_path = tmp_path / "calibrated_sphere.xml"
    plot_path = tmp_path / "overlay.png"
    write_mjcf(spec, output_path=xml_path)

    overlay = verify_sim_vs_real(xml_path, drop.t, drop.z_m, output_plot=plot_path)
    assert plot_path.exists() and plot_path.stat().st_size > 1000
    assert overlay.rmse_m < 0.015  # Full 2.0s multi-bounce trajectory matches within 15 mm!
