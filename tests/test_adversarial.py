"""Adversarial stress tests for inverse-physics solvers and rollout verification."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from export.verify_overlay import verify_sim_vs_real
from physics.friction import estimate_inclined_plane_friction
from physics.inertia import _integrate_nonlinear_pendulum, estimate_rigid_body_inertia
from physics.restitution import estimate_vertical_restitution
from tests.synthetic_val import (
    generate_compound_pendulum,
    generate_inclined_plane_slip,
    generate_vertical_drop,
)


def test_adversarial_gross_tracking_outliers_all_solvers() -> None:
    """Inject 0.4 m / 0.5 rad tracking glitches on multiple frames and verify robust recovery."""
    rng = np.random.default_rng(9001)

    # 1. Friction with gross position & angle glitches
    slip = generate_inclined_plane_slip(friction=0.45, seed=10)
    x_corrupt = slip.x_ramp_m.copy()
    th_corrupt = slip.theta_rad.copy()
    glitch_idx = rng.choice(np.arange(10, len(slip.t) - 10), size=6, replace=False)
    x_corrupt[glitch_idx[:3]] += np.array([0.45, -0.35, 0.50])
    th_corrupt[glitch_idx[3:]] += np.array([0.25, -0.30, 0.20])

    f_est = estimate_inclined_plane_friction(slip.t, th_corrupt, x_corrupt)
    assert f_est.mu_static == pytest.approx(0.45, abs=0.03)
    assert f_est.mu_kinetic == pytest.approx(0.45, abs=0.03)

    # 2. Restitution with mid-air downward spike glitches (simulating false floor detections)
    drop = generate_vertical_drop(solref=(0.004, 0.18), seed=20)
    z_corrupt = drop.z_m.copy()
    # Single-frame drop to floor level right in the middle of free-fall!
    z_corrupt[10] = 0.04
    z_corrupt[45] = 0.95
    z_corrupt[80] = 0.02

    r_clean = estimate_vertical_restitution(drop.t, drop.z_m)
    r_corrupt = estimate_vertical_restitution(drop.t, z_corrupt)
    assert r_corrupt.restitution == pytest.approx(r_clean.restitution, abs=0.02)

    # 3. Inertia with 0.6 rad angular outlier spikes
    pend = generate_compound_pendulum(icom_kgm2=0.050, seed=30)
    th_pend = pend.theta_rad.copy()
    th_pend[[25, 90, 155, 210]] += np.array([0.6, -0.55, 0.7, -0.5])

    i_est = estimate_rigid_body_inertia(
        pend.t, th_pend, mass_kg=pend.mass_kg, pivot_to_com_m=pend.pivot_to_com_m
    )
    assert i_est.diaginertia_kgm2[0] == pytest.approx(0.050, rel=0.04)


def test_adversarial_variable_framerate_and_dropped_frames() -> None:
    """Subsample irregularly (dropping 30% of frames at random) and add clock jitter."""
    rng = np.random.default_rng(404)

    drop = generate_vertical_drop(solref=(0.004, 0.22), pos_noise_std_m=0.0, seed=1)
    keep = np.sort(rng.choice(len(drop.t), size=int(0.7 * len(drop.t)), replace=False))
    t_vfr = drop.t[keep] + rng.uniform(-0.001, 0.001, size=len(keep))
    t_vfr = np.maximum.accumulate(t_vfr + np.arange(len(keep)) * 1e-6)
    z_vfr = np.interp(t_vfr, drop.t, drop.z_m) + rng.normal(0.0, 0.0015, size=len(keep))

    est = estimate_vertical_restitution(t_vfr, z_vfr)
    est_ref = estimate_vertical_restitution(drop.t, drop.z_m)
    assert est.restitution == pytest.approx(est_ref.restitution, abs=0.025)

    pend = generate_compound_pendulum(theta_noise_std_rad=0.0, seed=2)
    keep_p = np.sort(rng.choice(len(pend.t), size=int(0.65 * len(pend.t)), replace=False))
    i_est = estimate_rigid_body_inertia(
        pend.t[keep_p],
        pend.theta_rad[keep_p] + rng.normal(0.0, 0.003, size=len(keep_p)),
        mass_kg=pend.mass_kg,
        pivot_to_com_m=pend.pivot_to_com_m,
    )
    assert i_est.diaginertia_kgm2[0] == pytest.approx(pend.true_icom_kgm2, rel=0.03)


def test_adversarial_heavy_noise_graceful_degradation() -> None:
    """Verify monotonic, bounded estimation error up to 10 mm position noise."""
    clean_drop = generate_vertical_drop(solref=(0.004, 0.15), pos_noise_std_m=0.0, seed=77)
    e_clean = estimate_vertical_restitution(clean_drop.t, clean_drop.z_m).restitution

    for pos_sigma, tol in [(0.001, 0.015), (0.005, 0.035), (0.010, 0.065)]:
        drop = generate_vertical_drop(solref=(0.004, 0.15), pos_noise_std_m=pos_sigma, seed=77)
        est = estimate_vertical_restitution(drop.t, drop.z_m)
        assert 0.0 <= est.restitution <= 1.0
        assert abs(est.restitution - e_clean) < tol


def test_adversarial_dead_inelastic_drop_vs_no_impact() -> None:
    """Distinguish a dead inelastic impact (e=0) from a truncated mid-air arc (ValueError)."""
    rng = np.random.default_rng(55)
    t = np.linspace(0.0, 1.5, 91, dtype=np.float64)
    g = 9.81
    z_dead = np.maximum(0.05, 1.1 - 0.5 * g * t * t) + rng.normal(0.0, 0.001, size=len(t))

    dead_est = estimate_vertical_restitution(t, z_dead, gravity=g)
    assert dead_est.restitution == pytest.approx(0.0, abs=1e-6)
    assert dead_est.solref[1] >= 10.0

    # Truncated mid-air arc that never reaches the floor -> must reject, never fabricate e!
    t_air = np.linspace(0.0, 0.35, 30, dtype=np.float64)
    z_air = 1.5 - 0.5 * g * t_air * t_air
    with pytest.raises(ValueError, match="impact"):
        estimate_vertical_restitution(t_air, z_air, gravity=g)


def test_adversarial_unphysical_and_degenerate_regimes_rejected(tmp_path: Path) -> None:
    """Verify solvers raise crisp ValueErrors on unphysical, non-monotonic, or corrupted data."""
    t = np.linspace(0.0, 3.0, 181, dtype=np.float64)

    # 1. Ramp never tilts enough to cause slip -> static friction unidentifiable
    slip_none = generate_inclined_plane_slip(friction=0.95, theta_max_rad=0.35, seed=1)
    with pytest.raises(ValueError, match="No slip"):
        estimate_inclined_plane_friction(slip_none.t, slip_none.theta_rad, slip_none.x_ramp_m)

    # 2. Object already sliding rapidly at t=0 -> static onset unobservable
    x_already = 0.8 * t + 1.5 * t * t
    with pytest.raises(ValueError, match="already slipping"):
        estimate_inclined_plane_friction(t, 0.5 + 0.1 * t, x_already)

    # 3. Super-elastic active floor bounce (e > 1.05 violates passive mechanics)
    t_b = np.linspace(0.0, 1.6, 161, dtype=np.float64)
    z_super = np.where(
        t_b <= 0.5,
        1.22625 - 0.5 * 9.81 * t_b**2,
        np.maximum(0.0, 7.5 * (t_b - 0.5) - 0.5 * 9.81 * (t_b - 0.5) ** 2),
    )
    with pytest.raises(ValueError, match="super-elastic"):
        estimate_vertical_restitution(t_b, z_super)

    # 4. Compound pendulum oscillating faster than a point-mass pendulum (omega_0^2 > g/d -> I_com < 0)
    d = 0.50
    omega0_unphysical = (9.81 / d) * 1.4  # Faster than g/d!
    th_unphys = _integrate_nonlinear_pendulum(t, 0.3, 0.0, 0.02, omega0_unphysical, 0.0)
    with pytest.raises(ValueError, match="non-positive COM inertia"):
        estimate_rigid_body_inertia(t, th_unphys, mass_kg=1.0, pivot_to_com_m=d)

    # 5. 3-axis inertia violating rigid-body triangle inequality (Ix + Iy < Iz)
    mass = 1.0
    swings_bad = []
    for icom_bad in (0.01, 0.01, 0.05):  # 0.01 + 0.01 = 0.02 < 0.05!
        w2 = (mass * 9.81 * d) / (icom_bad + mass * d * d)
        swings_bad.append(_integrate_nonlinear_pendulum(t, 0.3, 0.0, 0.01, w2, 0.0))
    with pytest.raises(ValueError, match="triangle inequality"):
        estimate_rigid_body_inertia(t, np.column_stack(swings_bad), mass_kg=mass, pivot_to_com_m=d)

    # 6. NaNs, non-monotonic timestamps, negative gravity, missing MJCF
    t_bad = t.copy()
    t_bad[10] = t_bad[9]
    with pytest.raises(ValueError, match="monotonically"):
        estimate_inclined_plane_friction(t_bad, 0.2 * t, 0.1 * t**2)

    z_nan = np.ones_like(t)
    z_nan[5] = math.nan
    with pytest.raises(ValueError, match="NaN"):
        estimate_vertical_restitution(t, z_nan)

    with pytest.raises(ValueError, match="gravity"):
        estimate_rigid_body_inertia(t, np.sin(2.0 * t), mass_kg=1.0, pivot_to_com_m=0.2, gravity=-9.81)

    with pytest.raises(FileNotFoundError):
        verify_sim_vs_real(tmp_path / "missing.xml", t[:10], np.zeros(10))
