"""Adversarial parameter-recovery and closed-loop MJCF verification test suite.

Enforces strict pass criteria across all synthetic edge cases:
  - Recover ground-truth friction ``mu`` within +/- 0.03.
  - Match simulated bounce apexes within 5% error (under 10 seconds per object).
  - Enforce positive mass and 3D inertia triangle inequalities on primitives and point clouds.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np
import pytest

from export.mjcf_writer import MJCFBodySpec, write_mjcf
from export.verify_overlay import verify_sim_vs_real
from physics.friction import estimate_inclined_plane_friction
from physics.inertia import (
    InertiaEstimate,
    compute_point_mass_inertia,
    compute_primitive_inertia,
    estimate_from_balance_test,
    validate_inertia_parameters,
)
from physics.restitution import detect_bounce_apexes, estimate_vertical_restitution
from tests.synthetic_val import generate_inclined_plane_slip, generate_vertical_drop


# ---------------------------------------------------------------------------
# 1. Inclined-plane friction edge cases (pass criterion: |mu_hat - mu| <= 0.03)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mu_true", "theta_max"),
    [
        (0.15, 0.50),  # Low friction edge case
        (0.45, 0.70),  # Nominal friction
        (0.85, 1.05),  # High friction edge case (~40.4 deg critical angle)
    ],
)
def test_friction_recovery_low_and_high_regimes(mu_true: float, theta_max: float) -> None:
    for seed in (10, 20, 30):
        data = generate_inclined_plane_slip(
            friction=mu_true,
            theta_max_rad=theta_max,
            duration_s=4.0,
            theta_noise_std_rad=0.003,
            pos_noise_std_m=0.002,
            seed=seed,
        )
        est = estimate_inclined_plane_friction(data.t, data.theta_rad, data.x_ramp_m)
        assert abs(est.mu_static - mu_true) <= 0.03
        assert abs(est.mu_kinetic - mu_true) <= 0.03


def test_friction_recovery_high_pixel_noise_and_dropped_frames() -> None:
    """Stress-test friction recovery under 6 mm pixel noise + 35% random frame drops."""
    rng = np.random.default_rng(2026)
    for mu_true, theta_max in [(0.15, 0.50), (0.85, 1.05)]:
        clean = generate_inclined_plane_slip(
            friction=mu_true,
            theta_max_rad=theta_max,
            duration_s=4.0,
            theta_noise_std_rad=0.0,
            pos_noise_std_m=0.0,
            seed=1,
        )
        keep = np.sort(rng.choice(len(clean.t), size=int(0.65 * len(clean.t)), replace=False))
        t_sub = clean.t[keep]
        th_noisy = clean.theta_rad[keep] + rng.normal(0.0, 0.006, size=len(keep))
        x_noisy = clean.x_ramp_m[keep] + rng.normal(0.0, 0.006, size=len(keep))

        est = estimate_inclined_plane_friction(t_sub, th_noisy, x_noisy)
        assert abs(est.mu_static - mu_true) <= 0.03
        assert abs(est.mu_kinetic - mu_true) <= 0.03


# ---------------------------------------------------------------------------
# 2. Vertical bounce solref & apex recovery (pass criterion: apex error <= 5%, < 10s)
# ---------------------------------------------------------------------------


def _extract_clean_sim_apexes(
    solref: tuple[float, float], h0_m: float = 1.2, duration_s: float = 2.5
) -> tuple[float, ...]:
    """Run a noiseless MuJoCo rollout and return exact bounce apex coordinates z_apex."""
    clean = generate_vertical_drop(
        geom_type="sphere",
        h0_m=h0_m,
        solref=solref,
        duration_s=duration_s,
        pos_noise_std_m=0.0,
        seed=0,
    )
    prof = detect_bounce_apexes(clean.t, clean.z_m)
    return prof.apex_z_m


@pytest.mark.parametrize(
    ("true_solref", "label"),
    [
        ((0.004, 0.15), "high_bounce"),
        ((0.012, 0.25), "soft_medium_bounce"),
        ((0.004, 0.95), "near_dead_stop"),
    ],
)
def test_bounce_solref_oracle_and_verify_overlay(
    true_solref: tuple[float, float], label: str, tmp_path: Path
) -> None:
    """Recover (timeconst, dampratio) via MuJoCo oracle, emit MJCF, run overlay, check <= 5% apex error."""
    noisy = generate_vertical_drop(
        geom_type="sphere",
        h0_m=1.2,
        solref=true_solref,
        duration_s=2.5,
        pos_noise_std_m=0.002,
        seed=77,
    )

    t0 = time.perf_counter()
    est = estimate_vertical_restitution(noisy.t, noisy.z_m)
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 10.0, f"Oracle optimization took {elapsed_s:.2f}s (> 10s limit)"

    # Emit calibrated MJCF via mjcf_writer.py and run verify_overlay.py
    inertia = compute_primitive_inertia("sphere", (0.05,), mass_kg=0.2)
    spec = MJCFBodySpec(
        name=f"ball_{label}",
        geom_type="sphere",
        size=(0.05,),
        mass=inertia.mass_kg,
        diaginertia=inertia.diaginertia_kgm2,
        solref=est.solref,
        initial_pos=(0.0, 0.0, 1.2),
        timestep=1.0 / 12000.0,
    )
    xml_path = tmp_path / f"{label}.xml"
    plot_path = tmp_path / f"{label}_overlay.png"
    summary_path = tmp_path / f"{label}_summary.json"
    write_mjcf(spec, output_path=xml_path)

    overlay = verify_sim_vs_real(
        xml_path,
        noisy.t,
        noisy.z_m,
        output_plot=plot_path,
        output_summary=summary_path,
    )
    assert plot_path.exists() and plot_path.stat().st_size > 1000
    assert summary_path.exists()
    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_data["rmse_m"] == pytest.approx(overlay.rmse_m)

    # Compare every ground-truth bounce apex against the calibrated MJCF rollout apex
    true_apexes = _extract_clean_sim_apexes(true_solref)
    sim_prof = detect_bounce_apexes(overlay.t_sim, overlay.y_sim)
    n_cmp = min(len(true_apexes), len(sim_prof.apex_z_m))
    assert n_cmp >= 1
    for k in range(n_cmp):
        rel_err = abs(sim_prof.apex_z_m[k] - true_apexes[k]) / true_apexes[k]
        assert rel_err <= 0.05, (
            f"[{label}] Bounce {k + 1} apex error {rel_err * 100:.2f}% > 5% "
            f"(sim={sim_prof.apex_z_m[k]:.4f}m vs true={true_apexes[k]:.4f}m)"
        )


def test_bounce_recovery_high_noise_and_dropped_frames() -> None:
    """Recover bounce apexes within 5% under 6 mm pixel noise + 30% random dropped frames."""
    rng = np.random.default_rng(909)
    true_solref = (0.006, 0.18)
    clean = generate_vertical_drop(
        solref=true_solref, duration_s=2.5, pos_noise_std_m=0.0, seed=1
    )
    true_apexes = detect_bounce_apexes(clean.t, clean.z_m).apex_z_m

    keep = np.sort(rng.choice(len(clean.t), size=int(0.70 * len(clean.t)), replace=False))
    t_sub = clean.t[keep]
    z_noisy = clean.z_m[keep] + rng.normal(0.0, 0.006, size=len(keep))

    t0 = time.perf_counter()
    est = estimate_vertical_restitution(t_sub, z_noisy)
    assert (time.perf_counter() - t0) < 10.0

    cal_apexes = _extract_clean_sim_apexes(est.solref)
    n_cmp = min(len(true_apexes), len(cal_apexes))
    assert n_cmp >= 2
    for k in range(n_cmp):
        rel_err = abs(cal_apexes[k] - true_apexes[k]) / true_apexes[k]
        assert rel_err <= 0.05


# ---------------------------------------------------------------------------
# 3. Primitive shapes, point-mass clouds, balance tests, & physical validity
# ---------------------------------------------------------------------------


def test_primitive_point_mass_and_balance_inertia() -> None:
    # Sphere: I = 2/5 m r^2
    sph = compute_primitive_inertia("sphere", (0.10,), mass_kg=2.5)
    assert sph.diaginertia_kgm2 == pytest.approx((0.01, 0.01, 0.01))

    # Box from density: size=(0.1, 0.2, 0.3) -> V = 8 * 0.006 = 0.048 m^3, rho = 500 -> m = 24 kg
    box = compute_primitive_inertia("box", (0.1, 0.2, 0.3), density_kgm3=500.0)
    assert box.mass_kg == pytest.approx(24.0)
    assert box.diaginertia_kgm2[0] == pytest.approx((24.0 / 3.0) * (0.04 + 0.09))
    assert box.diaginertia_kgm2[1] == pytest.approx((24.0 / 3.0) * (0.01 + 0.09))
    assert box.diaginertia_kgm2[2] == pytest.approx((24.0 / 3.0) * (0.01 + 0.04))

    # Cylinder: r=0.1, h=0.3, m=6.0 -> I_xy = 6*(0.0025 + 0.03) = 0.195, I_z = 0.5*6*0.01 = 0.03
    cyl = compute_primitive_inertia("cylinder", (0.1, 0.3), mass_kg=6.0)
    assert cyl.diaginertia_kgm2 == pytest.approx((0.195, 0.195, 0.03))

    # 3D symmetric 6-point octahedral mass cloud of total mass 6 kg at distance a=0.2 from (1, -2, 0.5)
    com_true = np.array([1.0, -2.0, 0.5])
    a = 0.2
    offsets = np.array(
        [[a, 0, 0], [-a, 0, 0], [0, a, 0], [0, -a, 0], [0, 0, a], [0, 0, -a]],
        dtype=np.float64,
    )
    pm = compute_point_mass_inertia(np.ones(6), com_true + offsets)
    assert pm.mass_kg == pytest.approx(6.0)
    assert pm.com_m == pytest.approx(tuple(com_true))
    # About each axis, 4 masses are at distance a -> I = 4 * 1 * 0.04 = 0.16
    assert pm.diaginertia_kgm2 == pytest.approx((0.16, 0.16, 0.16))

    # 3-point static load-cell balance test
    supports = np.array([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.0, 0.3, 0.0]])
    forces = np.array([2.0, 1.0, 1.0]) * 9.81  # Total mass = 4.0 kg, CoM = (0.1, 0.075, 0.0)
    bal = estimate_from_balance_test(supports, forces, geom_type="box", size=(0.2, 0.15, 0.05))
    assert bal.mass_kg == pytest.approx(4.0)
    assert bal.com_m == pytest.approx((0.10, 0.075, 0.0))


def test_inertia_physical_validity_rejects_violations() -> None:
    # Negative or zero mass
    with pytest.raises(ValueError, match="mass_kg"):
        InertiaEstimate(mass_kg=-1.0, com_m=(0.0, 0.0, 0.0), diaginertia_kgm2=(0.1, 0.1, 0.1))

    # Triangle inequality violation: 0.1 + 0.1 < 0.25
    with pytest.raises(ValueError, match="triangle inequality"):
        validate_inertia_parameters(1.0, (0.0, 0.0, 0.0), (0.1, 0.1, 0.25))

    # Collinear point masses have zero moment about their line -> rejected
    collinear_pts = np.array([[-0.2, 0.0, 0.0], [0.2, 0.0, 0.0]])
    with pytest.raises(ValueError, match="strictly positive"):
        compute_point_mass_inertia(np.array([1.0, 1.0]), collinear_pts)

    # NaN in CoM
    with pytest.raises(ValueError, match="finite"):
        InertiaEstimate(mass_kg=1.0, com_m=(math.nan, 0.0, 0.0), diaginertia_kgm2=(0.1, 0.1, 0.1))
