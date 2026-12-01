"""Tests for multi-trajectory joint (solref, solimp) SysID and real-time online Bayesian filter."""

from __future__ import annotations

import time

import numpy as np
import pytest

from physics.joint_sysid import DropObservation, fit_joint_contact_model
from physics.online_filter import OnlineBouncePhysicsFilter
from physics.restitution import solref_to_restitution
from tests.synthetic_val import generate_vertical_drop


def test_joint_multi_height_contact_sysid() -> None:
    """Recover shared contact parameters simultaneously across 0.6 m and 1.4 m noisy drops."""
    true_solref = (0.006, 0.22)
    d_lo = generate_vertical_drop(h0_m=0.6, solref=true_solref, duration_s=1.8, pos_noise_std_m=0.0015, seed=11)
    d_hi = generate_vertical_drop(h0_m=1.4, solref=true_solref, duration_s=2.2, pos_noise_std_m=0.0015, seed=22)

    obs = [
        DropObservation("drop_0.6m", d_lo.t, d_lo.z_m),
        DropObservation("drop_1.4m", d_hi.t, d_hi.z_m),
    ]
    est = fit_joint_contact_model(obs, mass_kg=0.2, radius_m=0.05, optimize_solimp=True, seed=42)
    assert est.n_clips == 2
    assert est.mean_rmse_m < 0.025
    assert est.solref_dr_range[0] < true_solref[1] < est.solref_dr_range[1]


def test_online_bayesian_physics_filter_speed_and_convergence() -> None:
    """Verify < 1 ms/frame real-time latency and sharp posterior convergence from blind prior."""
    true_solref = (0.004, 0.20)
    true_e = solref_to_restitution(true_solref)
    drop = generate_vertical_drop(h0_m=1.2, solref=true_solref, duration_s=2.0, pos_noise_std_m=0.002, seed=77)

    pf = OnlineBouncePhysicsFilter(
        n_particles=512,
        e_prior_range=(0.05, 0.95),
        floor_z_m=0.05,
        obs_noise_std_m=0.003,
        seed=42,
    )
    init_post = pf.posterior(0.0)
    assert init_post.e_std > 0.20  # Wide uninformative prior

    t0 = time.perf_counter()
    post = init_post
    for ti, zi in zip(drop.t, drop.z_m, strict=True):
        post = pf.update(float(ti), float(zi))
    per_frame_ms = (time.perf_counter() - t0) * 1e3 / len(drop.t)

    assert per_frame_ms < 1.0  # Real-time > 1 kHz budget
    assert post.n_impacts_observed >= 2
    assert post.e_std < 0.04
    assert post.e_mean == pytest.approx(true_e, abs=0.035)
