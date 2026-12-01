"""Adversarial stress-test suite for OnlineBouncePhysicsFilter & Risk-Sensitive PMPC.

Evaluates 6 progressively harsher real-world corruption regimes across 40 uniform unseen
materials (e ~ U[0.15, 0.85]) each:
  1. Baseline Harsh (33 ms camera lag, 4 mm noise, 2.5 m/s paddle)
  2. + 20% random dropped/occluded frames
  3. + 5% giant 10-20 cm glare/reflection outlier teleports
  4. + Light air-dragged balls (2.7-12 g in real air density=1.225 kg/m^3)
  5. + Extreme 50 ms (3-frame) camera lag + slower 2.0 m/s paddle
  6. Everything combined (Nightmare stress test)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from benchmarks.catch_mpc import _sphere_post_impact_vx
from export.mjcf_writer import MJCFBodySpec, write_mjcf
from physics.online_filter import OnlineBouncePhysicsFilter
from physics.restitution import restitution_to_solref


@dataclass(frozen=True)
class StressScenarioResult:
    """Measured head-to-head CE vs. Risk-Sensitive PMPC metrics under one adversarial regime."""

    scenario: str
    n_trials: int
    ce_catch_rate: float
    ce_mean_miss_cm: float
    pmpc_catch_rate: float
    pmpc_mean_miss_cm: float
    pmpc_mean_infer_us: float
    outliers_rejected: int


def run_stress_scenario(
    scenario: str,
    *,
    drop_prob: float = 0.0,
    outlier_prob: float = 0.0,
    light_drag: bool = False,
    lag_frames: int = 2,
    max_speed_mps: float = 2.5,
    n_trials: int = 40,
    seed: int = 2026,
) -> StressScenarioResult:
    """Run ``n_trials`` head-to-head unseen-material catching rollouts under adversarial corruption."""
    rng = np.random.default_rng(seed)
    g = 9.81
    fps = 60.0
    dt_f = 1.0 / fps
    catches_ce = 0
    catches_pmpc = 0
    miss_ce: list[float] = []
    miss_pmpc: list[float] = []
    t_pmpc_us: list[float] = []
    outliers_rejected = 0

    for i in range(n_trials):
        e_t = float(rng.uniform(0.15, 0.85))
        tc = float(rng.uniform(0.004, 0.014))
        sr = restitution_to_solref(e_t, tc)
        mu_t = float(rng.uniform(0.18, 0.70))
        h0 = float(rng.uniform(0.60, 1.45))
        vx0 = float(rng.uniform(1.0, 1.8))
        mass = float(rng.uniform(0.0027, 0.012)) if light_drag else 0.04593
        r = 0.020 if light_drag else 0.02134
        dens = 1.225 if light_drag else 0.0
        inertia = 0.4 * mass * r * r

        spec = MJCFBodySpec(
            name="stress_ball",
            geom_type="sphere",
            size=(r,),
            mass=mass,
            diaginertia=(inertia, inertia, inertia),
            friction=(mu_t, 0.005, 0.0001),
            solref=sr,
            density=dens,
            initial_pos=(0.0, 0.0, h0),
            timestep=1.0 / 6000.0,
        )
        mod = mujoco.MjModel.from_xml_string(write_mjcf(spec, include_ground=True))
        dat = mujoco.MjData(mod)
        dat.qvel[0] = vx0
        mujoco.mj_forward(mod, dat)

        t_true: list[float] = []
        x_true: list[float] = []
        z_true: list[float] = []
        bounced_idx: int | None = None
        apex_idx: int | None = None
        prev_vz = 0.0
        for f in range(95):
            t_true.append(f * dt_f)
            x_true.append(float(dat.xpos[1, 0]))
            z_true.append(float(dat.xpos[1, 2]))
            if bounced_idx is None and f > 2 and prev_vz < -0.5 and float(dat.qvel[2]) > 0.05:
                bounced_idx = f
            if bounced_idx is not None and apex_idx is None and f > bounced_idx and float(dat.qvel[2]) <= 0.0:
                apex_idx = f
                break
            prev_vz = float(dat.qvel[2])
            mujoco.mj_step(mod, dat, nstep=100)
        if apex_idx is None:
            continue

        obs_stream: list[tuple[float, float, float] | None] = []
        for f in range(len(t_true)):
            if float(rng.random()) < drop_prob:
                obs_stream.append(None)
            else:
                xo = x_true[f] + float(rng.normal(0.0, 0.004))
                zo = max(r, z_true[f] + float(rng.normal(0.0, 0.004)))
                if float(rng.random()) < outlier_prob:
                    xo += float(rng.choice([-1.0, 1.0]) * rng.uniform(0.10, 0.20))
                    zo = max(r, zo + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.10, 0.20)))
                obs_stream.append((t_true[f], xo, zo))

        for mode in ("ce", "pmpc"):
            pf = OnlineBouncePhysicsFilter(floor_z_m=r, obs_noise_std_m=0.004, seed=100 + i)
            paddle = np.array([0.85, 0.30], dtype=np.float64)
            target = paddle.copy()
            obs_t: list[float] = []
            obs_x: list[float] = []
            obs_z: list[float] = []
            post_t: list[float] = []
            post_x: list[float] = []
            post_z: list[float] = []
            bounced_obs = False

            for f in range(len(t_true)):
                vis_f = f - lag_frames
                if vis_f >= 0 and obs_stream[vis_f] is not None:
                    t_v, xo, zo = obs_stream[vis_f]  # type: ignore[misc]
                    t0_u = time.perf_counter()
                    n_rej_before = pf.n_outliers_rejected
                    post = pf.update(t_v, zo, xo)
                    if pf.n_outliers_rejected == n_rej_before:
                        obs_t.append(t_v)
                        obs_x.append(xo)
                        obs_z.append(zo)
                        if bounced_idx is not None and vis_f >= bounced_idx:
                            bounced_obs = True
                            post_t.append(t_v)
                            post_x.append(xo)
                            post_z.append(zo)
                    if len(obs_t) >= 4:
                        if not bounced_obs:
                            k0 = max(0, len(obs_t) - 6)
                            dt_w = np.asarray(obs_t[k0:], dtype=np.float64) - obs_t[-1]
                            if float(np.ptp(dt_w)) > 1e-4:
                                vx_e = float(np.polyfit(dt_w, obs_x[k0:], 1)[0])
                                y_l = np.asarray(obs_z[k0:], dtype=np.float64) + 0.5 * g * dt_w * dt_w
                                vz_e = float(np.polyfit(dt_w, y_l, 1)[0])
                                if vz_e < -0.1:
                                    disc = vz_e * vz_e + 2.0 * g * max(0.0, obs_z[-1] - r)
                                    t_imp = (vz_e + math.sqrt(disc)) / g
                                    v_in = math.sqrt(disc)
                                    x_imp = obs_x[-1] + vx_e * t_imp
                                    if mode == "pmpc":
                                        xr, zr = pf.risk_sensitive_intercept(
                                            x_imp_m=x_imp,
                                            v_in_mag_mps=v_in,
                                            vx_in_mps=vx_e,
                                            reaction_delay_s=(lag_frames + 2) * dt_f,
                                        )
                                        target = np.array([xr, zr], dtype=np.float64)
                                    else:
                                        e_h = 0.50 if post.n_impacts_observed == 0 else post.e_mean
                                        mu_h = 0.35 if post.n_impacts_observed == 0 else post.mu_mean
                                        vo = e_h * v_in
                                        vxo = _sphere_post_impact_vx(vx_e, v_in, e_h, mu_h)
                                        target = np.array(
                                            [x_imp + vxo * (vo / g), r + (vo * vo) / (2.0 * g)],
                                            dtype=np.float64,
                                        )
                        elif len(post_t) >= 3:
                            dt_p = np.asarray(post_t, dtype=np.float64) - post_t[-1]
                            if float(np.ptp(dt_p)) > 1e-4:
                                vxp = float(np.polyfit(dt_p, post_x, 1)[0])
                                yp = np.asarray(post_z, dtype=np.float64) + 0.5 * g * dt_p * dt_p
                                vzp, zp = [float(v) for v in np.polyfit(dt_p, yp, 1)]
                                if vzp > 0.05:
                                    tr = vzp / g
                                    target = np.array(
                                        [post_x[-1] + vxp * tr, max(r, zp + (vzp * vzp) / (2.0 * g))],
                                        dtype=np.float64,
                                    )
                    if mode == "pmpc":
                        t_pmpc_us.append((time.perf_counter() - t0_u) * 1e6)

                diff = target - paddle
                dist = float(np.linalg.norm(diff))
                if dist > 1e-9:
                    paddle += diff * min(1.0, (max_speed_mps * dt_f) / dist)

            err_m = float(math.hypot(paddle[0] - x_true[apex_idx], paddle[1] - z_true[apex_idx]))
            if mode == "ce":
                miss_ce.append(err_m * 100.0)
                catches_ce += int(err_m <= 0.055)
            else:
                miss_pmpc.append(err_m * 100.0)
                catches_pmpc += int(err_m <= 0.055)
                outliers_rejected += pf.n_outliers_rejected

    n_ok = max(1, len(miss_ce))
    return StressScenarioResult(
        scenario=scenario,
        n_trials=len(miss_ce),
        ce_catch_rate=catches_ce / n_ok,
        ce_mean_miss_cm=float(np.mean(miss_ce)),
        pmpc_catch_rate=catches_pmpc / n_ok,
        pmpc_mean_miss_cm=float(np.mean(miss_pmpc)),
        pmpc_mean_infer_us=float(np.mean(t_pmpc_us)) if t_pmpc_us else 0.0,
        outliers_rejected=outliers_rejected,
    )


def run_all_stress_tests(
    output_dir: str | Path = "data/output/benchmarks",
) -> list[StressScenarioResult]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = [
        ("1. Baseline Harsh (33ms, 4mm)", {}),
        ("2. + 20% Random Dropped Frames", {"drop_prob": 0.20}),
        ("3. + 5% Giant 15cm Glare Outliers", {"outlier_prob": 0.05}),
        ("4. + Light Air-Dragged Balls", {"light_drag": True}),
        ("5. + 50ms Lag + 2.0m/s Paddle", {"lag_frames": 3, "max_speed_mps": 2.0}),
        (
            "6. Everything Combined (Nightmare)",
            {
                "drop_prob": 0.15,
                "outlier_prob": 0.05,
                "light_drag": True,
                "lag_frames": 3,
                "max_speed_mps": 2.0,
            },
        ),
    ]
    results: list[StressScenarioResult] = []
    for name, kw in specs:
        res = run_stress_scenario(name, **kw)  # type: ignore[arg-type]
        results.append(res)
        print(
            f"{res.scenario:36s} | CE: {res.ce_catch_rate*100:5.1f}% ({res.ce_mean_miss_cm:4.2f} cm) "
            f"| PMPC: {res.pmpc_catch_rate*100:5.1f}% ({res.pmpc_mean_miss_cm:4.2f} cm, "
            f"{res.pmpc_mean_infer_us:5.1f} us, rej={res.outliers_rejected})"
        )
    (out / "adversarial_mpc_stress.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2) + "\n", encoding="utf-8"
    )
    return results


if __name__ == "__main__":
    run_all_stress_tests()
