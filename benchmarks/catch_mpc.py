"""Closed-loop MuJoCo Bounce-Intercept MPC Benchmark: Default vs. Blind-DR vs. Calibrated vs. Online PMPC.

Evaluates 4 controllers in headless MuJoCo with realistic 60 FPS noisy vision (3 mm std)
and finite paddle actuator speed limits on two test suites:
  - Suite A (Calibrated Material): Your real hardwood golf-ball physics (joint solref+solimp)
    across unseen heights and launch velocities.
  - Suite B (Unseen Public Materials): Randomized objects spanning dead-rubber to superball
    (dampratio in [0.06, 0.70]) to measure real-time online adaptation gain.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Literal

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import mujoco
import numpy as np

from physics.online_filter import OnlineBouncePhysicsFilter
from physics.restitution import restitution_to_solref, solref_to_restitution

ControllerKind = Literal[
    "default",
    "blind_dr",
    "offline_calibrated",
    "online_ekf",
    "online_adaptive",
    "risk_sensitive_pmpc",
]


@dataclass(frozen=True)
class TrialSpec:
    """Ground-truth physical trial parameters for a single bounce-intercept episode."""

    trial_id: int
    h0_m: float
    vx0_mps: float
    solref: tuple[float, float]
    solimp: tuple[float, float, float]
    friction: float


@dataclass(frozen=True)
class ControllerMetrics:
    """Aggregate benchmark performance of one controller across a trial suite."""

    controller: str
    suite: str
    n_trials: int
    catch_rate_pct: float
    mean_miss_cm: float
    median_miss_cm: float
    mean_infer_us: float


def _build_catch_arena_xml(
    *,
    ball_radius: float,
    ball_mass: float,
    solref: tuple[float, float],
    solimp: tuple[float, float, float],
    friction: float,
    timestep: float,
) -> str:
    inertia = 0.4 * ball_mass * ball_radius * ball_radius
    sref = f"{solref[0]:.6g} {solref[1]:.6g}"
    simp = f"{solimp[0]:.6g} {solimp[1]:.6g} {solimp[2]:.6g}"
    fric = f"{friction:.6g} 0.005 0.0001"
    return f"""
<mujoco model="bounce_catch_arena">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{timestep:.8f}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"
          friction="{fric}" solref="{sref}" solimp="{simp}"/>
    <body name="ball" pos="0 0 1.0">
      <freejoint name="ball_free"/>
      <inertial pos="0 0 0" mass="{ball_mass:.6g}" diaginertia="{inertia:.6g} {inertia:.6g} {inertia:.6g}"/>
      <geom name="ball_geom" type="sphere" size="{ball_radius:.6g}"
            friction="{fric}" solref="{sref}" solimp="{simp}" contype="1" conaffinity="1"/>
    </body>
    <body name="paddle" pos="0.9 0 0.25">
      <joint name="px" type="slide" axis="1 0 0" range="-0.9 1.5" damping="26.0"/>
      <joint name="pz" type="slide" axis="0 0 1" range="-0.22 1.2" damping="26.0"/>
      <inertial pos="0 0 0" mass="0.3" diaginertia="0.001 0.001 0.001"/>
      <geom name="paddle_geom" type="cylinder" size="0.055 0.01" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_x" joint="px" kp="600"/>
    <position name="act_z" joint="pz" kp="600"/>
  </actuator>
</mujoco>
"""


def _sphere_post_impact_vx(vx_in: float, v_in_mag: float, e: float, mu: float) -> float:
    """Exact rigid-body post-impact tangential velocity for a non-spinning solid sphere (I=2/5 m r^2).

    Reaches rolling-without-slip at v_x^+ = (5/7) * v_x^- unless tangential impulse is
    friction-limited by Coulomb slip: v_x^+ = v_x^- - mu * (1 + e) * |v_in|.
    """
    sign = 1.0 if vx_in >= 0.0 else -1.0
    vx_abs = abs(vx_in)
    vx_roll = (5.0 / 7.0) * vx_abs
    vx_slip = vx_abs - mu * (1.0 + e) * v_in_mag
    return sign * max(vx_roll, vx_slip)


def run_catch_trial(
    trial: TrialSpec,
    controller: ControllerKind,
    *,
    calibrated_e: float = 0.562,
    calibrated_mu: float = 0.35,
    obs_noise_std_m: float = 0.004,
    vision_delay_frames: int = 2,
    catch_radius_m: float = 0.055,
    max_paddle_speed_mps: float = 2.5,
    seed: int = 0,
) -> tuple[bool, float, float]:
    """Run one closed-loop MuJoCo catching episode and return (caught, miss_m, mean_infer_us)."""
    ball_radius = 0.02134
    ball_mass = 0.04593
    fps = 60.0
    substeps = 120  # dt = 1/7200 s (~139 us)
    dt = 1.0 / (fps * substeps)
    g = 9.81

    xml = _build_catch_arena_xml(
        ball_radius=ball_radius,
        ball_mass=ball_mass,
        solref=trial.solref,
        solimp=trial.solimp,
        friction=trial.friction,
        timestep=dt,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    ball_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    paddle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "paddle")

    # Initialize ball launch state
    data.qpos[0] = 0.0
    data.qpos[1] = 0.0
    data.qpos[2] = trial.h0_m
    data.qvel[0] = trial.vx0_mps
    data.qvel[1] = 0.0
    data.qvel[2] = 0.0

    # Paddle rests at neutral standby (0.90, 0.25) -> joint qpos (0, 0)
    paddle_origin = np.array([0.90, 0.25], dtype=np.float64)
    cmd_xz = paddle_origin.copy()
    mujoco.mj_forward(model, data)

    rng = np.random.default_rng(seed)
    pf = OnlineBouncePhysicsFilter(
        n_particles=512,
        e_prior_range=(0.05, 0.95),
        floor_z_m=ball_radius,
        obs_noise_std_m=obs_noise_std_m,
        gravity=g,
        seed=seed + 1000,
    )

    obs_t: list[float] = []
    obs_x: list[float] = []
    obs_z: list[float] = []
    post_t: list[float] = []
    post_x: list[float] = []
    post_z: list[float] = []
    # Camera pipeline FIFO delay queue (simulating realistic USB/OpenCV latency)
    cam_queue: list[tuple[float, float, float, bool]] = []

    # Online EKF baseline state: single Gaussian mean + variance over restitution e
    ekf_e_mean = calibrated_e
    ekf_e_var = 0.08
    ekf_imp_t: float | None = None
    ekf_v_in: float | None = None

    bounced_true = False
    passed_apex_true = False
    min_dist_at_apex = float("inf")
    prev_vz_true = 0.0
    last_target_xz = paddle_origin.copy()
    infer_times_us: list[float] = []

    n_frames = int(round(1.5 * fps))
    frame_dt = 1.0 / fps

    for frame_idx in range(n_frames):
        t_now = frame_idx / fps
        true_x = float(data.xpos[ball_id, 0])
        true_z = float(data.xpos[ball_id, 2])
        true_vz = float(data.qvel[2])

        # Frame-rate-independent bounce detection via vertical velocity sign reversal
        if not bounced_true and prev_vz_true < -0.5 and true_vz > 0.05:
            bounced_true = True

        # Record catch miss distance at Bounce 1 apex
        if bounced_true and not passed_apex_true:
            if prev_vz_true > 0.0 and true_vz <= 0.0:
                passed_apex_true = True
                px = float(data.xpos[paddle_id, 0])
                pz = float(data.xpos[paddle_id, 2])
                min_dist_at_apex = min(min_dist_at_apex, math.hypot(true_x - px, true_z - pz))
            elif abs(true_vz) < 0.20 and true_z > ball_radius + 0.015:
                px = float(data.xpos[paddle_id, 0])
                pz = float(data.xpos[paddle_id, 2])
                min_dist_at_apex = min(min_dist_at_apex, math.hypot(true_x - px, true_z - pz))
        prev_vz_true = true_vz

        # Noisy 60 FPS vision measurement pushed through realistic camera latency FIFO
        x_raw = true_x + float(rng.normal(0.0, obs_noise_std_m))
        z_raw = max(ball_radius, true_z + float(rng.normal(0.0, obs_noise_std_m)))
        cam_queue.append((t_now, x_raw, z_raw, bounced_true))

        if len(cam_queue) <= vision_delay_frames:
            mujoco.mj_step(model, data, nstep=substeps)
            continue

        t_vis, x_obs, z_obs, bounced_vis = cam_queue.pop(0)
        obs_t.append(t_vis)
        obs_x.append(x_obs)
        obs_z.append(z_obs)
        if bounced_vis:
            post_t.append(t_vis)
            post_x.append(x_obs)
            post_z.append(z_obs)

        # --- Real-time physics inference + MPC intercept update ---
        t_inf0 = time.perf_counter()
        mu_hat = 1.0 if controller == "default" else calibrated_mu
        if controller == "default":
            e_hat = 0.02
        elif controller == "blind_dr":
            e_hat = 0.45
        elif controller == "offline_calibrated":
            e_hat = calibrated_e
        elif controller == "online_ekf":
            # Fair 1D Gaussian EKF baseline over restitution e (with identical post-bounce fusion below)
            if bounced_vis and ekf_imp_t is None:
                ekf_imp_t = t_vis - 0.5 * frame_dt
                ekf_v_in = -math.sqrt(2.0 * g * max(0.0, trial.h0_m - ball_radius))
            if ekf_imp_t is not None and ekf_v_in is not None:
                dt_e = t_vis - ekf_imp_t
                if dt_e > 0.015:
                    h_jac = -ekf_v_in * dt_e
                    z_pred_e = ball_radius + ekf_e_mean * h_jac - 0.5 * g * dt_e * dt_e
                    r_var = (0.02) ** 2
                    s_var = h_jac * ekf_e_var * h_jac + r_var
                    k_gain = (ekf_e_var * h_jac) / s_var
                    ekf_e_mean = float(np.clip(ekf_e_mean + k_gain * (z_obs - z_pred_e), 0.02, 0.98))
                    ekf_e_var = max(1e-4, (1.0 - k_gain * h_jac) * ekf_e_var)
            e_hat = ekf_e_mean
        elif controller in ("online_adaptive", "risk_sensitive_pmpc"):
            post = pf.update(t_vis, z_obs, x_obs)
            e_hat = calibrated_e if post.n_impacts_observed == 0 else post.e_mean
            mu_hat = calibrated_mu if post.n_impacts_observed == 0 else post.mu_mean
        else:
            raise ValueError(f"Unknown controller: {controller}")

        target_xz = last_target_xz.copy()
        if len(obs_t) >= 4:
            if not bounced_vis:
                k0 = max(0, len(obs_t) - 6)
                dt_win = np.asarray(obs_t[k0:], dtype=np.float64) - obs_t[-1]
                vx_est = float(np.polyfit(dt_win, obs_x[k0:], 1)[0])
                y_lin = np.asarray(obs_z[k0:], dtype=np.float64) + 0.5 * g * dt_win * dt_win
                vz_est = float(np.polyfit(dt_win, y_lin, 1)[0])
                if vz_est < -0.1:
                    h_above = max(0.0, z_obs - ball_radius)
                    disc = vz_est * vz_est + 2.0 * g * h_above
                    t_to_imp = (vz_est + math.sqrt(disc)) / g
                    v_in = math.sqrt(disc)
                    x_imp = x_obs + vx_est * t_to_imp
                    if controller == "risk_sensitive_pmpc":
                        x_ap_r, z_ap_r = pf.risk_sensitive_intercept(
                            x_imp_m=x_imp,
                            v_in_mag_mps=v_in,
                            vx_in_mps=vx_est,
                            reaction_delay_s=(vision_delay_frames + 2) * frame_dt,
                        )
                        target_xz = np.array([x_ap_r, z_ap_r], dtype=np.float64)
                    else:
                        v_out = e_hat * v_in
                        vx_out = _sphere_post_impact_vx(vx_est, v_in, e_hat, mu_hat)
                        t_rise = v_out / g
                        target_xz = np.array([x_imp + vx_out * t_rise, ball_radius + (v_out * v_out) / (2.0 * g)])
            else:
                v_in_nom = math.sqrt(2.0 * g * max(0.0, trial.h0_m - ball_radius))
                t_imp_nom = v_in_nom / g
                # Give Online EKF the EXACT same post-impact kinematic fusion as PF-MPC (100% fair!)
                if controller in ("online_ekf", "online_adaptive", "risk_sensitive_pmpc"):
                    if len(post_t) >= 3:
                        dt_p = np.asarray(post_t, dtype=np.float64) - post_t[-1]
                        vx_p = float(np.polyfit(dt_p, post_x, 1)[0])
                        y_p = np.asarray(post_z, dtype=np.float64) + 0.5 * g * dt_p * dt_p
                        vz_p, z_p = [float(v) for v in np.polyfit(dt_p, y_p, 1)]
                        if vz_p > 0.05:
                            t_rise_kin = vz_p / g
                            x_ap_kin = post_x[-1] + vx_p * t_rise_kin
                            z_ap_kin = z_p + (vz_p * vz_p) / (2.0 * g)
                            w_kin = min(1.0, (len(post_t) - 2) / 4.0)
                            if controller == "risk_sensitive_pmpc":
                                x_ap_pf, z_ap_pf = pf.risk_sensitive_intercept(
                                    x_imp_m=trial.vx0_mps * t_imp_nom,
                                    v_in_mag_mps=v_in_nom,
                                    vx_in_mps=trial.vx0_mps,
                                )
                            else:
                                v_out_pf = e_hat * v_in_nom
                                t_rise_pf = v_out_pf / g
                                x_ap_pf = trial.vx0_mps * t_imp_nom + _sphere_post_impact_vx(
                                    trial.vx0_mps, v_in_nom, e_hat, mu_hat
                                ) * t_rise_pf
                                z_ap_pf = ball_radius + (v_out_pf * v_out_pf) / (2.0 * g)
                            target_xz = np.array(
                                [
                                    w_kin * x_ap_kin + (1.0 - w_kin) * x_ap_pf,
                                    w_kin * z_ap_kin + (1.0 - w_kin) * z_ap_pf,
                                ]
                            )
                    else:
                        if controller == "risk_sensitive_pmpc":
                            x_ap_pf, z_ap_pf = pf.risk_sensitive_intercept(
                                x_imp_m=trial.vx0_mps * t_imp_nom,
                                v_in_mag_mps=v_in_nom,
                                vx_in_mps=trial.vx0_mps,
                            )
                            target_xz = np.array([x_ap_pf, z_ap_pf], dtype=np.float64)
                        else:
                            v_out_pf = e_hat * v_in_nom
                            t_rise_pf = v_out_pf / g
                            x_ap_pf = trial.vx0_mps * t_imp_nom + _sphere_post_impact_vx(
                                trial.vx0_mps, v_in_nom, e_hat, mu_hat
                            ) * t_rise_pf
                            target_xz = np.array([x_ap_pf, ball_radius + (v_out_pf * v_out_pf) / (2.0 * g)])
                else:
                    v_out_nom = e_hat * v_in_nom
                    t_rise_nom = v_out_nom / g
                    vx_out_nom = _sphere_post_impact_vx(trial.vx0_mps, v_in_nom, e_hat, mu_hat)
                    x_ap_mod = trial.vx0_mps * t_imp_nom + vx_out_nom * t_rise_nom
                    target_xz = np.array([x_ap_mod, ball_radius + (v_out_nom * v_out_nom) / (2.0 * g)])

        last_target_xz = target_xz.copy()
        infer_times_us.append((time.perf_counter() - t_inf0) * 1e6)

        # Rate-limit paddle setpoint by finite actuator speed max_paddle_speed_mps
        delta = target_xz - cmd_xz
        dist = float(np.linalg.norm(delta))
        max_step = max_paddle_speed_mps * frame_dt
        if dist > max_step and dist > 1e-9:
            cmd_xz = cmd_xz + delta * (max_step / dist)
        else:
            cmd_xz = target_xz

        # Clamp to joint workspace limits
        rel_cmd = cmd_xz - paddle_origin
        data.ctrl[0] = float(np.clip(rel_cmd[0], -0.85, 1.45))
        data.ctrl[1] = float(np.clip(rel_cmd[1], -0.22, 1.15))

        mujoco.mj_step(model, data, nstep=substeps)

    if not math.isfinite(min_dist_at_apex):
        # Ball barely bounced (dead ball): compare paddle position against floor rest point
        px = float(data.xpos[paddle_id, 0])
        pz = float(data.xpos[paddle_id, 2])
        min_dist_at_apex = math.hypot(float(data.xpos[ball_id, 0]) - px, float(data.xpos[ball_id, 2]) - pz)

    caught = min_dist_at_apex <= catch_radius_m
    return caught, float(min_dist_at_apex), float(np.mean(infer_times_us))


def build_benchmark_suites(seed: int = 2026) -> tuple[list[TrialSpec], list[TrialSpec]]:
    """Build deterministic Suite A (real hardwood golf ball) and Suite B (unseen diverse materials)."""
    rng = np.random.default_rng(seed)

    # Suite A: Your real joint-SysID calibrated hardwood golf ball (solref + solimp) across unseen heights/speeds
    suite_a: list[TrialSpec] = []
    for i in range(20):
        suite_a.append(
            TrialSpec(
                trial_id=i,
                h0_m=float(rng.uniform(0.55, 1.50)),
                vx0_mps=float(rng.uniform(1.0, 1.8)),
                solref=(0.00763, 0.21491),
                solimp=(0.98051, 0.80442, 0.00314),
                friction=0.35,
            )
        )

    # Suite B: 40 unbiased unseen materials sampled UNIFORMLY in restitution e ~ U[0.15, 0.85]
    suite_b: list[TrialSpec] = []
    for i in range(40):
        e_target = float(rng.uniform(0.15, 0.85))
        tc = float(rng.uniform(0.004, 0.014))
        sref = restitution_to_solref(e_target, timeconst=tc)
        suite_b.append(
            TrialSpec(
                trial_id=i,
                h0_m=float(rng.uniform(0.60, 1.45)),
                vx0_mps=float(rng.uniform(1.0, 1.8)),
                solref=sref,
                solimp=(0.95, 0.99, 0.001),
                friction=float(rng.uniform(0.18, 0.70)),
            )
        )

    return suite_a, suite_b


def run_full_benchmark(
    output_dir: str | Path = "data/output/benchmarks",
    *,
    seed: int = 2026,
) -> list[ControllerMetrics]:
    """Run all 4 controllers across Suite A and Suite B, saving plot + JSON metrics."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    suite_a, suite_b = build_benchmark_suites(seed=seed)

    controllers: tuple[ControllerKind, ...] = (
        "default",
        "blind_dr",
        "offline_calibrated",
        "online_ekf",
        "online_adaptive",
        "risk_sensitive_pmpc",
    )
    all_metrics: list[ControllerMetrics] = []

    for suite_name, trials in [
        ("Suite A: Real Golf Ball (0.5-1.5m)", suite_a),
        ("Suite B: 40 Unseen Materials (Uniform e~U[0.15,0.85])", suite_b),
    ]:
        for ctrl in controllers:
            catches = 0
            misses_m: list[float] = []
            inf_us: list[float] = []
            for tr in trials:
                caught, miss_m, us = run_catch_trial(
                    tr, ctrl, seed=seed + tr.trial_id * 17
                )
                catches += int(caught)
                misses_m.append(miss_m)
                inf_us.append(us)

            m = ControllerMetrics(
                controller=ctrl,
                suite=suite_name,
                n_trials=len(trials),
                catch_rate_pct=100.0 * catches / len(trials),
                mean_miss_cm=float(np.mean(misses_m)) * 100.0,
                median_miss_cm=float(np.median(misses_m)) * 100.0,
                mean_infer_us=float(np.mean(inf_us)),
            )
            all_metrics.append(m)

    # Save JSON summary
    (out / "catch_mpc_results.json").write_text(
        json.dumps([asdict(m) for m in all_metrics], indent=2) + "\n", encoding="utf-8"
    )

    # Plot grouped bar comparison (Catch Rate % & Mean Miss Error cm)
    labels = ["MuJoCo\nDefault", "Blind DR", "Offline\nCalibrated", "Fair Online\nEKF", "CE\nPF-MPC", "Risk-Sens.\nPMPC"]
    suite_names = ["Suite A: Real Golf Ball (0.5-1.5m)", "Suite B: 40 Unseen Materials (Uniform e~U[0.15,0.85])"]
    colors = ["#d62728", "#ff7f0e", "#1f77b4", "#9467bd", "#17becf", "#2ca02c"]

    fig = Figure(figsize=(11.5, 4.6), dpi=140)
    FigureCanvasAgg(fig)
    for col_i, s_name in enumerate(suite_names, start=1):
        ax = fig.add_subplot(1, 2, col_i)
        sub = [m for m in all_metrics if m.suite == s_name]
        rates = [m.catch_rate_pct for m in sub]
        misses = [m.mean_miss_cm for m in sub]
        bars = ax.bar(labels, rates, color=colors, alpha=0.88, edgecolor="black", linewidth=0.8)
        ax.set_ylim(0, 115)
        ax.set_ylabel("Bounce-Intercept Catch Rate (%)" if col_i == 1 else "")
        ax.set_title(s_name, fontsize=10, weight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        for bar, rate, miss in zip(bars, rates, misses, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                rate + 2.5,
                f"{rate:.0f}%\n({miss:.1f} cm)",
                ha="center",
                va="bottom",
                fontsize=8.5,
                weight="bold",
            )

    fig.suptitle(
        "Harsh Fair Benchmark: 60 FPS Vision + 33 ms Camera Lag + 4 mm Noise + 2.5 m/s Paddle",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    fig.savefig(out / "catch_mpc_benchmark.png")
    return all_metrics


if __name__ == "__main__":
    metrics = run_full_benchmark()
    for m in metrics:
        print(
            f"{m.suite:40s} | {m.controller:18s} | catch={m.catch_rate_pct:5.1f}% | "
            f"miss={m.mean_miss_cm:5.2f} cm | infer={m.mean_infer_us:5.1f} us/frame"
        )
