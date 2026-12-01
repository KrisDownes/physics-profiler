"""Head-to-head Contact SysID Benchmark: physics-profiler vs. Published & Official Baselines.

Compares 5 contact identification methods on identical MuJoCo rollouts and real 3-height
golf-ball videos (0.5 m, 1.0 m, 1.5 m) + synthetic ground truth:
  1. MuJoCo Default:              solref=(0.02, 1.0), solimp=(0.9, 0.95, 0.001)
  2. Textbook Bilateral Formula:  zeta = -ln(e) / sqrt(pi^2 + ln^2(e)), fixed solimp
  3. Gauss-Newton / TRF (mujoco.sysid algorithm): finite-diff least_squares from default
  4. Black-Box Global Evolutionary (DE / CMA-ES style): differential_evolution (~80 evals)
  5. Ours (physics-profiler):     Exact unilateral warm-start + joint (solref, solimp) oracle
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
import time

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import mujoco
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import differential_evolution, least_squares
from scipy.signal import find_peaks

from export.mjcf_writer import MJCFBodySpec, write_mjcf
from physics.joint_sysid import DropObservation, fit_joint_contact_model
from physics.restitution import detect_bounce_apexes, estimate_vertical_restitution
from tests.synthetic_val import generate_vertical_drop
from tracker.motion_track import track_frames


def _bilateral_dampratio(e: float) -> float:
    """Standard textbook bilateral spring-damper formula (ignoring unilateral separation)."""
    e_c = max(1e-5, min(1.0 - 1e-5, float(e)))
    ln_e = math.log(e_c)
    return float(-ln_e / math.sqrt(math.pi * math.pi + ln_e * ln_e))


def _eval_model_rmse(
    obs_list: list[DropObservation],
    solref: tuple[float, float],
    solimp: tuple[float, float, float],
    *,
    mass_kg: float,
    radius_m: float,
) -> tuple[float, dict[str, float]]:
    dt_sim = 1.0 / 12000.0
    inertia = 0.4 * mass_kg * radius_m * radius_m
    spec = MJCFBodySpec(
        name="bench_body",
        geom_type="sphere",
        size=(radius_m,),
        mass=mass_kg,
        diaginertia=(inertia, inertia, inertia),
        solref=solref,
        solimp=solimp,
        initial_pos=(0.0, 0.0, 1.0),
        timestep=dt_sim,
    )
    model = mujoco.MjModel.from_xml_string(write_mjcf(spec, include_ground=True))
    data = mujoco.MjData(model)

    rmses: dict[str, float] = {}
    for obs in obs_list:
        prof = detect_bounce_apexes(obs.t, obs.z_m)
        h0 = float(obs.h0_override) if obs.h0_override is not None else prof.h0_m
        v0 = float(obs.v0_override) if obs.v0_override is not None else prof.v0_mps
        steps = np.round((obs.t - obs.t[0]) / dt_sim).astype(np.int64)

        mujoco.mj_resetData(model, data)
        data.qpos[2] = h0
        data.qvel[2] = v0
        mujoco.mj_forward(model, data)
        z_sim = np.empty(len(steps), dtype=np.float64)
        cur = 0
        for j, tgt in enumerate(steps):
            n_adv = int(tgt) - cur
            if n_adv > 0:
                mujoco.mj_step(model, data, nstep=n_adv)
                cur = int(tgt)
            z_sim[j] = float(data.xpos[1, 2])
        rmses[obs.name] = float(np.sqrt(np.mean((z_sim - obs.z_m) ** 2)))
    return float(np.mean(list(rmses.values()))), rmses


def _load_real_golf_clips() -> list[DropObservation]:
    radius = 0.02134

    def _track_drop(path: str, f_start: int, f_end: int, roi: tuple[int, int, int, int]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
        cap = cv2.VideoCapture(path)
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frs: list[NDArray[np.uint8]] = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frs.append(fr)
        cap.release()
        rx, ry, rw, rh = roi
        tr = track_frames(
            [f[ry : ry + rh, rx : rx + rw] for f in frs[f_start:f_end]],
            fps=fps,
            pixels_per_meter=1.0,
            threshold=25,
            min_area_px=15.0,
        )
        t, y = tr.t, tr.y_m
        troughs, _ = find_peaks(-y, distance=8, prominence=15)
        p_fl = np.polyfit(t[troughs[: min(3, len(troughs))]], y[troughs[: min(3, len(troughs))]], 1)
        y_c = y - np.polyval(p_fl, t)
        dt_b = t[troughs[0] + 2 : troughs[1] - 1] - t[troughs[0] + 2]
        ppm = float((-2.0 * np.polyfit(dt_b, y_c[troughs[0] + 2 : troughs[1] - 1], 2)[0]) / 9.81)
        z = np.maximum(0.0, y_c / ppm) + radius
        return t, z, troughs

    t05, z05, _ = _track_drop("data/real/drop_0_5m.mp4", 278, 345, (150, 1130, 315, 420))
    t10, z10, _ = _track_drop("data/real/drop.mp4", 138, 212, (370, 790, 140, 670))
    t15, z15, tr15 = _track_drop("data/real/drop_1_5m.mp4", 46, 112, (250, 800, 250, 650))
    dt_pre15 = float(t15[tr15[0]] - t15[0])
    v0_15 = -math.sqrt(2.0 * 9.81 * 1.5) + 9.81 * dt_pre15
    h0_15 = radius - v0_15 * dt_pre15 + 0.5 * 9.81 * dt_pre15**2

    return [
        DropObservation("drop_0.5m", t05, z05),
        DropObservation("drop_1.0m", t10, z10),
        DropObservation("drop_1.5m", t15, z15, h0_override=h0_15, v0_override=v0_15),
    ]


def run_sota_benchmark(output_dir: str | Path = "data/output/benchmarks") -> dict[str, object]:
    """Run SOTA offline contact SysID comparison on real 3-height golf videos + synthetic suite."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    obs = _load_real_golf_clips()
    mass_kg, radius_m = 0.04593, 0.02134
    fixed_simp = (0.95, 0.99, 0.001)

    # Pre-cache initial states for Gauss-Newton & Differential Evolution baselines
    dt_sim = 1.0 / 12000.0
    inertia = 0.4 * mass_kg * radius_m * radius_m
    base_spec = MJCFBodySpec(
        name="sota_base", geom_type="sphere", size=(radius_m,), mass=mass_kg,
        diaginertia=(inertia, inertia, inertia), solref=(0.02, 1.0), solimp=fixed_simp,
        initial_pos=(0.0, 0.0, 1.0), timestep=dt_sim,
    )
    model = mujoco.MjModel.from_xml_string(write_mjcf(base_spec, include_ground=True))
    data = mujoco.MjData(model)
    cached = []
    for o in obs:
        prof = detect_bounce_apexes(o.t, o.z_m)
        h0 = float(o.h0_override) if o.h0_override is not None else prof.h0_m
        v0 = float(o.v0_override) if o.v0_override is not None else prof.v0_mps
        steps = np.round((o.t - o.t[0]) / dt_sim).astype(np.int64)
        cached.append((o.z_m, h0, v0, steps, prof.ballistic_restitution))

    def _residual_vec(p: NDArray[np.float64]) -> NDArray[np.float64]:
        model.geom_solref[:, 0] = float(p[0])
        model.geom_solref[:, 1] = float(p[1])
        model.geom_solimp[:, 0] = fixed_simp[0]
        model.geom_solimp[:, 1] = fixed_simp[1]
        model.geom_solimp[:, 2] = fixed_simp[2]
        res_all = []
        for z_obs, h0, v0, steps, _ in cached:
            mujoco.mj_resetData(model, data)
            data.qpos[2] = h0
            data.qvel[2] = v0
            mujoco.mj_forward(model, data)
            z_sim = np.empty(len(steps), dtype=np.float64)
            cur = 0
            for j, tgt in enumerate(steps):
                n_adv = int(tgt) - cur
                if n_adv > 0:
                    mujoco.mj_step(model, data, nstep=n_adv)
                    cur = int(tgt)
                z_sim[j] = float(data.xpos[1, 2])
            res_all.append(z_sim - z_obs)
        return np.concatenate(res_all)

    real_rows: list[dict[str, object]] = []

    # 1. MuJoCo Default
    rmse_def, per_def = _eval_model_rmse(obs, (0.02, 1.0), (0.9, 0.95, 0.001), mass_kg=mass_kg, radius_m=radius_m)
    real_rows.append({"method": "MuJoCo Default", "rmse_mm": rmse_def * 1e3, "time_s": 0.0, "solref": [0.02, 1.0], "per_clip_mm": {k: v * 1e3 for k, v in per_def.items()}})

    # 2. Textbook Bilateral Spring-Damper Analytical Formula
    t0 = time.perf_counter()
    e_med = float(np.median([c[4] for c in cached]))
    dr_bi = _bilateral_dampratio(e_med)
    dt_bi = time.perf_counter() - t0
    rmse_bi, per_bi = _eval_model_rmse(obs, (0.005, dr_bi), fixed_simp, mass_kg=mass_kg, radius_m=radius_m)
    real_rows.append({"method": "Textbook Bilateral Formula", "rmse_mm": rmse_bi * 1e3, "time_s": dt_bi, "solref": [0.005, dr_bi], "per_clip_mm": {k: v * 1e3 for k, v in per_bi.items()}})

    # 3. Gauss-Newton / TRF (mujoco.sysid style, cold-started from MuJoCo default)
    t0 = time.perf_counter()
    lsq = least_squares(
        _residual_vec,
        x0=np.array([0.02, 1.0]),
        bounds=([0.002, 0.03], [0.030, 2.5]),
        method="trf",
        diff_step=0.02,
        max_nfev=35,
    )
    dt_gn = time.perf_counter() - t0
    rmse_gn, per_gn = _eval_model_rmse(obs, (float(lsq.x[0]), float(lsq.x[1])), fixed_simp, mass_kg=mass_kg, radius_m=radius_m)
    real_rows.append({"method": "Gauss-Newton (mujoco.sysid style)", "rmse_mm": rmse_gn * 1e3, "time_s": dt_gn, "solref": [float(lsq.x[0]), float(lsq.x[1])], "per_clip_mm": {k: v * 1e3 for k, v in per_gn.items()}})

    # 4. Global Derivative-Free Evolutionary (DE / CMA-ES paper baseline, ~75 evals budget)
    t0 = time.perf_counter()
    de = differential_evolution(
        lambda x: float(np.mean(_residual_vec(x) ** 2)),
        bounds=[(0.002, 0.030), (0.03, 2.5)],
        maxiter=12,
        popsize=3,
        polish=False,
        seed=42,
    )
    dt_de = time.perf_counter() - t0
    rmse_de, per_de = _eval_model_rmse(obs, (float(de.x[0]), float(de.x[1])), fixed_simp, mass_kg=mass_kg, radius_m=radius_m)
    real_rows.append({"method": "Black-Box Global DE (CMA-ES style)", "rmse_mm": rmse_de * 1e3, "time_s": dt_de, "solref": [float(de.x[0]), float(de.x[1])], "per_clip_mm": {k: v * 1e3 for k, v in per_de.items()}})

    # 5. Ours: physics-profiler (Exact Unilateral Warm-Start + Joint solref & solimp)
    t0 = time.perf_counter()
    ours = fit_joint_contact_model(obs, mass_kg=mass_kg, radius_m=radius_m, optimize_solimp=True, seed=42)
    dt_ours = time.perf_counter() - t0
    real_rows.append({"method": "Ours: Unilateral + Joint (solref, solimp)", "rmse_mm": ours.mean_rmse_m * 1e3, "time_s": dt_ours, "solref": list(ours.solref), "solimp": list(ours.solimp), "per_clip_mm": {k: v * 1e3 for k, v in ours.per_clip_rmse_m.items()}})

    # --- Also compare Bilateral vs Ours across synthetic dampratios [0.15, 0.45, 0.85] ---
    synth_rows: list[dict[str, object]] = []
    for dr_true in (0.15, 0.45, 0.85):
        noisy = generate_vertical_drop(solref=(0.004, dr_true), pos_noise_std_m=0.002, seed=42)
        clean = generate_vertical_drop(solref=(0.004, dr_true), pos_noise_std_m=0.0, seed=42)
        ap_true = detect_bounce_apexes(clean.t, clean.z_m).apex_z_m[0]

        prof_n = detect_bounce_apexes(noisy.t, noisy.z_m)
        dr_bi_s = _bilateral_dampratio(prof_n.ballistic_restitution)
        sim_bi = generate_vertical_drop(solref=(0.004, dr_bi_s), pos_noise_std_m=0.0, seed=42)
        ap_bi = float(np.max(sim_bi.z_m[30:]))

        est_ours = estimate_vertical_restitution(noisy.t, noisy.z_m)
        sim_ours = generate_vertical_drop(solref=est_ours.solref, pos_noise_std_m=0.0, seed=42)
        ap_ours = float(np.max(sim_ours.z_m[30:]))

        synth_rows.append({
            "true_dr": dr_true,
            "true_apex_cm": round(ap_true * 100, 2),
            "bilateral_apex_err_pct": round(abs(ap_bi - ap_true) / ap_true * 100, 2),
            "ours_apex_err_pct": round(abs(ap_ours - ap_true) / ap_true * 100, 2),
        })

    payload = {"real_3height_golf": real_rows, "synthetic_bilateral_vs_ours": synth_rows}
    (out / "sota_sysid_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Plot SOTA Comparison
    fig = Figure(figsize=(12.5, 4.8), dpi=140)
    FigureCanvasAgg(fig)

    ax1 = fig.add_subplot(1, 2, 1)
    names = ["MuJoCo\nDefault", "Textbook\nBilateral", "Gauss-Newton\n(sysid style)", "Black-Box\nDE/CMA-ES", "Ours:\nJoint (solref,\nsolimp)"]
    rmses_mm = [float(r["rmse_mm"]) for r in real_rows]
    times_s = [float(r["time_s"]) for r in real_rows]
    bar_colors = ["#d62728", "#ff7f0e", "#9467bd", "#8c564b", "#2ca02c"]
    bars = ax1.bar(names, rmses_mm, color=bar_colors, alpha=0.88, edgecolor="black", linewidth=0.8)
    ax1.set_ylabel("Mean 3-Height Trajectory RMSE (mm)  ↓ lower is better")
    ax1.set_title("Real 3-Height Golf Ball SysID (0.5m, 1.0m, 1.5m)", fontsize=10, weight="bold")
    ax1.set_ylim(0, max(rmses_mm) * 1.22)
    ax1.grid(True, axis="y", alpha=0.3)
    for bar, r_mm, t_s in zip(bars, rmses_mm, times_s, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            r_mm + 2.5,
            f"{r_mm:.1f} mm\n({t_s:.1f}s)",
            ha="center",
            va="bottom",
            fontsize=8,
            weight="bold",
        )

    ax2 = fig.add_subplot(1, 2, 2)
    x_pos = np.arange(len(synth_rows))
    w = 0.35
    bi_errs = [float(s["bilateral_apex_err_pct"]) for s in synth_rows]
    our_errs = [float(s["ours_apex_err_pct"]) for s in synth_rows]
    b1 = ax2.bar(x_pos - w / 2, bi_errs, width=w, color="#ff7f0e", edgecolor="black", label="Textbook Bilateral Formula")
    b2 = ax2.bar(x_pos + w / 2, our_errs, width=w, color="#2ca02c", edgecolor="black", label="Ours (Unilateral + MuJoCo Oracle)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"dr={s['true_dr']}" for s in synth_rows])
    ax2.set_ylabel("Bounce 1 Apex Error (%)  ↓ lower is better")
    ax2.set_title("Bilateral Textbook Bias vs. Unilateral Oracle (Noisy 60 FPS)", fontsize=10, weight="bold")
    ax2.set_ylim(0, max(bi_errs) * 1.25)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.5)
    for bar in (*b1, *b2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, weight="bold")

    fig.tight_layout()
    fig.savefig(out / "sota_sysid_benchmark.png")
    return payload


if __name__ == "__main__":
    res = run_sota_benchmark()
    print("=== REAL 3-HEIGHT GOLF BALL SYSID BENCHMARK ===")
    for row in res["real_3height_golf"]:
        print(f"  {row['method']:42s} | RMSE={row['rmse_mm']:6.2f} mm | time={row['time_s']:5.2f}s | per_clip={row['per_clip_mm']}")
    print("\n=== SYNTHETIC BILATERAL VS OURS (BOUNCE 1 APEX ERROR %) ===")
    for row in res["synthetic_bilateral_vs_ours"]:
        print(f"  dr={row['true_dr']:.2f} | Bilateral={row['bilateral_apex_err_pct']:5.2f}% | Ours={row['ours_apex_err_pct']:5.2f}%")
