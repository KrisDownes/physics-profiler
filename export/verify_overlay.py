"""MuJoCo rollout verification and Sim-vs-Real trajectory overlay plotting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import mujoco
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class OverlayResult:
    """Quantitative comparison between MuJoCo rollout and real tracked trajectory."""

    t_sim: NDArray[np.float64]
    y_sim: NDArray[np.float64]
    rmse_m: float
    plot_path: Path | None
    max_abs_error_m: float = 0.0
    summary_path: Path | None = None


def verify_sim_vs_real(
    mjcf_path: str | Path,
    t_real: NDArray[np.float64],
    y_real: NDArray[np.float64],
    *,
    output_plot: str | Path | None = None,
    output_summary: str | Path | None = None,
    body_name: str | None = None,
    coord_indices: tuple[int, ...] | None = None,
    initial_vel: tuple[float, float, float] | None = None,
) -> OverlayResult:
    """Run a headless MuJoCo rollout of an exported MJCF and save Sim-vs-Real overlay + RMSE summary."""
    xml_path = Path(mjcf_path)
    if not xml_path.exists():
        raise FileNotFoundError(f"MJCF file not found: {xml_path}")

    t_arr = np.asarray(t_real, dtype=np.float64)
    y_arr = np.asarray(y_real, dtype=np.float64)
    if t_arr.ndim != 1 or len(t_arr) < 2:
        raise ValueError("t_real must be a 1D array with at least 2 timestamps")
    if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("t_real and y_real must not contain NaN or Inf")
    if np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("t_real must be strictly monotonically increasing")
    if y_arr.shape[0] != len(t_arr):
        raise ValueError("y_real first dimension must match len(t_real)")

    is_1d = y_arr.ndim == 1
    if is_1d:
        axes = coord_indices if coord_indices is not None else (2,)
        if len(axes) != 1:
            raise ValueError("1D y_real requires a single coord_indices entry")
    elif y_arr.ndim == 2 and y_arr.shape[1] in (1, 2, 3):
        default_axes = {1: (2,), 2: (0, 2), 3: (0, 1, 2)}[y_arr.shape[1]]
        axes = coord_indices if coord_indices is not None else default_axes
        if len(axes) != y_arr.shape[1]:
            raise ValueError("len(coord_indices) must match y_real.shape[1]")
    else:
        raise ValueError("y_real must have shape (N,) or (N, D) with D in {1, 2, 3}")

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    if body_name is not None:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            raise ValueError(f"Body '{body_name}' not found in {xml_path}")
    else:
        if model.nbody < 2:
            raise ValueError(f"Model {xml_path} contains no non-world bodies")
        body_id = 1

    if initial_vel is not None and model.nv >= 3:
        data.qvel[0] = float(initial_vel[0])
        data.qvel[1] = float(initial_vel[1])
        data.qvel[2] = float(initial_vel[2])

    mujoco.mj_forward(model, data)

    t_rel = t_arr - t_arr[0]
    y_sim = np.empty((len(t_arr), len(axes)), dtype=np.float64)
    axis_arr = np.asarray(axes, dtype=int)

    sim_t = 0.0
    prev_t = 0.0
    prev_pos = data.xpos[body_id, axis_arr].copy()
    curr_pos = prev_pos.copy()
    dt = float(model.opt.timestep)

    for idx, target_t in enumerate(t_rel):
        rem = float(target_t) - sim_t
        if rem > dt:
            n_bulk = int(rem // dt)
            if n_bulk > 1:
                mujoco.mj_step(model, data, nstep=n_bulk - 1)
                sim_t = float(data.time)
                curr_pos = data.xpos[body_id, axis_arr].copy()
        while sim_t < float(target_t) - 1e-12:
            prev_t = sim_t
            prev_pos = curr_pos.copy()
            mujoco.mj_step(model, data)
            sim_t = float(data.time)
            curr_pos = data.xpos[body_id, axis_arr].copy()
            if sim_t <= prev_t:
                sim_t = prev_t + dt
        if sim_t > prev_t:
            alpha = float(np.clip((float(target_t) - prev_t) / (sim_t - prev_t), 0.0, 1.0))
            y_sim[idx] = prev_pos + alpha * (curr_pos - prev_pos)
        else:
            y_sim[idx] = curr_pos

    y_sim_out: NDArray[np.float64] = y_sim[:, 0] if is_1d else y_sim
    abs_err = np.abs(y_sim_out - y_arr)
    rmse_m = float(np.sqrt(np.mean(abs_err**2)))
    max_abs_err = float(np.max(abs_err))

    saved_plot: Path | None = None
    saved_summary: Path | None = None

    if output_plot is not None:
        saved_plot = Path(output_plot)
        saved_plot.parent.mkdir(parents=True, exist_ok=True)
        fig = Figure(figsize=(8, 4.5), dpi=140)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(1, 1, 1)
        axis_names = {0: "x", 1: "y", 2: "z"}

        if is_1d:
            label_c = axis_names.get(axes[0], "pos")
            ax.plot(t_arr, y_arr, "o", markersize=3.0, alpha=0.65, label=f"Real ({label_c})")
            ax.plot(t_arr, y_sim_out, "-", linewidth=1.8, label=f"MuJoCo Sim ({label_c})")
        else:
            for j, c_idx in enumerate(axes):
                label_c = axis_names.get(c_idx, f"dim{c_idx}")
                ax.plot(t_arr, y_arr[:, j], "o", markersize=2.5, alpha=0.6, label=f"Real ({label_c})")
                ax.plot(t_arr, y_sim[:, j], "-", linewidth=1.6, label=f"MuJoCo Sim ({label_c})")

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Position (m)")
        ax.set_title(
            f"Sim vs. Real ({xml_path.name}) — RMSE = {rmse_m * 1e3:.2f} mm, Max = {max_abs_err * 1e3:.2f} mm"
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(saved_plot)

        if output_summary is None:
            saved_summary = saved_plot.with_suffix(".json")

    if output_summary is not None:
        saved_summary = Path(output_summary)

    if saved_summary is not None:
        saved_summary.parent.mkdir(parents=True, exist_ok=True)
        summary_payload = {
            "mjcf_path": str(xml_path),
            "n_samples": int(len(t_arr)),
            "duration_s": float(t_arr[-1] - t_arr[0]),
            "rmse_m": rmse_m,
            "max_abs_error_m": max_abs_err,
            "plot_path": str(saved_plot) if saved_plot is not None else None,
        }
        saved_summary.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    return OverlayResult(
        t_sim=t_arr.copy(),
        y_sim=y_sim_out,
        rmse_m=rmse_m,
        plot_path=saved_plot,
        max_abs_error_m=max_abs_err,
        summary_path=saved_summary,
    )
