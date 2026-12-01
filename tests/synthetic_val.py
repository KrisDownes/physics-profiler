"""Headless MuJoCo synthetic ground-truth generators and baseline verification tests."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import mujoco
import numpy as np
from numpy.typing import NDArray
import pytest

from export.mjcf_writer import MJCFBodySpec, write_mjcf
from physics.friction import estimate_inclined_plane_friction
from physics.inertia import estimate_rigid_body_inertia
from physics.restitution import estimate_vertical_restitution, solref_to_restitution
from tracker.aruco_calib import calibrate_frame
from tracker.motion_track import track_frames

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "synthetic"


@dataclass(frozen=True)
class InclinedPlaneData:
    """60 FPS synthetic inclined-plane slip dataset."""

    t: NDArray[np.float64]
    theta_rad: NDArray[np.float64]
    x_ramp_m: NDArray[np.float64]
    true_friction: float
    seed: int


@dataclass(frozen=True)
class VerticalDropData:
    """60 FPS synthetic vertical drop/bounce dataset."""

    t: NDArray[np.float64]
    z_m: NDArray[np.float64]
    h0_m: float
    true_solref: tuple[float, float]
    seed: int


@dataclass(frozen=True)
class CompoundPendulumData:
    """60 FPS synthetic compound-pendulum oscillation dataset."""

    t: NDArray[np.float64]
    theta_rad: NDArray[np.float64]
    mass_kg: float
    pivot_to_com_m: float
    true_icom_kgm2: float
    seed: int


def _write_csv(path: Path, header: list[str], columns: list[NDArray[np.float64]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in zip(*columns, strict=True):
            writer.writerow([f"{float(v):.6f}" for v in row])
    return path


def generate_inclined_plane_slip(
    *,
    friction: float = 0.45,
    theta_max_rad: float = 0.70,
    duration_s: float = 4.0,
    fps: float = 60.0,
    substeps_per_frame: int = 10,
    theta_noise_std_rad: float = 0.002,
    pos_noise_std_m: float = 0.001,
    seed: int = 42,
    output_csv: Path | None = None,
) -> InclinedPlaneData:
    """Run a headless MuJoCo inclined-plane slip simulation and export 60 FPS (t, theta, x_ramp).

    A rigid ramp (mocap body) tilts linearly from 0 to ``theta_max_rad`` over ``duration_s``
    while a box with known Coulomb ``friction`` rests on its top surface until slip occurs.
    """
    if friction <= 0.0:
        raise ValueError("friction must be positive")
    if fps <= 0.0 or substeps_per_frame < 1:
        raise ValueError("fps and substeps_per_frame must be positive")

    timestep = 1.0 / (fps * substeps_per_frame)
    ramp_half_thick = 0.02
    box_half = 0.05
    box_z0 = ramp_half_thick + box_half
    fric_str = f"{friction:.6g} 0.005 0.0001"

    xml = f"""
<mujoco model="inclined_plane_slip">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{timestep:.8f}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <worldbody>
    <body name="ramp" mocap="true" pos="0 0 0">
      <geom name="ramp_geom" type="box" size="2.5 0.5 {ramp_half_thick}"
            friction="{fric_str}" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
    </body>
    <body name="slider" pos="0 0 {box_z0:.6f}">
      <freejoint name="slider_free"/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.000833 0.000833 0.000833"/>
      <geom name="slider_geom" type="box" size="{box_half} {box_half} {box_half}"
            friction="{fric_str}" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
    </body>
  </worldbody>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    ramp_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ramp")
    slider_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "slider")
    ramp_mocap_id = int(model.body_mocapid[ramp_body_id])

    n_frames = int(round(duration_s * fps))
    omega = theta_max_rad / duration_s

    ts = np.empty(n_frames, dtype=np.float64)
    thetas = np.empty(n_frames, dtype=np.float64)
    x_ramps = np.empty(n_frames, dtype=np.float64)

    mujoco.mj_forward(model, data)
    for frame_idx in range(n_frames):
        t_now = frame_idx / fps
        theta_now = omega * t_now

        ramp_x_axis = data.xmat[ramp_body_id].reshape(3, 3)[:, 0]
        rel_pos = data.xpos[slider_body_id] - data.xpos[ramp_body_id]
        x_ramp = float(np.dot(rel_pos, ramp_x_axis))

        ts[frame_idx] = t_now
        thetas[frame_idx] = theta_now
        x_ramps[frame_idx] = x_ramp

        for sub in range(substeps_per_frame):
            t_next = t_now + (sub + 1) * timestep
            th_next = min(theta_max_rad, omega * t_next)
            half_th = 0.5 * th_next
            data.mocap_quat[ramp_mocap_id] = [np.cos(half_th), 0.0, np.sin(half_th), 0.0]
            mujoco.mj_step(model, data)

    rng = np.random.default_rng(seed)
    if theta_noise_std_rad > 0.0:
        thetas = thetas + rng.normal(0.0, theta_noise_std_rad, size=n_frames)
    if pos_noise_std_m > 0.0:
        x_ramps = x_ramps + rng.normal(0.0, pos_noise_std_m, size=n_frames)

    if output_csv is not None:
        _write_csv(output_csv, ["t", "theta_rad", "x_ramp_m"], [ts, thetas, x_ramps])

    return InclinedPlaneData(
        t=ts,
        theta_rad=thetas,
        x_ramp_m=x_ramps,
        true_friction=friction,
        seed=seed,
    )


def generate_vertical_drop(
    *,
    geom_type: Literal["sphere", "box"] = "sphere",
    h0_m: float = 1.2,
    solref: tuple[float, float] = (0.004, 0.12),
    duration_s: float = 2.5,
    fps: float = 60.0,
    substeps_per_frame: int = 200,
    pos_noise_std_m: float = 0.001,
    seed: int = 123,
    output_csv: Path | None = None,
) -> VerticalDropData:
    """Run a headless MuJoCo vertical drop/bounce simulation and export 60 FPS (t, z).

    Uses ``substeps_per_frame=200`` by default so stiff ``solref`` contacts (e.g.,
    ``timeconst=0.004, dampratio=0.12``) are integrated well below their oscillation period.
    """
    if h0_m <= 0.1:
        raise ValueError("h0_m must exceed body radius")
    if fps <= 0.0 or substeps_per_frame < 1:
        raise ValueError("fps and substeps_per_frame must be positive")

    timestep = 1.0 / (fps * substeps_per_frame)
    radius = 0.05
    mass = 0.2
    if geom_type == "sphere":
        size: tuple[float, ...] = (radius,)
        inertia_val = 0.4 * mass * radius * radius
    else:
        size = (radius, radius, radius)
        inertia_val = (2.0 / 3.0) * mass * radius * radius

    spec = MJCFBodySpec(
        name="drop_body",
        geom_type=geom_type,
        size=size,
        mass=mass,
        diaginertia=(inertia_val, inertia_val, inertia_val),
        friction=(0.4, 0.005, 0.0001),
        solref=solref,
        solimp=(0.95, 0.99, 0.001),
        initial_pos=(0.0, 0.0, h0_m),
        timestep=timestep,
    )
    xml = write_mjcf(spec, include_ground=True)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "drop_body")
    n_frames = int(round(duration_s * fps))
    ts = np.empty(n_frames, dtype=np.float64)
    zs = np.empty(n_frames, dtype=np.float64)

    mujoco.mj_forward(model, data)
    for frame_idx in range(n_frames):
        ts[frame_idx] = frame_idx / fps
        zs[frame_idx] = float(data.xpos[body_id, 2])
        for _ in range(substeps_per_frame):
            mujoco.mj_step(model, data)

    rng = np.random.default_rng(seed)
    if pos_noise_std_m > 0.0:
        zs = zs + rng.normal(0.0, pos_noise_std_m, size=n_frames)

    if output_csv is not None:
        _write_csv(output_csv, ["t", "z_m"], [ts, zs])

    return VerticalDropData(
        t=ts,
        z_m=zs,
        h0_m=h0_m,
        true_solref=solref,
        seed=seed,
    )


def generate_compound_pendulum(
    *,
    mass_kg: float = 0.8,
    pivot_to_com_m: float = 0.35,
    icom_kgm2: float = 0.045,
    joint_damping: float = 0.03,
    theta0_rad: float = 0.85,
    duration_s: float = 4.0,
    fps: float = 60.0,
    substeps_per_frame: int = 20,
    theta_noise_std_rad: float = 0.003,
    seed: int = 314,
    output_csv: Path | None = None,
) -> CompoundPendulumData:
    """Run a headless MuJoCo compound-pendulum simulation and export 60 FPS (t, theta_rad)."""
    if mass_kg <= 0.0 or pivot_to_com_m <= 0.0 or icom_kgm2 <= 0.0:
        raise ValueError("mass_kg, pivot_to_com_m, and icom_kgm2 must be strictly positive")

    timestep = 1.0 / (fps * substeps_per_frame)
    xml = f"""
<mujoco model="compound_pendulum">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{timestep:.8f}" gravity="0 0 -9.81" integrator="RK4"/>
  <worldbody>
    <body name="pendulum" pos="0 0 1.5">
      <joint name="pivot" type="hinge" axis="0 1 0" damping="{joint_damping:.6g}"/>
      <inertial pos="0 0 {-pivot_to_com_m:.6g}" mass="{mass_kg:.6g}"
                diaginertia="{icom_kgm2:.6g} {icom_kgm2:.6g} {icom_kgm2:.6g}"/>
      <geom name="link" type="capsule" fromto="0 0 0 0 0 {-pivot_to_com_m:.6g}" size="0.015"/>
    </body>
  </worldbody>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[0] = theta0_rad
    mujoco.mj_forward(model, data)

    n_frames = int(round(duration_s * fps))
    ts = np.empty(n_frames, dtype=np.float64)
    thetas = np.empty(n_frames, dtype=np.float64)

    for frame_idx in range(n_frames):
        ts[frame_idx] = frame_idx / fps
        thetas[frame_idx] = float(data.qpos[0])
        for _ in range(substeps_per_frame):
            mujoco.mj_step(model, data)

    rng = np.random.default_rng(seed)
    if theta_noise_std_rad > 0.0:
        thetas = thetas + rng.normal(0.0, theta_noise_std_rad, size=n_frames)

    if output_csv is not None:
        _write_csv(output_csv, ["t", "theta_rad"], [ts, thetas])

    return CompoundPendulumData(
        t=ts,
        theta_rad=thetas,
        mass_kg=mass_kg,
        pivot_to_com_m=pivot_to_com_m,
        true_icom_kgm2=icom_kgm2,
        seed=seed,
    )


def generate_default_datasets(output_dir: Path = DATA_DIR) -> tuple[Path, Path, Path]:
    """Generate sample noisy synthetic CSVs into ``data/synthetic/``."""
    slip_csv = output_dir / "inclined_plane_slip.csv"
    drop_csv = output_dir / "vertical_drop_bounce.csv"
    pend_csv = output_dir / "compound_pendulum.csv"
    generate_inclined_plane_slip(output_csv=slip_csv)
    generate_vertical_drop(output_csv=drop_csv)
    generate_compound_pendulum(output_csv=pend_csv)
    return slip_csv, drop_csv, pend_csv


# ---------------------------------------------------------------------------
# Pytest baseline verification suite
# ---------------------------------------------------------------------------


def test_inclined_plane_slip_generator(tmp_path: Path) -> None:
    csv_path = tmp_path / "slip.csv"
    d1 = generate_inclined_plane_slip(
        friction=0.45,
        theta_max_rad=0.70,
        duration_s=3.5,
        seed=7,
        output_csv=csv_path,
    )
    d2 = generate_inclined_plane_slip(
        friction=0.45,
        theta_max_rad=0.70,
        duration_s=3.5,
        seed=7,
    )
    assert csv_path.exists()
    assert np.array_equal(d1.x_ramp_m, d2.x_ramp_m)
    assert np.array_equal(d1.theta_rad, d2.theta_rad)
    pre_slip = d1.theta_rad < 0.30
    assert float(np.max(np.abs(d1.x_ramp_m[pre_slip]))) < 0.02
    assert float(d1.x_ramp_m[-1]) > 0.25


def test_vertical_drop_generator(tmp_path: Path) -> None:
    csv_path = tmp_path / "drop.csv"
    d1 = generate_vertical_drop(
        geom_type="sphere",
        h0_m=1.2,
        solref=(0.004, 0.12),
        duration_s=2.0,
        seed=99,
        output_csv=csv_path,
    )
    d2 = generate_vertical_drop(
        geom_type="sphere",
        h0_m=1.2,
        solref=(0.004, 0.12),
        duration_s=2.0,
        seed=99,
    )
    assert csv_path.exists()
    assert np.array_equal(d1.z_m, d2.z_m)
    assert float(d1.z_m[0]) == pytest.approx(1.2, abs=0.01)
    min_idx = int(np.argmin(d1.z_m[:60]))
    assert float(d1.z_m[min_idx]) < 0.12
    rebound_peak = float(np.max(d1.z_m[min_idx + 1 :]))
    assert 0.35 < rebound_peak < d1.h0_m


def test_aruco_and_motion_track_smoke(tmp_path: Path) -> None:
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_px = 100
    marker_img = cv2.aruco.generateImageMarker(aruco_dict, 3, marker_px)
    canvas = np.full((300, 300), 255, dtype=np.uint8)
    canvas[100 : 100 + marker_px, 100 : 100 + marker_px] = marker_img

    cal = calibrate_frame(canvas, marker_size_m=0.05, target_marker_id=3)
    assert cal is not None
    assert cal.marker_id == 3
    assert cal.pixels_per_meter == pytest.approx(marker_px / 0.05, rel=0.03)
    assert cal.theta_rad == pytest.approx(0.0, abs=0.02)

    frames: list[NDArray[np.uint8]] = []
    for k in range(20):
        img = np.full((200, 300), 240, dtype=np.uint8)
        cv2.circle(img, (40 + 8 * k, 100), 10, 30, -1, lineType=cv2.LINE_AA)
        frames.append(img)
    traj = track_frames(frames, fps=60.0, pixels_per_meter=200.0)
    out_csv = traj.save_csv(tmp_path / "traj.csv")
    assert out_csv.exists()
    assert len(traj.t) == 20
    assert float(traj.x_m[-1] - traj.x_m[0]) == pytest.approx(19 * 8 / 200.0, abs=0.01)


def test_solvers_recover_default_synthetic_truth() -> None:
    slip = generate_inclined_plane_slip(seed=42)
    f_est = estimate_inclined_plane_friction(slip.t, slip.theta_rad, slip.x_ramp_m)
    assert f_est.mu_static == pytest.approx(slip.true_friction, abs=0.02)
    assert f_est.mu_kinetic == pytest.approx(slip.true_friction, abs=0.02)

    drop = generate_vertical_drop(seed=123)
    r_est = estimate_vertical_restitution(drop.t, drop.z_m, solref_timeconst=drop.true_solref[0])
    true_e = solref_to_restitution(drop.true_solref)
    assert r_est.restitution == pytest.approx(true_e, abs=0.02)
    assert r_est.solref[1] == pytest.approx(drop.true_solref[1], abs=0.015)

    pend = generate_compound_pendulum(seed=314)
    i_est = estimate_rigid_body_inertia(
        pend.t, pend.theta_rad, mass_kg=pend.mass_kg, pivot_to_com_m=pend.pivot_to_com_m
    )
    assert i_est.diaginertia_kgm2[1] == pytest.approx(pend.true_icom_kgm2, rel=0.025)


if __name__ == "__main__":
    for p in generate_default_datasets():
        print(f"Generated: {p}")
