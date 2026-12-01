"""Rigid-body mass, CoM, and principal inertia calculations and inverse solvers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import median_filter
from scipy.optimize import least_squares

GeomType = Literal["box", "cylinder", "sphere"]


def validate_inertia_parameters(
    mass_kg: float,
    com_m: tuple[float, float, float],
    diaginertia_kgm2: tuple[float, float, float],
    *,
    tol: float = 1e-12,
) -> None:
    """Enforce strict physical realizability on rigid-body mass, CoM, and principal inertia.

    Verifies:
      1. ``mass_kg > 0`` and finite.
      2. ``com_m`` has 3 finite components.
      3. ``diaginertia_kgm2`` has 3 finite, strictly positive components.
      4. Principal moments satisfy the rigid-body triangle inequalities:
         ``I_x + I_y >= I_z``, ``I_y + I_z >= I_x``, ``I_z + I_x >= I_y``.
    """
    if not math.isfinite(mass_kg) or mass_kg <= 0.0:
        raise ValueError(f"mass_kg must be finite and strictly positive, got {mass_kg}")
    if len(com_m) != 3 or not all(math.isfinite(c) for c in com_m):
        raise ValueError(f"com_m must be a finite 3-tuple, got {com_m}")
    if len(diaginertia_kgm2) != 3 or not all(math.isfinite(i) and i > 0.0 for i in diaginertia_kgm2):
        raise ValueError(
            f"diaginertia_kgm2 must have 3 finite strictly positive components, got {diaginertia_kgm2}"
        )
    ix, iy, iz = diaginertia_kgm2
    if (ix + iy + tol < iz) or (iy + iz + tol < ix) or (iz + ix + tol < iy):
        raise ValueError(
            f"Principal moments ({ix:.6g}, {iy:.6g}, {iz:.6g}) violate rigid-body triangle inequality "
            "(I_i + I_j >= I_k)"
        )


@dataclass(frozen=True)
class InertiaEstimate:
    """Validated rigid-body mass, center of mass, and principal diagonal inertia tensor."""

    mass_kg: float
    com_m: tuple[float, float, float]
    diaginertia_kgm2: tuple[float, float, float]
    fit_rmse: float = 0.0

    def __post_init__(self) -> None:
        validate_inertia_parameters(self.mass_kg, self.com_m, self.diaginertia_kgm2)


def compute_primitive_inertia(
    geom_type: GeomType,
    size: tuple[float, ...],
    *,
    mass_kg: float | None = None,
    density_kgm3: float | None = None,
    com_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> InertiaEstimate:
    """Compute exact mass, CoM, and diagonal inertia for MuJoCo-convention primitive shapes.

    Size conventions match MuJoCo ``<geom>``:
      - ``"sphere"``:   ``size = (radius,)``
      - ``"cylinder"``: ``size = (radius, half_length)`` aligned with local Z-axis
      - ``"box"``:      ``size = (half_x, half_y, half_z)``

    Provide exactly one of ``mass_kg`` or ``density_kgm3``.
    """
    if (mass_kg is None) == (density_kgm3 is None):
        raise ValueError("Provide exactly one of mass_kg or density_kgm3")
    if any(not math.isfinite(s) or s <= 0.0 for s in size):
        raise ValueError(f"All geometry size dimensions must be finite and positive, got {size}")

    if geom_type == "sphere":
        if len(size) != 1:
            raise ValueError(f"sphere requires size=(radius,), got {size}")
        r = float(size[0])
        volume = (4.0 / 3.0) * math.pi * (r**3)
        mass = float(mass_kg) if mass_kg is not None else float(density_kgm3) * volume  # type: ignore[arg-type]
        i_val = 0.4 * mass * r * r
        diag = (i_val, i_val, i_val)

    elif geom_type == "cylinder":
        if len(size) != 2:
            raise ValueError(f"cylinder requires size=(radius, half_length), got {size}")
        r, h = float(size[0]), float(size[1])
        volume = 2.0 * math.pi * r * r * h
        mass = float(mass_kg) if mass_kg is not None else float(density_kgm3) * volume  # type: ignore[arg-type]
        i_xy = mass * (0.25 * r * r + (1.0 / 3.0) * h * h)
        i_z = 0.5 * mass * r * r
        diag = (i_xy, i_xy, i_z)

    elif geom_type == "box":
        if len(size) != 3:
            raise ValueError(f"box requires size=(half_x, half_y, half_z), got {size}")
        hx, hy, hz = float(size[0]), float(size[1]), float(size[2])
        volume = 8.0 * hx * hy * hz
        mass = float(mass_kg) if mass_kg is not None else float(density_kgm3) * volume  # type: ignore[arg-type]
        ix = (1.0 / 3.0) * mass * (hy * hy + hz * hz)
        iy = (1.0 / 3.0) * mass * (hx * hx + hz * hz)
        iz = (1.0 / 3.0) * mass * (hx * hx + hy * hy)
        diag = (ix, iy, iz)

    else:
        raise ValueError(f"Unsupported geom_type: {geom_type}")

    return InertiaEstimate(
        mass_kg=mass,
        com_m=(float(com_m[0]), float(com_m[1]), float(com_m[2])),
        diaginertia_kgm2=diag,
        fit_rmse=0.0,
    )


def compute_point_mass_inertia(
    masses_kg: NDArray[np.float64],
    positions_m: NDArray[np.float64],
) -> InertiaEstimate:
    """Compute total mass, CoM, and principal diagonal inertia from discrete point masses.

    Evaluates the exact 3x3 central inertia tensor ``I_com = sum_k m_k (|dr_k|^2 I_3 - dr_k dr_k^T)``
    and extracts its sorted principal moments via symmetric eigendecomposition. Collinear or
    single-point distributions have a zero principal moment and are rejected by physical validation.
    """
    m_arr = np.asarray(masses_kg, dtype=np.float64)
    r_arr = np.asarray(positions_m, dtype=np.float64)
    if m_arr.ndim != 1 or len(m_arr) < 1:
        raise ValueError("masses_kg must be a non-empty 1D array")
    if r_arr.ndim != 2 or r_arr.shape != (len(m_arr), 3):
        raise ValueError("positions_m must have shape (K, 3) matching len(masses_kg)")
    if not (np.all(np.isfinite(m_arr)) and np.all(np.isfinite(r_arr))):
        raise ValueError("masses_kg and positions_m must be finite")
    if np.any(m_arr <= 0.0):
        raise ValueError("All point masses must be strictly positive")

    total_mass = float(np.sum(m_arr))
    com = np.sum(m_arr[:, None] * r_arr, axis=0) / total_mass
    dr = r_arr - com[None, :]

    r_sq = np.sum(dr * dr, axis=1)
    i_tensor = np.sum(
        m_arr[:, None, None] * (r_sq[:, None, None] * np.eye(3)[None, :, :] - dr[:, :, None] * dr[:, None, :]),
        axis=0,
    )
    principal_moments = np.linalg.eigvalsh(i_tensor)
    diag = (
        float(principal_moments[0]),
        float(principal_moments[1]),
        float(principal_moments[2]),
    )
    return InertiaEstimate(
        mass_kg=total_mass,
        com_m=(float(com[0]), float(com[1]), float(com[2])),
        diaginertia_kgm2=diag,
        fit_rmse=0.0,
    )


def estimate_from_balance_test(
    support_positions_m: NDArray[np.float64],
    reaction_forces_n: NDArray[np.float64],
    *,
    geom_type: GeomType = "box",
    size: tuple[float, ...] = (0.05, 0.05, 0.05),
    gravity: float = 9.81,
) -> InertiaEstimate:
    """Compute mass and CoM from multi-point static balance reaction forces plus bounding shape.

    From static force and torque equilibrium under uniform gravity ``g``:
        ``M = sum_k F_k / g``,   ``r_com = (sum_k F_k r_k) / (sum_k F_k)``.
    Principal moments about the measured CoM are computed for the bounding primitive ``(geom_type, size)``.
    """
    if not math.isfinite(gravity) or gravity <= 0.0:
        raise ValueError("gravity must be finite and strictly positive")

    pts = np.asarray(support_positions_m, dtype=np.float64)
    forces = np.asarray(reaction_forces_n, dtype=np.float64)
    if forces.ndim != 1 or len(forces) < 1:
        raise ValueError("reaction_forces_n must be a non-empty 1D array")
    if pts.ndim != 2 or pts.shape != (len(forces), 3):
        raise ValueError("support_positions_m must have shape (K, 3) matching reaction_forces_n")
    if not (np.all(np.isfinite(pts)) and np.all(np.isfinite(forces))):
        raise ValueError("support_positions_m and reaction_forces_n must be finite")
    if np.any(forces < 0.0) or float(np.sum(forces)) <= 0.0:
        raise ValueError("Reaction forces must be non-negative with strictly positive net vertical load")

    total_force = float(np.sum(forces))
    mass = total_force / gravity
    com = np.sum(forces[:, None] * pts, axis=0) / total_force
    return compute_primitive_inertia(
        geom_type,
        size,
        mass_kg=mass,
        com_m=(float(com[0]), float(com[1]), float(com[2])),
    )


def _integrate_nonlinear_pendulum(
    t: NDArray[np.float64],
    theta0: float,
    omega_init: float,
    gamma: float,
    omega0_sq: float,
    theta_eq: float,
) -> NDArray[np.float64]:
    """Integrate exact nonlinear damped compound-pendulum ODE via 4th-order Runge-Kutta."""
    out = np.empty_like(t)
    th = theta0
    v = omega_init
    out[0] = th

    for i in range(len(t) - 1):
        dt_full = float(t[i + 1] - t[i])
        n_sub = max(1, int(math.ceil(dt_full * math.sqrt(max(omega0_sq, 1.0)) * 0.25)))
        h = dt_full / n_sub
        for _ in range(n_sub):
            k1_th = v
            k1_v = -2.0 * gamma * v - omega0_sq * math.sin(th - theta_eq)

            th2 = th + 0.5 * h * k1_th
            v2 = v + 0.5 * h * k1_v
            k2_th = v2
            k2_v = -2.0 * gamma * v2 - omega0_sq * math.sin(th2 - theta_eq)

            th3 = th + 0.5 * h * k2_th
            v3 = v + 0.5 * h * k2_v
            k3_th = v3
            k3_v = -2.0 * gamma * v3 - omega0_sq * math.sin(th3 - theta_eq)

            th4 = th + h * k3_th
            v4 = v + h * k3_v
            k4_th = v4
            k4_v = -2.0 * gamma * v4 - omega0_sq * math.sin(th4 - theta_eq)

            th += (h / 6.0) * (k1_th + 2.0 * k2_th + 2.0 * k3_th + k4_th)
            v += (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        out[i + 1] = th

    return out


def _fit_single_axis_omega0_sq(
    t_arr: NDArray[np.float64], th_arr: NDArray[np.float64]
) -> tuple[float, float]:
    """Fit exact nonlinear damped pendulum ODE and return (omega0_sq, inlier_rmse_rad)."""
    th_med = median_filter(th_arr, size=min(5, len(th_arr)))
    span = float(np.max(th_med) - np.min(th_med))
    if span < 0.02:
        raise ValueError("Angular oscillation amplitude is too small to identify inertia")

    eq_guess = float(np.mean(th_med))
    centered = th_med - eq_guess
    dt_med = float(np.median(np.diff(t_arr)))

    n_fft = max(1024, 4 * (1 << int(math.ceil(math.log2(len(centered))))))
    spec = np.abs(np.fft.rfft(centered * np.hanning(len(centered)), n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=dt_med)
    spec[0] = 0.0
    peak_idx = int(np.argmax(spec))
    omega_meas = max(0.3, 2.0 * math.pi * float(freqs[peak_idx]))

    amp_guess = 0.5 * span
    omega0_guess = omega_meas * (1.0 + (amp_guess * amp_guess) / 16.0)
    omega0_sq_guess = omega0_guess * omega0_guess

    v0_guess = float(
        (th_med[min(2, len(th_med) - 1)] - th_med[0])
        / max(float(t_arr[min(2, len(t_arr) - 1)] - t_arr[0]), 1e-6)
    )
    p0 = np.array([float(th_med[0]), v0_guess, 0.05, omega0_sq_guess, eq_guess], dtype=np.float64)
    lo = np.array([-math.pi, -50.0, 0.0, 0.05, -0.5 * math.pi], dtype=np.float64)
    hi = np.array([math.pi, 50.0, 25.0, 2500.0, 0.5 * math.pi], dtype=np.float64)
    p0 = np.clip(p0, lo + 1e-6, hi - 1e-6)

    opt = least_squares(
        lambda p: _integrate_nonlinear_pendulum(
            t_arr, float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])
        )
        - th_arr,
        p0,
        bounds=(lo, hi),
        loss="soft_l1",
        f_scale=0.01,
        max_nfev=300,
    )

    pred = _integrate_nonlinear_pendulum(
        t_arr, float(opt.x[0]), float(opt.x[1]), float(opt.x[2]), float(opt.x[3]), float(opt.x[4])
    )
    res = th_arr - pred
    mad = float(np.median(np.abs(res))) * 1.4826
    inliers = res[np.abs(res) <= max(0.01, 4.0 * mad)]
    rmse = float(np.sqrt(np.mean(inliers**2))) if len(inliers) > 0 else float(np.sqrt(np.mean(res**2)))
    if rmse > 0.25 * span:
        raise ValueError(f"Pendulum ODE fit failed to converge cleanly (rmse={rmse:.4f} rad)")

    return float(opt.x[3]), rmse


def estimate_rigid_body_inertia(
    t: NDArray[np.float64],
    theta_rad: NDArray[np.float64],
    *,
    mass_kg: float,
    pivot_to_com_m: float,
    gravity: float = 9.81,
) -> InertiaEstimate:
    """Identify principal inertia from compound-pendulum rotational dynamics."""
    if mass_kg <= 0.0 or not math.isfinite(mass_kg):
        raise ValueError("mass_kg must be finite and strictly positive")
    if pivot_to_com_m <= 0.0 or not math.isfinite(pivot_to_com_m):
        raise ValueError("pivot_to_com_m must be finite and strictly positive")
    if gravity <= 0.0 or not math.isfinite(gravity):
        raise ValueError("gravity must be finite and strictly positive")

    t_arr = np.asarray(t, dtype=np.float64)
    th_arr = np.asarray(theta_rad, dtype=np.float64)
    if t_arr.ndim != 1:
        raise ValueError("t must be a 1D array")
    if len(t_arr) < 16:
        raise ValueError("At least 16 samples are required for rigid-body inertia estimation")
    if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(th_arr))):
        raise ValueError("Input arrays must not contain NaN or Inf")
    if np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("Timestamps t must be strictly monotonically increasing")

    def _omega0_sq_to_icom(omega0_sq: float) -> float:
        i_pivot = mass_kg * gravity * pivot_to_com_m / omega0_sq
        i_com = i_pivot - mass_kg * pivot_to_com_m * pivot_to_com_m
        if i_com <= 0.0:
            raise ValueError(
                f"Estimated frequency (omega_0^2={omega0_sq:.4f}) exceeds point-mass pendulum "
                f"bound g/d={gravity / pivot_to_com_m:.4f}, implying non-positive COM inertia ({i_com:.6f})"
            )
        return float(i_com)

    if th_arr.ndim == 1:
        if len(th_arr) != len(t_arr):
            raise ValueError("t and theta_rad must have identical lengths")
        omega0_sq, rmse = _fit_single_axis_omega0_sq(t_arr, th_arr)
        i_com = _omega0_sq_to_icom(omega0_sq)
        diag = (i_com, i_com, i_com)
    elif th_arr.ndim == 2 and th_arr.shape == (len(t_arr), 3):
        icoms: list[float] = []
        rmses: list[float] = []
        for axis_idx in range(3):
            omega0_sq, rmse_i = _fit_single_axis_omega0_sq(t_arr, th_arr[:, axis_idx])
            icoms.append(_omega0_sq_to_icom(omega0_sq))
            rmses.append(rmse_i)
        diag = (icoms[0], icoms[1], icoms[2])
        rmse = float(np.sqrt(np.mean(np.square(rmses))))
    else:
        raise ValueError("theta_rad must have shape (N,) or (N, 3)")

    return InertiaEstimate(
        mass_kg=float(mass_kg),
        com_m=(0.0, 0.0, -float(pivot_to_com_m)),
        diaginertia_kgm2=diag,
        fit_rmse=rmse,
    )
