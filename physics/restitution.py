"""Inverse-physics bounce apex detection and MuJoCo-in-the-loop contact solref optimization."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import median_filter
from scipy.optimize import brentq, least_squares, minimize, minimize_scalar
from scipy.signal import find_peaks
from scipy.special import huber

from export.mjcf_writer import MJCFBodySpec, write_mjcf


@dataclass(frozen=True)
class ApexProfile:
    """Extracted bounce apexes, clearances, and contact/settling timing from (t, z)."""

    floor_z_m: float
    h0_m: float
    v0_mps: float
    apex_times_s: tuple[float, ...]
    apex_z_m: tuple[float, ...]
    bounce_heights_m: tuple[float, ...]
    impact_times_s: tuple[float, ...]
    settling_time_s: float
    ballistic_restitution: float
    ballistic_restitution_std: float
    ballistic_rmse_m: float
    drag_coeff_m_inv: float = 0.0


@dataclass(frozen=True)
class RestitutionEstimate:
    """Estimated restitution, bounce apex telemetry, and calibrated MuJoCo contact solref."""

    restitution: float
    restitution_std: float
    solref: tuple[float, float]
    n_bounces: int
    fit_rmse_m: float
    apex_z_m: tuple[float, ...] = ()
    bounce_heights_m: tuple[float, ...] = ()
    impact_times_s: tuple[float, ...] = ()
    settling_time_s: float = 0.0
    drag_coeff_m_inv: float = 0.0


_MIN_DAMPRATIO: float = 1e-4
_MAX_DAMPRATIO: float = 100.0


def solref_to_restitution(solref: tuple[float, float]) -> float:
    """Compute analytical normal restitution for MuJoCo's unilateral spring-damper contact law.

    Used to warm-start the headless MuJoCo forward-oracle optimizer and provide instantaneous
    initial estimates before full soft-contact rollout refinement.
    """
    tc, zeta = float(solref[0]), float(solref[1])
    if tc <= 0.0 or zeta < 0.0 or not (math.isfinite(tc) and math.isfinite(zeta)):
        raise ValueError("solref=(timeconst, dampratio) must be finite with timeconst > 0 and dampratio >= 0")
    if zeta == 0.0:
        return 1.0
    delta = zeta - 1.0
    if abs(delta) < 1e-4:
        ln_e = -2.0 - (4.0 / 3.0) * delta + (8.0 / 15.0) * delta**2 - (32.0 / 105.0) * delta**3
        return math.exp(ln_e)
    if zeta < 1.0:
        s = math.sqrt(1.0 - zeta * zeta)
        phi = math.atan2(2.0 * zeta * s, 2.0 * zeta * zeta - 1.0)
        return math.exp(-zeta * phi / s)
    s = math.sqrt(zeta * zeta - 1.0)
    return math.exp(-2.0 * zeta * math.log(zeta + s) / s)


def restitution_to_solref(restitution: float, timeconst: float = 0.004) -> tuple[float, float]:
    """Invert the zero-gravity unilateral spring-damper law to ``(timeconst, dampratio)``."""
    if timeconst <= 0.0 or not math.isfinite(timeconst):
        raise ValueError("timeconst must be finite and strictly positive")
    if not math.isfinite(restitution) or not (0.0 <= restitution <= 1.0):
        raise ValueError(f"restitution must be in [0, 1], got {restitution}")

    e_hi = solref_to_restitution((timeconst, _MIN_DAMPRATIO))
    e_lo = solref_to_restitution((timeconst, _MAX_DAMPRATIO))
    if restitution >= e_hi:
        return (float(timeconst), _MIN_DAMPRATIO)
    if restitution <= e_lo:
        return (float(timeconst), _MAX_DAMPRATIO)

    zeta = float(
        brentq(
            lambda z: solref_to_restitution((timeconst, z)) - restitution,
            _MIN_DAMPRATIO,
            _MAX_DAMPRATIO,
            xtol=1e-12,
        )
    )
    return (float(timeconst), zeta)


def drag_coeff_to_mujoco_density(
    drag_coeff_m_inv: float,
    mass_kg: float,
    diaginertia: tuple[float, float, float],
) -> float:
    """Map vertical quadratic drag ``k_d`` [1/m] to MuJoCo ``<option density>`` [kg/m^3].

    MuJoCo's inertia-box fluid model applies ``F_z = -0.5 * density * b_x * b_y * v_z * |v_z|``
    where ``b_x = sqrt(6 * (I_y + I_z - I_x) / m)`` and ``b_y = sqrt(6 * (I_x + I_z - I_y) / m)``.
    For a uniform sphere (``I = 0.4 * m * r^2``), ``b_x * b_y = 2.4 * r^2``, giving
    ``density = 5 * m * k_d / (6 * r^2)``.
    """
    if drag_coeff_m_inv < 0.0 or not math.isfinite(drag_coeff_m_inv):
        raise ValueError("drag_coeff_m_inv must be finite and non-negative")
    if mass_kg <= 0.0 or not math.isfinite(mass_kg):
        raise ValueError("mass_kg must be finite and strictly positive")
    if drag_coeff_m_inv == 0.0:
        return 0.0
    ix, iy, iz = (float(diaginertia[0]), float(diaginertia[1]), float(diaginertia[2]))
    bx_sq = 6.0 * (iy + iz - ix) / mass_kg
    by_sq = 6.0 * (ix + iz - iy) / mass_kg
    if bx_sq <= 0.0 or by_sq <= 0.0:
        raise ValueError("diaginertia violates rigid-body triangle inequality for inertia-box area")
    area_box = math.sqrt(bx_sq * by_sq)
    return float(2.0 * mass_kg * drag_coeff_m_inv / area_box)


def ballistic_drag_state(
    tau: NDArray[np.float64] | float,
    z0: float,
    v0: float,
    gravity: float,
    drag_coeff: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact closed-form solution ``(z(tau), v(tau))`` to ``z'' = -g - k_d * z' * |z'|``.

    Smoothly handles ascending, descending, apex-crossing, and negative ``tau`` extrapolation,
    reducing identically to the vacuum parabola as ``drag_coeff -> 0``.
    """
    tau_arr = np.atleast_1d(np.asarray(tau, dtype=np.float64))
    if drag_coeff <= 1e-8:
        z_out = z0 + v0 * tau_arr - 0.5 * gravity * tau_arr * tau_arr
        v_out = v0 - gravity * tau_arr
        return z_out, v_out

    vt = math.sqrt(gravity / drag_coeff)
    omega = math.sqrt(gravity * drag_coeff)
    z_out = np.empty_like(tau_arr)
    v_out = np.empty_like(tau_arr)

    if v0 >= 0.0:
        phi0 = math.atan(v0 / vt)
        tau_ap = phi0 / omega
        z_ap = z0 + 0.5 * math.log(1.0 + (v0 / vt) ** 2) / drag_coeff
        asc = tau_arr <= tau_ap
        if np.any(asc):
            ang = np.clip(phi0 - omega * tau_arr[asc], -0.499 * math.pi, 0.499 * math.pi)
            v_out[asc] = vt * np.tan(ang)
            z_out[asc] = z0 + np.log(np.cos(ang) / math.cos(phi0)) / drag_coeff
        if np.any(~asc):
            s = omega * (tau_arr[~asc] - tau_ap)
            v_out[~asc] = -vt * np.tanh(s)
            z_out[~asc] = z_ap - (np.logaddexp(s, -s) - math.log(2.0)) / drag_coeff
    else:
        u0 = abs(v0) / vt
        if u0 < 1.0 - 1e-9:
            alpha0 = math.atanh(u0)
            tau_ap = -alpha0 / omega
            z_ap = z0 - 0.5 * math.log(max(1e-12, 1.0 - u0 * u0)) / drag_coeff
            asc = tau_arr < tau_ap
        else:
            tau_ap = -float("inf")
            z_ap = z0
            asc = np.zeros_like(tau_arr, dtype=bool)
        if np.any(asc):
            ang = np.clip(omega * (tau_ap - tau_arr[asc]), 0.0, 0.499 * math.pi)
            v_out[asc] = vt * np.tan(ang)
            z_out[asc] = z_ap + np.log(np.cos(ang)) / drag_coeff
        if np.any(~asc):
            s = omega * tau_arr[~asc]
            # Numerically stable log(cosh(s) + u0 * sinh(s)) for all s and u0 >= 0
            abs_s = np.abs(s)
            sgn_s = np.where(s >= 0.0, 1.0, -1.0)
            e_neg = np.exp(-2.0 * abs_s)
            num_term = np.maximum(1e-12, 0.5 * (1.0 + e_neg) + 0.5 * u0 * sgn_s * (1.0 - e_neg))
            log_arg = abs_s + np.log(num_term)
            z_out[~asc] = z0 - log_arg / drag_coeff
            v_num = sgn_s * (1.0 - e_neg) + u0 * (1.0 + e_neg)
            v_den = (1.0 + e_neg) + u0 * sgn_s * (1.0 - e_neg)
            v_out[~asc] = -vt * (v_num / np.maximum(1e-12, v_den))

    return z_out, v_out


def _fit_ballistic_arc(
    t_seg: NDArray[np.float64],
    z_seg: NDArray[np.float64],
    gravity: float,
    drag_coeff: float = 0.0,
) -> tuple[float, float, float, NDArray[np.float64]]:
    """Robustly fit vertical ballistic arc with optional quadratic aerodynamic drag ``k_d``."""
    t0 = float(t_seg[0])
    dt = t_seg - t0
    y_lin = z_seg + 0.5 * gravity * dt * dt

    p_init = np.polyfit(dt, y_lin, 1)
    if drag_coeff <= 1e-8:
        opt = least_squares(
            lambda p: (p[1] + p[0] * dt) - y_lin,
            p_init,
            loss="soft_l1",
            f_scale=0.008,
        )
        v0 = float(opt.x[0])
        z0 = float(opt.x[1])
        res = z_seg - (z0 + v0 * dt - 0.5 * gravity * dt * dt)
        return t0, v0, z0, res

    opt = least_squares(
        lambda p: ballistic_drag_state(dt, float(p[1]), float(p[0]), gravity, drag_coeff)[0] - z_seg,
        p_init,
        loss="soft_l1",
        f_scale=0.008,
        max_nfev=60,
    )
    v0 = float(opt.x[0])
    z0 = float(opt.x[1])
    z_pred, _ = ballistic_drag_state(dt, z0, v0, gravity, drag_coeff)
    return t0, v0, z0, z_seg - z_pred


def detect_bounce_apexes(
    t: NDArray[np.float64],
    z_m: NDArray[np.float64],
    *,
    gravity: float = 9.81,
    drag_coeff: float | None = None,
    estimate_drag: bool = False,
) -> ApexProfile:
    """Extract sub-frame bounce apex heights h_1, h_2, ..., impact times, and settling time.

    Optionally models quadratic aerodynamic drag ``z'' = -g - k_d * z' * |z'|`` either with a
    known ``drag_coeff`` [1/m] or by estimating ``k_d`` jointly across all ballistic arcs with
    BIC parsimony selection when ``estimate_drag=True``.
    """
    if gravity <= 0.0 or not math.isfinite(gravity):
        raise ValueError("gravity must be finite and strictly positive")
    if drag_coeff is not None and (drag_coeff < 0.0 or not math.isfinite(drag_coeff)):
        raise ValueError("drag_coeff must be finite and non-negative when provided")

    t_arr = np.asarray(t, dtype=np.float64)
    z_arr = np.asarray(z_m, dtype=np.float64)
    if t_arr.ndim != 1 or z_arr.ndim != 1:
        raise ValueError("t and z_m must be 1D arrays")
    if len(t_arr) != len(z_arr):
        raise ValueError("t and z_m must have identical lengths")
    if len(t_arr) < 8:
        raise ValueError("At least 8 samples are required for vertical bounce analysis")
    if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(z_arr))):
        raise ValueError("Input arrays must not contain NaN or Inf")
    dt_steps = np.diff(t_arr)
    if np.any(dt_steps <= 0.0):
        raise ValueError("Timestamps t must be strictly monotonically increasing")

    median_dt = float(np.median(dt_steps))
    fps_est = 1.0 / median_dt

    # Resample onto a uniform grid solely to estimate sensor noise via 3rd differences
    t_unif = np.linspace(float(t_arr[0]), float(t_arr[-1]), len(t_arr))
    d3z = np.diff(np.interp(t_unif, t_arr, z_arr), n=3)
    sigma_z = float(np.median(np.abs(d3z))) * (1.4826 / math.sqrt(20.0))

    z_med = median_filter(z_arr, size=min(3, len(z_arr)))

    # Estimate floor z_floor accurately from settled tail if present, else low percentile
    n_tail = max(6, len(z_arr) // 5)
    tail_med = float(np.median(z_med[-n_tail:]))
    tail_mad = float(np.median(np.abs(z_arr[-n_tail:] - tail_med))) * 1.4826
    if tail_mad <= max(0.004, 2.8 * sigma_z) and tail_med < float(np.max(z_med)) - 0.03:
        z_floor = tail_med
    else:
        z_floor = float(np.percentile(z_med, 4))

    z_span = float(np.max(z_med) - z_floor)
    if z_span < max(0.03, 5.0 * sigma_z):
        raise ValueError("Vertical motion span is too small to observe drop/bounce dynamics")

    min_apex_above_floor = max(0.011, 3.8 * sigma_z)
    v_max = math.sqrt(2.0 * gravity * z_span)
    max_neighbor_height = z_floor + max(0.06, 2.4 * v_max * median_dt)

    min_dist = max(3, int(round(0.05 * fps_est)))
    raw_troughs, _ = find_peaks(
        -z_arr,
        distance=min_dist,
        prominence=max(0.005, 2.6 * sigma_z),
    )
    candidate_troughs = [
        int(idx)
        for idx in raw_troughs
        if z_arr[idx] <= z_floor + max(0.20 * z_span, 3.5 * sigma_z)
        and 0 < idx < len(z_arr) - 1
        and max(float(z_arr[idx - 1]), float(z_arr[idx + 1])) <= max_neighbor_height
    ]

    valid_troughs: list[int] = []
    prev_idx = 0
    for tr_idx in candidate_troughs:
        seg_before = z_med[prev_idx : tr_idx + 1]
        if len(seg_before) >= 3 and float(np.max(seg_before)) >= z_floor + min_apex_above_floor:
            valid_troughs.append(tr_idx)
            prev_idx = tr_idx

    while valid_troughs:
        last_tr = valid_troughs[-1]
        after = z_med[last_tr:]
        if len(after) >= 3 and float(np.max(after)) >= z_floor + min_apex_above_floor:
            break
        valid_troughs.pop()

    troughs = np.asarray(valid_troughs, dtype=int)

    # Purely inelastic (dead) drop check
    if len(troughs) == 0:
        above_floor = np.where(z_med > z_floor + max(0.02, 0.05 * z_span, 4.0 * sigma_z))[0]
        if len(above_floor) >= 4 and int(above_floor[-1]) < len(t_arr) - 4:
            peak0 = int(np.argmax(z_med[: int(above_floor[-1]) + 1]))
            below = np.where(z_med[peak0:] <= z_floor + max(0.015, 3.0 * sigma_z))[0]
            fall_end = peak0 + int(below[0]) - 1 if len(below) > 0 else int(above_floor[-1])
            if fall_end >= 4:
                t0_f, v0_f, z0_f, res_fall = _fit_ballistic_arc(
                    t_arr[:fall_end], z_arr[:fall_end], gravity
                )
                rest_std = float(np.median(np.abs(z_med[fall_end + 2 :] - z_floor))) * 1.4826
                fall_rmse = float(np.sqrt(np.mean(res_fall**2)))
                if fall_rmse < max(0.03, 0.05 * z_span) and rest_std < max(0.02, 4.0 * sigma_z):
                    t_imp = float(t_arr[min(len(t_arr) - 1, fall_end + 1)])
                    dt_shift = float(t_arr[0]) - t0_f
                    h0_init = z0_f + v0_f * dt_shift - 0.5 * gravity * dt_shift * dt_shift
                    v0_init = v0_f - gravity * dt_shift
                    return ApexProfile(
                        floor_z_m=max(0.005, z_floor),
                        h0_m=h0_init,
                        v0_mps=v0_init,
                        apex_times_s=(),
                        apex_z_m=(),
                        bounce_heights_m=(),
                        impact_times_s=(t_imp,),
                        settling_time_s=t_imp,
                        ballistic_restitution=0.0,
                        ballistic_restitution_std=0.0,
                        ballistic_rmse_m=fall_rmse,
                    )
        raise ValueError("No floor impact and rebound detected in vertical trajectory")

    boundaries = [0, *troughs.tolist(), len(t_arr) - 1]
    seg_slices: list[tuple[int, int, int]] = []
    settling_time = float(t_arr[-1])

    for seg_idx in range(len(boundaries) - 1):
        s_i = boundaries[seg_idx] + (1 if seg_idx > 0 else 0)
        e_i = boundaries[seg_idx + 1] - (1 if seg_idx < len(boundaries) - 2 else 0)
        if e_i - s_i + 1 < 3:
            continue

        if seg_idx == len(boundaries) - 2:
            seg_med = z_med[s_i : e_i + 1]
            rel_peak = int(np.argmax(seg_med))
            floor_thresh = z_floor + max(0.008, 2.5 * sigma_z)
            after_peak = np.where(seg_med[rel_peak:] <= floor_thresh)[0]
            if len(after_peak) > 0:
                land_rel = rel_peak + int(after_peak[0])
                settling_time = float(t_arr[min(len(t_arr) - 1, s_i + land_rel)])
                e_i = s_i + max(0, land_rel - 1)

        if e_i - s_i + 1 < 3:
            continue
        seg_slices.append((seg_idx, s_i, e_i))

    # Resolve global quadratic drag coefficient k_d [1/m]
    if drag_coeff is not None:
        kd_fit = float(drag_coeff)
    elif estimate_drag and len(seg_slices) > 0:
        def _joint_drag_rss(kd_val: float) -> float:
            total = 0.0
            for _, s_i, e_i in seg_slices:
                _, _, _, r_seg = _fit_ballistic_arc(
                    t_arr[s_i : e_i + 1], z_arr[s_i : e_i + 1], gravity, drag_coeff=kd_val
                )
                total += float(np.sum(r_seg * r_seg))
            return total

        rss_zero = _joint_drag_rss(0.0)
        n_total = sum(e_i - s_i + 1 for _, s_i, e_i in seg_slices)
        opt_kd = minimize_scalar(
            _joint_drag_rss,
            bounds=(0.0, 2.0),
            method="bounded",
            options={"xatol": 1e-3, "maxiter": 25},
        )
        kd_cand = float(opt_kd.x)
        rss_cand = float(opt_kd.fun)
        if (
            kd_cand >= 0.015
            and rss_zero > 1e-12
            and rss_cand < rss_zero
            and (n_total * math.log(max(rss_cand, 1e-15) / rss_zero) + math.log(max(n_total, 2)) <= -6.0)
        ):
            kd_fit = kd_cand
        else:
            kd_fit = 0.0
    else:
        kd_fit = 0.0

    arcs: dict[int, tuple[float, float, float, NDArray[np.float64], int, int]] = {}
    inlier_residuals: list[NDArray[np.float64]] = []
    for seg_idx, s_i, e_i in seg_slices:
        t_seg = t_arr[s_i : e_i + 1]
        z_seg = z_arr[s_i : e_i + 1]
        t0, v0, z0, res = _fit_ballistic_arc(t_seg, z_seg, gravity, drag_coeff=kd_fit)
        med_abs = float(np.median(np.abs(res))) * 1.4826
        inliers = res[np.abs(res) <= max(0.015, 4.0 * med_abs)]
        seg_rmse = (
            float(np.sqrt(np.mean(inliers**2)))
            if len(inliers) > 0
            else float(np.sqrt(np.mean(res**2)))
        )

        if seg_rmse <= max(0.04, 0.08 * z_span):
            arcs[seg_idx] = (t0, v0, z0, inliers if len(inliers) > 0 else res, s_i, e_i)
            inlier_residuals.append(inliers if len(inliers) > 0 else res)

    if 0 in arcs:
        t0_0, v0_0, z0_0, _, _, _ = arcs[0]
        dt0 = float(t_arr[0]) - t0_0
        z0_arr, v0_arr = ballistic_drag_state(dt0, z0_0, v0_0, gravity, kd_fit)
        h0_est = float(z0_arr[0])
        v0_est = float(v0_arr[0])
    else:
        h0_est = float(z_med[0])
        v0_est = 0.0

    restitutions: list[float] = []
    weights: list[float] = []
    impact_times: list[float] = []
    apex_times: list[float] = []
    apex_zs: list[float] = []
    max_shift = 2.0 * median_dt

    for k, tr_idx in enumerate(troughs):
        left = arcs.get(k)
        right = arcs.get(k + 1)
        if left is None or right is None:
            continue

        tL, vL0, zL0, _, _, _ = left
        tR, vR0, zR0, _, sR, eR = right
        tb = float(t_arr[tr_idx])

        zL_arr, vL_arr = ballistic_drag_state(tb - tL, zL0, vL0, gravity, kd_fit)
        cL, vL = float(zL_arr[0]), float(vL_arr[0])

        zR_arr, vR_arr = ballistic_drag_state(tb - tR, zR0, vR0, gravity, kd_fit)
        cR, vR = float(zR_arr[0]), float(vR_arr[0])

        if vL >= -1e-3 or vR <= 1e-3:
            continue

        tau_imp = float(np.clip(-(cR - cL) / (vR - vL), -max_shift, max_shift))
        t_imp_k = tb + tau_imp
        _, v_in_arr = ballistic_drag_state(t_imp_k - tL, zL0, vL0, gravity, kd_fit)
        _, v_out_arr = ballistic_drag_state(t_imp_k - tR, zR0, vR0, gravity, kd_fit)
        v_in = float(v_in_arr[0])
        v_out = float(v_out_arr[0])
        if v_in >= -1e-3 or v_out <= 0.0:
            continue

        e_k = -v_out / v_in
        if e_k > 1.05:
            raise ValueError(f"Unphysical super-elastic bounce detected (e={e_k:.3f} > 1.0)")

        restitutions.append(float(np.clip(e_k, 0.0, 1.0)))
        weights.append(float(v_in * v_in))
        impact_times.append(t_imp_k)

        # Sub-frame apex of post-impact arc k+1 (exact for both vacuum and quadratic drag)
        if kd_fit <= 1e-8:
            t_ap = float(np.clip(tR + vR0 / gravity, t_arr[sR], t_arr[eR]))
        else:
            vt = math.sqrt(gravity / kd_fit)
            omega = math.sqrt(gravity * kd_fit)
            if vR0 >= 0.0:
                tau_ap_rel = math.atan(vR0 / vt) / omega
            else:
                tau_ap_rel = -math.atanh(min(0.999, abs(vR0) / vt)) / omega
            t_ap = float(np.clip(tR + tau_ap_rel, t_arr[sR], t_arr[eR]))
        z_ap_arr, _ = ballistic_drag_state(t_ap - tR, zR0, vR0, gravity, kd_fit)
        apex_times.append(t_ap)
        apex_zs.append(float(z_ap_arr[0]))

    if not restitutions:
        raise ValueError("Failed to reconstruct valid pre/post-impact ballistic arcs")

    w_arr = np.asarray(weights, dtype=np.float64)
    e_arr = np.asarray(restitutions, dtype=np.float64)
    e_mean = float(np.sum(w_arr * e_arr) / np.sum(w_arr))
    e_std = float(np.std(e_arr)) if len(e_arr) > 1 else 0.0
    all_res = np.concatenate(inlier_residuals)
    overall_rmse = float(np.sqrt(np.mean(all_res**2)))

    floor_clean = max(0.005, z_floor)
    bounce_heights = tuple(max(0.0, z_ap - floor_clean) for z_ap in apex_zs)

    return ApexProfile(
        floor_z_m=floor_clean,
        h0_m=h0_est,
        v0_mps=v0_est,
        apex_times_s=tuple(apex_times),
        apex_z_m=tuple(apex_zs),
        bounce_heights_m=bounce_heights,
        impact_times_s=tuple(impact_times),
        settling_time_s=settling_time,
        ballistic_restitution=e_mean,
        ballistic_restitution_std=e_std,
        ballistic_rmse_m=overall_rmse,
        drag_coeff_m_inv=kd_fit,
    )


def _optimize_solref_with_mujoco_oracle(
    t_arr: NDArray[np.float64],
    z_arr: NDArray[np.float64],
    profile: ApexProfile,
    *,
    gravity: float,
    fixed_timeconst: float | None,
    timeconst_bounds: tuple[float, float],
    dampratio_bounds: tuple[float, float],
    solimp: tuple[float, float, float],
) -> tuple[tuple[float, float], float]:
    """Bounded inverse optimizer using headless MuJoCo rollouts as exact forward oracle."""
    t_start = float(t_arr[0])
    t_end = min(float(t_arr[-1]), profile.settling_time_s + 0.15)

    mask = t_arr <= t_end
    if int(np.sum(mask)) < 8:
        mask = np.ones(len(t_arr), dtype=bool)

    t_act = t_arr[mask]
    z_act = z_arr[mask]

    z_start = max(profile.floor_z_m + 1e-4, profile.h0_m)
    v_start = profile.v0_mps

    # Fine simulation timestep (1/12000 s) resolves stiff soft-contact dynamics without overshoot
    dt_sim = 1.0 / 12000.0
    radius = profile.floor_z_m
    mass = 0.2
    inertia = 0.4 * mass * radius * radius
    density_mj = drag_coeff_to_mujoco_density(
        profile.drag_coeff_m_inv, mass, (inertia, inertia, inertia)
    )
    spec = MJCFBodySpec(
        name="oracle_body",
        geom_type="sphere",
        size=(radius,),
        mass=mass,
        diaginertia=(inertia, inertia, inertia),
        solref=(0.004, 0.25),
        solimp=solimp,
        density=density_mj,
        initial_pos=(0.0, 0.0, z_start),
        gravity=(0.0, 0.0, -gravity),
        timestep=dt_sim,
    )
    model = mujoco.MjModel.from_xml_string(write_mjcf(spec, include_ground=True))
    data = mujoco.MjData(model)
    body_id = 1

    step_targets = np.round((t_act - t_start) / dt_sim).astype(int)

    win_bounds: list[tuple[int, int]] = []
    win_edges = [*profile.impact_times_s, profile.settling_time_s + 0.02]
    for k in range(len(profile.apex_z_m)):
        w_lo = int(np.searchsorted(t_act, win_edges[k], side="left"))
        w_hi = int(np.searchsorted(t_act, win_edges[k + 1], side="right"))
        if w_hi - w_lo >= 2:
            win_bounds.append((w_lo, w_hi))

    target_apexes = np.asarray(profile.apex_z_m[: len(win_bounds)], dtype=np.float64)
    huber_delta = max(0.006, 2.5 * max(profile.ballistic_rmse_m, 0.001))

    def _rollout(tc: float, dr: float) -> NDArray[np.float64]:
        model.geom_solref[:, 0] = tc
        model.geom_solref[:, 1] = dr
        mujoco.mj_resetData(model, data)
        data.qpos[2] = z_start
        data.qvel[2] = v_start
        mujoco.mj_forward(model, data)

        z_sim = np.empty(len(t_act), dtype=np.float64)
        cur_step = 0
        for idx, tgt in enumerate(step_targets):
            n_adv = int(tgt) - cur_step
            if n_adv > 0:
                mujoco.mj_step(model, data, nstep=n_adv)
                cur_step = int(tgt)
            z_sim[idx] = float(data.xpos[body_id, 2])
        return z_sim

    def _loss(tc: float, dr: float) -> float:
        z_sim = _rollout(tc, dr)
        traj_term = float(np.mean(huber(huber_delta, z_sim - z_act)))
        if len(win_bounds) == 0:
            return traj_term

        sim_apexes = np.empty(len(win_bounds), dtype=np.float64)
        for k, (w_lo, w_hi) in enumerate(win_bounds):
            seg = z_sim[w_lo:w_hi]
            pk = int(np.argmax(seg))
            if 0 < pk < len(seg) - 1:
                y0, y1, y2 = float(seg[pk - 1]), float(seg[pk]), float(seg[pk + 1])
                denom = 2.0 * (y0 - 2.0 * y1 + y2)
                if denom < -1e-9:
                    sim_apexes[k] = y1 - ((y2 - y0) ** 2) / (4.0 * denom)
                else:
                    sim_apexes[k] = y1
            else:
                sim_apexes[k] = float(seg[pk])

        # Relative multi-bounce apex error ensures later lower bounces are weighted equally
        rel_apex_mse = float(np.mean(((sim_apexes - target_apexes) / np.maximum(target_apexes, 0.02)) ** 2))
        return traj_term + 0.05 * rel_apex_mse

    _, dr_warm = restitution_to_solref(profile.ballistic_restitution, fixed_timeconst or 0.004)
    dr_warm = float(np.clip(dr_warm, dampratio_bounds[0], dampratio_bounds[1]))

    if fixed_timeconst is not None:
        tc_val = float(fixed_timeconst)
        lo_dr = max(dampratio_bounds[0], dr_warm * 0.55)
        hi_dr = min(dampratio_bounds[1], max(dr_warm * 1.65, dr_warm + 0.25))
        opt_1d = minimize(
            lambda x: _loss(tc_val, float(x[0])),
            x0=np.array([dr_warm]),
            method="Nelder-Mead",
            bounds=[(lo_dr, hi_dr)],
            options={"maxfev": 28, "xatol": 5e-4, "fatol": 1e-7},
        )
        best_solref = (tc_val, float(opt_1d.x[0]))
    else:
        tc_lo, tc_hi = timeconst_bounds
        dr_lo, dr_hi = dampratio_bounds
        tc_seeds = [
            tc_c for tc_c in (0.004, 0.008, 0.014) if tc_lo <= tc_c <= tc_hi
        ] or [0.5 * (tc_lo + tc_hi)]
        dr_seeds = [float(np.clip(dr_warm * s, dr_lo, dr_hi)) for s in (0.92, 1.0, 1.10)]
        best_init = min(
            ((tc_c, dr_c) for tc_c in tc_seeds for dr_c in dr_seeds),
            key=lambda p: _loss(p[0], p[1]),
        )
        opt_2d = minimize(
            lambda p: _loss(float(p[0]), float(p[1])),
            x0=np.asarray(best_init, dtype=np.float64),
            method="Nelder-Mead",
            bounds=[(tc_lo, tc_hi), (dr_lo, dr_hi)],
            options={"maxfev": 42, "xatol": 4e-4, "fatol": 1e-7},
        )
        best_solref = (float(opt_2d.x[0]), float(opt_2d.x[1]))

    return best_solref, profile.ballistic_rmse_m


def estimate_vertical_restitution(
    t: NDArray[np.float64],
    z_m: NDArray[np.float64],
    *,
    gravity: float = 9.81,
    solref_timeconst: float | None = None,
    timeconst_bounds: tuple[float, float] = (0.002, 0.030),
    dampratio_bounds: tuple[float, float] = (0.02, 5.0),
    solimp: tuple[float, float, float] = (0.95, 0.99, 0.001),
    use_mujoco_oracle: bool = True,
    drag_coeff: float | None = None,
    estimate_drag: bool = False,
) -> RestitutionEstimate:
    """Identify bounce restitution and MuJoCo ``solref`` from a vertical drop/bounce.

    First extracts sub-frame bounce apexes ``h_1, h_2, ...``, optional quadratic aerodynamic
    drag ``k_d`` [1/m], and contact/settling timing, then runs a bounded ``scipy.optimize``
    search with headless MuJoCo rollouts as the exact forward soft-contact oracle to find
    ``solref = (timeconst, dampratio)`` minimizing multi-bounce apex and trajectory error.
    """
    if solref_timeconst is not None and (
        not math.isfinite(solref_timeconst) or solref_timeconst <= 0.0
    ):
        raise ValueError("solref_timeconst must be finite and strictly positive when provided")

    t_arr = np.asarray(t, dtype=np.float64)
    z_arr = np.asarray(z_m, dtype=np.float64)
    profile = detect_bounce_apexes(
        t_arr, z_arr, gravity=gravity, drag_coeff=drag_coeff, estimate_drag=estimate_drag
    )

    if len(profile.apex_z_m) == 0:
        tc_dead = float(solref_timeconst) if solref_timeconst is not None else 0.004
        return RestitutionEstimate(
            restitution=0.0,
            restitution_std=0.0,
            solref=restitution_to_solref(0.0, tc_dead),
            n_bounces=len(profile.impact_times_s),
            fit_rmse_m=profile.ballistic_rmse_m,
            apex_z_m=(),
            bounce_heights_m=(),
            impact_times_s=profile.impact_times_s,
            settling_time_s=profile.settling_time_s,
            drag_coeff_m_inv=profile.drag_coeff_m_inv,
        )

    if use_mujoco_oracle:
        solref_opt, rmse_opt = _optimize_solref_with_mujoco_oracle(
            t_arr,
            z_arr,
            profile,
            gravity=gravity,
            fixed_timeconst=solref_timeconst,
            timeconst_bounds=timeconst_bounds,
            dampratio_bounds=dampratio_bounds,
            solimp=solimp,
        )
    else:
        tc_fallback = float(solref_timeconst) if solref_timeconst is not None else 0.004
        solref_opt = restitution_to_solref(profile.ballistic_restitution, tc_fallback)
        rmse_opt = profile.ballistic_rmse_m

    return RestitutionEstimate(
        restitution=profile.ballistic_restitution,
        restitution_std=profile.ballistic_restitution_std,
        solref=solref_opt,
        n_bounces=len(profile.apex_z_m),
        fit_rmse_m=rmse_opt,
        apex_z_m=profile.apex_z_m,
        bounce_heights_m=profile.bounce_heights_m,
        impact_times_s=profile.impact_times_s,
        settling_time_s=profile.settling_time_s,
        drag_coeff_m_inv=profile.drag_coeff_m_inv,
    )
