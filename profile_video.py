"""End-to-end CLI for profiling real phone videos into calibrated MuJoCo MJCF assets.

Subcommands:
  generate-marker  Create an exact-scale printable ArUco calibration sheet (.png + .pdf).
  run              Track a real phone video, fit physics, export MJCF .xml, Sim-vs-Real
                   overlay plot, and an annotated debug video showing tracking + telemetry.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
import numpy as np
from numpy.typing import NDArray

from export.mjcf_writer import MJCFBodySpec, write_mjcf
from export.verify_overlay import verify_sim_vs_real
from physics.diagnostics import diagnose_planar_motion
from physics.friction import estimate_flat_surface_friction, estimate_inclined_plane_friction
from physics.inertia import compute_primitive_inertia
from physics.oblique import estimate_oblique_contact
from physics.restitution import (
    detect_bounce_apexes,
    drag_coeff_to_mujoco_density,
    estimate_vertical_restitution,
)
from tracker.aruco_calib import FrameCalibration, calibrate_frame
from tracker.motion_track import track_frames
from tracker.plane_calib import (
    FloorPlaneCalibration,
    approximate_intrinsics,
    calibrate_plane_from_aruco,
    project_pixels_to_plane,
)


def generate_printable_marker(
    output_png: str | Path,
    *,
    marker_id: int = 0,
    marker_size_mm: float = 80.0,
    dpi: int = 300,
    also_pdf: bool = True,
) -> tuple[Path, Path | None]:
    """Generate an exact-scale printable ArUco DICT_4X4_50 marker PNG (and optional PDF)."""
    if marker_size_mm <= 10.0:
        raise ValueError("marker_size_mm must exceed 10 mm")

    out_png = Path(output_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    px_per_mm = dpi / 25.4
    marker_px = int(round(marker_size_mm * px_per_mm))
    marker_img = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_px)

    # US Letter / A4 safe canvas: 160 mm x 160 mm with generous white quiet zone + 100 mm scale bar
    canvas_w_mm = max(150.0, marker_size_mm + 60.0)
    canvas_h_mm = max(150.0, marker_size_mm + 70.0)

    fig = Figure(figsize=(canvas_w_mm / 25.4, canvas_h_mm / 25.4), dpi=dpi)
    FigureCanvasAgg(fig)

    # Place marker at exact physical dimensions on the figure
    left = (canvas_w_mm - marker_size_mm) / (2.0 * canvas_w_mm)
    bottom = (canvas_h_mm - marker_size_mm + 10.0) / (2.0 * canvas_h_mm)
    ax_m = fig.add_axes((left, bottom, marker_size_mm / canvas_w_mm, marker_size_mm / canvas_h_mm))
    ax_m.imshow(marker_img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax_m.set_xticks([])
    ax_m.set_yticks([])
    for spine in ax_m.spines.values():
        spine.set_visible(False)

    # Add 100 mm verification ruler bar below the marker to verify 100% print scaling
    bar_mm = 100.0
    bar_left = (canvas_w_mm - bar_mm) / (2.0 * canvas_w_mm)
    ax_bar = fig.add_axes((bar_left, 0.08, bar_mm / canvas_w_mm, 0.05))
    ax_bar.plot([0.0, 100.0], [0.5, 0.5], color="black", linewidth=2.0)
    for tick_mm in range(0, 101, 10):
        tick_h = 0.35 if tick_mm % 50 == 0 else 0.18
        ax_bar.plot([tick_mm, tick_mm], [0.5 - tick_h, 0.5 + tick_h], color="black", linewidth=1.2)
    ax_bar.set_xlim(0.0, 100.0)
    ax_bar.set_ylim(0.0, 1.0)
    ax_bar.axis("off")

    fig.text(
        0.5,
        0.95,
        f"physics-profiler ArUco Calibration Marker  |  DICT_4X4_50  ID={marker_id}  Size={marker_size_mm:.0f} mm",
        ha="center",
        va="top",
        fontsize=10,
        weight="bold",
    )
    fig.text(
        0.5,
        0.03,
        "Print at 100% / Actual Size (no fit-to-page). Verify bar above measures exactly 100 mm with a ruler.",
        ha="center",
        va="bottom",
        fontsize=8,
    )

    fig.savefig(out_png, dpi=dpi)
    out_pdf: Path | None = None
    if also_pdf:
        out_pdf = out_png.with_suffix(".pdf")
        with PdfPages(out_pdf) as pdf:
            pdf.savefig(fig, dpi=dpi)

    return out_png, out_pdf


def _rotate_frame(frame: NDArray[np.uint8], degrees: int) -> NDArray[np.uint8]:
    if degrees == 0:
        return frame
    if degrees == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if degrees == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported rotation {degrees}; choose from 0, 90, 180, 270")


def _select_roi_interactive(frame: NDArray[np.uint8]) -> tuple[int, int, int, int]:
    """Open an OpenCV drag-box window on a scaled preview frame and return full-res (x, y, w, h)."""
    h, w = frame.shape[:2]
    max_dim = 900.0
    scale = min(1.0, max_dim / max(h, w))
    preview = (
        cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))))
        if scale < 1.0
        else frame.copy()
    )
    win_name = "Drag ROI around drop/ramp zone, then press ENTER (C to cancel)"
    rx, ry, rw, rh = cv2.selectROI(win_name, preview, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(win_name)
    if rw <= 0 or rh <= 0:
        raise ValueError("ROI selection cancelled or empty")
    full_roi = (
        int(round(rx / scale)),
        int(round(ry / scale)),
        int(round(rw / scale)),
        int(round(rh / scale)),
    )
    print(
        f"Selected ROI: --roi {full_roi[0]},{full_roi[1]},{full_roi[2]},{full_roi[3]}",
        file=sys.stderr,
    )
    return full_roi


def _auto_trim_drop_frames(
    track_frames_list: list[NDArray[np.uint8]],
    fps: float,
    *,
    threshold: int,
    min_area_px: float,
) -> tuple[int, int]:
    """Automatically locate [start_idx, end_idx] of the active drop+bounce window inside an ROI.

    Skips idle pre-release frames and post-settling pickup frames by detecting the largest
    downward free-fall segment leading into the primary floor impact and walking forward
    until the ball settles on the floor.
    """
    from scipy.signal import find_peaks

    traj = track_frames(
        track_frames_list,
        fps=fps,
        pixels_per_meter=1.0,
        threshold=threshold,
        min_area_px=min_area_px,
    )
    f_idxs = np.round(traj.t * fps).astype(int)
    y_px = traj.y_m  # +y up in pixels
    y_floor = float(np.percentile(y_px, 10))
    y_span = float(np.max(y_px) - y_floor)
    if y_span < 30.0:
        return 0, len(track_frames_list)

    # Locate first prominent floor impact trough following a high drop
    min_dist = max(4, int(round(0.06 * fps)))
    troughs, _ = find_peaks(-y_px, distance=min_dist, prominence=max(12.0, 0.04 * y_span))
    floor_troughs = [int(i) for i in troughs if y_px[i] <= y_floor + 0.25 * y_span]

    if not floor_troughs:
        return 0, len(track_frames_list)

    # Identify real physical bounce arcs between consecutive troughs via parabolic gravity fit
    # (R^2 > 0.90 and strong downward curvature p[0] < -200 px/s^2). Random pre-release noise fails this.
    lookback = max(6, int(round(0.8 * fps)))
    bounce_pairs: list[tuple[int, int]] = []
    for idx_t in range(len(floor_troughs) - 1):
        k0, k1 = floor_troughs[idx_t], floor_troughs[idx_t + 1]
        if k1 - k0 < 6:
            continue
        dt_arc = traj.t[k0 + 1 : k1] - traj.t[k0 + 1]
        y_arc = y_px[k0 + 1 : k1]
        if len(dt_arc) < 5 or float(np.ptp(y_arc)) < max(12.0, 0.03 * y_span):
            continue
        p = np.polyfit(dt_arc, y_arc, 2)
        if p[0] >= -200.0:
            continue
        y_pred = np.polyval(p, dt_arc)
        ss_res = float(np.sum((y_arc - y_pred) ** 2))
        ss_tot = float(np.sum((y_arc - np.mean(y_arc)) ** 2))
        if ss_tot > 0.0 and (1.0 - ss_res / ss_tot) > 0.90:
            bounce_pairs.append((k0, k1))

    if bounce_pairs:
        first_imp_k = bounce_pairs[0][0]
        last_imp_k = bounce_pairs[-1][1]
    else:
        first_imp_k = floor_troughs[0]
        last_imp_k = floor_troughs[-1]

    # Walk BACKWARD from first_imp_k up the falling curve until motion flattens at release
    start_k = first_imp_k
    flat_count = 0
    while start_k > 0 and (first_imp_k - start_k) < lookback:
        step_up = float(y_px[start_k - 1] - y_px[start_k])
        if step_up > max(2.5, 0.008 * y_span):
            start_k -= 1
            flat_count = 0
        else:
            flat_count += 1
            if flat_count >= 2:
                break
            start_k -= 1
    while start_k + 1 < first_imp_k and float(y_px[start_k] - y_px[start_k + 1]) < max(2.5, 0.008 * y_span):
        start_k += 1

    end_f = min(len(track_frames_list), int(f_idxs[last_imp_k]) + int(round(0.20 * fps)))
    start_f = max(0, int(f_idxs[start_k]))
    if end_f - start_f < 12:
        return 0, len(track_frames_list)
    return start_f, end_f


def _parse_roi(roi_str: str | None) -> tuple[int, int, int, int] | None:
    if roi_str is None:
        return None
    parts = [int(v.strip()) for v in roi_str.split(",")]
    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
        raise ValueError("--roi must be 'x,y,w,h' with positive width and height")
    return (parts[0], parts[1], parts[2], parts[3])


def _read_video_segment(
    video_path: Path,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    fps_override: float | None = None,
    rotate_deg: int = 0,
) -> tuple[list[NDArray[np.uint8]], NDArray[np.float64], float]:
    """Read BGR frames and timestamps from a video clip, trimming to [start_s, end_s]."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frames: list[NDArray[np.uint8]] = []
    timestamps: list[float] = []
    try:
        meta_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = fps_override if fps_override is not None else meta_fps
        if fps <= 0.0:
            raise ValueError(f"Invalid FPS ({fps}) in {video_path}; pass --fps explicitly")

        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_s = idx / fps
            idx += 1
            if t_s < start_s - 1e-9:
                continue
            if end_s is not None and t_s > end_s + 1e-9:
                break
            frames.append(_rotate_frame(frame, rotate_deg))
            timestamps.append(t_s - start_s)
    finally:
        cap.release()

    if len(frames) < 10:
        raise ValueError(f"Only {len(frames)} frames in selected range [{start_s}, {end_s}]")
    return frames, np.asarray(timestamps, dtype=np.float64), float(fps)


def _write_debug_visuals(
    frames: list[NDArray[np.uint8]],
    fps: float,
    ppm: float,
    roi: tuple[int, int, int, int] | None,
    calibs: list[FrameCalibration | None],
    tracked_uv: dict[int, tuple[float, float]],
    hud_lines: list[str],
    out_video: Path,
    out_keyframes: Path,
    *,
    show_window: bool = False,
) -> None:
    """Render an annotated MP4 debug video and a 6-panel keyframe montage PNG."""
    h, w = frames[0].shape[:2]
    out_video.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video), fourcc, min(fps, 60.0), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open debug VideoWriter at {out_video}")

    trail: list[tuple[int, int]] = []
    key_indices = set(np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int).tolist())
    key_frames_rgb: list[tuple[int, NDArray[np.uint8]]] = []

    try:
        for idx, frame in enumerate(frames):
            vis = frame.copy()

            if roi is not None:
                rx, ry, rw, rh = roi
                cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (0, 220, 255), 2)

            cal = calibs[idx]
            if cal is not None:
                mc = (int(round(cal.center_px[0])), int(round(cal.center_px[1])))
                cv2.circle(vis, mc, 6, (0, 255, 0), 2)
                # Draw detected tilt vector from ArUco center
                vec_len = 45
                ex = int(round(mc[0] + vec_len * math.cos(cal.theta_rad)))
                ey = int(round(mc[1] - vec_len * math.sin(cal.theta_rad)))
                cv2.arrowedLine(vis, mc, (ex, ey), (0, 255, 0), 2, tipLength=0.25)

            if idx in tracked_uv:
                u, v = tracked_uv[idx]
                pt = (int(round(u)), int(round(v)))
                trail.append(pt)
                cv2.drawMarker(vis, pt, (255, 255, 0), cv2.MARKER_CROSS, 18, 2)

            if len(trail) >= 2:
                pts_arr = np.array(trail[-60:], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(vis, [pts_arr], False, (255, 200, 0), 2, lineType=cv2.LINE_AA)

            # Semi-transparent HUD banner
            banner_h = 26 * (len(hud_lines) + 1) + 12
            overlay = vis.copy()
            cv2.rectangle(overlay, (8, 8), (min(w - 8, 540), min(h - 8, 8 + banner_h)), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.65, vis, 0.35, 0.0, vis)

            t_now = idx / fps
            top_line = f"frame {idx:04d} | t={t_now:.3f}s | scale={ppm:.1f} px/m"
            for row, text in enumerate([top_line, *hud_lines]):
                cv2.putText(
                    vis,
                    text,
                    (16, 32 + 24 * row),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )

            writer.write(vis)
            if idx in key_indices:
                key_frames_rgb.append((idx, cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)))

            if show_window:
                cv2.imshow("physics-profiler debug", vis)
                if cv2.waitKey(max(1, int(round(1000.0 / min(fps, 60.0))))) & 0xFF == ord("q"):
                    show_window = False
    finally:
        writer.release()
        if show_window:
            cv2.destroyAllWindows()

    # Save 2x3 keyframe inspection montage
    n_k = len(key_frames_rgb)
    cols = min(3, n_k)
    rows = int(math.ceil(n_k / cols))
    fig = Figure(figsize=(4.5 * cols, 3.4 * rows), dpi=130)
    FigureCanvasAgg(fig)
    for plot_i, (f_idx, rgb) in enumerate(key_frames_rgb, start=1):
        ax = fig.add_subplot(rows, cols, plot_i)
        ax.imshow(rgb)
        ax.set_title(f"Frame {f_idx} (t={f_idx / fps:.2f}s)", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_keyframes)


def _estimate_ppm_from_gravity(
    frames: list[NDArray[np.uint8]],
    fps: float,
    *,
    threshold: int,
    min_area_px: float,
    gravity: float = 9.81,
) -> float:
    """Self-calibrate pixels_per_meter from ballistic free-flight parabolas (a_px = g * ppm).

    Prefers full symmetric bounce arcs (where phone rolling-shutter bias cancels out
    between ascent and descent) weighted by arc duration^3, falling back to the initial
    drop if no full rebound arc is present.
    """
    from scipy.signal import find_peaks

    traj_px = track_frames(
        frames,
        fps=fps,
        pixels_per_meter=1.0,
        threshold=threshold,
        min_area_px=min_area_px,
    )
    t = traj_px.t
    y_px = traj_px.y_m  # +y is upward in pixels

    y_floor = float(np.percentile(y_px, 5))
    y_span = float(np.max(y_px) - y_floor)
    if y_span < 30.0:
        raise ValueError("Vertical pixel drop is too small (< 30 px) for gravity self-calibration")

    min_dist = max(3, int(round(0.05 * fps)))
    raw_troughs, _ = find_peaks(-y_px, distance=min_dist, prominence=max(8.0, 0.015 * y_span))
    troughs = [int(i) for i in raw_troughs if y_px[i] <= y_floor + 0.20 * y_span]

    # Collect full symmetric rebound arcs between consecutive floor bounces
    symmetric_ppms: list[tuple[float, float]] = []
    for k in range(len(troughs) - 1):
        s_i = troughs[k] + 2
        e_i = troughs[k + 1] - 2
        if e_i - s_i + 1 < 6:
            continue
        dt = t[s_i : e_i + 1] - t[s_i]
        p = np.polyfit(dt, y_px[s_i : e_i + 1], 2)
        if p[0] < -10.0:
            ppm_k = float((-2.0 * p[0]) / gravity)
            dur = float(dt[-1])
            symmetric_ppms.append((ppm_k, dur**3))

    if symmetric_ppms:
        w_sum = sum(w for _, w in symmetric_ppms)
        return float(sum(v * w for v, w in symmetric_ppms) / w_sum)

    # Fallback: initial free-fall arc before first impact
    below = np.where(y_px <= y_floor + 0.12 * y_span)[0]
    first_imp = int(below[0]) if len(below) > 0 else len(y_px)
    fall_end = max(6, first_imp - 1)
    peak_idx = int(np.argmax(y_px[:fall_end]))
    start_idx = min(peak_idx + 1, max(0, fall_end - 6))
    if fall_end - start_idx < 5:
        raise ValueError("Need at least 5 free-fall frames before first bounce for gravity self-calibration")

    dt = t[start_idx:fall_end] - t[start_idx]
    pz = np.polyfit(dt, y_px[start_idx:fall_end], 2)
    if pz[0] >= -10.0:
        raise ValueError(f"Could not fit downward free-fall parabola (quad coeff={pz[0]:.2f} px/s^2)")
    return float((-2.0 * pz[0]) / gravity)


def run_video_pipeline(args: argparse.Namespace) -> int:
    """Execute end-to-end video -> tracking -> physics -> MJCF -> overlay -> debug video."""
    video_path = Path(args.video)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or video_path.stem
    roi = _parse_roi(args.roi)

    frames, timestamps, fps = _read_video_segment(
        video_path,
        start_s=args.start_s,
        end_s=args.end_s,
        fps_override=args.fps,
        rotate_deg=args.rotate,
    )

    if args.select_roi and roi is None:
        roi = _select_roi_interactive(frames[len(frames) // 2])

    # Auto-trim active drop+bounce window inside ROI when --auto-trim is enabled
    if args.auto_trim and args.mode == "drop":
        if roi is not None:
            rx_t, ry_t, rw_t, rh_t = roi
            trim_in = [f[ry_t : ry_t + rh_t, rx_t : rx_t + rw_t] for f in frames]
        else:
            trim_in = frames
        s_idx, e_idx = _auto_trim_drop_frames(
            trim_in, fps, threshold=args.threshold, min_area_px=args.min_area
        )
        frames = frames[s_idx:e_idx]
        timestamps = np.arange(len(frames), dtype=np.float64) / fps
        print(
            f"Auto-trimmed active drop window: frames [{s_idx}:{e_idx}] "
            f"({s_idx / fps + args.start_s:.3f}s -> {e_idx / fps + args.start_s:.3f}s)",
            file=sys.stderr,
        )

    # 1. ArUco calibration (scale + ramp tilt angle)
    calibs: list[FrameCalibration | None] = [None] * len(frames)
    if args.marker_size_m is not None:
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        det_params = cv2.aruco.DetectorParameters()
        det_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        detector = cv2.aruco.ArucoDetector(aruco_dict, det_params)
        for i, frame in enumerate(frames):
            calibs[i] = calibrate_frame(
                frame,
                marker_size_m=args.marker_size_m,
                t=float(timestamps[i]),
                target_marker_id=args.marker_id,
                detector=detector,
            )

    # 2. Prepare ROI-cropped frames for tracking
    if roi is not None:
        rx, ry, rw, rh = roi
        track_input = [f[ry : ry + rh, rx : rx + rw] for f in frames]
        roi_h = rh
    else:
        rx, ry = 0, 0
        track_input = frames
        roi_h = frames[0].shape[0]

    valid_cals = [c for c in calibs if c is not None]
    if args.ppm is not None:
        ppm = float(args.ppm)
    elif args.auto_scale_gravity:
        if args.mode != "drop":
            raise ValueError("--auto-scale-gravity is only valid for --mode drop")
        ppm = _estimate_ppm_from_gravity(
            track_input, fps=fps, threshold=args.threshold, min_area_px=args.min_area
        )
    elif valid_cals:
        ppm = float(np.median([c.pixels_per_meter for c in valid_cals]))
    else:
        raise ValueError(
            "No ArUco marker detected and neither --ppm nor --auto-scale-gravity was provided. "
            "Use --auto-scale-gravity (drop mode), --ppm <px/m>, or show a DICT_4X4_50 marker."
        )

    traj = track_frames(
        track_input,
        fps=fps,
        pixels_per_meter=ppm,
        threshold=args.threshold,
        min_area_px=args.min_area,
        source=str(video_path),
    )

    # Map tracked metric coords back to full-frame pixel (u, v) and world (x, z)
    full_h = frames[0].shape[0]
    tracked_uv: dict[int, tuple[float, float]] = {}
    frame_indices = np.round(traj.t * fps).astype(int)
    for k, f_idx in enumerate(frame_indices):
        u_full = rx + float(traj.x_m[k]) * ppm
        v_full = ry + (roi_h - float(traj.y_m[k]) * ppm)
        tracked_uv[int(f_idx)] = (u_full, v_full)

    # Full-frame metric coordinates (+x right, +z up from bottom of full frame)
    t_track = traj.t
    x_world = np.array([tracked_uv[int(i)][0] / ppm for i in frame_indices], dtype=np.float64)
    z_world = np.array([(full_h - tracked_uv[int(i)][1]) / ppm for i in frame_indices], dtype=np.float64)
    traj.save_csv(out_dir / f"{name}_trajectory.csv")

    # 3. Inertia from measured primitive geometry
    if args.geom == "sphere":
        size: tuple[float, ...] = (float(args.radius_m),)
    elif args.geom == "cylinder":
        size = (float(args.radius_m), float(args.half_length_m))
    else:
        bx, by, bz = [float(v) for v in args.box_half_extents.split(",")]
        size = (bx, by, bz)
    inertia = compute_primitive_inertia(args.geom, size, mass_kg=float(args.mass_kg))

    xml_path = out_dir / f"{name}.xml"
    overlay_png = out_dir / f"{name}_overlay.png"
    summary_json = out_dir / f"{name}_summary.json"
    debug_mp4 = out_dir / f"{name}_debug.mp4"
    keyframes_png = out_dir / f"{name}_keyframes.png"

    hud_lines: list[str] = []
    report: dict[str, object] = {
        "mode": args.mode,
        "video": str(video_path),
        "fps": fps,
        "pixels_per_meter": ppm,
        "n_tracked_frames": int(len(t_track)),
        "mass_kg": inertia.mass_kg,
        "diaginertia_kgm2": list(inertia.diaginertia_kgm2),
    }

    # 4. Inverse physics + MJCF export + verification
    if args.mode == "drop":
        # Shift z so floor rests at z = radius_m (matching MuJoCo plane at z = 0)
        z_floor_raw = float(np.percentile(z_world, 5))
        body_half_h = float(size[0] if args.geom == "sphere" else size[-1])
        z_calibrated = z_world - z_floor_raw + body_half_h

        prof = detect_bounce_apexes(t_track, z_calibrated)
        est = estimate_vertical_restitution(
            t_track, z_calibrated, estimate_drag=bool(getattr(args, "estimate_drag", False))
        )
        mj_density = 0.0
        if est.drag_coeff_m_inv > 0.0 and args.geom == "sphere":
            mj_density = drag_coeff_to_mujoco_density(
                est.drag_coeff_m_inv, inertia.mass_kg, float(size[0])
            )
        spec = MJCFBodySpec(
            name=name,
            geom_type=args.geom,
            size=size,
            mass=inertia.mass_kg,
            diaginertia=inertia.diaginertia_kgm2,
            solref=est.solref,
            initial_pos=(0.0, 0.0, float(prof.h0_m)),
            timestep=1.0 / 12000.0,
            density=mj_density,
        )
        write_mjcf(spec, output_path=xml_path)
        overlay = verify_sim_vs_real(
            xml_path,
            t_track,
            z_calibrated,
            output_plot=overlay_png,
            output_summary=summary_json,
            initial_vel=(0.0, 0.0, float(prof.v0_mps)),
        )
        hud_lines = [
            f"mode=drop | e={est.restitution:.3f} | bounces={est.n_bounces} | k_d={est.drag_coeff_m_inv:.3f}/m",
            f"solref=({est.solref[0]:.4f}, {est.solref[1]:.3f}) | Sim-vs-Real RMSE={overlay.rmse_m * 1e3:.1f} mm",
        ]
        report.update(
            {
                "restitution": est.restitution,
                "drag_coeff_m_inv": est.drag_coeff_m_inv,
                "mujoco_density": mj_density,
                "solref": list(est.solref),
                "n_bounces": est.n_bounces,
                "apex_z_m": list(est.apex_z_m),
                "sim_vs_real_rmse_m": overlay.rmse_m,
            }
        )

    elif args.mode == "flat-slide":
        plane_calib: FloorPlaneCalibration | None = None
        plane_aruco_mm = getattr(args, "plane_aruco_mm", None)
        if plane_aruco_mm is not None:
            h0, w0 = frames[0].shape[:2]
            intrinsics = approximate_intrinsics(w0, h0, hfov_deg=float(getattr(args, "hfov_deg", 65.0)))
            plane_calib = calibrate_plane_from_aruco(frames[0], float(plane_aruco_mm) / 1000.0, intrinsics)
        if plane_calib is not None:
            uv_arr = np.array([tracked_uv[int(i)] for i in frame_indices], dtype=np.float64)
            xy_plane = project_pixels_to_plane(uv_arr, plane_calib)
            x_plane, y_plane = xy_plane[:, 0], xy_plane[:, 1]
        else:
            x_plane, y_plane = x_world, z_world

        xy_plane_2d = np.column_stack([x_plane, y_plane])
        f_flat = estimate_flat_surface_friction(t_track, xy_plane_2d)
        diag = diagnose_planar_motion(t_track, xy_plane_2d)
        spec = MJCFBodySpec(
            name=name,
            geom_type=args.geom,
            size=size,
            mass=inertia.mass_kg,
            diaginertia=inertia.diaginertia_kgm2,
            friction=(f_flat.mu_kinetic, 0.005, 0.0001),
            initial_pos=(0.0, 0.0, float(size[-1])),
            cone="elliptic",
        )
        write_mjcf(spec, output_path=xml_path)
        hud_lines = [
            f"mode=flat-slide | mu_k={f_flat.mu_kinetic:.3f} +/- {diag.mu_kinetic_std:.3f} | {diag.mode}",
            f"fit RMSE={f_flat.fit_rmse_m * 1e3:.2f} mm | 3D plane={'YES' if plane_calib is not None else 'NO'}",
        ]
        report.update(
            {
                "mu_kinetic": f_flat.mu_kinetic,
                "mu_kinetic_std": diag.mu_kinetic_std,
                "contact_mode": diag.mode,
                "fit_rmse_m": f_flat.fit_rmse_m,
                "plane_calibrated": plane_calib is not None,
            }
        )

    elif args.mode == "oblique":
        z_floor_raw = float(np.percentile(z_world, 5))
        body_half_h = float(size[0] if args.geom == "sphere" else size[-1])
        z_calibrated = z_world - z_floor_raw + body_half_h
        ob = estimate_oblique_contact(
            t_track,
            x_world,
            z_calibrated,
            radius_m=float(size[0]),
            mass_kg=inertia.mass_kg,
            estimate_drag=bool(getattr(args, "estimate_drag", False)),
        )
        spec = MJCFBodySpec(
            name=name,
            geom_type=args.geom,
            size=size,
            mass=inertia.mass_kg,
            diaginertia=inertia.diaginertia_kgm2,
            solref=ob.solref,
            friction=ob.mjcf_friction,
            condim=6,
            cone="elliptic",
            initial_pos=(0.0, 0.0, float(z_calibrated[0])),
            timestep=1.0 / 2400.0,
        )
        write_mjcf(spec, output_path=xml_path)
        hud_lines = [
            f"mode=oblique | e={ob.restitution:.3f} | mu_slide={ob.sliding_friction:.3f} | mu_roll={ob.rolling_friction:.4f}",
            f"solref=({ob.solref[0]:.4f}, {ob.solref[1]:.3f}) | RMSE x={ob.fit_rmse_x_m * 1e3:.1f} z={ob.fit_rmse_z_m * 1e3:.1f} mm",
        ]
        report.update(
            {
                "restitution": ob.restitution,
                "sliding_friction": ob.sliding_friction,
                "rolling_friction": ob.rolling_friction,
                "solref": list(ob.solref),
                "fit_rmse_x_m": ob.fit_rmse_x_m,
                "fit_rmse_z_m": ob.fit_rmse_z_m,
            }
        )

    elif args.mode == "ramp":
        if len(valid_cals) < 10:
            raise ValueError("Ramp mode requires a visible ArUco marker on the board across >= 10 frames")
        cal_t = np.array([c.t for c in valid_cals], dtype=np.float64)
        cal_th = np.unwrap(np.array([c.theta_rad for c in valid_cals], dtype=np.float64))
        # Ensure positive increasing ramp tilt magnitude
        if float(cal_th[-1] - cal_th[0]) < 0.0:
            cal_th = -cal_th
        th_track = np.interp(t_track, cal_t, cal_th)

        cal_mx = np.interp(t_track, cal_t, [c.center_px[0] / ppm for c in valid_cals])
        cal_mz = np.interp(t_track, cal_t, [(full_h - c.center_px[1]) / ppm for c in valid_cals])
        # Project object displacement onto down-ramp unit axis
        dx = x_world - cal_mx
        dz = z_world - cal_mz
        x_ramp = dx * np.cos(th_track) - dz * np.sin(th_track)
        if float(x_ramp[-1] - x_ramp[0]) < 0.0:
            x_ramp = -x_ramp
        x_ramp = x_ramp - float(x_ramp[0])

        f_est = estimate_inclined_plane_friction(t_track, th_track, x_ramp)
        spec = MJCFBodySpec(
            name=name,
            geom_type=args.geom,
            size=size,
            mass=inertia.mass_kg,
            diaginertia=inertia.diaginertia_kgm2,
            friction=(f_est.mu_kinetic, 0.005, 0.0001),
            initial_pos=(0.0, 0.0, float(size[-1])),
        )
        write_mjcf(spec, output_path=xml_path)
        hud_lines = [
            f"mode=ramp | mu_s={f_est.mu_static:.3f} | mu_k={f_est.mu_kinetic:.3f}",
            f"slip_angle={math.degrees(f_est.slip_onset_angle_rad):.1f} deg | fit RMSE={f_est.fit_rmse_m * 1e3:.1f} mm",
        ]
        report.update(
            {
                "mu_static": f_est.mu_static,
                "mu_kinetic": f_est.mu_kinetic,
                "slip_onset_time_s": f_est.slip_onset_time_s,
                "slip_onset_angle_deg": math.degrees(f_est.slip_onset_angle_rad),
                "fit_rmse_m": f_est.fit_rmse_m,
            }
        )
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    _write_debug_visuals(
        frames=frames,
        fps=fps,
        ppm=ppm,
        roi=roi,
        calibs=calibs,
        tracked_uv=tracked_uv,
        hud_lines=hud_lines,
        out_video=debug_mp4,
        out_keyframes=keyframes_png,
        show_window=args.show,
    )

    report_path = out_dir / f"{name}_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nOutputs written to {out_dir}/:", file=sys.stderr)
    print(f"  MJCF XML:       {xml_path}", file=sys.stderr)
    print(f"  Debug Video:    {debug_mp4}", file=sys.stderr)
    print(f"  Keyframes PNG:  {keyframes_png}", file=sys.stderr)
    if args.mode == "drop":
        print(f"  Overlay PNG:    {overlay_png}", file=sys.stderr)
    return 0


def run_fit_dr(args: argparse.Namespace) -> int:
    """Aggregate multiple *_report.json files into calibrated Domain Randomization bounds."""
    reports: list[dict[str, object]] = []
    for p_str in args.reports:
        p = Path(p_str)
        if not p.exists():
            raise FileNotFoundError(f"Report not found: {p}")
        reports.append(json.loads(p.read_text(encoding="utf-8")))

    if not reports:
        raise ValueError("Provide at least one *_report.json file")

    solref_tcs = [float(r["solref"][0]) for r in reports if "solref" in r]  # type: ignore[index]
    solref_drs = [float(r["solref"][1]) for r in reports if "solref" in r]  # type: ignore[index]
    rests = [float(r["restitution"]) for r in reports if "restitution" in r]
    mu_s = [float(r["mu_static"]) for r in reports if "mu_static" in r]
    mu_k = [float(r["mu_kinetic"]) for r in reports if "mu_kinetic" in r]

    margin = float(args.margin)
    dr_config: dict[str, object] = {
        "n_clips": len(reports),
        "sources": [str(r.get("video", "")) for r in reports],
        "safety_margin_frac": margin,
    }

    if solref_tcs and solref_drs:
        tc_lo, tc_hi = min(solref_tcs) * (1.0 - margin), max(solref_tcs) * (1.0 + margin)
        dr_lo, dr_hi = min(solref_drs) * (1.0 - margin), max(solref_drs) * (1.0 + margin)
        dr_config["solref_nominal"] = [float(np.median(solref_tcs)), float(np.median(solref_drs))]
        dr_config["solref_timeconst_range"] = [max(0.001, tc_lo), tc_hi]
        dr_config["solref_dampratio_range"] = [max(0.01, dr_lo), dr_hi]
    if rests:
        dr_config["restitution_mean"] = float(np.mean(rests))
        dr_config["restitution_std"] = float(np.std(rests))
        dr_config["restitution_range"] = [float(min(rests)), float(max(rests))]
    if mu_s and mu_k:
        dr_config["friction_nominal"] = float(np.median(mu_k))
        dr_config["friction_range"] = [
            max(0.01, min(mu_k) * (1.0 - margin)),
            max(mu_s) * (1.0 + margin),
        ]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dr_config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dr_config, indent=2))
    print(f"\nWrote calibrated Domain Randomization config -> {out_path}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="profile_video.py",
        description="End-to-end real phone video profiler -> calibrated MuJoCo MJCF (.xml).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_m = sub.add_parser("generate-marker", help="Generate printable ArUco calibration marker PNG + PDF")
    p_m.add_argument("-o", "--output", default="data/calibration/aruco_4x4_id0_80mm.png")
    p_m.add_argument("--marker-id", type=int, default=0)
    p_m.add_argument("--size-mm", type=float, default=80.0)
    p_m.add_argument("--dpi", type=int, default=300)

    p_r = sub.add_parser("run", help="Profile a real phone video and export MJCF + debug visuals")
    p_r.add_argument("video", help="Path to phone video (.mp4, .mov, .avi)")
    p_r.add_argument(
        "--mode",
        choices=["drop", "ramp", "flat-slide", "oblique"],
        required=True,
        help="Experiment type",
    )
    p_r.add_argument(
        "--estimate-drag",
        action="store_true",
        help="Enable BIC quadratic aerodynamic drag estimation (drop mode) and export MuJoCo density",
    )
    p_r.add_argument(
        "--plane-aruco-mm",
        type=float,
        default=None,
        help="3D floor/tabletop plane calibration from flat ArUco marker (side length in mm, flat-slide mode)",
    )
    p_r.add_argument("--hfov-deg", type=float, default=65.0, help="Camera horizontal FOV in degrees for 3D plane calibration")
    p_r.add_argument("--marker-size-m", type=float, default=0.08, help="Printed ArUco width in meters (default: 0.08)")
    p_r.add_argument("--marker-id", type=int, default=None, help="Specific ArUco marker ID to track")
    p_r.add_argument("--ppm", type=float, default=None, help="Manual pixels-per-meter override (skips ArUco scale)")
    p_r.add_argument(
        "--auto-scale-gravity",
        action="store_true",
        help="Self-calibrate px/m from free-fall acceleration (g=9.81 m/s^2); no printer/marker needed for drop mode",
    )
    p_r.add_argument("--mass-kg", type=float, default=0.058, help="Object mass in kg (default: 0.058 tennis ball)")
    p_r.add_argument("--geom", choices=["sphere", "box", "cylinder"], default="sphere")
    p_r.add_argument("--radius-m", type=float, default=0.0335, help="Sphere/cylinder radius in m (default: 0.0335)")
    p_r.add_argument("--half-length-m", type=float, default=0.05, help="Cylinder half-length in m")
    p_r.add_argument("--box-half-extents", default="0.05,0.05,0.05", help="Box half-extents 'hx,hy,hz' in m")
    p_r.add_argument("--start-s", type=float, default=0.0, help="Trim start time in seconds")
    p_r.add_argument("--end-s", type=float, default=None, help="Trim end time in seconds")
    p_r.add_argument(
        "--auto-trim",
        action="store_true",
        help="Automatically trim idle pre-release and post-settling frames (drop mode)",
    )
    p_r.add_argument("--roi", default=None, help="Crop tracking ROI as 'x,y,w,h' pixels to exclude hands")
    p_r.add_argument(
        "--select-roi",
        action="store_true",
        help="Interactively drag an ROI rectangle on the video before tracking",
    )
    p_r.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0, help="Rotate video clockwise")
    p_r.add_argument("--fps", type=float, default=None, help="Override video FPS (useful for 120/240fps slow-mo)")
    p_r.add_argument("--threshold", type=int, default=25, help="Foreground diff threshold (0-255)")
    p_r.add_argument("--min-area", type=float, default=25.0, help="Minimum contour area in px^2")
    p_r.add_argument("--name", default=None, help="Asset name prefix (default: video stem)")
    p_r.add_argument("-o", "--output-dir", default="data/output", help="Output directory")
    p_r.add_argument("--show", action="store_true", help="Display live OpenCV tracking window during processing")

    p_dr = sub.add_parser(
        "fit-dr",
        help="Combine multiple *_report.json runs into calibrated MuJoCo Domain Randomization ranges",
    )
    p_dr.add_argument("reports", nargs="+", help="Paths to *_report.json files from profiled clips")
    p_dr.add_argument("--margin", type=float, default=0.10, help="Relative safety margin on empirical bounds (default: 0.10)")
    p_dr.add_argument("-o", "--output", default="data/output/dr_config.json", help="Output DR JSON path")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "generate-marker":
        png, pdf = generate_printable_marker(
            args.output,
            marker_id=args.marker_id,
            marker_size_mm=args.size_mm,
            dpi=args.dpi,
        )
        print(f"Generated printable ArUco marker:\n  PNG: {png}\n  PDF: {pdf}")
        return 0
    if args.command == "fit-dr":
        return run_fit_dr(args)
    return run_video_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
