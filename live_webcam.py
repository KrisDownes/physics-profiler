"""Real-time webcam / IP-camera / video-stream physics inference & bounce-prediction demo.

Streams frames from:
  - A USB/laptop webcam (`--camera 0`)
  - A phone camera over Wi-Fi (`--url http://<phone-ip>:8080/video`)
  - Any recorded video file (`--video data/real/drop.mp4`)

Runs sub-millisecond `OnlineBouncePhysicsFilter` live on every frame, draws the
forward-predicted bounce parabola + intercept reticle directly onto the video stream,
and optionally records the annotated demo to MP4.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import cv2
import numpy as np
from numpy.typing import NDArray

from physics.online_filter import OnlineBouncePhysicsFilter
from tracker.plane_calib import (
    FloorPlaneCalibration,
    approximate_intrinsics,
    calibrate_plane_from_aruco,
    project_pixels_to_plane,
)


def _parse_roi(roi_str: str | None) -> tuple[int, int, int, int] | None:
    if roi_str is None:
        return None
    parts = [int(v.strip()) for v in roi_str.split(",")]
    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
        raise ValueError("--roi must be 'x,y,w,h'")
    return (parts[0], parts[1], parts[2], parts[3])


def run_live_demo(
    *,
    source: int | str,
    ppm: float = 800.0,
    floor_v_px: int | None = None,
    ball_radius_m: float = 0.02134,
    roi: tuple[int, int, int, int] | None = None,
    threshold: int = 25,
    min_area_px: float = 20.0,
    max_area_px: float = 4000.0,
    fps_override: float | None = None,
    record_path: str | Path | None = None,
    headless: bool = False,
    start_s: float = 0.0,
    end_s: float | None = None,
    aruco_plane_size_m: float | None = None,
    hfov_deg: float = 65.0,
    seed: int = 42,
) -> dict[str, float]:
    """Run live streaming tracking + online Bayesian physics inference + bounce prediction overlay."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source}")

    meta_fps = float(cap.get(cv2.CAP_PROP_FPS))
    fps = fps_override if fps_override is not None else (meta_fps if meta_fps > 1.0 else 60.0)
    is_file = isinstance(source, str) and not source.startswith(("http://", "https://", "rtsp://"))

    # Warm up background from first few frames (for webcam) or median across file segment
    bg_gray: NDArray[np.uint8] | None = None
    buffered_frames: list[NDArray[np.uint8]] = []

    if is_file:
        idx = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            t_f = idx / fps
            idx += 1
            if t_f < start_s - 1e-9:
                continue
            if end_s is not None and t_f > end_s + 1e-9:
                break
            buffered_frames.append(fr)
        cap.release()
        if len(buffered_frames) < 5:
            raise ValueError("Video segment too short for live demo")
        grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in buffered_frames]
        pick = np.linspace(0, len(grays) - 1, min(len(grays), 25), dtype=int)
        bg_gray = np.median(np.stack([grays[int(i)] for i in pick], axis=0), axis=0).astype(np.uint8)
        frame_h, frame_w = buffered_frames[0].shape[:2]
    else:
        # Live camera: capture 20 frames for clean background average
        init_grays: list[NDArray[np.uint8]] = []
        for _ in range(20):
            ok, fr = cap.read()
            if ok:
                init_grays.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
        if not init_grays:
            cap.release()
            raise RuntimeError("Could not read initial frames from live camera")
        bg_gray = np.median(np.stack(init_grays, axis=0), axis=0).astype(np.uint8)
        frame_h, frame_w = init_grays[0].shape[:2]

    rx, ry, rw, rh = roi if roi is not None else (0, 0, frame_w, frame_h)
    v_floor = floor_v_px if floor_v_px is not None else (ry + rh - 25)
    intrinsics = approximate_intrinsics(frame_w, frame_h, hfov_deg=hfov_deg)
    plane_calib: FloorPlaneCalibration | None = None
    if aruco_plane_size_m is not None and is_file:
        plane_calib = calibrate_plane_from_aruco(
            buffered_frames[0], aruco_plane_size_m, intrinsics
        )

    writer: cv2.VideoWriter | None = None
    if record_path is not None:
        out_p = Path(record_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(out_p), cv2.VideoWriter_fourcc(*"mp4v"), min(fps, 60.0), (frame_w, frame_h)
        )

    pf = OnlineBouncePhysicsFilter(
        n_particles=512,
        e_prior_range=(0.05, 0.95),
        floor_z_m=ball_radius_m,
        obs_noise_std_m=0.004,
        seed=seed,
    )

    trail: list[tuple[int, int]] = []
    hist_t: list[float] = []
    hist_x: list[float] = []
    hist_z: list[float] = []
    prev_uv: tuple[float, float] | None = None
    infer_us_list: list[float] = []
    last_post = pf.posterior(0.0)
    t_wall_start = time.perf_counter()

    frame_iter = (
        ((i, f) for i, f in enumerate(buffered_frames))
        if is_file
        else iter(lambda: cap.read(), (False, None))
    )

    frame_idx = 0
    try:
        for item in frame_iter:
            if is_file:
                frame_idx, frame = item  # type: ignore[misc]
                t_now = frame_idx / fps
            else:
                ok, frame = item  # type: ignore[misc]
                if not ok or frame is None:
                    break
                t_now = time.perf_counter() - t_wall_start
                frame_idx += 1

            gray_roi = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY)
            bg_roi = bg_gray[ry : ry + rh, rx : rx + rw]
            diff = cv2.absdiff(gray_roi, bg_roi)
            _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            detected_uv: tuple[float, float] | None = None
            cands: list[tuple[float, float, float, float]] = []
            for c in contours:
                area = float(cv2.contourArea(c))
                if area < min_area_px or area > max_area_px:
                    continue
                perim = float(cv2.arcLength(c, True))
                compactness = (4.0 * math.pi * area / (perim * perim)) if perim > 1e-6 else 0.0
                m = cv2.moments(c)
                if m["m00"] > 0.0:
                    cands.append((rx + m["m10"] / m["m00"], ry + m["m01"] / m["m00"], area, compactness))

            if cands:
                if prev_uv is None:
                    # Prefer compact small objects (balls/blocks) over large human/arm motion
                    chosen = max(cands, key=lambda c: c[3])
                else:
                    pu, pv = prev_uv
                    chosen = min(cands, key=lambda c: (c[0] - pu) ** 2 + (c[1] - pv) ** 2)
                detected_uv = (chosen[0], chosen[1])
                prev_uv = detected_uv

            vis = frame.copy()
            if aruco_plane_size_m is not None and plane_calib is None:
                plane_calib = calibrate_plane_from_aruco(frame, aruco_plane_size_m, intrinsics)
            if plane_calib is not None:
                # Project 3D floor axes (0.15 m) onto live frame so user sees 3D plane lock
                rvec_p, _ = cv2.Rodrigues(plane_calib.R_cam_world)
                axes_w = np.array(
                    [[0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.0, 0.15, 0.0], [0.0, 0.0, 0.15]],
                    dtype=np.float64,
                )
                axes_px, _ = cv2.projectPoints(
                    axes_w, rvec_p, plane_calib.t_cam_world, plane_calib.camera_matrix, plane_calib.dist_coeffs
                )
                ap = axes_px.reshape(4, 2).astype(int)
                o_pt = (int(ap[0, 0]), int(ap[0, 1]))
                cv2.line(vis, o_pt, (int(ap[1, 0]), int(ap[1, 1])), (0, 0, 255), 2)
                cv2.line(vis, o_pt, (int(ap[2, 0]), int(ap[2, 1])), (0, 255, 0), 2)
                cv2.line(vis, o_pt, (int(ap[3, 0]), int(ap[3, 1])), (255, 100, 0), 2)

            cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (0, 220, 255), 2)
            cv2.line(vis, (rx, v_floor), (rx + rw, v_floor), (120, 120, 255), 1)

            table_xy_str = ""
            if detected_uv is not None:
                u_px, v_px = detected_uv
                if plane_calib is not None:
                    try:
                        pt_w = project_pixels_to_plane(
                            np.array([[u_px, v_px]], dtype=np.float64),
                            plane_calib,
                            z_height_m=ball_radius_m,
                        )[0]
                        x_m = float(pt_w[0])
                        table_xy_str = f" | 3D floor=({pt_w[0]:+.2f},{pt_w[1]:+.2f})m"
                    except ValueError:
                        x_m = u_px / ppm
                else:
                    x_m = u_px / ppm
                z_m = max(ball_radius_m, (v_floor - v_px) / ppm + ball_radius_m)

                t_inf0 = time.perf_counter()
                last_post = pf.update(t_now, z_m, x_m)
                infer_us_list.append((time.perf_counter() - t_inf0) * 1e6)

                trail.append((int(round(u_px)), int(round(v_px))))
                hist_t.append(t_now)
                hist_x.append(x_m)
                hist_z.append(z_m)

                cv2.drawMarker(
                    vis,
                    (int(round(u_px)), int(round(v_px))),
                    (255, 255, 0),
                    cv2.MARKER_CROSS,
                    18,
                    2,
                )

                # Project future parabolic bounce trajectory + intercept apex reticle live!
                if len(hist_t) >= 4:
                    k0 = max(0, len(hist_t) - 5)
                    dt_w = np.asarray(hist_t[k0:], dtype=np.float64) - hist_t[-1]
                    if float(dt_w[-1] - dt_w[0]) > 1e-4:
                        vx_est = float(np.polyfit(dt_w, hist_x[k0:], 1)[0])
                        y_lin = np.asarray(hist_z[k0:], dtype=np.float64) + 0.5 * 9.81 * dt_w * dt_w
                        vz_est = float(np.polyfit(dt_w, y_lin, 1)[0])

                        # Forward-roll 0.45 s predicted trajectory with live e_mean
                        pred_pts: list[tuple[int, int]] = []
                        px_s, pz_s, pvx, pvz = x_m, z_m, vx_est, vz_est
                        dt_p = 0.01
                        apex_pt: tuple[int, int] | None = None
                        for _ in range(45):
                            pvz_next = pvz - 9.81 * dt_p
                            pz_next = pz_s + pvz * dt_p - 0.5 * 9.81 * dt_p * dt_p
                            px_next = px_s + pvx * dt_p
                            if pz_next <= ball_radius_m and pvz_next < 0.0:
                                pvz_next = -last_post.e_mean * pvz_next
                                pz_next = ball_radius_m
                            if pvz > 0.0 and pvz_next <= 0.0 and apex_pt is None:
                                apex_pt = (
                                    int(round(px_next * ppm)),
                                    int(round(v_floor - (pz_next - ball_radius_m) * ppm)),
                                )
                            px_s, pz_s, pvz = px_next, pz_next, pvz_next
                            pred_pts.append(
                                (
                                    int(round(px_s * ppm)),
                                    int(round(v_floor - (pz_s - ball_radius_m) * ppm)),
                                )
                            )
                        if len(pred_pts) >= 2:
                            cv2.polylines(
                                vis,
                                [np.array(pred_pts, dtype=np.int32).reshape(-1, 1, 2)],
                                False,
                                (0, 255, 100),
                                2,
                                lineType=cv2.LINE_AA,
                            )
                        if apex_pt is not None:
                            cv2.circle(vis, apex_pt, 12, (0, 255, 100), 2)

            if len(trail) >= 2:
                cv2.polylines(
                    vis,
                    [np.array(trail[-60:], dtype=np.int32).reshape(-1, 1, 2)],
                    False,
                    (255, 200, 0),
                    2,
                    lineType=cv2.LINE_AA,
                )

            # Live HUD with posterior confidence bar
            overlay = vis.copy()
            cv2.rectangle(overlay, (10, 10), (min(frame_w - 10, 560), 135), (15, 15, 15), -1)
            cv2.addWeighted(overlay, 0.70, vis, 0.30, 0.0, vis)

            avg_us = float(np.mean(infer_us_list[-30:])) if infer_us_list else 0.0
            plane_hud = (
                f"3D Plane: LOCKED (cam_z={plane_calib.cam_pos_world[2]:.2f}m, err={plane_calib.reproj_rmse_px:.2f}px){table_xy_str}"
                if plane_calib is not None
                else f"Scale: {ppm:.0f} px/m | Keys: [B]=re-bg [C]=re-plane [Space]=reset [Q]=quit"
            )
            lines = [
                f"LIVE ONLINE PHYSICS | {avg_us:5.0f} us/frame ({(1e6 / avg_us) if avg_us > 1 else 0:,.0f} Hz)",
                f"e = {last_post.e_mean:.3f} +/- {last_post.e_std:.3f}  mu = {last_post.mu_mean:.2f} (90% CI: [{last_post.e_ci90[0]:.2f}, {last_post.e_ci90[1]:.2f}])",
                f"solref = ({last_post.solref_mean[0]:.4f}, {last_post.solref_mean[1]:.3f}) | impacts={last_post.n_impacts_observed}",
                plane_hud,
            ]
            for r_i, txt in enumerate(lines):
                cv2.putText(
                    vis, txt, (20, 36 + 26 * r_i), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 240), 1, cv2.LINE_AA
                )

            if writer is not None:
                writer.write(vis)

            if not headless:
                cv2.imshow("physics-profiler LIVE", vis)
                key = cv2.waitKey(max(1, int(round(1000.0 / min(fps, 60.0))))) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("b"):
                    bg_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    trail.clear()
                if key == ord("c") and aruco_plane_size_m is not None:
                    plane_calib = calibrate_plane_from_aruco(frame, aruco_plane_size_m, intrinsics)
                if key == ord(" "):
                    pf = OnlineBouncePhysicsFilter(
                        n_particles=512,
                        e_prior_range=(0.05, 0.95),
                        floor_z_m=ball_radius_m,
                        obs_noise_std_m=0.004,
                        seed=seed,
                    )
                    trail.clear()
                    hist_t.clear()
                    hist_x.clear()
                    hist_z.clear()
                    prev_uv = None
    finally:
        if not is_file:
            cap.release()
        if writer is not None:
            writer.release()
        if not headless:
            cv2.destroyAllWindows()

    return {
        "n_frames": float(frame_idx),
        "final_e_mean": last_post.e_mean,
        "final_e_std": last_post.e_std,
        "n_impacts": float(last_post.n_impacts_observed),
        "mean_infer_us": float(np.mean(infer_us_list)) if infer_us_list else 0.0,
        "plane_calibrated": 1.0 if plane_calib is not None else 0.0,
        "cam_height_m": float(plane_calib.cam_pos_world[2]) if plane_calib is not None else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Real-time webcam / video online physics inference demo.")
    src_grp = parser.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--camera", type=int, help="Local USB/laptop webcam index (e.g. 0)")
    src_grp.add_argument("--url", type=str, help="Phone IP-webcam / RTSP stream URL")
    src_grp.add_argument("--video", type=str, help="Replay a recorded video file in real time")

    parser.add_argument("--ppm", type=float, default=800.0, help="Camera scale in px/m (default: 800)")
    parser.add_argument("--floor-v-px", type=int, default=None, help="Floor pixel Y coordinate")
    parser.add_argument("--radius-m", type=float, default=0.02134, help="Ball radius in meters")
    parser.add_argument("--roi", type=str, default=None, help="Tracking ROI 'x,y,w,h'")
    parser.add_argument("--threshold", type=int, default=25)
    parser.add_argument("--min-area", type=float, default=20.0)
    parser.add_argument("--max-area", type=float, default=4000.0, help="Reject large blobs (e.g. human body/arms)")
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--start-s", type=float, default=0.0)
    parser.add_argument("--end-s", type=float, default=None)
    parser.add_argument("--aruco-plane-mm", type=float, default=None, help="Auto-calibrate 3D floor plane from flat ArUco marker (side in mm)")
    parser.add_argument("--hfov-deg", type=float, default=65.0, help="Camera horizontal FOV in degrees for 3D ArUco plane calibration")
    parser.add_argument("--record", type=str, default=None, help="Save annotated live demo to MP4")
    parser.add_argument("--headless", action="store_true", help="Run without opening a GUI window")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    source: int | str = args.camera if args.camera is not None else (args.url or args.video)
    stats = run_live_demo(
        source=source,
        ppm=args.ppm,
        floor_v_px=args.floor_v_px,
        ball_radius_m=args.radius_m,
        roi=_parse_roi(args.roi),
        threshold=args.threshold,
        min_area_px=args.min_area,
        max_area_px=args.max_area,
        fps_override=args.fps,
        record_path=args.record,
        headless=args.headless,
        start_s=args.start_s,
        end_s=args.end_s,
        aruco_plane_size_m=(args.aruco_plane_mm / 1000.0) if args.aruco_plane_mm is not None else None,
        hfov_deg=args.hfov_deg,
        seed=args.seed,
    )
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
