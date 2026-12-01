"""Single-object centroid tracker exporting timestamped metric trajectories (t, x, y)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class MotionTrajectory:
    """Timestamped metric 2D centroid trajectory in right-handed (+x right, +y up) coordinates."""

    t: NDArray[np.float64]
    x_m: NDArray[np.float64]
    y_m: NDArray[np.float64]
    fps: float
    pixels_per_meter: float
    source: str = ""

    def __post_init__(self) -> None:
        if not (len(self.t) == len(self.x_m) == len(self.y_m)):
            raise ValueError("t, x_m, and y_m must have identical lengths")

    def save_csv(self, output_path: str | Path) -> Path:
        """Write timestamped metric trajectory to CSV with header ``t,x_m,y_m``."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["t", "x_m", "y_m"])
            for ti, xi, yi in zip(self.t, self.x_m, self.y_m, strict=True):
                writer.writerow([f"{float(ti):.6f}", f"{float(xi):.6f}", f"{float(yi):.6f}"])
        return out


@dataclass(frozen=True)
class PixelTrack:
    """Timestamped sub-pixel image trajectory ``(t, u_px, v_px)`` with correlation confidence."""

    t: NDArray[np.float64]
    uv_px: NDArray[np.float64]
    confidence: NDArray[np.float64]
    fps: float
    source: str = ""

    def __post_init__(self) -> None:
        if len(self.t) != len(self.uv_px) or len(self.t) != len(self.confidence):
            raise ValueError("t, uv_px, and confidence must have identical lengths")
        if self.uv_px.ndim != 2 or self.uv_px.shape[1] != 2:
            raise ValueError("uv_px must have shape (N, 2)")


def _to_gray(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _shadow_free_foreground_mask(
    frame: NDArray[np.uint8],
    bg: NDArray[np.uint8],
    *,
    diff_thresh: float = 24.0,
    shadow_alpha_min: float = 0.35,
    chroma_thresh: float = 14.0,
) -> NDArray[np.uint8]:
    """Compute foreground mask suppressing cast shadows via Horprasert brightness/chroma distortion."""
    if frame.ndim == 2 or bg.ndim == 2:
        diff_g = cv2.absdiff(_to_gray(frame), _to_gray(bg))
        _, bw = cv2.threshold(diff_g, int(round(diff_thresh)), 255, cv2.THRESH_BINARY)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))
        return cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((11, 11), dtype=np.uint8))

    f = frame.astype(np.float32)
    b = bg.astype(np.float32)
    diff = np.max(np.abs(f - b), axis=2)
    fg = diff > diff_thresh
    b_norm2 = np.sum(b * b, axis=2) + 1e-3
    alpha = np.sum(f * b, axis=2) / b_norm2
    cd = np.sqrt(np.sum((f - alpha[:, :, None] * b) ** 2, axis=2))
    is_shadow = (alpha >= shadow_alpha_min) & (alpha <= 0.96) & (cd < chroma_thresh)
    bw = (fg & ~is_shadow).astype(np.uint8) * 255
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))
    return cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((11, 11), dtype=np.uint8))


def segment_motion_trials(
    frames: Sequence[NDArray[np.uint8]],
    fps: float,
    *,
    roi_xywh: tuple[int, int, int, int] | None = None,
    motion_pixel_thresh: int = 18,
    active_frac_thresh: float = 0.0008,
    min_trial_s: float = 0.35,
    min_quiet_gap_s: float = 0.60,
    pad_s: float = 0.25,
) -> list[tuple[int, int]]:
    """Automatically split a continuous video into individual ``(start_idx, end_idx)`` motion trials.

    Detects active motion episodes separated by quiet rest gaps (e.g., when a user films
    multiple slides or drops in one recording without stopping the camera).
    """
    if len(frames) < 6:
        return [(0, len(frames))]
    full_h, full_w = frames[0].shape[:2]
    if roi_xywh is not None:
        rx, ry, rw, rh = roi_xywh
        rx0, ry0 = max(0, int(rx)), max(0, int(ry))
        rx1, ry1 = min(full_w, rx0 + int(rw)), min(full_h, ry0 + int(rh))
        grays = [_to_gray(f[ry0:ry1, rx0:rx1]) for f in frames]
    else:
        grays = [_to_gray(f) for f in frames]

    stride = max(1, int(round(fps / 30.0)))
    active = np.zeros(len(grays), dtype=bool)
    for i in range(stride, len(grays)):
        diff = cv2.absdiff(grays[i], grays[i - stride])
        if float(np.mean(diff > motion_pixel_thresh)) >= active_frac_thresh:
            active[i] = True

    min_gap = max(3, int(round(min_quiet_gap_s * fps)))
    min_len = max(6, int(round(min_trial_s * fps)))
    pad = max(2, int(round(pad_s * fps)))

    # Merge short quiet gaps within a single trial
    idx_on = np.where(active)[0]
    if len(idx_on) == 0:
        return [(0, len(frames))]

    episodes: list[tuple[int, int]] = []
    ep_start = int(idx_on[0])
    ep_prev = ep_start
    for k in idx_on[1:]:
        ki = int(k)
        if ki - ep_prev > min_gap:
            if ep_prev - ep_start >= min_len:
                episodes.append((max(0, ep_start - pad), min(len(frames), ep_prev + pad + 1)))
            ep_start = ki
        ep_prev = ki
    if ep_prev - ep_start >= min_len:
        episodes.append((max(0, ep_start - pad), min(len(frames), ep_prev + pad + 1)))

    return episodes if episodes else [(0, len(frames))]


def _track_silhouette_fallback(
    work_frames: Sequence[NDArray[np.uint8]],
    bg: NDArray[np.uint8],
    fps: float,
    *,
    rx0: int,
    ry0: int,
    min_area_px: float,
    use_bottom_contact: bool = False,
) -> PixelTrack | None:
    """Track moving foreground silhouette centroid (handles transparent/refractive objects)."""
    ts: list[float] = []
    uvs: list[tuple[float, float]] = []
    confs: list[float] = []
    prev_uv: tuple[float, float] | None = None
    for idx, frame in enumerate(work_frames):
        fg = _shadow_free_foreground_mask(frame, bg, diff_thresh=20.0)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands: list[tuple[float, float, float, int]] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area_px:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            moments = cv2.moments(cnt)
            if moments["m00"] <= 0.0:
                continue
            cx = float(moments["m10"] / moments["m00"])
            cy = float(by + bh) if use_bottom_contact else float(moments["m01"] / moments["m00"])
            cands.append((area, cx, cy, bx))
        if not cands:
            continue
        detached = [c for c in cands if c[3] > 10]
        pool = detached if detached else cands
        if prev_uv is not None:
            near = [c for c in pool if math.hypot(c[1] - prev_uv[0], c[2] - prev_uv[1]) < 180.0]
            if not near:
                continue
            chosen = min(
                near,
                key=lambda c: math.hypot(c[1] - prev_uv[0], c[2] - prev_uv[1]) - 0.002 * c[0],
            )
        else:
            chosen = max(pool, key=lambda c: c[0])
        prev_uv = (chosen[1], chosen[2])
        ts.append(idx / fps)
        uvs.append((chosen[1] + rx0, chosen[2] + ry0))
        confs.append(0.5)

    if len(ts) < 6:
        return None
    return PixelTrack(
        t=np.asarray(ts, dtype=np.float64),
        uv_px=np.asarray(uvs, dtype=np.float64),
        confidence=np.asarray(confs, dtype=np.float64),
        fps=float(fps),
    )


def track_frames_illumination_invariant(
    frames: Sequence[NDArray[np.uint8]],
    fps: float,
    *,
    roi_xywh: tuple[int, int, int, int] | None = None,
    init_bbox_xywh: tuple[int, int, int, int] | None = None,
    init_frame_idx: int | None = None,
    min_area_px: float = 250.0,
    border_margin_px: int = 80,
    search_radius_px: int = 75,
    min_corr: float = 0.35,
    template_alpha: float = 0.15,
    allow_silhouette_fallback: bool = True,
    use_bottom_contact: bool = False,
    source: str = "",
) -> PixelTrack:
    """Track an object robustly across shadows and specular sunbeams using zero-mean NCC.

    Initializes either from ``(init_frame_idx, init_bbox_xywh)`` or automatically via
    Horprasert shadow-suppressed foreground + motion detection with a 3-frame displacement
    verification check (preventing lock onto static background patches), then tracks forward
    and backward with multi-channel ``TM_CCOEFF_NORMED`` (invariant to affine illumination
    changes ``I' = a * I + b``) and sub-pixel quadratic peak interpolation.
    """
    if len(frames) < 3:
        raise ValueError("At least 3 frames are required for illumination-invariant tracking")
    if fps <= 0.0:
        raise ValueError("fps must be positive")

    full_h, full_w = frames[0].shape[:2]
    if roi_xywh is not None:
        rx, ry, rw, rh = roi_xywh
        rx0 = max(0, int(rx))
        ry0 = max(0, int(ry))
        rx1 = min(full_w, rx0 + int(rw))
        ry1 = min(full_h, ry0 + int(rh))
        work_frames = [f[ry0:ry1, rx0:rx1] for f in frames]
    else:
        rx0, ry0 = 0, 0
        work_frames = list(frames)

    h_img, w_img = work_frames[0].shape[:2]
    is_color = work_frames[0].ndim == 3
    grays = [_to_gray(f) for f in work_frames]

    def _ncc_score(roi_f: NDArray[np.float32], tmpl_f: NDArray[np.float32]) -> NDArray[np.float32]:
        if is_color:
            return (
                cv2.matchTemplate(roi_f[:, :, 0], tmpl_f[:, :, 0], cv2.TM_CCOEFF_NORMED)
                + cv2.matchTemplate(roi_f[:, :, 1], tmpl_f[:, :, 1], cv2.TM_CCOEFF_NORMED)
                + cv2.matchTemplate(roi_f[:, :, 2], tmpl_f[:, :, 2], cv2.TM_CCOEFF_NORMED)
            ) / 3.0
        return cv2.matchTemplate(roi_f, tmpl_f, cv2.TM_CCOEFF_NORMED)

    if init_bbox_xywh is not None:
        bx, by, bw, bh = init_bbox_xywh
        bx -= rx0
        by -= ry0
        seed_idx = 0 if init_frame_idx is None else int(np.clip(init_frame_idx, 0, len(work_frames) - 1))
        bg = work_frames[0]
    else:
        # Build deduplicated temporal median background so objects present at frame 0 work cleanly
        distinct: list[int] = [0]
        for i in range(1, len(grays)):
            if float(np.mean(cv2.absdiff(grays[i], grays[distinct[-1]]))) > 0.4:
                distinct.append(i)
        if len(distinct) < 3:
            distinct = list(range(len(grays)))
        pick = np.linspace(0, len(distinct) - 1, min(len(distinct), 21), dtype=int)
        bg = np.median(
            np.stack([work_frames[distinct[int(i)]] for i in pick], axis=0), axis=0
        ).astype(np.uint8)

        # Collect top moving detached foreground candidates across the clip and verify real NCC motion
        seed_pool: list[tuple[float, int, int, int, int, int]] = []
        step_scan = max(1, len(work_frames) // 60)
        for idx in range(2, len(work_frames) - 4, step_scan):
            fg = _shadow_free_foreground_mask(work_frames[idx], bg)
            mot = cv2.absdiff(grays[idx], grays[max(0, idx - 2)])
            contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < min_area_px:
                    continue
                x_c, y_c, w_c, h_c = cv2.boundingRect(cnt)
                if x_c < border_margin_px:
                    continue
                m_score = float(np.mean(mot[y_c : y_c + h_c, x_c : x_c + w_c]))
                if m_score < 6.0:
                    continue
                # Prefer strong motion and objects away from the left hand-entry edge
                seed_pool.append((area * (m_score**1.5), idx, x_c, y_c, w_c, h_c))

        seed_pool.sort(key=lambda v: v[0], reverse=True)
        seed_idx = -1
        bx = by = bw = bh = 0
        fallback_cand = seed_pool[0] if seed_pool else None

        # Verify candidate patch actually moves >= 6 px over 3 frames (rejects static background ghosts!)
        for _, idx_c, x_c, y_c, w_c, h_c in seed_pool[:24]:
            pw_c = int(np.clip(w_c + 8, 16, min(140, w_img - 4)))
            ph_c = int(np.clip(h_c + 8, 16, min(140, h_img - 4)))
            cx_c = float(x_c) + 0.5 * float(w_c)
            cy_c = float(y_c) + 0.5 * float(h_c)
            px0 = int(np.clip(round(cx_c - 0.5 * pw_c), 0, max(0, w_img - pw_c)))
            py0 = int(np.clip(round(cy_c - 0.5 * ph_c), 0, max(0, h_img - ph_c)))
            tmpl_c = work_frames[idx_c][py0 : py0 + ph_c, px0 : px0 + pw_c].astype(np.float32)

            check_idx = min(len(work_frames) - 1, idx_c + 3)
            sx0 = max(0, px0 - search_radius_px)
            sy0 = max(0, py0 - search_radius_px)
            sx1 = min(w_img, px0 + pw_c + search_radius_px)
            sy1 = min(h_img, py0 + ph_c + search_radius_px)
            if sx1 - sx0 <= pw_c + 2 or sy1 - sy0 <= ph_c + 2:
                continue
            corr_c = _ncc_score(work_frames[check_idx][sy0:sy1, sx0:sx1].astype(np.float32), tmpl_c)
            _, mv, _, ml = cv2.minMaxLoc(corr_c)
            disp_3f = math.hypot((sx0 + ml[0]) - px0, (sy0 + ml[1]) - py0)
            if float(mv) >= 0.45 and disp_3f >= 6.0:
                seed_idx, bx, by, bw, bh = idx_c, x_c, y_c, w_c, h_c
                break

        if seed_idx < 0:
            if fallback_cand is not None:
                _, seed_idx, bx, by, bw, bh = fallback_cand
            else:
                raise ValueError("Failed to detect a detached moving foreground object for NCC seeding")

    pad = 4
    pw = int(np.clip(bw + 2 * pad, 16, min(140, w_img - 4)))
    ph = int(np.clip(bh + 2 * pad, 16, min(140, h_img - 4)))
    cx0 = float(bx) + 0.5 * float(bw)
    cy0 = float(by) + 0.5 * float(bh)

    def _extract_patch(
        img: NDArray[np.uint8], cx: float, cy: float, *, clamp: bool = False
    ) -> NDArray[np.float32] | None:
        if clamp:
            x0 = int(np.clip(round(cx - 0.5 * pw), 0, max(0, w_img - pw)))
            y0 = int(np.clip(round(cy - 0.5 * ph), 0, max(0, h_img - ph)))
            return img[y0 : y0 + ph, x0 : x0 + pw].astype(np.float32)
        x0 = int(round(cx - 0.5 * pw))
        y0 = int(round(cy - 0.5 * ph))
        if x0 < 0 or y0 < 0 or x0 + pw > w_img or y0 + ph > h_img:
            return None
        return img[y0 : y0 + ph, x0 : x0 + pw].astype(np.float32)

    tmpl0 = _extract_patch(work_frames[seed_idx], cx0, cy0, clamp=True)
    if tmpl0 is None:
        raise ValueError("Seed bounding box falls too close to ROI boundary for template extraction")

    def _run_dir(
        indices: range, start_cx: float, start_cy: float, start_tmpl: NDArray[np.float32]
    ) -> list[tuple[int, float, float, float]]:
        pts_dir: list[tuple[int, float, float, float]] = []
        cx, cy = start_cx, start_cy
        vx, vy = 0.0, 0.0
        tmpl = start_tmpl.copy()
        for idx in indices:
            pred_x = cx + vx
            pred_y = cy + vy
            sx0 = max(0, int(round(pred_x - 0.5 * pw - search_radius_px)))
            sy0 = max(0, int(round(pred_y - 0.5 * ph - search_radius_px)))
            sx1 = min(w_img, int(round(pred_x + 0.5 * pw + search_radius_px)))
            sy1 = min(h_img, int(round(pred_y + 0.5 * ph + search_radius_px)))
            if sx1 - sx0 <= pw + 2 or sy1 - sy0 <= ph + 2:
                break
            roi_img = work_frames[idx][sy0:sy1, sx0:sx1].astype(np.float32)
            if is_color:
                corr = (
                    cv2.matchTemplate(roi_img[:, :, 0], tmpl[:, :, 0], cv2.TM_CCOEFF_NORMED)
                    + cv2.matchTemplate(roi_img[:, :, 1], tmpl[:, :, 1], cv2.TM_CCOEFF_NORMED)
                    + cv2.matchTemplate(roi_img[:, :, 2], tmpl[:, :, 2], cv2.TM_CCOEFF_NORMED)
                ) / 3.0
            else:
                corr = cv2.matchTemplate(roi_img, tmpl, cv2.TM_CCOEFF_NORMED)

            _, max_val, _, max_loc = cv2.minMaxLoc(corr)
            if float(max_val) < min_corr:
                break
            mx, my = int(max_loc[0]), int(max_loc[1])
            dx_sub = 0.0
            dy_sub = 0.0
            if 0 < mx < corr.shape[1] - 1:
                c_l, c_m, c_r = float(corr[my, mx - 1]), float(corr[my, mx]), float(corr[my, mx + 1])
                den = c_l - 2.0 * c_m + c_r
                if den < -1e-6:
                    dx_sub = float(np.clip(0.5 * (c_l - c_r) / den, -0.5, 0.5))
            if 0 < my < corr.shape[0] - 1:
                c_u, c_m, c_d = float(corr[my - 1, mx]), float(corr[my, mx]), float(corr[my + 1, mx])
                den = c_u - 2.0 * c_m + c_d
                if den < -1e-6:
                    dy_sub = float(np.clip(0.5 * (c_u - c_d) / den, -0.5, 0.5))

            new_cx = float(sx0 + mx) + dx_sub + 0.5 * pw
            new_cy = float(sy0 + my) + dy_sub + 0.5 * ph
            vx = 0.6 * (new_cx - cx) + 0.4 * vx
            vy = 0.6 * (new_cy - cy) + 0.4 * vy
            cx, cy = new_cx, new_cy
            pts_dir.append((idx, cx + rx0, cy + ry0, float(max_val)))
            if float(max_val) > 0.65 and template_alpha > 0.0:
                p_new = _extract_patch(work_frames[idx], cx, cy)
                if p_new is not None:
                    tmpl = (1.0 - template_alpha) * tmpl + template_alpha * p_new
        return pts_dir

    fwd = _run_dir(range(seed_idx + 1, len(work_frames)), cx0, cy0, tmpl0)
    bwd = _run_dir(range(seed_idx - 1, -1, -1), cx0, cy0, tmpl0)
    all_pts = list(reversed(bwd)) + [(seed_idx, cx0 + rx0, cy0 + ry0, 1.0)] + fwd
    ncc_track = (
        PixelTrack(
            t=np.asarray([p[0] / fps for p in all_pts], dtype=np.float64),
            uv_px=np.asarray([[p[1], p[2]] for p in all_pts], dtype=np.float64),
            confidence=np.asarray([p[3] for p in all_pts], dtype=np.float64),
            fps=float(fps),
            source=source,
        )
        if len(all_pts) >= 3
        else None
    )

    ncc_span = (
        float(math.hypot(float(np.ptp(ncc_track.uv_px[:, 0])), float(np.ptp(ncc_track.uv_px[:, 1]))))
        if ncc_track is not None
        else 0.0
    )

    # Verify NCC track stays on foreground (catches drift onto periodic background stripes
    # through transparent/refractive objects like clear plastic water bottles)
    ncc_on_fg_frac = 1.0
    if allow_silhouette_fallback and ncc_track is not None and len(ncc_track.t) >= 8:
        sample_k = np.linspace(0, len(ncc_track.t) - 1, min(16, len(ncc_track.t)), dtype=int)
        hits = 0
        for sk in sample_k:
            fi = int(np.clip(round(float(ncc_track.t[int(sk)]) * fps), 0, len(work_frames) - 1))
            fg_m = _shadow_free_foreground_mask(work_frames[fi], bg, diff_thresh=20.0)
            ux = int(round(float(ncc_track.uv_px[int(sk), 0]) - rx0))
            vy = int(round(float(ncc_track.uv_px[int(sk), 1]) - ry0))
            y_lo, y_hi = max(0, vy - 24), min(h_img, vy + 25)
            x_lo, x_hi = max(0, ux - 24), min(w_img, ux + 25)
            if y_hi > y_lo and x_hi > x_lo and float(np.mean(fg_m[y_lo:y_hi, x_lo:x_hi] > 0)) > 0.05:
                hits += 1
        ncc_on_fg_frac = hits / float(len(sample_k))

    # Automatic silhouette fallback for transparent/refractive objects where fixed-patch NCC stalls or drifts
    if allow_silhouette_fallback and (
        ncc_track is None or len(ncc_track.t) < 10 or ncc_span < 55.0 or ncc_on_fg_frac < 0.45
    ):
        sil = _track_silhouette_fallback(
            work_frames,
            bg,
            fps,
            rx0=rx0,
            ry0=ry0,
            min_area_px=min_area_px,
            use_bottom_contact=use_bottom_contact,
        )
        if sil is not None:
            sil_span = float(
                math.hypot(float(np.ptp(sil.uv_px[:, 0])), float(np.ptp(sil.uv_px[:, 1])))
            )
            if ncc_track is None or ncc_on_fg_frac < 0.45 or (sil_span >= max(65.0, 2.0 * ncc_span)):
                return PixelTrack(
                    t=sil.t,
                    uv_px=sil.uv_px,
                    confidence=sil.confidence,
                    fps=sil.fps,
                    source=source,
                )

    if ncc_track is None:
        raise ValueError("NCC tracker lost lock after fewer than 3 frames")
    return ncc_track


def track_frames(
    frames: Sequence[NDArray[np.uint8]],
    fps: float,
    pixels_per_meter: float,
    *,
    threshold: int = 25,
    min_area_px: float = 16.0,
    bg_samples: int = 25,
    source: str = "",
) -> MotionTrajectory:
    """Track a single moving object's subpixel centroid across frames.

    Deduplicates static frames before building the median background so an object
    resting for >50% of the clip does not pollute the background model.
    """
    if len(frames) == 0:
        raise ValueError("frames must be non-empty")
    if fps <= 0.0:
        raise ValueError("fps must be positive")
    if pixels_per_meter <= 0.0:
        raise ValueError("pixels_per_meter must be positive")

    grays = [_to_gray(f) for f in frames]
    height = grays[0].shape[0]

    distinct_idx: list[int] = [0]
    for i in range(1, len(grays)):
        if float(np.mean(cv2.absdiff(grays[i], grays[distinct_idx[-1]]))) > 0.25:
            distinct_idx.append(i)
    if len(distinct_idx) < 3:
        distinct_idx = list(range(len(grays)))

    pick = np.linspace(0, len(distinct_idx) - 1, min(len(distinct_idx), max(3, bg_samples)), dtype=int)
    bg = np.median(
        np.stack([grays[distinct_idx[int(i)]] for i in pick], axis=0), axis=0
    ).astype(np.uint8)

    stride = max(1, min(len(grays) - 1, int(round(0.05 * fps))))
    prev_uv: tuple[float, float] | None = None

    ts: list[float] = []
    xs: list[float] = []
    ys: list[float] = []

    for idx, gray in enumerate(grays):
        diff = cv2.absdiff(gray, bg)
        _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        other_idx = idx + stride if idx + stride < len(grays) else max(0, idx - stride)
        motion = cv2.absdiff(gray, grays[other_idx])

        candidates: list[tuple[float, float, float, float]] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area_px:
                continue
            moments = cv2.moments(contour)
            if moments["m00"] <= 0.0:
                continue
            cx = float(moments["m10"] / moments["m00"])
            cy = float(moments["m01"] / moments["m00"])
            bx, by, bw, bh = cv2.boundingRect(contour)
            motion_score = float(np.mean(motion[by : by + bh, bx : bx + bw]))
            candidates.append((cx, cy, area, motion_score))

        if not candidates:
            continue

        if prev_uv is None:
            chosen = max(candidates, key=lambda c: (c[3] > 2.0, c[3], c[2]))
        else:
            pu, pv = prev_uv
            moving = [c for c in candidates if c[3] > 2.0]
            pool = moving if moving else candidates
            chosen = min(pool, key=lambda c: (c[0] - pu) ** 2 + (c[1] - pv) ** 2)

        cx, cy, _, _ = chosen
        prev_uv = (cx, cy)

        ts.append(idx / fps)
        xs.append(cx / pixels_per_meter)
        ys.append((height - cy) / pixels_per_meter)

    if len(ts) < 2:
        raise ValueError(f"Only tracked {len(ts)} frames; verify contrast or threshold")

    return MotionTrajectory(
        t=np.asarray(ts, dtype=np.float64),
        x_m=np.asarray(xs, dtype=np.float64),
        y_m=np.asarray(ys, dtype=np.float64),
        fps=float(fps),
        pixels_per_meter=float(pixels_per_meter),
        source=source,
    )


def track_video(
    video_path: str | Path,
    pixels_per_meter: float,
    *,
    fps_override: float | None = None,
    threshold: int = 25,
    min_area_px: float = 16.0,
    bg_samples: int = 25,
    max_frames: int | None = None,
) -> MotionTrajectory:
    """Read a video via OpenCV and extract the primary object's metric trajectory."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")

    frames: list[NDArray[np.uint8]] = []
    try:
        fps = fps_override if fps_override is not None else float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0.0:
            raise ValueError(f"Invalid FPS ({fps}) in {path}; pass fps_override")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(_to_gray(frame))
            if max_frames is not None and len(frames) >= max_frames:
                break
    finally:
        cap.release()

    return track_frames(
        frames,
        fps=fps,
        pixels_per_meter=pixels_per_meter,
        threshold=threshold,
        min_area_px=min_area_px,
        bg_samples=bg_samples,
        source=str(path),
    )
