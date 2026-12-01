"""Single-object centroid tracker exporting timestamped metric trajectories (t, x, y)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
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
    source: str = "",
) -> PixelTrack:
    """Track an object robustly across shadows and specular sunbeams using zero-mean NCC.

    Initializes either from ``(init_frame_idx, init_bbox_xywh)`` or automatically via
    Horprasert shadow-suppressed foreground + motion detection, then tracks forward and
    backward with multi-channel ``TM_CCOEFF_NORMED`` (invariant to affine illumination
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

    if init_bbox_xywh is not None:
        bx, by, bw, bh = init_bbox_xywh
        bx -= rx0
        by -= ry0
        seed_idx = 0 if init_frame_idx is None else int(np.clip(init_frame_idx, 0, len(work_frames) - 1))
    else:
        bg = work_frames[0]
        seed_idx = -1
        bx = by = bw = bh = 0
        for idx in range(2, len(work_frames) - 2):
            fg = _shadow_free_foreground_mask(work_frames[idx], bg)
            mot = cv2.absdiff(grays[idx], grays[max(0, idx - 2)])
            contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cands: list[tuple[float, int, int, int, int]] = []
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < min_area_px:
                    continue
                x_c, y_c, w_c, h_c = cv2.boundingRect(cnt)
                if x_c < border_margin_px:
                    continue
                m_score = float(np.mean(mot[y_c : y_c + h_c, x_c : x_c + w_c]))
                if m_score < 5.0:
                    continue
                cands.append((area * m_score, x_c, y_c, w_c, h_c))
            if cands:
                _, bx, by, bw, bh = max(cands, key=lambda v: v[0])
                seed_idx = idx
                break
        if seed_idx < 0:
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
    if len(all_pts) < 3:
        raise ValueError("NCC tracker lost lock after fewer than 3 frames")

    return PixelTrack(
        t=np.asarray([p[0] / fps for p in all_pts], dtype=np.float64),
        uv_px=np.asarray([[p[1], p[2]] for p in all_pts], dtype=np.float64),
        confidence=np.asarray([p[3] for p in all_pts], dtype=np.float64),
        fps=float(fps),
        source=source,
    )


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
