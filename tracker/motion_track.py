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


def _to_gray(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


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
