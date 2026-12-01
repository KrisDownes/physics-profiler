"""ArUco marker calibration for metric scale (px/m) and inclined-plane tilt angle theta(t)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class FrameCalibration:
    """Metric scale and plane tilt angle extracted from a single frame."""

    t: float
    pixels_per_meter: float
    theta_rad: float
    marker_id: int
    center_px: tuple[float, float]


@dataclass(frozen=True)
class VideoCalibration:
    """Time-series ArUco calibration across a video clip."""

    t: NDArray[np.float64]
    theta_rad: NDArray[np.float64]
    pixels_per_meter: NDArray[np.float64]
    fps: float
    marker_id: int
    source: str = ""

    @property
    def median_pixels_per_meter(self) -> float:
        return float(np.median(self.pixels_per_meter))


def _create_detector(dictionary_id: int) -> cv2.aruco.ArucoDetector:
    aruco_dict = cv2.aruco.getPredefinedDictionary(dictionary_id)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(aruco_dict, params)


def _marker_scale_and_angle(
    corners_4x2: NDArray[np.float64], marker_size_m: float
) -> tuple[float, float, tuple[float, float]]:
    """Compute (pixels_per_meter, theta_rad, center_px) from 4 ordered ArUco corners.

    OpenCV orders ArUco corners clockwise starting at top-left: [TL, TR, BR, BL].
    The top edge vector (TR - TL) defines the marker's local +x axis. In right-handed
    world coordinates (+x right, +y up), image +v points downward so dy = -(v_TR - v_TL).
    """
    pts = np.asarray(corners_4x2, dtype=np.float64).reshape(4, 2)
    edges = np.roll(pts, -1, axis=0) - pts
    side_lengths_px = np.linalg.norm(edges, axis=1)
    mean_side_px = float(np.mean(side_lengths_px))
    if mean_side_px <= 0.0:
        raise ValueError("Degenerate ArUco marker with zero side length")

    pixels_per_meter = mean_side_px / marker_size_m

    dx = float(pts[1, 0] - pts[0, 0])
    dy = float(-(pts[1, 1] - pts[0, 1]))
    theta_rad = float(np.arctan2(dy, dx))

    center = (float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1])))
    return pixels_per_meter, theta_rad, center


def calibrate_frame(
    frame: NDArray[np.uint8],
    marker_size_m: float,
    *,
    t: float = 0.0,
    target_marker_id: int | None = None,
    dictionary_id: int = cv2.aruco.DICT_4X4_50,
    detector: cv2.aruco.ArucoDetector | None = None,
) -> FrameCalibration | None:
    """Detect an ArUco marker in a single frame and return scale and tilt angle.

    Returns ``None`` if no matching marker is detected.
    """
    if marker_size_m <= 0.0:
        raise ValueError("marker_size_m must be positive")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    det = detector if detector is not None else _create_detector(dictionary_id)
    corners_list, ids, _ = det.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None

    flat_ids = ids.flatten()
    selected_idx: int | None = None
    if target_marker_id is not None:
        matches = np.where(flat_ids == target_marker_id)[0]
        if len(matches) == 0:
            return None
        selected_idx = int(matches[0])
    else:
        selected_idx = 0

    ppm, theta_rad, center = _marker_scale_and_angle(
        corners_list[selected_idx].reshape(4, 2), marker_size_m
    )
    return FrameCalibration(
        t=float(t),
        pixels_per_meter=ppm,
        theta_rad=theta_rad,
        marker_id=int(flat_ids[selected_idx]),
        center_px=center,
    )


def calibrate_video(
    video_path: str | Path,
    marker_size_m: float,
    *,
    target_marker_id: int | None = None,
    dictionary_id: int = cv2.aruco.DICT_4X4_50,
    fps_override: float | None = None,
    max_frames: int | None = None,
) -> VideoCalibration:
    """Extract time-series ArUco scale and inclined-plane angle theta(t) from video."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")

    detector = _create_detector(dictionary_id)
    ts: list[float] = []
    thetas: list[float] = []
    ppms: list[float] = []
    resolved_id: int | None = target_marker_id

    try:
        fps = fps_override if fps_override is not None else float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0.0:
            raise ValueError(f"Invalid FPS ({fps}) in {path}; pass fps_override")

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cal = calibrate_frame(
                frame,
                marker_size_m=marker_size_m,
                t=frame_idx / fps,
                target_marker_id=resolved_id,
                detector=detector,
            )
            if cal is not None:
                if resolved_id is None:
                    resolved_id = cal.marker_id
                ts.append(cal.t)
                thetas.append(cal.theta_rad)
                ppms.append(cal.pixels_per_meter)
            frame_idx += 1
            if max_frames is not None and frame_idx >= max_frames:
                break
    finally:
        cap.release()

    if not ts or resolved_id is None:
        raise ValueError(f"No ArUco markers detected in {path}")

    return VideoCalibration(
        t=np.asarray(ts, dtype=np.float64),
        theta_rad=np.unwrap(np.asarray(thetas, dtype=np.float64)),
        pixels_per_meter=np.asarray(ppms, dtype=np.float64),
        fps=float(fps),
        marker_id=resolved_id,
        source=str(path),
    )
