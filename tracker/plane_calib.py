"""3D floor/tabletop camera pose calibration and exact monocular ray-plane reconstruction.

Eliminates the fronto-parallel camera assumption so tilted robot cameras and desk webcams
can measure exact metric 2D tabletop trajectories (X, Y) and 3D vertical-plane bounce
trajectories (X, Y, Z) without perspective depth drift.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

from tracker.aruco_calib import _create_detector


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsic parameters and radial/tangential distortion coefficients."""

    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError("Focal lengths fx and fy must be strictly positive")
        if not (
            math.isfinite(self.fx)
            and math.isfinite(self.fy)
            and math.isfinite(self.cx)
            and math.isfinite(self.cy)
        ):
            raise ValueError("Camera intrinsic parameters must be finite")

    def as_matrix(self) -> NDArray[np.float64]:
        """Return 3x3 pinhole camera matrix K."""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def dist_array(self) -> NDArray[np.float64]:
        """Return 5-element distortion vector."""
        return np.asarray(self.dist_coeffs, dtype=np.float64)


@dataclass(frozen=True)
class FloorPlaneCalibration:
    """Extrinsic camera pose relative to the horizontal floor/tabletop plane Z = 0 (+Z up)."""

    camera_matrix: NDArray[np.float64]
    dist_coeffs: NDArray[np.float64]
    R_cam_world: NDArray[np.float64]
    t_cam_world: NDArray[np.float64]
    cam_pos_world: NDArray[np.float64]
    H_img_to_floor: NDArray[np.float64]
    reproj_rmse_px: float
    marker_id: int | None = None


def approximate_intrinsics(
    width_px: int,
    height_px: int,
    *,
    hfov_deg: float = 65.0,
) -> CameraIntrinsics:
    """Construct pinhole intrinsics from image resolution and horizontal field of view."""
    if width_px <= 0 or height_px <= 0:
        raise ValueError("Image dimensions must be strictly positive")
    if not (5.0 < hfov_deg < 170.0):
        raise ValueError(f"hfov_deg must lie in (5, 170), got {hfov_deg}")
    f = 0.5 * float(width_px) / math.tan(0.5 * math.radians(hfov_deg))
    return CameraIntrinsics(
        fx=f,
        fy=f,
        cx=0.5 * float(width_px),
        cy=0.5 * float(height_px),
    )


def calibrate_plane_from_points(
    image_points_px: NDArray[np.float64],
    world_points_xy_m: NDArray[np.float64],
    intrinsics: CameraIntrinsics,
    *,
    is_square: bool = False,
    marker_id: int | None = None,
) -> FloorPlaneCalibration:
    """Solve camera pose relative to the Z = 0 floor plane from >= 4 coplanar correspondences.

    World coordinates must form a right-handed frame on the floor/table with +Z pointing UP
    into the hemisphere containing the camera.
    """
    img_pts = np.asarray(image_points_px, dtype=np.float64).reshape(-1, 2)
    w_xy = np.asarray(world_points_xy_m, dtype=np.float64).reshape(-1, 2)
    if len(img_pts) < 4 or len(img_pts) != len(w_xy):
        raise ValueError("At least 4 matching 2D image/world correspondences are required")
    if not (np.all(np.isfinite(img_pts)) and np.all(np.isfinite(w_xy))):
        raise ValueError("Correspondence coordinates must be finite")

    obj_pts = np.column_stack([w_xy, np.zeros(len(w_xy), dtype=np.float64)])
    K = intrinsics.as_matrix()
    dist = intrinsics.dist_array()

    if is_square and len(obj_pts) == 4:
        flag = cv2.SOLVEPNP_IPPE_SQUARE
    elif len(obj_pts) == 4:
        flag = cv2.SOLVEPNP_IPPE
    else:
        flag = cv2.SOLVEPNP_ITERATIVE

    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=flag)
    if not ok:
        raise ValueError("cv2.solvePnP failed to solve floor-plane camera pose")

    rvec, tvec = cv2.solvePnPRefineLM(obj_pts, img_pts, K, dist, rvec, tvec)
    R_cw, _ = cv2.Rodrigues(rvec)
    t_cw = tvec.reshape(3).astype(np.float64)
    cam_pos_w = -(R_cw.T @ t_cw)

    # Ensure +Z points into the hemisphere containing the camera (enforce right-handed Z > 0)
    if cam_pos_w[2] < 0.0:
        flip_x = np.diag([1.0, -1.0, -1.0])
        R_cw = R_cw @ flip_x
        cam_pos_w = -(R_cw.T @ t_cw)

    if cam_pos_w[2] <= 1e-4:
        raise ValueError("Camera optical center lies on or below the calibrated floor plane")

    proj, _ = cv2.projectPoints(obj_pts, cv2.Rodrigues(R_cw)[0], t_cw, K, dist)
    reproj_err = proj.reshape(-1, 2) - img_pts
    reproj_rmse = float(np.sqrt(np.mean(np.sum(reproj_err**2, axis=1))))

    # Exact floor-to-image homography H_w2i = K @ [r1, r2, t], invert for undistorted image -> floor
    H_w2i = K @ np.column_stack([R_cw[:, 0], R_cw[:, 1], t_cw])
    H_i2w = np.linalg.inv(H_w2i)
    H_i2w = H_i2w / H_i2w[2, 2]

    return FloorPlaneCalibration(
        camera_matrix=K,
        dist_coeffs=dist,
        R_cam_world=R_cw,
        t_cam_world=t_cw,
        cam_pos_world=cam_pos_w,
        H_img_to_floor=H_i2w,
        reproj_rmse_px=reproj_rmse,
        marker_id=marker_id,
    )


def calibrate_plane_auto_hfov(
    image_points_px: NDArray[np.float64],
    world_points_xy_m: NDArray[np.float64],
    width_px: int,
    height_px: int,
    *,
    hfov_bounds_deg: tuple[float, float] = (40.0, 90.0),
    is_square: bool = False,
) -> tuple[FloorPlaneCalibration, float]:
    """Jointly solve unknown camera HFOV and 3D floor-plane pose from a known flat rectangle.

    Eliminates the need for pre-calibrated camera intrinsics when filming with an arbitrary
    phone or webcam: minimizes PnP reprojection error over ``hfov_deg`` to recover both
    effective focal length and full 3D camera extrinsics.
    """
    lo, hi = float(hfov_bounds_deg[0]), float(hfov_bounds_deg[1])
    if not (10.0 <= lo < hi <= 150.0):
        raise ValueError(f"Invalid hfov_bounds_deg={hfov_bounds_deg}")

    def _reproj(hfov: float) -> float:
        try:
            cal = calibrate_plane_from_points(
                image_points_px,
                world_points_xy_m,
                approximate_intrinsics(width_px, height_px, hfov_deg=hfov),
                is_square=is_square,
            )
            return cal.reproj_rmse_px
        except ValueError:
            return 1e6

    grid = np.linspace(lo, hi, 25)
    best_g = float(min(grid, key=_reproj))
    step = (hi - lo) / 24.0
    opt = minimize_scalar(
        _reproj,
        bounds=(max(lo, best_g - 1.5 * step), min(hi, best_g + 1.5 * step)),
        method="bounded",
        options={"xatol": 0.05},
    )
    hfov_opt = float(opt.x)
    calib = calibrate_plane_from_points(
        image_points_px,
        world_points_xy_m,
        approximate_intrinsics(width_px, height_px, hfov_deg=hfov_opt),
        is_square=is_square,
    )
    return calib, hfov_opt


def calibrate_plane_from_aruco(
    frame: NDArray[np.uint8],
    marker_size_m: float,
    intrinsics: CameraIntrinsics,
    *,
    target_marker_id: int | None = None,
    dictionary_id: int = cv2.aruco.DICT_4X4_50,
    detector: cv2.aruco.ArucoDetector | None = None,
) -> FloorPlaneCalibration | None:
    """Detect a flat ArUco marker on the floor/tabletop and solve full 3D camera pose.

    Places the marker centered at ``(0, 0, 0)`` in the ``Z = 0`` plane with ``+X`` along
    the marker's top edge (TL -> TR), ``+Y`` along (BL -> TL), and ``+Z`` pointing up out
    of the surface. Returns ``None`` if no matching marker is detected.
    """
    if marker_size_m <= 0.0 or not math.isfinite(marker_size_m):
        raise ValueError("marker_size_m must be finite and strictly positive")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    det = detector if detector is not None else _create_detector(dictionary_id)
    corners_list, ids, _ = det.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None

    flat_ids = ids.flatten()
    if target_marker_id is not None:
        matches = np.where(flat_ids == target_marker_id)[0]
        if len(matches) == 0:
            return None
        sel = int(matches[0])
    else:
        sel = 0

    half = 0.5 * float(marker_size_m)
    # OpenCV ArUco corner order is [TL, TR, BR, BL]; right-handed +Z points UP out of table
    world_xy = np.array(
        [[-half, half], [half, half], [half, -half], [-half, -half]],
        dtype=np.float64,
    )
    img_pts = corners_list[sel].reshape(4, 2).astype(np.float64)
    return calibrate_plane_from_points(
        img_pts,
        world_xy,
        intrinsics,
        is_square=True,
        marker_id=int(flat_ids[sel]),
    )


def pixels_to_world_rays(
    uv_px: NDArray[np.float64], calib: FloorPlaneCalibration
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert pixel coordinates ``(N, 2)`` into world-frame camera origin and unit ray directions."""
    pts = np.asarray(uv_px, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return calib.cam_pos_world.copy(), np.empty((0, 3), dtype=np.float64)

    undist = cv2.undistortPoints(
        pts.reshape(-1, 1, 2), calib.camera_matrix, calib.dist_coeffs
    ).reshape(-1, 2)
    dirs_cam = np.column_stack([undist, np.ones(len(pts), dtype=np.float64)])
    dirs_w = dirs_cam @ calib.R_cam_world  # row-wise R^T @ d_cam
    norms = np.linalg.norm(dirs_w, axis=1, keepdims=True)
    dirs_w = dirs_w / np.maximum(norms, 1e-12)
    return calib.cam_pos_world.copy(), dirs_w


def project_pixels_to_plane(
    uv_px: NDArray[np.float64],
    calib: FloorPlaneCalibration,
    *,
    z_height_m: float = 0.0,
) -> NDArray[np.float64]:
    """Intersect camera rays from ``uv_px`` ``(N, 2)`` with horizontal plane ``Z = z_height_m``.

    Setting ``z_height_m`` to the tracked centroid height above the table (e.g. sphere radius
    or half box height) eliminates height-induced parallax error on tilted tabletop cameras.
    Returns ``(N, 3)`` world coordinates ``(X, Y, z_height_m)``.
    """
    origin_w, dirs_w = pixels_to_world_rays(uv_px, calib)
    dz = dirs_w[:, 2]
    if np.any(np.abs(dz) < 1e-6):
        raise ValueError("One or more camera rays are nearly parallel to the horizontal floor plane")
    lam = (float(z_height_m) - float(origin_w[2])) / dz
    if np.any(lam <= 0.0):
        raise ValueError("Ray-plane intersection lies behind the camera optical center")
    return origin_w[None, :] + lam[:, None] * dirs_w


def reconstruct_3d_vertical_plane_trajectory(
    uv_px: NDArray[np.float64],
    calib: FloorPlaneCalibration,
    *,
    contact_pixel_indices: Sequence[int] | None = None,
    contact_z_m: float = 0.0,
    plane_point_xy: tuple[float, float] | None = None,
    plane_dir_xy: tuple[float, float] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Reconstruct exact 3D ``(X, Y, Z)`` and along-track ``s`` for a vertical-plane trajectory.

    Any gravity-driven bounce or oblique toss without sideways aerodynamic lift moves inside
    a single vertical plane passing through its floor contact points. Either supply
    ``contact_pixel_indices`` (>= 2 frames where the centroid is at height ``contact_z_m``,
    such as bounce troughs or settled rolling frames) or an explicit vertical plane via
    ``plane_point_xy`` and ``plane_dir_xy``.

    Returns ``(pts_xyz_m, s_along_m)`` where ``pts_xyz_m`` has shape ``(N, 3)`` and
    ``s_along_m`` is the signed horizontal travel coordinate along the motion plane.
    """
    pts = np.asarray(uv_px, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        raise ValueError("At least 2 pixel observations are required for 3D reconstruction")

    if plane_point_xy is not None and plane_dir_xy is not None:
        p0_xy = np.asarray(plane_point_xy, dtype=np.float64)
        u_xy = np.asarray(plane_dir_xy, dtype=np.float64)
        u_norm = float(np.linalg.norm(u_xy))
        if u_norm < 1e-9:
            raise ValueError("plane_dir_xy must be non-zero")
        u_xy = u_xy / u_norm
    elif contact_pixel_indices is not None and len(contact_pixel_indices) >= 2:
        idx_arr = np.asarray(contact_pixel_indices, dtype=int)
        contact_xyz = project_pixels_to_plane(pts[idx_arr], calib, z_height_m=contact_z_m)
        c_xy = contact_xyz[:, :2]
        p0_xy = c_xy[0].copy()
        centered = c_xy - np.mean(c_xy, axis=0, keepdims=True)
        _, svals, vt = np.linalg.svd(centered, full_matrices=False)
        if float(svals[0]) < 1e-4:
            raise ValueError(
                "Contact points are too close together (<0.1 mm) to determine the vertical motion plane"
            )
        u_xy = vt[0]
        # Orient u_xy along the direction from first to last contact point
        if float(np.dot(c_xy[-1] - c_xy[0], u_xy)) < 0.0:
            u_xy = -u_xy
        p0_xy = np.mean(c_xy, axis=0)
    else:
        raise ValueError(
            "Provide either contact_pixel_indices (>= 2) or explicit (plane_point_xy, plane_dir_xy)"
        )

    normal_w = np.array([-float(u_xy[1]), float(u_xy[0]), 0.0], dtype=np.float64)
    p0_w = np.array([float(p0_xy[0]), float(p0_xy[1]), 0.0], dtype=np.float64)

    origin_w, dirs_w = pixels_to_world_rays(pts, calib)
    plane_dist = float(np.dot(normal_w, p0_w - origin_w))
    if abs(plane_dist) < 1e-3:
        raise ValueError(
            "Degenerate viewing geometry: motion plane passes through the camera optical center "
            "(object is traveling directly along the optical axis)"
        )

    denom = dirs_w @ normal_w
    if np.any(np.abs(denom) < 1e-6):
        raise ValueError("One or more camera rays are nearly parallel to the vertical motion plane")

    lam = plane_dist / denom
    if np.any(lam <= 0.0):
        raise ValueError("Vertical-plane ray intersection lies behind the camera optical center")

    pts_xyz = origin_w[None, :] + lam[:, None] * dirs_w
    s_along = (pts_xyz[:, 0] - float(pts_xyz[0, 0])) * float(u_xy[0]) + (
        pts_xyz[:, 1] - float(pts_xyz[0, 1])
    ) * float(u_xy[1])
    return pts_xyz, s_along
