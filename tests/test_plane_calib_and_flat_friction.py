"""End-to-end verification of 3D floor-plane camera calibration and flat-table push friction."""

from __future__ import annotations

import cv2
import mujoco
import numpy as np
import pytest

from export.mjcf_writer import MJCFBodySpec, write_mjcf
from physics.friction import estimate_flat_surface_friction
from physics.oblique import estimate_oblique_contact
from physics.restitution import solref_to_restitution
from tracker.plane_calib import (
    CameraIntrinsics,
    approximate_intrinsics,
    calibrate_plane_from_aruco,
    calibrate_plane_from_points,
    project_pixels_to_plane,
    reconstruct_3d_vertical_plane_trajectory,
)


def _look_at_extrinsics(
    cam_pos_w: np.ndarray, target_w: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact right-handed OpenCV camera (R_cam_world, t_cam_world) looking at target_w."""
    z_cam = target_w - cam_pos_w
    z_cam = z_cam / np.linalg.norm(z_cam)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_cam = np.cross(z_cam, world_up)
    x_cam = x_cam / np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)  # points downward in image
    R_cw = np.vstack([x_cam, y_cam, z_cam])
    t_cw = -(R_cw @ cam_pos_w)
    return R_cw, t_cw


def _project_world_pts(
    pts_w: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(R_cw)
    proj, _ = cv2.projectPoints(
        pts_w.reshape(-1, 3), rvec, t_cw, intrinsics.as_matrix(), intrinsics.dist_array()
    )
    return proj.reshape(-1, 2)


def test_aruco_tilted_table_pose_and_height_parallax_correction() -> None:
    w, h = 1280, 720
    intr = approximate_intrinsics(w, h, hfov_deg=65.0)
    cam_pos = np.array([0.25, -1.05, 0.78], dtype=np.float64)
    R_cw, t_cw = _look_at_extrinsics(cam_pos, np.array([0.0, 0.15, 0.0]))

    # Render a real 120 mm ArUco marker flat on the table (Z = 0) with white quiet border
    marker_size_m = 0.12
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_px = 240
    border_px = 40
    marker_img = cv2.aruco.generateImageMarker(aruco_dict, 0, marker_px)
    patch = np.full((marker_px + 2 * border_px, marker_px + 2 * border_px), 255, dtype=np.uint8)
    patch[border_px : border_px + marker_px, border_px : border_px + marker_px] = marker_img

    # Map patch outer corners (including border) onto Z = 0 plane via exact perspective warp
    full_half = 0.5 * marker_size_m * (marker_px + 2 * border_px) / marker_px
    patch_world = np.array(
        [
            [-full_half, full_half, 0.0],
            [full_half, full_half, 0.0],
            [full_half, -full_half, 0.0],
            [-full_half, -full_half, 0.0],
        ],
        dtype=np.float64,
    )
    dst_corners = _project_world_pts(patch_world, R_cw, t_cw, intr).astype(np.float32)
    s = float(patch.shape[0] - 1)
    src_corners = np.array([[0.0, 0.0], [s, 0.0], [s, s], [0.0, s]], dtype=np.float32)
    H_warp = cv2.getPerspectiveTransform(src_corners, dst_corners)
    frame = np.full((h, w), 210, dtype=np.uint8)
    cv2.warpPerspective(patch, H_warp, (w, h), dst=frame, borderMode=cv2.BORDER_TRANSPARENT)

    calib = calibrate_plane_from_aruco(frame, marker_size_m=marker_size_m, intrinsics=intr)
    assert calib is not None
    assert calib.marker_id == 0
    assert calib.reproj_rmse_px < 0.8
    assert float(np.linalg.norm(calib.cam_pos_world - cam_pos)) < 0.02

    # Verify height-aware projection eliminates tabletop parallax for a 4 cm tall centroid
    true_pts = np.array(
        [[-0.25, 0.10, 0.04], [0.0, 0.30, 0.04], [0.30, 0.45, 0.04]], dtype=np.float64
    )
    uv = _project_world_pts(true_pts, R_cw, t_cw, intr)
    proj_exact = project_pixels_to_plane(uv, calib, z_height_m=0.04)
    proj_naive = project_pixels_to_plane(uv, calib, z_height_m=0.0)

    err_exact = float(np.max(np.linalg.norm(proj_exact[:, :2] - true_pts[:, :2], axis=1)))
    err_naive = float(np.max(np.linalg.norm(proj_naive[:, :2] - true_pts[:, :2], axis=1)))
    assert err_exact < 0.006
    assert err_naive > 0.045


def test_3d_diagonal_bounce_reconstruction_eliminates_perspective_drift() -> None:
    """Oblique toss moving diagonally AWAY from a tilted camera -> exact 3D (solref, mu_s, mu_r)."""
    w, h = 1280, 720
    intr = approximate_intrinsics(w, h, hfov_deg=65.0)
    cam_pos = np.array([0.85, -1.20, 0.85], dtype=np.float64)
    R_cw, t_cw = _look_at_extrinsics(cam_pos, np.array([0.35, 0.65, 0.12]))

    # Calibrate floor plane from 4 table corners (e.g. printed calibration sheet)
    sheet_xy = np.array([[-0.15, 0.15], [0.15, 0.15], [0.15, -0.15], [-0.15, -0.15]])
    sheet_xyz = np.column_stack([sheet_xy, np.zeros(4)])
    sheet_uv = _project_world_pts(sheet_xyz, R_cw, t_cw, intr)
    calib = calibrate_plane_from_points(sheet_uv, sheet_xy, intr, is_square=True)

    # Simulate true 3D MuJoCo condim=6 oblique toss moving diagonally at 55 deg into depth (+Y)
    m, r = 0.04593, 0.02134
    inertia = 0.4 * m * r * r
    true_dr = 0.25
    true_e = solref_to_restitution((0.004, true_dr))
    true_mu_s = 0.14
    true_mu_r = 0.0025
    angle_rad = np.deg2rad(55.0)
    v_horiz = 2.4

    spec = MJCFBodySpec(
        name="diag_toss",
        geom_type="sphere",
        size=(r,),
        mass=m,
        diaginertia=(inertia, inertia, inertia),
        friction=(true_mu_s, 0.005, true_mu_r),
        solref=(0.004, true_dr),
        condim=6,
        cone="elliptic",
        initial_pos=(-0.30, -0.10, 0.55),
        timestep=1.0 / 6000.0,
    )
    model = mujoco.MjModel.from_xml_string(write_mjcf(spec, include_ground=True))
    data = mujoco.MjData(model)
    data.qvel[0] = v_horiz * float(np.cos(angle_rad))
    data.qvel[1] = v_horiz * float(np.sin(angle_rad))
    mujoco.mj_forward(model, data)

    fps = 60.0
    n_frames = 155
    t_arr = np.arange(n_frames, dtype=np.float64) / fps
    xyz_true = np.empty((n_frames, 3), dtype=np.float64)
    for k in range(n_frames):
        xyz_true[k] = data.xpos[1].copy()
        mujoco.mj_step(model, data, nstep=100)

    # Project 3D trajectory into noisy 60 FPS tilted camera pixels
    rng = np.random.default_rng(19)
    uv_obs = _project_world_pts(xyz_true, R_cw, t_cw, intr) + rng.normal(
        0.0, 0.75, size=(n_frames, 2)
    )

    # Identify contact frames (near floor z <= r + 0.006) just as impact troughs / settled tail provide
    contact_idx = np.where(xyz_true[:, 2] <= r + 0.006)[0]
    assert len(contact_idx) >= 10

    pts_rec, s_rec = reconstruct_3d_vertical_plane_trajectory(
        uv_obs, calib, contact_pixel_indices=contact_idx.tolist(), contact_z_m=r
    )

    # 3D reconstruction eliminates perspective depth drift to millimeter accuracy
    z_err_rmse = float(np.sqrt(np.mean((pts_rec[:, 2] - xyz_true[:, 2]) ** 2)))
    assert z_err_rmse < 0.005

    # Joint 2D oblique + rolling SysID recovers all 3 contact parameters from the tilted camera
    est = estimate_oblique_contact(t_arr, s_rec, pts_rec[:, 2], mass_kg=m, radius_m=r)
    assert abs(est.restitution - true_e) < 0.04
    assert not est.sliding_friction_is_lower_bound
    assert abs(est.sliding_friction - true_mu_s) < 0.03
    assert est.rolling_observed
    assert abs(est.rolling_friction - true_mu_r) / true_mu_r < 0.35


def test_reconstruct_3d_rejects_optical_axis_degeneracy() -> None:
    intr = approximate_intrinsics(1280, 720)
    cam_pos = np.array([0.0, -1.0, 0.8], dtype=np.float64)
    R_cw, t_cw = _look_at_extrinsics(cam_pos, np.array([0.0, 0.0, 0.0]))
    sheet_xy = np.array([[-0.1, 0.1], [0.1, 0.1], [0.1, -0.1], [-0.1, -0.1]])
    calib = calibrate_plane_from_points(
        _project_world_pts(np.column_stack([sheet_xy, np.zeros(4)]), R_cw, t_cw, intr),
        sheet_xy,
        intr,
        is_square=True,
    )
    # Motion plane x = 0 passes directly through cam_pos = (0, -1, 0.8) -> unobservable depth
    pts = np.array([[0.0, 0.0, 0.1], [0.0, 0.2, 0.2], [0.0, 0.4, 0.0]], dtype=np.float64)
    uv = _project_world_pts(pts, R_cw, t_cw, intr)
    with pytest.raises(ValueError, match="optical center"):
        reconstruct_3d_vertical_plane_trajectory(
            uv, calib, plane_point_xy=(0.0, 0.0), plane_dir_xy=(0.0, 1.0)
        )


def test_flat_table_push_flick_friction_from_tilted_camera_mujoco_box() -> None:
    """Flick a box diagonally across a flat table under a 35-deg tilted camera -> exact mu_k."""
    w, h = 1280, 720
    intr = approximate_intrinsics(w, h, hfov_deg=65.0)
    cam_pos = np.array([-0.20, -1.05, 0.78], dtype=np.float64)
    R_cw, t_cw = _look_at_extrinsics(cam_pos, np.array([0.15, 0.20, 0.0]))
    sheet_xy = np.array([[-0.10, 0.10], [0.10, 0.10], [0.10, -0.10], [-0.10, -0.10]])
    calib = calibrate_plane_from_points(
        _project_world_pts(np.column_stack([sheet_xy, np.zeros(4)]), R_cw, t_cw, intr),
        sheet_xy,
        intr,
        is_square=True,
    )

    # Real MuJoCo sliding box (8 x 8 x 5 cm), true kinetic friction mu_k = 0.32
    mass = 0.25
    hx, hy, hz = 0.04, 0.04, 0.025
    true_mu_k = 0.32
    ix = mass * (4 * hy**2 + 4 * hz**2) / 12.0
    iy = mass * (4 * hx**2 + 4 * hz**2) / 12.0
    iz = mass * (4 * hx**2 + 4 * hy**2) / 12.0
    spec = MJCFBodySpec(
        name="sliding_box",
        geom_type="box",
        size=(hx, hy, hz),
        mass=mass,
        diaginertia=(ix, iy, iz),
        friction=(true_mu_k, 0.005, 0.0001),
        solref=(0.004, 1.0),
        cone="elliptic",
        initial_pos=(-0.25, -0.15, hz),
        timestep=1.0 / 6000.0,
    )
    model = mujoco.MjModel.from_xml_string(write_mjcf(spec, include_ground=True))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Apply a 0.15 s diagonal finger-push force, then release and let it slide to a full stop
    push_dir = np.array([0.8, 0.6], dtype=np.float64)
    fps = 60.0
    n_frames = 75
    t_arr = np.arange(n_frames, dtype=np.float64) / fps
    xyz_true = np.empty((n_frames, 3), dtype=np.float64)
    for k in range(n_frames):
        xyz_true[k] = data.xpos[1].copy()
        for _ in range(100):
            if data.time < 0.15:
                data.xfrc_applied[1, 0] = 3.8 * push_dir[0]
                data.xfrc_applied[1, 1] = 3.8 * push_dir[1]
            else:
                data.xfrc_applied[1, :] = 0.0
            mujoco.mj_step(model, data)

    rng = np.random.default_rng(123)
    uv_obs = _project_world_pts(xyz_true, R_cw, t_cw, intr) + rng.normal(
        0.0, 0.8, size=(n_frames, 2)
    )
    xy_table = project_pixels_to_plane(uv_obs, calib, z_height_m=hz)[:, :2]

    est = estimate_flat_surface_friction(t_arr, xy_table, auto_trim_push=True)
    assert abs(est.mu_kinetic - true_mu_k) < 0.025
    assert est.release_time_s >= 0.14
    assert est.fit_rmse_m < 0.004
    # Direction matches push vector
    dot_dir = est.slide_dir_xy[0] * push_dir[0] + est.slide_dir_xy[1] * push_dir[1]
    assert dot_dir > 0.995


def test_flat_surface_friction_exiting_frame_without_stopping() -> None:
    rng = np.random.default_rng(55)
    t = np.arange(32, dtype=np.float64) / 60.0
    true_mu = 0.18
    v0 = 2.1
    s = v0 * t - 0.5 * true_mu * 9.81 * t * t + rng.normal(0.0, 0.0015, size=len(t))
    est = estimate_flat_surface_friction(t, s, auto_trim_push=True)
    assert abs(est.mu_kinetic - true_mu) < 0.015
    assert est.fit_rmse_m < 0.003


def test_flat_surface_friction_rejects_stationary_object() -> None:
    rng = np.random.default_rng(9)
    t = np.arange(30, dtype=np.float64) / 60.0
    xy = rng.normal(0.0, 0.001, size=(len(t), 2))
    with pytest.raises(ValueError):
        estimate_flat_surface_friction(t, xy)
