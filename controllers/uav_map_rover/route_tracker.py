"""Closed-loop route tracking and onboard LiDAR/RGB-D obstacle avoidance.

This module consumes ONLY onboard rover sensors (GPS, IMU, wheel encoders,
3-layer LiDAR, RGB-D depth) and the UAV sensor-derived prior map (`uav_map.npz`).
It has zero access to Webots simulator ground truth.
"""
from collections import deque
from dataclasses import dataclass, field
import heapq
import math
from time import perf_counter

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label

from survey_map import BLOCKED, FREE, NEIGHBORS, UNKNOWN, Grid
from survey_refinement import select_dynamic_patches


WHEEL_RADIUS_M = 0.09
TRACK_WIDTH_M = 0.41
MAX_WHEEL_RAD_S = 9.5  # Slightly below ResearchRoverWheel maxVelocity (10 rad/s)

LIDAR_OFFSET_BODY = np.array([0.0, 0.0, 0.37], dtype=float)
LIDAR_LAYER_ELEVATIONS_RAD = (0.075, 0.0, -0.075)  # top, middle, bottom (vfov=0.15)

DEPTH_OFFSET_BODY = np.array([0.26, 0.0, 0.30], dtype=float)
DEPTH_PITCH_RAD = 0.08
DEPTH_FOV_RAD = math.pi / 2.0


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def rotation_2d(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=float)


def gravity_rotation(roll, pitch):
    """Rotate body-frame vectors to gravity-aligned (level) rover frame."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=float)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)
    return ry @ rx


def wheel_velocities_rad_s(v_mps, w_rad_s):
    """Differential/skid-steer wheel angular speeds with proportional saturation."""
    left = (v_mps - 0.5 * TRACK_WIDTH_M * w_rad_s) / WHEEL_RADIUS_M
    right = (v_mps + 0.5 * TRACK_WIDTH_M * w_rad_s) / WHEEL_RADIUS_M
    peak = max(abs(left), abs(right), MAX_WHEEL_RAD_S)
    scale = MAX_WHEEL_RAD_S / peak
    return float(left * scale), float(right * scale)


def sample_ground_z(grid, ground_z_m, xy):
    """Bilinearly sample UAV sensor-derived ground elevation at ENU xy points."""
    pts = np.atleast_2d(np.asarray(xy, dtype=float))
    out = np.full(len(pts), np.nan, dtype=float)
    if len(pts) == 0:
        return out
    rows_n, cols_n = grid.shape
    c_f = (pts[:, 0] - grid.origin[0]) / grid.resolution - 0.5
    r_f = (pts[:, 1] - grid.origin[1]) / grid.resolution - 0.5

    r0 = np.floor(r_f).astype(int)
    c0 = np.floor(c_f).astype(int)
    dr = r_f - r0
    dc = c_f - c0

    in_bilin = (r0 >= 0) & (r0 + 1 < rows_n) & (c0 >= 0) & (c0 + 1 < cols_n)
    if np.any(in_bilin):
        rr, cc = r0[in_bilin], c0[in_bilin]
        z00 = ground_z_m[rr, cc]
        z01 = ground_z_m[rr, cc + 1]
        z10 = ground_z_m[rr + 1, cc]
        z11 = ground_z_m[rr + 1, cc + 1]
        valid = np.isfinite(z00) & np.isfinite(z01) & np.isfinite(z10) & np.isfinite(z11)
        idx = np.flatnonzero(in_bilin)[valid]
        if idx.size:
            a = dc[idx]
            b = dr[idx]
            out[idx] = ((1.0 - b) * ((1.0 - a) * z00[valid] + a * z01[valid])
                        + b * ((1.0 - a) * z10[valid] + a * z11[valid]))

    missing = ~np.isfinite(out)
    if np.any(missing):
        rn = np.floor((pts[missing, 1] - grid.origin[1]) / grid.resolution).astype(int)
        cn = np.floor((pts[missing, 0] - grid.origin[0]) / grid.resolution).astype(int)
        inside = (rn >= 0) & (rn < rows_n) & (cn >= 0) & (cn < cols_n)
        idx = np.flatnonzero(missing)[inside]
        if idx.size:
            out[idx] = ground_z_m[rn[inside], cn[inside]]
    return out


def _bin_points_2d(body_xy, enu_xy, cell_size=0.10, min_count=2):
    """Filter sparse sensor noise by requiring multiple hits per fine spatial bin."""
    if len(body_xy) == 0:
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float)
    keys = np.floor(body_xy / cell_size).astype(int)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    keep_bins = np.flatnonzero(counts >= min_count)
    if keep_bins.size == 0:
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float)
    b_out = np.empty((keep_bins.size, 2), dtype=float)
    e_out = np.empty((keep_bins.size, 2), dtype=float)
    for k, bin_id in enumerate(keep_bins):
        mask = inverse == bin_id
        b_out[k] = body_xy[mask].mean(axis=0)
        e_out[k] = enu_xy[mask].mean(axis=0)
    return b_out, e_out


def _filter_lidar_body_points(body, pose_xyz, rpy, grid, ground_z_m, z_bias=0.0):
    """Project body-frame LiDAR returns to ENU, reject smooth sloped ground, and bin."""
    if len(body) == 0:
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float)
    pose_xyz = np.asarray(pose_xyz, dtype=float)
    roll, pitch, yaw = map(float, rpy)
    r_grav = gravity_rotation(roll, pitch)
    r_yaw = rotation_2d(yaw)

    grav = body @ r_grav.T
    enu_xy = pose_xyz[:2] + grav[:, :2] @ r_yaw.T
    enu_z = pose_xyz[2] + grav[:, 2]
    horiz = np.hypot(body[:, 0], body[:, 1])

    prior_z = sample_ground_z(grid, ground_z_m, enu_xy)
    has_prior = np.isfinite(prior_z)
    h_above = (enu_z - z_bias) - prior_z

    # Filter overhead tree canopy above rover clearance (>0.70 m vs 0.42 m rover height)
    # while keeping full 0.16 m low-obstacle sensitivity.
    obs_known = has_prior & (h_above >= 0.16) & (h_above <= 0.70)
    obs_unknown = (~has_prior) & (body[:, 2] >= 0.18 + 0.26 * horiz) & (body[:, 2] <= 0.75)
    keep = obs_known | obs_unknown
    if not np.any(keep):
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float)

    body_obs = grav[keep, :2]
    enu_obs = enu_xy[keep]
    close = np.hypot(body_obs[:, 0], body_obs[:, 1]) <= 1.15
    far_b, far_e = _bin_points_2d(body_obs[~close], enu_obs[~close], cell_size=0.10, min_count=2)
    if np.any(close):
        close_b, close_e = _bin_points_2d(body_obs[close], enu_obs[close], cell_size=0.08, min_count=1)
        if len(far_b):
            return np.vstack((close_b, far_b)), np.vstack((close_e, far_e))
        return close_b, close_e
    return far_b, far_e


def extract_pointcloud_obstacles(lidar_points_xyz, pose_xyz, rpy, grid, ground_z_m,
                                 z_bias=0.0, max_range=5.0,
                                 sensor_offset_body=LIDAR_OFFSET_BODY):
    """Extract obstacles from a 3D LiDAR point cloud in sensor FLU frame (e.g. ROS 2 PointCloud2)."""
    pts = np.asarray(lidar_points_xyz, dtype=float).reshape(-1, 3)
    if len(pts) == 0:
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float)
    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    if len(pts) == 0:
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float)
    dist = np.linalg.norm(pts, axis=1)
    in_range = (dist > 0.28) & (dist < min(max_range, 7.8))
    pts = pts[in_range]
    if len(pts) == 0:
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float)
    body = pts + np.asarray(sensor_offset_body, dtype=float)
    not_self = ~((np.abs(body[:, 0]) < 0.32) & (np.abs(body[:, 1]) < 0.27))
    return _filter_lidar_body_points(body[not_self], pose_xyz, rpy, grid, ground_z_m, z_bias=z_bias)


def extract_lidar_obstacles(layer_ranges, pose_xyz, rpy, grid, ground_z_m,
                            z_bias=0.0, max_range=5.0,
                            elevations=LIDAR_LAYER_ELEVATIONS_RAD,
                            azimuth_order="cw"):
    """Extract obstacle points from multi-layer LiDAR, rejecting smooth sloped ground.

    Returns (body_xy, enu_xy) arrays of shape (N, 2).
    `azimuth_order='cw'` matches Webots (pi -> -pi); `'ccw'` matches Gazebo (-pi -> +pi).
    """
    body_chunks = []
    for ranges, el in zip(layer_ranges, elevations):
        arr = np.asarray(ranges, dtype=float).ravel()
        n = arr.size
        if n == 0:
            continue
        if azimuth_order == "ccw":
            angles = np.linspace(-math.pi, math.pi, n, endpoint=False)
        else:
            angles = np.linspace(math.pi, -math.pi, n, endpoint=False)
        valid = np.isfinite(arr) & (arr > 0.28) & (arr < min(max_range, 7.8))
        if not np.any(valid):
            continue
        r = arr[valid]
        az = angles[valid]
        ce, se = math.cos(el), math.sin(el)
        bx = LIDAR_OFFSET_BODY[0] + r * ce * np.cos(az)
        by = LIDAR_OFFSET_BODY[1] + r * ce * np.sin(az)
        bz = LIDAR_OFFSET_BODY[2] + r * se
        not_self = ~((np.abs(bx) < 0.32) & (np.abs(by) < 0.27))
        if np.any(not_self):
            body_chunks.append(np.column_stack((bx[not_self], by[not_self], bz[not_self])))

    if not body_chunks:
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float)

    return _filter_lidar_body_points(np.vstack(body_chunks), pose_xyz, rpy, grid, ground_z_m, z_bias=z_bias)


def extract_rgbd_obstacles(depth_image, pose_xyz, rpy, grid, ground_z_m,
                           z_bias=0.0, fov=DEPTH_FOV_RAD, stride=6, max_range=4.0):
    """Extract low obstacles and drop hazards from onboard RGB-D depth.

    Returns (body_xy, enu_xy, drop_count).
    """
    depth = np.asarray(depth_image, dtype=float)
    if depth.ndim != 2 or depth.size == 0:
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float), 0
    height, width = depth.shape
    sub = depth[::stride, ::stride]
    valid = np.isfinite(sub) & (sub > 0.25) & (sub < max_range)
    if not np.any(valid):
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float), 0

    rows, cols = np.nonzero(valid)
    u = cols * stride
    v = rows * stride
    d = sub[valid]

    focal = width / (2.0 * math.tan(fov / 2.0))
    cam_pts = np.column_stack((
        d,
        -(u - (width - 1) / 2.0) * d / focal,
        -(v - (height - 1) / 2.0) * d / focal,
    ))
    cp, sp = math.cos(DEPTH_PITCH_RAD), math.sin(DEPTH_PITCH_RAD)
    ry_cam = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)
    body = cam_pts @ ry_cam.T + DEPTH_OFFSET_BODY

    not_self = ~((body[:, 0] < 0.34) & (np.abs(body[:, 1]) < 0.28) & (body[:, 2] < 0.36))
    body = body[not_self]
    if len(body) == 0:
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float), 0

    pose_xyz = np.asarray(pose_xyz, dtype=float)
    roll, pitch, yaw = map(float, rpy)
    grav = body @ gravity_rotation(roll, pitch).T
    enu_xy = pose_xyz[:2] + grav[:, :2] @ rotation_2d(yaw).T
    enu_z = pose_xyz[2] + grav[:, 2]
    horiz = np.hypot(grav[:, 0], grav[:, 1])

    prior_z = sample_ground_z(grid, ground_z_m, enu_xy)
    has_prior = np.isfinite(prior_z)
    h_above = (enu_z - z_bias) - prior_z

    # Ignore overhead tree foliage above rover roof clearance (>0.70 m vs 0.42 m rover height)
    # while keeping full 0.15 m ground-obstacle sensitivity (e.g. lying casualties, low shrubs).
    raised_known = has_prior & (horiz <= 3.8) & (h_above >= 0.15) & (h_above <= 0.70)
    drop_known = has_prior & (horiz <= 2.8) & (h_above <= -0.28)
    raised_unknown = (~has_prior) & (horiz <= 3.2) & (body[:, 2] >= 0.18 + 0.28 * horiz) & (body[:, 2] <= 0.75)
    drop_unknown = (~has_prior) & (horiz <= 2.4) & (body[:, 2] <= -0.28 - 0.32 * horiz)

    drops = drop_known | drop_unknown
    keep = raised_known | raised_unknown | drops
    if not np.any(keep):
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float), 0

    body_obs, enu_obs = _bin_points_2d(grav[keep, :2], enu_xy[keep], cell_size=0.10, min_count=3)
    drop_bins, _ = _bin_points_2d(grav[drops, :2], enu_xy[drops], cell_size=0.14, min_count=4)
    return body_obs, enu_obs, int(len(drop_bins))


class RoverPoseEstimator:
    """Fuse onboard wheel encoders, IMU attitude, and noisy GPS in ENU."""

    def __init__(self, initial_xyz, initial_yaw):
        self.xyz = np.asarray(initial_xyz, dtype=float).copy()
        self.yaw = float(initial_yaw)
        self.prev_wheels = None
        self.prev_yaw = float(initial_yaw)
        self.gps_window = deque(maxlen=12)
        self.gps_window.append(self.xyz[:2].copy())
        self.yaw_window = deque(maxlen=6)
        self.yaw_window.append(float(initial_yaw))
        self.speed_mps = 0.0
        self.yaw_rate_rad_s = 0.0
        self.z_bias_m = 0.0

    def update(self, gps_xyz, rpy, wheel_rad, dt, grid=None, ground_z_m=None):
        gps_xyz = np.asarray(gps_xyz, dtype=float)
        wheel_rad = np.asarray(wheel_rad, dtype=float)
        roll, pitch, yaw = map(float, rpy)
        dt = max(float(dt), 1e-3)

        if self.prev_wheels is None:
            self.prev_wheels = wheel_rad.copy()
        dl, dr = (wheel_rad - self.prev_wheels) * WHEEL_RADIUS_M
        self.prev_wheels = wheel_rad.copy()

        ds = 0.5 * (dl + dr) * math.cos(pitch)
        mid_yaw = wrap_angle(self.prev_yaw + 0.5 * wrap_angle(yaw - self.prev_yaw))
        pred_xy = self.xyz[:2] + np.array([ds * math.cos(mid_yaw), ds * math.sin(mid_yaw)])

        if np.isfinite(gps_xyz).all():
            self.gps_window.append(gps_xyz[:2].copy())
            self.xyz[:2] = 0.75 * pred_xy + 0.25 * gps_xyz[:2]
            self.xyz[2] = 0.72 * self.xyz[2] + 0.28 * gps_xyz[2]
        else:
            self.xyz[:2] = pred_xy

        self.yaw_window.append(yaw)
        wheel_speed = abs(ds) / dt
        wheel_yaw_rate = abs(dr - dl) / (TRACK_WIDTH_M * dt)

        # Use multi-step averaged GPS/IMU windows to detect genuine slope slip or rotation
        # without being tripped by single-step 4 cm GPS or 3 mrad IMU noise.
        gps_slide_speed = 0.0
        if len(self.gps_window) >= 12:
            pts = np.asarray(self.gps_window)
            early = pts[:5].mean(axis=0)
            late = pts[-5:].mean(axis=0)
            drift = float(np.linalg.norm(late - early))
            gps_slide_speed = max(0.0, drift - 0.06) / (7.0 * dt)

        imu_yaw_rate = 0.0
        if len(self.yaw_window) >= 6:
            dyaw = abs(wrap_angle(self.yaw_window[-1] - self.yaw_window[0]))
            imu_yaw_rate = max(0.0, dyaw - 0.018) / ((len(self.yaw_window) - 1) * dt)

        raw_speed = max(wheel_speed, gps_slide_speed)
        raw_yaw_rate = max(wheel_yaw_rate, imu_yaw_rate)
        self.speed_mps = 0.50 * self.speed_mps + 0.50 * raw_speed
        self.yaw_rate_rad_s = 0.50 * self.yaw_rate_rad_s + 0.50 * raw_yaw_rate
        self.yaw = yaw
        self.prev_yaw = yaw

        if grid is not None and ground_z_m is not None:
            gz = sample_ground_z(grid, ground_z_m, self.xyz[:2])[0]
            if np.isfinite(gz):
                sample_bias = float(np.clip(self.xyz[2] - gz, -0.15, 0.15))
                self.z_bias_m = 0.90 * self.z_bias_m + 0.10 * sample_bias

        return self.xyz.copy(), self.yaw


def _astar_on_mask(grid, usable, start_xy, goal_xy, planning_cost=None):
    """8-connected A* on an arbitrary boolean traversability mask."""
    start, goal = grid.cell(start_xy), grid.cell(goal_xy)
    for label, cell in (("Start", start), ("Goal", goal)):
        if not grid.contains(cell) or not usable[cell]:
            raise ValueError(f"{label} has no confirmed space for the rover footprint.")
    moves = (*NEIGHBORS, (-1, -1), (-1, 1), (1, -1), (1, 1))
    queue = [(math.dist(start, goal), 0.0, start)]
    costs = {start: 0.0}
    parents = {start: None}
    while queue:
        _, cost, cell = heapq.heappop(queue)
        if cost > costs[cell]:
            continue
        if cell == goal:
            path = []
            while cell is not None:
                path.append(grid.center(cell))
                cell = parents[cell]
            return np.asarray(path[::-1], dtype=float)
        for dr, dc in moves:
            other = (cell[0] + dr, cell[1] + dc)
            if not grid.contains(other) or not usable[other]:
                continue
            if dr and dc and not (usable[other[0], cell[1]] and usable[cell[0], other[1]]):
                continue
            weight = 1.0 if planning_cost is None else 0.5 * (planning_cost[cell] + planning_cost[other])
            candidate = cost + weight * math.hypot(dr, dc)
            if candidate >= costs.get(other, math.inf):
                continue
            costs[other] = candidate
            parents[other] = cell
            heapq.heappush(queue, (candidate + math.dist(other, goal), candidate, other))
    raise ValueError("No route on currently confirmed terrain.")


class OnboardObstacleMap:
    """Fine-resolution (0.125 m) onboard obstacle overlay on top of the UAV prior.

    UAV `UNKNOWN` and `BLOCKED` cells are strictly preserved; onboard LiDAR and
    RGB-D detections stamp obstacles only at fine resolution so localized rocks
    in narrow corridors do not artificially seal a passable confirmed gap, while
    true corridor-spanning barriers cleanly invalidate all confirmed routes.
    """

    def __init__(self, grid, prior_states, ground_z_m, planning_cost, rover_radius_m,
                 confirm_frames=2, subdiv=4, prior_margin_m=0.25, obstacle_margin_m=0.30,
                 blocked_margin_m=0.36, allow_miss_only_clear=False):
        self.grid = grid
        self.prior_states = np.asarray(prior_states, dtype=np.int8).copy()
        self.ground_z_m = np.asarray(ground_z_m, dtype=float).copy()
        self.planning_cost = (None if planning_cost is None
                              else np.asarray(planning_cost, dtype=float).copy())
        self.rover_radius_m = float(rover_radius_m)
        self.confirm_frames = int(confirm_frames)
        self.subdiv = int(subdiv)
        self.prior_margin_m = float(prior_margin_m)
        self.obstacle_margin_m = float(obstacle_margin_m)
        self.blocked_margin_m = float(blocked_margin_m)
        self.allow_miss_only_clear = bool(allow_miss_only_clear)
        self.clearing_mode = "miss_count_legacy" if self.allow_miss_only_clear else "conservative_static_hold"
        self.cleared_cells_count = 0

        self.fine_grid = Grid(
            grid.origin,
            grid.resolution / self.subdiv,
            (grid.shape[0] * self.subdiv, grid.shape[1] * self.subdiv),
        )
        self.fine_prior = np.repeat(np.repeat(self.prior_states, self.subdiv, axis=0), self.subdiv, axis=1)
        if self.planning_cost is not None:
            raw_cost = np.where(np.isfinite(self.planning_cost), self.planning_cost, 1.0)
            self.fine_cost = np.repeat(np.repeat(raw_cost, self.subdiv, axis=0), self.subdiv, axis=1).astype(float)
        else:
            self.fine_cost = None

        self.confirm_counts = np.zeros(self.fine_grid.shape, dtype=np.int16)
        self.miss_counts = np.zeros(self.fine_grid.shape, dtype=np.int16)
        self.fine_onboard_blocked = np.zeros(self.fine_grid.shape, dtype=bool)
        self.protected_blocked = np.zeros(self.fine_grid.shape, dtype=bool)
        self.stale_clear_ticks = 18  # Legacy threshold; disabled by default until ray-verified clearing lands.
        self.cell_sources = {}  # fine (r, c) -> set of {"lidar", "rgbd"}
        self.coarse_sources = {}  # coarse (r, c) -> set of {"lidar", "rgbd"}
        self.map_version = 0
        self.last_newly_freed_fine = np.zeros(self.fine_grid.shape, dtype=bool)
        self.last_replan_audit = None
        self._dirty = True
        self._effective_cache = None
        self._usable_cache = None
        self._clearance_cache = None

    @property
    def onboard_blocked(self):
        """Coarse-grid view of cells containing confirmed onboard obstacles."""
        r_n, c_n = self.grid.shape
        return self.fine_onboard_blocked.reshape(r_n, self.subdiv, c_n, self.subdiv).any(axis=(1, 3))

    @property
    def coarse_effective_states(self):
        """Coarse-grid view combining UAV prior with confirmed onboard rover obstacles."""
        return np.where(self.onboard_blocked, BLOCKED, self.prior_states).astype(np.int8)

    def merge_uav_refinement(self, new_prior_states, new_ground_z_m, new_planning_cost=None):
        """Incrementally merge newly UAV-verified cells while preserving all onboard rover obstacles."""
        new_states = np.asarray(new_prior_states, dtype=np.int8)
        new_z = np.asarray(new_ground_z_m, dtype=float)
        if new_states.shape != self.prior_states.shape:
            raise ValueError("Refined UAV map shape does not match existing grid.")
        promoted_free = (self.prior_states == UNKNOWN) & (new_states == FREE)
        newly_blocked = (self.prior_states == UNKNOWN) & (new_states == BLOCKED)
        changed = promoted_free | newly_blocked
        self.last_newly_freed_fine = np.repeat(
            np.repeat(promoted_free, self.subdiv, axis=0), self.subdiv, axis=1
        )
        if np.any(changed):
            self.prior_states[promoted_free] = FREE
            self.prior_states[newly_blocked] = BLOCKED
            z_valid = promoted_free & np.isfinite(new_z)
            self.ground_z_m[z_valid] = new_z[z_valid]
            if self.planning_cost is not None and new_planning_cost is not None:
                c_arr = np.asarray(new_planning_cost, dtype=float)
                c_valid = promoted_free & np.isfinite(c_arr)
                self.planning_cost[c_valid] = c_arr[c_valid]
                raw_cost = np.where(np.isfinite(self.planning_cost), self.planning_cost, 1.0)
                self.fine_cost = np.repeat(
                    np.repeat(raw_cost, self.subdiv, axis=0), self.subdiv, axis=1
                ).astype(float)
            self.fine_prior = np.repeat(
                np.repeat(self.prior_states, self.subdiv, axis=0), self.subdiv, axis=1
            )
            self.map_version += 1
            self._dirty = True
        return int(np.count_nonzero(promoted_free))

    def seal_stuck_pinch(self, rover_xy, radius_m=3.2, dilate_fine_cells=3, safe_bubble_m=0.58):
        """Conservatively inflate onboard obstacles around a physically stalled pinch.

        Leaves a clear bubble around the rover's current pose so replanning can back out
        and follow a newly UAV-verified wide detour instead of re-entering the tight stall.
        """
        rover_xy = np.asarray(rover_xy, dtype=float)
        blocked_rc = np.argwhere(self.fine_onboard_blocked)
        if not len(blocked_rc):
            return 0
        local_mask = np.zeros(self.fine_grid.shape, dtype=bool)
        for r, c in blocked_rc:
            center = self.fine_grid.center((int(r), int(c)))
            if float(np.linalg.norm(center - rover_xy)) <= radius_m:
                local_mask[r, c] = True
        if not np.any(local_mask):
            return 0
        inflated = binary_dilation(local_mask, iterations=int(dilate_fine_cells))
        new_cells = inflated & (~self.fine_onboard_blocked) & (self.fine_prior == FREE)
        added = 0
        for r, c in np.argwhere(new_cells):
            center = self.fine_grid.center((int(r), int(c)))
            if float(np.linalg.norm(center - rover_xy)) < safe_bubble_m:
                continue
            self.fine_onboard_blocked[r, c] = True
            self.confirm_counts[r, c] = max(int(self.confirm_counts[r, c]), self.confirm_frames)
            added += 1
        if added:
            self._dirty = True
        return added

    def mark_no_runover_zone(self, center_xy, radius_m=0.65, keep_clear_xy=None, keep_clear_radius_m=0.50):
        """Permanently block a detected victim's footprint on the fine onboard map so the rover never drives over it."""
        center_xy = np.asarray(center_xy[:2], dtype=float)
        keep_xy = None if keep_clear_xy is None else np.asarray(keep_clear_xy[:2], dtype=float)
        r0, c0 = self.fine_grid.cell(center_xy)
        pad = max(1, math.ceil(radius_m / self.fine_grid.resolution))
        added = 0
        for dr in range(-pad, pad + 1):
            for dc in range(-pad, pad + 1):
                cell = (r0 + dr, c0 + dc)
                if not self.fine_grid.contains(cell):
                    continue
                xy = self.fine_grid.center(cell)
                if float(np.linalg.norm(xy - center_xy)) > radius_m:
                    continue
                if keep_xy is not None and float(np.linalg.norm(xy - keep_xy)) < keep_clear_radius_m:
                    continue
                if not self.fine_onboard_blocked[cell] or not self.protected_blocked[cell]:
                    self.fine_onboard_blocked[cell] = True
                    self.protected_blocked[cell] = True
                    self.confirm_counts[cell] = max(int(self.confirm_counts[cell]), self.confirm_frames)
                    self.cell_sources.setdefault(cell, set()).add("victim_zone")
                    self.coarse_sources.setdefault((cell[0] // self.subdiv, cell[1] // self.subdiv), set()).add("victim_zone")
                    added += 1
        if added:
            self._dirty = True
        return added

    @property
    def effective_states(self):
        if self._dirty or self._effective_cache is None:
            self._effective_cache = np.where(
                self.fine_onboard_blocked, BLOCKED, self.fine_prior
            ).astype(np.int8)
            prior_open = self.fine_prior == FREE
            prior_dist = distance_transform_edt(np.pad(prior_open, 1))[1:-1, 1:-1]
            prior_clear = self.fine_grid.resolution * (prior_dist - 0.5)

            prior_non_blocked = self.fine_prior != BLOCKED
            pb_dist = distance_transform_edt(np.pad(prior_non_blocked, 1))[1:-1, 1:-1]
            pb_clear = self.fine_grid.resolution * (pb_dist - 0.5)

            obs_open = ~self.fine_onboard_blocked
            obs_dist = distance_transform_edt(np.pad(obs_open, 1))[1:-1, 1:-1]
            obs_clear = self.fine_grid.resolution * (obs_dist - 0.5)

            self._clearance_cache = np.minimum(np.minimum(prior_clear, pb_clear), obs_clear)
            self._usable_cache = (
                prior_open
                & obs_open
                & (prior_clear >= self.prior_margin_m)
                & (pb_clear >= self.blocked_margin_m)
                & (obs_clear >= self.obstacle_margin_m)
            )
            self._dirty = False
        return self._effective_cache

    @property
    def usable_mask(self):
        _ = self.effective_states
        return self._usable_cache

    def _count_in_fine_cells(self, points_enu, rover_xy, max_dist_m=3.6):
        counts = {}
        if len(points_enu) == 0:
            return counts
        dists = np.linalg.norm(points_enu - rover_xy, axis=1)
        pts = points_enu[dists <= max_dist_m]
        if len(pts) == 0:
            return counts
        cols = np.floor((pts[:, 0] - self.fine_grid.origin[0]) / self.fine_grid.resolution).astype(int)
        rows = np.floor((pts[:, 1] - self.fine_grid.origin[1]) / self.fine_grid.resolution).astype(int)
        inside = ((rows >= 0) & (rows < self.fine_grid.shape[0])
                  & (cols >= 0) & (cols < self.fine_grid.shape[1]))
        for r, c in zip(rows[inside], cols[inside]):
            key = (int(r), int(c))
            counts[key] = counts.get(key, 0) + 1
        return counts

    def update(self, rover_xy, lidar_enu_xy, rgbd_enu_xy, max_dist_m=3.6):
        """Integrate onboard detections into the fine grid on UAV-FREE cells only.

        Returns newly blocked fine cells [(fr, fc, source), ...].
        """
        rover_xy = np.asarray(rover_xy, dtype=float)
        lidar_counts = self._count_in_fine_cells(lidar_enu_xy, rover_xy, max_dist_m)
        rgbd_counts = self._count_in_fine_cells(rgbd_enu_xy, rover_xy, max_dist_m)

        active = {}
        for cell, cnt in lidar_counts.items():
            if cnt >= 1:
                active.setdefault(cell, set()).add("lidar")
        for cell, cnt in rgbd_counts.items():
            if cnt >= 1:
                active.setdefault(cell, set()).add("rgbd")

        # Keep only cells the UAV prior marked FREE and outside the rover's immediate footprint.
        filtered = {}
        for (r, c), sources in active.items():
            if self.fine_prior[r, c] != FREE:
                continue
            center = self.fine_grid.center((r, c))
            if float(np.linalg.norm(center - rover_xy)) < 0.30:
                continue
            filtered[(r, c)] = sources

        unlatched = (~self.fine_onboard_blocked) & (self.confirm_counts > 0)
        if np.any(unlatched):
            for r, c in map(tuple, np.argwhere(unlatched)):
                if (r, c) not in filtered:
                    self.confirm_counts[r, c] = max(0, int(self.confirm_counts[r, c]) - 1)

        # Conservative Batch 1A static-occlusion guard: do NOT un-latch occupied cells based on
        # empty/missed observations alone (occlusions, dropped frames, or RGB-D blind spots must
        # keep occupancy intact until ray-verified free-space clearing lands in Batch 1B).
        if self.allow_miss_only_clear:
            latched = np.argwhere(self.fine_onboard_blocked)
            if len(latched):
                for r, c in latched:
                    if self.protected_blocked[r, c]:
                        continue
                    key = (int(r), int(c))
                    if key in filtered:
                        self.miss_counts[r, c] = 0
                        continue
                    center = self.fine_grid.center(key)
                    dist = float(np.linalg.norm(center - rover_xy))
                    if 0.45 <= dist <= 2.6:
                        self.miss_counts[r, c] = int(self.miss_counts[r, c]) + 1
                        if self.miss_counts[r, c] >= self.stale_clear_ticks:
                            self.fine_onboard_blocked[r, c] = False
                            self.confirm_counts[r, c] = 0
                            self.miss_counts[r, c] = 0
                            self.cleared_cells_count += 1
                            self._dirty = True

        newly_blocked = []
        for (r, c), sources in filtered.items():
            self.miss_counts[r, c] = 0
            self.confirm_counts[r, c] = min(10, int(self.confirm_counts[r, c]) + 1)
            self.cell_sources.setdefault((r, c), set()).update(sources)
            self.coarse_sources.setdefault((r // self.subdiv, c // self.subdiv), set()).update(sources)
            if not self.fine_onboard_blocked[r, c] and self.confirm_counts[r, c] >= self.confirm_frames:
                self.fine_onboard_blocked[r, c] = True
                self._dirty = True
                newly_blocked.append((r, c, "+".join(sorted(self.cell_sources[(r, c)]))))
        return newly_blocked

    def continuous_clearance(self, xy):
        """Continuous clearance to the nearest UAV non-FREE cell boundary."""
        xy = np.asarray(xy, dtype=float)
        cell = self.grid.cell(xy)
        if not self.grid.contains(cell) or self.prior_states[cell] != FREE:
            return 0.0
        res = self.grid.resolution
        ox, oy = self.grid.origin
        r0, c0 = cell
        min_d = res
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r0 + dr, c0 + dc
                if not self.grid.contains((nr, nc)) or self.prior_states[nr, nc] != FREE:
                    x0 = ox + nc * res
                    y0 = oy + nr * res
                    dx = max(x0 - xy[0], 0.0, xy[0] - (x0 + res))
                    dy = max(y0 - xy[1], 0.0, xy[1] - (y0 + res))
                    d = math.hypot(dx, dy)
                    if d < min_d:
                        min_d = d
        return float(min_d)

    def _segment_confirmed_free(self, a, b, obstacles_enu=None, min_obs_dist=0.33):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        dist = float(np.linalg.norm(b - a))
        steps = max(2, int(math.ceil(dist / 0.08)) + 1)
        states = self.effective_states
        for t in np.linspace(0.0, 1.0, steps):
            p = a + t * (b - a)
            fcell = self.fine_grid.cell(p)
            if not self.fine_grid.contains(fcell) or states[fcell] != FREE:
                return False
            if obstacles_enu is not None and len(obstacles_enu):
                if float(np.min(np.linalg.norm(obstacles_enu - p, axis=1))) < min_obs_dist:
                    return False
        return True

    def route_needs_replan(self, route_xy, waypoint_idx, rover_xy, local_obstacles_enu):
        """Check whether onboard obstacles invalidate the upcoming route."""
        if len(route_xy) == 0:
            return True, "EMPTY_ROUTE"
        usable = self.usable_mask
        start_i = max(0, min(waypoint_idx, len(route_xy) - 1))

        # Sample along upcoming segments (not just sparse vertices) so obstacles between
        # two 0.5 m waypoints are caught immediately.
        pts = np.asarray(route_xy, dtype=float)
        rover_xy = np.asarray(rover_xy[:2], dtype=float)
        for i in range(start_i, len(pts)):
            if i == 0 and len(pts) >= 2 and float(np.linalg.norm(pts[0] - rover_xy)) <= 0.35:
                # Allow a VCTP-verified recovery start point (`pts[0]` = rover start pose)
                # as long as the initial escape segment to `pts[1]` remains obstacle-free.
                if not self._segment_confirmed_free(pts[0], pts[1], local_obstacles_enu):
                    return True, f"ROUTE_START_SEG_INVALIDATED@{self.fine_grid.cell(pts[0])}"
                continue
            fcell = self.fine_grid.cell(pts[i])
            if not self.fine_grid.contains(fcell) or not usable[fcell]:
                return True, f"ROUTE_CELL_INVALIDATED@{fcell}"
            if i + 1 < len(pts):
                mid = 0.5 * (pts[i] + pts[i + 1])
                mcell = self.fine_grid.cell(mid)
                if not self.fine_grid.contains(mcell) or not usable[mcell]:
                    return True, f"ROUTE_SEG_INVALIDATED@{mcell}"

        if len(local_obstacles_enu):
            obs = np.asarray(local_obstacles_enu, dtype=float)
            near = obs[np.linalg.norm(obs - rover_xy, axis=1) <= 3.2]
            if len(near):
                # Only trigger on obstacles sitting inside UAV-FREE space near upcoming path.
                look_end = min(len(pts), start_i + 10)
                for i in range(start_i, look_end):
                    d_arr = np.linalg.norm(near - pts[i], axis=1)
                    j = int(np.argmin(d_arr))
                    if d_arr[j] < 0.34:
                        ocell = self.grid.cell(near[j])
                        if self.grid.contains(ocell) and self.prior_states[ocell] == FREE:
                            return True, f"ONBOARD_OBSTACLE_ON_ROUTE@wp{i}"
        return False, ""

    def _route_uses_newly_freed(self, route_xy):
        if route_xy is None or len(route_xy) == 0 or not np.any(self.last_newly_freed_fine):
            return False
        for pt in route_xy:
            fc = self.fine_grid.cell(pt)
            if self.fine_grid.contains(fc) and self.last_newly_freed_fine[fc]:
                return True
        return False

    def replan_with_audit(self, rover_xy, goal_xy, local_obstacles_enu=None,
                          vctp=None, start_yaw=None, max_vctp_retries=3,
                          goal_tol_m=0.22):
        """Replan on 0.125 m confirmed-FREE grid with uncached PATH+SWEEP VCTP hard vetting.

        Returns `(route_xy or None, reason_str, audit_meta_dict)`.
        Never allows recovery anchors or A* candidates to bypass VCTP when `vctp` is supplied.
        """
        t0 = perf_counter()
        rover_xy = np.asarray(rover_xy, dtype=float)
        goal_xy = np.asarray(goal_xy, dtype=float)
        usable = self.usable_mask
        base_cost = np.ones(self.fine_grid.shape, dtype=float) if self.fine_cost is None else self.fine_cost.copy()
        edge_pen = np.where(self._clearance_cache < 0.75, 3.2 * (0.75 - self._clearance_cache) / 0.35, 0.0)
        plan_cost = base_cost + edge_pen
        if vctp is not None and vctp.surface.fine_grid.shape == self.fine_grid.shape:
            plan_cost = plan_cost + vctp.surface.roughness_penalty()
            bump_pen = getattr(vctp.surface, "_bump_penalty_cache", None)
            if bump_pen is None:
                from scipy.ndimage import maximum_filter as _max_filter, median_filter as _med_filter
                raw_fz = np.asarray(getattr(vctp.surface, "_raw_free_z", vctp.surface.fine_z_m), dtype=float)
                fin_mask = np.isfinite(raw_fz)
                if np.any(fin_mask):
                    filled = np.where(fin_mask, raw_fz, float(np.nanmedian(raw_fz)))
                    med3 = _med_filter(filled, size=3, mode="nearest")
                    bump_map = np.where(fin_mask, np.abs(raw_fz - med3), 0.0)
                    bump_halo = _max_filter(bump_map, size=5, mode="nearest")
                    bump_pen = np.where(bump_halo > 0.032, 15.0 + 35.0 * (bump_halo - 0.032) / 0.012, 0.0)
                else:
                    bump_pen = np.zeros(self.fine_grid.shape, dtype=float)
                vctp.surface._bump_penalty_cache = bump_pen
            plan_cost = plan_cost + bump_pen

        rover_fcell = self.fine_grid.cell(rover_xy)
        goal_fcell = self.fine_grid.cell(goal_xy)
        forbidden = np.zeros(self.fine_grid.shape, dtype=bool)
        max_attempts = max(1, int(max_vctp_retries)) if vctp is not None else 1

        last_vctp_audit = None
        last_vctp_reason = None
        last_direct_err = None
        attempts_run = 0

        def _generate_candidate(mask_try):
            nonlocal last_direct_err
            # A diagonal transition requires both adjacent cardinal cells to be open,
            # so only cells in the goal's cardinal component can reach it.
            if not self.fine_grid.contains(goal_fcell) or not mask_try[goal_fcell]:
                last_direct_err = "Goal has no confirmed space for the rover footprint."
                return None, None
            components, _ = label(mask_try)
            goal_component = components[goal_fcell]
            if self.fine_grid.contains(rover_fcell) and mask_try[rover_fcell]:
                if components[rover_fcell] != goal_component:
                    last_direct_err = "No route on currently confirmed terrain."
                    return None, None
            try:
                raw = _astar_on_mask(self.fine_grid, mask_try, rover_xy, goal_xy, plan_cost)
                thinned = self._thin_route(raw, spacing_m=0.25)
                if len(thinned) >= 1:
                    thinned = thinned.copy()
                    thinned[0] = rover_xy
                return thinned, "REPLANNED_DIRECT"
            except ValueError as direct_err:
                last_direct_err = direct_err
                if not (self.fine_grid.contains(rover_fcell) and mask_try[rover_fcell]):
                    candidates = []
                    for dr in range(-5, 6):
                        for dc in range(-5, 6):
                            cand = (rover_fcell[0] + dr, rover_fcell[1] + dc)
                            if self.fine_grid.contains(cand) and components[cand] == goal_component:
                                center = self.fine_grid.center(cand)
                                d = float(np.linalg.norm(center - rover_xy))
                                if d <= 0.70 and self._segment_confirmed_free(rover_xy, center, local_obstacles_enu):
                                    candidates.append((d, center))
                    for _, anchor in sorted(candidates, key=lambda item: item[0]):
                        try:
                            raw = _astar_on_mask(self.fine_grid, mask_try, anchor, goal_xy, plan_cost)
                            thinned = self._thin_route(raw, spacing_m=0.25)
                            return np.vstack((rover_xy[None, :], thinned)), "REPLANNED_FROM_NEAREST_CONFIRMED"
                        except ValueError:
                            continue
                return None, None

        for attempt in range(max_attempts):
            attempts_run = attempt + 1
            mask_try = usable & (~forbidden)
            candidate, detail = _generate_candidate(mask_try)
            if candidate is None:
                break

            if vctp is None:
                elapsed_ms = round((perf_counter() - t0) * 1000.0, 3)
                meta = dict(
                    vctp_audited=False,
                    vctp_all_passed=True,
                    retries=attempt,
                    detail=detail,
                    uses_newly_freed=self._route_uses_newly_freed(candidate),
                    elapsed_ms=elapsed_ms,
                    audit=None,
                )
                self.last_replan_audit = meta
                return candidate, detail, meta

            audit = vctp.audit_path_and_sweep(
                candidate,
                start_yaw=start_yaw,
                max_trans_step_m=0.0625,
                max_yaw_step_rad=math.radians(7.5),
            )
            if audit["all_passed"]:
                elapsed_ms = round((perf_counter() - t0) * 1000.0, 3)
                meta = dict(
                    vctp_audited=True,
                    vctp_all_passed=True,
                    entry_transition_verified=True,
                    full_hard_verified=True,
                    retries=attempt,
                    detail=detail,
                    uses_newly_freed=self._route_uses_newly_freed(candidate),
                    elapsed_ms=elapsed_ms,
                    audit=audit,
                )
                self.last_replan_audit = meta
                return candidate, detail, meta

            last_vctp_audit = audit
            ff = audit.get("first_failure") or {}
            last_vctp_reason = (
                f"{ff.get('status', 'FAIL')} {ff.get('reason', 'VCTP_FAILED')}@{ff.get('kind', 'path')}"
            )
            # Mask failed/unknown fine cells (radius 0.25 m) for constrained re-search.
            bad_pts = list(audit.get("failed_xy_m", [])) + list(audit.get("unknown_xy_m", []))
            if ff.get("kind") == "entry_sweep" and len(candidate) >= 2:
                # Force an alternative initial departure heading when the entry turn sweep fails.
                bad_pts.append(candidate[1].tolist())
            masked_any = False
            mask_r = 0.18
            pad_cells = max(1, int(math.ceil(mask_r / self.fine_grid.resolution)))
            for bx, by in bad_pts:
                bc = self.fine_grid.cell((bx, by))
                for dr in range(-pad_cells, pad_cells + 1):
                    for dc in range(-pad_cells, pad_cells + 1):
                        rc = (bc[0] + dr, bc[1] + dc)
                        if not self.fine_grid.contains(rc) or rc == rover_fcell or rc == goal_fcell:
                            continue
                        if float(np.linalg.norm(self.fine_grid.center(rc) - np.array([bx, by]))) <= mask_r:
                            if not forbidden[rc]:
                                forbidden[rc] = True
                                masked_any = True
            if not masked_any:
                break

        if last_vctp_reason is not None and vctp is not None:
            # Tier-2 bounded heading-aware fallback (forward + turn-in-place only) on exact 0.125 m
            # onboard obstacle mask: resolves heading-sensitive terrain ridges that 2D A* cannot orient
            # across, while enforcing the exact same uncached PATH+SWEEP VCTP hard gate.
            try:
                from igha_star import plan_igha_star
            except Exception:
                plan_igha_star = None
            if plan_igha_star is not None:
                eff_goal_tol = max(0.08, float(goal_tol_m))
                ig_res = plan_igha_star(
                    self.grid,
                    self.prior_states,
                    vctp,
                    rover_xy,
                    goal_xy,
                    self.rover_radius_m,
                    start_yaw=(0.0 if start_yaw is None else float(start_yaw)),
                    goal_tol_m=eff_goal_tol,
                    max_expansions=4500,
                    fine_usable_mask=usable,
                    fine_grid=self.fine_grid,
                    allow_reverse=False,
                    allow_start_recovery=False,
                )
                ig_vctp = ig_res.get("vctp") or {}
                if (ig_res.get("status") == "PLANNED"
                        and bool(ig_vctp.get("dense_all_passed"))
                        and bool(ig_vctp.get("full_hard_verified"))):
                    ig_route = np.asarray(ig_res["route_xy_m"], dtype=float)
                    term_err_m = float(np.linalg.norm(ig_route[-1] - goal_xy)) if len(ig_route) else math.inf
                    if term_err_m <= eff_goal_tol + 1e-6:
                        elapsed_ms = round((perf_counter() - t0) * 1000.0, 3)
                        meta = dict(
                            vctp_audited=True,
                            vctp_all_passed=True,
                            entry_transition_verified=bool(ig_vctp.get("entry_transition_verified", False)),
                            full_hard_verified=bool(ig_vctp.get("full_hard_verified", False)),
                            retries=attempts_run,
                            detail="REPLANNED_IGHA_VCTP",
                            terminal_goal_error_m=round(term_err_m, 4),
                            uses_newly_freed=self._route_uses_newly_freed(ig_route),
                            elapsed_ms=elapsed_ms,
                            audit=ig_vctp,
                        )
                        self.last_replan_audit = meta
                        return ig_route, "REPLANNED_IGHA_VCTP", meta
                    last_vctp_reason = (
                        f"REPLAN_TERMINAL_OUT_OF_TOLERANCE({term_err_m:.3f}m>{eff_goal_tol:.2f}m)"
                    )

        elapsed_ms = round((perf_counter() - t0) * 1000.0, 3)
        if last_vctp_reason is not None:
            reason = f"REPLAN_VCTP_REJECTED: {last_vctp_reason}"
            meta = dict(
                vctp_audited=True,
                vctp_all_passed=False,
                entry_transition_verified=False,
                full_hard_verified=False,
                retries=attempts_run,
                detail="REPLAN_VCTP_REJECTED",
                uses_newly_freed=False,
                elapsed_ms=elapsed_ms,
                audit=last_vctp_audit,
            )
            self.last_replan_audit = meta
            return None, reason, meta

        has_onboard = bool(np.any(self.fine_onboard_blocked))
        near_unknown = False
        for r, c in map(tuple, np.argwhere(self.onboard_blocked)):
            r0, r1 = max(0, r - 3), min(self.grid.shape[0], r + 4)
            c0, c1 = max(0, c - 3), min(self.grid.shape[1], c + 4)
            if np.any(self.prior_states[r0:r1, c0:c1] == UNKNOWN):
                near_unknown = True
                break
        if has_onboard and near_unknown:
            reason = ("OBSTACLE_BLOCKED_NO_CONFIRMED_DETOUR: onboard obstacle blocks "
                      "corridor; detour would enter unconfirmed (unknown) terrain")
        elif has_onboard:
            reason = ("OBSTACLE_BLOCKED_NO_CONFIRMED_DETOUR: onboard obstacle blocks "
                      "all confirmed traversable routes to goal")
        else:
            reason = f"UNCONFIRMED_OR_BLOCKED_ROUTE: {last_direct_err}"
        meta = dict(
            vctp_audited=bool(vctp is not None),
            vctp_all_passed=False,
            retries=attempts_run,
            detail="NO_CANDIDATE",
            uses_newly_freed=False,
            elapsed_ms=elapsed_ms,
            audit=last_vctp_audit,
        )
        self.last_replan_audit = meta
        return None, reason, meta

    def replan(self, rover_xy, goal_xy, local_obstacles_enu=None,
               vctp=None, start_yaw=None, max_vctp_retries=3, goal_tol_m=0.22):
        """Backward-compatible wrapper returning `(route_xy or None, reason_str)`."""
        route, reason, _ = self.replan_with_audit(
            rover_xy, goal_xy, local_obstacles_enu,
            vctp=vctp, start_yaw=start_yaw, max_vctp_retries=max_vctp_retries,
            goal_tol_m=goal_tol_m,
        )
        return route, reason

    @staticmethod
    def _thin_route(route, spacing_m=0.25):
        if len(route) <= 2:
            return route
        kept = [route[0]]
        for pt in route[1:-1]:
            if float(np.linalg.norm(pt - kept[-1])) >= spacing_m:
                kept.append(pt)
        kept.append(route[-1])
        return np.asarray(kept, dtype=float)


@dataclass
class LocalPlannerInput:
    """Standardized input interface for rule-based and future neural local planners."""
    pose_xy: np.ndarray
    yaw: float
    attitude_rp: tuple
    speed_mps: float
    prev_cmd: tuple
    lookahead_xy: np.ndarray
    goal_xy: np.ndarray
    dist_to_goal: float
    obstacles_body_xy: np.ndarray
    lidar_obstacles_body_xy: np.ndarray
    rgbd_obstacles_body_xy: np.ndarray
    onboard_map: OnboardObstacleMap
    rgbd_frame: np.ndarray | None = None


class RuleLocalPlanner:
    """Rule-based dynamic-window velocity-rollout controller (baseline for future NN)."""

    def __init__(self, goal_tolerance_m=0.32, max_speed_mps=0.42, max_yaw_rate=0.85,
                 footprint_radius_m=0.33, min_map_clearance_m=0.20,
                 max_roll_rad=0.42, max_pitch_rad=0.38):
        self.goal_tolerance_m = float(goal_tolerance_m)
        self.max_speed_mps = float(max_speed_mps)
        self.max_yaw_rate = float(max_yaw_rate)
        self.footprint_radius_m = float(footprint_radius_m)
        self.min_map_clearance_m = float(min_map_clearance_m)
        self.max_roll_rad = float(max_roll_rad)
        self.max_pitch_rad = float(max_pitch_rad)

    @staticmethod
    def _nearest_obstacle(inp):
        points = inp.obstacles_body_xy
        return float(np.min(np.linalg.norm(points, axis=1))) if len(points) else float("inf")

    def _speed_cap(self, inp, min_obs_now):
        roll, pitch = inp.attitude_rp
        v_cap = self.max_speed_mps
        if inp.dist_to_goal < 1.0:
            v_cap = min(v_cap, max(0.14, 0.48 * inp.dist_to_goal))
        if min_obs_now < 1.25:
            v_cap = min(v_cap, 0.22)
        if max(abs(roll), abs(pitch)) > 0.20:
            v_cap = min(v_cap, 0.28)
        return v_cap

    def _rollout(self, inp, v, w, min_obs_now, now_map_clear, r_world_to_body):
        """Apply the same six-step clearance test to expert or neural commands."""
        stop_margin = (v * v) / (2.0 * 0.70)
        req_obs = (0.27 if v == 0.0 else self.footprint_radius_m) + stop_margin
        x, y, th = float(inp.pose_xy[0]), float(inp.pose_xy[1]), float(inp.yaw)
        rollout_min_obs, rollout_min_map = min_obs_now, now_map_clear
        for _ in range(6):
            x += v * math.cos(th) * 0.20
            y += v * math.sin(th) * 0.20
            th = wrap_angle(th + w * 0.20)

            if v > 0.0:
                clearance = inp.onboard_map.continuous_clearance((x, y))
                rollout_min_map = min(rollout_min_map, clearance)
                if clearance <= 0.0 or (clearance < self.min_map_clearance_m
                                        and clearance < now_map_clear - 0.02):
                    return None

            points = inp.obstacles_body_xy
            if len(points):
                local = (np.array([x, y]) - inp.pose_xy) @ r_world_to_body.T
                distance = float(np.min(np.linalg.norm(points - local, axis=1)))
                rollout_min_obs = min(rollout_min_obs, distance)
                if distance < req_obs and (v > 0.0 or distance < min_obs_now - 0.01):
                    return None
        return x, y, th, rollout_min_obs, rollout_min_map

    def allow_action(self, inp, action):
        """Validate an external velocity suggestion against onboard safety limits."""
        v, w = map(float, action)
        if not np.isfinite([v, w]).all():
            return False
        roll, pitch = inp.attitude_rp
        if abs(roll) > self.max_roll_rad or abs(pitch) > self.max_pitch_rad:
            return False
        if inp.dist_to_goal <= self.goal_tolerance_m:
            return v == 0.0 and w == 0.0
        nearest = self._nearest_obstacle(inp)
        if not 0.0 <= v <= self._speed_cap(inp, nearest) + 0.02 or abs(w) > self.max_yaw_rate + 1e-6:
            return False
        if v > 0.0 and abs(v - inp.prev_cmd[0]) > 0.18 + 1e-6:
            return False
        if v == 0.0 and abs(w) > 0.0 and nearest < 0.28:
            return False
        delta = inp.lookahead_xy - inp.pose_xy
        if float(np.hypot(delta[0], delta[1])) > 0.15:
            heading_err = wrap_angle(math.atan2(delta[1], delta[0]) - inp.yaw)
            if abs(heading_err) > 1.05 and v > 0.03:
                return False
        if v == 0.0 and w == 0.0:
            return True
        return self._rollout(inp, v, w, nearest, inp.onboard_map.continuous_clearance(inp.pose_xy),
                             rotation_2d(-inp.yaw)) is not None

    def compute(self, inp: LocalPlannerInput):
        roll, pitch = inp.attitude_rp
        if abs(roll) > self.max_roll_rad or abs(pitch) > self.max_pitch_rad:
            return 0.0, 0.0, {"mode": "UNSAFE_ATTITUDE", "blocked_locally": True}

        if inp.dist_to_goal <= self.goal_tolerance_m:
            return 0.0, 0.0, {"mode": "SETTLING_AT_GOAL", "blocked_locally": False}

        min_obs_now = self._nearest_obstacle(inp)
        now_map_clear = inp.onboard_map.continuous_clearance(inp.pose_xy)

        delta = inp.lookahead_xy - inp.pose_xy
        desired_heading = math.atan2(delta[1], delta[0])
        heading_err = wrap_angle(desired_heading - inp.yaw)

        if abs(heading_err) > 0.62:
            if min_obs_now >= 0.28:
                w_cmd = float(np.clip(1.65 * heading_err, -self.max_yaw_rate, self.max_yaw_rate))
                return 0.0, w_cmd, {
                    "mode": "ALIGN_HEADING",
                    "blocked_locally": False,
                    "min_obs_m": min_obs_now,
                    "map_clearance_m": now_map_clear,
                }

        v_cap = self._speed_cap(inp, min_obs_now)

        prev_v, prev_w = inp.prev_cmd
        raw_vs = (0.0, 0.08, 0.16, 0.26, 0.34, self.max_speed_mps)
        v_candidates = [0.0] + [v for v in raw_vs[1:] if v <= v_cap + 0.02 and abs(v - prev_v) <= 0.18]
        if len(v_candidates) == 1 and v_cap >= 0.08:
            v_candidates.append(min(0.12, v_cap))
        w_grid = np.linspace(-self.max_yaw_rate, self.max_yaw_rate, 17)
        w_candidates = [0.0] + [float(w) for w in w_grid if abs(w - prev_w) <= 0.65]

        r_world_to_body = rotation_2d(-inp.yaw)
        best = None
        for v in v_candidates:
            for w in w_candidates:
                if v == 0.0 and abs(w) < 0.05:
                    continue
                rollout = self._rollout(inp, v, w, min_obs_now, now_map_clear, r_world_to_body)
                if rollout is None:
                    continue
                x, y, th, rollout_min_obs, rollout_min_map = rollout

                end_dist = math.hypot(inp.lookahead_xy[0] - x, inp.lookahead_xy[1] - y)
                end_heading = math.atan2(inp.lookahead_xy[1] - y, inp.lookahead_xy[0] - x)
                head_pen = abs(wrap_angle(end_heading - th))
                obs_bonus = min(rollout_min_obs, 1.0)
                map_bonus = min(rollout_min_map, 0.65)
                score = (-3.6 * end_dist - 1.15 * head_pen + 0.95 * v
                         + 0.70 * obs_bonus + 0.40 * map_bonus
                         - 0.16 * abs(w) - 0.10 * abs(w - prev_w))
                if v == 0.0:
                    score -= 0.45
                if best is None or score > best[0]:
                    best = (score, float(v), float(w), rollout_min_obs, rollout_min_map)

        if best is None:
            return 0.0, 0.0, {
                "mode": "NO_SAFE_ROLLOUT",
                "blocked_locally": True,
                "min_obs_m": min_obs_now,
                "map_clearance_m": now_map_clear,
            }
        return best[1], best[2], {
            "mode": "TRACKING",
            "blocked_locally": best[1] == 0.0 and abs(heading_err) < 0.40,
            "min_obs_m": best[3],
            "map_clearance_m": best[4],
        }


def compute_lookahead(route_xy, pose_xy, waypoint_idx, lookahead_m=0.80):
    """Advance along polyline monotonically and return (new_idx, lookahead_xy)."""
    pts = np.asarray(route_xy, dtype=float)
    if len(pts) == 0:
        return 0, np.asarray(pose_xy, dtype=float)
    if len(pts) == 1:
        return 0, pts[0].copy()

    window_end = min(len(pts), waypoint_idx + 8)
    dists = np.linalg.norm(pts[waypoint_idx:window_end] - pose_xy, axis=1)
    nearest_local = int(np.argmin(dists))
    idx = waypoint_idx + nearest_local
    while idx < len(pts) - 1 and float(np.linalg.norm(pts[idx] - pose_xy)) < 0.28:
        idx += 1

    cursor = pts[idx].copy()
    d0 = float(np.linalg.norm(cursor - pose_xy))
    if d0 >= lookahead_m:
        return idx, cursor
    accum = d0
    for k in range(idx, len(pts) - 1):
        seg = pts[k + 1] - pts[k]
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-6:
            continue
        if accum + seg_len >= lookahead_m:
            frac = (lookahead_m - accum) / seg_len
            return idx, pts[k] + frac * seg
        accum += seg_len
    return idx, pts[-1].copy()


@dataclass
class NavigationReport:
    status: str  # "RUNNING" | "ARRIVED" | "STOPPED_SAFE"
    reason: str = ""
    replan_count: int = 0
    lidar_detection_frames: int = 0
    rgbd_detection_frames: int = 0
    drop_detection_frames: int = 0
    events: list = field(default_factory=list)


class RouteNavigationController:
    """High-level route-following state machine with obstacle replanning and safe stop."""

    def __init__(self, onboard_map: OnboardObstacleMap, initial_route_xy, goal_xy,
                 local_planner=None, settle_time_s=1.5, settle_speed_mps=0.03,
                 settle_yaw_rate=0.08, goal_tolerance_m=0.32, lookahead_m=0.80,
                 dynamic_refinement_enabled=False, max_refinement_requests=2,
                 min_detour_saving_m=15.0, victim_ignore_xy=None, victim_ignore_radius_m=0.95,
                 vctp=None, per_refinement_wait_cap_s=70.0, total_refinement_budget_s=130.0,
                 extra_victim_ignore_xy=None, before_replan=None):
        self.onboard_map = onboard_map
        self.route_xy = np.asarray(initial_route_xy, dtype=float).copy()
        self.route_history = [self.route_xy.tolist()]
        self.goal_xy = np.asarray(goal_xy, dtype=float).copy()
        self.original_goal_xy = self.goal_xy.copy()
        self.before_replan = before_replan
        self.local_planner = local_planner or RuleLocalPlanner(goal_tolerance_m=goal_tolerance_m)
        self.vctp = vctp
        self.settle_time_s = float(settle_time_s)
        self.settle_speed_mps = float(settle_speed_mps)
        self.settle_yaw_rate = float(settle_yaw_rate)
        self.goal_tolerance_m = float(goal_tolerance_m)
        self.lookahead_m = float(lookahead_m)
        self.dynamic_refinement_enabled = bool(dynamic_refinement_enabled)
        self.max_refinement_requests = int(max_refinement_requests)
        self.min_detour_saving_m = float(min_detour_saving_m)
        self.per_refinement_wait_cap_s = float(per_refinement_wait_cap_s)
        self.total_refinement_budget_s = float(total_refinement_budget_s)
        self.victim_ignore_xy = (None if victim_ignore_xy is None
                                 else np.asarray(victim_ignore_xy[:2], dtype=float))
        self.victim_ignore_radius_m = float(victim_ignore_radius_m)
        self.extra_victim_ignore_xy = [np.asarray(p[:2], dtype=float) for p in (extra_victim_ignore_xy or [])]

        self.waypoint_idx = 0
        self.route_version = 0
        self.prev_cmd = (0.0, 0.0)
        self._current_yaw = None
        self.report = NavigationReport(status="RUNNING")
        self.state = "TRACKING"
        self.pending_stop_reason = ""
        self.pending_refinement_request = None
        self.active_refinement_id = None
        self.active_pinch_context = None
        self.active_pinch_gate = None
        self.refinement_requests_sent = 0
        self.refinement_history = []
        self.requested_patch_centers = []
        self.refinement_had_fallback_route = False
        self.total_refinement_wait_s = 0.0
        self.total_refinement_flight_s = 0.0
        self.route_verified_count = 0
        self.pinch_cleared_count = 0

        self.stationary_s = 0.0
        self.blocked_s = 0.0
        self.last_replan_t = -99.0
        self.progress_anchor_xy = None
        self.progress_anchor_t = None

    def _remaining_route_length(self):
        if len(self.route_xy) < 2:
            return 0.0
        i0 = max(0, min(self.waypoint_idx, len(self.route_xy) - 1))
        seg = self.route_xy[i0:]
        return float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()) if len(seg) > 1 else 0.0

    def _same_pinch_failed_previously(self, pose_xy, radius_m=1.5):
        for rec in self.refinement_history:
            pxy = rec.get("pinch_xy_m")
            if pxy is None:
                continue
            if float(np.linalg.norm(np.asarray(pxy, dtype=float) - pose_xy)) < radius_m:
                if not rec.get("route_verified") or not rec.get("pinch_cleared"):
                    return True
        return False

    @staticmethod
    def _project_onto_polyline(pose_xy, pts, cum_s):
        """Return `(arc_s_m, cross_track_m)` for nearest projection of `pose_xy` onto polyline."""
        p = np.asarray(pose_xy[:2], dtype=float)
        best_dist2 = math.inf
        best_s = 0.0
        for i in range(len(pts) - 1):
            a = pts[i]
            b = pts[i + 1]
            ab = b - a
            ab2 = float(np.dot(ab, ab))
            if ab2 <= 1e-12:
                t = 0.0
                proj = a
            else:
                t = float(np.clip(np.dot(p - a, ab) / ab2, 0.0, 1.0))
                proj = a + t * ab
            d2 = float(np.dot(p - proj, p - proj))
            if d2 < best_dist2:
                best_dist2 = d2
                best_s = float(cum_s[i]) + t * math.sqrt(ab2)
        return best_s, math.sqrt(best_dist2)

    def _build_directed_pinch_gate(self, req_id, history_idx, pinch_xy, route_xy, pre_goal_dist_m):
        """Construct a directed downstream gate bound to the current verified route generation."""
        pts = np.asarray(route_xy, dtype=float)
        if len(pts) < 2:
            return None
        segs = np.diff(pts, axis=0)
        seg_lens = np.linalg.norm(segs, axis=1)
        cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
        total_len = float(cum_s[-1])
        if total_len < 0.35:
            return None

        # Prefer the downstream exit of newly freed cells along the first 65% of the verified detour.
        newly_indices = []
        if np.any(self.onboard_map.last_newly_freed_fine):
            for idx, pt in enumerate(pts):
                if cum_s[idx] > 0.65 * total_len:
                    break
                fc = self.onboard_map.fine_grid.cell(pt)
                if self.onboard_map.fine_grid.contains(fc) and self.onboard_map.last_newly_freed_fine[fc]:
                    if float(np.linalg.norm(pt - pinch_xy)) >= 0.75:
                        newly_indices.append(idx)

        if newly_indices:
            gate_idx = min(len(pts) - 1, newly_indices[-1] + 1)
        else:
            target_arc = min(2.0, max(0.8, 0.40 * total_len))
            gate_idx = int(np.searchsorted(cum_s, target_arc))
            gate_idx = min(max(1, gate_idx), len(pts) - 1)

        if gate_idx < len(pts) - 1:
            t_vec = pts[gate_idx + 1] - pts[gate_idx]
        else:
            t_vec = pts[gate_idx] - pts[gate_idx - 1]
        t_norm = float(np.linalg.norm(t_vec))
        tangent = (t_vec / t_norm) if t_norm > 1e-6 else np.array([1.0, 0.0])
        rem_after_gate = max(0.0, total_len - float(cum_s[gate_idx]))
        req_sustained = min(1.0, max(min(0.35, 0.80 * rem_after_gate), 0.50 * rem_after_gate))
        pinch_arr = np.asarray(pinch_xy[:2], dtype=float).copy()
        init_signed = float(np.dot(pinch_arr - pts[gate_idx], tangent))
        init_arc, _ = self._project_onto_polyline(pinch_arr, pts, cum_s)
        return dict(
            request_id=req_id,
            history_idx=history_idx,
            route_version=int(self.route_version),
            route_pts=pts.copy(),
            route_cum_s=cum_s.copy(),
            pinch_xy=pinch_arr,
            gate_idx=int(gate_idx),
            gate_xy=pts[gate_idx].copy(),
            gate_tangent=tangent,
            gate_arc_m=round(float(cum_s[gate_idx]), 3),
            required_sustained_m=round(float(req_sustained), 3),
            pre_goal_dist_m=float(pre_goal_dist_m),
            prev_signed_along=init_signed,
            prev_arc_m=init_arc,
            crossed_gate=False,
            crossed_s=None,
            crossed_xy=None,
            crossed_along_m=0.0,
            crossed_arc_m=None,
            sustained_m=0.0,
        )

    def _update_pinch_gate(self, now, pose_xy, dist_to_goal, arrived=False):
        """Advance directed downstream gate tracking; mark PINCH_CLEARED only on sustained forward traversal.

        Enforces:
        - True directed upstream->downstream gate crossing (never trusts waypoint_idx from later replans).
        - Retreat back to the upstream side immediately clears `crossed_gate` and resets progress.
        - Post-gate sustained progress is measured strictly by forward arclength along the SAME
          verified route (or bounded positive gate-tangent projection), never unsigned Euclidean displacement.
        """
        gate = self.active_pinch_gate
        if gate is None:
            return
        pose_xy = np.asarray(pose_xy[:2], dtype=float)
        gate_xy = np.asarray(gate["gate_xy"][:2], dtype=float)
        tangent = np.asarray(gate["gate_tangent"][:2], dtype=float)
        t_norm = float(np.linalg.norm(tangent))
        tangent = tangent / t_norm if t_norm > 1e-6 else np.array([1.0, 0.0])

        delta = pose_xy - gate_xy
        signed_along = float(np.dot(delta, tangent))
        lateral_vec = delta - signed_along * tangent
        lateral_dist = float(np.linalg.norm(lateral_vec))
        dist_from_pinch = float(np.linalg.norm(pose_xy - np.asarray(gate["pinch_xy"][:2], dtype=float)))

        same_route_gen = (
            gate.get("route_version") is not None
            and int(gate["route_version"]) == int(self.route_version)
            and gate.get("route_pts") is not None
            and gate.get("route_cum_s") is not None
            and len(gate["route_pts"]) >= 2
        )
        arc_s = None
        cross_track = math.inf
        gate_arc = float(gate.get("gate_arc_m", 0.0))
        if same_route_gen:
            arc_s, cross_track = self._project_onto_polyline(pose_xy, gate["route_pts"], gate["route_cum_s"])

        prev_signed = gate.get("prev_signed_along")
        if prev_signed is None:
            prev_signed = float(np.dot(np.asarray(gate["pinch_xy"][:2], dtype=float) - gate_xy, tangent))
        prev_arc = gate.get("prev_arc_m", 0.0)

        # If already crossed, check immediately whether rover retreated back to the upstream side.
        if gate["crossed_gate"]:
            retreated = (
                (same_route_gen and cross_track <= 1.50 and arc_s < gate_arc - 0.02)
                or (signed_along < 0.0 and (not same_route_gen or cross_track > 1.50 or arc_s < gate_arc))
            )
            if retreated:
                gate["crossed_gate"] = False
                gate["crossed_s"] = None
                gate["crossed_xy"] = None
                gate["crossed_along_m"] = 0.0
                gate["crossed_arc_m"] = None
                gate["sustained_m"] = 0.0
                gate["prev_signed_along"] = signed_along
                if arc_s is not None:
                    gate["prev_arc_m"] = arc_s
                return

        if not gate["crossed_gate"]:
            crossed_by_plane = (
                prev_signed < 0.0
                and signed_along >= 0.0
                and lateral_dist <= 1.25
                and dist_from_pinch >= 0.50
            )
            crossed_by_route = (
                same_route_gen
                and cross_track <= 1.25
                and prev_arc < gate_arc
                and arc_s >= gate_arc
                and dist_from_pinch >= 0.50
            )
            if crossed_by_plane or crossed_by_route:
                gate["crossed_gate"] = True
                gate["crossed_s"] = float(now)
                gate["crossed_xy"] = pose_xy.copy()
                gate["crossed_along_m"] = max(0.0, signed_along)
                gate["crossed_arc_m"] = max(gate_arc, arc_s) if arc_s is not None else None
                gate["sustained_m"] = 0.0

        if gate["crossed_gate"]:
            if same_route_gen and cross_track <= 1.50:
                ref_arc = gate.get("crossed_arc_m")
                base_arc = gate_arc if ref_arc is None else max(gate_arc, float(ref_arc))
                forward_progress = max(0.0, arc_s - base_arc)
            elif signed_along >= 0.0 and lateral_dist <= 1.80:
                forward_progress = max(0.0, signed_along - float(gate.get("crossed_along_m", 0.0)))
            else:
                forward_progress = 0.0
            gate["sustained_m"] = forward_progress

            if forward_progress >= float(gate["required_sustained_m"]):
                rec = self.refinement_history[gate["history_idx"]]
                rec["pinch_cleared"] = True
                rec["pinch_cleared_at_s"] = round(float(now), 3)
                rec["outcome"] = "PINCH_CLEARED"
                rec["sustained_post_gate_m"] = round(float(gate["sustained_m"]), 3)
                rec["aux_goal_dist_delta_m"] = round(float(gate["pre_goal_dist_m"] - dist_to_goal), 3)
                self.pinch_cleared_count += 1
                self._record_event(
                    now, "UAV_REFINEMENT_PINCH_CLEARED",
                    request_id=gate["request_id"],
                    pinch_xy_m=gate["pinch_xy"].tolist(),
                    gate_xy_m=gate["gate_xy"].tolist(),
                    sustained_post_gate_m=rec["sustained_post_gate_m"],
                    aux_goal_dist_delta_m=rec["aux_goal_dist_delta_m"],
                    rover_xy=pose_xy.tolist(),
                )
                self.active_pinch_gate = None
                return

        gate["prev_signed_along"] = signed_along
        if arc_s is not None:
            gate["prev_arc_m"] = arc_s

    def _try_request_uav_refinement(self, now, pose_xy, trigger_reason, conservative_len=None,
                                    dilate_onboard=False, allow_followup_same_pinch=False):
        """Event-triggered mid-mission UAV refinement request when blocked, stalled, or forced into huge detour."""
        if not self.dynamic_refinement_enabled:
            return False
        if self.refinement_requests_sent >= self.max_refinement_requests:
            return False
        if self.total_refinement_flight_s >= self.total_refinement_budget_s:
            return False
        if not allow_followup_same_pinch and self._same_pinch_failed_previously(pose_xy):
            return False

        query_states = self.onboard_map.coarse_effective_states
        if dilate_onboard:
            onb = self.onboard_map.onboard_blocked
            if np.any(onb):
                dil = binary_dilation(onb, iterations=1)
                rc_r = self.onboard_map.grid.cell(pose_xy)
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        cell = (rc_r[0] + dr, rc_r[1] + dc)
                        if self.onboard_map.grid.contains(cell):
                            dil[cell] = False
                query_states = np.where(dil, BLOCKED, self.onboard_map.prior_states).astype(np.int8)
        patches, dual_summary = select_dynamic_patches(
            self.onboard_map.grid,
            query_states,
            self.onboard_map.ground_z_m,
            pose_xy,
            self.goal_xy,
            self.onboard_map.rover_radius_m,
            planning_cost=self.onboard_map.planning_cost,
            patch_radius_m=3.5,
            max_patches=2,
            exclude_centers=self.requested_patch_centers,
        )
        if dual_summary.get("optimistic_status") != "PLANNED" or not patches:
            return False
        if conservative_len is not None:
            opt_len = dual_summary.get("optimistic_length_m")
            if opt_len is None or (conservative_len - float(opt_len)) < self.min_detour_saving_m:
                return False

        if dilate_onboard:
            self.onboard_map.seal_stuck_pinch(pose_xy)

        self.refinement_requests_sent += 1
        for p in patches:
            self.requested_patch_centers.append(tuple(p["xy_m"]))
        req_id = self.refinement_requests_sent
        self.active_refinement_id = req_id
        had_route = (conservative_len is not None) or dilate_onboard
        pre_len = (float(conservative_len) if conservative_len is not None
                   else (self._remaining_route_length() if had_route else None))
        self.refinement_had_fallback_route = had_route
        self.active_pinch_context = dict(
            request_id=req_id,
            requested_s=float(now),
            pinch_xy=np.asarray(pose_xy, dtype=float).copy(),
            pre_route_len_m=pre_len,
            had_route=had_route,
            pre_goal_dist_m=float(np.linalg.norm(self.goal_xy - pose_xy)),
            pre_map_version=int(self.onboard_map.map_version),
            trigger_reason=trigger_reason,
        )
        req_payload = dict(
            request_id=req_id,
            created_s=round(float(now), 3),
            map_version=int(self.onboard_map.map_version),
            trigger_reason=trigger_reason,
            rover_xy_m=[round(float(pose_xy[0]), 3), round(float(pose_xy[1]), 3)],
            goal_xy_m=[round(float(self.goal_xy[0]), 3), round(float(self.goal_xy[1]), 3)],
            patches=patches,
            dual_summary=dual_summary,
        )
        self.pending_refinement_request = req_payload
        self.state = "WAITING_UAV_REFINEMENT"
        self.prev_cmd = (0.0, 0.0)
        self._record_event(
            now, "UAV_REFINEMENT_REQUESTED",
            request_id=req_id,
            map_version=int(self.onboard_map.map_version),
            trigger=trigger_reason,
            patches=patches,
            pre_route_len_m=round(pre_len, 3) if pre_len is not None else None,
            optimistic_length_m=dual_summary.get("optimistic_length_m"),
            corridor_unknown_cells=dual_summary.get("corridor_unknown_cell_count"),
            rover_xy=pose_xy.tolist(),
        )
        return True

    def apply_uav_refinement(self, now, pose_xy, local_obstacles_enu,
                             new_prior_states, new_ground_z_m, new_planning_cost=None,
                             response_meta=None, new_vctp=None):
        """Ingest incremental UAV refinement patch, audit candidate route, and set downstream gate."""
        pose_xy = np.asarray(pose_xy, dtype=float)
        meta = response_meta or {}
        req_id = self.active_refinement_id
        if meta.get("request_id") is not None and req_id is not None and int(meta["request_id"]) != int(req_id):
            return False
        if new_vctp is not None:
            self.vctp = new_vctp

        ctx = self.active_pinch_context or dict(
            request_id=req_id,
            requested_s=float(now),
            pinch_xy=pose_xy.copy(),
            pre_route_len_m=None,
            had_route=False,
            pre_goal_dist_m=float(np.linalg.norm(self.goal_xy - pose_xy)),
            pre_map_version=int(self.onboard_map.map_version),
        )
        self.active_refinement_id = None
        self.active_pinch_context = None
        self.blocked_s = 0.0
        self.progress_anchor_xy = pose_xy.copy()
        self.progress_anchor_t = now

        newly_freed = self.onboard_map.merge_uav_refinement(
            new_prior_states, new_ground_z_m, new_planning_cost,
        )
        flight_s = float(meta.get("flight_duration_s", 0.0))
        self.total_refinement_flight_s += flight_s
        self._record_event(
            now, "UAV_REFINEMENT_MAP_MERGED",
            request_id=req_id,
            map_version=int(self.onboard_map.map_version),
            newly_freed_cells=int(newly_freed),
            frames_captured=int(meta.get("frames_captured", 0)),
            flight_duration_s=flight_s,
            rover_xy=pose_xy.tolist(),
        )

        if newly_freed <= 0:
            rec = dict(
                request_id=req_id,
                map_version=int(self.onboard_map.map_version),
                completed_s=round(float(now), 3),
                pinch_xy_m=[round(float(ctx["pinch_xy"][0]), 3), round(float(ctx["pinch_xy"][1]), 3)],
                pre_route_len_m=round(ctx["pre_route_len_m"], 3) if ctx["pre_route_len_m"] is not None else None,
                post_route_len_m=None,
                newly_freed_cells=0,
                route_verified=False,
                pinch_cleared=False,
                unlocked=False,
                outcome="NO_NEW_FREE_CELLS",
                detail="UAV_REFINEMENT_NO_NEW_FREE_CELLS",
                frames_captured=int(meta.get("frames_captured", 0)),
                flight_duration_s=flight_s,
                patches=meta.get("patches", []),
                newly_freed_xy_m=meta.get("newly_freed_xy_m", []),
            )
            self.refinement_history.append(rec)
            self.state = "STOPPING_SAFE"
            self.pending_stop_reason = "UAV_REFINEMENT_NO_NEW_FREE_CELLS"
            self._record_event(
                now, "UAV_REFINEMENT_NO_SAFE_DETOUR",
                request_id=req_id, newly_freed_cells=0, reason="UAV_REFINEMENT_NO_NEW_FREE_CELLS",
            )
            return False

        ok, detail = self._attempt_replan(now, pose_xy, local_obstacles_enu, f"UAV_REFINEMENT_{req_id}")
        replan_meta = self.onboard_map.last_replan_audit or {}
        post_len = self._remaining_route_length() if ok else None
        uses_new = bool(replan_meta.get("uses_newly_freed", False))
        pre_len = ctx.get("pre_route_len_m")
        len_gain = (float(pre_len) - float(post_len)) if (ok and pre_len is not None and post_len is not None) else 0.0
        effective_gain = (not ctx.get("had_route", False)) or uses_new or (len_gain >= 1.5)
        route_verified = bool(
            ok
            and replan_meta.get("vctp_all_passed", True)
            and replan_meta.get("full_hard_verified", replan_meta.get("vctp_all_passed", True))
            and effective_gain
        )

        if route_verified:
            outcome = "ROUTE_VERIFIED"
        elif ok and not effective_gain:
            outcome = "NO_EFFECTIVE_GAIN"
        elif detail.startswith("REPLAN_VCTP_REJECTED"):
            outcome = "VCTP_REJECTED"
        else:
            outcome = "NO_ROUTE"

        rec = dict(
            request_id=req_id,
            map_version=int(self.onboard_map.map_version),
            completed_s=round(float(now), 3),
            pinch_xy_m=[round(float(ctx["pinch_xy"][0]), 3), round(float(ctx["pinch_xy"][1]), 3)],
            pre_route_len_m=round(float(pre_len), 3) if pre_len is not None else None,
            post_route_len_m=round(float(post_len), 3) if post_len is not None else None,
            uses_newly_freed=uses_new,
            newly_freed_cells=int(newly_freed),
            vctp_audited=bool(replan_meta.get("vctp_audited", False)),
            vctp_all_passed=bool(replan_meta.get("vctp_all_passed", False)),
            entry_transition_verified=bool(replan_meta.get("entry_transition_verified", False)),
            full_hard_verified=bool(replan_meta.get("full_hard_verified", False)),
            replan_elapsed_ms=replan_meta.get("elapsed_ms"),
            route_verified=route_verified,
            pinch_cleared=False,
            pinch_cleared_at_s=None,
            unlocked=route_verified,
            outcome=outcome,
            detail=detail,
            frames_captured=int(meta.get("frames_captured", 0)),
            flight_duration_s=flight_s,
            patches=meta.get("patches", []),
            newly_freed_xy_m=meta.get("newly_freed_xy_m", []),
        )
        hist_idx = len(self.refinement_history)
        self.refinement_history.append(rec)

        if route_verified:
            self.route_verified_count += 1
            self.state = "TRACKING"
            self.active_pinch_gate = self._build_directed_pinch_gate(
                req_id, hist_idx, ctx["pinch_xy"], self.route_xy, ctx["pre_goal_dist_m"],
            )
            if self.active_pinch_gate is not None:
                rec["gate_xy_m"] = [round(float(x), 3) for x in self.active_pinch_gate["gate_xy"]]
                rec["gate_arc_m"] = self.active_pinch_gate["gate_arc_m"]
            self._record_event(
                now, "UAV_REFINEMENT_ROUTE_VERIFIED",
                request_id=req_id,
                map_version=int(self.onboard_map.map_version),
                newly_freed_cells=int(newly_freed),
                uses_newly_freed=uses_new,
                post_route_len_m=rec["post_route_len_m"],
                gate_xy_m=rec.get("gate_xy_m"),
                frames_captured=rec["frames_captured"],
                flight_duration_s=flight_s,
                detail=detail,
            )
            return True

        # Route was either VCTP-rejected, failed to connect, or had no effective gain over the pinched route.
        event_kind = (
            "UAV_REFINEMENT_NO_EFFECTIVE_GAIN" if outcome == "NO_EFFECTIVE_GAIN"
            else ("UAV_REFINEMENT_VCTP_REJECTED" if outcome == "VCTP_REJECTED"
                  else "UAV_REFINEMENT_NO_SAFE_DETOUR")
        )
        self._record_event(
            now, event_kind,
            request_id=req_id,
            map_version=int(self.onboard_map.map_version),
            newly_freed_cells=int(newly_freed),
            uses_newly_freed=uses_new,
            reason=detail,
        )
        # Allow at most 1 follow-up if cells were freed along a longer corridor and budget remains.
        if (newly_freed > 0 and outcome != "VCTP_REJECTED"
                and self._try_request_uav_refinement(
                    now, pose_xy, f"UAV_REFINEMENT_{req_id}_FOLLOWUP",
                    conservative_len=None, allow_followup_same_pinch=True,
                )):
            return False

        self.state = "STOPPING_SAFE"
        self.pending_stop_reason = f"UAV_REFINEMENT_{outcome}: {detail}"
        return False

    def _record_event(self, now, kind, **details):
        event = dict(time_s=round(float(now), 3), type=kind, **details)
        self.report.events.append(event)

    def _attempt_replan(self, now, pose_xy, local_obstacles_enu, trigger_reason):
        self.last_replan_t = now
        if self.before_replan is not None:
            self.before_replan()
            self.prev_cmd = (0.0, 0.0)
            self.progress_anchor_xy = None
        replan_goal_tol = min(0.22, max(0.10, float(self.goal_tolerance_m) - 0.04))
        target_goal_xy = getattr(self, "original_goal_xy", self.goal_xy)
        new_route, replan_reason, meta = self.onboard_map.replan_with_audit(
            pose_xy, target_goal_xy, local_obstacles_enu,
            vctp=self.vctp, start_yaw=self._current_yaw,
            goal_tol_m=replan_goal_tol,
        )
        if new_route is not None:
            self.route_xy = np.asarray(new_route, dtype=float)
            if len(self.route_xy) > 0:
                self.goal_xy = self.route_xy[-1].copy()
            self.route_version += 1
            self.route_history.append(self.route_xy.tolist())
            self.waypoint_idx = 0
            self.blocked_s = 0.0
            self.report.replan_count += 1
            length_m = float(np.linalg.norm(np.diff(self.route_xy, axis=0), axis=1).sum()) if len(self.route_xy) > 1 else 0.0
            self._record_event(
                now, "REPLAN_SUCCESS", trigger=trigger_reason,
                detail=replan_reason, new_length_m=round(length_m, 3),
                waypoints=len(self.route_xy),
                vctp_audited=meta.get("vctp_audited", False),
                vctp_retries=meta.get("retries", 0),
                replan_elapsed_ms=meta.get("elapsed_ms"),
                rover_xy=pose_xy.tolist(),
            )
            return True, replan_reason

        self._record_event(
            now, "REPLAN_FAILED", trigger=trigger_reason,
            reason=replan_reason,
            vctp_audited=meta.get("vctp_audited", False),
            replan_elapsed_ms=meta.get("elapsed_ms"),
            rover_xy=pose_xy.tolist(),
        )
        return False, replan_reason

    def step(self, now, dt, pose_xyz, rpy, speed_mps, yaw_rate_rad_s,
             lidar_body_xy, lidar_enu_xy, rgbd_body_xy, rgbd_enu_xy, drop_count=0, rgbd_frame=None):
        """Run one navigation control tick. Returns (v_cmd, w_cmd, debug_dict)."""
        pose_xy = np.asarray(pose_xyz[:2], dtype=float)
        roll, pitch, yaw = map(float, rpy)
        self._current_yaw = yaw
        dist_to_goal = float(np.linalg.norm(self.goal_xy - pose_xy))

        if len(lidar_body_xy):
            self.report.lidar_detection_frames += 1
        if len(rgbd_body_xy):
            self.report.rgbd_detection_frames += 1
        if drop_count > 0:
            self.report.drop_detection_frames += 1

        if len(lidar_body_xy) and len(rgbd_body_xy):
            obs_body = np.vstack((lidar_body_xy, rgbd_body_xy))
            obs_enu = np.vstack((lidar_enu_xy, rgbd_enu_xy))
        elif len(lidar_body_xy):
            obs_body, obs_enu = lidar_body_xy, lidar_enu_xy
        elif len(rgbd_body_xy):
            obs_body, obs_enu = rgbd_body_xy, rgbd_enu_xy
        else:
            obs_body = np.empty((0, 2), dtype=float)
            obs_enu = np.empty((0, 2), dtype=float)

        map_lidar_enu = lidar_enu_xy
        map_rgbd_enu = rgbd_enu_xy
        ignore_pts = ([] if self.victim_ignore_xy is None else [self.victim_ignore_xy]) + self.extra_victim_ignore_xy
        if ignore_pts:
            r_ign = self.victim_ignore_radius_m
            for ipt in ignore_pts:
                if len(map_lidar_enu):
                    map_lidar_enu = map_lidar_enu[np.linalg.norm(map_lidar_enu - ipt, axis=1) > r_ign]
                if len(map_rgbd_enu):
                    map_rgbd_enu = map_rgbd_enu[np.linalg.norm(map_rgbd_enu - ipt, axis=1) > r_ign]

        newly_blocked = self.onboard_map.update(pose_xy, map_lidar_enu, map_rgbd_enu)
        if newly_blocked:
            self._record_event(
                now, "OBSTACLE_CELLS_BLOCKED",
                cells=[dict(row=r, col=c, xy_m=self.onboard_map.fine_grid.center((r, c)).tolist(), source=src)
                       for r, c, src in newly_blocked[:12]],
                total_new=len(newly_blocked),
                rover_xy=pose_xy.tolist(),
            )

        is_still = abs(speed_mps) < self.settle_speed_mps and abs(yaw_rate_rad_s) < self.settle_yaw_rate
        self.stationary_s = self.stationary_s + dt if is_still else 0.0

        if self.report.status in ("ARRIVED", "STOPPED_SAFE"):
            self.prev_cmd = (0.0, 0.0)
            return 0.0, 0.0, dict(state=self.state, status=self.report.status,
                                  dist_to_goal_m=dist_to_goal, stationary_s=self.stationary_s)

        if self.state == "WAITING_UAV_REFINEMENT":
            self.prev_cmd = (0.0, 0.0)
            self.progress_anchor_xy = pose_xy.copy()
            self.progress_anchor_t = now
            self.total_refinement_wait_s += dt
            ctx = self.active_pinch_context or {}
            waited_s = float(now) - float(ctx.get("requested_s", now))
            if waited_s >= self.per_refinement_wait_cap_s:
                req_id = self.active_refinement_id
                self.active_refinement_id = None
                self.active_pinch_context = None
                reason = f"UAV_REFINEMENT_WAIT_TIMEOUT(req={req_id}, waited={waited_s:.1f}s)"
                self.refinement_history.append(dict(
                    request_id=req_id,
                    map_version=int(self.onboard_map.map_version),
                    completed_s=round(float(now), 3),
                    newly_freed_cells=0,
                    route_verified=False,
                    pinch_cleared=False,
                    unlocked=False,
                    outcome="WAIT_TIMEOUT",
                    detail=reason,
                ))
                self.state = "STOPPING_SAFE"
                self.pending_stop_reason = reason
                self._record_event(now, "UAV_REFINEMENT_WAIT_TIMEOUT", request_id=req_id, waited_s=round(waited_s, 2))
                return 0.0, 0.0, dict(
                    state=self.state, status=self.report.status, reason=reason,
                    dist_to_goal_m=dist_to_goal, stationary_s=self.stationary_s,
                )
            return 0.0, 0.0, dict(
                state=self.state,
                status=self.report.status,
                dist_to_goal_m=dist_to_goal,
                stationary_s=self.stationary_s,
                active_refinement_id=self.active_refinement_id,
                refinement_waited_s=round(waited_s, 2),
            )

        if self.state == "STOPPING_SAFE":
            self.prev_cmd = (0.0, 0.0)
            if self.stationary_s >= self.settle_time_s:
                self.state = "STOPPED_SAFE"
                self.report.status = "STOPPED_SAFE"
                self.report.reason = self.pending_stop_reason
                self._record_event(now, "STOPPED_SAFE", reason=self.pending_stop_reason,
                                   rover_xy=pose_xy.tolist(), dist_to_goal_m=round(dist_to_goal, 3))
            return 0.0, 0.0, dict(state=self.state, status=self.report.status,
                                  reason=self.pending_stop_reason,
                                  dist_to_goal_m=dist_to_goal, stationary_s=self.stationary_s)

        if dist_to_goal <= self.goal_tolerance_m or self.state == "SETTLING_AT_GOAL":
            if dist_to_goal <= self.goal_tolerance_m + 0.10:
                self.state = "SETTLING_AT_GOAL"
                self.prev_cmd = (0.0, 0.0)
                if self.stationary_s >= self.settle_time_s:
                    self._update_pinch_gate(now, pose_xy, dist_to_goal, arrived=True)
                    self.state = "ARRIVED"
                    self.report.status = "ARRIVED"
                    self._record_event(now, "ARRIVED_SETTLED", rover_xy=pose_xy.tolist(),
                                       dist_to_goal_m=round(dist_to_goal, 3),
                                       stationary_s=round(self.stationary_s, 2))
                return 0.0, 0.0, dict(state=self.state, status=self.report.status,
                                      dist_to_goal_m=dist_to_goal, stationary_s=self.stationary_s)
            else:
                self.state = "TRACKING"

        self._update_pinch_gate(now, pose_xy, dist_to_goal, arrived=False)

        needs_replan, invalid_reason = self.onboard_map.route_needs_replan(
            self.route_xy, self.waypoint_idx, pose_xy, obs_enu)
        if needs_replan and (now - self.last_replan_t >= 0.8 or newly_blocked):
            prev_rem_len = self._remaining_route_length()
            ok, detail = self._attempt_replan(now, pose_xy, obs_enu, invalid_reason)
            if not ok:
                if self._try_request_uav_refinement(now, pose_xy, detail, conservative_len=None):
                    return 0.0, 0.0, dict(
                        state=self.state, status=self.report.status,
                        reason="UAV_REFINEMENT_REQUESTED", dist_to_goal_m=dist_to_goal,
                        active_refinement_id=self.active_refinement_id,
                    )
                self.state = "STOPPING_SAFE"
                self.pending_stop_reason = detail
                self.prev_cmd = (0.0, 0.0)
                return 0.0, 0.0, dict(state=self.state, status=self.report.status,
                                      reason=detail, dist_to_goal_m=dist_to_goal)
            new_rem_len = self._remaining_route_length()
            if (new_rem_len - prev_rem_len) >= self.min_detour_saving_m:
                if self._try_request_uav_refinement(
                    now, pose_xy, f"HUGE_DETOUR(+{new_rem_len - prev_rem_len:.1f}m)",
                    conservative_len=new_rem_len,
                ):
                    return 0.0, 0.0, dict(
                        state=self.state, status=self.report.status,
                        reason="UAV_REFINEMENT_REQUESTED", dist_to_goal_m=dist_to_goal,
                        active_refinement_id=self.active_refinement_id,
                    )
            if self.before_replan is not None:
                return 0.0, 0.0, dict(state=self.state, status=self.report.status, reason=detail)
            dist_to_goal = float(np.linalg.norm(self.goal_xy - pose_xy))

        self.waypoint_idx, lookahead_xy = compute_lookahead(
            self.route_xy, pose_xy, self.waypoint_idx, self.lookahead_m)

        inp = LocalPlannerInput(
            pose_xy=pose_xy,
            yaw=yaw,
            attitude_rp=(roll, pitch),
            speed_mps=speed_mps,
            prev_cmd=self.prev_cmd,
            lookahead_xy=lookahead_xy,
            goal_xy=self.goal_xy,
            dist_to_goal=dist_to_goal,
            obstacles_body_xy=obs_body,
            lidar_obstacles_body_xy=lidar_body_xy,
            rgbd_obstacles_body_xy=rgbd_body_xy,
            onboard_map=self.onboard_map,
            rgbd_frame=rgbd_frame,
        )
        v_cmd, w_cmd, info = self.local_planner.compute(inp)

        if info.get("mode") == "UNSAFE_ATTITUDE":
            self.state = "STOPPING_SAFE"
            self.pending_stop_reason = (f"UNSAFE_ATTITUDE: roll={math.degrees(roll):.1f}deg, "
                                        f"pitch={math.degrees(pitch):.1f}deg")
            self._record_event(now, "UNSAFE_ATTITUDE_STOP", reason=self.pending_stop_reason,
                               rover_xy=pose_xy.tolist())
            self.prev_cmd = (0.0, 0.0)
            return 0.0, 0.0, dict(state=self.state, status=self.report.status,
                                  reason=self.pending_stop_reason, dist_to_goal_m=dist_to_goal)

        if info.get("blocked_locally"):
            self.blocked_s += dt
            if self.blocked_s >= 1.2 and now - self.last_replan_t >= 1.2:
                ok, detail = self._attempt_replan(now, pose_xy, obs_enu, "LOCAL_PLANNER_BLOCKED")
                if not ok:
                    if self._try_request_uav_refinement(now, pose_xy, detail, conservative_len=None):
                        return 0.0, 0.0, dict(
                            state=self.state, status=self.report.status,
                            reason="UAV_REFINEMENT_REQUESTED", dist_to_goal_m=dist_to_goal,
                            active_refinement_id=self.active_refinement_id,
                        )
                    self.state = "STOPPING_SAFE"
                    self.pending_stop_reason = detail
                    self.prev_cmd = (0.0, 0.0)
                    return 0.0, 0.0, dict(state=self.state, status=self.report.status,
                                          reason=detail, dist_to_goal_m=dist_to_goal)
                if self.before_replan is not None:
                    return 0.0, 0.0, dict(state=self.state, status=self.report.status, reason=detail)
            if self.blocked_s >= 3.0:
                min_obs = info.get("min_obs_m", float("inf"))
                map_clear = info.get("map_clearance_m", float("inf"))
                if min_obs < 1.5:
                    reason = (f"OBSTACLE_BLOCKED_LOCALLY: nearby obstacle at {min_obs:.2f} m "
                              f"leaves no safe rollout on confirmed terrain")
                elif map_clear < 0.35:
                    reason = (f"UNCONFIRMED_TERRAIN_AHEAD: confirmed corridor clearance "
                              f"{map_clear:.2f} m insufficient to continue safely")
                else:
                    reason = "NO_SAFE_LOCAL_ROLLOUT: unable to find safe control command"
                if self._try_request_uav_refinement(
                    now, pose_xy, f"LOCAL_BLOCKED: {reason}", conservative_len=None, dilate_onboard=True,
                ):
                    return 0.0, 0.0, dict(
                        state=self.state, status=self.report.status,
                        reason="UAV_REFINEMENT_REQUESTED", dist_to_goal_m=dist_to_goal,
                        active_refinement_id=self.active_refinement_id,
                    )
                self.state = "STOPPING_SAFE"
                self.pending_stop_reason = reason
                self._record_event(now, "LOCAL_STOP", reason=reason, rover_xy=pose_xy.tolist())
                self.prev_cmd = (0.0, 0.0)
                return 0.0, 0.0, dict(state=self.state, status=self.report.status,
                                      reason=reason, dist_to_goal_m=dist_to_goal)
        else:
            self.blocked_s = max(0.0, self.blocked_s - 0.5 * dt)

        if self.progress_anchor_xy is None:
            self.progress_anchor_xy = pose_xy.copy()
            self.progress_anchor_t = now
        elif float(np.linalg.norm(pose_xy - self.progress_anchor_xy)) >= 0.25:
            self.progress_anchor_xy = pose_xy.copy()
            self.progress_anchor_t = now
        elif now - self.progress_anchor_t >= 10.0:
            if (self.dynamic_refinement_enabled
                    and self.refinement_requests_sent < self.max_refinement_requests
                    and self._try_request_uav_refinement(
                        now, pose_xy, f"STUCK_NEAR_OBSTACLE(dist={dist_to_goal:.2f}m)",
                        conservative_len=None, dilate_onboard=True,
                    )):
                return 0.0, 0.0, dict(
                    state=self.state, status=self.report.status,
                    reason="UAV_REFINEMENT_REQUESTED", dist_to_goal_m=dist_to_goal,
                    active_refinement_id=self.active_refinement_id,
                )
            if now - self.progress_anchor_t >= 16.0:
                reason = (f"STUCK_NO_PROGRESS: net movement < 0.25 m over 16.0 s "
                          f"(dist_to_goal={dist_to_goal:.2f} m)")
                self.state = "STOPPING_SAFE"
                self.pending_stop_reason = reason
                self._record_event(now, "STUCK_STOP", reason=reason, rover_xy=pose_xy.tolist())
                self.prev_cmd = (0.0, 0.0)
                return 0.0, 0.0, dict(state=self.state, status=self.report.status,
                                      reason=reason, dist_to_goal_m=dist_to_goal)

        self.prev_cmd = (v_cmd, w_cmd)
        min_lidar = float(np.min(np.linalg.norm(lidar_body_xy, axis=1))) if len(lidar_body_xy) else None
        min_rgbd = float(np.min(np.linalg.norm(rgbd_body_xy, axis=1))) if len(rgbd_body_xy) else None
        return v_cmd, w_cmd, dict(
            state=self.state,
            mode=info.get("mode", self.state),
            status=self.report.status,
            waypoint_idx=self.waypoint_idx,
            lookahead_xy=lookahead_xy.tolist(),
            dist_to_goal_m=dist_to_goal,
            stationary_s=self.stationary_s,
            min_lidar_obs_m=min_lidar,
            min_rgbd_obs_m=min_rgbd,
            lidar_obs_count=int(len(lidar_body_xy)),
            rgbd_obs_count=int(len(rgbd_body_xy)),
            drop_count=int(drop_count),
            replan_count=self.report.replan_count,
            **{key: info[key] for key in ("action_source", "network_proposal_vw") if key in info},
        )
