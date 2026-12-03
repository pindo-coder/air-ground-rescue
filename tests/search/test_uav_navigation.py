"""Unit tests for closed-loop UAV-map route tracking and LiDAR/RGB-D obstacle checking."""
from pathlib import Path
import math
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for name in ("uav_mapper", "uav_map_rover"):
    sys.path.insert(0, str(ROOT / "controllers" / name))

from grid_route import plan
from route_tracker import (
    DEPTH_OFFSET_BODY,
    DEPTH_PITCH_RAD,
    LIDAR_LAYER_ELEVATIONS_RAD,
    LIDAR_OFFSET_BODY,
    LocalPlannerInput,
    OnboardObstacleMap,
    RouteNavigationController,
    RoverPoseEstimator,
    RuleLocalPlanner,
    extract_lidar_obstacles,
    extract_rgbd_obstacles,
    gravity_rotation,
    rotation_2d,
    sample_ground_z,
    wheel_velocities_rad_s,
)
from survey_map import BLOCKED, FREE, UNKNOWN, Grid


def _sloped_ground(grid, slope_x=0.25, base_z=1.0):
    rows, cols = np.indices(grid.shape)
    x = grid.origin[0] + (cols + 0.5) * grid.resolution
    return base_z + slope_x * x


class UavNavigationTests(unittest.TestCase):
    def test_lidar_rejects_14_deg_uphill_slope_but_detects_obstacle_on_slope(self):
        grid = Grid.from_bounds([[0.0, -5.0], [10.0, 5.0]], 0.5)
        slope = math.tan(math.radians(14.0))
        ground_z = _sloped_ground(grid, slope_x=slope, base_z=1.0)
        rover_xy = np.array([2.0, 0.0])
        rover_z = 1.0 + slope * rover_xy[0]
        # Rover pitched nose-up by 14 deg -> negative pitch in Webots ENU (+Y left).
        pitch = -math.radians(14.0)
        pose_xyz = np.array([rover_xy[0], rover_xy[1], rover_z])

        # Synthesize LiDAR hitting smooth uphill ground ahead (no obstacles).
        n_rays = 360
        angles = np.linspace(math.pi, -math.pi, n_rays, endpoint=False)
        layers = []
        r_grav = gravity_rotation(0.0, pitch)
        for el in LIDAR_LAYER_ELEVATIONS_RAD:
            ranges = np.full(n_rays, 8.0)
            for i, az in enumerate(angles):
                dir_body = np.array([math.cos(el) * math.cos(az),
                                     math.cos(el) * math.sin(az),
                                     math.sin(el)])
                dir_enu = dir_body @ r_grav.T
                orig_enu = pose_xyz + LIDAR_OFFSET_BODY @ r_grav.T
                # Intersect ray with plane z = 1.0 + slope * x
                denom = dir_enu[2] - slope * dir_enu[0]
                if denom < -1e-6:
                    t = (1.0 + slope * orig_enu[0] - orig_enu[2]) / denom
                    if 0.3 < t < 7.5:
                        ranges[i] = t
            layers.append(ranges)

        body_obs, enu_obs = extract_lidar_obstacles(layers, pose_xyz, (0.0, pitch, 0.0), grid, ground_z)
        self.assertEqual(len(body_obs), 0)

        # Now inject a 0.45 m tall boulder straight ahead at range 2.0 m across front 10 rays.
        for layer in layers:
            layer[175:185] = 2.0
        body_obs2, enu_obs2 = extract_lidar_obstacles(layers, pose_xyz, (0.0, pitch, 0.0), grid, ground_z)
        self.assertGreater(len(body_obs2), 0)
        self.assertAlmostEqual(float(np.median(enu_obs2[:, 0])), rover_xy[0] + 2.0 * math.cos(math.radians(14.0)), delta=0.35)

    def test_rgbd_rejects_flat_ground_and_detects_raised_obstacle_and_drop(self):
        grid = Grid.from_bounds([[0.0, -5.0], [10.0, 5.0]], 0.5)
        ground_z = np.full(grid.shape, 1.0, dtype=float)
        pose_xyz = np.array([2.0, 0.0, 1.0])

        h, w = 240, 320
        focal = w / 2.0
        yy, xx = np.indices((h, w), dtype=float)
        cp, sp = math.cos(DEPTH_PITCH_RAD), math.sin(DEPTH_PITCH_RAD)
        # Ray direction in body frame for unit optical-axis depth:
        # cam_dir = (1, -(u-cx)/f, -(v-cy)/f)
        # body_z = 0.30 + d * (-sp * 1 + cp * cam_z)
        cam_z = -(yy - (h - 1) / 2.0) / focal
        dz_dd = -sp + cp * cam_z
        depth = np.where(dz_dd < -0.02, -DEPTH_OFFSET_BODY[2] / np.where(dz_dd < -0.02, dz_dd, -1.0), 12.0)
        depth = np.clip(depth, 0.2, 12.0)

        b0, e0, drops0 = extract_rgbd_obstacles(depth, pose_xyz, (0.0, 0.0, 0.0), grid, ground_z)
        self.assertEqual(len(b0), 0)
        self.assertEqual(drops0, 0)

        # Place a low obstacle block in center of image at 1.6 m depth.
        depth_obs = depth.copy()
        depth_obs[80:140, 130:190] = 1.6
        b1, e1, drops1 = extract_rgbd_obstacles(depth_obs, pose_xyz, (0.0, 0.0, 0.0), grid, ground_z)
        self.assertGreater(len(b1), 0)
        self.assertEqual(drops1, 0)
        self.assertAlmostEqual(float(np.median(e1[:, 0])), 2.0 + 0.26 + 1.6, delta=0.25)

        # Simulate a gully drop at bottom-center (depth suddenly 2.1 m instead of ground ~0.6 m).
        depth_drop = depth.copy()
        depth_drop[180:225, 130:190] = 2.1
        b2, e2, drops2 = extract_rgbd_obstacles(depth_drop, pose_xyz, (0.0, 0.0, 0.0), grid, ground_z)
        self.assertGreater(drops2, 0)
        self.assertGreater(len(b2), 0)

        # Overhead tree canopy (top rows at 1.6 m depth -> ~1.1 m above ground, well above 0.42 m rover)
        # must NOT be projected onto the ground obstacle map.
        depth_canopy = depth.copy()
        depth_canopy[0:45, 100:220] = 1.6
        b3, e3, drops3 = extract_rgbd_obstacles(depth_canopy, pose_xyz, (0.0, 0.0, 0.0), grid, ground_z)
        self.assertEqual(len(b3), 0)
        self.assertEqual(drops3, 0)

    def test_onboard_map_replans_detour_and_stops_when_corridor_blocked_by_unknowns(self):
        grid = Grid.from_bounds([[0.0, 0.0], [10.0, 10.0]], 0.5)
        states = np.full(grid.shape, FREE, dtype=np.int8)
        ground_z = np.zeros(grid.shape, dtype=float)
        cost = np.ones(grid.shape, dtype=float)
        start = grid.center((10, 3))
        goal = grid.center((10, 16))

        omap = OnboardObstacleMap(grid, states, ground_z, cost, rover_radius_m=0.40, confirm_frames=2)
        initial = plan(grid, states, start, goal, 0.40, cost)

        # Inject a single boulder on the open route -> should replan cleanly inside FREE terrain.
        boulder_pt = np.tile(grid.center((10, 9)), (5, 1))
        omap.update(start + np.array([1.5, 0.0]), boulder_pt, np.empty((0, 2)))
        omap.update(start + np.array([1.5, 0.0]), boulder_pt, np.empty((0, 2)))
        needs, _ = omap.route_needs_replan(initial, 0, start, boulder_pt)
        self.assertTrue(needs)
        detour, reason = omap.replan(start, goal, boulder_pt)
        self.assertIsNotNone(detour)
        self.assertIn("REPLANNED", reason)
        self.assertTrue(all(omap.effective_states[omap.fine_grid.cell(p)] == FREE for p in detour))

        # A 3-cell-wide (1.5 m) confirmed corridor flanked by UNKNOWN cells:
        # 1) a localized 0.15 m rock still leaves a confirmed bypass inside FREE terrain;
        # 2) a wider barrier across the corridor forces a safe stop with explicit reason.
        narrow = np.full(grid.shape, UNKNOWN, dtype=np.int8)
        narrow[9:12, 2:18] = FREE
        omap2 = OnboardObstacleMap(grid, narrow, ground_z, cost, rover_radius_m=0.40, confirm_frames=2)
        for _ in range(2):
            omap2.update(start + np.array([1.5, 0.0]), boulder_pt, boulder_pt)
        bypass, _ = omap2.replan(start, goal, boulder_pt)
        self.assertIsNotNone(bypass)
        self.assertTrue(all(narrow[grid.cell(p)] == FREE for p in bypass))

        barrier_pts = np.column_stack((np.full(11, grid.center((10, 9))[0]), np.linspace(4.65, 5.85, 11)))
        for _ in range(2):
            omap2.update(start + np.array([1.5, 0.0]), barrier_pts, barrier_pts)
        no_route, stop_reason = omap2.replan(start, goal, barrier_pts)
        self.assertIsNone(no_route)
        self.assertIn("OBSTACLE_BLOCKED_NO_CONFIRMED_DETOUR", stop_reason)
        self.assertIn("unknown", stop_reason.lower())

    def test_controller_tracks_open_route_and_settles_at_goal(self):
        grid = Grid.from_bounds([[0.0, 0.0], [10.0, 10.0]], 0.5)
        states = np.full(grid.shape, FREE, dtype=np.int8)
        ground_z = np.zeros(grid.shape, dtype=float)
        cost = np.ones(grid.shape, dtype=float)
        start = grid.center((10, 3))
        goal = grid.center((10, 12))
        route = plan(grid, states, start, goal, 0.40, cost)

        omap = OnboardObstacleMap(grid, states, ground_z, cost, rover_radius_m=0.40)
        ctrl = RouteNavigationController(omap, route, goal, settle_time_s=1.5)

        x, y, yaw = float(start[0]), float(start[1]), 0.0
        v_cur, w_cur = 0.0, 0.0
        dt = 0.1
        for step in range(400):
            now = step * dt
            v_cmd, w_cmd, _ = ctrl.step(
                now, dt, np.array([x, y, 0.0]), (0.0, 0.0, yaw),
                abs(v_cur), abs(w_cur),
                np.empty((0, 2)), np.empty((0, 2)), np.empty((0, 2)), np.empty((0, 2)),
            )
            # Simple kinematic vehicle response.
            v_cur = 0.4 * v_cur + 0.6 * v_cmd
            w_cur = 0.4 * w_cur + 0.6 * w_cmd
            x += v_cur * math.cos(yaw) * dt
            y += v_cur * math.sin(yaw) * dt
            yaw += w_cur * dt
            if ctrl.report.status == "ARRIVED":
                break

        self.assertEqual(ctrl.report.status, "ARRIVED")
        self.assertLessEqual(math.hypot(x - goal[0], y - goal[1]), 0.35)
        self.assertLess(abs(v_cur), 0.03)

    def test_wheel_velocity_saturation_preserves_turn_ratio(self):
        left, right = wheel_velocities_rad_s(0.42, 0.85)
        self.assertLessEqual(max(abs(left), abs(right)), 9.5 + 1e-6)
        self.assertGreater(right, left)

    def test_pose_estimator_fuses_encoders_and_gps(self):
        est = RoverPoseEstimator([1.0, 2.0, 0.5], 0.0)
        xyz, yaw = est.update([1.05, 2.0, 0.5], (0.0, 0.0, 0.0), [0.5, 0.5], 0.1)
        self.assertGreater(xyz[0], 1.0)
        self.assertAlmostEqual(yaw, 0.0)

    def test_pose_estimator_remains_settled_under_realistic_gps_and_imu_noise(self):
        rng = np.random.default_rng(7)
        est = RoverPoseEstimator([1.0, 2.0, 0.5], 0.5)
        for _ in range(30):
            gps = np.array([1.0, 2.0, 0.5]) + rng.normal(0.0, 0.025, 3)
            yaw = 0.5 + float(rng.normal(0.0, 0.003))
            est.update(gps, (0.0, 0.0, yaw), [0.0, 0.0], 0.1)
        self.assertLess(est.speed_mps, 0.03)
        self.assertLess(est.yaw_rate_rad_s, 0.08)

    def test_local_replan_vctp_hard_vetting_retries_and_rejects_unpassable(self):
        from vctp import FineTerrainSurface, VctpChecker

        grid = Grid((-5.0, -5.0), 0.5, (20, 20))
        states = np.full(grid.shape, FREE, dtype=np.int8)
        fine_grid = Grid(grid.origin, 0.125, (grid.shape[0] * 4, grid.shape[1] * 4))
        fine_z = np.zeros(fine_grid.shape, dtype=float)
        # 1) Localized single-row micro-bump in the middle of the direct path: VCTP retries must steer around it.
        c_mid = fine_grid.cell((0.0, 0.0))
        fine_z[c_mid[0] - 1:c_mid[0] + 2, c_mid[1] - 1:c_mid[1] + 2] = 0.28
        vctp = VctpChecker(FineTerrainSurface(fine_grid, fine_z, grid, states))
        omap = OnboardObstacleMap(grid, states, np.zeros(grid.shape), np.ones(grid.shape), rover_radius_m=0.40)

        route, reason, meta = omap.replan_with_audit(
            np.array([-2.5, 0.0]), np.array([2.5, 0.0]), vctp=vctp, start_yaw=0.0,
        )
        self.assertIsNotNone(route, f"Expected VCTP-verified bypass around micro-bump, got: {reason}")
        self.assertTrue(meta["vctp_audited"])
        self.assertTrue(meta["vctp_all_passed"])
        self.assertEqual(meta["audit"]["fail_count"], 0)
        self.assertEqual(meta["audit"]["unknown_count"], 0)

        # 2) Full wall of fine bumps across the entire corridor while coarse states stay FREE -> MUST reject!
        fine_z_wall = np.zeros(fine_grid.shape, dtype=float)
        fine_z_wall[:, c_mid[1]:c_mid[1] + 2] = 0.30
        vctp_wall = VctpChecker(FineTerrainSurface(fine_grid, fine_z_wall, grid, states))
        no_route, rej_reason, rej_meta = omap.replan_with_audit(
            np.array([-2.5, 0.0]), np.array([2.5, 0.0]), vctp=vctp_wall, start_yaw=0.0,
        )
        self.assertIsNone(no_route)
        self.assertTrue(rej_reason.startswith("REPLAN_VCTP_REJECTED"))
        self.assertFalse(rej_meta["vctp_all_passed"])
        self.assertFalse(rej_meta["full_hard_verified"])

        # 3) Single-pixel belly spike right under start pose: Tier-2 local replan MUST NOT use unverified
        #    start recovery to bypass entry vetting.
        fine_z_start = np.zeros(fine_grid.shape, dtype=float)
        fine_z_start[fine_grid.cell((-2.29, 0.0))] = 0.28  # (+0.21, 0) ahead of (-2.5, 0.0) at yaw=0
        vctp_start_fail = VctpChecker(FineTerrainSurface(fine_grid, fine_z_start, grid, states))
        self.assertEqual(vctp_start_fail.check_pose(-2.5, 0.0, 0.0).status, "FAIL")
        r_sf, reason_sf, meta_sf = omap.replan_with_audit(
            np.array([-2.5, 0.0]), np.array([2.5, 0.0]), vctp=vctp_start_fail, start_yaw=0.0,
        )
        self.assertIsNone(r_sf)
        self.assertTrue(reason_sf.startswith("REPLAN_VCTP_REJECTED"))
        self.assertFalse(meta_sf["entry_transition_verified"])
        self.assertFalse(meta_sf["full_hard_verified"])

    def test_dynamic_refinement_five_stage_accounting_directed_gate_and_wait_timeout(self):
        from survey_refinement import select_dynamic_patches
        from vctp import FineTerrainSurface, VctpChecker

        # 12 m x 8 m grid: south corridor FREE (rows 2..6), north bypass UNKNOWN (rows 7..13).
        coarse = Grid.from_bounds([[0.0, 0.0], [12.0, 8.0]], 0.5)
        states = np.full(coarse.shape, UNKNOWN, dtype=np.int8)
        states[2:7, 2:22] = FREE
        states[7:14, 2:5] = FREE
        states[7:14, 19:22] = FREE
        gz = np.where(states == FREE, 0.0, np.nan)
        fine_grid = Grid.from_bounds([[0.0, 0.0], [12.0, 8.0]], 0.125)
        omap = OnboardObstacleMap(coarse, states, gz, None, rover_radius_m=0.40)

        # Stamp a barrier at x = 6.0 m across south corridor.
        barrier_pts = np.array([[6.0, y] for y in np.linspace(1.1, 3.4, 24)])
        for _ in range(3):
            omap.update(np.array([4.5, 2.25]), barrier_pts, np.empty((0, 2)))

        # Proximity weighting: nearest unknown pinch cells near x=4.5 must be preferred over distant ones.
        patches, _ = select_dynamic_patches(
            coarse, omap.coarse_effective_states, gz,
            start_xy=np.array([4.5, 2.25]), goal_xy=np.array([10.0, 2.25]),
            rover_radius_m=0.40, max_patches=1,
        )
        self.assertEqual(len(patches), 1)
        self.assertLess(math.dist(patches[0]["xy_m"], [4.5, 2.25]), 4.5)

        vctp0 = VctpChecker(FineTerrainSurface(fine_grid, np.zeros(fine_grid.shape), coarse, states))
        ctrl = RouteNavigationController(
            omap, np.array([[2.0, 2.25], [6.0, 2.25], [10.0, 2.25]]), np.array([10.0, 2.25]),
            dynamic_refinement_enabled=True, max_refinement_requests=2,
            vctp=vctp0, per_refinement_wait_cap_s=5.0,
        )
        # Trigger refinement request #1.
        ctrl.step(
            now=10.0, dt=0.1, pose_xyz=np.array([4.5, 2.25, 0.0]), rpy=(0.0, 0.0, 0.0),
            speed_mps=0.0, yaw_rate_rad_s=0.0,
            lidar_body_xy=np.empty((0, 2)), lidar_enu_xy=np.empty((0, 2)),
            rgbd_body_xy=np.empty((0, 2)), rgbd_enu_xy=np.empty((0, 2)),
        )
        self.assertEqual(ctrl.state, "WAITING_UAV_REFINEMENT")

        # Unlock north bypass (detour moves AWAY from goal first: north then east!).
        refined_states = states.copy()
        refined_states[7:14, 5:19] = FREE
        refined_gz = np.where(refined_states == FREE, 0.0, np.nan)
        vctp1 = VctpChecker(FineTerrainSurface(fine_grid, np.zeros(fine_grid.shape), coarse, refined_states))
        verified = ctrl.apply_uav_refinement(
            now=12.0, pose_xy=np.array([4.5, 2.25]), local_obstacles_enu=np.empty((0, 2)),
            new_prior_states=refined_states, new_ground_z_m=refined_gz,
            response_meta=dict(request_id=1, frames_captured=12, flight_duration_s=10.0, patches=patches),
            new_vctp=vctp1,
        )
        self.assertTrue(verified)
        self.assertEqual(ctrl.route_verified_count, 1)
        # Before moving, pinch_cleared MUST still be 0 (not conflated with ROUTE_VERIFIED!).
        self.assertEqual(ctrl.pinch_cleared_count, 0)
        self.assertFalse(ctrl.refinement_history[-1]["pinch_cleared"])
        self.assertIsNotNone(ctrl.active_pinch_gate)

        # Simulate rover driving along the verified north bypass past the directed downstream gate.
        gate = ctrl.active_pinch_gate
        t_sim = 13.0
        for pt in ctrl.route_xy[1:]:
            t_sim += 0.5
            ctrl.step(
                now=t_sim, dt=0.1, pose_xyz=np.array([pt[0], pt[1], 0.0]), rpy=(0.0, 0.0, 0.0),
                speed_mps=0.3, yaw_rate_rad_s=0.0,
                lidar_body_xy=np.empty((0, 2)), lidar_enu_xy=np.empty((0, 2)),
                rgbd_body_xy=np.empty((0, 2)), rgbd_enu_xy=np.empty((0, 2)),
            )
            if ctrl.pinch_cleared_count == 1:
                break
        self.assertEqual(ctrl.pinch_cleared_count, 1)
        self.assertTrue(ctrl.refinement_history[-1]["pinch_cleared"])
        self.assertEqual(ctrl.refinement_history[-1]["outcome"], "PINCH_CLEARED")
        ev_types = [e["type"] for e in ctrl.report.events]
        self.assertIn("UAV_REFINEMENT_MAP_MERGED", ev_types)
        self.assertIn("UAV_REFINEMENT_ROUTE_VERIFIED", ev_types)
        self.assertIn("UAV_REFINEMENT_PINCH_CLEARED", ev_types)
        self.assertNotIn("UAV_REFINEMENT_UNLOCKED", ev_types)

        # Wait timeout test: if UAV never replies past per_refinement_wait_cap_s -> STOPPING_SAFE.
        omap_to = OnboardObstacleMap(coarse, states, gz, None, rover_radius_m=0.40)
        for _ in range(3):
            omap_to.update(np.array([4.5, 2.25]), barrier_pts, np.empty((0, 2)))
        ctrl_to = RouteNavigationController(
            omap_to, np.array([[2.0, 2.25], [6.0, 2.25], [10.0, 2.25]]), np.array([10.0, 2.25]),
            dynamic_refinement_enabled=True, per_refinement_wait_cap_s=2.0,
        )
        ctrl_to.step(10.0, 0.1, np.array([4.5, 2.25, 0.0]), (0.0, 0.0, 0.0), 0.0, 0.0,
                     np.empty((0, 2)), np.empty((0, 2)), np.empty((0, 2)), np.empty((0, 2)))
        self.assertEqual(ctrl_to.state, "WAITING_UAV_REFINEMENT")
        ctrl_to.step(12.5, 0.1, np.array([4.5, 2.25, 0.0]), (0.0, 0.0, 0.0), 0.0, 0.0,
                     np.empty((0, 2)), np.empty((0, 2)), np.empty((0, 2)), np.empty((0, 2)))
        self.assertEqual(ctrl_to.state, "STOPPING_SAFE")
        self.assertIn("WAIT_TIMEOUT", ctrl_to.pending_stop_reason)

    def test_pinch_gate_rejects_cross_then_retreat_and_stale_replan_waypoint_idx(self):
        # Synthetic directed gate at x=2.0, tangent=+x, required forward progress=0.8 m.
        coarse = Grid.from_bounds([[0.0, 0.0], [8.0, 4.0]], 0.5)
        states = np.full(coarse.shape, FREE, dtype=np.int8)
        omap = OnboardObstacleMap(coarse, states, np.zeros(coarse.shape), None, rover_radius_m=0.40)
        route = np.array([[0.5, 2.0], [1.25, 2.0], [2.0, 2.0], [2.8, 2.0], [3.6, 2.0]], dtype=float)
        ctrl = RouteNavigationController(omap, route, np.array([3.6, 2.0]), dynamic_refinement_enabled=True)
        ctrl.refinement_history.append(dict(request_id=1, pinch_cleared=False, outcome="ROUTE_VERIFIED"))
        ctrl.active_pinch_gate = ctrl._build_directed_pinch_gate(
            req_id=1, history_idx=0, pinch_xy=np.array([0.8, 2.0]), route_xy=route, pre_goal_dist_m=2.8,
        )
        # Override gate precisely to x=2.0, tangent=+x, required_sustained=0.8 m (Codex regression case).
        ctrl.active_pinch_gate["gate_xy"] = np.array([2.0, 2.0])
        ctrl.active_pinch_gate["gate_tangent"] = np.array([1.0, 0.0])
        ctrl.active_pinch_gate["gate_arc_m"] = 1.5
        ctrl.active_pinch_gate["required_sustained_m"] = 0.8

        # 1) Cross then retreat: x=[1.85, 2.05, 1.25, 0.88] -> MUST reset crossed_gate & NOT mark PINCH_CLEARED!
        t = 10.0
        for x_pos in (1.85, 2.05, 1.25, 0.88):
            t += 0.5
            ctrl._update_pinch_gate(t, np.array([x_pos, 2.0]), dist_to_goal=abs(3.6 - x_pos), arrived=False)
        self.assertEqual(ctrl.pinch_cleared_count, 0)
        self.assertFalse(ctrl.refinement_history[0]["pinch_cleared"])
        self.assertIsNotNone(ctrl.active_pinch_gate)
        self.assertFalse(ctrl.active_pinch_gate["crossed_gate"])
        self.assertEqual(ctrl.active_pinch_gate["sustained_m"], 0.0)

        # 2) Later replan advancing waypoint_idx while rover is still upstream (x=1.2) must NOT trigger crossing.
        ctrl.route_version += 1
        ctrl.waypoint_idx = 99
        ctrl._update_pinch_gate(t + 0.5, np.array([1.2, 2.0]), dist_to_goal=2.4, arrived=False)
        self.assertEqual(ctrl.pinch_cleared_count, 0)
        self.assertFalse(ctrl.active_pinch_gate["crossed_gate"])

        # 3) Arriving via an unrelated replanned route far away from the gate (y=4..5 while gate is at x=2,y=0)
        #    must NOT fabricate PINCH_CLEARED even when arrived=True (ARRIVED_SETTLED is independent).
        ctrl_alt = RouteNavigationController(omap, route, np.array([3.6, 4.5]), dynamic_refinement_enabled=True)
        ctrl_alt.refinement_history.append(dict(request_id=1, pinch_cleared=False, outcome="ROUTE_VERIFIED"))
        ctrl_alt.active_pinch_gate = ctrl_alt._build_directed_pinch_gate(
            req_id=1, history_idx=0, pinch_xy=np.array([0.8, 0.0]),
            route_xy=np.array([[0.5, 0.0], [2.0, 0.0], [3.6, 0.0]]), pre_goal_dist_m=3.5,
        )
        ctrl_alt.active_pinch_gate["gate_xy"] = np.array([2.0, 0.0])
        ctrl_alt.active_pinch_gate["gate_tangent"] = np.array([1.0, 0.0])
        ctrl_alt.active_pinch_gate["required_sustained_m"] = 0.8
        ctrl_alt.route_version += 1  # Switched to another route far from gate
        for idx_p, pos in enumerate(([0.8, 4.2], [1.8, 4.5], [2.2, 4.8], [3.0, 4.6], [3.6, 4.5])):
            is_last = idx_p == 4
            ctrl_alt._update_pinch_gate(20.0 + idx_p * 0.5, np.array(pos), dist_to_goal=0.0 if is_last else 1.5, arrived=is_last)
        self.assertEqual(ctrl_alt.pinch_cleared_count, 0)
        self.assertFalse(ctrl_alt.refinement_history[0]["pinch_cleared"])
        self.assertEqual(ctrl_alt.refinement_history[0]["outcome"], "ROUTE_VERIFIED")

        # 4) Genuine directed forward crossing and >= 0.8 m downstream progress MUST mark PINCH_CLEARED.
        for x_pos in (1.85, 2.05, 2.55, 2.90):
            t += 0.5
            ctrl._update_pinch_gate(t, np.array([x_pos, 2.0]), dist_to_goal=abs(3.6 - x_pos), arrived=False)
        self.assertEqual(ctrl.pinch_cleared_count, 1)
        self.assertTrue(ctrl.refinement_history[0]["pinch_cleared"])
        self.assertEqual(ctrl.refinement_history[0]["outcome"], "PINCH_CLEARED")
        self.assertIsNone(ctrl.active_pinch_gate)


if __name__ == "__main__":
    unittest.main()
