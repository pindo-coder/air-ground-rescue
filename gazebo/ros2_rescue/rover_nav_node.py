#!/usr/bin/env python3
"""ROS 2 Jazzy rover global planner, 10 Hz closed-loop tracker, neural/rule local policy, and rescue node.

Consumes ONLY onboard rover sensors (`/rover/gps`, `/rover/imu`, `/rover/joint_states`,
`/rover/lidar/points` or `/rover/lidar`, `/rover/rgb`, `/rover/depth`) and UAV sensor-derived
artifacts (`uav_map.npz`, `aerial_victims.json`). Zero access to simulator ground truth.
"""

import argparse
from collections import deque
import json
import math
from pathlib import Path
import sys
import threading

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for rel in ("controllers/uav_mapper", "controllers/uav_map_rover", "controllers/search_agent", "gazebo/ros2_rescue"):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from grid_route import direct_line_cells, plan, plan_dual
from igha_star import plan_igha_star
from policy_features import encode_rgbd
from rescue_mission import (
    VICTIM_NO_RUNOVER_RADIUS_M,
    can_turn_in_place_safely,
    confirm_victim_onboard,
    evaluate_delivery_distance_margin,
    parse_confirm_sweep_angles_deg,
    plan_closer_delivery_reapproach,
    plan_local_observation_approach,
    plan_next_victim,
    select_victim_approach_point,
)
from route_tracker import (
    OnboardObstacleMap,
    RouteNavigationController,
    RoverPoseEstimator,
    extract_lidar_obstacles,
    extract_pointcloud_obstacles,
    extract_rgbd_obstacles,
    wrap_angle,
)
from sensor_adapters import (
    NavSatToEnu,
    extract_wheel_positions_rad,
    quat_xyzw_to_rpy,
    ros_depth_to_meters,
    ros_image_to_bgr,
    ros_laserscan_to_layers,
    ros_pointcloud2_to_xyz,
    rpy_to_quat_xyzw,
    static_tf_specs,
)
from survey_map import load_prior
from vctp import FineTerrainSurface, VctpChecker


def _nearest_sample(history, target_s, tolerance_s):
    """Find nearest timestamped tuple `(stamp_s, ...)` within `tolerance_s` (mirrors uav_mapper_node)."""
    sample = min(history, key=lambda item: abs(item[0] - target_s), default=None)
    if sample is not None and abs(sample[0] - target_s) <= tolerance_s:
        return sample
    return None


def pair_synced_rgbd_and_pose(rgb_history, depth_history, pose_history,
                              max_sync_skew_s=0.15, max_pose_skew_s=0.15,
                              min_rgb_stamp_s=None, min_depth_stamp_s=None):
    """Pair newest unused synchronized RGB+Depth frames and look up pose at RGB capture time."""
    if not rgb_history or not depth_history:
        return None
    avail_depth = [
        item for item in depth_history
        if min_depth_stamp_s is None or item[0] > float(min_depth_stamp_s) + 1e-4
    ]
    if not avail_depth:
        return None
    for rgb_stamp, bgr in reversed(rgb_history):
        if min_rgb_stamp_s is not None and rgb_stamp <= float(min_rgb_stamp_s) + 1e-4:
            continue
        depth_match = _nearest_sample(avail_depth, rgb_stamp, max_sync_skew_s)
        if depth_match is None:
            continue
        depth_stamp, depth = depth_match
        pose_match = _nearest_sample(pose_history, rgb_stamp, max_pose_skew_s)
        if pose_match is None:
            continue
        _, pose_xyz, pose_rpy = pose_match
        return bgr, float(rgb_stamp), depth, float(depth_stamp), pose_xyz, pose_rpy
    return None


def _consistent_hit_cluster(hits, max_dist_m=0.55):
    """Return `(max_consistent_count, best_res)` among onboard detections within `max_dist_m`."""
    if not hits:
        return 0, None
    best_cluster = []
    best_score = -1.0
    for anchor_xy, _ in hits:
        cluster = [
            res for xy, res in hits
            if float(np.linalg.norm(xy - anchor_xy)) <= float(max_dist_m)
        ]
        top_score = max(float(r.get("rover_score") or 0.0) for r in cluster)
        if len(cluster) > len(best_cluster) or (len(cluster) == len(best_cluster) and top_score > best_score):
            best_cluster = cluster
            best_score = top_score
    best_res = max(best_cluster, key=lambda r: float(r.get("rover_score") or 0.0))
    return len(best_cluster), best_res


def _write_json_atomic(path, payload):
    def serialize(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=serialize), encoding="utf-8")
    tmp.replace(path)


def plan_goal_route(grid, states, layers, start_xy, goal_xy, radius, terrain_aware,
                    vctp=None, planner_mode="igha_vctp", start_yaw=0.0):
    """Plan dual-route, 2D A*, and optionally VCTP+IGHA* (mirrors Webots uav_map_rover.route_result)."""
    result = dict(
        status="NO_ROUTE",
        goal_xy_m=list(map(float, goal_xy)),
        straight_line=direct_line_cells(grid, states, start_xy, goal_xy),
    )
    goal_cell = grid.cell(goal_xy)
    if grid.contains(goal_cell):
        result["goal_state"] = int(states[goal_cell])

    def measure(path):
        slope = np.asarray([layers["slope_deg"][grid.cell(xy)] for xy in path])
        known = slope[np.isfinite(slope)]
        return dict(
            length_m=float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
            mean_slope_deg=float(known.mean()) if known.size else None,
            max_slope_deg=float(known.max()) if known.size else None,
            slope_supported_waypoints=int(known.size),
        )

    cost = layers["planning_cost"] if terrain_aware else None
    dual = plan_dual(grid, states, start_xy, goal_xy, radius, cost)
    result["dual_route"] = {
        k: dual[k]
        for k in (
            "conservative_status", "conservative_length_m",
            "optimistic_status", "optimistic_length_m",
            "optimistic_waypoint_count", "unconfirmed_clearance_waypoints",
            "direct_unknown_waypoints", "corridor_unknown_cell_count",
            "changes_reachability", "potential_saving_m",
        )
    }

    try:
        route = plan(grid, states, start_xy, goal_xy, radius, cost)
        metrics = measure(route)
        result.update(
            status="PLANNED",
            planner="astar",
            route_xy_m=route.tolist(),
            route_length_m=metrics["length_m"],
            terrain=metrics,
        )
        if terrain_aware:
            baseline = plan(grid, states, start_xy, goal_xy, radius)
            result["distance_only"] = measure(baseline)
            result["distance_only_route_xy_m"] = baseline.tolist()
        if vctp is not None:
            result["astar_vctp_audit"] = vctp.audit_route(route)
    except ValueError as err:
        result["reason"] = str(err)

    if planner_mode == "igha_vctp" and vctp is not None:
        igha = plan_igha_star(grid, states, vctp, start_xy, goal_xy, radius, start_yaw=start_yaw)
        result["igha_vctp"] = {
            k: igha[k] for k in ("status", "reason", "route_length_m", "vctp", "stats") if k in igha
        }
        if igha["status"] == "PLANNED":
            result.update(
                status="PLANNED",
                planner="igha_vctp",
                astar_route_xy_m=result.get("route_xy_m"),
                astar_length_m=result.get("route_length_m"),
                route_xy_m=igha["route_xy_m"],
                route_xyyaw_m=igha["route_xyyaw_m"],
                motions=igha["motions"],
                route_length_m=igha["route_length_m"],
                vctp_audit=igha["vctp"],
            )
            result.pop("reason", None)
        else:
            result.update(status="NO_ROUTE", planner="igha_vctp", reason=igha.get("reason", "VCTP_NO_ROUTE"))
            result.pop("route_xy_m", None)
            result.pop("route_length_m", None)
    return result


class RoverMissionCore:
    """Simulator-agnostic rover navigation & rescue state machine for ROS 2 Jazzy."""

    def __init__(self, run_dir, mode="navigation", goal_id=None, planner_mode="igha_vctp",
                 local_policy="rule", local_checkpoint=None, local_record=False,
                 local_expert_mix=0.0, local_seed=17, detector_mode="yolo",
                 max_victims=3, timeout_s=240.0, gps_noise_m=0.04,
                 spherical_origin=None, depth_fov_rad=math.pi / 2.0):
        self.folder = Path(run_dir)
        self.rover_dir = self.folder / "rover"
        self.rover_dir.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.goal_id = goal_id
        self.planner_mode = planner_mode
        self.local_policy = local_policy
        self.local_checkpoint = local_checkpoint
        self.local_record = bool(local_record)
        self.local_expert_mix = float(local_expert_mix)
        self.local_seed = int(local_seed)
        self.detector_mode = detector_mode
        self.max_victims = int(max_victims)
        self.timeout_s = float(timeout_s)
        self.depth_fov = float(depth_fov_rad)
        self.delivery_position_margin_m = max(0.10, 2.5 * float(gps_noise_m))

        origin = spherical_origin or {}
        self.navsat = NavSatToEnu(
            lat0_deg=float(origin.get("latitude_deg", 0.0)),
            lon0_deg=float(origin.get("longitude_deg", 0.0)),
            alt0_m=float(origin.get("elevation_m", 0.0)),
            noise_std_m=float(gps_noise_m),
            noise_correlation=0.2,
            seed=local_seed,
        )

        self.settings = json.loads((self.folder / "map_config.json").read_text(encoding="utf-8"))
        map_file = self.folder / "uav_map.npz"
        self.grid, self.states = load_prior(map_file)
        with np.load(map_file, allow_pickle=False) as data:
            self.layers = {
                name: data[name]
                for name in ("ground_z_m", "slope_deg", "planning_cost", "surface_z_m")
                if name in data
            }
        self.fine_surface = FineTerrainSurface.from_uav_map(map_file)
        self.vctp = VctpChecker(self.fine_surface)
        self.terrain_aware = "max_slope_deg" in self.settings
        self.planning_cost = self.layers.get("planning_cost") if self.terrain_aware else None
        self.rover_radius = float(self.settings["rover_radius_m"])

        self.experiment = None
        if self.local_policy != "rule" or self.local_record:
            from local_policy import LocalPolicyExperiment

            self.experiment = LocalPolicyExperiment(
                self.local_policy,
                checkpoint=self.local_checkpoint,
                record_to=(self.rover_dir / "imitation") if self.local_record else None,
                expert_mix=self.local_expert_mix,
                seed=self.local_seed,
            )

        self.onboard_detector = None
        self.score_min = 0.35
        if self.mode == "rescue":
            from perception import PersonDetector

            common = json.loads((ROOT / "config/search/common.json").read_text(encoding="utf-8"))
            self.score_min = float(common["detection_score_min"][self.detector_mode])
            self.onboard_detector = PersonDetector(
                self.detector_mode, ROOT, max_depth=8.0, field_of_view=self.depth_fov, view="ground"
            )

        self.estimator = None
        self.onboard_map = None
        self.controller = None
        self.before_replan = None
        self.initialized = False
        self.finished = False
        self.drive_start_s = None
        self.deadline_s = None
        self.selected_route = None
        self.telemetry_file = None

        # Rescue mission state
        self.remaining_victims = []
        self.known_victims_xy = {}
        self.retried_approach_vids = set()
        self.confirm_reapproach_counts = {}
        self.reapproached_delivery_vids = set()
        self.deferred_victims = {}
        self.excluded_approaches_by_vid = {}
        self.current_leg = None
        self.completed_legs = []
        self.rescue_events = []
        self.confirm_phase = None  # None | "turn" | "settle"
        self.confirm_sweep_offsets_deg = [0.0] + parse_confirm_sweep_angles_deg(max_sweeps=2)
        self.confirm_sweep_idx = 0
        self.confirm_turn_elapsed_s = 0.0
        self.confirm_turn_blocked = False
        self.confirm_settle_s = 0.0
        self.confirm_settle_elapsed_s = 0.0
        self.confirm_frames = 0
        self.confirm_hits = []
        self.confirm_hit_count = 0
        self.confirm_min_hits = 2
        self.confirm_interframe_max_dist_m = 0.55
        self.confirm_last_rgb_stamp = None
        self.confirm_last_depth_stamp = None
        self.confirm_last_reject = None
        self.confirm_best = None
        self.depart_align_wp = None
        self.depart_align_elapsed_s = 0.0
        self.tick = 0

    def initialize(self, now_s, init_gps_enu, init_rpy):
        if self.initialized:
            return
        self.initialized = True
        self.drive_start_s = float(now_s)
        self.deadline_s = self.drive_start_s + self.timeout_s
        start_xyz = np.asarray(init_gps_enu, dtype=float)
        start_yaw = float(init_rpy[2])
        self.estimator = RoverPoseEstimator(start_xyz, start_yaw)
        self.onboard_map = OnboardObstacleMap(
            grid=self.grid,
            prior_states=self.states,
            ground_z_m=self.layers["ground_z_m"],
            planning_cost=self.planning_cost,
            rover_radius_m=self.rover_radius,
        )
        self.telemetry_file = (self.rover_dir / "telemetry.jsonl").open("w", encoding="utf-8")

        if self.mode == "rescue":
            self._init_rescue(start_xyz, start_yaw)
        else:
            self._init_navigation(start_xyz, start_yaw)

    def _init_navigation(self, start_xyz, start_yaw):
        goals = self.settings.get("route_goals")
        if goals is None:
            goals = [{"id": "local", "xy_enu_m": self.settings["waypoint_xy_enu_m"]}]
        routes = []
        for g in goals:
            r = plan_goal_route(
                self.grid, self.states, self.layers, start_xyz[:2], g["xy_enu_m"],
                self.rover_radius, self.terrain_aware, vctp=self.vctp,
                planner_mode=self.planner_mode, start_yaw=start_yaw,
            )
            r["id"] = g["id"]
            r["label"] = g.get("label", g["id"])
            routes.append(r)

        selected = (
            next((r for r in routes if r["id"] == self.goal_id), routes[0])
            if self.goal_id else routes[0]
        )
        self.selected_route = selected
        _write_json_atomic(
            self.folder / "route.json",
            dict(
                planner=self.planner_mode,
                start_xy_m=start_xyz[:2].tolist(),
                start_yaw_rad=round(start_yaw, 4),
                selected_goal_id=selected["id"],
                routes=routes,
            ),
        )
        if selected["status"] != "PLANNED":
            self._finish_navigation("STOPPED_SAFE", f"INITIAL_ROUTE_UNAVAILABLE: {selected.get('reason', 'NO_ROUTE')}", self.drive_start_s)
            return

        self.controller = RouteNavigationController(
            onboard_map=self.onboard_map,
            initial_route_xy=selected["route_xy_m"],
            goal_xy=selected["goal_xy_m"],
            local_planner=self.experiment,
            before_replan=self.before_replan,
        )
        print(
            f"[ROS2 Rover] Planned goal '{selected['id']}' ({selected['route_length_m']:.2f} m, "
            f"planner={selected.get('planner')}, local={self.local_policy}).",
            flush=True,
        )

    def _init_rescue(self, start_xyz, start_yaw):
        victims_path = self.folder / "aerial_victims.json"
        if not victims_path.is_file():
            self._finish_rescue("FAILED", "MISSING_AERIAL_VICTIMS_JSON", self.drive_start_s)
            return
        doc = json.loads(victims_path.read_text(encoding="utf-8"))
        self.remaining_victims = list(doc.get("candidates", []))
        self.known_victims_xy = {v["id"]: list(v["mean_enu_m"]) for v in self.remaining_victims}
        if not self.remaining_victims:
            self._finish_rescue("STOPPED_SAFE", "NO_AERIAL_VICTIM_CANDIDATES", self.drive_start_s)
            return
        self._start_next_rescue_leg(start_xyz[:2], start_yaw, self.drive_start_s)

    def _start_next_rescue_leg(self, rover_xy, rover_yaw, now_s):
        # A successful delivery changes the departure side of a blocked approach.
        for vid, (victim, completed_at_abort) in list(self.deferred_victims.items()):
            if len(self.completed_legs) > completed_at_abort:
                self.remaining_victims.append(victim)
                self.deferred_victims[vid] = (victim, self.max_victims)
                self.retried_approach_vids.discard(vid)
                self.confirm_reapproach_counts.pop(vid, None)
        if len(self.completed_legs) >= self.max_victims or not self.remaining_victims:
            status = ("MISSION_SUCCESS" if len(self.completed_legs) >= self.max_victims
                      else "MISSION_PARTIAL" if self.completed_legs else "STOPPED_SAFE")
            self._finish_rescue(status, "ALL_ASSIGNED_VICTIMS_PROCESSED", now_s)
            return

        chosen, all_plans = plan_next_victim(
            self.grid, self.states, self.planning_cost, rover_xy, rover_yaw,
            self.remaining_victims, self.rover_radius, vctp=self.vctp,
            planner_mode=self.planner_mode,
            exclude_victims_xy=list(self.known_victims_xy.values()),
            extra_fine_blocked=self.onboard_map.fine_onboard_blocked,
            excluded_approaches_by_vid=self.excluded_approaches_by_vid,
            surface_z_m=self.layers.get("surface_z_m"),
            allow_reverse=False,
        )
        if chosen is None:
            status = "MISSION_PARTIAL" if self.completed_legs else "STOPPED_SAFE"
            self._finish_rescue(status, "NO_REACHABLE_REMAINING_VICTIM", now_s)
            return

        cand = chosen["victim_candidate"]
        self.remaining_victims = [v for v in self.remaining_victims if v["id"] != cand["id"]]
        self._activate_rescue_leg(chosen, all_plans, rover_xy, rover_yaw)

    def _defer_active_victim(self):
        cand = self.current_leg["victim_candidate"]
        vid = cand["id"]
        if vid not in self.deferred_victims:
            self.deferred_victims[vid] = (cand, len(self.completed_legs))
            self.excluded_approaches_by_vid.setdefault(vid, []).append(
                list(self.current_leg["approach_xy_m"])
            )

    def _activate_rescue_leg(self, chosen, all_plans, rover_xy, rover_yaw):
        cand = chosen["victim_candidate"]
        self.current_leg = chosen
        self.confirm_phase = None
        self.confirm_sweep_idx = 0
        self.confirm_turn_elapsed_s = 0.0
        self.confirm_turn_blocked = False
        self.confirm_settle_s = 0.0
        self.confirm_settle_elapsed_s = 0.0
        self.confirm_frames = 0
        self.confirm_hits = []
        self.confirm_hit_count = 0
        self.confirm_last_rgb_stamp = None
        self.confirm_last_depth_stamp = None
        self.confirm_last_reject = None
        self.confirm_best = None
        self.depart_align_wp = None
        self.depart_align_elapsed_s = 0.0
        sunken = bool(chosen.get("sunken_target"))
        route_pts = np.asarray(chosen["route_xy_m"], dtype=float)
        if len(route_pts) >= 2:
            depart_wp = next(
                (pt for pt in route_pts[1:] if float(np.linalg.norm(pt - rover_xy)) >= (0.30 if sunken else 0.55)),
                route_pts[-1],
            )
            depart_yaw = math.atan2(depart_wp[1] - rover_xy[1], depart_wp[0] - rover_xy[0])
            if abs(wrap_angle(depart_yaw - rover_yaw)) > 0.26:
                dep_safe, _ = can_turn_in_place_safely(
                    rover_xy, rover_yaw, depart_yaw,
                    onboard_map=self.onboard_map,
                    victim_zones_xy=list(self.known_victims_xy.values()),
                    vctp=self.vctp,
                )
                if dep_safe:
                    self.depart_align_wp = np.asarray(depart_wp, dtype=float)
                    self.depart_align_anchor_xy = np.asarray(rover_xy[:2], dtype=float).copy()
        # Keep live LiDAR/RGB-D obstacle avoidance 100% ACTIVE on all OTHER victims
        # (do NOT pass extra_victim_ignore_xy) so the rover never brushes past another lying victim.
        is_delivery_reapproach = chosen.get("delivery_confirmation") is not None
        leg_goal_tol = 0.11 if is_delivery_reapproach else (0.20 if sunken else 0.28)
        if self.experiment is not None:
            self.experiment.expert.goal_tolerance_m = leg_goal_tol
        self.controller = RouteNavigationController(
            onboard_map=self.onboard_map,
            initial_route_xy=chosen["route_xy_m"],
            goal_xy=chosen["approach_xy_m"],
            local_planner=self.experiment,
            settle_time_s=0.4,
            goal_tolerance_m=leg_goal_tol,
            lookahead_m=0.32 if sunken else 0.80,
            victim_ignore_xy=cand["mean_enu_m"],
            victim_ignore_radius_m=0.62,
            vctp=self.vctp,
            extra_victim_ignore_xy=None,
            before_replan=self.before_replan,
        )
        _write_json_atomic(
            self.folder / "route.json",
            dict(
                mode="rescue",
                planner=chosen.get("planner", self.planner_mode),
                active_victim_id=cand["id"],
                goal_xy_m=chosen["approach_xy_m"],
                victim_xy_m=chosen["victim_xy_m"],
                route_xy_m=chosen["route_xy_m"],
                route_length_m=chosen["route_length_m"],
                all_plans=[{k: v for k, v in p.items() if k != "route_xy_m"} for p in all_plans],
            ),
        )
        print(
            f"[ROS2 Rover] Rescue leg -> victim #{cand['id']} at {cand['mean_enu_m']} "
            f"(approach={chosen['approach_xy_m']}, len={chosen['route_length_m']:.2f} m).",
            flush=True,
        )

    def step(self, now_s, dt, gps_enu, rpy, wheel_rad, lidar_xyz=None, lidar_scan=None,
             bgr=None, depth=None, rgb_stamp_s=None, depth_stamp_s=None,
             rgb_pose_xyz=None, rgb_rpy=None):
        """Run one 10 Hz perception + control tick; returns (v_cmd, w_cmd, finished)."""
        if self.finished:
            return 0.0, 0.0, True
        if not self.initialized:
            self.initialize(now_s, gps_enu, rpy)
            if self.finished:
                return 0.0, 0.0, True

        self.tick += 1
        pose_xyz, yaw = self.estimator.update(
            gps_enu, rpy, wheel_rad, dt, self.grid, self.layers["ground_z_m"]
        )
        rpy_est = (float(rpy[0]), float(rpy[1]), float(yaw))

        if lidar_xyz is not None and len(lidar_xyz) > 0:
            lidar_body, lidar_enu = extract_pointcloud_obstacles(
                lidar_xyz, pose_xyz, rpy_est, self.grid, self.layers["ground_z_m"],
                z_bias=self.estimator.z_bias_m,
            )
        elif lidar_scan is not None:
            layers_r, elevs, az_order = lidar_scan
            lidar_body, lidar_enu = extract_lidar_obstacles(
                layers_r, pose_xyz, rpy_est, self.grid, self.layers["ground_z_m"],
                z_bias=self.estimator.z_bias_m, elevations=elevs, azimuth_order=az_order,
            )
        else:
            lidar_body = np.empty((0, 2), dtype=float)
            lidar_enu = np.empty((0, 2), dtype=float)

        if depth is not None:
            rgbd_body, rgbd_enu, drop_count = extract_rgbd_obstacles(
                depth, pose_xyz, rpy_est, self.grid, self.layers["ground_z_m"],
                z_bias=self.estimator.z_bias_m, fov=self.depth_fov,
            )
        else:
            rgbd_body = np.empty((0, 2), dtype=float)
            rgbd_enu = np.empty((0, 2), dtype=float)
            drop_count = 0

        if now_s >= self.deadline_s:
            if self.mode == "rescue":
                status = "MISSION_PARTIAL" if self.completed_legs else "TIMEOUT"
                self._finish_rescue(status, "RESCUE_TIMEOUT", now_s)
            else:
                self._finish_navigation("TIMEOUT", "NAVIGATION_TIMEOUT", now_s)
            return 0.0, 0.0, True

        live_obs_parts = [arr for arr in (lidar_enu, rgbd_enu) if arr is not None and len(arr) > 0]
        live_obs_enu = np.vstack(live_obs_parts) if live_obs_parts else np.empty((0, 2), dtype=float)

        # Rescue confirmation & supply delivery phase once arrived at victim standoff.
        if self.mode == "rescue" and self.confirm_phase is not None:
            return self._step_rescue_confirm(
                now_s, dt, pose_xyz, rpy_est, bgr, depth,
                live_obs_enu=live_obs_enu,
                rgb_stamp_s=rgb_stamp_s, depth_stamp_s=depth_stamp_s,
                rgb_pose_xyz=rgb_pose_xyz, rgb_rpy=rgb_rpy,
            )

        # Safe in-place departure heading alignment (mirrors Webots DEPART_ALIGN) with live obstacle sweep check.
        if self.mode == "rescue" and self.depart_align_wp is not None:
            self.depart_align_elapsed_s += dt
            depart_yaw = math.atan2(
                self.depart_align_wp[1] - pose_xyz[1],
                self.depart_align_wp[0] - pose_xyz[0],
            )
            err_dep = wrap_angle(depart_yaw - yaw)
            if abs(err_dep) <= 0.15 or self.depart_align_elapsed_s >= 4.0:
                self.depart_align_wp = None
                return 0.0, 0.0, False
            dep_safe, _ = can_turn_in_place_safely(
                pose_xyz[:2], yaw, depart_yaw,
                onboard_map=self.onboard_map,
                obstacles_enu=live_obs_enu,
                victim_zones_xy=list(self.known_victims_xy.values()),
                vctp=self.vctp,
            )
            if not dep_safe:
                self.depart_align_wp = None
                return 0.0, 0.0, False
            v_hold = 0.0
            dep_anchor = getattr(self, "depart_align_anchor_xy", None)
            if dep_anchor is not None:
                dxy = np.asarray(pose_xyz[:2], dtype=float) - dep_anchor
                dx_body = float(dxy[0] * math.cos(yaw) + dxy[1] * math.sin(yaw))
                if abs(dx_body) > 0.025:
                    v_hold = float(np.clip(-1.1 * dx_body, -0.14, 0.14))
            return v_hold, float(np.clip(1.6 * err_dep, -0.75, 0.75)), False

        rgbd_frame = None
        if self.experiment is not None and bgr is not None and depth is not None:
            rgbd_frame = encode_rgbd(bgr, depth, encoding="bgr8")

        v_cmd, w_cmd, info = self.controller.step(
            now=now_s,
            dt=dt,
            pose_xyz=pose_xyz,
            rpy=rpy_est,
            speed_mps=self.estimator.speed_mps,
            yaw_rate_rad_s=self.estimator.yaw_rate_rad_s,
            lidar_body_xy=lidar_body,
            lidar_enu_xy=lidar_enu,
            rgbd_body_xy=rgbd_body,
            rgbd_enu_xy=rgbd_enu,
            drop_count=drop_count,
            rgbd_frame=rgbd_frame,
        )
        if self.experiment is not None:
            self.experiment.observe_executed(v_cmd, w_cmd, now_s)

        if self.telemetry_file is not None:
            self.telemetry_file.write(json.dumps(dict(
                time_s=round(float(now_s), 3),
                pose_xy=[round(float(pose_xyz[0]), 4), round(float(pose_xyz[1]), 4)],
                pose_z=round(float(pose_xyz[2]), 4),
                yaw_rad=round(float(yaw), 4),
                speed_mps=round(float(self.estimator.speed_mps), 4),
                v_cmd=round(float(v_cmd), 4),
                w_cmd=round(float(w_cmd), 4),
                state=self.controller.state,
                status=self.controller.report.status,
                lidar_obs=int(len(lidar_body)),
                rgbd_obs=int(len(rgbd_body)),
            )) + "\n")

        # An observation route needs its audited camera view. A stop earlier
        # on that route goes through the normal safe retry instead.
        if self.mode == "rescue" and self.current_leg is not None:
            victim_xy = np.asarray(self.current_leg["victim_xy_m"], dtype=float)
            dist_victim = float(np.linalg.norm(pose_xyz[:2] - victim_xy))
            if self.controller.report.status == "ARRIVED" or (
                self.current_leg.get("planner") != "astar_aligned_approach"
                and dist_victim <= 1.55
                and self.controller.report.status in ("STOPPED_SAFE", "BLOCKED")
            ):
                # Always orient toward the victim (when VCTP-safe) before settling and dropping
                # supplies — even after a short DELIVERY_REAPPROACH carrying a recent confirmation —
                # so the supply crate lands toward the victim rather than ahead in the exit corridor.
                self.confirm_phase = "turn"
                self.confirm_sweep_idx = 0
                self.confirm_turn_elapsed_s = 0.0
                self.confirm_turn_blocked = False
                self.confirm_turn_anchor_xy = np.asarray(pose_xyz[:2], dtype=float).copy()
                self.confirm_settle_s = 0.0
                self.confirm_settle_elapsed_s = 0.0
                self.confirm_hits = []
                self.confirm_hit_count = 0
                self.confirm_last_rgb_stamp = None
                self.confirm_last_depth_stamp = None
                self.confirm_last_reject = None
                self.confirm_best = None
                return 0.0, 0.0, False
            if self.controller.report.status in ("STOPPED_SAFE", "FAILED"):
                cand = self.current_leg["victim_candidate"]
                vid = cand["id"]
                if self.current_leg.get("delivery_confirmation") is not None:
                    self.reapproached_delivery_vids.discard(vid)
                if dist_victim <= 3.5 and vid not in self.retried_approach_vids:
                    self.retried_approach_vids.add(vid)
                    self.excluded_approaches_by_vid.setdefault(vid, []).append(
                        list(self.current_leg["approach_xy_m"])
                    )
                    retry_plan = select_victim_approach_point(
                        self.grid, self.states, self.planning_cost, pose_xyz[:2], cand["mean_enu_m"],
                        self.rover_radius, vctp=self.vctp, planner_mode=self.planner_mode,
                        start_yaw=yaw,
                        exclude_victims_xy=list(self.known_victims_xy.values()),
                        extra_fine_blocked=self.onboard_map.fine_onboard_blocked,
                        excluded_approaches=self.excluded_approaches_by_vid[vid],
                        surface_z_m=self.layers.get("surface_z_m"),
                        allow_reverse=False,
                    )
                    if retry_plan["status"] == "PLANNED":
                        retry_plan["victim_candidate"] = cand
                        retry_plan["priority_tier"] = self.current_leg.get("priority_tier", 0)
                        self.rescue_events.append(dict(
                            time_s=round(float(now_s), 3),
                            type="APPROACH_RESELECTED",
                            victim_id=vid,
                            prev_approach_xy_m=list(self.current_leg["approach_xy_m"]),
                            new_approach_xy_m=list(retry_plan["approach_xy_m"]),
                            reason=self.controller.report.reason,
                            rover_xy_m=[round(float(pose_xyz[0]), 4), round(float(pose_xyz[1]), 4)],
                        ))
                        self._activate_rescue_leg(retry_plan, [retry_plan], pose_xyz[:2], yaw)
                        return 0.0, 0.0, False
                self.rescue_events.append(dict(
                    time_s=round(float(now_s), 3),
                    type="LEG_ABORTED",
                    victim_id=vid,
                    reason=self.controller.report.reason,
                    rover_xy_m=[round(float(pose_xyz[0]), 4), round(float(pose_xyz[1]), 4)],
                    rover_yaw_rad=round(float(yaw), 4),
                    replan_count=int(self.controller.report.replan_count),
                    controller_events=list(self.controller.report.events[-20:]),
                ))
                try:
                    np.savez_compressed(
                        self.rover_dir / f"abort_snapshot_v{vid:02d}.npz",
                        time_s=np.float64(now_s),
                        rover_xy_m=np.asarray(pose_xyz[:2], dtype=np.float64),
                        rover_yaw_rad=np.float64(yaw),
                        fine_onboard_blocked=self.onboard_map.fine_onboard_blocked.astype(np.uint8),
                    )
                except Exception:
                    pass
                self._defer_active_victim()
                self._start_next_rescue_leg(pose_xyz[:2], yaw, now_s)
                return 0.0, 0.0, self.finished
        else:
            if self.controller.report.status in ("ARRIVED", "STOPPED_SAFE", "FAILED"):
                self._finish_navigation(
                    self.controller.report.status, self.controller.report.reason, now_s
                )
                return 0.0, 0.0, True

        return float(v_cmd), float(w_cmd), False

    def _step_rescue_confirm(self, now_s, dt, pose_xyz, rpy_est, bgr, depth, live_obs_enu=None,
                             rgb_stamp_s=None, depth_stamp_s=None, rgb_pose_xyz=None, rgb_rpy=None):
        cand = self.current_leg["victim_candidate"]
        victim_xy = np.asarray(cand["mean_enu_m"], dtype=float)
        sweep_offsets = getattr(self, "confirm_sweep_offsets_deg", [0.0, 22.0, -22.0])
        sweep_idx = min(int(getattr(self, "confirm_sweep_idx", 0)), len(sweep_offsets) - 1)
        offset_rad = math.radians(float(sweep_offsets[sweep_idx]))
        desired_yaw = wrap_angle(
            math.atan2(victim_xy[1] - pose_xyz[1], victim_xy[0] - pose_xyz[0]) + offset_rad
        )
        yaw_err = wrap_angle(desired_yaw - rpy_est[2])

        if self.confirm_phase == "turn":
            self.confirm_turn_elapsed_s += dt
            turn_safe = True
            if abs(yaw_err) > 0.14 and self.confirm_turn_elapsed_s < 5.0:
                turn_safe, turn_reason = can_turn_in_place_safely(
                    pose_xyz[:2], rpy_est[2], desired_yaw,
                    onboard_map=self.onboard_map,
                    obstacles_enu=live_obs_enu,
                    victim_zones_xy=list(self.known_victims_xy.values()),
                    vctp=self.vctp,
                )
            if not turn_safe:
                self.rescue_events.append(dict(
                    time_s=round(float(now_s), 3), type="CONFIRM_TURN_REJECTED", victim_id=cand["id"],
                    reason=turn_reason, yaw_offset_deg=float(sweep_offsets[sweep_idx]),
                    rover_xy_m=[round(float(x), 4) for x in pose_xyz[:2]],
                ))
                if sweep_idx > 0:
                    # Skip unsafe auxiliary sweep offset without risking collision; try remaining offsets.
                    if sweep_idx + 1 < len(sweep_offsets):
                        self.confirm_sweep_idx = sweep_idx + 1
                        self.confirm_turn_elapsed_s = 0.0
                        return 0.0, 0.0, False
                    self.confirm_phase = "settle"
                    self.confirm_settle_s = 2.2
                    self.confirm_settle_elapsed_s = 2.2
                else:
                    self.confirm_turn_blocked = True
            if abs(yaw_err) <= 0.14 or self.confirm_turn_elapsed_s >= 5.0 or not turn_safe:
                self.confirm_phase = "settle"
                self.confirm_settle_s = 0.0
                self.confirm_settle_elapsed_s = 0.0
                self.confirm_hits = []
                self.confirm_hit_count = 0
                if sweep_idx == 0:
                    self.confirm_last_rgb_stamp = None
                    self.confirm_last_depth_stamp = None
                self.confirm_last_reject = None
                self.confirm_best = None
                return 0.0, 0.0, False
            anchor_xy = getattr(self, "confirm_turn_anchor_xy", None)
            v_hold = 0.0
            if anchor_xy is not None:
                dxy = np.asarray(pose_xyz[:2], dtype=float) - anchor_xy
                dx_body = float(dxy[0] * math.cos(rpy_est[2]) + dxy[1] * math.sin(rpy_est[2]))
                if abs(dx_body) > 0.025:
                    v_hold = float(np.clip(-1.1 * dx_body, -0.14, 0.14))
            w_turn = float(np.clip(1.8 * yaw_err, -0.75, 0.75))
            return v_hold, w_turn, False

        # Require continuous stationary settle for 2.2 s (capped at 5.0 s wall-time) AND
        # spatially consistent corroboration across >= 2 distinct synchronized RGB-D pairs.
        self.confirm_settle_elapsed_s += dt
        if abs(self.estimator.speed_mps) < 0.05 and abs(self.estimator.yaw_rate_rad_s) < 0.12:
            self.confirm_settle_s += dt
        else:
            self.confirm_settle_s = 0.0
            self.confirm_hits = []
            self.confirm_hit_count = 0
            self.confirm_best = None
            self.confirm_last_rgb_stamp = None
            self.confirm_last_depth_stamp = None

        if (
            self.confirm_settle_s >= 0.40
            and bgr is not None and depth is not None and self.onboard_detector is not None
            and rgb_stamp_s is not None and depth_stamp_s is not None
        ):
            rgb_is_new = (
                rgb_stamp_s is None
                or self.confirm_last_rgb_stamp is None
                or float(rgb_stamp_s) > float(self.confirm_last_rgb_stamp) + 1e-4
            )
            depth_is_new = (
                depth_stamp_s is None
                or self.confirm_last_depth_stamp is None
                or float(depth_stamp_s) > float(self.confirm_last_depth_stamp) + 1e-4
            )
            if rgb_is_new and depth_is_new:
                frame_age_s = max(0.0, float(now_s) - float(rgb_stamp_s)) if rgb_stamp_s is not None else 0.0
                skew_s = (
                    abs(float(rgb_stamp_s) - float(depth_stamp_s))
                    if (rgb_stamp_s is not None and depth_stamp_s is not None) else 0.0
                )
                # Do NOT consume rgb_stamp_s if matching depth has not arrived yet (skew > 0.25 s):
                # allow the next tick to form a valid synced pair once depth arrives.
                if skew_s > 0.25:
                    self.confirm_last_reject = "RGBD_TIMESTAMP_SKEW"
                elif frame_age_s > 0.30:
                    self.confirm_last_reject = "STALE_FRAME"
                elif rgb_pose_xyz is None or rgb_rpy is None:
                    self.confirm_last_reject = "CAPTURE_POSE_UNAVAILABLE"
                else:
                    img_pose = np.asarray(rgb_pose_xyz, dtype=float)
                    img_rpy = rgb_rpy
                    res = confirm_victim_onboard(
                        self.onboard_detector, bgr, depth, img_pose[:2], img_rpy[2],
                        img_rpy[0], img_rpy[1], self.score_min,
                        cand["mean_enu_m"], cand["covariance_enu"],
                        frame_age_s=frame_age_s,
                        stationary_s=self.confirm_settle_s,
                        min_stationary_s=0.40,
                        radius_95_m=cand.get("radius_95_m"),
                        camera_fov_rad=self.depth_fov,
                        rgb_depth_skew_s=skew_s,
                    )
                    self.confirm_frames += 1
                    if rgb_stamp_s is not None:
                        self.confirm_last_rgb_stamp = float(rgb_stamp_s)
                    if depth_stamp_s is not None:
                        self.confirm_last_depth_stamp = float(depth_stamp_s)
                    if res.get("confirmed"):
                        det_xy = np.asarray(
                            res.get("rover_mean_enu_m", res["fused_xy_m"])[:2], dtype=float
                        )
                        self.confirm_hits.append((det_xy, res))
                        best_count, best_res = _consistent_hit_cluster(
                            self.confirm_hits, max_dist_m=self.confirm_interframe_max_dist_m
                        )
                        self.confirm_hit_count = int(best_count)
                        if best_res is not None and (
                            self.confirm_best is None
                            or best_res is not self.confirm_best
                        ):
                            self.confirm_best = best_res
                            cv2.imwrite(
                                str(self.rover_dir / f"victim_{cand['id']:02d}_confirm.jpg"),
                                bgr,
                                [int(cv2.IMWRITE_JPEG_QUALITY), 90],
                            )
                    else:
                        self.confirm_last_reject = res.get("reject_reason")

        settled_ok = self.confirm_settle_s >= 2.2
        aux_empty_ready = (sweep_idx > 0 and len(self.confirm_hits) == 0 and self.confirm_settle_s >= 1.2)
        if not settled_ok and not aux_empty_ready and self.confirm_settle_elapsed_s < 5.0:
            return 0.0, 0.0, False

        fused = self.confirm_best or dict(
            confirmed=False,
            fused_xy_m=cand["mean_enu_m"],
            fused_cov_enu=cand["covariance_enu"],
            rover_detections=0,
        )
        corroborated = self.confirm_hit_count >= self.confirm_min_hits
        cross_view = bool(fused.get("confirmed")) and settled_ok and corroborated
        recent = self.current_leg.get("delivery_confirmation")
        if (
            not cross_view and settled_ok and recent is not None
            and self.controller.report.status == "ARRIVED"
            and 0.0 <= float(now_s) - recent["time_s"] <= 45.0
            and self.confirm_hit_count < self.confirm_min_hits
        ):
            fused = recent["fused"]
            self.confirm_hit_count = recent["hits"]
            cross_view = True
        delivery_margin = None
        delivery_allowed = False
        if cross_view:
            delivery_margin = evaluate_delivery_distance_margin(
                pose_xyz[:2], cand["mean_enu_m"], fused,
                aerial_cov_enu=cand.get("covariance_enu"),
                hard_limit_margin_m=self.delivery_position_margin_m,
            )
            delivery_allowed = delivery_margin["within_hard_limit"]
            if (
                not delivery_allowed and settled_ok and recent is not None
                and self.controller.report.status == "ARRIVED"
                and 0.0 <= float(now_s) - recent["time_s"] <= 45.0
            ):
                recent_margin = evaluate_delivery_distance_margin(
                    pose_xyz[:2], cand["mean_enu_m"], recent["fused"],
                    aerial_cov_enu=cand.get("covariance_enu"),
                    hard_limit_margin_m=self.delivery_position_margin_m,
                )
                if recent_margin["within_hard_limit"]:
                    fused = recent["fused"]
                    self.confirm_hit_count = max(self.confirm_hit_count, int(recent["hits"]))
                    delivery_margin = recent_margin
                    delivery_allowed = True
            vid = cand["id"]
            if not delivery_allowed and vid not in self.reapproached_delivery_vids:
                strong_confirmation = (
                    (fused.get("rover_score") or 0.0) >= 0.50
                    and fused.get("association_dist_m", math.inf) <= 0.45
                )
                closer = plan_closer_delivery_reapproach(
                    self.onboard_map, pose_xyz[:2], rpy_est[2], cand["mean_enu_m"],
                    fused["fused_xy_m"], vctp=self.vctp,
                    exclude_victims_xy=list(self.known_victims_xy.values()),
                    max_standoff_m=delivery_margin["hard_limit_m"] - 0.15,
                )
                if closer is None and strong_confirmation:
                    closer = plan_local_observation_approach(
                        self.onboard_map, pose_xyz[:2], rpy_est[2], cand["mean_enu_m"],
                        self.vctp, [pose_xyz[:2]], self.layers.get("surface_z_m"), live_obs_enu,
                        min_standoff_m=1.12,
                        max_standoff_m=delivery_margin["hard_limit_m"] - 0.10,
                        confirmed_victim_xy=fused["fused_xy_m"],
                    )
                if closer is not None:
                    self.reapproached_delivery_vids.add(vid)
                    closer_plan = {
                        **self.current_leg, **closer,
                        "planner": closer.get("replan_status", closer.get("planner")),
                        "approach_xy_m": closer["route_xy_m"][-1],
                        "route_length_m": float(np.linalg.norm(
                            np.diff(closer["route_xy_m"], axis=0), axis=1,
                        ).sum()),
                    }
                    if strong_confirmation:
                        closer_plan["delivery_confirmation"] = dict(
                            time_s=float(now_s), fused=fused, hits=self.confirm_hit_count,
                        )
                    self.rescue_events.append(dict(
                        type="DELIVERY_REAPPROACH", victim_id=vid,
                        time_s=round(float(now_s), 3), delivery_margin=delivery_margin,
                        new_approach_xy_m=closer_plan["approach_xy_m"],
                    ))
                    self._activate_rescue_leg(closer_plan, [closer_plan], pose_xyz[:2], rpy_est[2])
                    return 0.0, 0.0, False

        view_rejections = {
            "NO_DETECTION", "LOW_CONF", "SPARSE_DEPTH_REJECT", "DEPTH_MAD_REJECT",
            "TARGET_OUT_OF_CAMERA_FOV", "ASSOC_DIST_EXCEEDED", "BEARING_OR_DEPTH_MISMATCH",
        }
        range_needs_new_view = cross_view and not delivery_allowed and self.current_leg.get("sunken_target")
        if (
            (settled_ok or aux_empty_ready)
            and (range_needs_new_view or (
                not cross_view and (self.confirm_turn_blocked or self.confirm_last_reject in view_rejections)
            ))
        ):
            if not range_needs_new_view and not self.confirm_turn_blocked and sweep_idx + 1 < len(sweep_offsets):
                self.confirm_sweep_idx = sweep_idx + 1
                self.confirm_phase = "turn"
                self.confirm_turn_elapsed_s = 0.0
                self.confirm_turn_anchor_xy = np.asarray(pose_xyz[:2], dtype=float).copy()
                return 0.0, 0.0, False
            vid = cand["id"]
            count = self.confirm_reapproach_counts.get(vid, 0)
            sunken = self.current_leg.get("sunken_target", False)
            if count < (2 if sunken else 1) and (
                self.deadline_s is None or float(now_s) < float(self.deadline_s) - 25.0
            ):
                excl = self.excluded_approaches_by_vid.setdefault(vid, [])
                excl.append(list(self.current_leg["approach_xy_m"]))
                excl.append([float(pose_xyz[0]), float(pose_xyz[1])])
                for view_try in range(count, 2 if sunken else 1):
                    self.confirm_reapproach_counts[vid] = view_try + 1
                    # When already confirmed but too far to drop (`range_needs_new_view`),
                    # strictly search closer within the hard delivery ceiling instead of backing out.
                    if range_needs_new_view and delivery_margin is not None:
                        ring = {
                            "min_standoff_m": 1.12,
                            "max_standoff_m": float(delivery_margin["hard_limit_m"]) - 0.10,
                        }
                    else:
                        # A low target can be visible from beyond the bank lip while
                        # a nearer position remains available for the eventual drop.
                        ring = {"min_standoff_m": 1.72, "max_standoff_m": 2.25} if view_try else {}
                    alt_plan = select_victim_approach_point(
                        self.grid, self.states, self.planning_cost, pose_xyz[:2], cand["mean_enu_m"],
                        self.rover_radius, vctp=self.vctp, planner_mode=self.planner_mode,
                        start_yaw=rpy_est[2],
                        exclude_victims_xy=list(self.known_victims_xy.values()),
                        extra_fine_blocked=self.onboard_map.fine_onboard_blocked,
                        excluded_approaches=excl,
                        surface_z_m=self.layers.get("surface_z_m"),
                        allow_reverse=False, **ring,
                    )
                    if alt_plan["status"] == "PLANNED":
                        break
                    local_plan = plan_local_observation_approach(
                        self.onboard_map, pose_xyz[:2], rpy_est[2], cand["mean_enu_m"], self.vctp,
                        excl, self.layers.get("surface_z_m"), live_obs_enu, **ring,
                    )
                    if local_plan is not None:
                        alt_plan = {**local_plan, "sunken_target": sunken}
                        break
                    self.rescue_events.append(dict(
                        type="CONFIRM_REAPPROACH_UNAVAILABLE", victim_id=vid,
                        time_s=round(float(now_s), 3), reason=alt_plan.get("reason"),
                        rover_xy_m=[round(float(x), 4) for x in pose_xyz[:2]],
                    ))
                if alt_plan["status"] == "PLANNED":
                    alt_plan["victim_candidate"] = cand
                    alt_plan["priority_tier"] = self.current_leg.get("priority_tier", 0)
                    reason = "DELIVERY_DISTANCE_EXCEEDED" if range_needs_new_view else self.confirm_last_reject
                    self.rescue_events.append(dict(
                        time_s=round(float(now_s), 3),
                        type="CONFIRM_REAPPROACH_ALTERNATE_VIEW",
                        victim_id=vid,
                        prev_approach_xy_m=list(self.current_leg["approach_xy_m"]),
                        new_approach_xy_m=list(alt_plan["approach_xy_m"]),
                        reason=reason,
                        rover_xy_m=[round(float(pose_xyz[0]), 4), round(float(pose_xyz[1]), 4)],
                    ))
                    print(
                        f"[ROS2 Rover] Victim #{vid} view rejected ({reason}) -> "
                        f"re-approaching alternate view {alt_plan['approach_xy_m']}.",
                        flush=True,
                    )
                    self._activate_rescue_leg(alt_plan, [alt_plan], pose_xyz[:2], rpy_est[2])
                    return 0.0, 0.0, False
        if cross_view:
            confirm_token = f"confirm_v{cand['id']}_{round(float(now_s), 2)}"
            report_evt = dict(
                time_s=round(float(now_s), 3),
                type="report",
                victim_id=cand["id"],
                confirm_token=confirm_token,
                onboard_confirmed=True,
                xy_enu_m=fused["fused_xy_m"],
                cross_view=True,
                aerial_score=cand.get("mean_score"),
                rover_score=fused.get("rover_score"),
                confirm_hits=int(self.confirm_hit_count),
                target_bearing_deg=fused.get("target_bearing_deg"),
                det_bearing_deg=fused.get("det_bearing_deg"),
                rover_pose_xy_m=[round(float(pose_xyz[0]), 4), round(float(pose_xyz[1]), 4)],
                settled_s=round(float(self.confirm_settle_s), 2),
                delivery_margin=delivery_margin,
            )
            self.rescue_events.append(report_evt)
        if delivery_allowed:
            delivery_evt = dict(
                time_s=round(float(now_s), 3),
                type="delivery",
                victim_id=cand["id"],
                confirm_token=confirm_token,
                onboard_confirmed=True,
                victim_xy_m=fused["fused_xy_m"],
                rover_xy_m=[round(float(pose_xyz[0]), 4), round(float(pose_xyz[1]), 4)],
                rover_yaw_rad=round(float(rpy_est[2]), 4),
                confirm_hits=int(self.confirm_hit_count),
                settled_s=round(float(self.confirm_settle_s), 2),
            )
            self.rescue_events.append(delivery_evt)
            self.completed_legs.append(dict(
                victim_id=cand["id"],
                status="DELIVERED",
                confirm_token=confirm_token,
                planner=self.current_leg.get("planner"),
                route_length_m=round(float(self.current_leg["route_length_m"]), 3),
                cross_view=True,
                confirm_hits=int(self.confirm_hit_count),
                fused_xy_m=fused["fused_xy_m"],
                settled_s=round(float(self.confirm_settle_s), 2),
            ))
            print(
                f"[ROS2 Rover] Victim #{cand['id']} confirmed & delivered! "
                f"fused={fused['fused_xy_m']} hits={self.confirm_hit_count} settled={self.confirm_settle_s:.2f}s",
                flush=True,
            )
        elif cross_view:
            self.rescue_events.append(dict(
                time_s=round(float(now_s), 3), type="DELIVERY_WITHHELD", victim_id=cand["id"],
                reason="DELIVERY_DISTANCE_EXCEEDED", delivery_margin=delivery_margin,
            ))
        else:
            if not (settled_ok or aux_empty_ready):
                skip_reason = "SETTLE_TIMEOUT_UNSTABLE"
            elif len(self.confirm_hits) >= self.confirm_min_hits and not corroborated:
                skip_reason = f"INCONSISTENT_ONBOARD_HITS({self.confirm_hit_count}/{self.confirm_min_hits})"
            elif bool(fused.get("confirmed")) and not corroborated:
                skip_reason = f"INSUFFICIENT_CORROBORATION({self.confirm_hit_count}/{self.confirm_min_hits})"
            elif self.confirm_last_reject:
                skip_reason = self.confirm_last_reject
            elif self.confirm_turn_blocked:
                skip_reason = "CONFIRM_TURN_BLOCKED"
            else:
                skip_reason = fused.get("reject_reason", "ONBOARD_UNCONFIRMED")
            unverified_evt = dict(
                time_s=round(float(now_s), 3),
                type="unverified_report",
                victim_id=cand["id"],
                confirm_token=None,
                onboard_confirmed=False,
                xy_enu_m=cand["mean_enu_m"],
                cross_view=False,
                aerial_score=cand.get("mean_score"),
                rover_score=None,
                confirm_hits=int(self.confirm_hit_count),
                skip_reason=skip_reason,
                rover_pose_xy_m=[round(float(pose_xyz[0]), 4), round(float(pose_xyz[1]), 4)],
                settled_s=round(float(self.confirm_settle_s), 2),
            )
            self.rescue_events.append(unverified_evt)
            if self.current_leg.get("sunken_target") and (
                self.confirm_turn_blocked or self.confirm_last_reject in view_rejections
            ):
                self._defer_active_victim()
            print(
                f"[ROS2 Rover] Victim #{cand['id']} aborted ({skip_reason}, "
                f"hits={self.confirm_hit_count}, settled={self.confirm_settle_s:.2f}s) -> skipped (cargo preserved).",
                flush=True,
            )
        self.known_victims_xy[cand["id"]] = list(fused["fused_xy_m"])
        no_runover_r = 0.85 if cross_view else VICTIM_NO_RUNOVER_RADIUS_M
        self.onboard_map.mark_no_runover_zone(
            fused["fused_xy_m"],
            radius_m=no_runover_r,
            keep_clear_xy=pose_xyz[:2],
            keep_clear_radius_m=0.50,
        )
        _write_json_atomic(self.rover_dir / "events.json", self.rescue_events)
        self._start_next_rescue_leg(pose_xyz[:2], rpy_est[2], now_s)
        return 0.0, 0.0, self.finished

    def _close_common(self, status_str):
        if self.telemetry_file is not None:
            self.telemetry_file.close()
            self.telemetry_file = None
        if self.experiment is not None:
            return self.experiment.close(status_str)
        return None

    def _finish_navigation(self, status, reason, now_s):
        if self.finished:
            return
        self.finished = True
        policy_stats = self._close_common(status)
        report = self.controller.report if self.controller is not None else None
        payload = dict(
            goal_id=self.selected_route["id"],
            goal_label=self.selected_route.get("label", self.selected_route["id"]),
            goal_xy_m=self.selected_route["goal_xy_m"],
            planner=self.selected_route.get("planner", self.planner_mode),
            local_policy=self.local_policy,
            status=status,
            reason=reason,
            drive_start_s=round(float(self.drive_start_s), 3),
            end_time_s=round(float(now_s), 3),
            replan_count=report.replan_count if report else 0,
            events=report.events if report else [],
        )
        if policy_stats is not None:
            payload["local_policy_stats"] = policy_stats
        _write_json_atomic(self.rover_dir / "nav_status.json", payload)
        _write_json_atomic(self.rover_dir / "events.json", payload["events"])
        print(f"[ROS2 Rover] Navigation finished: status={status} reason={reason}", flush=True)

    def _finish_rescue(self, status, reason, now_s):
        if self.finished:
            return
        self.finished = True
        policy_stats = self._close_common(status)
        payload = dict(
            mode="rescue",
            planner=self.planner_mode,
            local_policy=self.local_policy,
            detector=self.detector_mode,
            status=status,
            reason=reason,
            drive_start_s=round(float(self.drive_start_s), 3),
            end_time_s=round(float(now_s), 3),
            delivered_count=len(self.completed_legs),
            legs=self.completed_legs,
            events=self.rescue_events,
        )
        if policy_stats is not None:
            payload["local_policy_stats"] = policy_stats
        _write_json_atomic(self.rover_dir / "rescue_status.json", payload)
        _write_json_atomic(self.rover_dir / "nav_status.json", payload)
        _write_json_atomic(self.rover_dir / "events.json", self.rescue_events)
        print(
            f"[ROS2 Rover] Rescue finished: status={status} delivered={len(self.completed_legs)} reason={reason}",
            flush=True,
        )


def run_ros2_rover(args):
    import rclpy
    from geometry_msgs.msg import TransformStamped, Twist
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.parameter import Parameter as RosParam
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, Imu, JointState, LaserScan, NavSatFix, PointCloud2
    from tf2_ros import StaticTransformBroadcaster

    rclpy.init()

    class _RoverNode(Node):
        def __init__(self):
            super().__init__(
                "rover_nav_node",
                parameter_overrides=[RosParam("use_sim_time", RosParam.Type.BOOL, True)],
            )
            env_meta = {}
            if args.environment_json and Path(args.environment_json).is_file():
                env_meta = json.loads(Path(args.environment_json).read_text(encoding="utf-8"))
            self.core = RoverMissionCore(
                run_dir=args.run_dir,
                mode=args.mode,
                goal_id=args.goal,
                planner_mode=args.planner,
                local_policy=args.local_policy,
                local_checkpoint=args.local_checkpoint or None,
                local_record=args.local_record,
                local_expert_mix=args.local_expert_mix,
                local_seed=args.local_seed,
                detector_mode=args.detector,
                max_victims=args.max_victims,
                timeout_s=args.timeout_s,
                gps_noise_m=args.gps_noise_m,
                spherical_origin=env_meta.get("spherical_origin"),
            )
            self._publish_static_tfs()
            self.cmd_pub = self.create_publisher(Twist, "/rover/cmd_vel", 10)
            self.core.before_replan = lambda: self._send_twist(0.0, 0.0)
            self._lock = threading.Lock()
            self._gps_samples = []
            self._latest_gps = None
            self._latest_rpy = None
            self._latest_wheels = None
            self._latest_pc = None
            self._latest_scan = None
            self._latest_bgr = None
            self._latest_rgb_stamp = None
            self._latest_depth = None
            self._latest_depth_stamp = None
            self._rgb_history = deque(maxlen=40)
            self._depth_history = deque(maxlen=40)
            self._pose_history = deque(maxlen=80)
            self._last_tick_s = None
            self._fpv_dir = self.core.rover_dir / "fpv_frames"
            self._chase_dir = self.core.rover_dir / "chase_frames"
            self._fpv_idx = 0
            self._chase_idx = 0
            if args.record_cameras:
                self._fpv_dir.mkdir(exist_ok=True)
                self._chase_dir.mkdir(exist_ok=True)

            self.create_subscription(NavSatFix, "/rover/gps", self._on_gps, qos_profile_sensor_data)
            self.create_subscription(Imu, "/rover/imu", self._on_imu, qos_profile_sensor_data)
            self.create_subscription(JointState, "/rover/joint_states", self._on_joints, qos_profile_sensor_data)
            self.create_subscription(PointCloud2, "/rover/lidar/points", self._on_pc, qos_profile_sensor_data)
            self.create_subscription(LaserScan, "/rover/lidar", self._on_scan, qos_profile_sensor_data)
            self.create_subscription(Image, "/rover/rgb", self._on_rgb, qos_profile_sensor_data)
            self.create_subscription(Image, "/rover/depth", self._on_depth, qos_profile_sensor_data)
            if args.record_cameras:
                self.create_subscription(Image, "/rover/chase_cam", self._on_chase, qos_profile_sensor_data)
            self.create_timer(0.1, self._tick)

        def _publish_static_tfs(self):
            broadcaster = StaticTransformBroadcaster(self)
            now_msg = self.get_clock().now().to_msg()
            transforms = []
            for parent, child, xyz, rpy in static_tf_specs():
                t = TransformStamped()
                t.header.stamp = now_msg
                t.header.frame_id = parent
                t.child_frame_id = child
                t.transform.translation.x = float(xyz[0])
                t.transform.translation.y = float(xyz[1])
                t.transform.translation.z = float(xyz[2])
                qx, qy, qz, qw = rpy_to_quat_xyzw(*rpy)
                t.transform.rotation.x = qx
                t.transform.rotation.y = qy
                t.transform.rotation.z = qz
                t.transform.rotation.w = qw
                transforms.append(t)
            broadcaster.sendTransform(transforms)
            self._static_tf = broadcaster

        def _on_gps(self, msg):
            enu = self.core.navsat.convert(msg.latitude, msg.longitude, msg.altitude, apply_noise=True)
            stamp_s = self._msg_stamp_s(msg)
            with self._lock:
                self._latest_gps = enu
                if len(self._gps_samples) < 3:
                    self._gps_samples.append(enu)
                if self._latest_rpy is not None:
                    self._pose_history.append((stamp_s, np.asarray(enu, dtype=float).copy(), tuple(self._latest_rpy)))

        def _on_imu(self, msg):
            rpy = quat_xyzw_to_rpy(msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w)
            stamp_s = self._msg_stamp_s(msg)
            with self._lock:
                self._latest_rpy = rpy
                if self.core.estimator is not None:
                    self._pose_history.append((
                        stamp_s,
                        np.asarray(self.core.estimator.xyz, dtype=float).copy(),
                        (float(rpy[0]), float(rpy[1]), float(self.core.estimator.yaw)),
                    ))
                elif self._latest_gps is not None:
                    self._pose_history.append((stamp_s, np.asarray(self._latest_gps, dtype=float).copy(), tuple(rpy)))

        def _on_joints(self, msg):
            wheels = extract_wheel_positions_rad(msg.name, msg.position)
            if wheels is not None:
                with self._lock:
                    self._latest_wheels = wheels

        def _on_pc(self, msg):
            xyz = ros_pointcloud2_to_xyz(
                msg.data, msg.width, msg.height, msg.point_step, msg.row_step, msg.fields, msg.is_bigendian
            )
            with self._lock:
                self._latest_pc = xyz

        def _on_scan(self, msg):
            scan = ros_laserscan_to_layers(msg.ranges, msg.angle_min, msg.angle_max)
            with self._lock:
                self._latest_scan = scan

        def _msg_stamp_s(self, msg):
            stamp = msg.header.stamp
            val = float(stamp.sec) + float(stamp.nanosec) * 1e-9
            return val if val > 0.0 else self.get_clock().now().nanoseconds * 1e-9

        def _on_rgb(self, msg):
            bgr = ros_image_to_bgr(msg.data, msg.width, msg.height, msg.encoding, msg.step)
            stamp_s = self._msg_stamp_s(msg)
            with self._lock:
                self._latest_bgr = bgr
                self._latest_rgb_stamp = stamp_s
                self._rgb_history.append((stamp_s, bgr))
            if args.record_cameras and not self.core.finished and self._fpv_idx % 2 == 0:
                cv2.imwrite(
                    str(self._fpv_dir / f"{self._fpv_idx // 2:05d}.jpg"),
                    bgr,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 88],
                )
            self._fpv_idx += 1

        def _on_chase(self, msg):
            if self.core.finished:
                return
            bgr = ros_image_to_bgr(msg.data, msg.width, msg.height, msg.encoding, msg.step)
            cv2.imwrite(
                str(self._chase_dir / f"{self._chase_idx:05d}.jpg"),
                bgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), 88],
            )
            self._chase_idx += 1

        def _on_depth(self, msg):
            depth = ros_depth_to_meters(msg.data, msg.width, msg.height, msg.encoding, msg.step)
            stamp_s = self._msg_stamp_s(msg)
            with self._lock:
                self._latest_depth = depth
                self._latest_depth_stamp = stamp_s
                self._depth_history.append((stamp_s, depth))

        def _send_twist(self, v, w):
            msg = Twist()
            msg.linear.x = float(v)
            msg.angular.z = float(w)
            self.cmd_pub.publish(msg)

        def _tick(self):
            now_s = self.get_clock().now().nanoseconds * 1e-9
            if now_s <= 0.0:
                return
            with self._lock:
                gps = self._latest_gps
                gps_init = list(self._gps_samples)
                rpy = self._latest_rpy
                wheels = self._latest_wheels
                pc = self._latest_pc
                scan = self._latest_scan
                bgr = self._latest_bgr
                rgb_stamp = self._latest_rgb_stamp
                depth = self._latest_depth
                depth_stamp = self._latest_depth_stamp
                rgb_hist = list(self._rgb_history)
                depth_hist = list(self._depth_history)
                pose_hist = list(self._pose_history)

            rgb_pose, rgb_rpy = None, None
            paired = pair_synced_rgbd_and_pose(
                rgb_hist, depth_hist, pose_hist,
                max_sync_skew_s=0.20, max_pose_skew_s=0.15,
                min_rgb_stamp_s=self.core.confirm_last_rgb_stamp,
                min_depth_stamp_s=self.core.confirm_last_depth_stamp,
            )
            if paired is not None:
                bgr, rgb_stamp, depth, depth_stamp, rgb_pose, rgb_rpy = paired

            if gps is None or rpy is None or wheels is None:
                return
            if self.core.experiment is not None and (bgr is None or depth is None):
                return
            if not self.core.initialized:
                if len(gps_init) < 3:
                    return
                self.core.initialize(now_s, np.median(gps_init, axis=0), rpy)
                self._last_tick_s = now_s
                if self.core.finished:
                    self._send_twist(0.0, 0.0)
                    rclpy.shutdown()
                return

            dt = max(now_s - (self._last_tick_s or now_s), 0.02)
            self._last_tick_s = now_s
            v_cmd, w_cmd, done = self.core.step(
                now_s=now_s, dt=dt, gps_enu=gps, rpy=rpy, wheel_rad=wheels,
                lidar_xyz=pc, lidar_scan=scan, bgr=bgr, depth=depth,
                rgb_stamp_s=rgb_stamp, depth_stamp_s=depth_stamp,
                rgb_pose_xyz=rgb_pose, rgb_rpy=rgb_rpy,
            )
            self._send_twist(v_cmd, w_cmd)
            if done:
                self._send_twist(0.0, 0.0)
                rclpy.shutdown()

    node = _RoverNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node._send_twist(0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--mode", default="navigation", choices=("navigation", "rescue"))
    parser.add_argument("--goal", default=None)
    parser.add_argument("--planner", default="igha_vctp", choices=("astar", "igha_vctp"))
    parser.add_argument("--local-policy", default="rule", choices=("rule", "neural"))
    parser.add_argument("--local-checkpoint", default="")
    parser.add_argument("--local-record", action="store_true")
    parser.add_argument("--local-expert-mix", type=float, default=0.0)
    parser.add_argument("--local-seed", type=int, default=17)
    parser.add_argument("--detector", default="yolo", choices=("yolo", "surrogate_rgbd"))
    parser.add_argument("--max-victims", type=int, default=3)
    parser.add_argument("--timeout-s", type=float, default=240.0)
    parser.add_argument("--gps-noise-m", type=float, default=0.04)
    parser.add_argument("--environment-json", type=Path, default=None)
    parser.add_argument("--record-cameras", action="store_true")
    args = parser.parse_args()
    run_ros2_rover(args)


if __name__ == "__main__":
    main()
