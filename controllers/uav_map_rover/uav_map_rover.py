"""Read the aerial map, plan from GPS, and optionally drive closed-loop along the route."""
from collections import deque
from pathlib import Path
import json
import math
import os
import sys

import numpy as np
from controller import Robot

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "controllers/uav_mapper"))
from survey_map import load_prior
from survey_refinement import select_dynamic_patches
from grid_route import direct_line_cells, plan, plan_dual
from igha_star import plan_igha_star
from route_tracker import (
    OnboardObstacleMap,
    RouteNavigationController,
    RoverPoseEstimator,
    extract_lidar_obstacles,
    extract_rgbd_obstacles,
    wheel_velocities_rad_s,
    wrap_angle,
)
from rescue_mission import (
    VICTIM_NO_RUNOVER_RADIUS_M,
    can_turn_in_place_safely,
    configured_ideal_standoff_m,
    confirm_victim_onboard,
    evaluate_delivery_distance_margin,
    parse_confirm_sweep_angles_deg,
    plan_closer_delivery_reapproach,
    plan_next_victim,
    resolve_confirmation_outcome,
)
from vctp import FineTerrainSurface, VctpChecker


def route_result(grid, states, layers, start, goal, radius, terrain_aware,
                 vctp=None, planner_mode="astar", start_yaw=0.0):
    result = dict(status="NO_ROUTE", goal_xy_m=goal,
                  straight_line=direct_line_cells(grid, states, start, goal))
    goal_cell = grid.cell(goal)
    if grid.contains(goal_cell):
        result["goal_state"] = int(states[goal_cell])

    def measure(path):
        slope = np.asarray([layers["slope_deg"][grid.cell(xy)] for xy in path])
        known = slope[np.isfinite(slope)]
        return dict(length_m=float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
                    mean_slope_deg=float(known.mean()) if known.size else None,
                    max_slope_deg=float(known.max()) if known.size else None,
                    slope_supported_waypoints=int(known.size))

    cost = layers["planning_cost"] if terrain_aware else None
    dual = plan_dual(grid, states, start, goal, radius, cost)
    result["dual_route"] = {
        key: dual[key] for key in (
            "conservative_status", "conservative_length_m",
            "optimistic_status", "optimistic_length_m",
            "optimistic_waypoint_count", "unconfirmed_clearance_waypoints",
            "direct_unknown_waypoints", "corridor_unknown_cell_count",
            "changes_reachability", "potential_saving_m",
        )
    }

    try:
        route = plan(grid, states, start, goal, radius, cost)
        metrics = measure(route)
        result.update(status="PLANNED", planner="astar", route_xy_m=route.tolist(),
                      route_length_m=metrics["length_m"], terrain=metrics)
        if terrain_aware:
            baseline = plan(grid, states, start, goal, radius)
            result["distance_only"] = measure(baseline)
            result["distance_only_route_xy_m"] = baseline.tolist()
        if vctp is not None:
            result["astar_vctp_audit"] = vctp.audit_route(route)
    except ValueError as error:
        result["reason"] = str(error)

    if planner_mode == "igha_vctp" and vctp is not None:
        igha = plan_igha_star(grid, states, vctp, start, goal, radius, start_yaw=start_yaw)
        result["igha_vctp"] = {
            key: igha[key] for key in ("status", "reason", "route_length_m", "vctp", "stats")
            if key in igha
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


def _write_json_atomic(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def drive_route(robot, folder, settings, grid, states, layers, selected_route, vctp=None):
    """Execute closed-loop tracking of a planned route using onboard sensors only."""
    rover_dir = folder / "rover"
    rover_dir.mkdir(parents=True, exist_ok=True)
    motors = [robot.getDevice(name) for name in ("left_motor::front", "right_motor::front")]
    for motor in motors:
        motor.setPosition(float("inf"))
        motor.setVelocity(0.0)

    if selected_route["status"] != "PLANNED":
        reason = f"INITIAL_ROUTE_UNAVAILABLE: {selected_route.get('reason', 'NO_ROUTE')}"
        status = dict(
            goal_id=selected_route["id"],
            goal_label=selected_route.get("label", selected_route["id"]),
            goal_xy_m=selected_route["goal_xy_m"],
            status="STOPPED_SAFE",
            reason=reason,
            drive_start_s=robot.getTime(),
            end_time_s=robot.getTime(),
            replan_count=0,
            lidar_detection_frames=0,
            rgbd_detection_frames=0,
            drop_detection_frames=0,
            routes_history=[],
            events=[dict(time_s=round(robot.getTime(), 3), type="INITIAL_NO_ROUTE", reason=reason)],
        )
        _write_json_atomic(rover_dir / "nav_status.json", status)
        _write_json_atomic(rover_dir / "events.json", status["events"])
        print(f"[Map rover] {reason}", flush=True)
        return

    period_ms = 100
    dt = period_ms / 1000.0
    gps = robot.getDevice("deployment_gps")
    imu = robot.getDevice("attitude")
    encoders = [robot.getDevice(name) for name in ("left_encoder", "right_encoder")]
    lidar = robot.getDevice("lidar")
    depth_cam = robot.getDevice("depth")
    rgb_cam = robot.getDevice("rgb")
    chase_cam = robot.getDevice("rover_chase_cam")
    for device in (gps, imu, *encoders, lidar, depth_cam, rgb_cam):
        device.enable(period_ms)
    if chase_cam is not None:
        chase_cam.enable(200)

    # Allow 3 ticks for onboard sensors to deliver valid frames at 10 Hz.
    init_gps = []
    init_rpy = None
    for _ in range(5):
        if robot.step(period_ms) == -1:
            return
        g = np.asarray(gps.getValues(), dtype=float)
        r = np.asarray(imu.getRollPitchYaw(), dtype=float)
        if np.isfinite(g).all() and np.isfinite(r).all():
            init_gps.append(g)
            init_rpy = r
        if len(init_gps) >= 3:
            break
    if not init_gps or init_rpy is None:
        return

    start_xyz = np.median(init_gps, axis=0)
    estimator = RoverPoseEstimator(start_xyz, init_rpy[2])
    onboard_map = OnboardObstacleMap(
        grid=grid,
        prior_states=states,
        ground_z_m=layers["ground_z_m"],
        planning_cost=layers.get("planning_cost") if "max_slope_deg" in settings else None,
        rover_radius_m=settings["rover_radius_m"],
    )
    experiment = None
    policy = os.environ.get("UAV_LOCAL_POLICY", "rule")
    record = os.environ.get("UAV_LOCAL_RECORD", "0") == "1"
    if policy != "rule" or record:
        from local_policy import LocalPolicyExperiment
        from policy_features import encode_rgbd

        experiment = LocalPolicyExperiment(
            policy, checkpoint=os.environ.get("UAV_LOCAL_CHECKPOINT") or None,
            record_to=rover_dir / "imitation" if record else None,
            expert_mix=float(os.environ.get("UAV_LOCAL_EXPERT_MIX", "0")),
            seed=int(os.environ.get("UAV_LOCAL_SEED", "17")),
        )
    dynamic_refinement_enabled = os.environ.get("UAV_DYNAMIC_REFINEMENT") == "1"
    map_file = folder / "uav_map.npz"
    if vctp is None and map_file.is_file():
        vctp = VctpChecker(FineTerrainSurface.from_uav_map(map_file))
    per_wait_cap_s = float(os.environ.get("UAV_DYNAMIC_REFINEMENT_WAIT_CAP_S", "70"))
    total_flight_budget_s = float(os.environ.get("UAV_DYNAMIC_REFINEMENT_FLIGHT_BUDGET_S", "130"))
    controller = RouteNavigationController(
        onboard_map=onboard_map,
        initial_route_xy=selected_route["route_xy_m"],
        goal_xy=selected_route["goal_xy_m"],
        local_planner=experiment,
        dynamic_refinement_enabled=dynamic_refinement_enabled,
        max_refinement_requests=int(os.environ.get("UAV_DYNAMIC_REFINEMENT_MAX", "2")),
        min_detour_saving_m=float(os.environ.get("UAV_DYNAMIC_REFINEMENT_MIN_SAVING_M", "4.5")),
        vctp=vctp,
        per_refinement_wait_cap_s=per_wait_cap_s,
        total_refinement_budget_s=total_flight_budget_s,
    )
    req_file = folder / "dynamic_refinement_request.json"
    resp_file = folder / "dynamic_refinement_response.json"
    handled_response_id = 0

    drive_start_s = robot.getTime()
    nav_budget_s = float(os.environ.get("UAV_NAV_TIMEOUT_S", "240"))
    nav_deadline_s = drive_start_s + nav_budget_s
    rover_active_drive_s = 0.0
    uav_refinement_wait_s = 0.0
    depth_h, depth_w = depth_cam.getHeight(), depth_cam.getWidth()
    depth_fov = depth_cam.getFov()
    num_layers = lidar.getNumberOfLayers()
    last_replan_seen = 0
    saved_stop_image = False
    tick = 0

    print(
        f"[Map rover] Driving goal '{selected_route['id']}' ({selected_route['route_length_m']:.2f} m) "
        f"using LiDAR + RGB-D + UAV prior.",
        flush=True,
    )

    with (rover_dir / "telemetry.jsonl").open("w", encoding="utf-8") as telemetry:
        try:
            while robot.step(period_ms) != -1:
                now = robot.getTime()
                tick += 1
                g = np.asarray(gps.getValues(), dtype=float)
                rpy = np.asarray(imu.getRollPitchYaw(), dtype=float)
                wheels = np.asarray([enc.getValue() for enc in encoders], dtype=float)
                pose_xyz, yaw = estimator.update(g, rpy, wheels, dt, grid, layers["ground_z_m"])

                layer_ranges = [lidar.getLayerRangeImage(layer) for layer in range(num_layers)]
                lidar_body, lidar_enu = extract_lidar_obstacles(
                    layer_ranges, pose_xyz, (rpy[0], rpy[1], yaw),
                    grid, layers["ground_z_m"], z_bias=estimator.z_bias_m,
                )

                depth_img = np.asarray(depth_cam.getRangeImage(), dtype=np.float32).reshape(depth_h, depth_w)
                rgbd_body, rgbd_enu, drop_count = extract_rgbd_obstacles(
                    depth_img, pose_xyz, (rpy[0], rpy[1], yaw),
                    grid, layers["ground_z_m"], z_bias=estimator.z_bias_m, fov=depth_fov,
                )

                v_cmd, w_cmd, info = controller.step(
                    now=now,
                    dt=dt,
                    pose_xyz=pose_xyz,
                    rpy=(rpy[0], rpy[1], yaw),
                    speed_mps=estimator.speed_mps,
                    yaw_rate_rad_s=estimator.yaw_rate_rad_s,
                    lidar_body_xy=lidar_body,
                    lidar_enu_xy=lidar_enu,
                    rgbd_body_xy=rgbd_body,
                    rgbd_enu_xy=rgbd_enu,
                    drop_count=drop_count,
                    rgbd_frame=encode_rgbd(rgb_cam.getImage(), depth_img) if experiment else None,
                )
                left_rad, right_rad = wheel_velocities_rad_s(v_cmd, w_cmd)
                motors[0].setVelocity(left_rad)
                motors[1].setVelocity(right_rad)
                if experiment:
                    experiment.observe_executed(v_cmd, w_cmd, now)

                # Publish onboard estimate to Supervisor for truth-vs-estimate audit only.
                robot.setCustomData(json.dumps(dict(
                    nav_active=True,
                    goal_id=selected_route["id"],
                    pose_est_xy=[round(float(pose_xyz[0]), 4), round(float(pose_xyz[1]), 4)],
                    yaw_est_rad=round(float(yaw), 4),
                    state=controller.state,
                    status=controller.report.status,
                    reason=controller.report.reason,
                    replan_count=controller.report.replan_count,
                )))

                if controller.state == "WAITING_UAV_REFINEMENT":
                    # Pause rover drive budget 1:1 during UAV refinement wait (bounded by per_wait_cap_s).
                    nav_deadline_s += dt
                    uav_refinement_wait_s += dt
                else:
                    rover_active_drive_s += dt

                if controller.pending_refinement_request is not None:
                    req_doc = controller.pending_refinement_request
                    controller.pending_refinement_request = None
                    _write_json_atomic(req_file, req_doc)
                    rgb_cam.saveImage(str(rover_dir / f"uav_refinement_req_{req_doc['request_id']:02d}.jpg"), 90)
                    print(
                        f"[Map rover] Blocked -> requested live UAV refinement #{req_doc['request_id']} "
                        f"at t={now:.1f}s ({len(req_doc['patches'])} patch(es), trigger={req_doc['trigger_reason']}).",
                        flush=True,
                    )

                if controller.state == "WAITING_UAV_REFINEMENT" and resp_file.is_file():
                    try:
                        resp_doc = json.loads(resp_file.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        resp_doc = None
                    if resp_doc and int(resp_doc.get("request_id", 0)) == controller.active_refinement_id and int(resp_doc["request_id"]) > handled_response_id:
                        handled_response_id = int(resp_doc["request_id"])
                        with np.load(map_file, allow_pickle=False) as refined_data:
                            new_states = refined_data["states"].copy()
                            new_gz = refined_data["ground_z_m"].copy()
                            new_cost = (refined_data["planning_cost"].copy()
                                        if "planning_cost" in refined_data and "max_slope_deg" in settings else None)
                        layers["ground_z_m"] = new_gz
                        if new_cost is not None:
                            layers["planning_cost"] = new_cost
                        vctp = VctpChecker(FineTerrainSurface.from_uav_map(map_file))
                        obs_enu_now = (
                            np.vstack((lidar_enu, rgbd_enu)) if (len(lidar_enu) and len(rgbd_enu))
                            else (lidar_enu if len(lidar_enu) else rgbd_enu)
                        )
                        unlocked = controller.apply_uav_refinement(
                            now, pose_xyz[:2], obs_enu_now, new_states, new_gz, new_cost,
                            response_meta=resp_doc, new_vctp=vctp,
                        )
                        rgb_cam.saveImage(str(rover_dir / f"after_uav_refinement_{handled_response_id:02d}.jpg"), 90)
                        print(
                            f"[Map rover] Applied UAV refinement #{handled_response_id} at t={now:.1f}s: "
                            f"newly_freed={resp_doc.get('newly_freed_cells', 0)}, route_verified={unlocked}, "
                            f"state={controller.state}.",
                            flush=True,
                        )

                if controller.report.replan_count > last_replan_seen:
                    last_replan_seen = controller.report.replan_count
                    rgb_cam.saveImage(str(rover_dir / f"replan_{last_replan_seen:02d}.jpg"), 90)
                    print(f"[Map rover] Replan #{last_replan_seen} at t={now:.1f}s "
                          f"xy=({pose_xyz[0]:.2f}, {pose_xyz[1]:.2f})", flush=True)

                if controller.state == "STOPPING_SAFE" and not saved_stop_image:
                    saved_stop_image = True
                    rgb_cam.saveImage(str(rover_dir / "stop_view.jpg"), 90)
                    print(f"[Map rover] Safe stop triggered at t={now:.1f}s: "
                          f"{controller.pending_stop_reason}", flush=True)

                if tick % 2 == 0 or controller.report.status != "RUNNING":
                    telemetry.write(json.dumps(dict(
                        time_s=round(now, 3),
                        pose_est_xyz=[round(float(x), 4) for x in pose_xyz],
                        rpy_rad=[round(float(x), 4) for x in rpy],
                        speed_est_mps=round(float(estimator.speed_mps), 4),
                        cmd_vw=[round(float(v_cmd), 4), round(float(w_cmd), 4)],
                        **{k: v for k, v in info.items() if k != "lookahead_xy"},
                    )) + "\n")
                    telemetry.flush()

                if controller.report.status in ("ARRIVED", "STOPPED_SAFE"):
                    rgb_cam.saveImage(str(rover_dir / f"final_{controller.report.status.lower()}.jpg"), 90)
                    break

                if now >= nav_deadline_s:
                    controller.report.status = "TIMEOUT"
                    controller.report.reason = (
                        f"NAV_TIMEOUT: exceeded {nav_budget_s:.0f} s budget "
                        f"(dist_to_goal={info['dist_to_goal_m']:.2f} m)"
                    )
                    rgb_cam.saveImage(str(rover_dir / "final_timeout.jpg"), 90)
                    break
        finally:
            for motor in motors:
                motor.setVelocity(0.0)

    status_payload = dict(
        goal_id=selected_route["id"],
        goal_label=selected_route.get("label", selected_route["id"]),
        goal_xy_m=selected_route["goal_xy_m"],
        status=controller.report.status,
        reason=controller.report.reason or None,
        drive_start_s=round(float(drive_start_s), 3),
        end_time_s=round(float(robot.getTime()), 3),
        rover_active_drive_s=round(float(rover_active_drive_s), 3),
        uav_refinement_wait_s=round(float(uav_refinement_wait_s), 3),
        total_sim_duration_s=round(float(robot.getTime() - drive_start_s), 3),
        clearing_mode=onboard_map.clearing_mode,
        final_pose_est_xy=[round(float(estimator.xyz[0]), 4), round(float(estimator.xyz[1]), 4)],
        replan_count=controller.report.replan_count,
        lidar_detection_frames=controller.report.lidar_detection_frames,
        rgbd_detection_frames=controller.report.rgbd_detection_frames,
        drop_detection_frames=controller.report.drop_detection_frames,
        onboard_blocked_cells=[
            dict(row=int(r), col=int(c), xy_m=grid.center((int(r), int(c))).tolist(),
                 source="+".join(sorted(onboard_map.coarse_sources.get((int(r), int(c)), set()))))
            for r, c in map(tuple, np.argwhere(onboard_map.onboard_blocked))
        ],
        routes_history=controller.route_history,
        dynamic_refinement=(dict(
            enabled=dynamic_refinement_enabled,
            requests=controller.refinement_requests_sent,
            route_verified_count=controller.route_verified_count,
            pinch_cleared_count=controller.pinch_cleared_count,
            unlocked_count=controller.pinch_cleared_count,
            total_newly_freed_cells=sum(int(r.get("newly_freed_cells", 0)) for r in controller.refinement_history),
            total_uav_frames=sum(int(r.get("frames_captured", 0)) for r in controller.refinement_history),
            total_uav_flight_s=round(sum(float(r.get("flight_duration_s", 0.0)) for r in controller.refinement_history), 3),
            total_wait_s=round(float(uav_refinement_wait_s), 3),
            history=controller.refinement_history,
        ) if dynamic_refinement_enabled else None),
    )
    if experiment:
        status_payload["local_policy"] = experiment.close(controller.report.status)
    _write_json_atomic(rover_dir / "events.json", controller.report.events)
    _write_json_atomic(rover_dir / "nav_status.json", status_payload)
    print(f"[Map rover] Navigation finished: {status_payload['status']} "
          f"(reason={status_payload['reason']}, replans={status_payload['replan_count']}).", flush=True)
    robot.step(period_ms)


def run_rescue_mission(robot, folder, settings, grid, states, layers, map_file, planner_mode):
    """Autonomous multi-victim rescue: read aerial_victims.json -> plan -> drive -> confirm -> deliver."""
    rover_dir = folder / "rover"
    rover_dir.mkdir(parents=True, exist_ok=True)
    motors = [robot.getDevice(name) for name in ("left_motor::front", "right_motor::front")]
    for motor in motors:
        motor.setPosition(float("inf"))
        motor.setVelocity(0.0)

    victims_file = folder / "aerial_victims.json"
    if not victims_file.is_file():
        status = dict(status="STOPPED_SAFE", reason="NO_AERIAL_VICTIMS_FILE", events=[])
        _write_json_atomic(rover_dir / "nav_status.json", status)
        return

    victims_doc = json.loads(victims_file.read_text(encoding="utf-8"))
    remaining = list(victims_doc.get("candidates", []))
    known_victims_xy = {v["id"]: list(v["mean_enu_m"]) for v in remaining}
    detector_mode = os.environ.get("UAV_RESCUE_DETECTOR", victims_doc.get("detector", "surrogate_rgbd"))
    common = json.loads((ROOT / "config/search/common.json").read_text(encoding="utf-8"))
    score_min = float(common["detection_score_min"][detector_mode])
    cargo = int(os.environ.get("UAV_RESCUE_MAX_VICTIMS", str(common["cargo_capacity"])))
    initial_cargo = cargo

    if str(ROOT / "controllers/search_agent") not in sys.path:
        sys.path.insert(0, str(ROOT / "controllers/search_agent"))
    from perception import PersonDetector
    detector = PersonDetector(detector_mode, ROOT, bias_std=common["position_bias_std_m"])

    period_ms = 100
    dt = period_ms / 1000.0
    gps = robot.getDevice("deployment_gps")
    imu = robot.getDevice("attitude")
    encoders = [robot.getDevice(name) for name in ("left_encoder", "right_encoder")]
    lidar = robot.getDevice("lidar")
    depth_cam = robot.getDevice("depth")
    rgb_cam = robot.getDevice("rgb")
    chase_cam = robot.getDevice("rover_chase_cam")
    for device in (gps, imu, *encoders, lidar, depth_cam, rgb_cam):
        device.enable(period_ms)
    if chase_cam is not None:
        chase_cam.enable(200)

    init_gps = []
    init_rpy = None
    for _ in range(5):
        if robot.step(period_ms) == -1:
            return
        g = np.asarray(gps.getValues(), dtype=float)
        r = np.asarray(imu.getRollPitchYaw(), dtype=float)
        if np.isfinite(g).all() and np.isfinite(r).all():
            init_gps.append(g)
            init_rpy = r
        if len(init_gps) >= 3:
            break
    if not init_gps or init_rpy is None:
        return

    estimator = RoverPoseEstimator(np.median(init_gps, axis=0), init_rpy[2])
    onboard_map = OnboardObstacleMap(
        grid=grid,
        prior_states=states,
        ground_z_m=layers["ground_z_m"],
        planning_cost=layers.get("planning_cost") if "max_slope_deg" in settings else None,
        rover_radius_m=settings["rover_radius_m"],
    )
    vctp = VctpChecker(FineTerrainSurface.from_uav_map(map_file))
    policy = os.environ.get("UAV_LOCAL_POLICY", "rule")
    experiment = None
    encode_rgbd_fn = None
    if policy != "rule":
        from local_policy import LocalPolicyExperiment
        from policy_features import encode_rgbd as encode_rgbd_fn

        experiment = LocalPolicyExperiment(
            policy,
            checkpoint=os.environ.get("UAV_LOCAL_CHECKPOINT") or None,
            record_to=None,
            expert_mix=0.0,
            seed=int(os.environ.get("UAV_LOCAL_SEED", "17")),
        )

    drive_start_s = robot.getTime()
    nav_budget_s = float(os.environ.get("UAV_NAV_TIMEOUT_S", "360"))
    nav_deadline_s = drive_start_s + nav_budget_s
    depth_h, depth_w = depth_cam.getHeight(), depth_cam.getWidth()
    rgb_h, rgb_w = rgb_cam.getHeight(), rgb_cam.getWidth()
    depth_fov = depth_cam.getFov()
    num_layers = lidar.getNumberOfLayers()
    record_video = os.environ.get("UAV_RECORD_VIDEO") == "1"
    fpv_dir = rover_dir / "fpv_frames"
    chase_dir = rover_dir / "chase_frames"
    if record_video:
        fpv_dir.mkdir(parents=True, exist_ok=True)
        if chase_cam is not None:
            chase_dir.mkdir(parents=True, exist_ok=True)
    cam_rec_idx = 0
    cam_rec_step = 0

    def maybe_record_rover_cams():
        nonlocal cam_rec_idx, cam_rec_step
        if not record_video:
            return
        cam_rec_step += 1
        if cam_rec_step % 2 == 0:
            rgb_cam.saveImage(str(fpv_dir / f"{cam_rec_idx:05d}.jpg"), 85)
            if chase_cam is not None:
                chase_cam.saveImage(str(chase_dir / f"{cam_rec_idx:05d}.jpg"), 85)
            cam_rec_idx += 1

    rescue_events = []
    leg_records = []
    routes_history = []
    total_replans = 0
    total_lidar_frames = 0
    total_rgbd_frames = 0
    total_drop_frames = 0
    overall_status = "COMPLETED"
    stop_reason = None
    tick = 0
    dynamic_refinement_enabled = os.environ.get("UAV_DYNAMIC_REFINEMENT") == "1"
    max_dyn_reqs = int(os.environ.get("UAV_DYNAMIC_REFINEMENT_MAX", "4"))
    dyn_req_count = 0
    dyn_ref_history = []
    dyn_requested_centers = []
    failed_approaches = {}
    deferred_victims = []
    defer_counts = {}
    dyn_req_file = folder / "dynamic_refinement_request.json"
    dyn_resp_file = folder / "dynamic_refinement_response.json"

    def publish_state(state_name, active_victim_id=None):
        robot.setCustomData(json.dumps(dict(
            nav_active=True,
            rescue_mode=True,
            detector=detector_mode,
            planner=planner_mode,
            pose_est_xy=[round(float(estimator.xyz[0]), 4), round(float(estimator.xyz[1]), 4)],
            yaw_est_rad=round(float(estimator.yaw), 4),
            state=state_name,
            active_victim_id=active_victim_id,
            cargo=cargo,
            replan_count=total_replans,
            events=rescue_events,
        )))

    print(
        f"[Map rover] Rescue mission start: {len(remaining)} aerial candidate(s), "
        f"cargo={cargo}, detector={detector_mode}, planner={planner_mode}.",
        flush=True,
    )

    with (rover_dir / "telemetry.jsonl").open("w", encoding="utf-8") as telemetry:
        try:
            while cargo > 0 and (remaining or deferred_victims) and robot.getTime() < nav_deadline_s:
                if not remaining and deferred_victims:
                    # Wait briefly while sampling onboard LiDAR/RGB-D so transient obstacles clear stale_clear_ticks.
                    clear_until = min(nav_deadline_s, robot.getTime() + 2.0)
                    while robot.step(period_ms) != -1 and robot.getTime() < clear_until:
                        for motor in motors:
                            motor.setVelocity(0.0)
                        g = np.asarray(gps.getValues(), dtype=float)
                        rpy = np.asarray(imu.getRollPitchYaw(), dtype=float)
                        wheels = np.asarray([enc.getValue() for enc in encoders], dtype=float)
                        pose_xyz, yaw = estimator.update(g, rpy, wheels, dt, grid, layers["ground_z_m"])
                        layer_ranges = [lidar.getLayerRangeImage(layer) for layer in range(num_layers)]
                        _, lidar_enu = extract_lidar_obstacles(
                            layer_ranges, pose_xyz, (rpy[0], rpy[1], yaw),
                            grid, layers["ground_z_m"], z_bias=estimator.z_bias_m,
                        )
                        depth_img = np.asarray(depth_cam.getRangeImage(), dtype=np.float32).reshape(depth_h, depth_w)
                        _, rgbd_enu, _ = extract_rgbd_obstacles(
                            depth_img, pose_xyz, (rpy[0], rpy[1], yaw),
                            grid, layers["ground_z_m"], z_bias=estimator.z_bias_m, fov=depth_fov,
                        )
                        onboard_map.update(pose_xyz[:2], lidar_enu, rgbd_enu)
                        publish_state("CLEARING_TRANSIENT", None)
                        maybe_record_rover_cams()
                    remaining.extend(deferred_victims)
                    deferred_victims.clear()
                chosen, all_plans = plan_next_victim(
                    grid, states,
                    layers.get("planning_cost") if "max_slope_deg" in settings else None,
                    estimator.xyz[:2], estimator.yaw,
                    remaining, settings["rover_radius_m"],
                    vctp=vctp, planner_mode=planner_mode,
                    exclude_victims_xy=list(known_victims_xy.values()),
                    extra_fine_blocked=onboard_map.fine_onboard_blocked,
                    excluded_approaches_by_vid=failed_approaches,
                )
                if chosen is None:
                    # If dynamic mid-mission UAV refinement is enabled, check whether an unreachable
                    # remaining victim can be unlocked via targeted oblique refinement of its UNKNOWN corridor.
                    unlocked_via_uav = False
                    if dynamic_refinement_enabled and dyn_req_count < max_dyn_reqs:
                        opt_plans = [
                            p for p in all_plans
                            if (p.get("dual_route") or {}).get("optimistic_status") == "PLANNED"
                            and p.get("approach_xy_m") is not None
                        ]
                        opt_plans.sort(key=lambda p: float(p["dual_route"]["optimistic_length_m"]))
                        for op in opt_plans:
                            goal_try = op["approach_xy_m"]
                            patches, dual_sum = select_dynamic_patches(
                                grid,
                                onboard_map.coarse_effective_states,
                                onboard_map.ground_z_m,
                                estimator.xyz[:2],
                                goal_try,
                                settings["rover_radius_m"],
                                planning_cost=layers.get("planning_cost") if "max_slope_deg" in settings else None,
                                patch_radius_m=3.5,
                                max_patches=2,
                                exclude_centers=dyn_requested_centers,
                            )
                            if not patches:
                                continue
                            dyn_req_count += 1
                            req_id = dyn_req_count
                            for ptc in patches:
                                dyn_requested_centers.append(tuple(ptc["xy_m"]))
                            req_doc = dict(
                                request_id=req_id,
                                created_s=round(float(robot.getTime()), 3),
                                trigger_reason=f"RESCUE_VICTIM_{op['victim_candidate']['id']}_UNKNOWN_CORRIDOR",
                                rover_xy_m=[round(float(estimator.xyz[0]), 3), round(float(estimator.xyz[1]), 3)],
                                goal_xy_m=[round(float(goal_try[0]), 3), round(float(goal_try[1]), 3)],
                                patches=patches,
                                dual_summary=dual_sum,
                            )
                            _write_json_atomic(dyn_req_file, req_doc)
                            per_wait_cap_s = float(os.environ.get("UAV_DYNAMIC_REFINEMENT_WAIT_CAP_S", "70"))
                            print(
                                f"[Map rover] Victim #{op['victim_candidate']['id']} behind UNKNOWN corridor -> "
                                f"requested live UAV refinement #{req_id} ({len(patches)} patch(es)).",
                                flush=True,
                            )
                            # Hold safely in place until UAV finishes oblique refinement & updates uav_map.npz.
                            resp_doc = None
                            wait_elapsed_s = 0.0
                            while robot.step(period_ms) != -1:
                                wait_elapsed_s += dt
                                nav_deadline_s += dt
                                for motor in motors:
                                    motor.setVelocity(0.0)
                                g = np.asarray(gps.getValues(), dtype=float)
                                rpy = np.asarray(imu.getRollPitchYaw(), dtype=float)
                                wheels = np.asarray([enc.getValue() for enc in encoders], dtype=float)
                                estimator.update(g, rpy, wheels, dt, grid, layers["ground_z_m"])
                                publish_state("WAITING_UAV_REFINEMENT", op["victim_candidate"]["id"])
                                maybe_record_rover_cams()
                                if dyn_resp_file.is_file():
                                    try:
                                        cand_resp = json.loads(dyn_resp_file.read_text(encoding="utf-8"))
                                    except (OSError, json.JSONDecodeError):
                                        cand_resp = None
                                    if cand_resp and int(cand_resp.get("request_id", 0)) == req_id:
                                        resp_doc = cand_resp
                                        break
                                if wait_elapsed_s >= per_wait_cap_s:
                                    break
                            if resp_doc is not None:
                                with np.load(map_file, allow_pickle=False) as refined_data:
                                    new_states = refined_data["states"].copy()
                                    new_gz = refined_data["ground_z_m"].copy()
                                    new_cost = (refined_data["planning_cost"].copy()
                                                if "planning_cost" in refined_data and "max_slope_deg" in settings else None)
                                states = new_states
                                layers["ground_z_m"] = new_gz
                                if new_cost is not None:
                                    layers["planning_cost"] = new_cost
                                newly_freed = onboard_map.merge_uav_refinement(new_states, new_gz, new_cost)
                                if vctp is not None:
                                    vctp = VctpChecker(FineTerrainSurface.from_uav_map(map_file))
                                dyn_ref_history.append(dict(
                                    request_id=req_id,
                                    target_victim_id=op["victim_candidate"]["id"],
                                    completed_s=round(float(robot.getTime()), 3),
                                    newly_freed_cells=int(newly_freed),
                                    frames_captured=int(resp_doc.get("frames_captured", 0)),
                                    flight_duration_s=float(resp_doc.get("flight_duration_s", 0.0)),
                                    patches=patches,
                                    newly_freed_xy_m=resp_doc.get("newly_freed_xy_m", []),
                                ))
                                print(
                                    f"[Map rover] UAV refinement #{req_id} done: unlocked {newly_freed} new FREE cells; "
                                    f"re-checking reachability for victim #{op['victim_candidate']['id']}.",
                                    flush=True,
                                )
                                unlocked_via_uav = True
                            break
                    if unlocked_via_uav:
                        continue
                    overall_status = "STOPPED_SAFE"
                    stop_reason = "NO_REACHABLE_DETECTED_VICTIM_ON_CONFIRMED_TERRAIN"
                    break

                victim = chosen["victim_candidate"]
                vid = victim["id"]
                remaining = [v for v in remaining if v["id"] != vid]
                routes_history.append(chosen["route_xy_m"])
                print(
                    f"[Map rover] Leg -> aerial candidate #{vid} at {victim['mean_enu_m']} "
                    f"via approach {chosen['approach_xy_m']} (standoff={chosen['standoff_m']}m, "
                    f"route={chosen['route_length_m']:.2f}m, planner={chosen['planner']}).",
                    flush=True,
                )

                controller = RouteNavigationController(
                    onboard_map=onboard_map,
                    initial_route_xy=chosen["route_xy_m"],
                    goal_xy=chosen["approach_xy_m"],
                    local_planner=experiment,
                    settle_time_s=0.4,  # We perform full face-victim + 2.2 s settle right after arrival.
                    goal_tolerance_m=0.28,
                    victim_ignore_xy=victim["mean_enu_m"],
                    victim_ignore_radius_m=0.62,
                    vctp=vctp,
                    extra_victim_ignore_xy=[xy for k, xy in known_victims_xy.items() if k != vid],
                )
                target_xy = np.asarray(victim["mean_enu_m"], dtype=float)
                leg_start_s = robot.getTime()
                leg_replans_before = 0
                arrived_leg = False

                # Align rover heading in place toward departure route (VCTP + obstacle vetted) so we never arc into a victim.
                route_pts = chosen["route_xy_m"]
                depart_wp = next(
                    (pt for pt in route_pts if math.hypot(pt[0] - estimator.xyz[0], pt[1] - estimator.xyz[1]) >= 0.75),
                    route_pts[-1],
                )
                depart_yaw = math.atan2(depart_wp[1] - estimator.xyz[1], depart_wp[0] - estimator.xyz[0])
                if abs(wrap_angle(depart_yaw - estimator.yaw)) > 0.26:
                    dep_safe, _ = can_turn_in_place_safely(
                        estimator.xyz[:2], estimator.yaw, depart_yaw,
                        onboard_map=onboard_map,
                        victim_zones_xy=list(known_victims_xy.values()),
                        vctp=vctp,
                    )
                    if dep_safe:
                        depart_deadline = min(nav_deadline_s, robot.getTime() + 4.0)
                        while robot.step(period_ms) != -1 and robot.getTime() < depart_deadline:
                            g = np.asarray(gps.getValues(), dtype=float)
                            rpy = np.asarray(imu.getRollPitchYaw(), dtype=float)
                            wheels = np.asarray([enc.getValue() for enc in encoders], dtype=float)
                            pose_xyz, yaw = estimator.update(g, rpy, wheels, dt, grid, layers["ground_z_m"])
                            err_dep = wrap_angle(
                                math.atan2(depart_wp[1] - pose_xyz[1], depart_wp[0] - pose_xyz[0]) - yaw
                            )
                            if abs(err_dep) <= 0.15:
                                break
                            l_r, r_r = wheel_velocities_rad_s(0.0, float(np.clip(1.6 * err_dep, -0.75, 0.75)))
                            motors[0].setVelocity(l_r)
                            motors[1].setVelocity(r_r)
                            publish_state("DEPART_ALIGN", vid)
                            maybe_record_rover_cams()
                        for motor in motors:
                            motor.setVelocity(0.0)

                while robot.step(period_ms) != -1:
                    now = robot.getTime()
                    tick += 1
                    g = np.asarray(gps.getValues(), dtype=float)
                    rpy = np.asarray(imu.getRollPitchYaw(), dtype=float)
                    wheels = np.asarray([enc.getValue() for enc in encoders], dtype=float)
                    pose_xyz, yaw = estimator.update(g, rpy, wheels, dt, grid, layers["ground_z_m"])

                    layer_ranges = [lidar.getLayerRangeImage(layer) for layer in range(num_layers)]
                    lidar_body, lidar_enu = extract_lidar_obstacles(
                        layer_ranges, pose_xyz, (rpy[0], rpy[1], yaw),
                        grid, layers["ground_z_m"], z_bias=estimator.z_bias_m,
                    )
                    depth_img = np.asarray(depth_cam.getRangeImage(), dtype=np.float32).reshape(depth_h, depth_w)
                    rgbd_body, rgbd_enu, drop_count = extract_rgbd_obstacles(
                        depth_img, pose_xyz, (rpy[0], rpy[1], yaw),
                        grid, layers["ground_z_m"], z_bias=estimator.z_bias_m, fov=depth_fov,
                    )
                    v_cmd, w_cmd, info = controller.step(
                        now, dt, pose_xyz, (rpy[0], rpy[1], yaw),
                        estimator.speed_mps, estimator.yaw_rate_rad_s,
                        lidar_body, lidar_enu, rgbd_body, rgbd_enu, drop_count,
                        rgbd_frame=encode_rgbd_fn(rgb_cam.getImage(), depth_img) if experiment else None,
                    )
                    left_rad, right_rad = wheel_velocities_rad_s(v_cmd, w_cmd)
                    motors[0].setVelocity(left_rad)
                    motors[1].setVelocity(right_rad)
                    if experiment:
                        experiment.observe_executed(v_cmd, w_cmd, now)

                    if controller.report.replan_count > leg_replans_before:
                        total_replans += controller.report.replan_count - leg_replans_before
                        leg_replans_before = controller.report.replan_count
                        routes_history.append(controller.route_xy.tolist())

                    publish_state(controller.state, vid)
                    maybe_record_rover_cams()
                    if tick % 2 == 0 or controller.report.status != "RUNNING":
                        telemetry.write(json.dumps(dict(
                            time_s=round(now, 3),
                            victim_id=vid,
                            pose_est_xyz=[round(float(x), 4) for x in pose_xyz],
                            rpy_rad=[round(float(x), 4) for x in rpy],
                            speed_est_mps=round(float(estimator.speed_mps), 4),
                            cmd_vw=[round(float(v_cmd), 4), round(float(w_cmd), 4)],
                            state=controller.state,
                            dist_to_goal_m=round(float(info["dist_to_goal_m"]), 3),
                        )) + "\n")
                        telemetry.flush()

                    if float(np.linalg.norm(pose_xyz[:2] - target_xy)) <= 1.48 and float(info["dist_to_goal_m"]) <= 0.46:
                        for motor in motors:
                            motor.setVelocity(0.0)
                        arrived_leg = True
                        break
                    if controller.report.status == "ARRIVED":
                        arrived_leg = True
                        break
                    if controller.report.status == "STOPPED_SAFE":
                        standoff_now = float(np.linalg.norm(pose_xyz[:2] - target_xy))
                        if standoff_now <= 1.62:
                            print(
                                f"[Map rover] Safe standoff reached ({standoff_now:.2f} m from detected candidate #{vid}); "
                                f"stopping outside victim footprint to verify & deliver.",
                                flush=True,
                            )
                            arrived_leg = True
                            break
                        leg_records.append(dict(
                            victim_candidate_id=vid,
                            status="STOPPED_SAFE",
                            reason=controller.report.reason,
                            approach_xy_m=chosen["approach_xy_m"],
                            planner=chosen["planner"],
                            route_length_m=round(chosen["route_length_m"], 3),
                        ))
                        stop_reason = controller.report.reason
                        print(f"[Map rover] Leg #{vid} stopped safely: {stop_reason}", flush=True)
                        break
                    if now >= nav_deadline_s:
                        overall_status = "TIMEOUT"
                        stop_reason = f"RESCUE_TIMEOUT(budget={nav_budget_s:.0f}s)"
                        break

                total_lidar_frames += controller.report.lidar_detection_frames
                total_rgbd_frames += controller.report.rgbd_detection_frames
                total_drop_frames += controller.report.drop_detection_frames

                if not arrived_leg:
                    if overall_status == "TIMEOUT":
                        break
                    r_txt = str(stop_reason or "")
                    if ("OBSTACLE_BLOCKED" in r_txt or "LOCAL" in r_txt or "UNCONFIRMED" in r_txt):
                        defer_counts[vid] = defer_counts.get(vid, 0) + 1
                        if float(np.linalg.norm(estimator.xyz[:2] - np.asarray(chosen["approach_xy_m"], dtype=float))) <= 3.0:
                            failed_approaches.setdefault(vid, []).append(chosen["approach_xy_m"])
                        if defer_counts[vid] <= 4:
                            deferred_victims.append(victim)
                    if remaining or deferred_victims:
                        stop_reason = None
                    continue

                # Face the detected victim, verify with fresh settled RGB-D frames, and sweep up to 2 safe angles if needed.
                target_xy = np.asarray(victim["mean_enu_m"], dtype=float)
                sweep_offsets_deg = [0.0] + parse_confirm_sweep_angles_deg(max_sweeps=2)
                attempt_logs = []
                confirm_img_name = f"victim_{vid:02d}_confirm.jpg"
                victim_zones_all = list(known_victims_xy.values())
                final_approach_xy = list(chosen["approach_xy_m"])
                reapproach_log = None

                def _run_face_and_confirm(face_target_xy, pass_tag="initial"):
                    local_best = None
                    for sweep_idx, offset_deg in enumerate(sweep_offsets_deg):
                        if robot.getTime() >= nav_deadline_s:
                            break
                        # Sample fresh obstacle cloud before evaluating turn sweep safety.
                        g = np.asarray(gps.getValues(), dtype=float)
                        rpy = np.asarray(imu.getRollPitchYaw(), dtype=float)
                        wheels = np.asarray([enc.getValue() for enc in encoders], dtype=float)
                        pose_xyz, yaw = estimator.update(g, rpy, wheels, dt, grid, layers["ground_z_m"])
                        layer_ranges = [lidar.getLayerRangeImage(layer) for layer in range(num_layers)]
                        _, l_enu = extract_lidar_obstacles(
                            layer_ranges, pose_xyz, (rpy[0], rpy[1], yaw),
                            grid, layers["ground_z_m"], z_bias=estimator.z_bias_m,
                        )
                        d_now = np.asarray(depth_cam.getRangeImage(), dtype=np.float32).reshape(depth_h, depth_w)
                        _, r_enu, _ = extract_rgbd_obstacles(
                            d_now, pose_xyz, (rpy[0], rpy[1], yaw),
                            grid, layers["ground_z_m"], z_bias=estimator.z_bias_m, fov=depth_fov,
                        )
                        obs_enu_sweep = (
                            np.vstack((l_enu, r_enu)) if (len(l_enu) and len(r_enu))
                            else (l_enu if len(l_enu) else r_enu)
                        )
                        desired_yaw = wrap_angle(
                            math.atan2(face_target_xy[1] - pose_xyz[1], face_target_xy[0] - pose_xyz[0])
                            + math.radians(offset_deg)
                        )
                        turn_err = wrap_angle(desired_yaw - yaw)
                        turn_skipped_reason = None
                        if abs(turn_err) >= 0.14:
                            safe_ok, safe_reason = can_turn_in_place_safely(
                                pose_xyz[:2], yaw, desired_yaw,
                                onboard_map=onboard_map,
                                obstacles_enu=obs_enu_sweep,
                                victim_zones_xy=victim_zones_all,
                                vctp=vctp,
                            )
                            if not safe_ok:
                                if sweep_idx > 0:
                                    attempt_logs.append(dict(
                                        pass_tag=pass_tag,
                                        sweep_idx=sweep_idx,
                                        offset_deg=offset_deg,
                                        skipped=True,
                                        skip_reason=safe_reason,
                                    ))
                                    continue
                                turn_skipped_reason = safe_reason
                            else:
                                face_deadline = min(nav_deadline_s, robot.getTime() + 4.5)
                                while robot.step(period_ms) != -1 and robot.getTime() < face_deadline:
                                    g = np.asarray(gps.getValues(), dtype=float)
                                    rpy = np.asarray(imu.getRollPitchYaw(), dtype=float)
                                    wheels = np.asarray([enc.getValue() for enc in encoders], dtype=float)
                                    pose_xyz, yaw = estimator.update(g, rpy, wheels, dt, grid, layers["ground_z_m"])
                                    err = wrap_angle(desired_yaw - yaw)
                                    if abs(err) < 0.14:
                                        break
                                    w_turn = float(np.clip(1.6 * err, -0.75, 0.75))
                                    l_r, r_r = wheel_velocities_rad_s(0.0, w_turn)
                                    motors[0].setVelocity(l_r)
                                    motors[1].setVelocity(r_r)
                                    publish_state("FACE_VICTIM", vid)
                                    maybe_record_rover_cams()

                        for motor in motors:
                            motor.setVelocity(0.0)

                        # Hold stationary until settled and sample fresh RGB-D confirmation frames.
                        settle_start = robot.getTime()
                        still_s = 0.0
                        min_hold_s = 2.2 if sweep_idx == 0 else 1.2
                        max_hold_s = 3.2 if sweep_idx == 0 else 2.2
                        sweep_best_chk = None
                        sampled_frames = 0
                        while robot.step(period_ms) != -1:
                            now = robot.getTime()
                            for motor in motors:
                                motor.setVelocity(0.0)
                            g = np.asarray(gps.getValues(), dtype=float)
                            rpy = np.asarray(imu.getRollPitchYaw(), dtype=float)
                            wheels = np.asarray([enc.getValue() for enc in encoders], dtype=float)
                            pose_xyz, yaw = estimator.update(g, rpy, wheels, dt, grid, layers["ground_z_m"])
                            if abs(estimator.speed_mps) < 0.03 and abs(estimator.yaw_rate_rad_s) < 0.08:
                                still_s += dt
                            else:
                                still_s = 0.0
                            publish_state("VERIFY_AND_DELIVER", vid)
                            maybe_record_rover_cams()
                            elapsed_hold = now - settle_start
                            if still_s >= 0.4 and int(round(still_s * 10)) % 4 == 0:
                                depth_img = np.asarray(depth_cam.getRangeImage(), dtype=np.float32).reshape(depth_h, depth_w).copy()
                                bgr = np.frombuffer(rgb_cam.getImage(), dtype=np.uint8).reshape(rgb_h, rgb_w, 4)[:, :, :3].copy()
                                chk = confirm_victim_onboard(
                                    detector, bgr, depth_img, pose_xyz[:2], yaw, rpy[0], rpy[1],
                                    score_min, victim["mean_enu_m"], victim["covariance_enu"],
                                    frame_age_s=0.0, stationary_s=still_s,
                                    radius_95_m=victim.get("radius_95_m"),
                                )
                                sampled_frames += 1
                                if sweep_best_chk is None or (chk["confirmed"] and not sweep_best_chk["confirmed"]) or (
                                    (chk.get("raw_max_score") or -1.0) > (sweep_best_chk.get("raw_max_score") or -1.0)
                                ):
                                    sweep_best_chk = chk
                                if chk["confirmed"] and (local_best is None or chk["rover_score"] > local_best["rover_score"]):
                                    local_best = chk
                                    rgb_cam.saveImage(str(rover_dir / confirm_img_name), 92)
                            # Ensure >= 1.8 s true stationary settle before delivery when confirmed.
                            if local_best is not None and still_s >= 1.8:
                                break
                            if local_best is None and (still_s >= min_hold_s or elapsed_hold >= max_hold_s):
                                break
                            if now >= nav_deadline_s:
                                break

                        attempt_logs.append(dict(
                            pass_tag=pass_tag,
                            sweep_idx=sweep_idx,
                            offset_deg=offset_deg,
                            skipped=False,
                            turn_skipped_reason=turn_skipped_reason,
                            settled_s=round(still_s, 3),
                            sampled_frames=sampled_frames,
                            confirmed=bool(sweep_best_chk and sweep_best_chk["confirmed"]),
                            reject_reason=(sweep_best_chk or {}).get("reject_reason", "NO_SETTLED_FRAME"),
                            raw_max_score=(sweep_best_chk or {}).get("raw_max_score"),
                            association_dist_m=(sweep_best_chk or {}).get("association_dist_m"),
                            nearest_det_dist_m=(sweep_best_chk or {}).get("nearest_det_dist_m"),
                            standoff_m=(sweep_best_chk or {}).get("standoff_m"),
                            checked_yaw_rad=(sweep_best_chk or {}).get("checked_yaw_rad"),
                            diagnostics=(sweep_best_chk or {}).get("diagnostics"),
                        ))
                        if local_best is not None:
                            break
                    return local_best

                best_confirm = _run_face_and_confirm(target_xy, pass_tag="initial")
                delivery_margin = None
                if best_confirm is not None:
                    delivery_margin = evaluate_delivery_distance_margin(
                        estimator.xyz[:2], victim["mean_enu_m"], best_confirm,
                        aerial_cov_enu=victim.get("covariance_enu"),
                    )
                    if not delivery_margin["within_margin"] and robot.getTime() < nav_deadline_s - 6.0:
                        reapp = plan_closer_delivery_reapproach(
                            onboard_map, estimator.xyz[:2], estimator.yaw,
                            victim["mean_enu_m"], best_confirm["fused_xy_m"],
                            vctp=vctp, exclude_victims_xy=victim_zones_all,
                        )
                        reapproach_log = dict(
                            triggered=True,
                            margin_before=delivery_margin,
                            planned=reapp is not None,
                        )
                        if reapp is not None:
                            print(
                                f"[Map rover] Pre-delivery margin check ({delivery_margin['d_conservative_m']:.3f}m > "
                                f"{delivery_margin['safe_standoff_ceiling_m']:.3f}m) -> VCTP-vetted re-approach to "
                                f"{reapp['approach_xy_m']} (expected standoff={reapp['expected_conservative_standoff_m']:.3f}m).",
                                flush=True,
                            )
                            routes_history.append(reapp["route_xy_m"])
                            reapp_ctrl = RouteNavigationController(
                                onboard_map=onboard_map,
                                initial_route_xy=reapp["route_xy_m"],
                                goal_xy=reapp["approach_xy_m"],
                                local_planner=experiment,
                                settle_time_s=0.4,
                                goal_tolerance_m=0.18,
                                victim_ignore_xy=best_confirm["fused_xy_m"],
                                victim_ignore_radius_m=0.80,
                                vctp=vctp,
                            )
                            reapp_deadline = min(nav_deadline_s, robot.getTime() + 22.0)
                            reapp_replans_before = 0
                            while robot.step(period_ms) != -1 and robot.getTime() < reapp_deadline:
                                now = robot.getTime()
                                tick += 1
                                g = np.asarray(gps.getValues(), dtype=float)
                                rpy = np.asarray(imu.getRollPitchYaw(), dtype=float)
                                wheels = np.asarray([enc.getValue() for enc in encoders], dtype=float)
                                pose_xyz, yaw = estimator.update(g, rpy, wheels, dt, grid, layers["ground_z_m"])
                                layer_ranges = [lidar.getLayerRangeImage(layer) for layer in range(num_layers)]
                                lidar_body, lidar_enu = extract_lidar_obstacles(
                                    layer_ranges, pose_xyz, (rpy[0], rpy[1], yaw),
                                    grid, layers["ground_z_m"], z_bias=estimator.z_bias_m,
                                )
                                depth_img = np.asarray(depth_cam.getRangeImage(), dtype=np.float32).reshape(depth_h, depth_w)
                                rgbd_body, rgbd_enu, drop_count = extract_rgbd_obstacles(
                                    depth_img, pose_xyz, (rpy[0], rpy[1], yaw),
                                    grid, layers["ground_z_m"], z_bias=estimator.z_bias_m, fov=depth_fov,
                                )
                                v_cmd, w_cmd, _ = reapp_ctrl.step(
                                    now, dt, pose_xyz, (rpy[0], rpy[1], yaw),
                                    estimator.speed_mps, estimator.yaw_rate_rad_s,
                                    lidar_body, lidar_enu, rgbd_body, rgbd_enu, drop_count,
                                    rgbd_frame=encode_rgbd_fn(rgb_cam.getImage(), depth_img) if experiment else None,
                                )
                                l_r, r_r = wheel_velocities_rad_s(v_cmd, w_cmd)
                                motors[0].setVelocity(l_r)
                                motors[1].setVelocity(r_r)
                                if experiment:
                                    experiment.observe_executed(v_cmd, w_cmd, now)
                                if reapp_ctrl.report.replan_count > reapp_replans_before:
                                    total_replans += reapp_ctrl.report.replan_count - reapp_replans_before
                                    reapp_replans_before = reapp_ctrl.report.replan_count
                                publish_state("DELIVERY_REAPPROACH", vid)
                                maybe_record_rover_cams()
                                if reapp_ctrl.report.status in ("ARRIVED", "STOPPED_SAFE"):
                                    break
                            for motor in motors:
                                motor.setVelocity(0.0)
                            total_lidar_frames += reapp_ctrl.report.lidar_detection_frames
                            total_rgbd_frames += reapp_ctrl.report.rgbd_detection_frames
                            total_drop_frames += reapp_ctrl.report.drop_detection_frames
                            final_approach_xy = list(reapp["approach_xy_m"])
                            reapp_target = np.asarray(best_confirm["fused_xy_m"], dtype=float)
                            # Always re-confirm on a fresh settled RGB-D frame after moving.
                            best_confirm = _run_face_and_confirm(reapp_target, pass_tag="reapproach")
                            if best_confirm is not None:
                                delivery_margin = evaluate_delivery_distance_margin(
                                    estimator.xyz[:2], victim["mean_enu_m"], best_confirm,
                                    aerial_cov_enu=victim.get("covariance_enu"),
                                )
                            reapproach_log.update(
                                approach_xy_m=reapp["approach_xy_m"],
                                replan_status=reapp["replan_status"],
                                nav_status=reapp_ctrl.report.status,
                                nav_reason=reapp_ctrl.report.reason,
                                reconfirmed=best_confirm is not None,
                                margin_after=delivery_margin,
                            )

                if best_confirm is None:
                    rgb_cam.saveImage(str(rover_dir / confirm_img_name), 92)

                now = robot.getTime()
                outcome = resolve_confirmation_outcome(
                    victim=victim,
                    best_confirm=best_confirm,
                    cargo_before=cargo,
                    now_s=now,
                    rover_est_xy=estimator.xyz[:2],
                    approach_xy=final_approach_xy,
                    confirm_img_rel=f"rover/{confirm_img_name}",
                    attempt_logs=attempt_logs,
                    delivery_margin=delivery_margin,
                )
                cargo = outcome["cargo_remaining"]
                rescue_events.extend(outcome["events"])
                known_victims_xy[vid] = list(outcome["report_xy"])
                onboard_map.mark_no_runover_zone(
                    outcome["report_xy"],
                    radius_m=VICTIM_NO_RUNOVER_RADIUS_M,
                    keep_clear_xy=estimator.xyz[:2],
                    keep_clear_radius_m=0.50,
                )
                publish_state("DELIVERED" if outcome["delivered"] else "UNVERIFIED_SKIP", vid)
                for _ in range(3):
                    robot.step(period_ms)

                leg_records.append(dict(
                    victim_candidate_id=vid,
                    status=outcome["leg_status"],
                    confirm_token=outcome["confirm_token"],
                    skip_reason=outcome["skip_reason"],
                    planner=chosen["planner"],
                    approach_xy_m=final_approach_xy,
                    standoff_m=chosen["standoff_m"],
                    route_length_m=round(chosen["route_length_m"], 3),
                    leg_duration_s=round(now - leg_start_s, 3),
                    reported_xy_enu_m=outcome["report_xy"],
                    sources=outcome["sources"],
                    onboard_confirmed=bool(best_confirm and best_confirm.get("confirmed")),
                    onboard_score=best_confirm["rover_score"] if best_confirm else None,
                    cargo_remaining=cargo,
                    delivery_margin=delivery_margin,
                    reapproach=reapproach_log,
                    confirm_attempts=attempt_logs,
                    vctp_audit=chosen.get("vctp_audit"),
                ))
                if outcome["delivered"]:
                    print(
                        f"[Map rover] Confirmed & delivered to candidate #{vid} at t={now:.1f}s "
                        f"(token={outcome['confirm_token']}, score={best_confirm['rover_score']}, cargo_left={cargo}).",
                        flush=True,
                    )
                    if deferred_victims:
                        remaining.extend(deferred_victims)
                        deferred_victims.clear()
                        failed_approaches.clear()
                else:
                    print(
                        f"[Map rover] Unverified candidate #{vid} skipped at t={now:.1f}s "
                        f"(reason={outcome['skip_reason']}, cargo_preserved={cargo}).",
                        flush=True,
                    )
        finally:
            for motor in motors:
                motor.setVelocity(0.0)

    delivered_cnt = sum(1 for r in leg_records if r["status"] == "DELIVERED")
    unverified_cnt = sum(1 for r in leg_records if r["status"] == "UNVERIFIED_SKIP")
    out_of_range_cnt = sum(1 for r in leg_records if r["status"] == "CONFIRMED_OUT_OF_DELIVERY_RANGE")
    expected_total = min(int(initial_cargo), len(victims_doc.get("candidates", [])))
    if overall_status == "COMPLETED" and (unverified_cnt > 0 or out_of_range_cnt > 0) and cargo > 0:
        overall_status = "MISSION_PARTIAL" if delivered_cnt > 0 else "STOPPED_SAFE"
        if stop_reason is None:
            stop_reason = (
                f"DELIVERY_GATE_INCOMPLETE(unverified={unverified_cnt}, "
                f"out_of_range={out_of_range_cnt}, cargo_left={cargo})"
            )
    elif overall_status == "COMPLETED" and stop_reason and delivered_cnt < expected_total:
        overall_status = "STOPPED_SAFE"

    local_policy_stats = experiment.close(overall_status) if experiment else dict(policy="rule")
    status_payload = dict(
        mode="rescue",
        detector=detector_mode,
        planner=planner_mode,
        local_policy=local_policy_stats,
        status=overall_status,
        reason=stop_reason,
        drive_start_s=round(float(drive_start_s), 3),
        end_time_s=round(float(robot.getTime()), 3),
        final_pose_est_xy=[round(float(estimator.xyz[0]), 4), round(float(estimator.xyz[1]), 4)],
        aerial_candidates_total=len(victims_doc.get("candidates", [])),
        delivered_count=delivered_cnt,
        unverified_skip_count=unverified_cnt,
        cargo_remaining=cargo,
        clearing_mode=onboard_map.clearing_mode,
        replan_count=total_replans,
        lidar_detection_frames=total_lidar_frames,
        rgbd_detection_frames=total_rgbd_frames,
        drop_detection_frames=total_drop_frames,
        onboard_blocked_cells=[
            dict(row=int(r), col=int(c), xy_m=grid.center((int(r), int(c))).tolist(),
                 source="+".join(sorted(onboard_map.coarse_sources.get((int(r), int(c)), set()))))
            for r, c in map(tuple, np.argwhere(onboard_map.onboard_blocked))
        ],
        legs=leg_records,
        routes_history=routes_history,
        dynamic_refinement=(dict(
            enabled=dynamic_refinement_enabled,
            requests=dyn_req_count,
            total_newly_freed_cells=sum(int(r.get("newly_freed_cells", 0)) for r in dyn_ref_history),
            total_uav_frames=sum(int(r.get("frames_captured", 0)) for r in dyn_ref_history),
            total_uav_flight_s=round(sum(float(r.get("flight_duration_s", 0.0)) for r in dyn_ref_history), 3),
            history=dyn_ref_history,
        ) if dynamic_refinement_enabled else None),
    )
    _write_json_atomic(rover_dir / "events.json", rescue_events)
    _write_json_atomic(rover_dir / "nav_status.json", status_payload)
    print(f"[Map rover] Rescue mission finished: status={overall_status}, "
          f"delivered={status_payload['delivered_count']}, cargo_left={cargo}.", flush=True)
    robot.step(period_ms)


def main():
    folder = ROOT / "runs" / os.environ["UAV_MAPPING_RUN"]
    settings = json.loads((folder / "map_config.json").read_text(encoding="utf-8"))
    robot = Robot()
    gps = robot.getDevice("deployment_gps")
    gps.enable(200)
    imu = robot.getDevice("attitude")
    imu.enable(200)
    for name in ("left_motor::front", "right_motor::front"):
        motor = robot.getDevice(name)
        motor.setPosition(float("inf"))
        motor.setVelocity(0.0)

    positions = deque(maxlen=5)
    map_file = folder / "uav_map.npz"
    while robot.step(200) != -1:
        if robot.getCustomData() != "deployed":
            continue
        xy = np.asarray(gps.getValues()[:2])
        if np.isfinite(xy).all():
            positions.append(xy)
        if len(positions) == positions.maxlen and map_file.is_file():
            break
    else:
        return

    start = np.median(positions, axis=0)
    rpy0 = np.asarray(imu.getRollPitchYaw(), dtype=float)
    start_yaw = float(rpy0[2]) if np.isfinite(rpy0).all() else 0.0
    planner_mode = os.environ.get("UAV_NAV_PLANNER", "astar")
    radius = settings["rover_radius_m"]
    goals = settings.get("route_goals")
    if goals is None:
        goals = [{"id": "local", "label": "局部测试路点", "xy_enu_m": settings["waypoint_xy_enu_m"]}]
    grid, states = load_prior(map_file)
    with np.load(map_file, allow_pickle=False) as data:
        layers = {name: data[name] for name in ("slope_deg", "planning_cost", "ground_z_m")}
    vctp = None
    if planner_mode == "igha_vctp" or os.environ.get("UAV_NAV_ENABLE") == "1":
        vctp = VctpChecker(FineTerrainSurface.from_uav_map(map_file))
    routes = [dict(id=case["id"], label=case["label"],
                   **route_result(grid, states, layers, start, case["xy_enu_m"], radius,
                                  "max_slope_deg" in settings, vctp=vctp,
                                  planner_mode=planner_mode, start_yaw=start_yaw))
              for case in goals]
    baseline_file = folder / "uav_map_nadir.npz"
    if baseline_file.is_file():
        base_grid, base_states = load_prior(baseline_file)
        with np.load(baseline_file, allow_pickle=False) as data:
            base_layers = {name: data[name] for name in ("slope_deg", "planning_cost")}
        for case, current in zip(goals, routes):
            initial = route_result(base_grid, base_states, base_layers, start, case["xy_enu_m"], radius, True)
            current["nadir"] = {key: initial[key] for key in
                                ("status", "goal_state", "route_length_m", "terrain", "dual_route") if key in initial}
    result = dict(**routes[0], frame="ENU", start_xy_m=start.tolist(), start_yaw_rad=start_yaw,
                  rover_radius_m=radius, planner_mode=planner_mode,
                  timestamp_s=robot.getTime(), routes=routes)
    _write_json_atomic(folder / "route.json", result)
    print(f"[Map rover] {sum(r['status'] == 'PLANNED' for r in routes)}/{len(routes)} routes planned ({planner_mode}).",
          flush=True)
    robot.step(200)

    if os.environ.get("UAV_NAV_ENABLE") == "1":
        if os.environ.get("UAV_RESCUE_MODE") == "1":
            run_rescue_mission(robot, folder, settings, grid, states, layers, map_file, planner_mode)
        else:
            target_id = os.environ.get("UAV_NAV_GOAL")
            selected = next((r for r in routes if r["id"] == target_id), routes[0]) if target_id else routes[0]
            drive_route(robot, folder, settings, grid, states, layers, selected, vctp=vctp)


if __name__ == "__main__":
    main()
