"""Unit tests for Gazebo Harmonic + ROS 2 Jazzy sensor adapters, evaluator helpers, and mission prep."""

import csv
from datetime import timedelta
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gazebo"))
sys.path.insert(0, str(ROOT / "gazebo/ros2_rescue"))
sys.path.insert(0, str(ROOT / "controllers/disaster_environment"))
sys.path.insert(0, str(ROOT / "controllers/uav_mapper"))
sys.path.insert(0, str(ROOT / "controllers/uav_map_rover"))

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None


class GazeboMissionHelpersTest(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY, "motion helpers require numpy")
    def test_crossing_obstacle_waits_for_rover_deployment_and_returns(self):
        from rescue_d_environment import RescueDEnvironment

        with TemporaryDirectory() as temporary:
            config = {
                "routes": [{"model": "crossing", "path": [[-5.2, -18.2], [-5.2, -15.0]],
                            "speed_mps": .25, "phase_s": 0, "height_m": .54, "ground_offset_m": -.03,
                            "yaw_rad": 0, "start_on_deployment": True}],
                "heights": [[0, 0], [0, 0]], "spacing": [100, 100], "origin": [-50, -50],
                "rover_parking_xyz": [-60, -45, 2],
            }
            env = RescueDEnvironment()
            env.run_dir = Path(temporary)
            env.config = config
            env.survey_mission = {"deployment_xy_enu_m": (0, 0)}
            env.oblique_schedule = None
            env.last_step = None
            env.rover_parked = False
            env.rover_deployed_at_s = None
            env.world = SimpleNamespace(model_by_name=lambda ecm, name: name)
            poses = {}

            def model(entity):
                return SimpleNamespace(set_world_pose_cmd=lambda ecm, pose: poses.update({entity: pose}))

            def step(seconds):
                env.pre_update(SimpleNamespace(paused=False, sim_time=timedelta(seconds=seconds)), None)

            with patch("rescue_d_environment.Model", model), patch("rescue_d_environment.Pose3d", side_effect=lambda *pose: pose):
                step(10)
                self.assertNotIn("crossing", poses)
                (env.run_dir / "uav_map.npz").touch()
                step(11)
                self.assertEqual(poses["crossing"][:2], (-5.2, -18.2))
                self.assertAlmostEqual(poses["crossing"][2], .24)
                step(23.8)
                self.assertAlmostEqual(poses["crossing"][1], -15)
                step(36.6)
                self.assertAlmostEqual(poses["crossing"][1], -18.2)
                self.assertEqual(poses["crossing"][-1], 0)

    def test_gazebo_training_episode_summary_uses_rollout_root_and_public_metadata(self):
        from train_gazebo_local_policy import _write_episode_summary

        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            imitation = run / "rover/imitation"
            imitation.mkdir(parents=True)
            (run / "uav_map.npz").write_bytes(b"abc")
            (run / "rover/nav_status.json").write_text('{"goal_id":"valley"}', encoding="utf-8")
            (imitation / "manifest.json").write_text(
                '{"samples":18,"decisions":{"learner_nonzero_applied":5}}', encoding="utf-8",
            )
            self.assertEqual(_write_episode_summary(run, "valley", "none", "world", "checkpoint"), 5)
            summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["run_id"])
            self.assertEqual(summary["condition"], dict(
                goal_id="valley", world_sha256="world", obstacle_scenario="none",
                map_sha256="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ))
            self.assertEqual(summary["local_policy"]["checkpoint_sha256"], "checkpoint")
            with self.assertRaisesRegex(ValueError, "selected 'valley' instead of 'north'"):
                _write_episode_summary(run, "north", "none", "world", "checkpoint")

    @unittest.skipUnless(HAS_NUMPY and HAS_SCIPY and importlib.util.find_spec("cv2"),
                         "Gazebo mapper dependencies required")
    def test_mapper_selects_pose_at_image_acquisition(self):
        from uav_mapper_node import _nearest_sample

        pose_history = [(9.9, "old"), (10.0, "at frame"), (10.6, "latest")]
        self.assertEqual(_nearest_sample(pose_history, 10.02, 0.075), (10.0, "at frame"))
        self.assertIsNone(_nearest_sample(pose_history, 10.2, 0.075))

    @unittest.skipUnless(HAS_NUMPY and HAS_SCIPY and importlib.util.find_spec("cv2"),
                         "Gazebo mapper dependencies required")
    def test_aerial_depth_denoiser_recovers_particle_scatter_and_preserves_clean_frames(self):
        import numpy as np
        from uav_mapper_node import denoise_aerial_depth

        xs = np.arange(64, dtype=np.float32)[None, :]
        clean = np.broadcast_to(17.0 + 0.015 * xs, (64, 64)).copy()
        clean[16:36, 16:36] = 13.5
        clean[2:5, 2:5] = np.nan

        clean_out, clean_applied = denoise_aerial_depth(clean, mode="auto")
        self.assertFalse(clean_applied)
        self.assertTrue(np.array_equal(clean_out, clean, equal_nan=True))

        rng = np.random.default_rng(7)
        valid = np.isfinite(clean)
        hit = valid & (rng.random(clean.shape) < 0.65)
        foggy = clean.copy()
        foggy[hit] = (clean[hit] - rng.uniform(2.5, 9.5, size=int(hit.sum()))).astype(np.float32)

        raw_near_frac = float(np.mean((clean[valid] - foggy[valid]) > 1.0))
        self.assertGreater(raw_near_frac, 0.55)

        rec, applied = denoise_aerial_depth(foggy, mode="auto")
        self.assertTrue(applied)
        self.assertTrue(np.array_equal(np.isnan(rec), np.isnan(clean)))
        ground_mask = valid.copy()
        ground_mask[16:36, 16:36] = False
        self.assertLess(abs(float(np.median(rec[ground_mask]) - np.median(clean[ground_mask]))), 0.05)
        rec_near_frac = float(np.mean((clean[valid] - rec[valid]) > 1.0))
        self.assertLess(rec_near_frac, 0.05)

        off_out, off_applied = denoise_aerial_depth(foggy, mode="off")
        self.assertFalse(off_applied)
        self.assertTrue(np.array_equal(off_out, foggy, equal_nan=True))

        _, on_applied = denoise_aerial_depth(clean, mode="on")
        self.assertTrue(on_applied)

    @unittest.skipUnless(HAS_NUMPY and HAS_SCIPY and importlib.util.find_spec("cv2"),
                         "Gazebo rover dependencies required")
    def test_rescue_route_serializes_numpy_corridor_cells(self):
        import numpy as np
        from rover_nav_node import _write_json_atomic

        cells = [(np.int64(22), np.int64(7))]
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "route.json"
            _write_json_atomic(path, {"all_plans": [{"dual_route": {"corridor_unknown_cells": cells}}]})
            self.assertEqual(json.loads(path.read_text())["all_plans"][0]["dual_route"]["corridor_unknown_cells"],
                             [[22, 7]])

    def test_bridge_script_and_mission_flight_duration(self):
        from run_gazebo_mission import compute_flight_end_s

        cfg = {
            "flight": {
                "waypoints_xy_enu_m": [[0.0, 0.0], [30.0, 0.0], [30.0, 40.0]],
                "speed_mps": 2.5,
            }
        }
        self.assertEqual(compute_flight_end_s(cfg), 28)

    def test_evaluator_sdf_box_builder_valid_xml(self):
        import xml.etree.ElementTree as ET
        if not HAS_NUMPY:
            self.skipTest("numpy not installed in host Python")
        from evaluator_node import build_box_sdf

        xml_str = build_box_sdf("injected_obstacle_01", (0.24, 0.18, 0.18), (1.0, 2.0, 0.5), 0.7, (0.94, 0.36, 0.06))
        root = ET.fromstring(xml_str)
        self.assertEqual(root.tag, "sdf")
        self.assertEqual(root.find("./model").attrib["name"], "injected_obstacle_01")
        self.assertIsNotNone(root.find("./model/link/collision/geometry/box"))

    @unittest.skipUnless(HAS_NUMPY and HAS_SCIPY, "numpy and scipy required for evaluator")
    def test_supply_crate_spawns_with_visual_only(self):
        import xml.etree.ElementTree as ET
        from evaluator_node import spawn_supply_crate

        terrain = dict(origin=[0.0, 0.0], spacing=1.0, heights=[[0.0, 0.0], [0.0, 0.0]])
        delivery = dict(rover_xy_m=[0.25, 0.25], rover_yaw_rad=0.0)
        with patch("evaluator_node._gz_service") as service:
            spawn_supply_crate("search_d", terrain, delivery, 1)
        request = service.call_args.args[3]
        model = ET.fromstring(json.loads(request.removeprefix("sdf: "))).find("model")
        self.assertEqual(model.attrib["name"], "supply_crate_01")
        self.assertIsNotNone(model.find("link/visual/geometry/box"))
        self.assertIsNone(model.find("link/collision"))

    @unittest.skipUnless(HAS_NUMPY and HAS_SCIPY, "numpy and scipy required for evaluator")
    def test_rescue_evaluator_checks_independent_delivery_position_and_still_time(self):
        from evaluator_node import evaluate_run_offline

        terrain = {"victims": [{"id": 1, "xy": [1.0, 2.0]}]}
        report = dict(type="report", victim_id=1, xy_enu_m=[1.0, 2.0], time_s=2.0, cross_view=True)
        cases = (
            ("stationary despite zero claimed time", [1.0] * 21, [0.0] * 21, 0.0, True),
            ("stationary out of reach", [6.0] * 21, [0.0] * 21, 2.2, False),
            ("moving despite claimed stop", [0.8 + 0.01 * i for i in range(21)], [0.0] * 21, 2.2, False),
            ("turning in place", [1.0] * 21, [0.02 * i for i in range(21)], 2.2, False),
            ("single sample", [1.0], [0.0], 2.2, False),
        )
        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / "rover").mkdir()
            for label, xs, yaws, claimed_s, success in cases:
                with self.subTest(label=label):
                    delivery = dict(
                        type="delivery", victim_id=1, rover_xy_m=[1.0, 2.0],
                        time_s=3.0, settled_s=claimed_s,
                    )
                    status = {"status": "MISSION_SUCCESS", "events": [report, delivery]}
                    (run / "rover/rescue_status.json").write_text(json.dumps(status), encoding="utf-8")
                    rows = [
                        dict(time_s=round(3.0 - 0.1 * (len(xs) - i - 1), 3), x=x, y=2.0, yaw_rad=yaw)
                        for i, (x, yaw) in enumerate(zip(xs, yaws))
                    ]
                    summary = evaluate_run_offline(
                        run, terrain, mode="rescue", trajectory_rows=rows, target_deliveries=1,
                    )
                    self.assertEqual(summary["valid_cross_view_reports"], 1)
                    self.assertEqual(summary["mission_success"], success)
                    self.assertEqual(summary["status"], "MISSION_SUCCESS" if success else "INCOMPLETE")
                    self.assertEqual(summary["rover_status"], "MISSION_SUCCESS")
                    check, = summary["delivery_checks"]
                    self.assertEqual(check["valid"], success)
                    self.assertAlmostEqual(check["distance_m"], abs(xs[-1] - 1.0), places=4)
                    if success:
                        self.assertEqual(check["stationary_s"], 2.0)

    @unittest.skipUnless(HAS_NUMPY and HAS_SCIPY and importlib.util.find_spec("PIL"),
                         "Gazebo reporting dependencies required")
    def test_gazebo_rescue_evaluation_feeds_dashboard(self):
        from evaluator_node import evaluate_run_offline
        from rescue_dashboard import _load_run_payload, build_html

        terrain = {"victims": [{"id": 8, "xy": [1.1, 2.0]}]}
        candidate = dict(id=1, mean_enu_m=[1.2, 2.0], views=3)
        report = dict(type="report", victim_id=1, xy_enu_m=[1.1, 2.0], time_s=1.9, cross_view=True)
        delivery = dict(type="delivery", victim_id=1, rover_xy_m=[1.0, 2.0], time_s=2.0)
        status = dict(status="MISSION_SUCCESS", events=[report, delivery], planner="igha_vctp",
                      detector="yolo", local_policy="neural", drive_start_s=0.0, end_time_s=2.0,
                      local_policy_stats=dict(policy="neural", decisions=dict(learner=10)))
        rows = [dict(time_s=i / 10, x=1.0 if i else 0.95, y=2.0, yaw_rad=0.0,
                     roll_deg=0.0, pitch_deg=0.0) for i in range(21)]
        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / "rover").mkdir()
            (run / "rover/rescue_status.json").write_text(json.dumps(status), encoding="utf-8")
            (run / "rover/telemetry.jsonl").write_text(
                json.dumps(dict(time_s=0.11, pose_xy=[1.0, 2.03])) + "\n", encoding="utf-8",
            )
            (run / "aerial_victims.json").write_text(json.dumps(dict(candidates=[candidate])), encoding="utf-8")
            route = [[0.95, 2.0], [1.0, 2.0]]
            (run / "route.json").write_text(json.dumps(dict(route_xy_m=route)), encoding="utf-8")
            obstacles = [dict(xy_enu_m=[1.0, 3.0], size_m=[0.4, 0.4, 0.4])]
            summary = evaluate_run_offline(run, terrain, mode="rescue", trajectory_rows=rows,
                                           spawned_obstacles=obstacles, target_deliveries=1)
            with (run / "evaluation/trajectory.csv").open(encoding="utf-8") as file:
                trajectory = list(csv.DictReader(file))
            self.assertEqual([float(row["speed_mps"]) for row in trajectory[:3]], [0.0, 0.5, 0.0])
            self.assertEqual(float(trajectory[1]["loc_error_m"]), 0.03)
            self.assertEqual(trajectory[-1]["loc_error_m"], "")
            self.assertEqual(summary["min_safety_margin_m"], 0.5)
            self.assertEqual(summary["j_avoid_integral"], summary["safety_smoothness"]["j_avoid_integral"])
            self.assertEqual(summary["total_rescue_duration_s"], 2.0)
            self.assertEqual(summary["deliveries"], [dict(track_id=1, true_distance_m=0.1,
                                                         valid=True, actual_drop_xy=[1.0, 2.0])])
            self.assertEqual(summary["aerial_candidates_audit"], [dict(candidate_id=1,
                             nearest_truth_victim_id=8, error_m=0.1, views=3)])

            payload = _load_run_payload(run, include_video_url=False)
            self.assertEqual(payload["evaluation"]["status"], "MISSION_SUCCESS")
            self.assertEqual(payload["local_policy"], status["local_policy_stats"])
            self.assertEqual(payload["routes_history"], [route])
            self.assertEqual(payload["telemetry"]["loc_err"][1], 0.03)
            self.assertIn('"nearest_truth_victim_id": 8', build_html(static_payload=payload))

    @unittest.skipUnless(HAS_NUMPY and importlib.util.find_spec("PIL"), "Gazebo reporting dependencies required")
    def test_legacy_gazebo_trajectory_loads_without_speed_column(self):
        from rescue_dashboard import _load_run_payload, discover_runs
        from safety_metrics import compute_run_safety_smoothness

        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / "evaluation").mkdir()
            (run / "rover").mkdir()
            (run / "rover/nav_status.json").write_text('{"local_policy":"rule"}', encoding="utf-8")
            header = "time_s,x,y,z,yaw_rad,roll_deg,pitch_deg\n"
            samples = "".join(f"{i / 10:.1f},{i / 20:.2f},0,0,0,0,0\n" for i in range(6))
            (run / "evaluation/trajectory.csv").write_text(header + samples, encoding="utf-8")

            metrics = compute_run_safety_smoothness(run)
            self.assertAlmostEqual(metrics["mean_speed_mps"], 5 * 0.5 / 6, places=4)
            payload = _load_run_payload(run)
            self.assertEqual(payload["telemetry"]["v"], [0.0] + [0.5] * 5)
            self.assertEqual(payload["local_policy"], {})
            with patch("rescue_dashboard.ROOT", run):
                self.assertEqual(discover_runs(), [])

    @unittest.skipUnless(HAS_NUMPY and HAS_SCIPY and importlib.util.find_spec("cv2"),
                         "Gazebo rover dependencies required")
    def test_gazebo_goal_route_uses_igha_start_recovery(self):
        import numpy as np
        from rover_nav_node import plan_goal_route
        from survey_map import FREE, Grid
        from vctp import FineTerrainSurface, VctpChecker

        bounds = [[0.0, 0.0], [8.0, 6.0]]
        coarse, fine = Grid.from_bounds(bounds, 0.5), Grid.from_bounds(bounds, 0.125)
        states = np.full(coarse.shape, FREE, dtype=np.int8)
        fine_z = np.zeros(fine.shape)
        fine_z[fine.cell((2.21, 3.0))] = 0.26
        vctp = VctpChecker(FineTerrainSurface(fine, fine_z, coarse, states))
        self.assertEqual(vctp.check_pose(2.0, 3.0, 0.0).status, "FAIL")

        result = plan_goal_route(coarse, states, {"slope_deg": np.zeros(coarse.shape)},
                                 [2.0, 3.0], [6.0, 3.0], 0.40, False, vctp=vctp)
        self.assertEqual(result["status"], "PLANNED")
        self.assertEqual(result["planner"], "igha_vctp")
        self.assertEqual(result["vctp_audit"]["fail_count"], 0)
        self.assertTrue(result["vctp_audit"]["start_recovered"])
        self.assertFalse(result["vctp_audit"]["entry_transition_verified"])
        self.assertFalse(result["vctp_audit"]["full_hard_verified"])
        self.assertEqual(result["vctp_audit"]["vetting_grade"], "RECOVERED_START_LIMITED")

    @unittest.skipUnless(HAS_NUMPY and HAS_SCIPY, "numpy and scipy required for evaluator")
    def test_evaluator_ignores_parking_platform_and_terrain_contacts(self):
        from evaluator_node import _is_obstacle_contact

        rover = "rover::chassis::collision"
        for ignored in ("terrain::body::tile_0_0", "rover_parking_platform::support::support"):
            with self.subTest(collision=ignored):
                self.assertFalse(_is_obstacle_contact(rover, ignored))
                self.assertFalse(_is_obstacle_contact(ignored, rover))
        self.assertTrue(_is_obstacle_contact(rover, "boulder::body::collision"))


@unittest.skipUnless(HAS_NUMPY, "numpy required for sensor adapter tests")
class GazeboRos2SensorAdaptersTest(unittest.TestCase):
    def test_survey_and_oblique_drone_pose_schedule(self):
        from rescue_d_environment import compute_survey_drone_pose, oblique_station_pose

        mission = {
            "flight": {
                "waypoints_xy_enu_m": [[0.0, 0.0], [10.0, 0.0]],
                "speed_mps": 2.0,
                "altitude_enu_m": 19.0,
            },
            "flight_end_s": 5.0,
        }
        xyz_mid, r, p, y = compute_survey_drone_pose(mission, None, 1.25)
        self.assertAlmostEqual(xyz_mid[0], 3.0, places=5)
        self.assertAlmostEqual(xyz_mid[2], 19.0, places=5)
        self.assertEqual((r, p), (0.0, 0.0))

        xyz_hold1, _, _, _ = compute_survey_drone_pose(mission, None, 1.55)
        xyz_hold2, _, _, _ = compute_survey_drone_pose(mission, None, 1.95)
        self.assertEqual(xyz_hold1, xyz_hold2)

        schedule = {
            "start_s": 6.0,
            "start_xyz_m": [10.0, 0.0, 19.0],
            "stations": [
                {"xyz_m": [14.0, 4.0, 17.0], "arrival_s": 8.0, "capture_s": 9.0,
                 "yaw_rad": 1.2, "pitch_rad": -0.45},
            ],
        }
        xyz_ob, r_ob, p_ob, y_ob = oblique_station_pose(schedule, 7.0)
        self.assertEqual(xyz_ob, [12.0, 2.0, 18.0])
        self.assertEqual((r_ob, p_ob, y_ob), (0.0, -0.45, 1.2))

    def test_navsat_enu_roundtrip_and_correlated_noise(self):
        import numpy as np
        from sensor_adapters import NavSatToEnu

        conv = NavSatToEnu(lat0_deg=31.2304, lon0_deg=121.4737, alt0_m=5.0, noise_std_m=0.0)
        target = np.array([23.5, -18.25, 19.0])
        lat, lon, alt = conv.enu_to_navsat(target)
        recovered = conv.convert(lat, lon, alt, apply_noise=False)
        np.testing.assert_allclose(recovered, target, atol=1e-6)

        noisy = NavSatToEnu(noise_std_m=0.04, noise_correlation=0.2, seed=42)
        samples = np.array([noisy.convert(0.0, 0.0, 0.0, apply_noise=True) for _ in range(500)])
        self.assertLess(float(np.abs(samples.mean(axis=0)).max()), 0.015)
        self.assertTrue(0.025 < float(samples.std(axis=0).mean()) < 0.055)

    def test_quaternion_and_rpy_roundtrip(self):
        import numpy as np
        from sensor_adapters import quat_xyzw_to_matrix, quat_xyzw_to_rpy, rpy_to_quat_xyzw

        r0, p0, y0 = 0.12, -0.35, 1.42
        q = rpy_to_quat_xyzw(r0, p0, y0)
        r1, p1, y1 = quat_xyzw_to_rpy(*q)
        self.assertAlmostEqual(r0, r1, places=6)
        self.assertAlmostEqual(p0, p1, places=6)
        self.assertAlmostEqual(y0, y1, places=6)
        mat = quat_xyzw_to_matrix(*q)
        np.testing.assert_allclose(mat @ mat.T, np.eye(3), atol=1e-6)

    def test_ros_image_depth_and_policy_rgbd_3ch_matches_4ch(self):
        import numpy as np
        from policy_features import encode_rgbd
        from sensor_adapters import ros_depth_to_meters, ros_image_to_bgr

        h, w = 24, 32
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[:, :, 0] = 180  # R
        rgb[:, :, 1] = 90   # G
        rgb[:, :, 2] = 30   # B
        bgr = ros_image_to_bgr(rgb.tobytes(), w, h, encoding="rgb8")
        self.assertEqual(tuple(bgr[0, 0]), (30, 90, 180))

        bgra = np.dstack([bgr, np.full((h, w), 255, dtype=np.uint8)])
        depth_raw = np.full((h, w), 2.5, dtype=np.float32)
        depth_raw[0, 0] = np.inf
        depth_raw[0, 1] = 0.0
        depth = ros_depth_to_meters(depth_raw.tobytes(), w, h, encoding="32FC1")
        self.assertTrue(np.isnan(depth[0, 0]) and np.isnan(depth[0, 1]))
        self.assertAlmostEqual(float(depth[5, 5]), 2.5, places=5)

        f_bgra = encode_rgbd(bgra.tobytes(), depth, encoding="bgra")
        f_rgb = encode_rgbd(rgb, depth, encoding="rgb8")
        f_bgr = encode_rgbd(bgr, depth, encoding="bgr8")
        np.testing.assert_allclose(f_rgb, f_bgra, atol=1e-6)
        np.testing.assert_allclose(f_bgr, f_bgra, atol=1e-6)

    def test_pointcloud2_decoding_and_wheel_averaging(self):
        import numpy as np
        from sensor_adapters import extract_wheel_positions_rad, ros_pointcloud2_to_xyz

        pts = [(1.5, -0.4, 0.25, 1.0, 1), (2.0, 0.8, 0.1, 1.0, 2)]
        blob = b"".join(struct.pack("<ffffH", *p) for p in pts)
        fields = [
            {"name": "x", "offset": 0, "datatype": 7},
            {"name": "y", "offset": 4, "datatype": 7},
            {"name": "z", "offset": 8, "datatype": 7},
            {"name": "intensity", "offset": 12, "datatype": 7},
            {"name": "ring", "offset": 16, "datatype": 4},
        ]
        xyz = ros_pointcloud2_to_xyz(blob, width=2, height=1, point_step=18, row_step=36, fields=fields)
        np.testing.assert_allclose(xyz, np.array([[1.5, -0.4, 0.25], [2.0, 0.8, 0.1]], dtype=np.float32))

        wheels = extract_wheel_positions_rad(
            ["front_left_wheel_joint", "rear_left_wheel_joint", "front_right_wheel_joint", "rear_right_wheel_joint"],
            [1.0, 1.2, 2.0, 2.4],
        )
        np.testing.assert_allclose(wheels, np.array([1.1, 2.2]))

    @unittest.skipUnless(HAS_SCIPY, "scipy required for route_tracker obstacle extraction")
    def test_pointcloud_and_ccw_laserscan_match_webots_lidar_obstacles(self):
        import numpy as np
        from route_tracker import extract_lidar_obstacles, extract_pointcloud_obstacles
        from survey_map import Grid

        grid = Grid((-10.0, -10.0), 0.5, (40, 40))
        ground_z = np.zeros((40, 40), dtype=float)
        pose_xyz = np.array([0.0, 0.0, 0.0])
        rpy = (0.0, 0.0, 0.0)

        # Place obstacle cluster at +X = 2.0 m, Y = 0.0 m (azimuth 0)
        n = 360
        cw_angles = np.linspace(math.pi, -math.pi, n, endpoint=False)
        ccw_angles = np.linspace(-math.pi, math.pi, n, endpoint=False)
        ranges_cw = np.full(n, np.inf)
        ranges_ccw = np.full(n, np.inf)
        for idx, a in enumerate(cw_angles):
            if abs(a) < 0.06:
                ranges_cw[idx] = 2.0
        for idx, a in enumerate(ccw_angles):
            if abs(a) < 0.06:
                ranges_ccw[idx] = 2.0

        b_cw, e_cw = extract_lidar_obstacles([ranges_cw], pose_xyz, rpy, grid, ground_z, elevations=(0.0,), azimuth_order="cw")
        b_ccw, e_ccw = extract_lidar_obstacles([ranges_ccw], pose_xyz, rpy, grid, ground_z, elevations=(0.0,), azimuth_order="ccw")
        pc_pts = np.array([[2.0 * math.cos(a), 2.0 * math.sin(a), 0.0] for a in ccw_angles if abs(a) < 0.06])
        b_pc, e_pc = extract_pointcloud_obstacles(pc_pts, pose_xyz, rpy, grid, ground_z)

        self.assertGreater(len(b_cw), 0)
        np.testing.assert_allclose(b_ccw.mean(axis=0), b_cw.mean(axis=0), atol=0.05)
        np.testing.assert_allclose(b_pc.mean(axis=0), b_cw.mean(axis=0), atol=0.05)
        np.testing.assert_allclose(e_pc.mean(axis=0), e_cw.mean(axis=0), atol=0.05)

    @unittest.skipUnless(HAS_SCIPY, "scipy required for RoverMissionCore")
    def test_rover_mission_core_depart_align_and_confirm_timeouts(self):
        import json
        import tempfile
        import numpy as np
        from rover_nav_node import RoverMissionCore
        from survey_map import FREE, Grid

        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            coarse = Grid.from_bounds([[0.0, 0.0], [10.0, 10.0]], 0.5)
            fine = Grid.from_bounds([[0.0, 0.0], [10.0, 10.0]], 0.125)
            states = np.full(coarse.shape, FREE, dtype=np.int8)
            np.savez(
                run_dir / "uav_map.npz",
                version=np.int32(1),
                frame="ENU",
                origin_xy_m=np.asarray(coarse.origin, dtype=np.float32),
                resolution_m=np.float32(coarse.resolution),
                states=states,
                ground_z_m=np.zeros(coarse.shape, dtype=np.float32),
                slope_deg=np.zeros(coarse.shape, dtype=np.float32),
                planning_cost=np.ones(coarse.shape, dtype=np.float32),
                fine_ground_z_m=np.zeros(fine.shape, dtype=np.float32),
                fine_resolution_m=np.float32(fine.resolution),
            )
            (run_dir / "map_config.json").write_text(json.dumps({
                "rover_radius_m": 0.40,
                "max_slope_deg": 18.0,
                "deployment_xy_enu_m": [2.0, 5.0],
            }), encoding="utf-8")
            (run_dir / "aerial_victims.json").write_text(json.dumps({
                "candidates": [{
                    "id": 1,
                    "mean_enu_m": [7.5, 5.0],
                    "covariance_enu": [[0.04, 0.0], [0.0, 0.04]],
                    "views": 4,
                    "mean_score": 0.72,
                    "max_score": 0.80,
                }]
            }), encoding="utf-8")

            core = RoverMissionCore(
                run_dir, mode="rescue", planner_mode="igha_vctp",
                local_policy="rule", detector_mode="surrogate_rgbd",
                max_victims=1, timeout_s=60.0, gps_noise_m=0.0,
            )
            # Start facing West (pi) when victim is straight East -> triggers DEPART_ALIGN.
            core.initialize(0.0, np.array([2.0, 5.0, 0.0]), (0.0, 0.0, math.pi))
            self.assertIsNotNone(core.depart_align_wp)

            # Codex P1 #2: Inject a live LiDAR obstacle at 0.33 m (< 0.36 m sweep threshold)
            # directly into step(); DEPART_ALIGN must abort cleanly and NOT command w=-0.75.
            lidar_close = np.array([[0.33, 0.0, 0.05]], dtype=float)
            v_cmd, w_cmd, finished = core.step(
                0.1, 0.1, np.array([2.0, 5.0, 0.0]), (0.0, 0.0, math.pi),
                np.array([0.0, 0.0]), lidar_xyz=lidar_close,
            )
            self.assertFalse(finished)
            self.assertEqual(v_cmd, 0.0)
            self.assertEqual(w_cmd, 0.0)
            self.assertIsNone(core.depart_align_wp)

            # On clear ground (no close obstacle), DEPART_ALIGN turns in place and clears once aligned.
            core.depart_align_wp = np.array([4.0, 5.0], dtype=float)
            core.depart_align_elapsed_s = 0.0
            v_cmd, w_cmd, finished = core.step(0.2, 0.1, np.array([2.0, 5.0, 0.0]), (0.0, 0.0, math.pi), np.array([0.0, 0.0]))
            self.assertFalse(finished)
            self.assertEqual(v_cmd, 0.0)
            self.assertGreater(abs(w_cmd), 0.1)

            v_cmd, w_cmd, finished = core.step(0.3, 0.1, np.array([2.0, 5.0, 0.0]), (0.0, 0.0, 0.05), np.array([0.0, 0.0]))
            self.assertIsNone(core.depart_align_wp)

            # Verify confirm_phase "turn" timeout transitions cleanly to "settle".
            core.confirm_phase = "turn"
            core.confirm_turn_elapsed_s = 4.95
            core.step(1.0, 0.1, np.array([6.0, 5.0, 0.0]), (0.0, 0.0, math.pi), np.array([0.0, 0.0]))
            self.assertEqual(core.confirm_phase, "settle")

            # Verify non-continuous settle resets confirm_settle_s when motion resumes (real wheel + yaw motion).
            core.confirm_settle_s = 1.5
            core.confirm_settle_elapsed_s = 1.5
            core.step(1.1, 0.1, np.array([6.014, 5.0, 0.0]), (0.0, 0.0, 0.02), np.array([0.16, 0.16]))
            self.assertEqual(core.confirm_settle_s, 0.0)

            # Codex P1 #1: Even with a valid onboard RGB-D confirmation injected, if settle times out
            # at 5.0 s while still moving (speed ~ 0.14 m/s, yaw_rate ~ 0.20 rad/s, settle = 0.0 s),
            # NEVER emit report/delivery or MISSION_SUCCESS; preserve cargo and log SETTLE_TIMEOUT_UNSTABLE.
            core.confirm_best = dict(
                confirmed=True,
                fused_xy_m=[7.5, 5.0],
                fused_cov_enu=[[0.02, 0.0], [0.0, 0.02]],
                rover_score=0.91,
                rover_detections=3,
            )
            core.confirm_settle_s = 0.0
            core.confirm_settle_elapsed_s = 4.95
            _, _, finished = core.step(2.0, 0.1, np.array([6.028, 5.0, 0.0]), (0.0, 0.0, 0.04), np.array([0.32, 0.32]))
            self.assertTrue(finished)
            self.assertEqual(len(core.completed_legs), 0)
            evt_types = [e["type"] for e in core.rescue_events]
            self.assertNotIn("report", evt_types)
            self.assertNotIn("delivery", evt_types)
            self.assertEqual(core.rescue_events[-1]["skip_reason"], "SETTLE_TIMEOUT_UNSTABLE")
            status_doc = json.loads((run_dir / "rover" / "rescue_status.json").read_text(encoding="utf-8"))
            self.assertNotEqual(status_doc["status"], "MISSION_SUCCESS")
            self.assertEqual(status_doc["delivered_count"], 0)
            if core.telemetry_file is not None:
                core.telemetry_file.close()

    @unittest.skipUnless(HAS_SCIPY, "scipy required for RoverMissionCore")
    def test_rover_mission_core_corroboration_gate_rejects_single_frame_and_accepts_two_fresh_frames(self):
        import json
        import tempfile
        import numpy as np
        from rover_nav_node import RoverMissionCore
        from survey_map import FREE, Grid

        class _MockDetector:
            def __init__(self, xy, score=0.82):
                self.xy = np.asarray(xy, dtype=float)
                self.score = float(score)

            def localize(self, bgr, depth, pose_2d, pose_cov, rp):
                return [dict(
                    mean=self.xy.copy(),
                    cov=np.diag([0.04, 0.04]),
                    score=self.score,
                    depth=float(np.linalg.norm(self.xy - pose_2d[:2])),
                    bbox=[120, 90, 180, 150],
                )]

        def _run_scenario(frame_stamps, target_xy, rover_xy, rover_yaw):
            with tempfile.TemporaryDirectory() as tmpdir:
                run_dir = Path(tmpdir)
                coarse = Grid.from_bounds([[0.0, 0.0], [10.0, 10.0]], 0.5)
                fine = Grid.from_bounds([[0.0, 0.0], [10.0, 10.0]], 0.125)
                states = np.full(coarse.shape, FREE, dtype=np.int8)
                np.savez(
                    run_dir / "uav_map.npz",
                    version=np.int32(1), frame="ENU",
                    origin_xy_m=np.asarray(coarse.origin, dtype=np.float32),
                    resolution_m=np.float32(coarse.resolution),
                    states=states,
                    ground_z_m=np.zeros(coarse.shape, dtype=np.float32),
                    slope_deg=np.zeros(coarse.shape, dtype=np.float32),
                    planning_cost=np.ones(coarse.shape, dtype=np.float32),
                    fine_ground_z_m=np.zeros(fine.shape, dtype=np.float32),
                    fine_resolution_m=np.float32(fine.resolution),
                )
                (run_dir / "map_config.json").write_text(json.dumps({
                    "rover_radius_m": 0.40, "max_slope_deg": 18.0, "deployment_xy_enu_m": [2.0, 5.0],
                }), encoding="utf-8")
                (run_dir / "aerial_victims.json").write_text(json.dumps({
                    "candidates": [{
                        "id": 1, "mean_enu_m": list(target_xy),
                        "covariance_enu": [[0.04, 0.0], [0.0, 0.04]],
                        "views": 5, "mean_score": 0.78, "max_score": 0.85,
                    }]
                }), encoding="utf-8")

                core = RoverMissionCore(
                    run_dir, mode="rescue", planner_mode="igha_vctp",
                    local_policy="rule", detector_mode="surrogate_rgbd",
                    max_victims=1, timeout_s=60.0, gps_noise_m=0.0,
                )
                core.onboard_detector = _MockDetector(target_xy, score=0.82)
                core.initialize(0.0, np.array([rover_xy[0], rover_xy[1], 0.0]), (0.0, 0.0, rover_yaw))
                core.confirm_sweep_offsets_deg = [0.0]
                core.confirm_reapproach_counts[1] = 1
                core.confirm_phase = "settle"
                core.confirm_settle_s = 0.0
                core.confirm_settle_elapsed_s = 0.0
                bgr = np.zeros((16, 16, 3), dtype=np.uint8)
                depth = np.full((16, 16), 1.3, dtype=np.float32)

                t = 10.0
                for idx in range(25):
                    t += 0.1
                    stamp = frame_stamps[min(idx, len(frame_stamps) - 1)]
                    _, _, done = core.step(
                        t, 0.1, np.array([rover_xy[0], rover_xy[1], 0.0]),
                        (0.0, 0.0, rover_yaw), np.array([0.0, 0.0]),
                        bgr=bgr, depth=depth, rgb_stamp_s=stamp, depth_stamp_s=stamp,
                        rgb_pose_xyz=np.array([rover_xy[0], rover_xy[1], 0.0]),
                        rgb_rpy=(0.0, 0.0, rover_yaw),
                    )
                    if done:
                        break
                if core.telemetry_file is not None:
                    core.telemetry_file.close()
                return core.completed_legs, core.rescue_events

        # Single repeated frame stamp -> only 1 distinct fresh hit -> INSUFFICIENT_CORROBORATION, 0 deliveries.
        legs_1, evts_1 = _run_scenario(
            [10.5] * 25, target_xy=(7.5, 5.0), rover_xy=(6.2, 5.0), rover_yaw=0.0,
        )
        self.assertEqual(len(legs_1), 0)
        self.assertIn("INSUFFICIENT_CORROBORATION", evts_1[-1]["skip_reason"])

        # Two+ distinct fresh stationary frames facing target -> valid confirmed delivery.
        legs_2, evts_2 = _run_scenario(
            [10.1 + 0.1 * i for i in range(25)], target_xy=(7.5, 5.0), rover_xy=(6.2, 5.0), rover_yaw=0.0,
        )
        self.assertEqual(len(legs_2), 1)
        self.assertEqual(legs_2[0]["status"], "DELIVERED")
        self.assertGreaterEqual(legs_2[0]["confirm_hits"], 2)

        # Target behind chassis (yaw=pi) even with fresh frames -> TARGET_OUT_OF_CAMERA_FOV, 0 deliveries.
        legs_fov, evts_fov = _run_scenario(
            [10.1 + 0.1 * i for i in range(25)], target_xy=(7.5, 5.0), rover_xy=(6.2, 5.0), rover_yaw=math.pi,
        )
        self.assertEqual(len(legs_fov), 0)
        self.assertEqual(evts_fov[-1]["skip_reason"], "TARGET_OUT_OF_CAMERA_FOV")

    @unittest.skipUnless(HAS_SCIPY, "scipy required for RoverMissionCore")
    def test_rover_mission_core_interframe_consistency_and_rgbd_sync_pairing(self):
        import json
        import tempfile
        import numpy as np
        from rover_nav_node import RoverMissionCore, pair_synced_rgbd_and_pose
        from survey_map import FREE, Grid

        # 1. Verify pair_synced_rgbd_and_pose selects pose at RGB acquisition time & pairs synced RGB+Depth.
        rgb_h = [(10.0, "rgb10"), (10.5, "rgb105")]
        dep_h = [(10.02, "dep10"), (10.51, "dep105")]
        pose_h = [
            (10.0, np.array([1.0, 2.0, 0.0]), (0.0, 0.0, 0.1)),
            (10.5, np.array([1.5, 2.0, 0.0]), (0.0, 0.0, 0.2)),
            (10.9, np.array([5.0, 5.0, 0.0]), (0.0, 0.0, 1.5)),  # newer callback pose must NOT overwrite 10.5
        ]
        paired = pair_synced_rgbd_and_pose(rgb_h, dep_h, pose_h, max_sync_skew_s=0.15, max_pose_skew_s=0.15)
        self.assertIsNotNone(paired)
        bgr_p, rs_p, dep_p, ds_p, p_xyz, p_rpy = paired
        self.assertEqual((bgr_p, rs_p, dep_p, ds_p), ("rgb105", 10.5, "dep105", 10.51))
        np.testing.assert_allclose(p_xyz, [1.5, 2.0, 0.0])
        self.assertAlmostEqual(p_rpy[2], 0.2)
        self.assertIsNone(pair_synced_rgbd_and_pose(rgb_h, dep_h, pose_h[-1:]))

        class _SeqDetector:
            def __init__(self, seq_xy):
                self.seq = [np.asarray(p, dtype=float) for p in seq_xy]
                self.i = 0

            def localize(self, bgr, depth, pose_2d, pose_cov, rp):
                pt = self.seq[min(self.i, len(self.seq) - 1)]
                self.i += 1
                return [dict(
                    mean=pt.copy(), cov=np.diag([0.04, 0.04]),
                    score=0.80, depth=float(np.linalg.norm(pt - pose_2d[:2])),
                    bbox=[120, 90, 180, 150],
                )]

        def _run_pairs(pairs, det_seq, target_xy=(7.5, 5.0), rover_xy=(6.0, 5.0),
                       has_capture_pose=True, verified_at=None):
            with tempfile.TemporaryDirectory() as tmpdir:
                run_dir = Path(tmpdir)
                coarse = Grid.from_bounds([[0.0, 0.0], [10.0, 10.0]], 0.5)
                fine = Grid.from_bounds([[0.0, 0.0], [10.0, 10.0]], 0.125)
                states = np.full(coarse.shape, FREE, dtype=np.int8)
                np.savez(
                    run_dir / "uav_map.npz",
                    version=np.int32(1), frame="ENU",
                    origin_xy_m=np.asarray(coarse.origin, dtype=np.float32),
                    resolution_m=np.float32(coarse.resolution),
                    states=states,
                    ground_z_m=np.zeros(coarse.shape, dtype=np.float32),
                    slope_deg=np.zeros(coarse.shape, dtype=np.float32),
                    planning_cost=np.ones(coarse.shape, dtype=np.float32),
                    fine_ground_z_m=np.zeros(fine.shape, dtype=np.float32),
                    fine_resolution_m=np.float32(fine.resolution),
                )
                (run_dir / "map_config.json").write_text(json.dumps({
                    "rover_radius_m": 0.40, "max_slope_deg": 18.0, "deployment_xy_enu_m": [2.0, 5.0],
                }), encoding="utf-8")
                (run_dir / "aerial_victims.json").write_text(json.dumps({
                    "candidates": [{
                        "id": 1, "mean_enu_m": list(target_xy),
                        "covariance_enu": [[0.04, 0.0], [0.0, 0.04]],
                        "views": 5, "mean_score": 0.78, "max_score": 0.85,
                    }]
                }), encoding="utf-8")

                core = RoverMissionCore(
                    run_dir, mode="rescue", planner_mode="igha_vctp",
                    local_policy="rule", detector_mode="surrogate_rgbd",
                    max_victims=1, timeout_s=60.0, gps_noise_m=0.0,
                )
                core.onboard_detector = _SeqDetector(det_seq)
                core.initialize(0.0, np.array([rover_xy[0], rover_xy[1], 0.0]), (0.0, 0.0, 0.0))
                core.confirm_phase = "settle"
                core.confirm_settle_s = 0.0
                core.confirm_settle_elapsed_s = 0.0
                if verified_at is not None:
                    core.controller.report.status = "ARRIVED"
                    core.current_leg["delivery_confirmation"] = dict(
                        time_s=verified_at, hits=2,
                        fused=dict(confirmed=True, fused_xy_m=list(target_xy), rover_score=0.86,
                                   fused_cov_enu=[[0.04, 0.0], [0.0, 0.04]]),
                    )
                bgr = np.zeros((16, 16, 3), dtype=np.uint8)
                depth = np.full((16, 16), 1.5, dtype=np.float32)

                for now_s, rs, ds in pairs:
                    _, _, done = core.step(
                        now_s, 0.1, np.array([rover_xy[0], rover_xy[1], 0.0]),
                        (0.0, 0.0, 0.0), np.array([0.0, 0.0]),
                        bgr=bgr, depth=depth, rgb_stamp_s=rs, depth_stamp_s=ds,
                        rgb_pose_xyz=(np.array([rover_xy[0], rover_xy[1], 0.0])
                                      if has_capture_pose else None),
                        rgb_rpy=(0.0, 0.0, 0.0) if has_capture_pose else None,
                    )
                    if done:
                        break
                if core.telemetry_file is not None:
                    core.telemetry_file.close()
                return core.completed_legs, core.rescue_events

        # 2a. Codex P1 #2 Negative: Two detections 1.04 m apart (both valid vs aerial target) -> REJECTED.
        seq_25 = [(10.1 + 0.1 * i, 10.1 + 0.1 * i, 10.1 + 0.1 * i) for i in range(25)]
        # Only feed 2 distinct frames during settle (at t=10.6 and t=10.8), keeping stamps frozen thereafter.
        two_pair_stream = [
            (10.1 + 0.1 * i,
             10.6 if i < 7 else 10.8,
             10.6 if i < 7 else 10.8)
            for i in range(25)
        ]
        legs_far, evts_far = _run_pairs(two_pair_stream, [(6.98, 5.0), (8.02, 5.0)])
        self.assertEqual(len(legs_far), 0)
        self.assertIn("INCONSISTENT_ONBOARD_HITS", evts_far[-1]["skip_reason"])

        # 2b. Codex P1 #2 Positive: Same person (0.12 m apart) across 2 distinct synced pairs -> DELIVERED.
        legs_same, evts_same = _run_pairs(two_pair_stream, [(7.44, 5.0), (7.56, 5.0)])
        self.assertEqual(len(legs_same), 1)
        self.assertEqual(legs_same[0]["status"], "DELIVERED")

        # 3a. Codex P1 #3 Double-count bug: Two RGB frames sharing ONE depth frame -> hits=1, 0 deliveries.
        shared_depth_stream = [
            (10.1 + 0.1 * i,
             10.6 if i < 7 else 10.8,
             10.6)  # depth stamp NEVER advances!
            for i in range(25)
        ]
        legs_sh, evts_sh = _run_pairs(shared_depth_stream, [(7.50, 5.0), (7.50, 5.0)])
        self.assertEqual(len(legs_sh), 0)
        self.assertIn("INSUFFICIENT_CORROBORATION", evts_sh[-1]["skip_reason"])

        # 3b. Codex P1 #3 Dropped valid frame bug: RGB 10.6 arrives before matching depth (depth=10.0 -> skew),
        #     then matching depth=10.6 arrives on next tick -> must NOT drop 10.6, then pair (10.8, 10.8) delivers!
        late_depth_stream = []
        for i in range(25):
            t = 10.1 + 0.1 * i
            if i < 5:
                late_depth_stream.append((t, 10.6, 10.0))  # RGB ahead, depth stale (skew 0.6s)
            elif i == 5:
                late_depth_stream.append((t, 10.6, 10.0))  # settle=0.6s: skew -> must NOT consume 10.6!
            elif i == 6:
                late_depth_stream.append((t, 10.6, 10.6))  # matching depth arrives -> valid hit #1!
            else:
                late_depth_stream.append((t, 10.8, 10.8))  # valid hit #2!
        legs_late, _ = _run_pairs(late_depth_stream, [(7.50, 5.0), (7.50, 5.0)])
        self.assertEqual(len(legs_late), 1)
        self.assertEqual(legs_late[0]["status"], "DELIVERED")

        positions = [(7.50, 5.0), (7.50, 5.0)]
        legs_no_pose, events_no_pose = _run_pairs(seq_25, positions, has_capture_pose=False)
        self.assertEqual(legs_no_pose, [])
        self.assertEqual(events_no_pose[-1]["skip_reason"], "CAPTURE_POSE_UNAVAILABLE")

        from unittest.mock import patch

        with (
            patch("rover_nav_node.plan_closer_delivery_reapproach", return_value=None) as closer,
            patch("rover_nav_node.plan_local_observation_approach", return_value=None),
        ):
            legs_outside, events_outside = _run_pairs(two_pair_stream, positions, rover_xy=(5.63, 5.0))
        closer.assert_called_once()
        self.assertEqual(legs_outside, [])
        self.assertEqual([event["type"] for event in events_outside], ["report", "DELIVERY_WITHHELD"])
        self.assertEqual(events_outside[-1]["reason"], "DELIVERY_DISTANCE_EXCEEDED")

        legs_recent, _ = _run_pairs(seq_25, positions, has_capture_pose=False, verified_at=8.0)
        self.assertEqual(len(legs_recent), 1)
        legs_old, _ = _run_pairs(seq_25, positions, has_capture_pose=False, verified_at=-40.0)
        self.assertEqual(legs_old, [])

    @unittest.skipUnless(HAS_SCIPY, "scipy required for RoverMissionCore and rescue_mission")
    def test_confirmation_yaw_sweep_sunken_los_and_unified_replan_goal(self):
        import json
        import tempfile
        import numpy as np
        from rescue_mission import select_victim_approach_point
        from local_policy import LocalPolicyExperiment
        from route_tracker import OnboardObstacleMap, RouteNavigationController, wrap_angle
        from rover_nav_node import RoverMissionCore
        from survey_map import BLOCKED, FREE, UNKNOWN, Grid
        from vctp import FineTerrainSurface, VctpChecker

        # 1. Unified replan terminal pose: controller.goal_xy must match audited route[-1].
        coarse = Grid.from_bounds([[0.0, 0.0], [10.0, 10.0]], 0.5)
        fine = Grid.from_bounds([[0.0, 0.0], [10.0, 10.0]], 0.125)
        states = np.full(coarse.shape, FREE, dtype=np.int8)
        fine_z = np.zeros(fine.shape, dtype=float)
        vctp = VctpChecker(FineTerrainSurface(fine, fine_z, coarse, states))
        omap = OnboardObstacleMap(coarse, states, np.zeros(coarse.shape), np.ones(coarse.shape), rover_radius_m=0.40)
        replan_order = []
        replan = omap.replan_with_audit

        def timed_replan(*args, **kwargs):
            replan_order.append("plan")
            return replan(*args, **kwargs)

        omap.replan_with_audit = timed_replan
        ctrl = RouteNavigationController(
            onboard_map=omap,
            initial_route_xy=[[2.0, 5.0], [8.0, 5.0]],
            goal_xy=[8.0, 5.0],
            goal_tolerance_m=0.28,
            vctp=vctp,
            before_replan=lambda: replan_order.append("stop"),
        )
        ctrl._current_yaw = 0.0
        obs = np.array([[5.0, 5.0]], dtype=float)
        omap.update(np.array([2.0, 5.0]), obs, np.empty((0, 2)))
        ok, _ = ctrl._attempt_replan(1.0, np.array([2.0, 5.0]), obs, "TEST_OBSTACLE")
        self.assertTrue(ok)
        self.assertEqual(replan_order, ["stop", "plan"])
        np.testing.assert_allclose(ctrl.goal_xy, ctrl.route_xy[-1], atol=1e-9)
        self.assertLessEqual(float(np.linalg.norm(ctrl.goal_xy - ctrl.original_goal_xy)), 0.22 + 1e-6)

        # 2. Sunken gully terrain-LOS approach selection: avoids protruding bank lip without truth access.
        g_states = np.full(coarse.shape, FREE, dtype=np.int8)
        g_fine_z = np.full(fine.shape, 2.0, dtype=float)
        g_surf_z = np.full(coarse.shape, 2.0, dtype=float)
        v_xy = np.array([5.0, 5.0])
        g_states[coarse.cell(v_xy)] = UNKNOWN
        g_surf_z[coarse.cell(v_xy)] = 0.85  # Victim 1.15 m down inside gully
        # Make north side (y > 5.2) keep high lip close to victim, while south side drops immediately into gully.
        for r in range(fine.shape[0]):
            for c in range(fine.shape[1]):
                xy = fine.center((r, c))
                if math.hypot(xy[0] - 5.0, xy[1] - 5.0) < 1.15 and xy[1] <= 5.15:
                    g_fine_z[r, c] = np.nan
                    g_states[coarse.cell(xy)] = UNKNOWN
                    g_surf_z[coarse.cell(xy)] = 0.85
        g_vctp = VctpChecker(FineTerrainSurface(fine, g_fine_z, coarse, g_states))
        plan_los = select_victim_approach_point(
            coarse, g_states, np.ones(coarse.shape), [5.0, 2.0], v_xy, 0.40,
            vctp=g_vctp, planner_mode="astar", surface_z_m=g_surf_z,
        )
        self.assertEqual(plan_los["status"], "PLANNED")
        self.assertTrue(plan_los.get("sunken_target"))
        self.assertLess(plan_los["approach_xy_m"][1], 5.0)
        plan_aligned = select_victim_approach_point(
            coarse, g_states, np.ones(coarse.shape), [5.0, 2.0], v_xy, 0.40,
            vctp=g_vctp, planner_mode="igha_vctp", surface_z_m=g_surf_z, allow_reverse=False,
        )
        self.assertEqual(plan_aligned["planner"], "astar_aligned_approach")
        self.assertTrue(plan_aligned["vctp_audit"]["all_passed"])
        prior, end = np.asarray(plan_aligned["route_xy_m"][-2:])
        np.testing.assert_allclose(end, plan_aligned["approach_xy_m"])
        a = math.atan2(*(end - prior)[::-1])
        b = math.atan2(*(v_xy - end)[::-1])
        self.assertAlmostEqual(wrap_angle(a - b), 0.0)

        # 3. Confirmation yaw sweep: 0 deg misses horizontal silhouette, +22 deg gets >=2 hits -> DELIVERED;
        #    empty grass gets NO_DETECTION on all sweeps -> 0 deliveries.
        class _AngleSensitiveDetector:
            def __init__(self, target_xy, hit_on_positive_offset=True):
                self.target_xy = np.asarray(target_xy, dtype=float)
                self.hit_on_positive_offset = hit_on_positive_offset

            def localize(self, bgr, depth, pose_2d, pose_cov, rp):
                base_yaw = math.atan2(self.target_xy[1] - pose_2d[1], self.target_xy[0] - pose_2d[0])
                off_deg = math.degrees(wrap_angle(pose_2d[2] - base_yaw))
                if self.hit_on_positive_offset and 14.0 <= off_deg <= 30.0:
                    return [dict(
                        mean=self.target_xy.copy(), cov=np.diag([0.04, 0.04]),
                        score=0.81, depth=float(np.linalg.norm(self.target_xy - pose_2d[:2])),
                        bbox=[80, 90, 180, 155],
                    )]
                return []

        def _run_sweep_case(hit_on_positive_offset):
            with tempfile.TemporaryDirectory() as tmpdir:
                run_dir = Path(tmpdir)
                np.savez(
                    run_dir / "uav_map.npz",
                    version=np.int32(1), frame="ENU",
                    origin_xy_m=np.asarray(coarse.origin, dtype=np.float32),
                    resolution_m=np.float32(coarse.resolution),
                    states=states,
                    ground_z_m=np.zeros(coarse.shape, dtype=np.float32),
                    slope_deg=np.zeros(coarse.shape, dtype=np.float32),
                    planning_cost=np.ones(coarse.shape, dtype=np.float32),
                    fine_ground_z_m=np.zeros(fine.shape, dtype=np.float32),
                    fine_resolution_m=np.float32(fine.resolution),
                )
                (run_dir / "map_config.json").write_text(json.dumps({
                    "rover_radius_m": 0.40, "max_slope_deg": 18.0, "deployment_xy_enu_m": [2.0, 5.0],
                }), encoding="utf-8")
                (run_dir / "aerial_victims.json").write_text(json.dumps({
                    "candidates": [{
                        "id": 11, "mean_enu_m": [7.5, 5.0],
                        "covariance_enu": [[0.04, 0.0], [0.0, 0.04]],
                        "views": 3, "mean_score": 0.72, "max_score": 0.80,
                    }]
                }), encoding="utf-8")
                core = RoverMissionCore(
                    run_dir, mode="rescue", planner_mode="astar",
                    local_policy="rule", detector_mode="surrogate_rgbd",
                    max_victims=1, timeout_s=20.0, gps_noise_m=0.0,
                )
                core.onboard_detector = _AngleSensitiveDetector([7.5, 5.0], hit_on_positive_offset)
                core.experiment = LocalPolicyExperiment("rule")
                core.initialize(0.0, np.array([6.15, 5.0, 0.0]), (0.0, 0.0, 0.0))
                leg = {**core.current_leg, "sunken_target": True}
                core._activate_rescue_leg(leg, [leg], np.array([6.15, 5.0]), 0.0)
                self.assertEqual(core.controller.goal_tolerance_m, 0.20)
                self.assertEqual(core.experiment.expert.goal_tolerance_m, 0.20)
                core.confirm_phase = "turn"
                core.confirm_sweep_idx = 0
                bgr = np.zeros((16, 16, 3), dtype=np.uint8)
                depth = np.full((16, 16), 1.35, dtype=np.float32)
                yaw = 0.0
                for step_i in range(120):
                    t = 1.0 + 0.1 * step_i
                    _, w_cmd, done = core.step(
                        t, 0.1, np.array([6.15, 5.0, 0.0]), (0.0, 0.0, yaw),
                        np.array([0.0, 0.0]), bgr=bgr, depth=depth,
                        rgb_stamp_s=t, depth_stamp_s=t,
                        rgb_pose_xyz=np.array([6.15, 5.0, 0.0]), rgb_rpy=(0.0, 0.0, yaw),
                    )
                    yaw = wrap_angle(yaw + 0.1 * w_cmd)
                    if done:
                        break
                if core.telemetry_file is not None:
                    core.telemetry_file.close()
                return core.completed_legs, core.rescue_events

        legs_pos, _ = _run_sweep_case(True)
        self.assertEqual(len(legs_pos), 1)
        self.assertEqual(legs_pos[0]["status"], "DELIVERED")

        legs_neg, evts_neg = _run_sweep_case(False)
        self.assertEqual(len(legs_neg), 0)
        self.assertNotIn("delivery", [e["type"] for e in evts_neg])
        self.assertEqual(evts_neg[-1]["skip_reason"], "NO_DETECTION")

    @unittest.skipUnless(HAS_NUMPY and HAS_SCIPY, "numpy and scipy required for perception test")
    def test_bimodal_gully_foreground_depth_localization(self):
        import numpy as np
        from perception import PersonDetector

        det = PersonDetector("surrogate_rgbd", ROOT, bias_std=0.10, view="ground")
        # Simulate a YOLO rectangular box where 60% of the inner region is a 2.50 m ravine wall
        # behind a gully victim's head (40% foreground pixels at 1.60 m).
        depth = np.full((240, 320), 2.50, dtype=np.float32)
        depth[216:235, 145:161] = 1.60  # foreground head cluster inside bbox [135, 208, 175, 239]
        det.detect = lambda bgr, dep: [([135, 208, 175, 239], 0.74, None)]

        res = det.localize(
            np.zeros((240, 320, 3), dtype=np.uint8),
            depth,
            pose=np.array([0.0, 0.0, 0.0]),
            pose_cov=np.diag([0.04 ** 2, 0.04 ** 2, 0.02 ** 2]),
            attitude=(0.0, 0.0),
        )
        self.assertEqual(len(res), 1)
        self.assertAlmostEqual(res[0]["depth"], 1.60, delta=0.05)
        self.assertLess(res[0]["depth_mad_m"], 0.05)
        self.assertLess(res[0]["mean"][0], 1.95)  # Must NOT jump to ~2.7 m background ravine!

    @unittest.skipUnless(HAS_NUMPY and HAS_SCIPY, "numpy and scipy required for start-anchor test")
    def test_confirm_turn_slope_hold_and_start_anchor_recovery(self):
        import json
        import math
        import tempfile
        import numpy as np
        from rescue_mission import select_victim_approach_point
        from rover_nav_node import RoverMissionCore
        from survey_map import BLOCKED, FREE, Grid

        grid = Grid(origin=np.array([-6.0, -6.0]), resolution=0.5, shape=(24, 24))
        states = np.full(grid.shape, FREE, dtype=np.int8)
        # Put a BLOCKED band along the south edge y < -2.0 so cells at y=-1.8125 are FREE
        # in the coarse grid yet outside the 0.40 m `usable_fine` clearance boundary.
        for r in range(grid.shape[0]):
            if grid.center((r, 0))[1] < -2.0:
                states[r, :] = BLOCKED
        planning_cost = np.ones(grid.shape, dtype=np.float32)

        # Start 0.25 m south of usable_fine on FREE ground -> must recover onto usable_fine.
        plan_free = select_victim_approach_point(
            grid, states, planning_cost,
            start_xy=np.array([0.0, -1.8125]),
            victim_xy=np.array([0.0, 2.0]),
            rover_radius_m=0.40,
            planner_mode="astar",
        )
        self.assertEqual(plan_free["status"], "PLANNED")
        self.assertGreaterEqual(len(plan_free["route_xy_m"]), 3)

        # Start inside BLOCKED band -> must NOT recover.
        plan_blocked = select_victim_approach_point(
            grid, states, planning_cost,
            start_xy=np.array([0.0, -2.75]),
            victim_xy=np.array([0.0, 2.0]),
            rover_radius_m=0.40,
            planner_mode="astar",
        )
        self.assertNotEqual(plan_blocked["status"], "PLANNED")

        # Verify confirm_turn applies opposite body-X position-hold when sliding forward downhill.
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            fine_shape = (grid.shape[0] * 4, grid.shape[1] * 4)
            np.savez(
                run_dir / "uav_map.npz",
                version=np.int32(1), frame="ENU",
                origin_xy_m=np.asarray(grid.origin, dtype=np.float32),
                resolution_m=np.float32(grid.resolution),
                states=states,
                ground_z_m=np.zeros(grid.shape, dtype=np.float32),
                slope_deg=np.zeros(grid.shape, dtype=np.float32),
                planning_cost=planning_cost,
                fine_ground_z_m=np.zeros(fine_shape, dtype=np.float32),
                fine_resolution_m=np.float32(grid.resolution / 4.0),
            )
            (run_dir / "map_config.json").write_text(json.dumps({
                "rover_radius_m": 0.40, "max_slope_deg": 18.0, "deployment_xy_enu_m": [0.0, 0.0],
            }), encoding="utf-8")
            (run_dir / "aerial_victims.json").write_text(json.dumps({
                "candidates": [{
                    "id": 2, "mean_enu_m": [-1.5, 0.0],
                    "covariance_enu": [[0.04, 0.0], [0.0, 0.04]],
                    "radius_95_m": 0.4, "views": 4, "mean_score": 0.7, "max_score": 0.8,
                }]
            }), encoding="utf-8")
            core = RoverMissionCore(
                run_dir, mode="rescue", planner_mode="astar", local_policy="rule",
                detector_mode="surrogate_rgbd", max_victims=1, timeout_s=60.0, gps_noise_m=0.0,
            )
            core.initialize(0.0, np.array([0.0, 0.0, 0.0]), (0.0, 0.0, -math.pi / 2.0))
            core.confirm_phase = "turn"
            core.confirm_sweep_idx = 0
            core.confirm_turn_elapsed_s = 0.0
            core.confirm_turn_anchor_xy = np.array([0.0, 0.0])
            # Facing south (-pi/2) and slid 0.08 m south (+0.08 m in body +X) -> v_hold must be negative!
            v_cmd, w_cmd, _ = core._step_rescue_confirm(
                now_s=1.0, dt=0.1,
                pose_xyz=np.array([0.0, -0.08, 0.0]),
                rpy_est=(0.0, 0.10, -math.pi / 2.0),
                bgr=None, depth=None,
            )
            self.assertLess(v_cmd, -0.05)
            self.assertLess(w_cmd, -0.55)
            if core.telemetry_file is not None:
                core.telemetry_file.close()

    @unittest.skipUnless(HAS_NUMPY and HAS_SCIPY, "numpy and scipy required for start-seg test")
    def test_route_needs_replan_keeps_verified_recovery_start_and_catches_blocked_start_seg(self):
        import numpy as np
        from route_tracker import OnboardObstacleMap
        from survey_map import BLOCKED, FREE, Grid

        grid = Grid(origin=np.array([-4.0, -4.0]), resolution=0.5, shape=(16, 16))
        states = np.full(grid.shape, FREE, dtype=np.int8)
        for r in range(grid.shape[0]):
            if grid.center((r, 0))[1] < -1.0:
                states[r, :] = BLOCKED
        om = OnboardObstacleMap(
            grid, states,
            ground_z_m=np.zeros(grid.shape, dtype=np.float32),
            planning_cost=np.ones(grid.shape, dtype=np.float32),
            rover_radius_m=0.40,
        )
        # Start pose sits 0.125 m south of usable_mask (FREE prior) with pts[1..] inside usable_mask.
        route = np.array([[0.0, -0.8125], [0.0, -0.4375], [0.0, 0.5625]], dtype=float)
        self.assertFalse(bool(om.usable_mask[om.fine_grid.cell(route[0])]))
        self.assertTrue(bool(om.usable_mask[om.fine_grid.cell(route[1])]))
        needs, reason = om.route_needs_replan(route, 0, route[0], np.empty((0, 2)))
        self.assertFalse(needs, f"Should not spuriously invalidate recovery pts[0]: {reason}")
        # Live obstacle sitting directly on pts[0]->pts[1] MUST still trigger replan.
        needs_obs, reason_obs = om.route_needs_replan(route, 0, route[0], np.array([[0.0, -0.62]]))
        self.assertTrue(needs_obs)
        self.assertIn("ROUTE_START_SEG_INVALIDATED", reason_obs)


if __name__ == "__main__":
    unittest.main()
