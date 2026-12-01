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


if __name__ == "__main__":
    unittest.main()
