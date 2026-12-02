from pathlib import Path
import math
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for rel in ("controllers/uav_mapper", "controllers/uav_map_rover", "controllers/search_agent"):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from aerial_victims import AerialVictimTracker
from rescue_mission import (
    VICTIM_NO_RUNOVER_RADIUS_M,
    can_turn_in_place_safely,
    confirm_victim_onboard,
    evaluate_delivery_distance_margin,
    parse_confirm_sweep_angles_deg,
    plan_closer_delivery_reapproach,
    plan_next_victim,
    resolve_confirmation_outcome,
    select_victim_approach_point,
)
from route_tracker import OnboardObstacleMap
from survey_map import BLOCKED, FREE, Grid, UNKNOWN
from vctp import FineTerrainSurface, VctpChecker


class _FakeDetector:
    def __init__(self, detections):
        self._detections = detections

    def localize(self, bgr, depth, pose, pose_cov, attitude=(0.0, 0.0)):
        return list(self._detections)


class TestUavRescue(unittest.TestCase):
    def test_aerial_victim_tracker_clusters_and_filters_single_view(self):
        tracker = AerialVictimTracker(association_radius_m=1.8, min_score=0.35)
        cov = np.diag([0.25, 0.25])
        # Two detections of victim A near (10.0, 5.0)
        tracker.ingest_candidates(
            [dict(mean_enu=np.array([10.1, 4.9]), covariance_enu=cov, score=0.78, depth=18.5)],
            frame_index=1, timestamp_s=10.0, observer_xy=(9.0, 5.0), evidence_path="frames/001.jpg",
        )
        tracker.ingest_candidates(
            [dict(mean_enu=np.array([9.9, 5.1]), covariance_enu=cov, score=0.84, depth=18.4)],
            frame_index=2, timestamp_s=11.0, observer_xy=(11.0, 5.0), evidence_path="frames/002.jpg",
        )
        # One isolated false positive far away -> must be filtered out by min_views=2
        tracker.ingest_candidates(
            [dict(mean_enu=np.array([-5.0, -5.0]), covariance_enu=cov, score=0.71, depth=18.6)],
            frame_index=3, timestamp_s=12.0, observer_xy=(-5.0, -4.0), evidence_path="frames/003.jpg",
        )

        confirmed = tracker.export(min_views=2, high_score_single=0.95)
        self.assertEqual(len(confirmed), 1)
        cand = confirmed[0]
        self.assertEqual(cand["views"], 2)
        self.assertGreaterEqual(cand["mean_enu_m"][0], 9.9)
        self.assertLessEqual(cand["mean_enu_m"][0], 10.1)
        self.assertGreaterEqual(cand["mean_enu_m"][1], 4.9)
        self.assertLessEqual(cand["mean_enu_m"][1], 5.1)
        self.assertEqual(cand["evidence"], ["frames/001.jpg", "frames/002.jpg"])

    def test_select_victim_approach_point_respects_standoff_and_vctp(self):
        grid = Grid(origin=np.array([0.0, 0.0]), resolution=0.5, shape=(24, 24))
        states = np.full(grid.shape, FREE, dtype=np.int8)
        # Put an obstacle/victim footprint at (8.0, 6.0) so approach must stay outside it.
        states[grid.cell((8.0, 6.0))] = BLOCKED
        cost = np.ones(grid.shape, dtype=float)
        fine_grid = Grid(origin=grid.origin, resolution=0.125, shape=(grid.shape[0] * 4, grid.shape[1] * 4))
        fine_z = np.zeros(fine_grid.shape, dtype=float)
        vctp = VctpChecker(FineTerrainSurface(fine_grid, fine_z, grid, states))

        res = select_victim_approach_point(
            grid, states, cost,
            start_xy=(2.0, 6.0), victim_xy=(8.0, 6.0),
            rover_radius_m=0.40, vctp=vctp, planner_mode="igha_vctp",
        )
        self.assertEqual(res["status"], "PLANNED")
        self.assertEqual(res["planner"], "igha_vctp")
        self.assertGreaterEqual(res["standoff_m"], 0.80)
        self.assertLessEqual(res["standoff_m"], 1.58)
        # Approach yaw should point from approach_xy toward victim_xy.
        ax, ay = res["approach_xy_m"]
        expected_yaw = math.atan2(6.0 - ay, 8.0 - ax)
        self.assertAlmostEqual(res["approach_yaw_rad"], expected_yaw, places=3)
        self.assertEqual(res["vctp_audit"]["fail_count"], 0)

    def test_select_victim_approach_point_reports_no_approach_in_unknown_zone(self):
        grid = Grid(origin=np.array([0.0, 0.0]), resolution=0.5, shape=(20, 20))
        states = np.full(grid.shape, UNKNOWN, dtype=np.int8)
        states[2:6, 2:6] = FREE
        cost = np.ones(grid.shape, dtype=float)

        res = select_victim_approach_point(
            grid, states, cost,
            start_xy=(2.0, 2.0), victim_xy=(8.0, 8.0),
            rover_radius_m=0.40, vctp=None, planner_mode="astar",
        )
        self.assertEqual(res["status"], "NO_APPROACH")
        self.assertIn("dual_route", res)

    def test_plan_next_victim_picks_nearest_confirmed_reachable(self):
        grid = Grid(origin=np.array([0.0, 0.0]), resolution=0.5, shape=(28, 28))
        states = np.full(grid.shape, FREE, dtype=np.int8)
        # Wall off the far-right region with UNKNOWN so victim 3 is unreachable.
        states[:, 20:] = UNKNOWN
        cost = np.ones(grid.shape, dtype=float)

        candidates = [
            dict(id=1, mean_enu_m=[8.5, 6.0], covariance_enu=[[0.2, 0.0], [0.0, 0.2]]),
            dict(id=2, mean_enu_m=[4.5, 6.0], covariance_enu=[[0.2, 0.0], [0.0, 0.2]]),
            dict(id=3, mean_enu_m=[12.0, 6.0], covariance_enu=[[0.2, 0.0], [0.0, 0.2]]),
        ]
        chosen, all_plans = plan_next_victim(
            grid, states, cost, rover_xy=(2.0, 6.0), rover_yaw=0.0,
            remaining_victims=candidates, rover_radius_m=0.40, vctp=None, planner_mode="astar",
        )
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen["victim_candidate"]["id"], 2)
        statuses = {p["victim_candidate"]["id"]: p["status"] for p in all_plans}
        self.assertEqual(statuses[1], "PLANNED")
        self.assertEqual(statuses[2], "PLANNED")
        self.assertEqual(statuses[3], "NO_APPROACH")

    def test_confirm_victim_onboard_fuses_match_and_rejects_far_detection(self):
        prior_mean = [10.0, 5.0]
        prior_cov = [[0.25, 0.0], [0.0, 0.25]]
        good_det = _FakeDetector([
            dict(mean=np.array([10.12, 4.92]), cov=np.diag([0.09, 0.09]), score=0.86, depth=1.35)
        ])
        res = confirm_victim_onboard(
            good_det, None, None, pose_xy=(8.8, 5.0), yaw=0.0, roll=0.0, pitch=0.0,
            score_min=0.68, victim_mean_enu=prior_mean, victim_cov_enu=prior_cov,
        )
        self.assertTrue(res["confirmed"])
        self.assertGreater(res["fused_xy_m"][0], 10.0)
        self.assertLess(res["fused_xy_m"][0], 10.12)
        self.assertLess(np.linalg.det(res["fused_cov_enu"]), np.linalg.det(prior_cov))

        far_det = _FakeDetector([
            dict(mean=np.array([14.0, 5.0]), cov=np.diag([0.09, 0.09]), score=0.86, depth=5.2)
        ])
        res_far = confirm_victim_onboard(
            far_det, None, None, pose_xy=(8.8, 5.0), yaw=0.0, roll=0.0, pitch=0.0,
            score_min=0.68, victim_mean_enu=prior_mean, victim_cov_enu=prior_cov,
        )
        self.assertFalse(res_far["confirmed"])

    def test_person_detector_dual_view_yolo_routing(self):
        from perception import PersonDetector
        if not (ROOT / "models/yolo11n_victim.pt").is_file():
            self.skipTest("Fine-tuned aerial weights not present")
        air = PersonDetector("yolo", ROOT, max_depth=24.0)
        gnd = PersonDetector("yolo", ROOT, max_depth=8.0)
        self.assertEqual(air.view, "aerial")
        self.assertEqual(air.weights_path.name, "yolo11n_victim.pt")
        self.assertTrue(air.yolo_single_pass)
        self.assertEqual(gnd.view, "ground")
        self.assertEqual(gnd.weights_path.name, "yolo11n.pt")
        self.assertFalse(gnd.yolo_single_pass)

    def test_sample_random_victims_d_valid_and_reproducible(self):
        tools_dir = str(ROOT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        eval_dir = str(ROOT / "evaluation")
        if eval_dir not in sys.path:
            sys.path.insert(0, eval_dir)
        if not (ROOT / "evaluation/search/D.json").is_file():
            self.skipTest("D.json not built")
        import json
        from run_uav_rescue import sample_random_victims_d

        cfg = json.loads((ROOT / "config/scenes/uav_mapping_full_D.json").read_text(encoding="utf-8"))
        v1, _ = sample_random_victims_d(cfg, seed=42, count=3, random_clothing=True)
        v2, _ = sample_random_victims_d(cfg, seed=42, count=3, random_clothing=True)
        v3, _ = sample_random_victims_d(cfg, seed=99, count=3, random_clothing=True)
        self.assertEqual(v1, v2)
        self.assertNotEqual([v["xy"] for v in v1], [v["xy"] for v in v3])
        self.assertEqual(len(v1), 3)
        for v in v1:
            self.assertIsNotNone(v["shirt_rgb"])
            self.assertGreaterEqual(math.hypot(v["xy"][0] - (-18.0), v["xy"][1] - (-11.0)), 4.5)
        for i in range(len(v1)):
            for j in range(i + 1, len(v1)):
                self.assertGreaterEqual(math.dist(v1[i]["xy"], v1[j]["xy"]), 7.5)

    def test_victim_no_runover_exclusion_and_near_side_approach(self):
        grid = Grid(origin=np.array([0.0, 0.0]), resolution=0.5, shape=(32, 32))
        states = np.full(grid.shape, FREE, dtype=np.int8)
        cost = np.ones(grid.shape, dtype=float)
        fine_grid = Grid(origin=grid.origin, resolution=0.125, shape=(grid.shape[0] * 4, grid.shape[1] * 4))
        fine_z = np.zeros(fine_grid.shape, dtype=float)
        vctp = VctpChecker(FineTerrainSurface(fine_grid, fine_z, grid, states))

        victim_a = [6.0, 8.0]
        victim_b = [12.0, 8.0]
        # Approaching victim A from the west must choose a west-side approach point (x < 6.0).
        leg_a = select_victim_approach_point(
            grid, states, cost,
            start_xy=(2.0, 8.0), victim_xy=victim_a,
            rover_radius_m=0.35, vctp=vctp, planner_mode="igha_vctp",
            exclude_victims_xy=[victim_a, victim_b],
        )
        self.assertEqual(leg_a["status"], "PLANNED")
        self.assertLess(leg_a["approach_xy_m"][0], victim_a[0])
        self.assertGreaterEqual(leg_a["standoff_m"], 1.05)

        # Departing from the west of victim A toward victim B (due east) must route around victim A.
        leg_b = select_victim_approach_point(
            grid, states, cost,
            start_xy=leg_a["approach_xy_m"], victim_xy=victim_b,
            rover_radius_m=0.35, vctp=vctp, planner_mode="igha_vctp",
            exclude_victims_xy=[victim_a, victim_b],
        )
        self.assertEqual(leg_b["status"], "PLANNED")
        route_b = np.asarray(leg_b["route_xy_m"], dtype=float)
        min_dist_to_a = float(np.min(np.linalg.norm(route_b - np.asarray(victim_a), axis=1)))
        self.assertGreaterEqual(min_dist_to_a, 0.85)

        # Protected onboard victim zone must not be erased by empty/occluded observations.
        omap = OnboardObstacleMap(grid, states, np.zeros(grid.shape, dtype=float), cost, rover_radius_m=0.35)
        added = omap.mark_no_runover_zone(victim_a, radius_m=VICTIM_NO_RUNOVER_RADIUS_M, keep_clear_xy=leg_a["approach_xy_m"], keep_clear_radius_m=0.50)
        self.assertGreater(added, 0)
        empty = np.empty((0, 2), dtype=float)
        for _ in range(30):
            omap.update(leg_a["approach_xy_m"], empty, empty)
        self.assertTrue(omap.fine_onboard_blocked[omap.fine_grid.cell(victim_a)])

    def test_confirmation_gate_preserves_cargo_on_fake_candidate_and_binds_delivery_token(self):
        victim = dict(
            id=4, mean_enu_m=[3.58, 3.06], covariance_enu=[[0.07, 0.0], [0.0, 0.11]],
            views=2, max_score=0.515, radius_95_m=0.92, evidence=["frames/078.jpg"],
        )
        # 1) Unconfirmed fake candidate: zero deliveries, cargo preserved unchanged.
        miss = resolve_confirmation_outcome(
            victim, best_confirm=None, cargo_before=3, now_s=120.0,
            rover_est_xy=[2.4, 3.0], approach_xy=[2.25, 3.0],
            confirm_img_rel="rover/victim_04_confirm.jpg",
            attempt_logs=[dict(sweep_idx=0, reject_reason="NO_DETECTION", raw_max_score=None)],
        )
        self.assertFalse(miss["delivered"])
        self.assertEqual(miss["leg_status"], "UNVERIFIED_SKIP")
        self.assertEqual(miss["cargo_remaining"], 3)
        self.assertEqual([e["type"] for e in miss["events"]], ["unverified_report"])
        self.assertIsNone(miss["confirm_token"])

        # 2) Confirmed candidate: exactly 1 report + 1 delivery sharing confirm_token, cargo decremented by 1.
        good_det = _FakeDetector([
            dict(mean=np.array([3.62, 3.04]), cov=np.diag([0.05, 0.05]), score=0.72, depth=1.30)
        ])
        chk = confirm_victim_onboard(
            good_det, None, None, pose_xy=(2.3, 3.06), yaw=0.0, roll=0.0, pitch=0.0,
            score_min=0.35, victim_mean_enu=victim["mean_enu_m"], victim_cov_enu=victim["covariance_enu"],
            frame_age_s=0.05, stationary_s=0.6, radius_95_m=victim["radius_95_m"],
        )
        self.assertTrue(chk["confirmed"])
        self.assertEqual(chk["reject_reason"], "OK")
        hit = resolve_confirmation_outcome(
            victim, best_confirm=chk, cargo_before=3, now_s=125.0,
            rover_est_xy=[2.3, 3.06], approach_xy=[2.25, 3.0],
            confirm_img_rel="rover/victim_04_confirm.jpg",
        )
        self.assertTrue(hit["delivered"])
        self.assertEqual(hit["leg_status"], "DELIVERED")
        self.assertEqual(hit["cargo_remaining"], 2)
        self.assertEqual([e["type"] for e in hit["events"]], ["report", "delivery"])
        self.assertEqual(hit["events"][0]["confirm_token"], hit["events"][1]["confirm_token"])
        self.assertTrue(hit["events"][1]["onboard_confirmed"])

        # 3) Stale or unsettled frames must be rejected with explicit diagnostic reasons.
        stale = confirm_victim_onboard(
            good_det, None, None, pose_xy=(2.3, 3.06), yaw=0.0, roll=0.0, pitch=0.0,
            score_min=0.35, victim_mean_enu=victim["mean_enu_m"], victim_cov_enu=victim["covariance_enu"],
            frame_age_s=0.60, max_frame_age_s=0.30, stationary_s=0.8,
        )
        self.assertFalse(stale["confirmed"])
        self.assertEqual(stale["reject_reason"], "STALE_FRAME")
        unsettled = confirm_victim_onboard(
            good_det, None, None, pose_xy=(2.3, 3.06), yaw=0.0, roll=0.0, pitch=0.0,
            score_min=0.35, victim_mean_enu=victim["mean_enu_m"], victim_cov_enu=victim["covariance_enu"],
            frame_age_s=0.0, stationary_s=0.1, min_stationary_s=0.4,
        )
        self.assertFalse(unsettled["confirmed"])
        self.assertEqual(unsettled["reject_reason"], "NOT_SETTLED")

    def test_turn_sweep_safety_and_priority_tiers(self):
        grid = Grid(origin=np.array([0.0, 0.0]), resolution=0.5, shape=(24, 24))
        states = np.full(grid.shape, FREE, dtype=np.int8)
        cost = np.ones(grid.shape, dtype=float)
        fine_grid = Grid(origin=grid.origin, resolution=0.125, shape=(grid.shape[0] * 4, grid.shape[1] * 4))
        fine_z = np.zeros(fine_grid.shape, dtype=float)
        vctp = VctpChecker(FineTerrainSurface(fine_grid, fine_z, grid, states))
        omap = OnboardObstacleMap(grid, states, np.zeros(grid.shape), cost, rover_radius_m=0.40)

        ok, _ = can_turn_in_place_safely([4.0, 4.0], 0.0, 0.4, onboard_map=omap, vctp=vctp)
        self.assertTrue(ok)
        # Obstacle inside 0.36 m sweep circle must reject in-place turn.
        ok_obs, reason_obs = can_turn_in_place_safely(
            [4.0, 4.0], 0.0, 0.4, onboard_map=omap, obstacles_enu=np.array([[4.25, 4.0]]), vctp=vctp,
        )
        self.assertFalse(ok_obs)
        self.assertIn("SWEEP_OBSTACLE_TOO_CLOSE", reason_obs)
        # Victim inside 0.65 + 0.254 m corner envelope must reject in-place turn.
        ok_vic, reason_vic = can_turn_in_place_safely(
            [4.0, 4.0], 0.0, 0.4, onboard_map=omap, victim_zones_xy=[[4.80, 4.0]], vctp=vctp,
        )
        self.assertFalse(ok_vic)
        self.assertIn("SWEEP_VICTIM_ZONE_MARGIN", reason_vic)
        # Fine bump hit during yaw sweep must be caught by uncached VCTP sweep check.
        fine_z_bump = fine_z.copy()
        fine_z_bump[fine_grid.cell((4.20, 4.08))] = 0.28
        vctp_bump = VctpChecker(FineTerrainSurface(fine_grid, fine_z_bump, grid, states))
        ok_vctp, reason_vctp = can_turn_in_place_safely([4.0, 4.0], 0.0, 0.45, onboard_map=omap, vctp=vctp_bump)
        self.assertFalse(ok_vctp)
        self.assertIn("SWEEP_VCTP_", reason_vctp)

        # High-support multi-view candidate must be scheduled ahead of closer marginal 2-view clue.
        candidates = [
            dict(id=1, mean_enu_m=[8.5, 6.0], covariance_enu=[[0.2, 0.0], [0.0, 0.2]], views=10, max_score=0.72),
            dict(id=4, mean_enu_m=[4.5, 6.0], covariance_enu=[[0.2, 0.0], [0.0, 0.2]], views=2, max_score=0.515),
        ]
        chosen, _ = plan_next_victim(
            grid, states, cost, rover_xy=(2.0, 6.0), rover_yaw=0.0,
            remaining_victims=candidates, rover_radius_m=0.40, vctp=vctp, planner_mode="igha_vctp",
        )
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen["victim_candidate"]["id"], 1)
        self.assertEqual(parse_confirm_sweep_angles_deg("20,-20,35", max_sweeps=2), [20.0, -20.0])

    def test_astar_fallback_does_not_bypass_vctp_hard_vetting(self):
        grid = Grid(origin=np.array([0.0, 0.0]), resolution=0.5, shape=(24, 24))
        states = np.full(grid.shape, FREE, dtype=np.int8)
        cost = np.ones(grid.shape, dtype=float)
        fine_grid = Grid(origin=grid.origin, resolution=0.125, shape=(grid.shape[0] * 4, grid.shape[1] * 4))
        fine_z = np.zeros(fine_grid.shape, dtype=float)
        # Put a continuous steep ridge across x = 5.0 m in fine_z while coarse states remain FREE.
        c_ridge = fine_grid.cell((5.0, 6.0))[1]
        fine_z[:, c_ridge:c_ridge + 2] = 0.35
        vctp = VctpChecker(FineTerrainSurface(fine_grid, fine_z, grid, states))

        res = select_victim_approach_point(
            grid, states, cost,
            start_xy=(2.0, 6.0), victim_xy=(8.0, 6.0),
            rover_radius_m=0.40, vctp=vctp, planner_mode="igha_vctp",
        )
        self.assertEqual(res["status"], "NO_ROUTE")
        self.assertIn("VCTP", res["reason"])

    def test_pre_delivery_distance_margin_and_vctp_vetted_reapproach(self):
        # 1) Sensor-only margin check catches cliff-edge post-turn drift (> 1.50 m) without ground truth.
        victim = dict(
            id=1, mean_enu_m=[33.2096, -16.094], covariance_enu=[[0.0728, -0.006], [-0.006, 0.0931]],
            views=10, max_score=0.72, radius_95_m=0.75, evidence=["frames/017.jpg"],
        )
        confirm = dict(
            confirmed=True, fused_xy_m=[33.2726, -15.7719],
            fused_cov_enu=[[0.06, 0.0], [0.0, 0.07]], rover_score=0.42,
            association_dist_m=0.33, checked_yaw_rad=-0.95, standoff_m=1.635,
        )
        margin_far = evaluate_delivery_distance_margin(
            [32.326, -14.7182], victim["mean_enu_m"], confirm, aerial_cov_enu=victim["covariance_enu"],
        )
        self.assertFalse(margin_far["within_margin"])
        self.assertGreater(margin_far["d_conservative_m"], 1.60)
        margin_ok = evaluate_delivery_distance_margin(
            [32.45, -15.15], victim["mean_enu_m"], confirm, aerial_cov_enu=victim["covariance_enu"],
        )
        self.assertTrue(margin_ok["within_margin"])

        # 2) Margin violation (including 1.6686 m conservative estimate where true drop can exceed 1.80 m)
        #    without successful re-approach MUST preserve cargo & emit confirmed report only.
        margin_unmet = evaluate_delivery_distance_margin(
            [32.326, -14.7182], victim["mean_enu_m"], confirm, aerial_cov_enu=victim["covariance_enu"],
        )
        self.assertFalse(margin_unmet["within_margin"])
        vetoed = resolve_confirmation_outcome(
            victim, confirm, cargo_before=2, now_s=410.0,
            rover_est_xy=[32.326, -14.7182], approach_xy=[32.75, -14.75],
            confirm_img_rel="rover/victim_01_confirm.jpg",
            delivery_margin=margin_unmet,
        )
        self.assertFalse(vetoed["delivered"])
        self.assertEqual(vetoed["cargo_remaining"], 2)
        self.assertEqual(vetoed["leg_status"], "CONFIRMED_OUT_OF_DELIVERY_RANGE")
        self.assertEqual([e["type"] for e in vetoed["events"]], ["report"])

        # 3) VCTP-vetted re-approach finds a closer safe route on flat terrain, and refuses on steep ridge.
        grid = Grid(origin=np.array([0.0, 0.0]), resolution=0.5, shape=(24, 24))
        states = np.full(grid.shape, FREE, dtype=np.int8)
        cost = np.ones(grid.shape, dtype=float)
        fine_grid = Grid(origin=grid.origin, resolution=0.125, shape=(grid.shape[0] * 4, grid.shape[1] * 4))
        fine_z = np.zeros(fine_grid.shape, dtype=float)
        vctp_flat = VctpChecker(FineTerrainSurface(fine_grid, fine_z, grid, states))
        omap = OnboardObstacleMap(grid, states, np.zeros(grid.shape), cost, rover_radius_m=0.40)

        reapp_ok = plan_closer_delivery_reapproach(
            omap, pose_xy=[4.35, 6.0], yaw=0.0,
            aerial_xy=[6.0, 6.0], fused_xy=[5.95, 6.05], vctp=vctp_flat,
        )
        self.assertIsNotNone(reapp_ok)
        self.assertLessEqual(reapp_ok["expected_conservative_standoff_m"], 1.34)
        self.assertTrue(reapp_ok["vctp_audit"]["all_passed"])

        # Steep ledge between rover (4.35, 6.0) and closer ring must reject (zero unverified micro-moves).
        fine_z_ridge = np.zeros(fine_grid.shape, dtype=float)
        c_wall = fine_grid.cell((4.65, 6.0))[1]
        fine_z_ridge[:, c_wall:c_wall + 2] = 0.32
        vctp_ridge = VctpChecker(FineTerrainSurface(fine_grid, fine_z_ridge, grid, states))
        reapp_blocked = plan_closer_delivery_reapproach(
            omap, pose_xy=[4.35, 6.0], yaw=0.0,
            aerial_xy=[6.0, 6.0], fused_xy=[5.95, 6.05], vctp=vctp_ridge,
        )
        self.assertIsNone(reapp_blocked)

    def test_central_victim_sampling_and_narrow_corridor_igha(self):
        tools_dir = str(ROOT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        eval_dir = str(ROOT / "evaluation")
        if eval_dir not in sys.path:
            sys.path.insert(0, eval_dir)
        if not (ROOT / "evaluation/search/D.json").is_file():
            self.skipTest("D.json not built")
        import json
        from igha_star import plan_igha_star
        from run_uav_rescue import sample_random_victims_d

        cfg = json.loads((ROOT / "config/scenes/uav_mapping_full_D.json").read_text(encoding="utf-8"))
        victims, _ = sample_random_victims_d(cfg, seed=5, count=3, random_clothing=True, victim_zone="central")
        self.assertEqual(len(victims), 3)
        for v in victims:
            self.assertGreaterEqual(v["xy"][0], -4.0)
            self.assertLessEqual(v["xy"][0], 4.0)
            self.assertGreaterEqual(v["xy"][1], -6.5)
            self.assertLessEqual(v["xy"][1], 3.0)
        for i in range(len(victims)):
            for j in range(i + 1, len(victims)):
                self.assertGreaterEqual(math.dist(victims[i]["xy"], victims[j]["xy"]), 3.6)

        # Build a 1.0 m staircase gap (2 rows overlap -> coarse center_mask < 0.15 m seals it, fine IGHA* passes).
        grid = Grid(origin=np.array([0.0, 0.0]), resolution=0.5, shape=(24, 24))
        states = np.full(grid.shape, FREE, dtype=np.int8)
        states[:, 10:14] = BLOCKED
        states[8:11, 10:12] = FREE
        states[9:12, 12:14] = FREE
        fine_grid = Grid(origin=grid.origin, resolution=0.125, shape=(grid.shape[0] * 4, grid.shape[1] * 4))
        fine_z = np.zeros(fine_grid.shape, dtype=float)
        vctp = VctpChecker(FineTerrainSurface(fine_grid, fine_z, grid, states))
        res = plan_igha_star(grid, states, vctp, start_xy=(2.25, 4.75), goal_xy=(8.75, 5.25), rover_radius_m=0.40)
        self.assertEqual(res["status"], "PLANNED")
        self.assertEqual(res["vctp"]["fail_count"], 0)

        # Verify fine onboard obstacle overlay + excluded approach avoidance in select_victim_approach_point.
        cost = np.ones(grid.shape, dtype=float)
        base_plan = select_victim_approach_point(
            grid, states, cost, start_xy=(2.25, 4.75), victim_xy=(4.25, 4.75),
            rover_radius_m=0.35, vctp=vctp, planner_mode="igha_vctp",
        )
        self.assertEqual(base_plan["status"], "PLANNED")
        first_approach = base_plan["approach_xy_m"]
        extra_fine = np.zeros(fine_grid.shape, dtype=bool)
        r0, c0 = fine_grid.cell(first_approach)
        extra_fine[max(0, r0 - 1):r0 + 2, max(0, c0 - 1):c0 + 2] = True
        alt_plan = select_victim_approach_point(
            grid, states, cost, start_xy=(2.25, 4.75), victim_xy=(4.25, 4.75),
            rover_radius_m=0.35, vctp=vctp, planner_mode="igha_vctp",
            extra_fine_blocked=extra_fine, excluded_approaches=[first_approach],
        )
        self.assertEqual(alt_plan["status"], "PLANNED")
        self.assertGreaterEqual(math.dist(alt_plan["approach_xy_m"], first_approach), 0.85)

        # Verify bottleneck-aware plan_next_victim skips mouth victim when its zone corks off the corridor.
        from rescue_mission import plan_next_victim
        tgrid = Grid(origin=np.array([0.0, 0.0]), resolution=0.5, shape=(24, 24))
        tstates = np.full(tgrid.shape, BLOCKED, dtype=np.int8)
        tstates[10:15, 2:20] = FREE
        tstates[10, 10:13] = BLOCKED
        tstates[14, 10:13] = BLOCKED
        tfine = Grid(origin=tgrid.origin, resolution=0.125, shape=(tgrid.shape[0] * 4, tgrid.shape[1] * 4))
        textra = np.zeros(tfine.shape, dtype=bool)
        textra[44:45, 40:52] = True  # y=5.50..5.625 blocked in throat cols 10..12 -> 0.875m clear below row 13
        tvctp = VctpChecker(FineTerrainSurface(tfine, np.zeros(tfine.shape), tgrid, tstates))
        tcost = np.ones(tgrid.shape, dtype=float)
        v_mouth = dict(id=1, mean_enu_m=[5.25, 6.86])
        v_deep = dict(id=2, mean_enu_m=[8.75, 6.50])
        chosen_first, _ = plan_next_victim(
            tgrid, tstates, tcost, rover_xy=[1.75, 6.25], rover_yaw=0.0,
            remaining_victims=[v_mouth, v_deep], rover_radius_m=0.35,
            vctp=tvctp, planner_mode="igha_vctp", extra_fine_blocked=textra,
            excluded_approaches_by_vid={1: [[6.25, 6.25]]},
        )
        self.assertIsNotNone(chosen_first)
        self.assertEqual(chosen_first["victim_candidate"]["id"], 2)

    def test_unified_terminal_pose_and_strict_multiview_tiering_and_frame_dedup(self):
        from aerial_victims import AerialVictimTracker
        from rescue_mission import confirm_victim_onboard, plan_next_victim

        # 1. Per-frame deduplication in AerialVictimTracker: two boxes in frame 5 count as 1 view.
        tracker = AerialVictimTracker(association_radius_m=1.6, min_score=0.35)
        det = dict(mean_enu=[1.0, 2.0], covariance_enu=[[0.1, 0.0], [0.0, 0.1]], score=0.65, depth=15.0)
        tracker.ingest_candidates([det, dict(det, score=0.72)], frame_index=5, timestamp_s=5.0, observer_xy=[0.0, 0.0], evidence_path="f5.jpg")
        self.assertEqual(len(tracker.export(min_views=2)), 0)
        tracker.ingest_candidates([det], frame_index=6, timestamp_s=6.0, observer_xy=[3.0, 0.0], evidence_path="f6.jpg")
        exported = tracker.export(min_views=2)
        self.assertEqual(len(exported), 1)
        self.assertEqual(exported[0]["views"], 2)

        # 2. Unified audited terminal pose: route_xy_m[-1] == approach_xy_m (0.000 m mismatch < 0.28 m).
        grid = Grid(origin=np.array([0.0, 0.0]), resolution=0.5, shape=(24, 24))
        states = np.full(grid.shape, FREE, dtype=np.int8)
        cost = np.ones(grid.shape, dtype=float)
        fine_grid = Grid(origin=grid.origin, resolution=0.125, shape=(grid.shape[0] * 4, grid.shape[1] * 4))
        vctp = VctpChecker(FineTerrainSurface(fine_grid, np.zeros(fine_grid.shape), grid, states))

        plan = select_victim_approach_point(
            grid, states, cost, start_xy=(2.0, 6.0), victim_xy=(5.2, 6.0),
            rover_radius_m=0.40, vctp=vctp, planner_mode="igha_vctp", start_yaw=0.0,
        )
        self.assertEqual(plan["status"], "PLANNED")
        end_dist = math.dist(plan["route_xy_m"][-1], plan["approach_xy_m"])
        self.assertLessEqual(end_dist, 1e-6)

        # 3. Strict Tier-0 (views >= 3) beats closer high-score 2-hit false positives (#3/#4),
        #    while 2-hit real target (#11) is preserved in Tier-1 once Tier-0 is done.
        cands = [
            dict(id=1, mean_enu_m=[9.0, 6.0], covariance_enu=[[0.2, 0.0], [0.0, 0.2]], views=9, max_score=0.74),
            dict(id=3, mean_enu_m=[3.8, 6.0], covariance_enu=[[0.2, 0.0], [0.0, 0.2]], views=2, max_score=0.66),
            dict(id=11, mean_enu_m=[8.2, 7.5], covariance_enu=[[0.2, 0.0], [0.0, 0.2]], views=2, max_score=0.54),
        ]
        chosen, _ = plan_next_victim(
            grid, states, cost, rover_xy=(2.0, 6.0), rover_yaw=0.0,
            remaining_victims=cands, rover_radius_m=0.40, vctp=vctp, planner_mode="igha_vctp",
        )
        self.assertEqual(chosen["victim_candidate"]["id"], 1)
        # Once Tier-0 (#1) is complete and rover is near (8.0, 6.0), 2-hit #11 is dispatched ahead of far #3.
        chosen_t1, _ = plan_next_victim(
            grid, states, cost, rover_xy=(8.0, 6.0), rover_yaw=0.0,
            remaining_victims=[cands[1], cands[2]], rover_radius_m=0.40, vctp=vctp, planner_mode="igha_vctp",
        )
        self.assertEqual(chosen_t1["victim_candidate"]["id"], 11)

        # 4. Codex #3 geometric counterexample: target 156.1 deg behind chassis with bogus forward detection.
        class _DummyDet:
            def __init__(self, dets):
                self._dets = dets
            def localize(self, bgr, depth, pose_2d, pose_cov, rp):
                return self._dets

        bogus_fwd = [dict(
            mean=np.array([1.0 + 0.812, 1.0]), cov=np.diag([0.04, 0.04]),
            score=0.3849, depth=0.812, bbox=[100, 100, 140, 140],
        )]
        # Target 156.1 deg behind rover heading (yaw=0 -> target at (-0.299, +0.132) relative to rover).
        res_behind = confirm_victim_onboard(
            _DummyDet(bogus_fwd), np.zeros((4, 4, 3), dtype=np.uint8), np.ones((4, 4), dtype=np.float32),
            pose_xy=[1.0, 1.0], yaw=0.0, roll=0.0, pitch=0.0, score_min=0.35,
            victim_mean_enu=[1.0 - 0.299, 1.0 + 0.132], victim_cov_enu=[[0.2, 0.0], [0.0, 0.2]],
            camera_fov_rad=math.pi / 2.0,
        )
        self.assertFalse(res_behind["confirmed"])
        self.assertEqual(res_behind["reject_reason"], "TARGET_OUT_OF_CAMERA_FOV")

        # RGB-D timestamp skew must reject.
        res_skew = confirm_victim_onboard(
            _DummyDet(bogus_fwd), np.zeros((4, 4, 3), dtype=np.uint8), np.ones((4, 4), dtype=np.float32),
            pose_xy=[1.0, 1.0], yaw=0.0, roll=0.0, pitch=0.0, score_min=0.35,
            victim_mean_enu=[2.2, 1.0], victim_cov_enu=[[0.2, 0.0], [0.0, 0.2]],
            rgb_depth_skew_s=0.40,
        )
        self.assertFalse(res_skew["confirmed"])
        self.assertEqual(res_skew["reject_reason"], "RGBD_TIMESTAMP_SKEW")

        # Bearing mismatch inside FOV (target at +30 deg, det at -25 deg -> 55 deg mismatch) must reject.
        det_right = [dict(
            mean=np.array([1.0 + 1.2 * math.cos(-0.44), 1.0 + 1.2 * math.sin(-0.44)]),
            cov=np.diag([0.04, 0.04]), score=0.75, depth=1.2, bbox=[100, 100, 140, 140],
        )]
        res_mis = confirm_victim_onboard(
            _DummyDet(det_right), np.zeros((4, 4, 3), dtype=np.uint8), np.ones((4, 4), dtype=np.float32),
            pose_xy=[1.0, 1.0], yaw=0.0, roll=0.0, pitch=0.0, score_min=0.35,
            victim_mean_enu=[1.0 + 1.2 * math.cos(0.52), 1.0 + 1.2 * math.sin(0.52)],
            victim_cov_enu=[[0.2, 0.0], [0.0, 0.2]],
        )
        self.assertFalse(res_mis["confirmed"])
        self.assertEqual(res_mis["reject_reason"], "BEARING_OR_DEPTH_MISMATCH")

        # 5. Codex P2 #4: multi-box frame where closer box fails bearing check but 2nd box passes all checks.
        target_multi = np.array([2.2, 1.0])
        bad_closer = dict(
            mean=np.array([1.75, 1.60]),  # dist to target=0.75m, bearing=+0.67 rad (>0.45 rad)
            cov=np.diag([0.04, 0.04]), score=0.78, depth=0.96, bbox=[50, 50, 90, 90],
        )
        good_second = dict(
            mean=np.array([2.95, 1.05]),  # dist to target=0.752m (slightly farther), bearing=+0.025 rad, range_err=0.75m
            cov=np.diag([0.04, 0.04]), score=0.72, depth=1.95, bbox=[120, 90, 160, 140],
        )
        res_multi = confirm_victim_onboard(
            _DummyDet([bad_closer, good_second]),
            np.zeros((4, 4, 3), dtype=np.uint8), np.ones((4, 4), dtype=np.float32),
            pose_xy=[1.0, 1.0], yaw=0.0, roll=0.0, pitch=0.0, score_min=0.35,
            victim_mean_enu=target_multi, victim_cov_enu=[[0.2, 0.0], [0.0, 0.2]],
        )
        self.assertTrue(res_multi["confirmed"])
        self.assertAlmostEqual(res_multi["rover_mean_enu_m"][0], 2.95, places=3)

        # 6. Codex P1 #1: Onboard Tier-2 IGHA* replan must land strictly inside tracker goal_tol_m (<= 0.22 m < 0.28 m).
        from route_tracker import OnboardObstacleMap
        r_grid = Grid(origin=np.array([0.0, 0.0]), resolution=0.5, shape=(24, 24))
        r_states = np.full(r_grid.shape, FREE, dtype=np.int8)
        r_fine = Grid(origin=r_grid.origin, resolution=0.125, shape=(r_grid.shape[0] * 4, r_grid.shape[1] * 4))
        r_fz = np.zeros(r_fine.shape, dtype=float)
        # Put a VCTP rock right across the direct A* corridor so replan_with_audit invokes Tier-2 IGHA*.
        rr_f, cc_f = np.indices(r_fine.shape)
        fx_f = r_fine.origin[0] + (cc_f + 0.5) * r_fine.resolution
        fy_f = r_fine.origin[1] + (rr_f + 0.5) * r_fine.resolution
        r_fz[np.hypot(fx_f - 5.0, fy_f - 6.0) <= 0.35] = 0.22
        r_vctp = VctpChecker(FineTerrainSurface(r_fine, r_fz, r_grid, r_states))
        omap = OnboardObstacleMap(r_grid, r_states, np.zeros(r_grid.shape), np.ones(r_grid.shape), rover_radius_m=0.40)
        replan_goal = np.array([8.10, 6.00])
        route_rep, detail_rep, meta_rep = omap.replan_with_audit(
            np.array([2.0, 6.0]), replan_goal, vctp=r_vctp, start_yaw=0.0, max_vctp_retries=1, goal_tol_m=0.22,
        )
        self.assertIsNotNone(route_rep)
        self.assertLessEqual(float(np.linalg.norm(route_rep[-1] - replan_goal)), 0.22 + 1e-6)
        self.assertLess(float(np.linalg.norm(route_rep[-1] - replan_goal)), 0.28)


if __name__ == "__main__":
    unittest.main()
