"""Unit tests for Traversing Mars dual-route, DUCPP refinement, VCTP, and IGHA*."""
from pathlib import Path
import math
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for name in ("uav_mapper", "uav_map_rover"):
    sys.path.insert(0, str(ROOT / "controllers" / name))

from grid_route import plan_dual
from igha_star import plan_igha_star
from survey_map import BLOCKED, FREE, UNKNOWN, Grid, compose_fine_ground, despike_fine_ground
from survey_refinement import select_patches_density, select_patches_route_value
from vctp import FineTerrainSurface, VctpChecker


class GlobalPlanningMethodsTests(unittest.TestCase):
    def test_traversing_mars_detects_shortcut_and_reachability_segments(self):
        grid = Grid.from_bounds([[0.0, 0.0], [16.0, 12.0]], 0.5)
        states = np.full(grid.shape, FREE, dtype=np.int8)
        # Put an UNKNOWN strip cutting across the middle (rows 0..16), forcing conservative detour far north.
        states[:16, 14:18] = UNKNOWN
        start = grid.center((6, 4))
        goal = grid.center((6, 26))

        dual = plan_dual(grid, states, start, goal, radius=0.40)
        self.assertEqual(dual["conservative_status"], "PLANNED")
        self.assertEqual(dual["optimistic_status"], "PLANNED")
        self.assertFalse(dual["changes_reachability"])
        self.assertGreater(dual["potential_saving_m"], 4.0)
        self.assertGreater(dual["corridor_unknown_cell_count"], 0)
        self.assertGreaterEqual(len(dual["unconfirmed_segments"]), 1)

        # Now surround goal with UNKNOWN so conservative fails while optimistic succeeds.
        states[:, 14:18] = UNKNOWN
        dual_reach = plan_dual(grid, states, start, goal, radius=0.40)
        self.assertEqual(dual_reach["conservative_status"], "NO_ROUTE")
        self.assertEqual(dual_reach["optimistic_status"], "PLANNED")
        self.assertTrue(dual_reach["changes_reachability"])

    def test_ducpp_selects_route_corridor_over_unrelated_dense_unknown_blob(self):
        grid = Grid.from_bounds([[0.0, 0.0], [20.0, 20.0]], 0.5)
        states = np.full(grid.shape, FREE, dtype=np.int8)
        # Goal 1 straight east has a huge irrelevant unknown blob to its south-east,
        # while Goal 2 straight north is blocked from conservative reachability by a small unknown band.
        states[4:14, 16:28] = UNKNOWN  # large irrelevant dense blob
        states[18:22, :] = UNKNOWN  # thin unknown band blocking north goal reachability
        layers = dict(
            states=states,
            ground_z_m=np.where(states == FREE, 1.0, np.nan),
            observed_views=np.full(grid.shape, 4, dtype=np.uint16),
            planning_cost=np.where(states == FREE, 1.0, np.nan),
        )
        settings = dict(
            deployment_xy_enu_m=[5.25, 5.25],
            rover_radius_m=0.40,
            max_slope_deg=18,
            route_goals=[
                {"id": "east", "label": "east", "xy_enu_m": [14.75, 2.25]},
                {"id": "north_blocked", "label": "north", "xy_enu_m": [5.25, 16.25]},
            ],
            refinement=dict(strategy="route_value", patch_count=1, patch_radius_m=2.5),
        )
        rv_patches, duals = select_patches_route_value(grid, layers, settings)
        self.assertEqual(len(rv_patches), 1)
        # DUCPP must target the unknown band blocking north_blocked (near x=5.25, y=10.0), not the east blob.
        px, py = rv_patches[0]["xy_m"]
        self.assertLess(abs(px - 5.25), 3.0)
        self.assertLess(abs(py - 10.0), 3.0)
        self.assertIn("north_blocked", rv_patches[0]["target_goals"])
        self.assertTrue(any(d["changes_reachability"] for d in duals))

        dens_patches, _ = select_patches_density(grid, layers, settings)
        self.assertEqual(len(dens_patches), 1)

    def test_vctp_checks_pitch_roll_belly_clearance_twist_and_unknown_evidence(self):
        coarse = Grid.from_bounds([[0.0, 0.0], [6.0, 6.0]], 0.5)
        fine = Grid.from_bounds([[0.0, 0.0], [6.0, 6.0]], 0.125)
        states = np.full(coarse.shape, FREE, dtype=np.int8)
        rows, cols = np.indices(fine.shape)
        x = fine.origin[0] + (cols + 0.5) * fine.resolution
        y = fine.origin[1] + (rows + 0.5) * fine.resolution

        # 1. Gentle 8 deg pitch slope -> PASS
        gentle_z = x * math.tan(math.radians(8.0))
        vctp = VctpChecker(FineTerrainSurface(fine, gentle_z, coarse, states))
        r_ok = vctp.check_pose(3.0, 3.0, 0.0)
        self.assertEqual(r_ok.status, "PASS")
        self.assertAlmostEqual(abs(r_ok.pitch_deg), 8.0, delta=0.5)

        # 2. Steep 22 deg pitch slope -> FAIL(EXCESSIVE_PITCH)
        steep_z = x * math.tan(math.radians(22.0))
        r_pitch = VctpChecker(FineTerrainSurface(fine, steep_z, coarse, states)).check_pose(3.0, 3.0, 0.0)
        self.assertEqual(r_pitch.status, "FAIL")
        self.assertIn("EXCESSIVE_PITCH", r_pitch.reason)

        # 3. Steep 19 deg lateral roll -> FAIL(EXCESSIVE_ROLL)
        roll_z = y * math.tan(math.radians(19.0))
        r_roll = VctpChecker(FineTerrainSurface(fine, roll_z, coarse, states)).check_pose(3.0, 3.0, 0.0)
        self.assertEqual(r_roll.status, "FAIL")
        self.assertIn("EXCESSIVE_ROLL", r_roll.reason)

        # 4. Small 0.14 m rock directly under chassis belly -> FAIL(BELLY_CLEARANCE)
        rock_z = np.zeros(fine.shape)
        rc = fine.cell((3.0, 3.0))
        rock_z[rc[0] - 1:rc[0] + 1, rc[1] - 1:rc[1] + 1] = 0.14
        r_belly = VctpChecker(FineTerrainSurface(fine, rock_z, coarse, states)).check_pose(3.0, 3.0, 0.0)
        self.assertEqual(r_belly.status, "FAIL")
        self.assertIn("BELLY_CLEARANCE", r_belly.reason)

        # 5. Missing ground evidence under one wheel -> UNKNOWN
        unk_states = states.copy()
        unk_states[coarse.cell((3.2, 3.2))] = UNKNOWN
        r_unk = VctpChecker(FineTerrainSurface(fine, np.zeros(fine.shape), coarse, unk_states)).check_pose(3.0, 3.0, 0.0)
        self.assertEqual(r_unk.status, "UNKNOWN")
        self.assertEqual(r_unk.reason, "INSUFFICIENT_GROUND_EVIDENCE")

    def test_igha_star_avoids_vctp_rock_and_outputs_heading_aware_waypoints(self):
        coarse = Grid.from_bounds([[0.0, 0.0], [10.0, 8.0]], 0.5)
        fine = Grid.from_bounds([[0.0, 0.0], [10.0, 8.0]], 0.125)
        states = np.full(coarse.shape, FREE, dtype=np.int8)
        fine_z = np.zeros(fine.shape, dtype=float)
        # Put a 0.18 m tall rock patch right on the straight line between start and goal.
        rr, cc = np.indices(fine.shape)
        x = fine.origin[0] + (cc + 0.5) * fine.resolution
        y = fine.origin[1] + (rr + 0.5) * fine.resolution
        fine_z[np.hypot(x - 5.0, y - 4.0) <= 0.40] = 0.18

        vctp = VctpChecker(FineTerrainSurface(fine, fine_z, coarse, states))
        # Start facing West (pi) when goal is East -> must execute skid-steer turn + bypass rock.
        res = plan_igha_star(
            coarse, states, vctp,
            start_xy=[1.75, 4.0], goal_xy=[8.25, 4.0],
            rover_radius_m=0.40, start_yaw=math.pi,
        )
        self.assertEqual(res["status"], "PLANNED")
        self.assertEqual(res["vctp"]["pass_rate"], 1.0)
        self.assertEqual(res["vctp"]["fail_count"], 0)
        self.assertEqual(res["vctp"]["unknown_count"], 0)
        self.assertGreater(res["stats"]["turn_in_place_count"], 0)
        # Verify route bypassed the (5.0, 4.0) rock cleanly.
        pts = np.asarray(res["route_xy_m"])
        self.assertGreater(float(np.min(np.linalg.norm(pts - [5.0, 4.0], axis=1))), 0.35)

    def test_despike_fine_ground_removes_fog_jitter_while_preserving_slopes_rocks_and_unknown(self):
        import tempfile

        # 1. Reproduce exact 7x7 foggy depth jitter patch observed at (-20.94, +2.94) on a ~12.8 deg slope.
        fog_patch = np.array([
            [0.932, 0.973, 0.938, 0.993, 0.951, 1.020, 0.990],
            [0.975, 0.985, 0.966, 1.033, 1.013, 1.009, 1.086],
            [1.005, 0.981, 0.995, 1.000, 1.019, 1.026, 1.077],
            [1.048, 1.015, 1.079, 1.057, 1.056, 1.062, 1.070],
            [1.064, 1.088, 1.064, 1.072, 1.124, 1.162, 1.090],
            [1.090, 1.148, 1.141, 1.108, 1.135, 1.112, 1.133],
            [1.105, 1.120, 1.127, 1.113, 1.120, 1.131, 1.166],
        ], dtype=float)
        coarse_p = Grid((0.0, 0.0), 0.5, (4, 4))
        fine_p = Grid((0.0, 0.0), 0.125, (16, 16))
        states_p = np.full(coarse_p.shape, FREE, dtype=np.int8)
        raw_fz = np.full(fine_p.shape, np.nan)
        raw_fz[4:11, 4:11] = fog_patch
        clean_fz_1x = despike_fine_ground(raw_fz)
        clean_fz_2x = despike_fine_ground(clean_fz_1x)

        cx, cy = fine_p.center((7, 7))
        vctp_raw = VctpChecker(FineTerrainSurface(fine_p, raw_fz, coarse_p, states_p))
        vctp_1x = VctpChecker(FineTerrainSurface(fine_p, clean_fz_1x, coarse_p, states_p))
        vctp_2x = VctpChecker(FineTerrainSurface(fine_p, clean_fz_2x, coarse_p, states_p))
        raw_fails, c1_fails, c2_fails = 0, 0, 0
        for dy in np.linspace(-0.20, 0.20, 9):
            for dx in np.linspace(-0.15, 0.15, 7):
                if vctp_raw.check_pose(cx + dx, cy + dy, math.pi / 2).status != "PASS":
                    raw_fails += 1
                if vctp_1x.check_pose(cx + dx, cy + dy, math.pi / 2).status != "PASS":
                    c1_fails += 1
                if vctp_2x.check_pose(cx + dx, cy + dy, math.pi / 2).status != "PASS":
                    c2_fails += 1
        self.assertGreater(raw_fails, 0)
        self.assertEqual(c1_fails, 0)
        self.assertEqual(c2_fails, 0)

        # 2. Exact planar preservation (8 deg gentle, 22 deg steep pitch, 19 deg steep roll) + UNKNOWN border.
        coarse = Grid.from_bounds([[0.0, 0.0], [6.0, 6.0]], 0.5)
        fine = Grid.from_bounds([[0.0, 0.0], [6.0, 6.0]], 0.125)
        states = np.full(coarse.shape, FREE, dtype=np.int8)
        rr, cc = np.indices(fine.shape)
        x = fine.origin[0] + (cc + 0.5) * fine.resolution
        y = fine.origin[1] + (rr + 0.5) * fine.resolution

        steep_pitch = x * math.tan(math.radians(22.0))
        steep_pitch_out = despike_fine_ground(despike_fine_ground(steep_pitch))
        np.testing.assert_allclose(steep_pitch_out, steep_pitch, atol=1e-5)
        r_p = VctpChecker(FineTerrainSurface(fine, steep_pitch_out, coarse, states)).check_pose(3.0, 3.0, 0.0)
        self.assertEqual(r_p.status, "FAIL")
        self.assertIn("EXCESSIVE_PITCH", r_p.reason)

        steep_roll = y * math.tan(math.radians(19.0))
        steep_roll_out = despike_fine_ground(despike_fine_ground(steep_roll))
        np.testing.assert_allclose(steep_roll_out, steep_roll, atol=1e-5)
        r_r = VctpChecker(FineTerrainSurface(fine, steep_roll_out, coarse, states)).check_pose(3.0, 3.0, 0.0)
        self.assertEqual(r_r.status, "FAIL")
        self.assertIn("EXCESSIVE_ROLL", r_r.reason)

        # 3. Preserve real >=2x2 belly rocks (0.10 m and 0.14 m), tall 1x1 rock (0.14 m), and 0.12 m step.
        rc = fine.cell((3.0, 3.0))
        for rock_h in (0.10, 0.14):
            rock_z = np.zeros(fine.shape, dtype=float)
            rock_z[rc[0] - 1:rc[0] + 1, rc[1] - 1:rc[1] + 1] = rock_h
            rock_out = despike_fine_ground(despike_fine_ground(rock_z))
            self.assertAlmostEqual(float(rock_out.max()), rock_h, places=4)
            r_rock = VctpChecker(FineTerrainSurface(fine, rock_out, coarse, states)).check_pose(3.0, 3.0, 0.0)
            self.assertEqual(r_rock.status, "FAIL")
            self.assertIn("BELLY_CLEARANCE", r_rock.reason)

        tall_1x1 = np.zeros(fine.shape, dtype=float)
        tall_1x1[rc] = 0.14
        tall_1x1_out = despike_fine_ground(despike_fine_ground(tall_1x1))
        self.assertAlmostEqual(float(tall_1x1_out[rc]), 0.14, places=4)

        step_z = np.where(x >= 3.0, 0.12, 0.0)
        step_out = despike_fine_ground(despike_fine_ground(step_z))
        self.assertAlmostEqual(float(step_out[24, 25] - step_out[24, 23]), 0.12, places=4)

        # 4. UNKNOWN / NaN cells must remain strictly NaN and adjacent slopes unbiased.
        border_z = steep_pitch.copy()
        border_z[:, 24:] = np.nan
        border_out = despike_fine_ground(despike_fine_ground(border_z))
        self.assertTrue(np.all(np.isnan(border_out[:, 24:])))
        np.testing.assert_allclose(border_out[:, :24], border_z[:, :24], atol=1e-5)

        # 5. End-to-end FineTerrainSurface.from_uav_map + IGHA* on a saved noisy 12 deg corridor map.
        c_cor = Grid.from_bounds([[0.0, 0.0], [10.0, 6.0]], 0.5)
        f_cor = Grid.from_bounds([[0.0, 0.0], [10.0, 6.0]], 0.125)
        st_cor = np.full(c_cor.shape, FREE, dtype=np.int8)
        cr, cc_ = np.indices(c_cor.shape)
        cx_c = c_cor.origin[0] + (cc_ + 0.5) * c_cor.resolution
        fr, fc_ = np.indices(f_cor.shape)
        fx_c = f_cor.origin[0] + (fc_ + 0.5) * f_cor.resolution
        coarse_gz = (cx_c * math.tan(math.radians(12.5))).astype(np.float32)
        rng = np.random.default_rng(7)
        noisy_fz = (fx_c * math.tan(math.radians(12.5)) + rng.uniform(-0.045, 0.045, size=f_cor.shape)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = Path(tmpdir) / "uav_map.npz"
            np.savez(
                npz_path,
                origin_xy_m=np.asarray(c_cor.origin, dtype=np.float32),
                resolution_m=np.float32(c_cor.resolution),
                states=st_cor,
                ground_z_m=coarse_gz,
                fine_ground_z_m=noisy_fz,
                fine_resolution_m=np.float32(f_cor.resolution),
            )
            fs = FineTerrainSurface.from_uav_map(npz_path)
            res = plan_igha_star(
                c_cor, st_cor, VctpChecker(fs),
                start_xy=[1.5, 3.0], goal_xy=[8.5, 3.0],
                rover_radius_m=0.40, start_yaw=0.0,
            )
            self.assertEqual(res["status"], "PLANNED")
            self.assertTrue(res["vctp"]["all_passed"])
            self.assertTrue(res["vctp"]["dense_all_passed"])

        # 6. Multi-view consistent single-cell 0.10 m protrusion (Codex P1 counterexample):
        #    compose_fine_ground -> save uav_map.npz -> FineTerrainSurface.from_uav_map -> VCTP
        #    must preserve the bump and reject with FAIL / BELLY_CLEARANCE(0.100m).
        for bump_h in (0.10, 0.08):
            view = np.zeros(fine.shape, dtype=np.float32)
            view[rc] = bump_h
            fused_fine = compose_fine_ground(
                coarse, [view.copy(), view.copy(), view.copy()],
                states, np.zeros(coarse.shape, dtype=np.float32), subdiv=4,
            )
            self.assertAlmostEqual(float(fused_fine[rc]), bump_h, places=4)
            with tempfile.TemporaryDirectory() as tmpdir:
                npz_path = Path(tmpdir) / "uav_map.npz"
                np.savez(
                    npz_path,
                    origin_xy_m=np.asarray(coarse.origin, dtype=np.float32),
                    resolution_m=np.float32(coarse.resolution),
                    states=states,
                    ground_z_m=np.zeros(coarse.shape, dtype=np.float32),
                    fine_ground_z_m=fused_fine,
                    fine_resolution_m=np.float32(fine.resolution),
                )
                fs_loaded = FineTerrainSurface.from_uav_map(npz_path)
                vctp_loaded = VctpChecker(fs_loaded)
                bx, by = fine.center(rc)
                r_single = vctp_loaded.check_pose(bx, by, 0.0)
                self.assertEqual(r_single.status, "FAIL")
                self.assertIn("BELLY_CLEARANCE", r_single.reason)
                r_batch = vctp_loaded.check_poses_batch([bx], [by], [0.0])
                self.assertTrue(bool(r_batch["is_fail"][0]))
                self.assertGreaterEqual(float(r_batch["max_belly_protrusion_m"][0]), bump_h - 1e-4)

    def test_igha_star_distinguishes_budget_exhaustion_from_blocked_corridor(self):
        coarse = Grid.from_bounds([[0.0, 0.0], [12.0, 8.0]], 0.5)
        fine = Grid.from_bounds([[0.0, 0.0], [12.0, 8.0]], 0.125)
        states = np.full(coarse.shape, FREE, dtype=np.int8)
        # Put a wide U-shaped barrier requiring a real detour around y > 6.5 m.
        states[2:12, 11:13] = BLOCKED
        fine_z = np.zeros(fine.shape, dtype=float)
        vctp = VctpChecker(FineTerrainSurface(fine, fine_z, coarse, states))

        # Tight expansion budget must report IGHA_EXPANSION_BUDGET_EXHAUSTED, not blocked corridor.
        res_tight = plan_igha_star(
            coarse, states, vctp,
            start_xy=[2.0, 3.5], goal_xy=[9.5, 3.5],
            rover_radius_m=0.40, start_yaw=0.0, max_expansions=40,
        )
        self.assertEqual(res_tight["status"], "NO_ROUTE")
        self.assertTrue(res_tight["budget_exhausted"])
        self.assertIn("IGHA_EXPANSION_BUDGET_EXHAUSTED", res_tight["reason"])

        # Default budget (35,000) solves the detour cleanly with full dense VCTP audit passing.
        res_default = plan_igha_star(
            coarse, states, vctp,
            start_xy=[2.0, 3.5], goal_xy=[9.5, 3.5],
            rover_radius_m=0.40, start_yaw=0.0,
        )
        self.assertEqual(res_default["status"], "PLANNED")
        self.assertTrue(res_default["vctp"]["dense_all_passed"])

        # A genuinely sealed VCTP wall (24 deg slope across the whole width) must report blocked, not budget.
        rr, cc = np.indices(fine.shape)
        x = fine.origin[0] + (cc + 0.5) * fine.resolution
        wall_z = np.where((x >= 5.5) & (x <= 6.5), (x - 5.5) * math.tan(math.radians(24.0)), 0.0)
        wall_z = np.where(x > 6.5, 1.0 * math.tan(math.radians(24.0)), wall_z)
        states_open = np.full(coarse.shape, FREE, dtype=np.int8)
        vctp_wall = VctpChecker(FineTerrainSurface(fine, wall_z, coarse, states_open))
        res_wall = plan_igha_star(
            coarse, states_open, vctp_wall,
            start_xy=[2.0, 4.0], goal_xy=[9.5, 4.0],
            rover_radius_m=0.40, start_yaw=0.0, max_expansions=35000,
        )
        self.assertEqual(res_wall["status"], "NO_ROUTE")
        self.assertFalse(res_wall["budget_exhausted"])
        self.assertIn("VCTP_BLOCKED_OR_UNKNOWN_CORRIDOR", res_wall["reason"])


if __name__ == "__main__":
    unittest.main()
