"""Safe approach-point selection and onboard RGB-D confirmation for detected victims.

Consumes ONLY sensor-derived aerial victim candidates (`aerial_victims.json`),
the UAV traversability map (`uav_map.npz`), and onboard rover sensors.
Zero access to simulator ground truth.
"""
from itertools import permutations
from pathlib import Path
import math
import os
import sys

import numpy as np
from scipy.ndimage import label as _nd_label

from grid_route import center_mask, plan, plan_dual
from igha_star import fine_clearance_mask, plan_igha_star
from route_tracker import OnboardObstacleMap, _astar_on_mask, wrap_angle
from survey_map import BLOCKED, FREE

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "controllers/search_agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "controllers/search_agent"))
from perception import covariance_intersection

VICTIM_NO_RUNOVER_RADIUS_M = 0.65
ROVER_HALF_DIAGONAL_M = 0.254  # hypot(0.150, 0.205) wheel corner envelope
TURN_SWEEP_CLEARANCE_RADIUS_M = 0.36
DEFAULT_IDEAL_STANDOFF_M = 1.40
DEFAULT_SWEEP_ANGLES_DEG = (22.0, -22.0)
DELIVERY_TOLERANCE_M = 1.80
DEFAULT_DELIVERY_MARGIN_M = 0.30
DELIVERY_HARD_LIMIT_MARGIN_M = 0.12


def configured_ideal_standoff_m(default: float = DEFAULT_IDEAL_STANDOFF_M) -> float:
    raw = os.environ.get("UAV_RESCUE_IDEAL_STANDOFF_M")
    if raw is None or not raw.strip():
        return float(default)
    val = float(raw)
    return float(np.clip(val, 0.95, 1.55))


def parse_confirm_sweep_angles_deg(raw: str | None = None, max_sweeps: int = 2) -> list[float]:
    """Parse configurable onboard confirmation yaw-sweep offsets (degrees), capped at `max_sweeps`."""
    text = os.environ.get("UAV_RESCUE_SWEEP_ANGLES_DEG") if raw is None else raw
    if text is None or not str(text).strip():
        return list(DEFAULT_SWEEP_ANGLES_DEG[:max_sweeps])
    out = []
    for tok in str(text).split(","):
        tok = tok.strip()
        if not tok:
            continue
        ang = float(tok)
        if abs(ang) > 1e-3:
            out.append(float(np.clip(ang, -45.0, 45.0)))
        if len(out) >= max_sweeps:
            break
    return out


def _mask_victims_on_states(grid, states, exclude_victims_xy, rover_radius_m,
                            exclusion_radius_m=0.60, start_xy=None,
                            active_victim_xy=None, active_exclusion_radius_m=0.62):
    """Return a copy of coarse `states` with detected victim footprints marked BLOCKED.

    Uses a tighter radius around `active_victim_xy` so `center_mask` does not double-inflate
    beyond comfortable delivery standoff, while keeping full `exclusion_radius_m` for others.
    Preserves usability of `start_xy` if the rover is already parked near a victim so
    departure legs route smoothly around the victim's body without driving over them.
    """
    planning_states = np.asarray(states, dtype=np.int8).copy()
    if not exclude_victims_xy:
        return planning_states

    orig_usable = center_mask(grid, states, rover_radius_m)
    victim_centers = [np.asarray(v[:2], dtype=float) for v in exclude_victims_xy]
    active_xy = None if active_victim_xy is None else np.asarray(active_victim_xy[:2], dtype=float)
    victim_cells = {grid.cell(vxy) for vxy in victim_centers}

    for vxy in victim_centers:
        is_active = active_xy is not None and float(np.linalg.norm(vxy - active_xy)) <= 0.10
        rad = active_exclusion_radius_m if is_active else exclusion_radius_m
        pad = max(1, math.ceil(rad / grid.resolution))
        r0, c0 = grid.cell(vxy)
        for dr in range(-pad, pad + 1):
            for dc in range(-pad, pad + 1):
                cell = (r0 + dr, c0 + dc)
                if not grid.contains(cell):
                    continue
                if float(np.linalg.norm(grid.center(cell) - vxy)) <= rad:
                    planning_states[cell] = BLOCKED

    if start_xy is not None:
        sxy = np.asarray(start_xy[:2], dtype=float)
        scell = grid.cell(sxy)
        fine_grid, orig_fine_usable = fine_clearance_mask(grid, states, rover_radius_m, subdiv=4)
        sfcell = fine_grid.cell(sxy)
        start_was_usable = (
            (grid.contains(scell) and orig_usable[scell])
            or (fine_grid.contains(sfcell) and orig_fine_usable[sfcell])
        )
        if start_was_usable:
            usable_now = center_mask(grid, planning_states, rover_radius_m)
            _, fine_usable_now = fine_clearance_mask(grid, planning_states, rover_radius_m, subdiv=4)
            now_ok = (
                (grid.contains(scell) and usable_now[scell])
                or (fine_grid.contains(sfcell) and fine_usable_now[sfcell])
            )
            if not now_ok:
                # Carve back only immediate neighbors of `start_xy` that are NOT a victim center cell.
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nb = (scell[0] + dr, scell[1] + dc)
                        if not grid.contains(nb) or nb in victim_cells:
                            continue
                        if states[nb] == FREE and planning_states[nb] == BLOCKED:
                            planning_states[nb] = FREE
    return planning_states


def _prepare_extra_fine_blocked(grid, extra_fine_blocked, start_xy, subdiv=4, clear_radius_m=0.48):
    """Copy fine onboard obstacle overlay and clear a tight bubble around start_xy."""
    if extra_fine_blocked is None:
        return None
    arr = np.asarray(extra_fine_blocked, dtype=bool).copy()
    if start_xy is None or arr.ndim != 2:
        return arr
    fine_res = grid.resolution / float(subdiv)
    sxy = np.asarray(start_xy[:2], dtype=float)
    c0 = int(math.floor((sxy[0] - grid.origin[0]) / fine_res))
    r0 = int(math.floor((sxy[1] - grid.origin[1]) / fine_res))
    pad = max(1, math.ceil(clear_radius_m / fine_res))
    for dr in range(-pad, pad + 1):
        for dc in range(-pad, pad + 1):
            rr, cc = r0 + dr, c0 + dc
            if 0 <= rr < arr.shape[0] and 0 <= cc < arr.shape[1] and arr[rr, cc]:
                cx = grid.origin[0] + (cc + 0.5) * fine_res
                cy = grid.origin[1] + (rr + 0.5) * fine_res
                if math.hypot(cx - sxy[0], cy - sxy[1]) <= clear_radius_m:
                    arr[rr, cc] = False
    return arr


def _prior_elevation_m(xy, grid, vctp=None, surface_z_m=None):
    """Sample sensor-derived prior terrain/surface height at `xy` (zero truth access)."""
    if vctp is not None:
        val = float(vctp.surface.sample_z(np.array([[float(xy[0]), float(xy[1])]], dtype=float))[0])
        if math.isfinite(val):
            return val
    if surface_z_m is not None:
        cell = grid.cell(xy)
        if grid.contains(cell):
            val = float(surface_z_m[cell])
            if math.isfinite(val):
                return val
    return None


def _terrain_los_penalty(app_xy, victim_xy, victim_z, grid, vctp=None, surface_z_m=None):
    """Compute sensor-only 3D camera line-of-sight & bank-lip occlusion penalty."""
    if victim_z is None or (vctp is None and surface_z_m is None):
        return 0.0
    app_z = _prior_elevation_m(app_xy, grid, vctp=vctp, surface_z_m=surface_z_m)
    if app_z is None:
        return 0.0
    standoff = max(0.30, float(np.linalg.norm(app_xy - victim_xy)))
    dz_drop = float(app_z - victim_z)
    cam_z = float(app_z) + 0.30
    tgt_z = float(victim_z) + 0.18
    depr_deg = math.degrees(math.atan2(cam_z - tgt_z, standoff))

    max_occ = 0.0
    wall_excess_sum = 0.0
    wall_samples = 0
    rim_extent_m = 0.0
    for t in (0.14, 0.24, 0.34, 0.44, 0.54, 0.64, 0.74, 0.84):
        pt = app_xy + t * (victim_xy - app_xy)
        pz = None
        if vctp is not None:
            fv = float(vctp.surface.sample_z(np.array([[float(pt[0]), float(pt[1])]], dtype=float))[0])
            if math.isfinite(fv):
                pz = fv
                if dz_drop > 0.45 and fv > float(victim_z) + 0.45 * dz_drop:
                    rim_extent_m = max(rim_extent_m, t * standoff)
        if pz is None and surface_z_m is not None and t <= 0.82:
            # Bilinear sample on coarse surface_z_m so 0.25 m rim shifts smoothly resolve gully channels.
            fx = (float(pt[0]) - float(grid.origin[0])) / float(grid.resolution) - 0.5
            fy = (float(pt[1]) - float(grid.origin[1])) / float(grid.resolution) - 0.5
            c0_i, r0_i = int(math.floor(fx)), int(math.floor(fy))
            tx, ty = fx - c0_i, fy - r0_i
            acc, wsum = 0.0, 0.0
            for dr_i, wy in ((0, 1.0 - ty), (1, ty)):
                for dc_i, wx in ((0, 1.0 - tx), (1, tx)):
                    rc = (r0_i + dr_i, c0_i + dc_i)
                    if grid.contains(rc) and math.isfinite(float(surface_z_m[rc])):
                        w = wx * wy
                        acc += w * float(surface_z_m[rc])
                        wsum += w
            if wsum > 0.0:
                pz = acc / wsum
        if pz is None:
            continue
        ray_z = cam_z * (1.0 - t) + tgt_z * t
        max_occ = max(max_occ, pz - ray_z)
        if dz_drop > 0.45 and 0.20 <= t <= 0.82:
            wall_excess_sum += max(0.0, float(pz) - float(victim_z))
            wall_samples += 1

    occ_pen = 24.0 * max(0.0, max_occ - 0.04)
    fov_pen = 0.85 * max(0.0, depr_deg - 38.5)
    mean_wall_h = (wall_excess_sum / wall_samples) if wall_samples > 0 else 0.0
    lip_pen = (26.0 * mean_wall_h + 18.0 * max(0.0, rim_extent_m - 0.35)) if dz_drop > 0.45 else 0.0
    return occ_pen + fov_pen + lip_pen


def select_victim_approach_point(grid, states, planning_cost, start_xy, victim_xy,
                                 rover_radius_m, vctp=None, planner_mode="igha_vctp",
                                 start_yaw=0.0, min_standoff_m=1.30, max_standoff_m=1.54,
                                 ideal_standoff_m=None, exclude_victims_xy=None,
                                 victim_exclusion_radius_m=0.60,
                                 extra_fine_blocked=None, excluded_approaches=None,
                                 allow_stage2=True, surface_z_m=None, fast_screen_only=False,
                                 allow_reverse=True):
    """Select a safe confirmed approach pose beside a detected victim and plan a global route."""
    if ideal_standoff_m is None:
        ideal_standoff_m = configured_ideal_standoff_m(DEFAULT_IDEAL_STANDOFF_M)
    ideal_standoff_m = float(ideal_standoff_m)
    start_xy = np.asarray(start_xy, dtype=float)
    victim_xy = np.asarray(victim_xy, dtype=float)
    all_victims = list(exclude_victims_xy) if exclude_victims_xy else [victim_xy]
    if not any(float(np.linalg.norm(np.asarray(v[:2], dtype=float) - victim_xy)) < 0.05 for v in all_victims):
        all_victims.append(victim_xy)

    planning_states = _mask_victims_on_states(
        grid, states, all_victims, rover_radius_m,
        exclusion_radius_m=victim_exclusion_radius_m, start_xy=start_xy,
        active_victim_xy=victim_xy,
    )
    eff_fine_blocked = _prepare_extra_fine_blocked(grid, extra_fine_blocked, start_xy, subdiv=4)
    fine_grid, usable_fine = fine_clearance_mask(
        grid, planning_states, rover_radius_m, subdiv=4, extra_fine_blocked=eff_fine_blocked,
    )
    if planning_cost is not None:
        raw_cost = np.where(np.isfinite(planning_cost), np.maximum(planning_cost, 1.0), 1.0)
        fine_cost = np.repeat(np.repeat(raw_cost, 4, axis=0), 4, axis=1).astype(float)
    else:
        fine_cost = np.ones(fine_grid.shape, dtype=float)
    rough_map = None
    bump_map = None
    if vctp is not None and vctp.surface.fine_grid.shape == fine_grid.shape:
        rough_map = vctp.surface.roughness_penalty()
        from scipy.ndimage import median_filter as _med_filter
        raw_fz = np.asarray(getattr(vctp.surface, "_raw_free_z", vctp.surface.fine_z_m), dtype=float)
        fin_mask = np.isfinite(raw_fz)
        if np.any(fin_mask):
            filled = np.where(fin_mask, raw_fz, float(np.nanmedian(raw_fz)))
            med3 = _med_filter(filled, size=3, mode="nearest")
            bump_map = np.where(fin_mask, np.abs(raw_fz - med3), 0.0)
            # Guide fine A* around sharp isolated >=3.2 cm ground sticks/rocks (zero on smooth slopes!).
            from scipy.ndimage import maximum_filter as _max_filter
            bump_halo = _max_filter(bump_map, size=5, mode="nearest")
            fine_cost = fine_cost + np.where(bump_halo > 0.032, 15.0 + 35.0 * (bump_halo - 0.032) / 0.012, 0.0)
    # Add a strong soft repulsive cost halo (radius 1.25 m) around OTHER non-active victims
    # so transit routes naturally swing >= 1.25 m clear of 1.75 m-long lying casualties in open
    # ground without falsely sealing unavoidable narrow bottleneck throats.
    other_victims = [
        np.asarray(v[:2], dtype=float) for v in all_victims
        if float(np.linalg.norm(np.asarray(v[:2], dtype=float) - victim_xy)) > 0.15
    ]
    if other_victims:
        halo_r = 1.25
        pad = max(1, math.ceil(halo_r / fine_grid.resolution))
        for ov in other_victims:
            r0_v, c0_v = fine_grid.cell(ov)
            for dr in range(-pad, pad + 1):
                for dc in range(-pad, pad + 1):
                    rr, cc = r0_v + dr, c0_v + dc
                    if 0 <= rr < fine_grid.shape[0] and 0 <= cc < fine_grid.shape[1]:
                        d_ov = float(np.linalg.norm(fine_grid.center((rr, cc)) - ov))
                        if d_ov <= halo_r:
                            fine_cost[rr, cc] += 45.0 * (1.0 - d_ov / (halo_r + 0.05))

    # Detect sunken gully/embankment targets from sensor-only prior elevations (`surface_z_m` + `fine_ground_z_m`).
    victim_z = _prior_elevation_m(victim_xy, grid, vctp=vctp, surface_z_m=surface_z_m)
    is_sunken_target = False
    if victim_z is not None and vctp is not None:
        fr0, fc0 = fine_grid.cell(victim_xy)
        rim_zs = []
        fpad_chk = max(2, math.ceil(1.90 / fine_grid.resolution))
        for dr in range(-fpad_chk, fpad_chk + 1, 2):
            for dc in range(-fpad_chk, fpad_chk + 1, 2):
                fc = (fr0 + dr, fc0 + dc)
                if fine_grid.contains(fc) and usable_fine[fc]:
                    rz = _prior_elevation_m(fine_grid.center(fc), grid, vctp=vctp, surface_z_m=surface_z_m)
                    if rz is not None:
                        rim_zs.append(rz)
        if rim_zs and (float(np.median(rim_zs)) - float(victim_z)) > 0.45:
            is_sunken_target = True

    r0, c0 = grid.cell(victim_xy)
    fr0, fc0 = fine_grid.cell(victim_xy)
    d_start_to_victim = float(np.linalg.norm(victim_xy - start_xy))
    excl_pts = [np.asarray(p[:2], dtype=float) for p in (excluded_approaches or [])]
    use_fine_sampling = bool(is_sunken_target or excl_pts)
    eff_ideal_standoff = max(ideal_standoff_m, 1.80) if is_sunken_target else ideal_standoff_m
    if is_sunken_target:
        ring_limits = [max(max_standoff_m, 1.85)]
    elif excl_pts:
        ring_limits = [max_standoff_m] + ([1.58] if max_standoff_m < 1.579 else []) + [1.72]
    else:
        ring_limits = [max_standoff_m] + ([1.58] if max_standoff_m < 1.579 else [])
    candidates = []
    for upper_standoff in ring_limits:
        candidates = []
        if use_fine_sampling:
            pad_f = max(4, math.ceil((upper_standoff + 0.35) / fine_grid.resolution))
            stride = 1 if is_sunken_target and not allow_reverse else 2
            sample_points = [
                fine_grid.center((fr0 + dr, fc0 + dc))
                for dr in range(-pad_f, pad_f + 1, stride)
                for dc in range(-pad_f, pad_f + 1, stride)
                if fine_grid.contains((fr0 + dr, fc0 + dc))
            ]
        else:
            pad = max(2, math.ceil((upper_standoff + 0.5) / grid.resolution))
            sample_points = [
                grid.center((r0 + dr, c0 + dc))
                for dr in range(-pad, pad + 1)
                for dc in range(-pad, pad + 1)
                if grid.contains((r0 + dr, c0 + dc))
            ]
        excl_r = 0.34 if is_sunken_target else 0.85
        for xy in sample_points:
            cell = grid.cell(xy)
            if not grid.contains(cell):
                continue
            if excl_pts and any(float(np.linalg.norm(xy - ex)) < excl_r for ex in excl_pts):
                continue
            fcell = fine_grid.cell(xy)
            if not fine_grid.contains(fcell) or not usable_fine[fcell]:
                continue
            standoff = float(np.linalg.norm(xy - victim_xy))
            if not (min_standoff_m <= standoff <= upper_standoff):
                continue
            approach_yaw = math.atan2(victim_xy[1] - xy[1], victim_xy[0] - xy[0])
            vctp_ok = True
            vctp_cost = 1.0
            if vctp is not None:
                vr = vctp.check_pose(xy[0], xy[1], approach_yaw)
                vctp_ok = vr.status == "PASS"
                vctp_cost = vr.cost if vctp_ok else 99.0
            t_cost = (float(planning_cost[cell])
                      if planning_cost is not None and np.isfinite(planning_cost[cell]) else 1.0)
            rough_pen = 0.0
            if rough_map is not None:
                r0_p, r1_p = max(0, fcell[0] - 2), min(fine_grid.shape[0], fcell[0] + 3)
                c0_p, c1_p = max(0, fcell[1] - 2), min(fine_grid.shape[1], fcell[1] + 3)
                rough_pen = 0.45 * float(np.max(rough_map[r0_p:r1_p, c0_p:c1_p]))
                if bump_map is not None:
                    max_bump = float(np.max(bump_map[r0_p:r1_p, c0_p:c1_p]))
                    rough_pen += 140.0 * max(0.0, max_bump - 0.022)
            los_pen = _terrain_los_penalty(
                xy, victim_xy, victim_z, grid, vctp=vctp, surface_z_m=surface_z_m
            )
            d_start_to_cand = float(np.linalg.norm(xy - start_xy))
            close_pen = 14.0 * max(0.0, (1.50 if is_sunken_target else 1.20) - standoff)
            base_local_score = (
                (0.0 if vctp_ok else 50.0)
                + 1.4 * abs(standoff - eff_ideal_standoff)
                + close_pen
                + 0.35 * t_cost
                + 0.25 * min(vctp_cost, 10.0)
                + rough_pen
                + (1.65 if is_sunken_target and not allow_reverse else 1.0) * los_pen
            )
            pre_score = base_local_score + 0.15 * max(0.0, d_start_to_cand - d_start_to_victim + 0.25)
            candidates.append((pre_score, base_local_score, standoff, approach_yaw, xy, vctp_ok))
        if candidates:
            break

    candidates.sort(key=lambda item: item[0])
    if not candidates:
        dual = plan_dual(grid, states, start_xy, victim_xy, rover_radius_m, planning_cost)
        return dict(
            status="NO_APPROACH",
            reason="NO_CONFIRMED_APPROACH_CELL_NEAR_VICTIM",
            victim_xy_m=victim_xy.tolist(),
            dual_route=dual,
        )

    def _find_start_anchor():
        """If rover settled 1-3 fine cells outside `usable_fine` on FREE ground, find nearest safe anchor."""
        sfc = fine_grid.cell(start_xy)
        if fine_grid.contains(sfc) and usable_fine[sfc]:
            return start_xy, False
        sc = grid.cell(start_xy)
        if not grid.contains(sc) or int(states[sc]) != FREE:
            return start_xy, False
        cands = []
        for dr in range(-4, 5):
            for dc in range(-4, 5):
                fc = (sfc[0] + dr, sfc[1] + dc)
                if not fine_grid.contains(fc) or not usable_fine[fc]:
                    continue
                axy_c = np.asarray(fine_grid.center(fc), dtype=float)
                d = float(np.linalg.norm(axy_c - start_xy))
                if d > 0.48:
                    continue
                ok_seg = True
                for t in np.linspace(0.0, 1.0, max(3, int(math.ceil(d / 0.06)) + 1)):
                    pt = start_xy + float(t) * (axy_c - start_xy)
                    cc = grid.cell(pt)
                    fpc = fine_grid.cell(pt)
                    if not grid.contains(cc) or int(states[cc]) != FREE:
                        ok_seg = False
                        break
                    if eff_fine_blocked is not None and fine_grid.contains(fpc) and eff_fine_blocked[fpc]:
                        ok_seg = False
                        break
                if ok_seg:
                    cands.append((d, axy_c))
        if not cands:
            return start_xy, False
        cands.sort(key=lambda item: item[0])
        return cands[0][1], True

    plan_start_xy, used_start_anchor = _find_start_anchor()

    if is_sunken_target and not allow_reverse and vctp is not None and planner_mode == "igha_vctp":
        # Face a low target before entering its narrow rim. A safe position
        # there may have insufficient evidence for turning the chassis in place.
        for _, _, standoff, facing, approach, endpoint_passed in candidates[:16]:
            if not endpoint_passed:
                continue
            direction = np.array([math.cos(facing), math.sin(facing)])
            for alignment_m in (0.55, 0.15):
                staging = approach - alignment_m * direction
                segment = np.linspace(staging, approach, 10)
                cells = [fine_grid.cell(point) for point in segment]
                if not all(fine_grid.contains(cell) and usable_fine[cell] for cell in cells):
                    continue
                try:
                    incoming = _astar_on_mask(fine_grid, usable_fine, plan_start_xy, staging, fine_cost)
                except ValueError:
                    continue
                incoming = OnboardObstacleMap._thin_route(incoming, spacing_m=0.25)
                if used_start_anchor:
                    incoming = np.vstack((start_xy[None, :], incoming))
                else:
                    incoming[0] = start_xy
                path = np.vstack((incoming, segment[::3]))
                audit = vctp.audit_path_and_sweep(path, start_yaw=start_yaw)
                if audit["all_passed"]:
                    return dict(
                        status="PLANNED", planner="astar_aligned_approach",
                        victim_xy_m=victim_xy.tolist(), approach_xy_m=approach.tolist(),
                        approach_yaw_rad=round(facing, 4), standoff_m=round(standoff, 3),
                        sunken_target=True, route_xy_m=path.tolist(),
                        route_length_m=float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
                        vctp_audit=audit,
                    )

    # First compute confirmed fine A* paths so true geodesic near-side & flyby clearance govern ranking.
    last_reason = "NO_CONFIRMED_ROUTE"
    astar_candidates = []
    for _, base_local_score, standoff, approach_yaw, axy, vctp_ok in candidates[:10]:
        try:
            fine_path = _astar_on_mask(fine_grid, usable_fine, plan_start_xy, axy, fine_cost)
            astar_path = OnboardObstacleMap._thin_route(fine_path, spacing_m=0.25)
            if used_start_anchor:
                astar_path = np.vstack((start_xy[None, :], astar_path))
            astar_len = float(np.linalg.norm(np.diff(astar_path, axis=0), axis=1).sum())
            mid_pts = astar_path[:-3]
            min_mid_d = float(np.min(np.linalg.norm(mid_pts - victim_xy, axis=1))) if len(mid_pts) else standoff
            astar_candidates.append(
                (base_local_score, standoff, approach_yaw, axy, vctp_ok, astar_path, astar_len, min_mid_d)
            )
        except ValueError as err:
            last_reason = str(err)

    if not astar_candidates:
        dual = plan_dual(grid, states, start_xy, candidates[0][4], rover_radius_m, planning_cost)
        return dict(
            status="NO_ROUTE",
            reason=last_reason,
            victim_xy_m=victim_xy.tolist(),
            approach_xy_m=candidates[0][4].tolist(),
            dual_route=dual,
        )

    min_astar_len = min(item[6] for item in astar_candidates)
    astar_candidates.sort(
        key=lambda item: (
            item[0]
            + 0.95 * (item[6] - min_astar_len)
            + 8.0 * max(0.0, 1.45 - item[7])
        )
    )

    if planner_mode != "igha_vctp" or vctp is None:
        _, standoff, approach_yaw, axy, _, astar_path, astar_len, _ = astar_candidates[0]
        vctp_audit = vctp.audit_route(astar_path) if vctp is not None else None
        return dict(
            status="PLANNED",
            planner="astar",
            victim_xy_m=victim_xy.tolist(),
            approach_xy_m=axy.tolist(),
            approach_yaw_rad=round(approach_yaw, 4),
            standoff_m=round(standoff, 3),
            sunken_target=bool(is_sunken_target),
            route_xy_m=astar_path.tolist(),
            route_length_m=astar_len,
            vctp_audit=vctp_audit,
        )

    deferred_igha = None
    deferred_other_grazing = False
    has_clean_alternative = any(item[7] >= 1.35 for item in astar_candidates)
    budget_exhausted_candidates = []
    any_budget_exhausted = False
    exhausted_count = 0
    max_ring_standoff = max(ring_limits)

    def _validate_terminal_pose(route_xy, route_xyyaw, fallback_standoff_upper):
        """Ensure planner and tracker share ONE audited terminal pose inside confirmed clearance,
        standoff ring, VCTP pass, and yaw-sweep safety."""
        pts = np.asarray(route_xy, dtype=float)
        if len(pts) == 0:
            return None, "EMPTY_ROUTE"
        term_xy = pts[-1]
        fc = fine_grid.cell(term_xy)
        if not fine_grid.contains(fc) or not usable_fine[fc]:
            return None, "TERMINAL_POSE_OUTSIDE_CONFIRMED_CLEARANCE"
        if any(float(np.linalg.norm(term_xy - ex)) < excl_r for ex in excl_pts):
            return None, "TERMINAL_POSE_REPEATS_EXCLUDED_APPROACH"
        term_standoff = float(np.linalg.norm(term_xy - victim_xy))
        if not (min_standoff_m - 0.05 <= term_standoff <= fallback_standoff_upper + 0.05):
            return None, f"TERMINAL_STANDOFF_OUT_OF_RING({term_standoff:.3f}m)"
        term_approach_yaw = math.atan2(victim_xy[1] - term_xy[1], victim_xy[0] - term_xy[0])
        if route_xyyaw is not None and len(route_xyyaw) > 0:
            term_yaw = float(route_xyyaw[-1][2])
        elif len(pts) >= 2:
            term_yaw = math.atan2(pts[-1][1] - pts[-2][1], pts[-1][0] - pts[-2][0])
        else:
            term_yaw = float(start_yaw)
        if vctp is not None:
            vr = vctp.check_pose(float(term_xy[0]), float(term_xy[1]), term_approach_yaw)
            if vr.status != "PASS":
                return None, f"TERMINAL_VCTP_{vr.status}:{vr.reason}"
            sw = vctp.audit_yaw_sweep(float(term_xy[0]), float(term_xy[1]), term_yaw, term_approach_yaw)
            if not sw["all_passed"]:
                ff = sw.get("first_failure") or {}
                return None, f"TERMINAL_SWEEP_{ff.get('status', 'FAIL')}:{ff.get('reason', 'VCTP_FAILED')}"
        return (term_xy, term_approach_yaw, term_standoff), "OK"

    def _build_igha_doc(igha_res, astar_len):
        term_info, term_reason = _validate_terminal_pose(
            igha_res["route_xy_m"], igha_res.get("route_xyyaw_m"), max_ring_standoff,
        )
        if term_info is None:
            return None, term_reason
        term_xy, term_approach_yaw, term_standoff = term_info
        return dict(
            status="PLANNED",
            planner="igha_vctp",
            victim_xy_m=victim_xy.tolist(),
            approach_xy_m=term_xy.tolist(),
            approach_yaw_rad=round(term_approach_yaw, 4),
            standoff_m=round(term_standoff, 3),
            sunken_target=bool(is_sunken_target),
            route_xy_m=igha_res["route_xy_m"],
            route_xyyaw_m=igha_res["route_xyyaw_m"],
            route_length_m=float(igha_res["route_length_m"]),
            astar_length_m=astar_len,
            vctp_audit=igha_res["vctp"],
            igha_stats=igha_res["stats"],
        ), "OK"

    igha_goal_tol = 0.16 if is_sunken_target else 0.22
    stage1_candidates = ([] if fast_screen_only else astar_candidates[:4])
    # Stage 1: Fast screen (5,000 expansions) with tight goal_tol_m (< tracker tolerance).
    for item in stage1_candidates:
        _, standoff, approach_yaw, axy, _, astar_path, astar_len, min_mid_d = item
        igha = plan_igha_star(
            grid, planning_states, vctp, start_xy, axy, rover_radius_m,
            start_yaw=start_yaw, goal_yaw=None, goal_tol_m=igha_goal_tol,
            max_expansions=5000,
            extra_fine_blocked=eff_fine_blocked,
            allow_reverse=allow_reverse,
        )
        if igha["status"] == "PLANNED":
            plan_doc, term_reason = _build_igha_doc(igha, astar_len)
            if plan_doc is None:
                last_reason = term_reason
                continue
            ipts = np.asarray(igha["route_xy_m"], dtype=float)
            igha_mid_d = float(np.min(np.linalg.norm(ipts[:-3] - victim_xy, axis=1))) if len(ipts) > 3 else plan_doc["standoff_m"]
            igha_other_d = (
                min(float(np.min(np.linalg.norm(ipts - ov[None, :], axis=1))) for ov in other_victims)
                if (other_victims and len(ipts) > 0) else math.inf
            )
            astar_clears_others = (
                (not other_victims)
                or min(float(np.min(np.linalg.norm(astar_path - ov[None, :], axis=1))) for ov in other_victims) >= 1.10
            )
            grazed_other = igha_other_d < 1.05 and astar_clears_others
            if (igha_mid_d < 1.15 and has_clean_alternative) or grazed_other:
                if deferred_igha is None:
                    deferred_igha = plan_doc
                    deferred_other_grazing = grazed_other
                continue
            return plan_doc
        last_reason = igha.get("reason", "IGHA_NO_ROUTE")
        if bool(igha.get("budget_exhausted")):
            any_budget_exhausted = True
            budget_exhausted_candidates.append(item)
            exhausted_count += 1
            if exhausted_count >= 2:
                break

    if deferred_igha is not None and not deferred_other_grazing:
        return deferred_igha

    # Hard geometric vetting (Batch 1A invariant): A* fallback is permitted ONLY if the candidate
    # passes full uncached PATH + SWEEP VCTP verification AND unified terminal-pose checks.
    # Evaluate fast audited A* fallback before expensive Stage-2 (25,000-expansion) escalation
    # so long clean corridors dispatch in <1 s instead of burning ~50 s of simulation clock.
    for _, standoff, approach_yaw, axy, _, astar_path, astar_len, _ in astar_candidates[:6]:
        vctp_audit = vctp.audit_path_and_sweep(astar_path, start_yaw=start_yaw)
        if not vctp_audit["all_passed"]:
            ff = vctp_audit.get("first_failure") or {}
            fb_reason = (
                f"ASTAR_FALLBACK_VCTP_REJECTED: {ff.get('status', 'FAIL')} "
                f"{ff.get('reason', 'VCTP_FAILED')}@{ff.get('kind', 'path')}"
            )
            last_reason = f"{last_reason}; {fb_reason}" if any_budget_exhausted else fb_reason
            continue
        term_info, term_reason = _validate_terminal_pose(astar_path, None, max_ring_standoff)
        if term_info is None:
            last_reason = f"{last_reason}; {term_reason}" if any_budget_exhausted else term_reason
            continue
        term_xy, term_approach_yaw, term_standoff = term_info
        return dict(
            status="PLANNED",
            planner="astar_fallback",
            fallback_reason=last_reason,
            victim_xy_m=victim_xy.tolist(),
            approach_xy_m=term_xy.tolist(),
            approach_yaw_rad=round(term_approach_yaw, 4),
            standoff_m=round(term_standoff, 3),
            sunken_target=bool(is_sunken_target),
            route_xy_m=astar_path.tolist(),
            route_length_m=astar_len,
            vctp_audit=vctp_audit,
        )

    if deferred_igha is not None:
        return deferred_igha

    # Stage 2: Before giving up with NO_ROUTE on a VCTP-hard detour where audited A* failed,
    # escalate IGHA* expansion budget (25,000) for budget-exhausted candidates.
    if allow_stage2:
        for item in budget_exhausted_candidates[:2]:
            _, standoff, approach_yaw, axy, _, astar_path, astar_len, _ = item
            igha = plan_igha_star(
                grid, planning_states, vctp, start_xy, axy, rover_radius_m,
                start_yaw=start_yaw, goal_yaw=None, goal_tol_m=igha_goal_tol,
                max_expansions=25000,
                extra_fine_blocked=eff_fine_blocked,
                allow_reverse=allow_reverse,
            )
            if igha["status"] == "PLANNED":
                plan_doc, term_reason = _build_igha_doc(igha, astar_len)
                if plan_doc is not None:
                    return plan_doc
                last_reason = term_reason
                continue
            last_reason = igha.get("reason", last_reason)
            if bool(igha.get("budget_exhausted")):
                any_budget_exhausted = True

    dual = plan_dual(grid, states, start_xy, candidates[0][4], rover_radius_m, planning_cost)
    return dict(
        status="NO_ROUTE",
        reason=last_reason,
        budget_exhausted=bool(any_budget_exhausted),
        victim_xy_m=victim_xy.tolist(),
        approach_xy_m=candidates[0][4].tolist(),
        dual_route=dual,
    )


def _candidate_priority_tier(victim: dict) -> int:
    """Rank independent multi-view candidates (views >= 3) ahead of 2-hit clues (preserving 2-hit real targets in Tier 1)."""
    if "views" not in victim:
        return 0
    views = int(victim.get("views", 0))
    if views >= 3:
        return 0
    return 1


def plan_next_victim(grid, states, planning_cost, rover_xy, rover_yaw,
                     remaining_victims, rover_radius_m, vctp=None, planner_mode="igha_vctp",
                     exclude_victims_xy=None, ideal_standoff_m=None,
                     extra_fine_blocked=None, excluded_approaches_by_vid=None,
                     surface_z_m=None, allow_reverse=True):
    """Select the highest-priority, bottleneck-safe, shortest-tour confirmed reachable victim."""
    all_exclude = (list(exclude_victims_xy) if exclude_victims_xy is not None
                   else [v["mean_enu_m"] for v in remaining_victims])
    excl_map = excluded_approaches_by_vid or {}
    plans = []
    # Plan high-confidence Tier-0 candidates first; only plan marginal Tier-1 clues if no Tier-0 victim is reachable.
    # Sort nearest-first within each tier and skip expensive Stage-2 escalations on far candidates once
    # a closer candidate in the same tier already planned cleanly (avoiding >100 s sim-time stalls).
    rxy = np.asarray(rover_xy[:2], dtype=float)
    def _euclid(v):
        vxy = v["mean_enu_m"]
        return math.hypot(float(vxy[0]) - float(rxy[0]), float(vxy[1]) - float(rxy[1]))

    tier0 = sorted([v for v in remaining_victims if _candidate_priority_tier(v) == 0], key=_euclid)
    tier1 = sorted([v for v in remaining_victims if _candidate_priority_tier(v) != 0], key=_euclid)
    for group in (tier0, tier1):
        if not group:
            continue
        has_planned = False
        best_planned_euclid = math.inf
        for victim in group:
            d_euc = _euclid(victim)
            res = select_victim_approach_point(
                grid, states, planning_cost, rover_xy, victim["mean_enu_m"],
                rover_radius_m, vctp=vctp, planner_mode=planner_mode, start_yaw=rover_yaw,
                ideal_standoff_m=ideal_standoff_m, exclude_victims_xy=all_exclude,
                extra_fine_blocked=extra_fine_blocked,
                excluded_approaches=excl_map.get(victim["id"]),
                allow_stage2=(not has_planned),
                surface_z_m=surface_z_m,
                fast_screen_only=bool(has_planned and d_euc > best_planned_euclid + 10.0),
                allow_reverse=allow_reverse,
            )
            res["victim_candidate"] = victim
            res["priority_tier"] = _candidate_priority_tier(victim)
            plans.append(res)
            if res["status"] == "PLANNED":
                has_planned = True
                best_planned_euclid = min(best_planned_euclid, d_euc)
        if has_planned:
            # If every reachable Tier-0 target is a sunken gully/embankment bottleneck,
            # also evaluate any nearby flat-ground Tier-1 candidate (<= 4.5 m, strictly closer)
            # so the rover clears adjacent open targets before descending into a narrow gully.
            t0_planned = [p for p in plans if p["status"] == "PLANNED"]
            if group is tier0 and tier1 and all(p.get("sunken_target") for p in t0_planned):
                min_t0_d = min(_euclid(p["victim_candidate"]) for p in t0_planned)
                for victim in tier1:
                    d_euc = _euclid(victim)
                    if d_euc > 4.5 or d_euc >= min_t0_d - 1.5:
                        break
                    res = select_victim_approach_point(
                        grid, states, planning_cost, rover_xy, victim["mean_enu_m"],
                        rover_radius_m, vctp=vctp, planner_mode=planner_mode, start_yaw=rover_yaw,
                        ideal_standoff_m=ideal_standoff_m, exclude_victims_xy=all_exclude,
                        extra_fine_blocked=extra_fine_blocked,
                        excluded_approaches=excl_map.get(victim["id"]),
                        allow_stage2=False,
                        surface_z_m=surface_z_m,
                        allow_reverse=allow_reverse,
                    )
                    res["victim_candidate"] = victim
                    res["priority_tier"] = (
                        0 if (res["status"] == "PLANNED" and not res.get("sunken_target"))
                        else _candidate_priority_tier(victim)
                    )
                    plans.append(res)
            break
    reachable = [p for p in plans if p["status"] == "PLANNED"]
    if not reachable:
        return None, plans
    if len(reachable) == 1:
        return reachable[0], plans

    base_states = _mask_victims_on_states(
        grid, states, all_exclude, rover_radius_m, exclusion_radius_m=0.52, start_xy=rover_xy,
    )
    base_extra = _prepare_extra_fine_blocked(grid, extra_fine_blocked, rover_xy, subdiv=4)
    fine_grid, _ = fine_clearance_mask(
        grid, base_states, rover_radius_m, subdiv=4, extra_fine_blocked=base_extra,
    )

    def _tour_remaining_m(start_pt, others):
        if not others:
            return 0.0
        pts = [np.asarray(q["approach_xy_m"], dtype=float) for q in others]
        s_pt = np.asarray(start_pt, dtype=float)
        if len(pts) <= 4:
            best_len = math.inf
            for perm in permutations(pts):
                total = float(np.linalg.norm(perm[0] - s_pt))
                for a, b in zip(perm, perm[1:]):
                    total += float(np.linalg.norm(b - a))
                if total < best_len:
                    best_len = total
            return best_len
        cur = s_pt
        left = list(pts)
        total = 0.0
        while left:
            idx = min(range(len(left)), key=lambda i: float(np.linalg.norm(left[i] - cur)))
            total += float(np.linalg.norm(left[idx] - cur))
            cur = left.pop(idx)
        return total

    reachable_snapshot = list(reachable)

    def _plan_rank_key(plan):
        sim_extra = (np.zeros(fine_grid.shape, dtype=bool) if base_extra is None else base_extra.copy())
        v_xy = np.asarray(plan["victim_candidate"]["mean_enu_m"][:2], dtype=float)
        a_xy = np.asarray(plan["approach_xy_m"][:2], dtype=float)
        r0, c0 = fine_grid.cell(v_xy)
        pad = max(1, math.ceil(0.65 / fine_grid.resolution))
        for dr in range(-pad, pad + 1):
            for dc in range(-pad, pad + 1):
                cell = (r0 + dr, c0 + dc)
                if not fine_grid.contains(cell):
                    continue
                xy = fine_grid.center(cell)
                if float(np.linalg.norm(xy - v_xy)) <= 0.58 and float(np.linalg.norm(xy - a_xy)) >= 0.62:
                    sim_extra[cell] = True
        _, u_after = fine_clearance_mask(
            grid, base_states, rover_radius_m, subdiv=4, extra_fine_blocked=sim_extra,
        )
        comp, _ = _nd_label(u_after, structure=np.ones((3, 3)))
        acell = fine_grid.cell(a_xy)
        cid = int(comp[acell]) if fine_grid.contains(acell) else 0
        others = [q for q in reachable_snapshot if q is not plan]
        kept_count = 0
        if cid > 0:
            for q in others:
                qc = fine_grid.cell(q["approach_xy_m"][:2])
                if fine_grid.contains(qc) and int(comp[qc]) == cid:
                    kept_count += 1
        rem_chain_m = _tour_remaining_m(a_xy, others)
        return (plan["priority_tier"], -kept_count, float(plan["route_length_m"]) + 0.85 * rem_chain_m)

    reachable.sort(key=_plan_rank_key)
    return reachable[0], plans


def can_turn_in_place_safely(pose_xy, yaw_from, yaw_to, onboard_map=None,
                             obstacles_enu=None, victim_zones_xy=None, vctp=None,
                             sweep_radius_m=TURN_SWEEP_CLEARANCE_RADIUS_M,
                             victim_radius_m=VICTIM_NO_RUNOVER_RADIUS_M,
                             min_map_clearance_m=0.22,
                             max_yaw_step_rad=math.radians(7.5)):
    """Verify obstacle clearance, victim no-runover margin, and uncached VCTP yaw sweep."""
    pose_xy = np.asarray(pose_xy[:2], dtype=float)
    if obstacles_enu is not None and len(obstacles_enu) > 0:
        obs = np.asarray(obstacles_enu, dtype=float).reshape(-1, 2)
        min_obs = float(np.min(np.linalg.norm(obs - pose_xy[None, :], axis=1)))
        if min_obs < float(sweep_radius_m):
            return False, f"SWEEP_OBSTACLE_TOO_CLOSE({min_obs:.3f}m<{sweep_radius_m:.2f}m)"

    if victim_zones_xy:
        min_victim_clearance = float(victim_radius_m) + ROVER_HALF_DIAGONAL_M
        for vxy in victim_zones_xy:
            d = float(np.linalg.norm(pose_xy - np.asarray(vxy[:2], dtype=float)))
            if d < min_victim_clearance:
                return False, f"SWEEP_VICTIM_ZONE_MARGIN({d:.3f}m<{min_victim_clearance:.2f}m)"

    if onboard_map is not None:
        map_clear = float(onboard_map.continuous_clearance(pose_xy))
        if map_clear < float(min_map_clearance_m):
            return False, f"SWEEP_MAP_CLEARANCE({map_clear:.3f}m<{min_map_clearance_m:.2f}m)"

    if vctp is not None:
        audit = vctp.audit_yaw_sweep(
            float(pose_xy[0]), float(pose_xy[1]), float(yaw_from), float(yaw_to),
            max_yaw_step_rad=max_yaw_step_rad,
        )
        if not audit["all_passed"]:
            ff = audit.get("first_failure") or {}
            return False, f"SWEEP_VCTP_{ff.get('status', 'FAIL')}:{ff.get('reason', 'VCTP_FAILED')}"

    return True, "OK"


def confirm_victim_onboard(detector, bgr, depth, pose_xy, yaw, roll, pitch,
                           score_min, victim_mean_enu, victim_cov_enu, max_assoc_m=1.8,
                           frame_age_s=0.0, max_frame_age_s=0.30,
                           stationary_s=None, min_stationary_s=0.40,
                           radius_95_m=None, camera_fov_rad=math.pi / 2.0,
                           rgb_depth_skew_s=0.0, max_sync_skew_s=0.25,
                           max_bearing_err_rad=0.45, max_range_err_m=1.1):
    """Run onboard rover RGB-D person detection with camera FOV, sync, depth, and bearing consistency."""
    target = np.asarray(victim_mean_enu, dtype=float)
    pose_xy_arr = np.asarray(pose_xy[:2], dtype=float)
    standoff_m = round(float(np.linalg.norm(pose_xy_arr - target)), 3)
    checked_yaw = round(float(yaw), 4)
    target_bearing = wrap_angle(
        math.atan2(target[1] - pose_xy_arr[1], target[0] - pose_xy_arr[0]) - float(yaw)
    )
    assoc_limit = float(max_assoc_m)
    if radius_95_m is not None and math.isfinite(float(radius_95_m)):
        assoc_limit = min(float(max_assoc_m), max(1.50, 1.5 * float(radius_95_m)))

    base_fail = dict(
        confirmed=False,
        fused_xy_m=target.tolist(),
        fused_cov_enu=np.asarray(victim_cov_enu, dtype=float).tolist(),
        rover_detections=0,
        raw_detections=0,
        raw_max_score=None,
        nearest_det_dist_m=None,
        standoff_m=standoff_m,
        checked_yaw_rad=checked_yaw,
        target_bearing_deg=round(math.degrees(target_bearing), 1),
        assoc_limit_m=round(assoc_limit, 3),
        frame_age_s=round(float(frame_age_s), 4),
        rgb_depth_skew_s=round(float(rgb_depth_skew_s), 4),
    )

    if stationary_s is not None and float(stationary_s) < float(min_stationary_s):
        return dict(base_fail, reject_reason="NOT_SETTLED")
    if frame_age_s is not None and float(frame_age_s) > float(max_frame_age_s):
        return dict(base_fail, reject_reason="STALE_FRAME")
    if rgb_depth_skew_s is not None and abs(float(rgb_depth_skew_s)) > float(max_sync_skew_s):
        return dict(base_fail, reject_reason="RGBD_TIMESTAMP_SKEW")
    if camera_fov_rad is not None and abs(target_bearing) > (0.5 * float(camera_fov_rad) + 0.08):
        return dict(base_fail, reject_reason="TARGET_OUT_OF_CAMERA_FOV")

    pose_2d = np.array([float(pose_xy_arr[0]), float(pose_xy_arr[1]), float(yaw)], dtype=float)
    pose_cov = np.diag([0.06 ** 2, 0.06 ** 2, 0.02 ** 2])
    all_dets = list(detector.localize(bgr, depth, pose_2d, pose_cov, (float(roll), float(pitch))))
    raw_diag = getattr(detector, "last_localize_diagnostics", None)
    det_diag = dict(raw_diag) if isinstance(raw_diag, dict) else None
    if det_diag is not None:
        det_diag["candidate_assoc_dists_m"] = [
            dict(
                bbox=[int(v) for v in d["bbox"]],
                score=round(float(d["score"]), 4),
                depth_m=round(float(d["depth"]), 3),
                valid_px=d.get("valid_px"),
                mad_m=round(float(d["depth_mad_m"]), 3) if d.get("depth_mad_m") is not None else None,
                assoc_dist_m=round(float(np.linalg.norm(d["mean"] - target)), 3),
            )
            for d in all_dets
        ]
    raw_max_score = round(max((float(d["score"]) for d in all_dets), default=0.0), 4) if all_dets else None
    if raw_max_score is None and isinstance(det_diag, dict):
        raw_max_score = det_diag.get("raw_box_max_score")
    nearest_raw_dist = (
        round(min(float(np.linalg.norm(d["mean"] - target)) for d in all_dets), 3)
        if all_dets else None
    )

    detections = [d for d in all_dets if float(d["score"]) >= float(score_min)]
    if not detections:
        if all_dets:
            reason = "LOW_CONF"
        elif isinstance(det_diag, dict) and det_diag.get("raw_box_count", 0) > 0:
            reason = ("DEPTH_MAD_REJECT" if det_diag.get("depth_rejected_mad", 0) > 0
                      else "SPARSE_DEPTH_REJECT")
        else:
            reason = "NO_DETECTION"
        return dict(
            base_fail,
            reject_reason=reason,
            raw_detections=len(all_dets),
            raw_max_score=raw_max_score,
            nearest_det_dist_m=nearest_raw_dist,
            diagnostics=det_diag,
        )

    # Evaluate every confident box against association distance, bearing, and range BEFORE
    # choosing the best match so an invalid nearby box never shadows a valid box in the same frame.
    valid_matches = []
    assoc_passed = []
    all_scored = []
    for det in detections:
        dist = float(np.linalg.norm(det["mean"] - target))
        det_bearing = wrap_angle(
            math.atan2(det["mean"][1] - pose_xy_arr[1], det["mean"][0] - pose_xy_arr[0]) - float(yaw)
        )
        det_range = float(np.linalg.norm(det["mean"] - pose_xy_arr))
        bearing_err = abs(wrap_angle(det_bearing - target_bearing))
        range_err = abs(det_range - float(standoff_m))
        entry = dict(
            det=det, dist=dist, det_bearing=det_bearing, det_range=det_range,
            bearing_err=bearing_err, range_err=range_err,
        )
        all_scored.append(entry)
        if dist <= assoc_limit:
            assoc_passed.append(entry)
            bearing_ok = (max_bearing_err_rad is None) or (bearing_err <= float(max_bearing_err_rad))
            range_ok = (max_range_err_m is None) or (range_err <= float(max_range_err_m))
            if bearing_ok and range_ok:
                valid_matches.append(entry)

    if not valid_matches:
        if assoc_passed:
            nearest = min(assoc_passed, key=lambda item: item["dist"])
            return dict(
                base_fail,
                reject_reason="BEARING_OR_DEPTH_MISMATCH",
                rover_detections=len(detections),
                raw_detections=len(all_dets),
                raw_max_score=raw_max_score,
                nearest_det_dist_m=round(nearest["dist"], 3),
                det_bearing_deg=round(math.degrees(nearest["det_bearing"]), 1),
                det_range_m=round(nearest["det_range"], 3),
                diagnostics=det_diag,
            )
        nearest = min(all_scored, key=lambda item: item["dist"])
        return dict(
            base_fail,
            reject_reason="ASSOC_DIST_EXCEEDED",
            rover_detections=len(detections),
            raw_detections=len(all_dets),
            raw_max_score=raw_max_score,
            nearest_det_dist_m=round(nearest["dist"], 3),
            diagnostics=det_diag,
        )

    chosen = min(valid_matches, key=lambda item: item["dist"])
    best = chosen["det"]
    dist = chosen["dist"]
    det_bearing = chosen["det_bearing"]
    det_range = chosen["det_range"]

    fused_mean, fused_cov = covariance_intersection(
        target, np.asarray(victim_cov_enu, dtype=float), best["mean"], best["cov"]
    )
    return dict(
        confirmed=True,
        reject_reason="OK",
        rover_mean_enu_m=[round(float(best["mean"][0]), 4), round(float(best["mean"][1]), 4)],
        target_bearing_deg=round(math.degrees(target_bearing), 1),
        det_bearing_deg=round(math.degrees(det_bearing), 1),
        det_range_m=round(det_range, 3),
        rgb_depth_skew_s=round(float(rgb_depth_skew_s), 4),
        fused_xy_m=[round(float(fused_mean[0]), 4), round(float(fused_mean[1]), 4)],
        fused_cov_enu=[[round(float(v), 5) for v in row] for row in fused_cov],
        rover_xy_m=[round(float(best["mean"][0]), 4), round(float(best["mean"][1]), 4)],
        rover_score=round(float(best["score"]), 4),
        rover_depth_m=round(float(best["depth"]), 3),
        association_dist_m=round(dist, 3),
        assoc_limit_m=round(assoc_limit, 3),
        rover_detections=len(detections),
        raw_detections=len(all_dets),
        raw_max_score=raw_max_score,
        standoff_m=standoff_m,
        checked_yaw_rad=checked_yaw,
        frame_age_s=round(float(frame_age_s), 4),
        diagnostics=det_diag,
    )


def evaluate_delivery_distance_margin(pose_est_xy, aerial_mean_enu, best_confirm,
                                      aerial_cov_enu=None,
                                      delivery_tol_m=DELIVERY_TOLERANCE_M,
                                      min_margin_m=DEFAULT_DELIVERY_MARGIN_M,
                                      hard_limit_margin_m=DELIVERY_HARD_LIMIT_MARGIN_M,
                                      rover_pose_sigma_m=0.06):
    """Evaluate pre-delivery distance margin using ONLY onboard/aerial sensor estimates.

    Computes conservative distance `max(||pose - aerial_mean||, ||pose - fused_xy||)` and
    compares it against an uncertainty-aware safe ceiling below `delivery_tol_m` (1.80 m).
    Zero access to simulator ground truth.
    """
    pose = np.asarray(pose_est_xy[:2], dtype=float)
    aerial = np.asarray(aerial_mean_enu[:2], dtype=float)
    fused = (np.asarray(best_confirm["fused_xy_m"][:2], dtype=float)
             if best_confirm and best_confirm.get("fused_xy_m") is not None else aerial)

    d_aerial = float(np.linalg.norm(pose - aerial))
    d_fused = float(np.linalg.norm(pose - fused))
    d_conservative = max(d_aerial, d_fused)

    cov_src = None
    if best_confirm and best_confirm.get("fused_cov_enu") is not None:
        cov_src = np.asarray(best_confirm["fused_cov_enu"], dtype=float)
    elif aerial_cov_enu is not None:
        cov_src = np.asarray(aerial_cov_enu, dtype=float)
    if cov_src is not None and cov_src.shape == (2, 2):
        max_var = max(0.0, float(np.linalg.eigvalsh(cov_src).max()))
        sigma_target = math.sqrt(max_var)
    else:
        sigma_target = 0.25
    sigma_total = math.hypot(sigma_target, float(rover_pose_sigma_m))

    required_margin = min(0.42, max(float(min_margin_m), sigma_total))
    safe_ceiling = float(delivery_tol_m) - required_margin
    hard_limit = float(delivery_tol_m) - float(hard_limit_margin_m)
    return dict(
        within_margin=bool(d_conservative <= safe_ceiling),
        within_hard_limit=bool(d_conservative <= hard_limit),
        d_aerial_m=round(d_aerial, 4),
        d_fused_m=round(d_fused, 4),
        d_conservative_m=round(d_conservative, 4),
        sigma_total_m=round(sigma_total, 4),
        safe_standoff_ceiling_m=round(safe_ceiling, 4),
        hard_limit_m=round(hard_limit, 4),
        shortfall_m=round(max(0.0, d_conservative - safe_ceiling), 4),
    )


def plan_closer_delivery_reapproach(onboard_map, pose_xy, yaw, aerial_xy, fused_xy,
                                    vctp=None, exclude_victims_xy=None,
                                    min_standoff_m=0.92, max_standoff_m=1.34,
                                    ideal_standoff_m=1.14, min_improvement_m=0.12):
    """Plan a 100% VCTP-vetted, obstacle-checked closer approach pose before dropping cargo.

    Uses ONLY `onboard_map.usable_mask` (0.125 m fine grid with onboard LiDAR/RGB-D obstacles
    and victim no-runover zones) and `onboard_map.replan_with_audit(..., vctp=vctp, start_yaw=yaw)`.
    Never emits an unverified micro-move: returns None if no certified safer route exists.
    """
    pose = np.asarray(pose_xy[:2], dtype=float)
    aerial = np.asarray(aerial_xy[:2], dtype=float)
    fused = np.asarray(fused_xy[:2], dtype=float)
    target_ref = 0.5 * (aerial + fused)
    cur_d_cons = max(float(np.linalg.norm(pose - aerial)), float(np.linalg.norm(pose - fused)))

    usable = onboard_map.usable_mask
    fgrid = onboard_map.fine_grid
    # Enforce coarse prior clearance so re-approach never moves into a coarse UNKNOWN/BLOCKED
    # boundary cell that would trap subsequent legs' global IGHA* departure.
    prior_coarse_usable = center_mask(onboard_map.grid, onboard_map.prior_states, onboard_map.rover_radius_m)

    r0, c0 = fgrid.cell(target_ref)
    pad = max(2, math.ceil((max_standoff_m + 0.45) / fgrid.resolution))
    other_victims = [np.asarray(v[:2], dtype=float) for v in (exclude_victims_xy or [])]

    candidates = []
    # Sample every 2 fine cells (0.25 m) around the confirmed victim, staying strictly inside
    # coarse prior-usable cells and full 0.125 m onboard obstacle clearance.
    for dr in range(-pad, pad + 1, 2):
        for dc in range(-pad, pad + 1, 2):
            fc = (r0 + dr, c0 + dc)
            if not fgrid.contains(fc) or not usable[fc]:
                continue
            cxy = fgrid.center(fc)
            ccell = onboard_map.grid.cell(cxy)
            if not onboard_map.grid.contains(ccell) or not prior_coarse_usable[ccell]:
                continue
            d_a = float(np.linalg.norm(cxy - aerial))
            d_f = float(np.linalg.norm(cxy - fused))
            if d_a < min_standoff_m or d_f < min_standoff_m:
                continue
            d_cons = max(d_a, d_f)
            if d_cons > max_standoff_m or d_cons > cur_d_cons - min_improvement_m:
                continue
            if any(float(np.linalg.norm(cxy - ov)) < VICTIM_NO_RUNOVER_RADIUS_M + 0.25
                   for ov in other_victims
                   if float(np.linalg.norm(ov - aerial)) > 0.35 and float(np.linalg.norm(ov - fused)) > 0.35):
                continue
            face_yaw = math.atan2(target_ref[1] - cxy[1], target_ref[0] - cxy[0])
            vctp_cost = 1.0
            if vctp is not None:
                vr = vctp.check_pose(cxy[0], cxy[1], face_yaw)
                if vr.status != "PASS":
                    continue
                vctp_cost = vr.cost
            travel_d = float(np.linalg.norm(cxy - pose))
            if travel_d < 0.12 or travel_d > 2.4:
                continue
            score = (
                1.8 * abs(d_cons - ideal_standoff_m)
                + 0.7 * travel_d
                + 0.25 * min(vctp_cost, 10.0)
            )
            candidates.append((score, d_cons, face_yaw, cxy))

    candidates.sort(key=lambda item: item[0])
    for _, d_cons, face_yaw, cxy in candidates[:6]:
        route, status, meta = onboard_map.replan_with_audit(
            pose, cxy, vctp=vctp, start_yaw=yaw, max_vctp_retries=3,
        )
        if (
            route is not None
            and meta.get("vctp_all_passed", False)
            and meta.get("full_hard_verified", True)
            and float(np.min(np.linalg.norm(route - aerial[None, :], axis=1))) >= 0.95
            and float(np.min(np.linalg.norm(route - fused[None, :], axis=1))) >= 0.95
        ):
            return dict(
                approach_xy_m=[round(float(cxy[0]), 4), round(float(cxy[1]), 4)],
                approach_yaw_rad=round(face_yaw, 4),
                expected_conservative_standoff_m=round(d_cons, 3),
                route_xy_m=route.tolist(),
                replan_status=status,
                vctp_audit=meta.get("audit"),
            )
    return None


def plan_local_observation_approach(onboard_map, pose_xy, yaw, victim_xy, vctp,
                                    excluded_approaches, surface_z_m, live_obstacles_enu,
                                    min_standoff_m=1.22, max_standoff_m=1.75,
                                    confirmed_victim_xy=None):
    """Find a new recording position near a safe stop, with a verified departure."""
    grid = onboard_map.fine_grid
    pose = np.asarray(pose_xy[:2], dtype=float)
    target = np.asarray(victim_xy[:2], dtype=float)
    confirmed = target if confirmed_victim_xy is None else np.asarray(confirmed_victim_xy[:2], dtype=float)
    excluded = np.asarray(excluded_approaches, dtype=float).reshape(-1, 2)
    victim_z = _prior_elevation_m(target, onboard_map.grid, vctp, surface_z_m)
    r0, c0 = grid.cell(target)
    radius = math.ceil(max_standoff_m / grid.resolution)
    usable = onboard_map.usable_mask
    candidates = []
    for row in range(max(0, r0 - radius), min(grid.shape[0], r0 + radius + 1)):
        for col in range(max(0, c0 - radius), min(grid.shape[1], c0 + radius + 1)):
            if not usable[row, col]:
                continue
            xy = np.asarray(grid.center((row, col)))
            standoff = float(np.linalg.norm(xy - target))
            confirmed_standoff = float(np.linalg.norm(xy - confirmed))
            travel = float(np.linalg.norm(xy - pose))
            if not (min_standoff_m <= min(standoff, confirmed_standoff)
                    and max(standoff, confirmed_standoff) <= max_standoff_m
                    and 0.23 <= travel <= 2.5):
                continue
            if np.any(np.linalg.norm(excluded - xy, axis=1) < 0.23):
                continue
            facing = math.atan2(target[1] - xy[1], target[0] - xy[0])
            if vctp.check_pose(*xy, facing).status != "PASS":
                continue
            los = _terrain_los_penalty(xy, target, victim_z, onboard_map.grid, vctp, surface_z_m)
            clr_cache = getattr(onboard_map, "_clearance_cache", None)
            clearance = float(clr_cache[row, col]) if clr_cache is not None else 0.0
            score = (
                los + 3.0 * travel + 2.0 * abs(standoff - (min_standoff_m + max_standoff_m) / 2)
                - 2.0 * min(clearance, 0.60)
            )
            candidates.append((score, xy))

    attempted = []
    for _, point in sorted(candidates, key=lambda item: item[0]):
        if len(attempted) >= 6:
            break
        if any(float(np.linalg.norm(point - previous)) < 0.25 for previous in attempted):
            continue
        attempted.append(point)
        path, _, audit = onboard_map.replan_with_audit(
            pose, point, live_obstacles_enu, vctp=vctp, start_yaw=yaw,
            max_vctp_retries=1, goal_tol_m=0.16,
        )
        if path is None or len(path) < 2 or not audit.get("full_hard_verified"):
            continue
        end = path[-1]
        standoff = float(np.linalg.norm(end - target))
        confirmed_standoff = float(np.linalg.norm(end - confirmed))
        if not (min_standoff_m <= min(standoff, confirmed_standoff)
                and max(standoff, confirmed_standoff) <= max_standoff_m):
            continue
        if np.any(np.linalg.norm(excluded - end, axis=1) < 0.23):
            continue
        tangent = path[-1] - path[-2]
        departure = math.atan2(tangent[1], tangent[0])
        facing = math.atan2(target[1] - end[1], target[0] - end[0])
        if not vctp.audit_yaw_sweep(*end, departure, facing)["all_passed"]:
            continue
        return dict(
            status="PLANNED", planner="local_observation_approach",
            victim_xy_m=target.tolist(), approach_xy_m=end.tolist(),
            approach_yaw_rad=facing, standoff_m=standoff,
            route_xy_m=path.tolist(),
            route_length_m=float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
            vctp_audit=audit["audit"],
        )
    return None


def resolve_confirmation_outcome(victim, best_confirm, cargo_before, now_s,
                                 rover_est_xy, approach_xy, confirm_img_rel,
                                 attempt_logs=None, delivery_margin=None):
    """Bind report, delivery, and cargo decrement strictly to verified onboard confirmation.

    If `best_confirm` is missing or unconfirmed, preserves `cargo_before` unchanged and
    emits an `unverified_report` without any `delivery` event.
    If onboard confirmation succeeded but `delivery_margin` violates the hard pre-delivery
    distance ceiling (e.g., no VCTP-safe closer pose exists), preserves `cargo_before` and
    emits a confirmed `report` without wasting an out-of-range `delivery`.
    """
    vid = int(victim["id"])
    cargo_before = max(0, int(cargo_before))
    attempt_logs = list(attempt_logs or [])

    margin_blocked = bool(delivery_margin is not None and not delivery_margin.get("within_margin", True))
    if best_confirm and best_confirm.get("confirmed") and cargo_before > 0 and not margin_blocked:
        confirm_token = f"confirm_v{vid}_{round(float(now_s), 2)}"
        new_cargo = cargo_before - 1
        report_xy = best_confirm["fused_xy_m"]
        report_cov = best_confirm["fused_cov_enu"]
        sources = ["rover", "uav"]
        report_event = dict(
            type="report",
            track_id=vid,
            confirm_token=confirm_token,
            onboard_confirmed=True,
            timestamp_s=round(float(now_s), 3),
            xy=report_xy,
            covariance=report_cov,
            score=best_confirm["rover_score"],
            sources=sources,
            association_dist_m=best_confirm.get("association_dist_m"),
            checked_yaw_rad=best_confirm.get("checked_yaw_rad"),
            standoff_m=best_confirm.get("standoff_m"),
            delivery_margin=delivery_margin,
            frame_age_s=best_confirm.get("frame_age_s", 0.0),
            attempts=attempt_logs,
            evidence=confirm_img_rel,
            aerial_evidence=victim.get("evidence", [])[:2],
        )
        delivery_event = dict(
            type="delivery",
            track_id=vid,
            confirm_token=confirm_token,
            onboard_confirmed=True,
            timestamp_s=round(float(now_s) + 0.1, 3),
            estimated_xy=[round(float(rover_est_xy[0]), 4), round(float(rover_est_xy[1]), 4)],
            approach_xy_m=[round(float(approach_xy[0]), 4), round(float(approach_xy[1]), 4)],
            cargo_remaining=new_cargo,
            delivery_margin=delivery_margin,
            sources=sources,
        )
        return dict(
            delivered=True,
            leg_status="DELIVERED",
            confirm_token=confirm_token,
            cargo_remaining=new_cargo,
            report_xy=report_xy,
            report_cov=report_cov,
            sources=sources,
            skip_reason=None,
            events=[report_event, delivery_event],
        )

    if best_confirm and best_confirm.get("confirmed") and margin_blocked:
        confirm_token = f"confirm_v{vid}_{round(float(now_s), 2)}"
        report_xy = best_confirm["fused_xy_m"]
        report_cov = best_confirm["fused_cov_enu"]
        sources = ["rover", "uav"]
        skip_reason = "DELIVERY_MARGIN_EXCEEDED_NO_SAFE_REAPPROACH"
        report_event = dict(
            type="report",
            track_id=vid,
            confirm_token=confirm_token,
            onboard_confirmed=True,
            timestamp_s=round(float(now_s), 3),
            xy=report_xy,
            covariance=report_cov,
            score=best_confirm["rover_score"],
            sources=sources,
            association_dist_m=best_confirm.get("association_dist_m"),
            checked_yaw_rad=best_confirm.get("checked_yaw_rad"),
            standoff_m=best_confirm.get("standoff_m"),
            delivery_margin=delivery_margin,
            skip_reason=skip_reason,
            frame_age_s=best_confirm.get("frame_age_s", 0.0),
            attempts=attempt_logs,
            evidence=confirm_img_rel,
            aerial_evidence=victim.get("evidence", [])[:2],
        )
        return dict(
            delivered=False,
            leg_status="CONFIRMED_OUT_OF_DELIVERY_RANGE",
            confirm_token=confirm_token,
            cargo_remaining=cargo_before,
            report_xy=report_xy,
            report_cov=report_cov,
            sources=sources,
            skip_reason=skip_reason,
            events=[report_event],
        )

    reasons = [a.get("reject_reason") or a.get("skip_reason") for a in attempt_logs if a]
    skip_reason = (
        "NO_CARGO_REMAINING" if (best_confirm and best_confirm.get("confirmed") and cargo_before <= 0)
        else (reasons[-1] if reasons else "ONBOARD_UNCONFIRMED")
    )
    raw_scores = [a["raw_max_score"] for a in attempt_logs if a.get("raw_max_score") is not None]
    unverified_event = dict(
        type="unverified_report",
        track_id=vid,
        confirm_token=None,
        onboard_confirmed=False,
        timestamp_s=round(float(now_s), 3),
        xy=list(map(float, victim["mean_enu_m"])),
        covariance=victim["covariance_enu"],
        aerial_score=victim.get("max_score", victim.get("mean_score")),
        raw_max_score=max(raw_scores) if raw_scores else None,
        sources=["uav"],
        skip_reason=skip_reason,
        cargo_remaining=cargo_before,
        attempts=attempt_logs,
        evidence=confirm_img_rel,
        aerial_evidence=victim.get("evidence", [])[:2],
    )
    return dict(
        delivered=False,
        leg_status="UNVERIFIED_SKIP",
        confirm_token=None,
        cargo_remaining=cargo_before,
        report_xy=list(map(float, victim["mean_enu_m"])),
        report_cov=victim["covariance_enu"],
        sources=["uav"],
        skip_reason=skip_reason,
        events=[unverified_event],
    )
