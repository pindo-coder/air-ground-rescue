"""Safe approach-point selection and onboard RGB-D confirmation for detected victims.

Consumes ONLY sensor-derived aerial victim candidates (`aerial_victims.json`),
the UAV traversability map (`uav_map.npz`), and onboard rover sensors.
Zero access to simulator ground truth.
"""
from itertools import permutations
from pathlib import Path
import math
import sys

import numpy as np
from scipy.ndimage import label as _nd_label

from grid_route import center_mask, plan_dual
from igha_star import fine_clearance_mask, plan_igha_star
from route_tracker import OnboardObstacleMap, _astar_on_mask
from survey_map import BLOCKED, FREE

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "controllers/search_agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "controllers/search_agent"))
from perception import covariance_intersection


def _mask_victims_on_states(grid, states, exclude_victims_xy, rover_radius_m,
                            exclusion_radius_m=0.60, start_xy=None,
                            active_victim_xy=None, active_exclusion_radius_m=0.52):
    """Return a copy of coarse `states` with detected victim footprints marked BLOCKED.

    Uses a tighter radius around `active_victim_xy` so `center_mask` does not double-inflate
    beyond comfortable delivery standoff, while keeping full `exclusion_radius_m` for others.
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


def select_victim_approach_point(grid, states, planning_cost, start_xy, victim_xy,
                                 rover_radius_m, vctp=None, planner_mode="igha_vctp",
                                 start_yaw=0.0, min_standoff_m=1.15, max_standoff_m=1.48,
                                 ideal_standoff_m=1.32, exclude_victims_xy=None,
                                 victim_exclusion_radius_m=0.60,
                                 extra_fine_blocked=None, excluded_approaches=None):
    """Select a safe confirmed approach pose beside a detected victim and plan a global route."""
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
        fine_cost = None

    # Search confirmed usable cells in a ring around the detected victim; expand to 1.58 m if tighter ring is empty.
    r0, c0 = grid.cell(victim_xy)
    d_start_to_victim = float(np.linalg.norm(victim_xy - start_xy))
    excl_pts = [np.asarray(p[:2], dtype=float) for p in (excluded_approaches or [])]
    ring_limits = [max_standoff_m] + ([1.58] if max_standoff_m < 1.579 else [])
    candidates = []
    for upper_standoff in ring_limits:
        pad = max(2, math.ceil((upper_standoff + 0.5) / grid.resolution))
        candidates = []
        for dr in range(-pad, pad + 1):
            for dc in range(-pad, pad + 1):
                cell = (r0 + dr, c0 + dc)
                if not grid.contains(cell):
                    continue
                xy = grid.center(cell)
                if excl_pts and any(float(np.linalg.norm(xy - ex)) < 0.85 for ex in excl_pts):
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
                # Pre-score locally with a light Euclidean tie-breaker before exact geodesic ranking below.
                d_start_to_cand = float(np.linalg.norm(xy - start_xy))
                close_pen = 14.0 * max(0.0, 1.24 - standoff)
                base_local_score = (
                    (0.0 if vctp_ok else 50.0)
                    + 1.4 * abs(standoff - ideal_standoff_m)
                    + close_pen
                    + 0.35 * t_cost
                    + 0.25 * min(vctp_cost, 10.0)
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

    # First compute confirmed fine A* paths so true geodesic near-side & flyby clearance govern ranking.
    last_reason = "NO_CONFIRMED_ROUTE"
    astar_candidates = []
    for _, base_local_score, standoff, approach_yaw, axy, vctp_ok in candidates[:10]:
        try:
            fine_path = _astar_on_mask(fine_grid, usable_fine, start_xy, axy, fine_cost)
            astar_path = OnboardObstacleMap._thin_route(fine_path, spacing_m=0.25)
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
            route_xy_m=astar_path.tolist(),
            route_length_m=astar_len,
            vctp_audit=vctp_audit,
        )

    deferred_igha = None
    has_clean_alternative = any(item[7] >= 1.35 for item in astar_candidates)
    for _, standoff, approach_yaw, axy, _, astar_path, astar_len, min_mid_d in astar_candidates:
        igha = plan_igha_star(
            grid, planning_states, vctp, start_xy, axy, rover_radius_m,
            start_yaw=start_yaw, goal_yaw=None, goal_tol_m=0.45,
            extra_fine_blocked=eff_fine_blocked,
        )
        if igha["status"] == "PLANNED":
            ipts = np.asarray(igha["route_xy_m"], dtype=float)
            igha_mid_d = float(np.min(np.linalg.norm(ipts[:-3] - victim_xy, axis=1))) if len(ipts) > 3 else standoff
            plan_doc = dict(
                status="PLANNED",
                planner="igha_vctp",
                victim_xy_m=victim_xy.tolist(),
                approach_xy_m=axy.tolist(),
                approach_yaw_rad=round(approach_yaw, 4),
                standoff_m=round(standoff, 3),
                route_xy_m=igha["route_xy_m"],
                route_xyyaw_m=igha["route_xyyaw_m"],
                route_length_m=float(igha["route_length_m"]),
                astar_length_m=astar_len,
                vctp_audit=igha["vctp"],
                igha_stats=igha["stats"],
            )
            if igha_mid_d < 1.15 and has_clean_alternative:
                if deferred_igha is None:
                    deferred_igha = plan_doc
                continue
            return plan_doc
        last_reason = igha.get("reason", "IGHA_NO_ROUTE")

    if deferred_igha is not None:
        return deferred_igha

    # If igha_vctp failed on fine bumps right near the victim, fall back to top geodesic A* candidate.
    _, standoff, approach_yaw, axy, _, astar_path, astar_len, _ = astar_candidates[0]
    vctp_audit = vctp.audit_route(astar_path)
    return dict(
        status="PLANNED",
        planner="astar_fallback",
        fallback_reason=last_reason,
        victim_xy_m=victim_xy.tolist(),
        approach_xy_m=axy.tolist(),
        approach_yaw_rad=round(approach_yaw, 4),
        standoff_m=round(standoff, 3),
        route_xy_m=astar_path.tolist(),
        route_length_m=astar_len,
        vctp_audit=vctp_audit,
    )


def plan_next_victim(grid, states, planning_cost, rover_xy, rover_yaw,
                     remaining_victims, rover_radius_m, vctp=None, planner_mode="igha_vctp",
                     exclude_victims_xy=None, extra_fine_blocked=None,
                     excluded_approaches_by_vid=None):
    """Select the shortest-route confirmed reachable detected victim from current rover pose."""
    all_exclude = (list(exclude_victims_xy) if exclude_victims_xy is not None
                   else [v["mean_enu_m"] for v in remaining_victims])
    excl_map = excluded_approaches_by_vid or {}
    plans = []
    for victim in remaining_victims:
        res = select_victim_approach_point(
            grid, states, planning_cost, rover_xy, victim["mean_enu_m"],
            rover_radius_m, vctp=vctp, planner_mode=planner_mode, start_yaw=rover_yaw,
            exclude_victims_xy=all_exclude,
            extra_fine_blocked=extra_fine_blocked,
            excluded_approaches=excl_map.get(victim["id"]),
        )
        res["victim_candidate"] = victim
        plans.append(res)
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
        return (-kept_count, float(plan["route_length_m"]) + 0.85 * rem_chain_m)

    reachable.sort(key=_plan_rank_key)
    return reachable[0], plans


def confirm_victim_onboard(detector, bgr, depth, pose_xy, yaw, roll, pitch,
                           score_min, victim_mean_enu, victim_cov_enu, max_assoc_m=1.8):
    """Run onboard rover RGB-D person detection and fuse with aerial ENU estimate if matched."""
    pose_2d = np.array([float(pose_xy[0]), float(pose_xy[1]), float(yaw)], dtype=float)
    pose_cov = np.diag([0.06 ** 2, 0.06 ** 2, 0.02 ** 2])
    detections = [
        d for d in detector.localize(bgr, depth, pose_2d, pose_cov, (float(roll), float(pitch)))
        if float(d["score"]) >= float(score_min)
    ]
    if not detections:
        return dict(confirmed=False, fused_xy_m=list(map(float, victim_mean_enu)),
                    fused_cov_enu=np.asarray(victim_cov_enu, dtype=float).tolist(),
                    rover_detections=0)

    target = np.asarray(victim_mean_enu, dtype=float)
    best = min(detections, key=lambda d: float(np.linalg.norm(d["mean"] - target)))
    dist = float(np.linalg.norm(best["mean"] - target))
    if dist > max_assoc_m:
        return dict(confirmed=False, fused_xy_m=target.tolist(),
                    fused_cov_enu=np.asarray(victim_cov_enu, dtype=float).tolist(),
                    rover_detections=len(detections), nearest_det_dist_m=round(dist, 3))

    fused_mean, fused_cov = covariance_intersection(
        target, np.asarray(victim_cov_enu, dtype=float), best["mean"], best["cov"]
    )
    return dict(
        confirmed=True,
        fused_xy_m=[round(float(fused_mean[0]), 4), round(float(fused_mean[1]), 4)],
        fused_cov_enu=[[round(float(v), 5) for v in row] for row in fused_cov],
        rover_xy_m=[round(float(best["mean"][0]), 4), round(float(best["mean"][1]), 4)],
        rover_score=round(float(best["score"]), 4),
        rover_depth_m=round(float(best["depth"]), 3),
        association_dist_m=round(dist, 3),
        rover_detections=len(detections),
    )
