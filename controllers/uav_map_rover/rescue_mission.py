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
from route_tracker import OnboardObstacleMap, _astar_on_mask
from survey_map import BLOCKED, FREE

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "controllers/search_agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "controllers/search_agent"))
from perception import covariance_intersection

VICTIM_NO_RUNOVER_RADIUS_M = 0.65
ROVER_HALF_DIAGONAL_M = 0.254  # hypot(0.150, 0.205) wheel corner envelope
TURN_SWEEP_CLEARANCE_RADIUS_M = 0.36
DEFAULT_IDEAL_STANDOFF_M = 1.32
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
                            active_victim_xy=None, active_exclusion_radius_m=0.52):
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


def select_victim_approach_point(grid, states, planning_cost, start_xy, victim_xy,
                                 rover_radius_m, vctp=None, planner_mode="igha_vctp",
                                 start_yaw=0.0, min_standoff_m=1.15, max_standoff_m=1.48,
                                 ideal_standoff_m=None, exclude_victims_xy=None,
                                 victim_exclusion_radius_m=0.60,
                                 extra_fine_blocked=None, excluded_approaches=None):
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
    exhausted_count = 0
    for _, standoff, approach_yaw, axy, _, astar_path, astar_len, min_mid_d in astar_candidates[:4]:
        igha = plan_igha_star(
            grid, planning_states, vctp, start_xy, axy, rover_radius_m,
            start_yaw=start_yaw, goal_yaw=None, goal_tol_m=0.45,
            max_expansions=5000,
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
        if (igha.get("stats") or {}).get("expanded_nodes", 0) >= 4900:
            exhausted_count += 1
            if exhausted_count >= 2:
                break

    if deferred_igha is not None:
        return deferred_igha

    # Hard geometric vetting (Batch 1A invariant): A* fallback is permitted ONLY if the candidate
    # passes full uncached PATH + SWEEP VCTP verification (never bypass VCTP on fallback).
    for _, standoff, approach_yaw, axy, _, astar_path, astar_len, _ in astar_candidates[:6]:
        vctp_audit = vctp.audit_path_and_sweep(astar_path, start_yaw=start_yaw)
        if not vctp_audit["all_passed"]:
            ff = vctp_audit.get("first_failure") or {}
            last_reason = (
                f"ASTAR_FALLBACK_VCTP_REJECTED: {ff.get('status', 'FAIL')} "
                f"{ff.get('reason', 'VCTP_FAILED')}@{ff.get('kind', 'path')}"
            )
            continue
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

    dual = plan_dual(grid, states, start_xy, candidates[0][4], rover_radius_m, planning_cost)
    return dict(
        status="NO_ROUTE",
        reason=last_reason,
        victim_xy_m=victim_xy.tolist(),
        approach_xy_m=candidates[0][4].tolist(),
        dual_route=dual,
    )


def _candidate_priority_tier(victim: dict) -> int:
    """Rank high-support multi-view candidates ahead of marginal 2-view low-score clues."""
    if "views" not in victim:
        return 0
    views = int(victim.get("views", 0))
    max_score = float(victim.get("max_score", victim.get("mean_score", 0.0)))
    if views >= 3 or max_score >= 0.60:
        return 0
    return 1


def plan_next_victim(grid, states, planning_cost, rover_xy, rover_yaw,
                     remaining_victims, rover_radius_m, vctp=None, planner_mode="igha_vctp",
                     exclude_victims_xy=None, ideal_standoff_m=None,
                     extra_fine_blocked=None, excluded_approaches_by_vid=None):
    """Select the highest-priority, bottleneck-safe, shortest-tour confirmed reachable victim."""
    all_exclude = (list(exclude_victims_xy) if exclude_victims_xy is not None
                   else [v["mean_enu_m"] for v in remaining_victims])
    excl_map = excluded_approaches_by_vid or {}
    plans = []
    # Plan high-confidence Tier-0 candidates first; only plan marginal Tier-1 clues if no Tier-0 victim is reachable.
    tier0 = [v for v in remaining_victims if _candidate_priority_tier(v) == 0]
    tier1 = [v for v in remaining_victims if _candidate_priority_tier(v) != 0]
    for group in (tier0, tier1):
        if not group:
            continue
        for victim in group:
            res = select_victim_approach_point(
                grid, states, planning_cost, rover_xy, victim["mean_enu_m"],
                rover_radius_m, vctp=vctp, planner_mode=planner_mode, start_yaw=rover_yaw,
                ideal_standoff_m=ideal_standoff_m, exclude_victims_xy=all_exclude,
                extra_fine_blocked=extra_fine_blocked,
                excluded_approaches=excl_map.get(victim["id"]),
            )
            res["victim_candidate"] = victim
            res["priority_tier"] = _candidate_priority_tier(victim)
            plans.append(res)
        if any(p["status"] == "PLANNED" for p in plans):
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
                           radius_95_m=None):
    """Run onboard rover RGB-D person detection with freshness & diagnostic reporting."""
    target = np.asarray(victim_mean_enu, dtype=float)
    pose_xy_arr = np.asarray(pose_xy[:2], dtype=float)
    standoff_m = round(float(np.linalg.norm(pose_xy_arr - target)), 3)
    checked_yaw = round(float(yaw), 4)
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
        assoc_limit_m=round(assoc_limit, 3),
        frame_age_s=round(float(frame_age_s), 4),
    )

    if stationary_s is not None and float(stationary_s) < float(min_stationary_s):
        return dict(base_fail, reject_reason="NOT_SETTLED")
    if frame_age_s is not None and float(frame_age_s) > float(max_frame_age_s):
        return dict(base_fail, reject_reason="STALE_FRAME")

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

    best = min(detections, key=lambda d: float(np.linalg.norm(d["mean"] - target)))
    dist = float(np.linalg.norm(best["mean"] - target))
    if dist > assoc_limit:
        return dict(
            base_fail,
            reject_reason="ASSOC_DIST_EXCEEDED",
            rover_detections=len(detections),
            raw_detections=len(all_dets),
            raw_max_score=raw_max_score,
            nearest_det_dist_m=round(dist, 3),
            diagnostics=det_diag,
        )

    fused_mean, fused_cov = covariance_intersection(
        target, np.asarray(victim_cov_enu, dtype=float), best["mean"], best["cov"]
    )
    return dict(
        confirmed=True,
        reject_reason="OK",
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
        if route is not None and meta.get("vctp_all_passed", False) and meta.get("full_hard_verified", True):
            return dict(
                approach_xy_m=[round(float(cxy[0]), 4), round(float(cxy[1]), 4)],
                approach_yaw_rad=round(face_yaw, 4),
                expected_conservative_standoff_m=round(d_cons, 3),
                route_xy_m=route.tolist(),
                replan_status=status,
                vctp_audit=meta.get("audit"),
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
