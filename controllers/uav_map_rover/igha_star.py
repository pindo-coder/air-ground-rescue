"""IGHA*-inspired heading-aware kinodynamic search for a four-wheel skid-steer rover.

Searches continuous-heading pose states (x, y, yaw) inside the UAV-confirmed
corridor using skid-steer motion primitives (forward arcs, in-place turns, and
reverse maneuvers), verifying every intermediate pose with VCTP on the fine
terrain surface and guiding search via an obstacle-aware 2D Dijkstra heuristic.
"""
import heapq
import math

import numpy as np

from grid_route import center_mask
from survey_map import FREE, NEIGHBORS, Grid
from vctp import VctpChecker


N_HEADINGS = 16
HEADING_STEP_RAD = 2.0 * math.pi / N_HEADINGS


def _wrap(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _yaw_to_bin(yaw):
    return int(round((_wrap(yaw) % (2.0 * math.pi)) / HEADING_STEP_RAD)) % N_HEADINGS


def _bin_to_yaw(hbin):
    return _wrap((hbin % N_HEADINGS) * HEADING_STEP_RAD)


def _build_holonomic_heuristic(coarse_grid, coarse_usable, goal_xy, xy_step=0.25):
    """Backward 8-connected Dijkstra on a 0.25 m grid for informed hybrid search."""
    subdiv = max(1, int(round(coarse_grid.resolution / xy_step)))
    h_grid = Grid(
        coarse_grid.origin,
        coarse_grid.resolution / subdiv,
        (coarse_grid.shape[0] * subdiv, coarse_grid.shape[1] * subdiv),
    )
    usable = np.repeat(np.repeat(coarse_usable, subdiv, axis=0), subdiv, axis=1)
    goal_cell = h_grid.cell(goal_xy)
    dist_map = np.full(h_grid.shape, math.inf, dtype=float)
    if not h_grid.contains(goal_cell) or not usable[goal_cell]:
        return h_grid, usable, dist_map

    moves = (*NEIGHBORS, (-1, -1), (-1, 1), (1, -1), (1, 1))
    dist_map[goal_cell] = 0.0
    queue = [(0.0, goal_cell)]
    while queue:
        d, cell = heapq.heappop(queue)
        if d > dist_map[cell]:
            continue
        for dr, dc in moves:
            nxt = (cell[0] + dr, cell[1] + dc)
            if not h_grid.contains(nxt) or not usable[nxt]:
                continue
            nd = d + h_grid.resolution * math.hypot(dr, dc)
            if nd < dist_map[nxt]:
                dist_map[nxt] = nd
                heapq.heappush(queue, (nd, nxt))
    return h_grid, usable, dist_map


# Skid-steer motion primitives: (name, arc_length_m, delta_heading_bins, cost_multiplier)
PRIMITIVES = (
    ("forward", 0.55, 0, 1.00),
    ("forward", 0.55, 1, 1.03),
    ("forward", 0.55, -1, 1.03),
    ("forward", 0.55, 2, 1.10),
    ("forward", 0.55, -2, 1.10),
    ("turn", 0.00, 1, 0.22),
    ("turn", 0.00, -1, 0.22),
    ("turn", 0.00, 2, 0.36),
    ("turn", 0.00, -2, 0.36),
    ("reverse", -0.50, 0, 1.65),
    ("reverse", -0.50, 1, 1.75),
    ("reverse", -0.50, -1, 1.75),
)


def plan_igha_star(coarse_grid, states, vctp: VctpChecker, start_xy, goal_xy,
                   rover_radius_m, start_yaw=0.0, goal_yaw=None,
                   goal_tol_m=0.45, max_expansions=15000, heuristic_weight=1.55,
                   fine_usable_mask=None, fine_grid=None, allow_reverse=True,
                   allow_start_recovery=True):
    """Plan a VCTP-verified heading-aware route with skid-steer motion primitives."""
    start_xy = np.asarray(start_xy, dtype=float)
    goal_xy = np.asarray(goal_xy, dtype=float)

    use_fine_corridor = fine_usable_mask is not None and fine_grid is not None
    if use_fine_corridor:
        # Reduce fine usable mask to coarse grid via block-any so 0.125 m corridors around
        # onboard obstacles are never choked by 0.5 m inflation, while every dense step is
        # checked directly against fine_usable_mask.
        sub_r = max(1, fine_usable_mask.shape[0] // coarse_grid.shape[0])
        sub_c = max(1, fine_usable_mask.shape[1] // coarse_grid.shape[1])
        trimmed = fine_usable_mask[:coarse_grid.shape[0] * sub_r, :coarse_grid.shape[1] * sub_c]
        corridor_usable = trimmed.reshape(
            coarse_grid.shape[0], sub_r, coarse_grid.shape[1], sub_c
        ).any(axis=(1, 3))
    else:
        # Preserve the full rover_radius_m corridor clearance from UAV BLOCKED/UNKNOWN edges
        # so the rover never hugs overhanging brush/tree borders while VCTP checks fine terrain inside.
        corridor_usable = center_mask(coarse_grid, states, rover_radius_m)

    # Hybrid A* discretization: 0.50 m x 0.50 m x 22.5 deg bins storing continuous (x, y, yaw).
    h_grid, h_usable, h_dist = _build_holonomic_heuristic(coarse_grid, corridor_usable, goal_xy, xy_step=0.50)

    def _point_in_corridor(px, py):
        if use_fine_corridor:
            fc = fine_grid.cell((px, py))
            return fine_grid.contains(fc) and bool(fine_usable_mask[fc])
        sc = h_grid.cell((px, py))
        return h_grid.contains(sc) and bool(h_usable[sc])

    active_primitives = PRIMITIVES if allow_reverse else tuple(p for p in PRIMITIVES if p[0] != "reverse")

    fine_step = min(0.0625, 0.5 * float(vctp.surface.fine_grid.resolution))
    fine_step = max(fine_step, 1e-3)
    yaw_step = math.radians(7.5)

    stats = dict(
        expanded_nodes=0,
        vctp_queries=0,
        vctp_batch_calls=0,
        vctp_rejected_fail=0,
        vctp_rejected_unknown=0,
        uncached_transition_vetting=True,
        transition_step_m=round(fine_step, 4),
        transition_yaw_step_deg=round(math.degrees(yaw_step), 2),
    )

    raw_start_xy = np.array([float(start_xy[0]), float(start_xy[1])], dtype=float)
    raw_start_yaw = _wrap(float(start_yaw))
    start_bin = _yaw_to_bin(raw_start_yaw)
    start_check = vctp.check_pose(raw_start_xy[0], raw_start_xy[1], raw_start_yaw)
    stats["vctp_queries"] += 1
    start_candidates = []
    if start_check.status == "PASS":
        start_candidates.append((float(raw_start_xy[0]), float(raw_start_xy[1]), start_bin, raw_start_yaw, False, "none"))
    elif not allow_start_recovery:
        return dict(
            status="NO_ROUTE",
            reason=f"START_VCTP_{start_check.status}: {start_check.reason}",
            stats=stats,
        )
    else:
        # Real GPS jitter (~4 cm) + fine-DEM quantization (0.125 m) can align a single
        # fine-DEM spike under the belly at start_xy. Prefer 1-fine-cell GPS-uncertainty
        # offsets that preserve true IMU start_yaw, then nearest VCTP-passing headings.
        if start_check.status == "FAIL":
            for dx, dy in ((0.125, 0.0), (-0.125, 0.0), (0.0, 0.125), (0.0, -0.125),
                           (0.125, 0.125), (0.125, -0.125), (-0.125, 0.125), (-0.125, -0.125)):
                nx, ny = float(raw_start_xy[0] + dx), float(raw_start_xy[1] + dy)
                if not _point_in_corridor(nx, ny):
                    continue
                stats["vctp_queries"] += 1
                if vctp.check_pose(nx, ny, raw_start_yaw).status == "PASS":
                    start_candidates.append((nx, ny, start_bin, raw_start_yaw, True, "gps_jitter_1cell"))
        for dbin in range(1, N_HEADINGS // 2 + 1):
            for sign in (1, -1):
                cand_bin = (start_bin + sign * dbin) % N_HEADINGS
                cyaw = _bin_to_yaw(cand_bin)
                stats["vctp_queries"] += 1
                if vctp.check_pose(raw_start_xy[0], raw_start_xy[1], cyaw).status == "PASS":
                    start_candidates.append((float(raw_start_xy[0]), float(raw_start_xy[1]), cand_bin, cyaw, True, "heading_fallback"))
        if not start_candidates:
            return dict(
                status="NO_ROUTE",
                reason=f"START_VCTP_{start_check.status}: {start_check.reason}",
                stats=stats,
            )

    def heuristic(x, y, yaw):
        cell = h_grid.cell((x, y))
        h = h_dist[cell] if h_grid.contains(cell) and math.isfinite(h_dist[cell]) else math.dist((x, y), goal_xy)
        if goal_yaw is not None and math.dist((x, y), goal_xy) < 1.2:
            h += 0.15 * abs(_wrap(goal_yaw - yaw))
        return heuristic_weight * h

    # Normally start_candidates has 1 element (exact start). If start recovery was triggered,
    # skip trapped dead-end pockets (<= 32 expansions) across up to 4 valid recovery candidates.
    max_start_tries = 1 if start_check.status == "PASS" else min(4, len(start_candidates))
    goal_key = None
    poses = {}
    parents = {}
    motions = {}
    start_recovered = False
    start_recovery_mode = "none"
    recovered_start_xy = raw_start_xy.copy()
    actual_start_yaw = raw_start_yaw
    had_corridor = False

    for sx_try, sy_try, sbin_try, syaw_try, is_rec, rec_mode in start_candidates[:max_start_tries]:
        cand_xy = np.array([sx_try, sy_try], dtype=float)
        start_cell = h_grid.cell(cand_xy)
        if not h_grid.contains(start_cell) or not math.isfinite(h_dist[start_cell]):
            continue
        had_corridor = True

        start_key = (start_cell[0], start_cell[1], sbin_try)
        start_pose = (float(sx_try), float(sy_try), float(syaw_try))
        g_scores = {start_key: 0.0}
        poses = {start_key: start_pose}
        parents = {start_key: None}
        motions = {start_key: "start"}
        closed = set()
        queue = [(heuristic(*start_pose), 0.0, start_key)]
        goal_key = None
        expansions_this_try = 0

        while queue and stats["expanded_nodes"] < max_expansions:
            _, g_cur, key = heapq.heappop(queue)
            if key in closed or g_cur > g_scores.get(key, math.inf) + 1e-9:
                continue
            closed.add(key)
            stats["expanded_nodes"] += 1
            expansions_this_try += 1
            x, y, yaw = poses[key]
            prev_motion = motions[key]

            dist_goal = math.hypot(goal_xy[0] - x, goal_xy[1] - y)
            yaw_ok = goal_yaw is None or abs(_wrap(goal_yaw - yaw)) <= 0.35
            if dist_goal <= goal_tol_m and yaw_ok:
                goal_key = key
                start_recovered = is_rec
                start_recovery_mode = rec_mode
                recovered_start_xy = np.array([sx_try, sy_try], dtype=float)
                actual_start_yaw = syaw_try
                break

            hbin = key[2]
            # Build all candidate primitive transitions using the EXACT same chord + yaw-sweep
            # dense sampling geometry as `vctp.audit_path_and_sweep`, then evaluate all of them
            # in one vectorized, uncached `check_poses_batch` call.
            cand_specs = []
            batch_xs, batch_ys, batch_yaws = [], [], []
            for kind, ds, dbin, mult in active_primitives:
                nbin = (hbin + dbin) % N_HEADINGS
                nyaw = _bin_to_yaw(nbin)
                dy = _wrap(nyaw - yaw)

                if kind == "turn":
                    if abs(dy) <= 1e-4:
                        continue
                    nx, ny = x, y
                    n_steps = max(1, int(math.ceil(abs(dy) / yaw_step)))
                    s0 = len(batch_xs)
                    for k in range(1, n_steps + 1):
                        frac = k / n_steps
                        batch_xs.append(x)
                        batch_ys.append(y)
                        batch_yaws.append(_wrap(yaw + frac * dy))
                    s1 = len(batch_xs)
                    cand_specs.append((kind, ds, mult, nx, ny, nyaw, nbin, s0, s1))
                else:
                    # Compute kinematically consistent endpoint, then sample the exact executed chord.
                    sx, sy, sth = x, y, yaw
                    for _ in range(3):
                        mid_th = _wrap(sth + 0.5 * dy / 3.0)
                        sx += (ds / 3.0) * math.cos(mid_th)
                        sy += (ds / 3.0) * math.sin(mid_th)
                        sth = _wrap(sth + dy / 3.0)
                    nx, ny = sx, sy
                    if not _point_in_corridor(nx, ny):
                        continue
                    dist = math.hypot(nx - x, ny - y)
                    n_steps = max(1, int(math.ceil(dist / fine_step)), int(math.ceil(abs(dy) / yaw_step)))
                    corridor_ok = True
                    pxs, pys, pyaws = [], [], []
                    for k in range(1, n_steps + 1):
                        frac = k / n_steps
                        px = x + frac * (nx - x)
                        py = y + frac * (ny - y)
                        if not _point_in_corridor(px, py):
                            corridor_ok = False
                            break
                        pxs.append(px)
                        pys.append(py)
                        pyaws.append(_wrap(yaw + frac * dy))
                    if not corridor_ok:
                        continue
                    s0 = len(batch_xs)
                    batch_xs.extend(pxs)
                    batch_ys.extend(pys)
                    batch_yaws.extend(pyaws)
                    s1 = len(batch_xs)
                    cand_specs.append((kind, ds, mult, nx, ny, nyaw, nbin, s0, s1))

            if not cand_specs:
                continue

            stats["vctp_batch_calls"] += 1
            stats["vctp_queries"] += len(batch_xs)
            batch = vctp.check_poses_batch(batch_xs, batch_ys, batch_yaws)
            is_pass = batch["is_pass"]
            is_fail = batch["is_fail"]
            is_unknown = batch["is_unknown"]

            for kind, ds, mult, nx, ny, nyaw, nbin, s0, s1 in cand_specs:
                seg_pass = is_pass[s0:s1]
                if not bool(np.all(seg_pass)):
                    if bool(np.any(is_fail[s0:s1])):
                        stats["vctp_rejected_fail"] += 1
                    if bool(np.any(is_unknown[s0:s1])):
                        stats["vctp_rejected_unknown"] += 1
                    continue

                p_arr = np.abs(batch["pitch_deg"][s0:s1]) / vctp.max_pitch_deg
                r_arr = np.abs(batch["roll_deg"][s0:s1]) / vctp.max_roll_deg
                t_arr = batch["wheel_twist_m"][s0:s1] / vctp.max_wheel_twist_m
                b_arr = np.maximum(0.0, batch["max_belly_protrusion_m"][s0:s1]) / vctp.max_belly_protrusion_m
                mean_vctp_cost = float(np.mean(1.0 + 0.85 * p_arr**2 + 1.05 * r_arr**2 + 0.55 * t_arr**2 + 0.75 * b_arr**2))

                if kind == "turn":
                    step_cost = mult * mean_vctp_cost
                else:
                    switch_pen = (0.45 if (prev_motion == "forward" and kind == "reverse")
                                  or (prev_motion == "reverse" and kind == "forward") else 0.0)
                    step_cost = abs(ds) * mult * mean_vctp_cost + switch_pen

                ncell = h_grid.cell((nx, ny))
                nkey = (ncell[0], ncell[1], nbin)
                if nkey in closed:
                    continue
                ng = g_cur + step_cost
                if ng + 1e-6 >= g_scores.get(nkey, math.inf):
                    continue
                g_scores[nkey] = ng
                poses[nkey] = (nx, ny, nyaw)
                parents[nkey] = key
                motions[nkey] = kind
                heapq.heappush(queue, (ng + heuristic(nx, ny, nyaw), ng, nkey))

        if goal_key is not None or expansions_this_try > 32:
            break

    if not had_corridor:
        return dict(
            status="NO_ROUTE",
            reason="NO_CONFIRMED_CORRIDOR_TO_GOAL",
            stats=stats,
        )

    if goal_key is None:
        reason = ("VCTP_BLOCKED_OR_UNKNOWN_CORRIDOR: IGHA* found no VCTP-verified "
                  f"route (fail={stats['vctp_rejected_fail']}, unknown={stats['vctp_rejected_unknown']})")
        return dict(status="NO_ROUTE", reason=reason, stats=stats)

    # Reconstruct pose-annotated path.
    chain = []
    cur = goal_key
    while cur is not None:
        chain.append((poses[cur], motions[cur]))
        cur = parents[cur]
    chain.reverse()

    route_xyyaw = [[round(p[0], 4), round(p[1], 4), round(p[2], 4)] for p, _ in chain]
    motion_list = [m for _, m in chain]

    # Spatial polyline (deduplicating pure in-place turns for length & 2D preview compatibility).
    spatial = [route_xyyaw[0][:2]]
    for pose in route_xyyaw[1:]:
        if math.dist(pose[:2], spatial[-1]) > 1e-4:
            spatial.append(pose[:2])
    length_m = (float(np.linalg.norm(np.diff(np.asarray(spatial), axis=0), axis=1).sum())
                if len(spatial) > 1 else 0.0)
    heading_change = sum(
        abs(_wrap(route_xyyaw[i + 1][2] - route_xyyaw[i][2]))
        for i in range(len(route_xyyaw) - 1)
    )
    vctp_audit = vctp.audit_route(
        [p[:2] for p in route_xyyaw],
        [p[2] for p in route_xyyaw],
    )
    # Final uncached audit uses true measured start_yaw when unrecovered. If start recovery
    # was used, the transition from raw measured pose/yaw to route[0] is NOT safety-verified:
    # record explicit limited-recovery grading and full_hard_verified=False.
    audit_start_yaw = raw_start_yaw if not start_recovered else route_xyyaw[0][2]
    dense_audit = vctp.audit_path_and_sweep(
        [p[:2] for p in route_xyyaw],
        yaws=[p[2] for p in route_xyyaw],
        start_yaw=audit_start_yaw,
    )
    entry_transition_verified = bool((not start_recovered) and dense_audit["all_passed"])
    full_hard_verified = bool(vctp_audit["all_passed"] and dense_audit["all_passed"] and entry_transition_verified)
    vetting_grade = (
        "FULL_HARD_VERIFIED" if full_hard_verified
        else ("RECOVERED_START_LIMITED" if (vctp_audit["all_passed"] and dense_audit["all_passed"]) else "FAILED")
    )
    vctp_audit.update(
        uncached=True,
        start_recovered=start_recovered,
        start_recovery_mode=start_recovery_mode,
        recovery_offset_xy_m=[
            round(float(recovered_start_xy[0] - raw_start_xy[0]), 4),
            round(float(recovered_start_xy[1] - raw_start_xy[1]), 4),
        ],
        recovery_yaw_delta_rad=round(float(_wrap(actual_start_yaw - raw_start_yaw)), 4),
        raw_start_vctp_status=start_check.status,
        entry_transition_verified=entry_transition_verified,
        full_hard_verified=full_hard_verified,
        vetting_grade=vetting_grade,
        dense_checked_poses=dense_audit["checked_poses"],
        dense_path_poses=dense_audit["path_poses"],
        dense_sweep_poses=dense_audit["sweep_poses"],
        dense_fail_count=dense_audit["fail_count"],
        dense_unknown_count=dense_audit["unknown_count"],
        dense_all_passed=dense_audit["all_passed"],
        dense_first_failure=dense_audit["first_failure"],
        audit_step_m=dense_audit["audit_step_m"],
        audit_yaw_step_deg=dense_audit["audit_yaw_step_deg"],
    )
    if not vctp_audit["all_passed"] or not dense_audit["all_passed"]:
        ff = dense_audit.get("first_failure") or vctp_audit.get("first_failure") or {}
        reason = (
            f"VCTP_FINAL_UNCACHED_AUDIT_REJECTED: {ff.get('status', 'FAIL')} "
            f"{ff.get('reason', 'VCTP_FAILED')}@{ff.get('kind', 'path')}"
        )
        return dict(status="NO_ROUTE", reason=reason, vctp=vctp_audit, stats=stats)

    stats.update(
        length_m=round(length_m, 4),
        pose_waypoints=len(route_xyyaw),
        spatial_waypoints=len(spatial),
        turn_in_place_count=sum(m == "turn" for m in motion_list),
        reverse_count=sum(m == "reverse" for m in motion_list),
        total_heading_change_deg=round(math.degrees(heading_change), 2),
    )
    return dict(
        status="PLANNED",
        route_xy_m=spatial,
        route_xyyaw_m=route_xyyaw,
        motions=motion_list,
        route_length_m=length_m,
        vctp=vctp_audit,
        stats=stats,
    )
