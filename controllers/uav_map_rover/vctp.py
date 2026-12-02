"""VCTP-inspired four-wheel fine-terrain traversability check for ResearchRover.

Evaluates candidate vehicle poses (x, y, yaw) on a sensor-derived fine ground
surface (0.125 m resolution when available):
- four-wheel contact elevations (FL, FR, RL, RR),
- fitted support-plane pitch and roll,
- four-wheel twist / single-wheel step residual,
- chassis belly clearance against micro-obstacles (rocks, crests, steps).

Where fine ground evidence is missing (UNKNOWN / NaN), poses are kept UNKNOWN
rather than assumed passable, signalling the need for aerial refinement.
"""
from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter

from survey_map import FREE, Grid, despike_fine_ground, fill_fine_free_pinholes


# ResearchRover.proto four-wheel geometry (metres in body frame: +X forward, +Y left).
HALF_WHEELBASE_M = 0.150
HALF_TRACK_M = 0.205
WHEEL_RADIUS_M = 0.090
BELLY_HEIGHT_M = 0.090

WHEEL_OFFSETS_BODY = np.array([
    [+HALF_WHEELBASE_M, +HALF_TRACK_M],  # FL
    [+HALF_WHEELBASE_M, -HALF_TRACK_M],  # FR
    [-HALF_WHEELBASE_M, +HALF_TRACK_M],  # RL
    [-HALF_WHEELBASE_M, -HALF_TRACK_M],  # RR
], dtype=float)

BELLY_OFFSETS_BODY = np.array([
    [bx, by]
    for bx in (-0.21, 0.0, 0.21)
    for by in (-0.14, 0.0, 0.14)
], dtype=float)

ALL_OFFSETS_BODY = np.vstack((WHEEL_OFFSETS_BODY, BELLY_OFFSETS_BODY))


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class VctpResult:
    status: str  # "PASS" | "FAIL" | "UNKNOWN"
    reason: str
    pitch_deg: float
    roll_deg: float
    wheel_twist_m: float
    max_wheel_step_m: float
    max_belly_protrusion_m: float
    cost: float


class FineTerrainSurface:
    """Sensor-derived fine elevation layer gated strictly by confirmed FREE cells."""

    def __init__(self, fine_grid: Grid, fine_z_m: np.ndarray, coarse_grid: Grid,
                 coarse_states: np.ndarray, source: str = "uav_map_fine",
                 raw_fine_z_m: np.ndarray = None):
        self.fine_grid = fine_grid
        self.fine_z_m = np.asarray(fine_z_m, dtype=float)
        self.coarse_grid = coarse_grid
        self.coarse_states = np.asarray(coarse_states, dtype=np.int8)
        self.source = source
        # Pre-mask fine elevation strictly to confirmed FREE coarse cells for fast O(1) lookup.
        sub_r = max(1, self.fine_grid.shape[0] // self.coarse_grid.shape[0])
        sub_c = max(1, self.fine_grid.shape[1] // self.coarse_grid.shape[1])
        has_raw = raw_fine_z_m is not None
        raw_arr = np.asarray(raw_fine_z_m, dtype=float) if has_raw else None
        if (self.coarse_grid.shape[0] * sub_r == self.fine_grid.shape[0]
                and self.coarse_grid.shape[1] * sub_c == self.fine_grid.shape[1]):
            free_mask = np.repeat(np.repeat(self.coarse_states == FREE, sub_r, axis=0), sub_c, axis=1)
            self._free_z = np.where(free_mask, self.fine_z_m, np.nan)
            self._raw_free_z = np.where(free_mask, raw_arr, np.nan) if has_raw else self._free_z
        else:
            self._free_z = self.fine_z_m.copy()
            self._raw_free_z = raw_arr.copy() if has_raw else self._free_z
        self.has_raw_surface = bool(has_raw)
        self._ox = float(self.fine_grid.origin[0])
        self._oy = float(self.fine_grid.origin[1])
        self._inv_res = 1.0 / float(self.fine_grid.resolution)
        self._rows, self._cols = self.fine_grid.shape
        self._roughness_pen_cache = None

    def roughness_penalty(self) -> np.ndarray:
        """Cached 3x3 fine-elevation roughness cost hint to guide 2D A* away from micro-obstacles."""
        if self._roughness_pen_cache is None:
            fz = self._free_z
            valid = np.isfinite(fz)
            if np.any(valid):
                hi = maximum_filter(np.where(valid, fz, -1e6), size=3)
                lo = minimum_filter(np.where(valid, fz, 1e6), size=3)
                span = np.where(valid & (hi > -1e5) & (lo < 1e5), hi - lo, 0.0)
                self._roughness_pen_cache = np.where(
                    valid, np.clip((span - 0.055) * 28.0, 0.0, 12.0), 8.0
                ).astype(float)
            else:
                self._roughness_pen_cache = np.zeros(self.fine_grid.shape, dtype=float)
        return self._roughness_pen_cache

    @classmethod
    def from_uav_map(cls, map_path, dsm_fallback_path=None):
        map_path = Path(map_path)
        with np.load(map_path, allow_pickle=False) as data:
            states = data["states"]
            origin = tuple(map(float, data["origin_xy_m"]))
            res = float(data["resolution_m"])
            coarse_grid = Grid(origin, res, states.shape)
            coarse_z = data["ground_z_m"].astype(float)

            if "fine_ground_z_m" in data:
                fine_z = data["fine_ground_z_m"].astype(float)
                subdiv = max(1, fine_z.shape[0] // states.shape[0])
                fine_res = float(data["fine_resolution_m"]) if "fine_resolution_m" in data else res / subdiv
                raw_fine_z = fill_fine_free_pinholes(coarse_grid, fine_z, coarse_z, states, subdiv=subdiv).astype(float)
                clean_fine_z = despike_fine_ground(raw_fine_z).astype(float)
                fine_grid = Grid(origin, fine_res, clean_fine_z.shape)
                return cls(fine_grid, clean_fine_z, coarse_grid, states,
                           source="uav_map_fine", raw_fine_z_m=raw_fine_z)

        # Fallback: load 0.125 m sensor-derived DSM from aerial_products if present,
        # strictly gated by confirmed FREE cells and within 0.45 m of coarse ground.
        dsm_path = Path(dsm_fallback_path) if dsm_fallback_path else map_path.parent / "aerial_products/surface_dsm.tif"
        if dsm_path.is_file():
            with Image.open(dsm_path) as img:
                dsm = np.flipud(np.asarray(img, dtype=float))
            dsm[dsm < -9000.0] = np.nan
            subdiv = dsm.shape[0] // states.shape[0]
            if subdiv >= 1 and dsm.shape == (states.shape[0] * subdiv, states.shape[1] * subdiv):
                free_up = np.repeat(np.repeat(states == FREE, subdiv, axis=0), subdiv, axis=1)
                cz_up = np.repeat(np.repeat(coarse_z, subdiv, axis=0), subdiv, axis=1)
                near_ground = free_up & np.isfinite(dsm) & np.isfinite(cz_up) & (np.abs(dsm - cz_up) <= 0.45)
                # Under overhanging high canopy (> 0.90 m above confirmed FREE ground),
                # DSM records canopy top rather than the already-confirmed ground; use confirmed coarse z there.
                overhanging = free_up & np.isfinite(dsm) & np.isfinite(cz_up) & (dsm > cz_up + 0.90)
                fine_z = np.where(near_ground, dsm, np.where(overhanging, cz_up, np.nan))
                fine_grid = Grid(origin, res / subdiv, dsm.shape)
                return cls(fine_grid, fine_z, coarse_grid, states, source="aerial_products_dsm")

        return cls(coarse_grid, np.where(states == FREE, coarse_z, np.nan),
                   coarse_grid, states, source="coarse_ground_z")

    def sample_z(self, xy, raw: bool = False):
        """Sample fine ground height at ENU (N, 2) points; non-FREE or missing -> NaN."""
        pts = np.atleast_2d(np.asarray(xy, dtype=float))
        n = len(pts)
        if n == 0:
            return np.empty(0, dtype=float)
        src_z = self._raw_free_z if raw else self._free_z

        c_f = (pts[:, 0] - self._ox) * self._inv_res - 0.5
        r_f = (pts[:, 1] - self._oy) * self._inv_res - 0.5
        r0 = np.floor(r_f).astype(int)
        c0 = np.floor(c_f).astype(int)
        dr = r_f - r0
        dc = c_f - c0

        out = np.full(n, np.nan, dtype=float)
        in_b = (r0 >= 0) & (r0 + 1 < self._rows) & (c0 >= 0) & (c0 + 1 < self._cols)
        if np.any(in_b):
            rr, cc2 = r0[in_b], c0[in_b]
            z00 = src_z[rr, cc2]
            z01 = src_z[rr, cc2 + 1]
            z10 = src_z[rr + 1, cc2]
            z11 = src_z[rr + 1, cc2 + 1]
            ok = np.isfinite(z00) & np.isfinite(z01) & np.isfinite(z10) & np.isfinite(z11)
            idx = np.flatnonzero(in_b)[ok]
            if idx.size:
                a = dc[idx]
                b = dr[idx]
                out[idx] = ((1.0 - b) * ((1.0 - a) * z00[ok] + a * z01[ok])
                            + b * ((1.0 - a) * z10[ok] + a * z11[ok]))

        missing = ~np.isfinite(out)
        if np.any(missing):
            rn = np.floor((pts[missing, 1] - self._oy) * self._inv_res).astype(int)
            cn = np.floor((pts[missing, 0] - self._ox) * self._inv_res).astype(int)
            ins = (rn >= 0) & (rn < self._rows) & (cn >= 0) & (cn < self._cols)
            idx = np.flatnonzero(missing)[ins]
            if idx.size:
                out[idx] = src_z[rn[ins], cn[ins]]
        return out


class VctpChecker:
    """Four-wheel kinematic/geometric contact & belly-clearance checker."""

    def __init__(self, surface: FineTerrainSurface, max_pitch_deg=18.0, max_roll_deg=16.0,
                 max_wheel_twist_m=0.085, max_wheel_step_m=0.16, max_belly_protrusion_m=0.075):
        self.surface = surface
        self.max_pitch_deg = float(max_pitch_deg)
        self.max_roll_deg = float(max_roll_deg)
        self.max_wheel_twist_m = float(max_wheel_twist_m)
        self.max_wheel_step_m = float(max_wheel_step_m)
        self.max_belly_protrusion_m = float(max_belly_protrusion_m)

    def check_pose(self, x, y, yaw) -> VctpResult:
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -s], [s, c]], dtype=float)
        center = np.array([x, y], dtype=float)

        wheel_enu = center + WHEEL_OFFSETS_BODY @ rot.T
        belly_enu = center + BELLY_OFFSETS_BODY @ rot.T
        all_z = self.surface.sample_z(np.vstack((wheel_enu, belly_enu)))
        zw = all_z[:4]
        zb = all_z[4:]
        if getattr(self.surface, "has_raw_surface", False):
            zb_raw = self.surface.sample_z(belly_enu, raw=True)
            zb = np.fmax(zb, zb_raw)

        if not np.isfinite(zw).all() or int(np.count_nonzero(~np.isfinite(zb))) > 1:
            return VctpResult("UNKNOWN", "INSUFFICIENT_GROUND_EVIDENCE",
                              math.nan, math.nan, math.nan, math.nan, math.nan, math.inf)

        z_fl, z_fr, z_rl, z_rr = zw
        plane_c = 0.25 * (z_fl + z_fr + z_rl + z_rr)
        dz_dx = ((z_fl + z_fr) - (z_rl + z_rr)) / (4.0 * HALF_WHEELBASE_M)
        dz_dy = ((z_fl + z_rl) - (z_fr + z_rr)) / (4.0 * HALF_TRACK_M)

        pitch_deg = math.degrees(-math.atan(dz_dx))
        roll_deg = math.degrees(math.atan(dz_dy))
        wheel_twist_m = 0.25 * abs((z_fl + z_rr) - (z_fr + z_rl))
        max_wheel_step_m = max(
            abs(z_fl - z_rl), abs(z_fr - z_rr), abs(z_fl - z_fr), abs(z_rl - z_rr)
        )

        plane_belly = plane_c + BELLY_OFFSETS_BODY[:, 0] * dz_dx + BELLY_OFFSETS_BODY[:, 1] * dz_dy
        valid_b = np.isfinite(zb)
        protrusions = zb[valid_b] - plane_belly[valid_b]
        max_belly_protrusion_m = float(np.max(protrusions)) if protrusions.size else 0.0

        reasons = []
        if abs(pitch_deg) > self.max_pitch_deg:
            reasons.append(f"EXCESSIVE_PITCH({pitch_deg:.1f}deg)")
        if abs(roll_deg) > self.max_roll_deg:
            reasons.append(f"EXCESSIVE_ROLL({roll_deg:.1f}deg)")
        if wheel_twist_m > self.max_wheel_twist_m:
            reasons.append(f"WHEEL_TWIST_STEP({wheel_twist_m:.3f}m)")
        if max_wheel_step_m > self.max_wheel_step_m:
            reasons.append(f"WHEEL_DROP_STEP({max_wheel_step_m:.3f}m)")
        if max_belly_protrusion_m > self.max_belly_protrusion_m:
            reasons.append(f"BELLY_CLEARANCE({max_belly_protrusion_m:.3f}m)")

        if reasons:
            return VctpResult("FAIL", "; ".join(reasons),
                              pitch_deg, roll_deg, wheel_twist_m, max_wheel_step_m,
                              max_belly_protrusion_m, math.inf)

        cost = (
            1.0
            + 0.85 * (abs(pitch_deg) / self.max_pitch_deg) ** 2
            + 1.05 * (abs(roll_deg) / self.max_roll_deg) ** 2
            + 0.55 * (wheel_twist_m / self.max_wheel_twist_m) ** 2
            + 0.75 * (max(0.0, max_belly_protrusion_m) / self.max_belly_protrusion_m) ** 2
        )
        return VctpResult("PASS", "OK", pitch_deg, roll_deg, wheel_twist_m,
                          max_wheel_step_m, max_belly_protrusion_m, float(cost))

    def audit_route(self, route_xy, yaws=None):
        """Evaluate every pose along a route with VCTP and compute wheel-cell diversity."""
        pts = np.asarray(route_xy, dtype=float)
        if len(pts) == 0:
            return dict(checked_poses=0, pass_count=0, fail_count=0, unknown_count=0, pass_rate=0.0)
        if yaws is None:
            yaws = []
            for i in range(len(pts)):
                if i + 1 < len(pts):
                    d = pts[i + 1] - pts[i]
                elif i > 0:
                    d = pts[i] - pts[i - 1]
                else:
                    d = np.array([1.0, 0.0])
                yaws.append(math.atan2(d[1], d[0]))

        passes = fails = unknowns = 0
        max_pitch = max_roll = max_twist = max_step = max_protrusion = 0.0
        same_coarse = 0
        distinct_fine = 0
        first_failure = None

        for idx, ((x, y), yaw) in enumerate(zip(pts, yaws)):
            res = self.check_pose(x, y, yaw)
            c, s = math.cos(yaw), math.sin(yaw)
            rot = np.array([[c, -s], [s, c]], dtype=float)
            wheel_enu = np.array([x, y]) + WHEEL_OFFSETS_BODY @ rot.T
            coarse_cells = {self.surface.coarse_grid.cell(w) for w in wheel_enu}
            fine_cells = {self.surface.fine_grid.cell(w) for w in wheel_enu}
            if len(coarse_cells) == 1:
                same_coarse += 1
            if len(fine_cells) == 4:
                distinct_fine += 1

            if res.status == "PASS":
                passes += 1
            elif res.status == "FAIL":
                fails += 1
                if first_failure is None:
                    first_failure = dict(index=idx, xy_m=[round(float(x), 3), round(float(y), 3)],
                                         yaw_rad=round(float(yaw), 3), reason=res.reason)
            else:
                unknowns += 1
                if first_failure is None:
                    first_failure = dict(index=idx, xy_m=[round(float(x), 3), round(float(y), 3)],
                                         yaw_rad=round(float(yaw), 3), reason=res.reason)
            if math.isfinite(res.pitch_deg):
                max_pitch = max(max_pitch, abs(res.pitch_deg))
                max_roll = max(max_roll, abs(res.roll_deg))
                max_twist = max(max_twist, res.wheel_twist_m)
                max_step = max(max_step, res.max_wheel_step_m)
                max_protrusion = max(max_protrusion, res.max_belly_protrusion_m)

        n = len(pts)
        return dict(
            surface_source=self.surface.source,
            fine_resolution_m=self.surface.fine_grid.resolution,
            checked_poses=n,
            pass_count=passes,
            fail_count=fails,
            unknown_count=unknowns,
            pass_rate=round(passes / n, 4),
            all_passed=bool(passes == n),
            max_abs_pitch_deg=round(max_pitch, 2),
            max_abs_roll_deg=round(max_roll, 2),
            max_wheel_twist_m=round(max_twist, 4),
            max_wheel_step_m=round(max_step, 4),
            max_belly_protrusion_m=round(max_protrusion, 4),
            all_four_wheels_same_coarse_cell_count=same_coarse,
            all_four_wheels_distinct_fine_cells_count=distinct_fine,
            first_failure=first_failure,
        )

    def check_poses_batch(self, xs, ys, yaws):
        """Vectorized, uncached batch VCTP check mathematically identical to `check_pose`."""
        xs = np.asarray(xs, dtype=float).ravel()
        ys = np.asarray(ys, dtype=float).ravel()
        yaws = np.asarray(yaws, dtype=float).ravel()
        n = len(xs)
        if n == 0:
            empty_b = np.zeros(0, dtype=bool)
            empty_f = np.zeros(0, dtype=float)
            return dict(
                is_pass=empty_b, is_fail=empty_b, is_unknown=empty_b,
                pitch_deg=empty_f, roll_deg=empty_f, wheel_twist_m=empty_f,
                max_wheel_step_m=empty_f, max_belly_protrusion_m=empty_f,
            )

        c = np.cos(yaws)[:, None]
        s = np.sin(yaws)[:, None]
        ox = ALL_OFFSETS_BODY[None, :, 0]
        oy = ALL_OFFSETS_BODY[None, :, 1]
        px = xs[:, None] + ox * c - oy * s
        py = ys[:, None] + ox * s + oy * c

        pts = np.column_stack((px.ravel(), py.ravel()))
        z_all = self.surface.sample_z(pts).reshape(n, len(ALL_OFFSETS_BODY))
        zw = z_all[:, :4]
        zb = z_all[:, 4:]
        if getattr(self.surface, "has_raw_surface", False):
            b_pts = np.column_stack((px[:, 4:].ravel(), py[:, 4:].ravel()))
            zb_raw = self.surface.sample_z(b_pts, raw=True).reshape(n, len(BELLY_OFFSETS_BODY))
            zb = np.fmax(zb, zb_raw)

        is_unknown = (~np.isfinite(zw).all(axis=1)) | (np.count_nonzero(~np.isfinite(zb), axis=1) > 1)
        z_fl, z_fr, z_rl, z_rr = zw[:, 0], zw[:, 1], zw[:, 2], zw[:, 3]
        plane_c = 0.25 * (z_fl + z_fr + z_rl + z_rr)
        dz_dx = ((z_fl + z_fr) - (z_rl + z_rr)) / (4.0 * HALF_WHEELBASE_M)
        dz_dy = ((z_fl + z_rl) - (z_fr + z_rr)) / (4.0 * HALF_TRACK_M)

        pitch_deg = np.degrees(-np.arctan(dz_dx))
        roll_deg = np.degrees(np.arctan(dz_dy))
        wheel_twist_m = 0.25 * np.abs((z_fl + z_rr) - (z_fr + z_rl))
        max_wheel_step_m = np.maximum.reduce([
            np.abs(z_fl - z_rl),
            np.abs(z_fr - z_rr),
            np.abs(z_fl - z_fr),
            np.abs(z_rl - z_rr),
        ])

        plane_belly = (
            plane_c[:, None]
            + BELLY_OFFSETS_BODY[None, :, 0] * dz_dx[:, None]
            + BELLY_OFFSETS_BODY[None, :, 1] * dz_dy[:, None]
        )
        valid_b = np.isfinite(zb)
        with np.errstate(invalid="ignore"):
            protrusions = np.where(valid_b, zb - plane_belly, -np.inf)
            max_belly_protrusion_m = np.where(
                np.any(valid_b, axis=1), np.max(protrusions, axis=1), 0.0
            )
            is_fail = (~is_unknown) & (
                (np.abs(pitch_deg) > self.max_pitch_deg)
                | (np.abs(roll_deg) > self.max_roll_deg)
                | (wheel_twist_m > self.max_wheel_twist_m)
                | (max_wheel_step_m > self.max_wheel_step_m)
                | (max_belly_protrusion_m > self.max_belly_protrusion_m)
            )
        is_pass = (~is_unknown) & (~is_fail)
        return dict(
            is_pass=is_pass,
            is_fail=is_fail,
            is_unknown=is_unknown,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            wheel_twist_m=wheel_twist_m,
            max_wheel_step_m=max_wheel_step_m,
            max_belly_protrusion_m=max_belly_protrusion_m,
        )

    def audit_yaw_sweep(self, x, y, yaw_from, yaw_to, max_yaw_step_rad=math.radians(7.5)):
        """Uncached VCTP audit of an in-place turn sweep from `yaw_from` to `yaw_to`."""
        dyaw = _wrap_angle(float(yaw_to) - float(yaw_from))
        steps = max(1, int(math.ceil(abs(dyaw) / max(float(max_yaw_step_rad), 1e-3))))
        yaws = np.array([_wrap_angle(float(yaw_from) + dyaw * (k / steps)) for k in range(steps + 1)], dtype=float)
        xs = np.full(len(yaws), float(x), dtype=float)
        ys = np.full(len(yaws), float(y), dtype=float)
        batch = self.check_poses_batch(xs, ys, yaws)
        fails = int(np.count_nonzero(batch["is_fail"]))
        unknowns = int(np.count_nonzero(batch["is_unknown"]))
        passes = int(np.count_nonzero(batch["is_pass"]))
        first_failure = None
        bad = np.flatnonzero(~batch["is_pass"])
        if bad.size:
            bi = int(bad[0])
            res = self.check_pose(xs[bi], ys[bi], yaws[bi])
            first_failure = dict(
                index=bi,
                kind="yaw_sweep",
                xy_m=[round(float(x), 4), round(float(y), 4)],
                yaw_rad=round(float(yaws[bi]), 4),
                status=res.status,
                reason=res.reason,
            )
        return dict(
            all_passed=bool(passes == len(yaws)),
            checked_poses=len(yaws),
            pass_count=passes,
            fail_count=fails,
            unknown_count=unknowns,
            first_failure=first_failure,
        )

    def audit_path_and_sweep(self, route_xy, yaws=None, start_yaw=None,
                             max_trans_step_m=0.0625, max_yaw_step_rad=math.radians(7.5)):
        """Uncached dense PATH + SWEEP VCTP audit covering <= half-fine-cell transitions and turns."""
        pts = np.asarray(route_xy, dtype=float)
        if pts.ndim != 2 or len(pts) == 0:
            return dict(
                surface_source=self.surface.source,
                fine_resolution_m=self.surface.fine_grid.resolution,
                uncached=True,
                checked_poses=0,
                path_poses=0,
                sweep_poses=0,
                pass_count=0,
                fail_count=0,
                unknown_count=0,
                pass_rate=0.0,
                all_passed=False,
                first_failure=dict(kind="empty", reason="EMPTY_ROUTE"),
                failed_xy_m=[],
                unknown_xy_m=[],
            )

        step_m = min(float(max_trans_step_m), 0.5 * float(self.surface.fine_grid.resolution))
        step_m = max(step_m, 1e-3)
        yaw_step = max(float(max_yaw_step_rad), 1e-3)

        xs_list, ys_list, yaws_list, kinds_list = [], [], [], []

        def add_pose(px, py, pyaw, kind):
            xs_list.append(float(px))
            ys_list.append(float(py))
            yaws_list.append(_wrap_angle(float(pyaw)))
            kinds_list.append(kind)

        def add_sweep(px, py, yaw_a, yaw_b, kind):
            dy = _wrap_angle(float(yaw_b) - float(yaw_a))
            n_s = max(1, int(math.ceil(abs(dy) / yaw_step)))
            for k in range(n_s + 1):
                add_pose(px, py, float(yaw_a) + dy * (k / n_s), kind)

        if yaws is not None:
            yaw_arr = np.asarray(yaws, dtype=float).ravel()
            if len(yaw_arr) != len(pts):
                raise ValueError("yaws length must match route_xy length.")
            first_yaw = float(yaw_arr[0])
            if start_yaw is not None and abs(_wrap_angle(first_yaw - float(start_yaw))) > 1e-4:
                add_sweep(pts[0, 0], pts[0, 1], float(start_yaw), first_yaw, "entry_sweep")
            else:
                add_pose(pts[0, 0], pts[0, 1], first_yaw, "path")

            for i in range(len(pts) - 1):
                p0, p1 = pts[i], pts[i + 1]
                y0, y1 = float(yaw_arr[i]), float(yaw_arr[i + 1])
                dist = float(math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
                dy = _wrap_angle(y1 - y0)
                if dist <= 1e-6:
                    if abs(dy) > 1e-4:
                        add_sweep(p0[0], p0[1], y0, y1, "turn_sweep")
                    continue
                n_steps = max(1, int(math.ceil(dist / step_m)), int(math.ceil(abs(dy) / yaw_step)))
                for k in range(1, n_steps + 1):
                    frac = k / n_steps
                    add_pose(
                        p0[0] + frac * (p1[0] - p0[0]),
                        p0[1] + frac * (p1[1] - p0[1]),
                        y0 + frac * dy,
                        "path",
                    )
        else:
            # Compute segment headings from polyline geometry.
            seg_headings = []
            for i in range(len(pts) - 1):
                dx = float(pts[i + 1, 0] - pts[i, 0])
                dy = float(pts[i + 1, 1] - pts[i, 1])
                if math.hypot(dx, dy) > 1e-6:
                    seg_headings.append((i, math.atan2(dy, dx)))

            if not seg_headings:
                init_yaw = float(start_yaw) if start_yaw is not None else 0.0
                add_pose(pts[0, 0], pts[0, 1], init_yaw, "path")
            else:
                first_seg_yaw = seg_headings[0][1]
                if start_yaw is not None and abs(_wrap_angle(first_seg_yaw - float(start_yaw))) > 1e-4:
                    add_sweep(pts[0, 0], pts[0, 1], float(start_yaw), first_seg_yaw, "entry_sweep")
                else:
                    add_pose(pts[0, 0], pts[0, 1], first_seg_yaw, "path")

                prev_yaw = first_seg_yaw
                for i, seg_yaw in seg_headings:
                    p0, p1 = pts[i], pts[i + 1]
                    if abs(_wrap_angle(seg_yaw - prev_yaw)) > 1e-4:
                        add_sweep(p0[0], p0[1], prev_yaw, seg_yaw, "corner_sweep")
                    dist = float(math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
                    n_steps = max(1, int(math.ceil(dist / step_m)))
                    for k in range(1, n_steps + 1):
                        frac = k / n_steps
                        add_pose(
                            p0[0] + frac * (p1[0] - p0[0]),
                            p0[1] + frac * (p1[1] - p0[1]),
                            seg_yaw,
                            "path",
                        )
                    prev_yaw = seg_yaw

        xs = np.asarray(xs_list, dtype=float)
        ys = np.asarray(ys_list, dtype=float)
        yaw_vec = np.asarray(yaws_list, dtype=float)
        batch = self.check_poses_batch(xs, ys, yaw_vec)

        n = len(xs)
        passes = int(np.count_nonzero(batch["is_pass"]))
        fails = int(np.count_nonzero(batch["is_fail"]))
        unknowns = int(np.count_nonzero(batch["is_unknown"]))
        sweep_poses = sum(1 for k in kinds_list if "sweep" in k)
        path_poses = n - sweep_poses

        first_failure = None
        failed_xy = []
        unknown_xy = []
        bad_indices = np.flatnonzero(~batch["is_pass"])
        if bad_indices.size:
            bi = int(bad_indices[0])
            res = self.check_pose(xs[bi], ys[bi], yaw_vec[bi])
            first_failure = dict(
                index=bi,
                kind=kinds_list[bi],
                xy_m=[round(float(xs[bi]), 4), round(float(ys[bi]), 4)],
                yaw_rad=round(float(yaw_vec[bi]), 4),
                status=res.status,
                reason=res.reason,
            )
            seen_f = set()
            seen_u = set()
            for idx in bad_indices:
                cell_key = (int(math.floor((ys[idx] - self.surface._oy) * self.surface._inv_res)),
                            int(math.floor((xs[idx] - self.surface._ox) * self.surface._inv_res)))
                if batch["is_fail"][idx]:
                    if cell_key not in seen_f:
                        seen_f.add(cell_key)
                        failed_xy.append([round(float(xs[idx]), 4), round(float(ys[idx]), 4)])
                else:
                    if cell_key not in seen_u:
                        seen_u.add(cell_key)
                        unknown_xy.append([round(float(xs[idx]), 4), round(float(ys[idx]), 4)])

        valid_metrics = np.isfinite(batch["pitch_deg"])
        max_pitch = float(np.max(np.abs(batch["pitch_deg"][valid_metrics]))) if np.any(valid_metrics) else 0.0
        max_roll = float(np.max(np.abs(batch["roll_deg"][valid_metrics]))) if np.any(valid_metrics) else 0.0
        max_twist = float(np.max(batch["wheel_twist_m"][valid_metrics])) if np.any(valid_metrics) else 0.0
        max_step = float(np.max(batch["max_wheel_step_m"][valid_metrics])) if np.any(valid_metrics) else 0.0
        max_protrusion = float(np.max(batch["max_belly_protrusion_m"][valid_metrics])) if np.any(valid_metrics) else 0.0

        return dict(
            surface_source=self.surface.source,
            fine_resolution_m=self.surface.fine_grid.resolution,
            uncached=True,
            audit_step_m=round(step_m, 4),
            audit_yaw_step_deg=round(math.degrees(yaw_step), 2),
            checked_poses=n,
            path_poses=path_poses,
            sweep_poses=sweep_poses,
            pass_count=passes,
            fail_count=fails,
            unknown_count=unknowns,
            pass_rate=round(passes / n, 4),
            all_passed=bool(passes == n),
            max_abs_pitch_deg=round(max_pitch, 2),
            max_abs_roll_deg=round(max_roll, 2),
            max_wheel_twist_m=round(max_twist, 4),
            max_wheel_step_m=round(max_step, 4),
            max_belly_protrusion_m=round(max_protrusion, 4),
            first_failure=first_failure,
            failed_xy_m=failed_xy,
            unknown_xy_m=unknown_xy,
        )
