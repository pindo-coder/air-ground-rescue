"""Export the regenerated Webots D scenario to a portable Gazebo Harmonic bundle."""

import argparse
import json
import math
from pathlib import Path
import random
import shutil
import struct
import xml.etree.ElementTree as ET

from export_gazebo_b import add_overview_gui, terrain_grid, terrain_normal, write_terrain_obj
from gazebo_d_robots import MIST_VISIBILITY_FLAG, add_drone, add_rover
from posture_casualty import ALL_POSTURES, build_posture_casualty_vrml, casualty_posture_vrml
from webots_static_scene import Parser, Placement, StaticScene, element, number_list


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "worlds" / "search_D.wbt"
DEFAULT_OUTPUT = ROOT / "gazebo" / "generated" / "D"
TILE_CELLS = 48
ROVER_PARKING_XYZ = (-60.0, -45.0, 2.0)

CASUALTY_MESH_KEYS = {"CASUALTY": "A", "SEARCH_VICTIM_2": "B", "SEARCH_VICTIM_3": "C"}
WEATHER_PRESETS = {
    "clear": None,
    "lowlight": {
        "ambient": "0.10 0.10 0.10 1",
        "background": "0.14 0.17 0.22 1",
        "intensities": (0.36, 0.16),
        "diffuses": (),
        "cast_shadows": None,
    },
    "fog": {
        "ambient": "0.62 0.65 0.68 1",
        "background": "0.70 0.74 0.77 1",
        "intensities": (0.36, 0.44),
        "diffuses": ("0.92 0.95 0.98 1", "0.80 0.86 0.92 1"),
        "cast_shadows": False,
        "scene_shadows": False,
    },
}
DYNAMIC_CROSSING = {
    "model": "dynamic_crossing_hazard",
    "path": [[-5.2, -18.2], [-5.2, -15.0]],
    "speed_mps": 0.25,
    "phase_s": 0.0,
    "size_m": [0.56, 0.56, 0.54],
    "height_m": 0.54,
    "color": "0.92 0.42 0.08 1",
    "yaw_rad": 0.0,
    "ground_offset_m": -0.03,
    "start_on_deployment": True,
}


def terrain_collision_tiles(output, grid):
    nx, ny, dx, dy, heights = grid
    directory = output / "collision"
    directory.mkdir(exist_ok=True)
    (directory / "ground.mtl").write_text("newmtl ground\nKd 1 1 1\n", encoding="ascii")
    for start_y in range(0, ny - 1, TILE_CELLS):
        for start_x in range(0, nx - 1, TILE_CELLS):
            end_x = min(start_x + TILE_CELLS, nx - 1)
            end_y = min(start_y + TILE_CELLS, ny - 1)
            width = end_x - start_x + 1
            path = directory / f"tile_{start_y}_{start_x}.obj"
            with path.open("w", encoding="ascii", newline="\n") as mesh:
                mesh.write("mtllib ground.mtl\nusemtl ground\n")
                for j in range(start_y, end_y + 1):
                    for i in range(start_x, end_x + 1):
                        mesh.write(f"v {number_list((i * dx, j * dy, heights[j * nx + i]))}\n")
                # Harmonic's DART mesh importer requires a normal for each vertex.
                for j in range(start_y, end_y + 1):
                    for i in range(start_x, end_x + 1):
                        mesh.write(f"vn {number_list(terrain_normal(grid, i, j))}\n")
                for j in range(end_y - start_y):
                    for i in range(width - 1):
                        sw = j * width + i + 1
                        se, nw, ne = sw + 1, sw + width, sw + width + 1
                        mesh.write(f"f {sw}//{sw} {se}//{se} {ne}//{ne}\n")
                        mesh.write(f"f {sw}//{sw} {ne}//{ne} {nw}//{nw}\n")
            yield path


def add_terrain(world, source, exporter, grid, damp=False):
    model = element(world, "model", name="terrain")
    Placement().child(source).write(model)
    element(model, "static", "true")
    link = element(model, "link", name="body")
    visual = element(link, "visual", name="surface")
    element(element(element(visual, "geometry"), "mesh"), "uri", "terrain.obj")
    shape, = source.fields["children"]
    exporter.material(visual, shape.fields["appearance"])
    if damp:
        rough = visual.find("./material/pbr/metal/roughness")
        if rough is not None:
            rough.text = "0.74"
    for path in terrain_collision_tiles(exporter.output, grid):
        collision = element(link, "collision", name=path.stem)
        uri = path.relative_to(exporter.output).as_posix()
        element(element(element(collision, "geometry"), "mesh"), "uri", uri)
    write_terrain_obj(exporter.output / "terrain.obj", grid)


def add_rover_parking_platform(world):
    platform = element(world, "model", name="rover_parking_platform")
    element(platform, "static", "true")
    x, y, z = ROVER_PARKING_XYZ
    element(platform, "pose", number_list((x, y, z - 0.11, 0, 0, 0)))
    link = element(platform, "link", name="support")
    collision = element(link, "collision", name="support")
    box = element(element(collision, "geometry"), "box")
    element(box, "size", "2 2 0.2")


def add_lights(world, nodes, intensities=(), diffuses=(), cast_shadows=None):
    for index, source in enumerate(node for node in nodes if node.kind == "DirectionalLight"):
        fields = source.fields
        light = element(world, "light", name="sun" if index == 0 else f"fill_{index}",
                        type="directional")
        shadows = fields.get("castShadows", False) if cast_shadows is None else cast_shadows
        diffuse = diffuses[index] if index < len(diffuses) else number_list((*fields.get("color", (1, 1, 1)), 1))
        intensity = intensities[index] if index < len(intensities) else fields["intensity"]
        element(light, "cast_shadows", str(shadows).lower())
        element(light, "diffuse", diffuse)
        element(light, "direction", number_list(fields["direction"]))
        element(light, "intensity", str(intensity))


def _fbm_field(size, seed, octaves=((6, 0.50), (12, 0.28), (24, 0.14), (48, 0.08))):
    """Synthesize a smooth normalized [0, 1] multi-octave value field using Pillow bicubic upsampling."""
    from PIL import Image

    rng = random.Random(seed)
    accum = [0.0] * (size * size)
    resample = getattr(Image, "Resampling", Image).BICUBIC
    for dim, weight in octaves:
        grid_img = Image.new("L", (dim, dim))
        grid_img.putdata([rng.randrange(256) for _ in range(dim * dim)])
        up = grid_img.resize((size, size), resample)
        pixels = getattr(up, "get_flattened_data", up.getdata)()
        for idx, val in enumerate(pixels):
            accum[idx] += weight * (val / 255.0)
    lo, hi = min(accum), max(accum)
    span = hi - lo if hi > lo else 1.0
    return [(v - lo) / span for v in accum]


def write_fog_texture(path, peak_alpha, seed=17):
    """Use feathered, fBm-modulated low-opacity sprites so overlapped particles blend smoothly."""
    from PIL import Image

    width = 128
    fbm = _fbm_field(width, seed)
    pixels = []
    for j in range(width):
        y = (2 * j + 1) / width - 1
        for i in range(width):
            x = (2 * i + 1) / width - 1
            r2 = x * x + y * y
            if i in (0, width - 1) or j in (0, width - 1) or r2 >= 1.0:
                alpha = 0
            else:
                radial = (1.0 - r2) ** 2.0
                wisp = 0.45 + 0.55 * fbm[j * width + i]
                alpha = max(0, min(255, round(peak_alpha * radial * wisp)))
            pixels.append((222, 230, 235, alpha))
    image = Image.new("RGBA", (width, width))
    image.putdata(pixels)
    image.save(path)


def write_dds_cubemap(path, face_paths, size=256):
    """Pack 6 cubemap face images (+X, -X, +Y, -Y, +Z, -Z) into an uncompressed BGRA8 DDS cubemap."""
    from PIL import Image

    resample = getattr(Image, "Resampling", Image).BILINEAR
    pitch = size * 4
    # DDS_HEADER (124 bytes): CAPS|HEIGHT|WIDTH|PITCH|PIXELFORMAT, A8R8G8B8, CUBEMAP ALL 6 FACES
    header = struct.pack(
        "<4s7I11I8I4I",
        b"DDS ",
        124,
        0x0000100F,  # DDSD_CAPS | HEIGHT | WIDTH | PITCH | PIXELFORMAT
        size,
        size,
        pitch,
        0,
        1,           # mipMapCount = 1
        *([0] * 11),
        32,          # ddspf.dwSize
        0x00000041,  # DDPF_RGB | DDPF_ALPHAPIXELS
        0,           # fourCC (uncompressed)
        32,          # dwRGBBitCount
        0x00FF0000,  # R mask
        0x0000FF00,  # G mask
        0x000000FF,  # B mask
        0xFF000000,  # A mask
        0x00001008,  # DDSCAPS_COMPLEX | DDSCAPS_TEXTURE
        0x0000FE00,  # DDSCAPS2_CUBEMAP | ALL 6 FACES
        0,
        0,
    )
    with Path(path).open("wb") as out:
        out.write(header)
        for face_path in face_paths:
            with Image.open(face_path) as img:
                rgb = img.convert("RGB").resize((size, size), resample)
                raw = rgb.tobytes()
                bgra = bytearray(size * size * 4)
                bgra[0::4] = raw[2::3]
                bgra[1::4] = raw[1::3]
                bgra[2::4] = raw[0::3]
                bgra[3::4] = b"\xff" * (size * size)
                out.write(bgra)


def add_skybox(scene, output, weather):
    """Attach a procedural overcast stratus (fog) or mountain (clear) DDS skybox to OGRE2."""
    sky_dir = ROOT / "worlds" / "textures" / "sky"
    face_order = ("right", "left", "top", "bottom", "front", "back")
    if weather == "fog":
        import fog_atmosphere

        fog_atmosphere.ensure_misty_skybox_assets(force=False)
        faces = [sky_dir / f"{fog_atmosphere.SKY_PREFIX}_{f}.jpg" for f in face_order]
        dds_name = "misty_skybox.dds"
    elif weather == "clear":
        faces = [sky_dir / f"mountains_{f}.jpg" for f in face_order]
        dds_name = "clear_skybox.dds"
    else:
        return
    if not all(p.is_file() for p in faces):
        return
    write_dds_cubemap(output / dds_name, faces, size=256)
    sky = element(scene, "sky")
    element(sky, "cubemap_uri", dds_name)


def _write_double_sided_quad_obj(path):
    """Write a unit 1x1 UV-mapped double-sided horizontal quad in local XY for mist ribbons."""
    Path(path).write_text(
        "# Double-sided mist ribbon quad\n"
        "v -0.5 -0.5 0.0\n"
        "v  0.5 -0.5 0.0\n"
        "v  0.5  0.5 0.0\n"
        "v -0.5  0.5 0.0\n"
        "vt 0.0 0.0\n"
        "vt 1.0 0.0\n"
        "vt 1.0 1.0\n"
        "vt 0.0 1.0\n"
        "vn 0.0 0.0 1.0\n"
        "vn 0.0 0.0 -1.0\n"
        "f 1/1/1 2/2/1 3/3/1\n"
        "f 1/1/1 3/3/1 4/4/1\n"
        "f 1/1/2 3/3/2 2/2/2\n"
        "f 1/1/2 4/4/2 3/3/2\n",
        encoding="ascii",
    )


def add_valley_mist_banks(world, output, terrain, grid, seed=71):
    """Port Webots 20261128 perimeter + inner gully mist ribbons with depth/LiDAR visibility isolation."""
    import fog_atmosphere

    fog_atmosphere.ensure_misty_skybox_assets(force=False)
    mist_src = fog_atmosphere.TEX_DIR / fog_atmosphere.MIST_TEX_NAME
    if not mist_src.is_file():
        return
    mist_tex = fog_atmosphere.MIST_TEX_NAME
    shutil.copyfile(mist_src, output / mist_tex)
    quad_obj = "mist_quad.obj"
    _write_double_sided_quad_obj(output / quad_obj)

    nx, ny, dx, dy, heights = grid
    tx, ty, tz = terrain.fields["translation"]

    def _sample_z(px, py):
        ci = max(0, min(nx - 1, int(round((px - tx) / dx))))
        rj = max(0, min(ny - 1, int(round((py - ty) / dy))))
        bz = float(tz + heights[rj * nx + ci])
        return fog_atmosphere._distant_hill_z(px, py, bz)

    def _safe_max_z(cx, cy, sx, sy):
        return max(
            _sample_z(cx + ox * sx, cy + oy * sy)
            for ox in (-0.45, 0.0, 0.45)
            for oy in (-0.45, 0.0, 0.45)
        )

    model = element(world, "model", name="valley_mist_banks")
    element(model, "static", "true")
    link = element(model, "link", name="ribbons")

    rng = random.Random(seed)
    ribbons = []
    # 1. Outer mountain mist banks (28 ribbons matching fog_atmosphere.py)
    for r_min, r_max, count, (sx, sy), (dz_lo, dz_hi) in (
        (48.0, 62.0, 14, (18.0, 14.0), (1.2, 3.6)),
        (64.0, 82.0, 14, (24.0, 18.0), (2.4, 5.8)),
    ):
        for k in range(count):
            ang = 2.0 * math.pi * (k + rng.uniform(-0.20, 0.20)) / count
            rad = rng.uniform(r_min, r_max)
            x = rad * math.cos(ang) * 1.12
            y = rad * math.sin(ang) * 0.88
            z = _safe_max_z(x, y, sx, sy) + rng.uniform(dz_lo, dz_hi)
            yaw = ang + rng.uniform(-0.5, 0.5)
            ribbons.append((f"outer_mist_{len(ribbons)}", x, y, z, 0.0, 0.0, yaw, sx, sy))

    # 2. Inner gully & hollow mist ribbons (16 ribbons matching fog_atmosphere.py)
    gully_spots = (
        (-1.5, -13.0, 10.5, 7.5), (1.5, -6.5, 11.5, 8.0), (-0.5, 1.0, 12.0, 8.5),
        (2.0, 8.0, 12.0, 8.5), (0.0, 14.5, 13.0, 9.0),
        (11.0, -14.0, 12.0, 8.5), (16.0, -8.5, 12.5, 9.0), (22.0, 2.0, 13.5, 9.5),
        (-16.0, 8.0, 12.5, 9.0), (-11.0, 16.0, 13.0, 9.0), (14.0, 16.5, 13.0, 9.0),
        (28.0, -15.0, 13.0, 9.0), (-26.0, 14.0, 13.5, 9.5), (30.0, 14.0, 14.0, 9.5),
        (7.0, -21.0, 12.0, 8.5), (-7.5, 22.0, 13.5, 9.5),
    )
    for gx, gy, sx, sy in gully_spots:
        z = _safe_max_z(gx, gy, sx, sy) + rng.uniform(0.80, 1.85)
        yaw = rng.uniform(-0.8, 0.8)
        ribbons.append((f"gully_mist_{len(ribbons)}", gx, gy, z, 0.0, 0.0, yaw, sx, sy))

    for name, x, y, z, roll, pitch, yaw, sx, sy in ribbons:
        vis = element(link, "visual", name=name)
        element(vis, "pose", number_list((x, y, z, roll, pitch, yaw)))
        element(vis, "cast_shadows", "false")
        element(vis, "visibility_flags", str(MIST_VISIBILITY_FLAG))
        mesh = element(element(vis, "geometry"), "mesh")
        element(mesh, "uri", quad_obj)
        element(mesh, "scale", number_list((sx, sy, 1.0)))
        mat = element(vis, "material")
        element(mat, "diffuse", "0.86 0.90 0.92 1")
        element(mat, "emissive", "0.24 0.27 0.29 1")
        element(mat, "double_sided", "true")
        metal = element(element(mat, "pbr"), "metal")
        element(metal, "albedo_map", mist_tex)
        element(metal, "roughness", "1.0")
        element(metal, "metalness", "0.0")


def add_fog_emitter(link, name, texture, center, size, particle_width, rate, lifetime,
                    scale_rate=0.15, min_velocity=0.05, max_velocity=0.16):
    emitter = element(link, "particle_emitter", name=name, type="box")
    for tag, value in (
        ("pose", number_list((*center, 0, 0, 0))),
        ("emitting", "true"), ("size", number_list(size)),
        ("particle_size", number_list((particle_width,) * 3)),
        ("rate", str(rate)), ("lifetime", str(lifetime)),
        ("min_velocity", str(min_velocity)), ("max_velocity", str(max_velocity)),
        ("scale_rate", str(scale_rate)),
        ("particle_scatter_ratio", "0"),
    ):
        element(emitter, tag, value)
    material = element(emitter, "material")
    element(material, "diffuse", "1 1 1 1")
    element(element(element(material, "pbr"), "metal"), "albedo_map", texture)


def add_valley_fog(world, output, terrain, grid):
    """Use local relief for overlapping ground mist, with a fainter haze above the valley."""
    ground_texture = "valley_fog.png"
    haze_texture = "valley_haze.png"
    write_fog_texture(output / ground_texture, peak_alpha=72, seed=17)
    write_fog_texture(output / haze_texture, peak_alpha=46, seed=29)

    element(world, "plugin", filename="gz-sim-particle-emitter-system",
            name="gz::sim::systems::ParticleEmitter")
    cloud = element(world, "model", name="valley_fog")
    element(cloud, "static", "true")
    link = element(cloud, "link", name="fog")

    nx, ny, dx, dy, heights = grid
    x, y, z = terrain.fields["translation"]
    columns, rows = 4, 3
    low_ground = []
    for row in range(rows):
        j0, j1 = row * (ny - 1) // rows, (row + 1) * (ny - 1) // rows
        for column in range(columns):
            i0, i1 = column * (nx - 1) // columns, (column + 1) * (nx - 1) // columns
            samples = sorted(heights[j * nx + i] for j in range(j0, j1 + 1)
                             for i in range(i0, i1 + 1))
            # Use the lower quartile so mist pools in hollows and leaves ridge tops exposed.
            floor = z + samples[len(samples) // 4]
            low_ground.append(floor)
            add_fog_emitter(
                link, f"ground_mist_{row}_{column}", ground_texture,
                (x + (i0 + i1) * dx / 2, y + (j0 + j1) * dy / 2, floor + 2.0),
                ((i1 - i0) * dx * 1.25, (j1 - j0) * dy * 1.25, 4.2),
                particle_width=6.2, rate=14, lifetime=12, scale_rate=0.16,
            )

    sx, sy = (nx - 1) * dx, (ny - 1) * dy
    haze_base = sorted(low_ground)[len(low_ground) // 2]
    add_fog_emitter(
        link, "valley_haze", haze_texture, (x + sx / 2, y + sy / 2, haze_base + 7.5),
        (sx, sy, 6.5), particle_width=10.5, rate=22, lifetime=12, scale_rate=0.18,
    )


def add_dynamic_crossing(world):
    spec = DYNAMIC_CROSSING
    model = element(world, "model", name=spec["model"])
    element(model, "static", "true")
    # Start outside the survey area until the environment system activates the route.
    element(model, "pose", number_list((*ROVER_PARKING_XYZ[:2], -1, 0, 0, 0)))
    link = element(model, "link", name="body")
    for tag in ("visual", "collision"):
        part = element(link, tag, name=tag)
        geometry = element(element(part, "geometry"), "box")
        element(geometry, "size", number_list(spec["size_m"]))
        if tag == "visual":
            element(element(part, "material"), "diffuse", spec["color"])


def apply_casualty_postures(named, postures):
    if len(postures) > len(CASUALTY_MESH_KEYS):
        raise ValueError("D has at most three casualty postures per world.")
    for i, (name, mesh_key) in enumerate(CASUALTY_MESH_KEYS.items()):
        original = named[name]
        vrml = casualty_posture_vrml(name, postures[i % len(postures)], mesh_key)
        replacement, = Parser(vrml, original.source).world()
        original.fields.update(replacement.fields)


_RANDOM_SHIRT_COLORS = (
    ("crimson", ".76 .14 .14"),
    ("orange", ".88 .42 .08"),
    ("olive", ".36 .42 .22"),
    ("mustard", ".82 .68 .16"),
    ("light_gray", ".82 .82 .80"),
    ("charcoal", ".24 .25 .27"),
    ("teal", ".14 .48 .50"),
    ("brown", ".46 .28 .18"),
    ("burgundy", ".48 .14 .22"),
    ("sky_blue", ".38 .62 .84"),
)
_RANDOM_PANTS_COLORS = (
    ".18 .20 .24",
    ".44 .40 .30",
    ".26 .30 .22",
    ".30 .22 .16",
    ".12 .12 .13",
    ".48 .48 .50",
)


def _sample_scene_d_victims(config, seed, count=3, random_clothing=False, postures=None, victim_zone="full"):
    """Offline Scene D casualty placement sampler (full or central gully/ruins zone)."""
    import sys
    import numpy as np
    from scipy.ndimage import distance_transform_edt, label

    eval_dir = str(ROOT / "evaluation")
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)
    from metrics import height_at

    terrain = json.loads((ROOT / "evaluation/search/D.json").read_text(encoding="utf-8"))
    base_b = json.loads((ROOT / "evaluation/scenarios/B.json").read_text(encoding="utf-8"))
    scene_d_path = ROOT / "config/scenes/D.json"
    veg = (json.loads(scene_d_path.read_text(encoding="utf-8")).get("vegetation", {})
           if scene_d_path.is_file() else {})
    is_central = str(victim_zone) == "central"
    rng = random.Random((2000 + int(seed)) if is_central else int(seed))

    (bx0, by0), (bx1, by1) = config["bounds_enu_m"]
    margin = 2.5 if (bx1 - bx0) <= 25 else 6.0
    x_lo, x_hi = (-3.4, 3.2) if is_central else (bx0 + margin, bx1 - margin)
    y_lo, y_hi = (-6.2, 2.3) if is_central else (by0 + margin, by1 - margin)
    deploy_xy = tuple(config["deployment_xy_enu_m"])

    trees = terrain.get("forest", {}).get("trees", [])
    bushes = terrain.get("forest", {}).get("bushes", [])
    screens = veg.get("understory_screens", []) + veg.get("low_branch_screens", [])
    obstacles = base_b.get("obstacles", []) + (terrain.get("obstacles", []) if is_central else [])

    reach_info = None
    if is_central:
        res = 0.25
        xs = np.arange(-24.875, 25.0, res)
        ys = np.arange(-20.875, 21.0, res)
        xg, yg = np.meshgrid(xs, ys)
        zg = np.vectorize(lambda x, y: height_at(terrain, float(x), float(y)))(xg, yg)
        slope = np.degrees(np.arctan(np.hypot(np.gradient(zg, res, axis=1), np.gradient(zg, res, axis=0))))
        blocked = slope > 18.0
        for obs in obstacles:
            ox, oy = obs["xy"]
            sx, sy, sz = obs["size"]
            if sz < 0.08:
                continue
            yaw = obs.get("yaw", 0.0)
            cs, sn = math.cos(yaw), math.sin(yaw)
            dx, dy = xg - ox, yg - oy
            blocked |= (np.abs(cs * dx + sn * dy) <= 0.5 * sx) & (np.abs(-sn * dx + cs * dy) <= 0.5 * sy)
        for b in bushes:
            bx, by = b["xy"]
            blocked |= np.hypot(xg - bx, yg - by) <= b.get("radius", 0.55)
        for t in trees:
            tx, ty = t["xy"]
            blocked |= np.hypot(xg - tx, yg - ty) <= max(float(t.get("trunk_radius", 0.28)), 0.35)
        for ux, uy in veg.get("understory_screens", []):
            blocked |= np.hypot(xg - ux, yg - uy) <= 1.25
        for lx, ly in veg.get("low_branch_screens", []):
            blocked |= np.hypot(xg - lx, yg - ly) <= 1.15
        clear_m = distance_transform_edt(~blocked) * res
        comp, _ = label(clear_m >= 0.38, structure=np.ones((3, 3)))
        si = (int((deploy_xy[1] - ys[0]) / res), int((deploy_xy[0] - xs[0]) / res))
        reach_info = (xs, ys, res, comp, comp[si])

    def _slope_deg(x, y, delta=0.45):
        dx_s = (height_at(terrain, x + delta, y) - height_at(terrain, x - delta, y)) / (2.0 * delta)
        dy_s = (height_at(terrain, x, y + delta) - height_at(terrain, x, y - delta)) / (2.0 * delta)
        return math.degrees(math.atan(math.hypot(dx_s, dy_s)))

    victims = []
    min_pair = 3.6 if is_central else (4.0 if (bx1 - bx0) <= 25 else 7.5)
    max_slope = 13.5 if is_central else 14.5
    tree_pad = 2.25 if is_central else 2.6
    bush_pad = 1.65 if is_central else 1.7
    obs_pad = 1.4 if is_central else 1.5
    posture_seq = list(postures) if postures else ["supine"] * count
    for idx in range(1, count + 1):
        chosen = None
        bounds_tries = (
            [(x_lo, x_hi, y_lo, y_hi, 6000), (-3.4, 9.5, -6.2, 5.0, 4000)]
            if is_central else [(x_lo, x_hi, y_lo, y_hi, 1200)]
        )
        for cur_x_lo, cur_x_hi, cur_y_lo, cur_y_hi, iters in bounds_tries:
            for _ in range(iters):
                x = rng.uniform(cur_x_lo, cur_x_hi)
                y = rng.uniform(cur_y_lo, cur_y_hi)
                if math.hypot(x - deploy_xy[0], y - deploy_xy[1]) < 4.5:
                    continue
                if any(math.hypot(x - v["xy"][0], y - v["xy"][1]) < min_pair for v in victims):
                    continue
                if _slope_deg(x, y) > max_slope:
                    continue
                if any(math.hypot(x - t["xy"][0], y - t["xy"][1]) < tree_pad for t in trees):
                    continue
                if any(math.hypot(x - b["xy"][0], y - b["xy"][1]) < bush_pad for b in bushes):
                    continue
                if is_central and any(math.hypot(x - sx, y - sy) < 2.15 for sx, sy in screens):
                    continue
                if any(math.hypot(x - o["xy"][0], y - o["xy"][1]) < (max(o["size"][:2]) * 0.65 + obs_pad) for o in obstacles):
                    continue
                if is_central:
                    if (0.8 <= x <= 7.2 and -7.2 <= y <= -4.4) or (-2.8 <= x <= 0.8 and 2.3 <= y <= 5.2):
                        continue
                    xs_r, ys_r, res_r, comp_r, main_id = reach_info
                    ic, ir = int(round((x - xs_r[0]) / res_r)), int(round((y - ys_r[0]) / res_r))
                    ring_ok = False
                    for dr in range(-6, 7):
                        for dc in range(-6, 7):
                            rr_i, cc_i = ir + dr, ic + dc
                            if 0 <= rr_i < comp_r.shape[0] and 0 <= cc_i < comp_r.shape[1] and comp_r[rr_i, cc_i] == main_id:
                                if 1.15 <= math.hypot(xs_r[cc_i] - x, ys_r[rr_i] - y) <= 1.48:
                                    ring_ok = True
                                    break
                        if ring_ok:
                            break
                    if not ring_ok:
                        continue
                chosen = (round(x, 2), round(y, 2))
                break
            if chosen is not None:
                break
        if chosen is None:
            raise RuntimeError(f"Failed to sample valid random victim #{idx} for seed={seed} (zone={victim_zone})")
        color_name, shirt_rgb = rng.choice(_RANDOM_SHIRT_COLORS) if random_clothing else ("default_blue", None)
        pants_rgb = rng.choice(_RANDOM_PANTS_COLORS) if random_clothing else None
        posture = posture_seq[(idx - 1) % len(posture_seq)]
        victims.append(dict(
            id=idx,
            xy=list(chosen),
            yaw_rad=round(rng.uniform(-math.pi, math.pi), 4),
            posture=posture,
            shirt_name=color_name,
            shirt_rgb=shirt_rgb,
            pants_rgb=pants_rgb,
        ))
    return victims, terrain


def apply_sampled_casualties(named, *, victim_zone="full", victim_seed=None,
                             random_clothing=False, postures=()):
    """Place casualties at sampled full/central Scene D poses (and optional clothing/postures)."""
    import sys

    eval_dir = str(ROOT / "evaluation")
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)
    from metrics import height_at

    map_cfg = json.loads((ROOT / "config" / "scenes" / "uav_mapping_full_D.json").read_text(encoding="utf-8"))
    seed = 5 if victim_seed is None else int(victim_seed)
    sampled, terrain = _sample_scene_d_victims(
        map_cfg, seed=seed, count=len(CASUALTY_MESH_KEYS),
        random_clothing=bool(random_clothing),
        postures=list(postures) if postures else None,
        victim_zone=str(victim_zone),
    )

    def elev(x, y):
        return float(height_at(terrain, float(x), float(y)))

    for (def_name, mesh_key), vic in zip(CASUALTY_MESH_KEYS.items(), sampled):
        original = named[def_name]
        vrml = build_posture_casualty_vrml(
            def_name,
            original.fields.get("name", def_name.lower()),
            vic["xy"],
            vic["yaw_rad"],
            elev,
            posture=vic.get("posture", "supine"),
            mesh_key=mesh_key,
            shirt_rgb=vic.get("shirt_rgb"),
            pants_rgb=vic.get("pants_rgb"),
        )
        replacement, = Parser(vrml, original.source).world()
        original.fields.update(replacement.fields)

    return dict(
        base_scenario=terrain.get("base_scenario", "B"),
        search_case="D",
        victim_zone=str(victim_zone),
        victim_seed=seed,
        random_clothing=bool(random_clothing),
        report_tolerance_m=terrain.get("report_tolerance_m", 1.0),
        delivery_tolerance_m=terrain.get("delivery_tolerance_m", 1.8),
        victims=[
            dict(
                id=v["id"],
                xy=v["xy"],
                yaw_rad=v["yaw_rad"],
                posture=v.get("posture", "supine"),
                color=v.get("shirt_name", "default_blue"),
            )
            for v in sampled
        ],
    )


def add_gui(world, viewpoint):
    eye = viewpoint.fields["position"]
    forward = (-eye[0], -eye[1], 2 - eye[2])
    pitch = math.atan2(-forward[2], math.hypot(*forward[:2]))
    yaw = math.atan2(forward[1], forward[0])
    gui = add_overview_gui(world, (*eye, 0, pitch, yaw))
    for title, topic, picker in (
        ("Rover RGB", "/rover/rgb", "false"),
        ("Rover Depth", "/rover/depth", "false"),
        ("Drone RGB", "/drone/rgb_preview", "false"),
    ):
        image = element(gui, "plugin", filename="ImageDisplay", name=title)
        layout = element(image, "gz-gui")
        element(layout, "title", title)
        element(layout, "property", "docked", key="state", type="string")
        element(layout, "property", "320", key="width", type="double")
        element(layout, "property", "240", key="height", type="double")
        element(image, "topic", topic)
        element(image, "topic_picker", picker)


def write_environment(output, config, terrain, grid, dynamic_obstacle=False, scene_variant=None):
    nx, ny, dx, dy, flat = grid
    aerial = config["aerial"]
    routes = [
        {"model": "drone", "path": aerial["path"], "speed_mps": aerial["speed_mps"],
         "phase_s": 0.0, "altitude_enu_m": aerial["altitude_enu_m"]}
    ]
    for obstacle in config["moving_obstacles"]:
        routes.append({
            "model": obstacle["def"].lower(),
            "path": obstacle["path"],
            "speed_mps": obstacle["speed_mps"],
            "phase_s": obstacle["phase_s"],
            "height_m": obstacle["size"][2],
        })
    if dynamic_obstacle:
        routes.append(DYNAMIC_CROSSING)
    runtime = {
        "origin": terrain.fields["translation"][:2],
        "spacing": [dx, dy],
        "heights": [flat[j * nx:(j + 1) * nx] for j in range(ny)],
        "rover_parking_xyz": ROVER_PARKING_XYZ,
        "spherical_origin": {
            "surface_model": "EARTH_WGS84",
            "world_frame_orientation": "ENU",
            "latitude_deg": 0.0,
            "longitude_deg": 0.0,
            "elevation_m": 0.0,
            "heading_deg": 0.0,
        },
        "routes": routes,
    }
    if scene_variant is not None:
        runtime["scene_variant"] = scene_variant
    (output / "environment.json").write_text(json.dumps(runtime), encoding="utf-8")
    shutil.copyfile(ROOT / "gazebo" / "rescue_d_environment.py", output / "rescue_d_environment.py")
    shutil.copyfile(ROOT / "controllers" / "disaster_environment" / "motion.py", output / "motion.py")
    shutil.copyfile(ROOT / "gazebo" / "run_d.sh", output / "run.sh")
    (output / "run.sh").chmod(0o755)


def export(output, *, postures=(), weather="clear", dynamic_obstacle=False,
           victim_zone="full", central_victims=False, victim_seed=None, random_clothing=False):
    if central_victims:
        victim_zone = "central"
        if victim_seed is None:
            victim_seed = 5
    source = SOURCE.read_text(encoding="utf-8")
    nodes = Parser(source, SOURCE).world()
    named = {node.name: node for node in nodes if node.name}
    truth_override = None
    if victim_seed is not None or str(victim_zone) == "central" or random_clothing:
        truth_override = apply_sampled_casualties(
            named,
            victim_zone=victim_zone,
            victim_seed=victim_seed,
            random_clothing=random_clothing,
            postures=postures,
        )
    elif postures:
        apply_casualty_postures(named, postures)
    world_info = next(node for node in nodes if node.kind == "WorldInfo")
    friction = {entry.fields["material1"]: entry.fields["coulombFriction"][0]
                for entry in world_info.fields["contactProperties"]}
    config = json.loads((ROOT / "config" / "scenes" / "D.json").read_text(encoding="utf-8"))
    terrain = named["TERRAIN"]
    grid = terrain_grid(terrain)
    sdf = ET.Element("sdf", version="1.10")
    world = element(sdf, "world", name="search_d")
    physics = element(world, "physics", name="default", type="ignored")
    element(physics, "max_step_size", "0.002")
    element(physics, "real_time_factor", "1.0")
    scene = element(world, "scene")
    preset = WEATHER_PRESETS[weather] or {
        "ambient": "0.5 0.5 0.5 1",
        "background": "0.62 0.73 0.81 1",
        "intensities": (),
        "diffuses": (),
        "cast_shadows": None,
    }
    element(scene, "ambient", preset["ambient"])
    element(scene, "background", preset["background"])
    if preset.get("scene_shadows") is False:
        element(scene, "shadows", "false")
    output.mkdir(parents=True, exist_ok=True)
    add_skybox(scene, output, weather)

    spherical = element(world, "spherical_coordinates")
    element(spherical, "surface_model", "EARTH_WGS84")
    element(spherical, "world_frame_orientation", "ENU")
    element(spherical, "latitude_deg", "0.0")
    element(spherical, "longitude_deg", "0.0")
    element(spherical, "elevation", "0.0")
    element(spherical, "heading_deg", "0.0")

    # A world with explicit plugins needs Gazebo's base world systems as well.
    for filename, name in (
        ("physics", "Physics"), ("user-commands", "UserCommands"),
        ("scene-broadcaster", "SceneBroadcaster"), ("imu", "Imu"),
        ("navsat", "NavSat"), ("contact", "Contact"),
    ):
        element(world, "plugin", filename=f"gz-sim-{filename}-system",
                name=f"gz::sim::systems::{name}")
    sensors = element(world, "plugin", filename="gz-sim-sensors-system", name="gz::sim::systems::Sensors")
    element(sensors, "render_engine", "ogre2")
    environment = element(world, "plugin", filename="gz-sim-python-system-loader-system",
                          name="gz::sim::systems::PythonSystemLoader")
    element(environment, "module_name", "rescue_d_environment")
    add_lights(
        world, nodes,
        intensities=preset["intensities"],
        diffuses=preset["diffuses"],
        cast_shadows=preset["cast_shadows"],
    )
    add_gui(world, named["SCENE_VIEW"])

    exporter = StaticScene(ROOT, output)
    add_terrain(world, terrain, exporter, grid, damp=(weather == "fog"))
    add_rover_parking_platform(world)
    if weather == "fog":
        add_valley_fog(world, output, terrain, grid)
        add_valley_mist_banks(world, output, terrain, grid)
    if dynamic_obstacle:
        add_dynamic_crossing(world)
    for node in nodes:
        if node is not terrain and node.kind in {"Solid", "Shape"}:
            exporter.static_model(world, node)
    for node in named["D_FOREST"].fields["children"]:
        exporter.static_model(world, node)
    add_rover(world, named["ROVER"], exporter, friction)
    add_drone(world, named["OBSERVER_DRONE"], exporter, config["aerial"]["image_period_s"])
    exporter.copy_assets()
    scene_variant = dict(
        weather=weather,
        postures=list(postures),
        dynamic_obstacle=bool(dynamic_obstacle),
        victim_zone=str(victim_zone),
        victim_seed=victim_seed,
        random_clothing=bool(random_clothing),
    )
    write_environment(output, config, terrain, grid, dynamic_obstacle, scene_variant=scene_variant)
    if truth_override is not None:
        (output / "truth_override.json").write_text(
            json.dumps(truth_override, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    path = output / "search_d.sdf"
    ET.indent(sdf, space="  ")
    ET.ElementTree(sdf).write(path, encoding="utf-8", xml_declaration=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--postures", nargs="+", choices=ALL_POSTURES, default=(),
                        help="Use one to three postures in casualty order, cycling shorter lists")
    parser.add_argument("--weather", choices=WEATHER_PRESETS, default="clear")
    parser.add_argument("--dynamic-obstacle", action="store_true",
                        help="Add the post-survey crossing obstacle from Webots 3d33264")
    parser.add_argument("--victim-zone", choices=("full", "central"), default="full",
                        help="Victim placement region in Scene D: full bounds or central hazardous zone.")
    parser.add_argument("--central-victims", action="store_true",
                        help="Place all 3 casualties inside the central gully/ruins hazard zone (defaults --victim-seed to 5).")
    parser.add_argument("--victim-seed", type=int, default=None,
                        help="Explicit integer seed for randomized victim spawning in Scene D.")
    parser.add_argument("--random-clothing", action="store_true",
                        help="Randomize victim shirt & pants colors when sampling victims.")
    args = parser.parse_args()
    if len(args.postures) > len(CASUALTY_MESH_KEYS):
        parser.error("--postures accepts at most three values for D")
    if not SOURCE.is_file():
        parser.error("run python3 tools/build_search_worlds.py --case D first")
    print(export(
        args.output.resolve(),
        postures=args.postures,
        weather=args.weather,
        dynamic_obstacle=args.dynamic_obstacle,
        victim_zone=args.victim_zone,
        central_victims=args.central_victims,
        victim_seed=args.victim_seed,
        random_clothing=args.random_clothing,
    ))


if __name__ == "__main__":
    main()
