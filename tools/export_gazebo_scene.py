"""Unified Gazebo Harmonic bundle exporter for ALL Webots rescue scenes (A, B, C, D, smoke).

Reuses the exact terrain-tiling, skybox, fog/mist-bank, 4WD 3-crate rover, and quadrotor
drone builders from `export_gazebo_d.py` / `gazebo_d_robots.py` so every Webots scene
exports into a self-contained, ROS 2 Jazzy + Gazebo Sim Harmonic compatible bundle.
"""

import argparse
import json
import math
from pathlib import Path
import random
import shutil
import sys
import xml.etree.ElementTree as ET

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from export_gazebo_b import terrain_grid
from export_gazebo_d import (
    WEATHER_PRESETS,
    add_gui,
    add_lights,
    add_rover_parking_platform,
    add_skybox,
    add_terrain,
    add_valley_fog,
    add_valley_mist_banks,
    export as export_d,
)
from gazebo_d_robots import add_drone, add_rover
from posture_casualty import ALL_POSTURES, casualty_posture_vrml
from webots_static_scene import Node, Parser, StaticScene, element, number_list


ROOT = TOOLS_DIR.parent
ALL_CASES = ("A", "B", "C", "D", "smoke")

# Default aerial lawnmower patrol paths & rover staging for scenes without a built-in ObserverDrone.
SCENE_DEFAULTS = {
    "A": {
        "aerial_altitude_m": 19.0,
        "aerial_speed_mps": 3.5,
        "aerial_path": [
            [-18.0, -12.0], [18.0, -12.0], [18.0, -4.0], [-18.0, -4.0],
            [-18.0, 4.0], [18.0, 4.0], [18.0, 12.0], [-18.0, 12.0],
        ],
        "parking_xyz": (-35.0, -25.0, 2.0),
        "casualties": (("CASUALTY", "A"),),
    },
    "B": {
        "aerial_altitude_m": 19.0,
        "aerial_speed_mps": 3.5,
        "aerial_path": [
            [-18.0, -12.0], [18.0, -12.0], [18.0, -4.0], [-18.0, -4.0],
            [-18.0, 4.0], [18.0, 4.0], [18.0, 12.0], [-18.0, 12.0],
        ],
        "parking_xyz": (-35.0, -25.0, 2.0),
        "casualties": (("CASUALTY", "B"),),
    },
    "C": {
        "aerial_altitude_m": 19.0,
        "aerial_speed_mps": 3.5,
        "aerial_path": [
            [-18.0, -12.0], [18.0, -12.0], [18.0, -4.0], [-18.0, -4.0],
            [-18.0, 4.0], [18.0, 4.0], [18.0, 12.0], [-18.0, 12.0],
        ],
        "parking_xyz": (-35.0, -25.0, 2.0),
        "casualties": (("CASUALTY", "C"),),
    },
    "smoke": {
        "aerial_altitude_m": 12.0,
        "aerial_speed_mps": 2.5,
        "aerial_path": [
            [-4.0, -4.0], [9.0, -4.0], [9.0, 1.5], [-4.0, 1.5],
            [-4.0, 7.0], [9.0, 7.0],
        ],
        "parking_xyz": (-18.0, -15.0, 1.0),
        "casualties": (
            ("SEARCH_VICTIM_1", "A"),
            ("SEARCH_VICTIM_2", "B"),
            ("SEARCH_VICTIM_3", "C"),
        ),
    },
}


def _ensure_webots_world(case):
    source = ROOT / "worlds" / f"search_{case}.wbt"
    if not source.is_file():
        from build_search_worlds import build

        build(case)
    return source


def _apply_case_postures(named, casualties, postures):
    if not postures:
        return
    if len(postures) > len(casualties):
        raise ValueError(f"Scene has at most {len(casualties)} casualty node(s), got {len(postures)} postures.")
    for idx, (def_name, mesh_key) in enumerate(casualties):
        if def_name not in named:
            continue
        original = named[def_name]
        vrml = casualty_posture_vrml(def_name, postures[idx % len(postures)], mesh_key)
        replacement, = Parser(vrml, original.source).world()
        original.fields.update(replacement.fields)


def _add_parking_platform(world, parking_xyz):
    platform = element(world, "model", name="rover_parking_platform")
    element(platform, "static", "true")
    x, y, z = parking_xyz
    element(platform, "pose", number_list((x, y, z - 0.11, 0, 0, 0)))
    link = element(platform, "link", name="support")
    collision = element(link, "collision", name="support")
    box = element(element(collision, "geometry"), "box")
    element(box, "size", "2 2 0.2")


def _write_scene_environment(output, case, origin_xy, grid, spec, scene_variant):
    nx, ny, dx, dy, flat = grid
    routes = [
        {
            "model": "drone",
            "path": spec["aerial_path"],
            "speed_mps": spec["aerial_speed_mps"],
            "phase_s": 0.0,
            "altitude_enu_m": spec["aerial_altitude_m"],
        }
    ]
    runtime = {
        "scene_case": case,
        "world_name": f"search_{case.lower()}",
        "origin": list(origin_xy),
        "spacing": [dx, dy],
        "heights": [flat[j * nx:(j + 1) * nx] for j in range(ny)],
        "rover_parking_xyz": list(spec["parking_xyz"]),
        "spherical_origin": {
            "surface_model": "EARTH_WGS84",
            "world_frame_orientation": "ENU",
            "latitude_deg": 0.0,
            "longitude_deg": 0.0,
            "elevation_m": 0.0,
            "heading_deg": 0.0,
        },
        "routes": routes,
        "scene_variant": scene_variant,
    }
    (output / "environment.json").write_text(json.dumps(runtime), encoding="utf-8")
    shutil.copyfile(ROOT / "gazebo" / "rescue_d_environment.py", output / "rescue_d_environment.py")
    shutil.copyfile(ROOT / "controllers" / "disaster_environment" / "motion.py", output / "motion.py")
    shutil.copyfile(ROOT / "gazebo" / "run_d.sh", output / "run.sh")
    (output / "run.sh").chmod(0o755)


def export_scene(case, output=None, *, postures=(), weather="clear",
                 dynamic_obstacle=False, victim_zone="full", central_victims=False,
                 victim_seed=None, random_clothing=False):
    """Export any Webots search scene (A, B, C, D, smoke) to a Gazebo Harmonic bundle."""
    if case not in ALL_CASES:
        raise ValueError(f"Unsupported scene case: {case!r} (expected one of {ALL_CASES})")

    out_dir = (Path(output) if output is not None else (ROOT / "gazebo" / "generated" / case)).resolve()
    _ensure_webots_world(case)

    if case == "D":
        return export_d(
            out_dir,
            postures=postures,
            weather=weather,
            dynamic_obstacle=dynamic_obstacle,
            victim_zone=victim_zone,
            central_victims=central_victims,
            victim_seed=victim_seed,
            random_clothing=random_clothing,
        )

    spec = SCENE_DEFAULTS[case]
    source_path = ROOT / "worlds" / f"search_{case}.wbt"
    source_text = source_path.read_text(encoding="utf-8")
    nodes = Parser(source_text, source_path).world()
    named = {node.name: node for node in nodes if node.name}
    _apply_case_postures(named, spec["casualties"], postures)

    world_info = next(node for node in nodes if node.kind == "WorldInfo")
    friction = {
        entry.fields["material1"]: entry.fields["coulombFriction"][0]
        for entry in world_info.fields.get("contactProperties", ())
        if "material1" in entry.fields and "coulombFriction" in entry.fields
    }

    terrain = named.get("TERRAIN")
    if terrain is not None:
        grid = terrain_grid(terrain)
        origin_xy = terrain.fields["translation"][:2]
    else:
        # Flat synthetic terrain grid (e.g., smoke test arena) for environment.json & fog emitters.
        nx, ny, dx, dy = 19, 17, 1.0, 1.0
        origin_xy = (-6.0, -6.0)
        grid = (nx, ny, dx, dy, [0.0] * (nx * ny))
        terrain_proxy = Node("Solid", {"translation": (*origin_xy, 0.0)}, source_path, "TERRAIN_PROXY")

    world_name = f"search_{case.lower()}"
    sdf = ET.Element("sdf", version="1.10")
    world = element(sdf, "world", name=world_name)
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

    out_dir.mkdir(parents=True, exist_ok=True)
    add_skybox(scene, out_dir, weather)

    spherical = element(world, "spherical_coordinates")
    element(spherical, "surface_model", "EARTH_WGS84")
    element(spherical, "world_frame_orientation", "ENU")
    element(spherical, "latitude_deg", "0.0")
    element(spherical, "longitude_deg", "0.0")
    element(spherical, "elevation", "0.0")
    element(spherical, "heading_deg", "0.0")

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

    exporter = StaticScene(ROOT, out_dir)
    if terrain is not None:
        add_terrain(world, terrain, exporter, grid, damp=(weather == "fog"))
    _add_parking_platform(world, spec["parking_xyz"])

    if weather == "fog":
        fog_terrain = terrain if terrain is not None else terrain_proxy
        add_valley_fog(world, out_dir, fog_terrain, grid)
        if terrain is not None:
            add_valley_mist_banks(world, out_dir, terrain, grid)

    for node in nodes:
        if node is not terrain and node.kind in {"Solid", "Shape"}:
            exporter.static_model(world, node)

    add_rover(world, named["ROVER"], exporter, friction)
    drone_node = named.get("OBSERVER_DRONE")
    if drone_node is None:
        start_xy = spec["aerial_path"][0]
        drone_node = Node(
            "ObserverDrone",
            {"translation": (start_xy[0], start_xy[1], spec["aerial_altitude_m"]), "name": "observer drone"},
            source_path,
            "OBSERVER_DRONE",
        )
    add_drone(world, drone_node, exporter, image_period=1.0)
    exporter.copy_assets()

    scene_variant = dict(
        scene_case=case,
        weather=weather,
        postures=list(postures),
    )
    _write_scene_environment(out_dir, case, origin_xy, grid, spec, scene_variant)

    sdf_path = out_dir / f"{world_name}.sdf"
    ET.indent(sdf, space="  ")
    ET.ElementTree(sdf).write(sdf_path, encoding="utf-8", xml_declaration=True)
    return sdf_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*ALL_CASES, "all"), default="all",
                        help="Scene to export (A, B, C, D, smoke, or all).")
    parser.add_argument("--output", type=Path, default=None,
                        help="Custom output directory (only valid for a single --case).")
    parser.add_argument("--weather", choices=WEATHER_PRESETS, default="clear")
    parser.add_argument("--postures", nargs="+", choices=ALL_POSTURES, default=(),
                        help="Override casualty postures in scene order.")
    parser.add_argument("--dynamic-obstacle", action="store_true",
                        help="D scene only: include dynamic crossing obstacle.")
    parser.add_argument("--victim-zone", choices=("full", "central"), default="full")
    parser.add_argument("--central-victims", action="store_true")
    parser.add_argument("--victim-seed", type=int, default=None)
    parser.add_argument("--random-clothing", action="store_true")
    args = parser.parse_args()

    if args.case == "all" and args.output is not None:
        parser.error("--output can only be used with a single --case")

    cases = ALL_CASES if args.case == "all" else (args.case,)
    for case in cases:
        sdf = export_scene(
            case,
            output=args.output,
            postures=args.postures,
            weather=args.weather,
            dynamic_obstacle=args.dynamic_obstacle,
            victim_zone=args.victim_zone,
            central_victims=args.central_victims,
            victim_seed=args.victim_seed,
            random_clothing=args.random_clothing,
        )
        print(sdf)


if __name__ == "__main__":
    main()
