"""Regression checks for the D scene's ground collider, 4WD rover, redesigned drone, and Gazebo sensors."""

from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from export_gazebo_d import (
    CASUALTY_MESH_KEYS, WEATHER_PRESETS, add_gui, add_lights, add_valley_fog,
    apply_casualty_postures, terrain_collision_tiles,
)
from gazebo_d_robots import add_drone, add_rover
from webots_static_scene import Node, StaticScene


class GazeboDExportTest(unittest.TestCase):
    def test_fog_follows_low_terrain_and_uses_fainter_haze_without_colliders(self):
        from PIL import Image

        world = ET.Element("world")
        terrain = Node("Solid", {"translation": (-8, -6, 1)}, ROOT / "worlds/search_D.wbt")
        grid = 9, 7, 2, 2, [i for _ in range(7) for i in range(9)]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            add_valley_fog(world, output, terrain, grid)
            fog = world.find("./model[@name='valley_fog']")
            self.assertIsNone(fog.find(".//collision"))
            self.assertEqual(fog.findall(".//visual"), [])

            emitters = {emitter.get("name"): emitter for emitter in fog.findall("./link/particle_emitter")}
            self.assertEqual(len(emitters), 17)
            low = list(map(float, emitters["ground_mist_0_0"].findtext("pose").split()[:3]))
            high = list(map(float, emitters["ground_mist_2_3"].findtext("pose").split()[:3]))
            self.assertEqual(low[:2], [-6, -4])
            self.assertEqual(high[:2], [6, 4])
            self.assertAlmostEqual(high[2] - low[2], 6.0)
            # Verify interior mist and haze particles stay strictly above local terrain + 1.45 m rover band.
            for row in range(3):
                j0, j1 = row * 6 // 3, (row + 1) * 6 // 3
                for col in range(4):
                    i0, i1 = col * 8 // 4, (col + 1) * 8 // 4
                    tile_top = 1.0 + max(grid[4][j * 9 + i] for j in range(j0, j1 + 1) for i in range(i0, i1 + 1))
                    em = emitters[f"ground_mist_{row}_{col}"]
                    cz = float(em.findtext("pose").split()[2])
                    sz = float(em.findtext("size").split()[2])
                    pw = float(em.findtext("particle_size").split()[2])
                    sr = float(em.findtext("scale_rate"))
                    lt = float(em.findtext("lifetime"))
                    min_edge_z = cz - 0.5 * sz - 0.5 * (pw + sr * lt)
                    self.assertGreater(min_edge_z, tile_top + 1.8)
            haze = emitters["valley_haze"]
            haze_min_z = (
                float(haze.findtext("pose").split()[2])
                - 0.5 * float(haze.findtext("size").split()[2])
                - 0.5 * (float(haze.findtext("particle_size").split()[2])
                         + float(haze.findtext("scale_rate")) * float(haze.findtext("lifetime")))
            )
            self.assertGreater(haze_min_z, 1.0 + max(grid[4]) + 1.8)
            # Verify all 4 outer rim emitters stay strictly outside playable bounds [-8..8, -6..6].
            for k in range(4):
                em = emitters[f"rim_fog_{k}"]
                px, py = map(float, em.findtext("pose").split()[:2])
                self.assertTrue(abs(px) > 8.0 or abs(py) > 6.0)
            for emitter in emitters.values():
                pose_vals = list(map(float, emitter.findtext("pose").split()))
                self.assertAlmostEqual(pose_vals[4], -1.5707963268, places=4)
                self.assertIsNotNone(emitter.findtext("scale_rate"))
                self.assertEqual(emitter.findtext("particle_scatter_ratio"), "0")
                self.assertIsNone(emitter.find("color_range_image"))
                self.assertIsNone(emitter.find("color_start"))
                self.assertIsNone(emitter.find("color_end"))
            peaks = []
            for name in ("ground_mist_0_0", "valley_haze"):
                texture = emitters[name].findtext("material/pbr/metal/albedo_map")
                with Image.open(output / texture) as image:
                    alpha = image.getchannel("A")
                    self.assertEqual(alpha.getpixel((0, image.height // 2)), 0)
                    peaks.append(alpha.getextrema()[1])
            self.assertGreater(peaks[0], peaks[1])
            self.assertGreater(peaks[1], 0)

    def test_fog_weather_preset_uses_diffuse_overcast_lighting_without_hard_shadows(self):
        preset = WEATHER_PRESETS["fog"]
        ambient_rgb = list(map(float, preset["ambient"].split()[:3]))
        self.assertTrue(all(ch > 0.5 for ch in ambient_rgb))
        world = ET.Element("world")
        source = ROOT / "worlds/search_D.wbt"
        lights = [
            Node("DirectionalLight", {"castShadows": True, "color": (1, 1, 1), "direction": (0, 0, -1), "intensity": 2.0}, source),
            Node("DirectionalLight", {"castShadows": False, "color": (1, 1, 1), "direction": (0, 1, -1), "intensity": 0.7}, source),
        ]
        add_lights(
            world, lights,
            intensities=preset["intensities"],
            diffuses=preset["diffuses"],
            cast_shadows=preset["cast_shadows"],
        )
        self.assertEqual(world.findtext("./light[@name='sun']/cast_shadows"), "false")
        self.assertEqual(world.findtext("./light[@name='fill_1']/cast_shadows"), "false")

    def test_postures_keep_casualty_placement_and_export_visuals_and_colliders(self):
        source = ROOT / "worlds/search_D.wbt"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            scene = StaticScene(ROOT, output)
            for variants in (("prone", "side", "half_buried"), ("supine", "curled", "seated")):
                named = {
                    name: Node("Solid", {"translation": (1, 2, 3), "rotation": (0, 0, 1, .2)}, source, name)
                    for name in CASUALTY_MESH_KEYS
                }
                apply_casualty_postures(named, variants)
                world = ET.Element("world")
                for node in named.values():
                    self.assertEqual(node.fields["translation"], (1, 2, 3))
                    self.assertEqual(node.fields["rotation"], (0, 0, 1, .2))
                    scene.static_model(world, node)
                self.assertEqual(len(world.findall("./model/link/collision")), 3)
                expected_visuals = [5, 5, 7] if variants[0] == "prone" else [5, 14, 19]
                self.assertEqual([len(m.findall("./link/visual")) for m in world.findall("model")],
                                 expected_visuals)
                scene.copy_assets()
                for uri in world.findall(".//geometry/mesh/uri") + world.findall(".//albedo_map"):
                    self.assertTrue((output / uri.text).is_file(), uri.text)

    def test_gui_opens_both_rover_camera_topics(self):
        world = ET.Element("world")
        viewpoint = Node("Viewpoint", {"position": (-58, -69, 48)}, ROOT / "worlds/search_D.wbt")
        add_gui(world, viewpoint)
        panels = world.findall("./gui/plugin[@filename='ImageDisplay']")
        self.assertEqual({panel.get("name"): panel.findtext("topic") for panel in panels}, {
            "Rover RGB": "/rover/rgb",
            "Rover Depth": "/rover/depth",
            "Drone RGB": "/drone/rgb_preview",
        })

    def test_terrain_faces_reference_original_vertices_and_normals(self):
        with tempfile.TemporaryDirectory() as directory:
            grid = 2, 2, .125, .125, [0, .2, .4, .1]
            tile, = terrain_collision_tiles(Path(directory), grid)
            lines = tile.read_text(encoding="ascii").splitlines()
        self.assertEqual([line for line in lines if line.startswith("v ")],
                         ["v 0 0 0", "v 0.125 0 0.2", "v 0 0.125 0.4", "v 0.125 0.125 0.1"])
        self.assertEqual(sum(line.startswith("vn ") for line in lines), 4)
        self.assertEqual([line for line in lines if line.startswith("f ")],
                         ["f 1//1 2//2 4//4", "f 1//1 4//4 3//3"])

    def test_cameras_and_4wd_sensors_are_mounted_on_corresponding_links(self):
        world = ET.Element("world")
        source = ROOT / "worlds/search_D.wbt"
        with tempfile.TemporaryDirectory() as directory:
            scene = StaticScene(ROOT, Path(directory))
            add_rover(world, Node("ResearchRover", {}, source), scene, {"rubber": .95, "caster": .015})
            add_drone(world, Node("ObserverDrone", {}, source), scene, image_period=1.0)

        for model, link, width, height, mount in (
            ("rover", "chassis", "320", "240", [0.26, 0, 0.30]),
            ("drone", "body", "640", "480", [0, 0, -0.20]),
        ):
            parent = world.find(f"./model[@name='{model}']/link[@name='{link}']")
            for name, kind in (("rgb", "camera"), ("depth", "depth_camera")):
                camera = parent.find(f"./sensor[@name='{name}']")
                self.assertEqual(camera.get("type"), kind)
                self.assertEqual(camera.findtext("topic"), f"/{model}/{name}")
                self.assertEqual(camera.findtext("camera/image/width"), width)
                self.assertEqual(camera.findtext("camera/image/height"), height)
                self.assertEqual(list(map(float, camera.findtext("pose").split()[:3])), mount)

            # ENU IMU and NavSat GPS on both platforms
            imu = parent.find("./sensor[@name='attitude']")
            self.assertEqual(imu.get("type"), "imu")
            self.assertEqual(imu.findtext("topic"), f"/{model}/imu")
            self.assertEqual(imu.findtext("imu/orientation_reference_frame/localization"), "ENU")

            gps = parent.find("./sensor[@name='gps']")
            self.assertEqual(gps.get("type"), "navsat")
            self.assertEqual(gps.findtext("topic"), f"/{model}/gps")

        # Live viewing cameras and 3-crate cargo rack visuals (visual-only, zero collision boxes)
        rover_chassis = world.find("./model[@name='rover']/link[@name='chassis']")
        crate_size = [0.122, 0.068, 0.032]
        crate_visuals = [visual for visual in rover_chassis.findall("visual")
                         if list(map(float, visual.findtext("geometry/box/size", "").split())) == crate_size]
        self.assertEqual(sorted(float(visual.findtext("pose").split()[1]) for visual in crate_visuals),
                         [-0.079, 0.0, 0.079])
        for collision in rover_chassis.findall("collision"):
            self.assertNotEqual(list(map(float, collision.findtext("geometry/box/size", "").split())), crate_size)
        self.assertEqual(rover_chassis.findtext("./sensor[@name='chase_cam']/topic"), "/rover/chase_cam")
        self.assertEqual(rover_chassis.findtext("./sensor[@name='chassis_contact']/topic"), "/rover/contact")
        self.assertEqual(rover_chassis.findtext("./sensor[@name='chassis_contact']/contact/topic"), "/rover/contact")
        for model in ("rover", "drone"):
            publisher = world.find(f"./model[@name='{model}']/plugin[@name='gz::sim::systems::PosePublisher']")
            self.assertIsNotNone(publisher)
            self.assertEqual(publisher.findtext("publish_model_pose"), "true")
            self.assertEqual(publisher.findtext("publish_link_pose"), "false")
            self.assertEqual(publisher.findtext("use_pose_vector_msg"), "true")
            self.assertEqual(publisher.findtext("update_frequency"), "50")

        drone_body = world.find("./model[@name='drone']/link[@name='body']")
        self.assertEqual(drone_body.findtext("./sensor[@name='fpv_cam']/topic"), "/drone/fpv_cam")
        survey_rgb = drone_body.find("./sensor[@name='rgb']")
        preview = drone_body.find("./sensor[@name='rgb_preview']")
        self.assertEqual(preview.findtext("topic"), "/drone/rgb_preview")
        self.assertEqual(preview.findtext("update_rate"), "10")
        self.assertEqual(preview.findtext("pose"), survey_rgb.findtext("pose"))
        self.assertEqual(preview.findtext("camera/horizontal_fov"), survey_rgb.findtext("camera/horizontal_fov"))
        self.assertEqual(survey_rgb.findtext("update_rate"), "1.0")
        self.assertEqual(list(map(float, drone_body.findtext("./sensor[@name='gps']/pose").split()[:3])), [0.0, 0.0, -0.2])

        # Exact 4-wheel VCTP skid-steer geometry
        rover_model = world.find("./model[@name='rover']")
        wheel_contacts = rover_model.findall("./link/sensor[@name='wheel_contact']")
        self.assertEqual(len(wheel_contacts), 4)
        self.assertTrue(all(sensor.findtext("contact/topic") == "/rover/wheel_contact" for sensor in wheel_contacts))
        joints = {j.attrib["name"]: list(map(float, j.findtext("pose").split()[:3]))
                  for j in rover_model.findall("joint")}
        self.assertEqual(joints, {
            "front_left_wheel_joint": [0.15, 0.205, 0.09],
            "front_right_wheel_joint": [0.15, -0.205, 0.09],
            "rear_left_wheel_joint": [-0.15, 0.205, 0.09],
            "rear_right_wheel_joint": [-0.15, -0.205, 0.09],
        })
        diff_drive = rover_model.find("./plugin[@name='gz::sim::systems::DiffDrive']")
        self.assertEqual([e.text for e in diff_drive.findall("left_joint")],
                         ["front_left_wheel_joint", "rear_left_wheel_joint"])
        self.assertEqual([e.text for e in diff_drive.findall("right_joint")],
                         ["front_right_wheel_joint", "rear_right_wheel_joint"])
        self.assertEqual(diff_drive.findtext("wheel_separation"), "0.41")
        self.assertEqual(diff_drive.findtext("wheel_radius"), "0.09")

    def test_central_victims_export_generates_truth_override_and_central_poses(self):
        import json
        import export_gazebo_d

        if not (ROOT / "evaluation/search/D.json").is_file() or not export_gazebo_d.SOURCE.is_file():
            self.skipTest("D.json / search_D.wbt not built")
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "D-central-fog"
            sdf_path = export_gazebo_d.export(
                bundle,
                postures=("prone", "side", "half_buried"),
                weather="fog",
                central_victims=True,
                random_clothing=True,
            )
            world = ET.parse(sdf_path).getroot().find("world")
            truth_path = bundle / "truth_override.json"
            self.assertTrue(truth_path.is_file())
            truth = json.loads(truth_path.read_text(encoding="utf-8"))
            self.assertEqual(truth["victim_zone"], "central")
            self.assertEqual(truth["victim_seed"], 5)
            self.assertEqual(len(truth["victims"]), 3)

            env = json.loads((bundle / "environment.json").read_text(encoding="utf-8"))
            self.assertEqual(env["scene_variant"]["victim_zone"], "central")
            self.assertEqual(env["scene_variant"]["weather"], "fog")
            self.assertEqual(world.findtext("./scene/sky/cubemap_uri"), "misty_skybox.dds")
            self.assertTrue((bundle / "misty_skybox.dds").is_file())
            self.assertEqual(world.findtext("./scene/shadows"), "false")

            mist_banks = world.find("./model[@name='valley_mist_banks']")
            self.assertIsNotNone(mist_banks)
            self.assertIsNone(mist_banks.find(".//collision"))
            ribbons = mist_banks.findall("./link/visual")
            self.assertEqual(len(ribbons), 44)
            self.assertTrue(all(v.findtext("visibility_flags") == "16" for v in ribbons))
            # Depth cameras and GPU LiDAR must mask out atmospheric mist ribbons (bit 4 = 16).
            for xpath in (
                "./model[@name='rover']/link[@name='chassis']/sensor[@name='depth']/camera/visibility_mask",
                "./model[@name='rover']/link[@name='chassis']/sensor[@name='lidar']/lidar/visibility_mask",
                "./model[@name='drone']/link[@name='body']/sensor[@name='depth']/camera/visibility_mask",
            ):
                mask = int(world.findtext(xpath))
                self.assertEqual(mask & 16, 0)

            model_names = ("casualty", "search_victim_2", "search_victim_3")
            for name, vic in zip(model_names, truth["victims"]):
                model = world.find(f"./model[@name='{name}']")
                self.assertIsNotNone(model, f"missing model {name}")
                pose = list(map(float, model.findtext("pose").split()[:2]))
                self.assertAlmostEqual(pose[0], vic["xy"][0], places=2)
                self.assertAlmostEqual(pose[1], vic["xy"][1], places=2)
                self.assertGreaterEqual(pose[0], -4.0)
                self.assertLessEqual(pose[0], 4.0)
                self.assertGreaterEqual(pose[1], -6.5)
                self.assertLessEqual(pose[1], 3.0)

    def test_ros2_bridge_config_covers_all_topics_and_isolates_eval(self):
        text = (ROOT / "gazebo/ros2_rescue/bridge_config.yaml").read_text(encoding="utf-8")
        for topic in (
            "/clock", "/rover/cmd_vel", "/rover/odom", "/rover/joint_states",
            "/rover/imu", "/rover/gps", "/rover/lidar", "/rover/lidar/points",
            "/rover/rgb", "/rover/depth", "/rover/chase_cam",
            "/drone/rgb", "/drone/depth", "/drone/fpv_cam", "/drone/gps", "/drone/imu",
            "/eval/world_poses", "/eval/drone_pose", "/eval/rover_contact", "/eval/rover_wheel_contacts",
            "/model/rover/pose", "/model/drone/pose",
        ):
            self.assertIn(f'"{topic}"', text)


if __name__ == "__main__":
    unittest.main()
