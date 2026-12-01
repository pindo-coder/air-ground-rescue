"""Regression checks for unified Gazebo Harmonic scene export across A, B, C, and smoke."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from export_gazebo_scene import export_scene


class GazeboAllScenesExportTest(unittest.TestCase):
    def test_export_A_B_C_and_smoke_contain_rover_drone_skybox_and_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for case, expected_victims in (("A", 1), ("B", 1), ("C", 1), ("smoke", 3)):
                bundle = tmp_dir / case
                sdf_path = export_scene(case, output=bundle, weather="clear")
                self.assertEqual(sdf_path.name, f"search_{case.lower()}.sdf")
                self.assertTrue(sdf_path.is_file())
                self.assertTrue((bundle / "environment.json").is_file())
                self.assertTrue((bundle / "run.sh").is_file())
                self.assertTrue((bundle / "rescue_d_environment.py").is_file())
                self.assertTrue((bundle / "motion.py").is_file())

                world = ET.parse(sdf_path).getroot().find("world")
                self.assertEqual(world.attrib["name"], f"search_{case.lower()}")
                self.assertIsNotNone(world.find("./model[@name='rover']"))
                self.assertIsNotNone(world.find("./model[@name='drone']"))
                self.assertIsNotNone(world.find("./model[@name='rover_parking_platform']"))
                if case != "smoke":
                    self.assertIsNotNone(world.find("./model[@name='terrain']"))
                    self.assertTrue((bundle / "terrain.obj").is_file())
                else:
                    self.assertIsNotNone(world.find("./model[@name='test_ground']"))

                # Verify 3-crate rover rack & drone preview camera are present in every scene.
                rover_chassis = world.find("./model[@name='rover']/link[@name='chassis']")
                self.assertEqual(rover_chassis.findtext("./sensor[@name='chase_cam']/topic"), "/rover/chase_cam")
                drone_body = world.find("./model[@name='drone']/link[@name='body']")
                self.assertEqual(drone_body.findtext("./sensor[@name='rgb_preview']/topic"), "/drone/rgb_preview")

                # Verify skybox DDS generated when sky textures exist.
                if (ROOT / "worlds/textures/sky/mountains_front.jpg").is_file():
                    self.assertEqual(world.findtext("./scene/sky/cubemap_uri"), "clear_skybox.dds")
                    self.assertTrue((bundle / "clear_skybox.dds").is_file())

                env = json.loads((bundle / "environment.json").read_text(encoding="utf-8"))
                self.assertEqual(env["scene_case"], case)
                self.assertEqual(env["world_name"], f"search_{case.lower()}")
                self.assertGreaterEqual(len(env["routes"]), 1)

                # Verify casualty nodes exist in every exported world.
                victim_models = [
                    m for m in world.findall("model")
                    if m.attrib["name"] == "casualty" or m.attrib["name"].startswith("search_victim_")
                ]
                self.assertEqual(len(victim_models), expected_victims)

    def test_fog_and_posture_variants_on_scene_C(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "C-fog"
            sdf_path = export_scene("C", output=bundle, weather="fog", postures=("half_buried",))
            world = ET.parse(sdf_path).getroot().find("world")
            self.assertEqual(world.findtext("./scene/shadows"), "false")
            self.assertEqual(world.findtext("./scene/sky/cubemap_uri"), "misty_skybox.dds")
            self.assertTrue((bundle / "misty_skybox.dds").is_file())
            self.assertIsNotNone(world.find("./model[@name='valley_fog']"))
            self.assertIsNotNone(world.find("./model[@name='valley_mist_banks']"))
            env = json.loads((bundle / "environment.json").read_text(encoding="utf-8"))
            self.assertEqual(env["scene_variant"]["weather"], "fog")
            self.assertEqual(env["scene_variant"]["postures"], ["half_buried"])


if __name__ == "__main__":
    unittest.main()
