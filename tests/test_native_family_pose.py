"""CPU FK fitting boundaries; these do not validate a native seated human."""
import ast
from pathlib import Path
import unittest
from unittest.mock import patch

from household_state_bench.native_family_pose import (
    _feet_geometry, _joint_groups, _q_increment, _solve_fk, _urdf_visual_boxes, _xyz,
    reachable_knee_target,
)


class NativeFamilyPoseTests(unittest.TestCase):
    def test_seated_knee_reaches_physical_floor_without_stretching_shin(self):
        import numpy as np
        hip, ankle = np.asarray([0., .58, 0.]), np.asarray([.3285, .05, 0.])
        thigh, shin = .365, .367
        knee = reachable_knee_target(hip, ankle, thigh, shin, [1, 0, 0])
        self.assertAlmostEqual(float(np.linalg.norm(knee-hip)), thigh, places=8)
        self.assertAlmostEqual(float(np.linalg.norm(ankle-knee)), shin, places=8)
        self.assertGreater(knee[0], hip[0])
        self.assertGreater(knee[1], ankle[1])
        # The old hip-.13 bound would demand a shin longer than the real .367m.
        self.assertLess(knee[1], hip[1]-.13)
        self.assertGreater(hip[1]-.13-ankle[1], shin)

    def test_unreachable_seat_is_reported_without_moving_ankle_or_floor(self):
        with self.assertRaisesRegex(ValueError, "Unreachable seated hip/ankle"):
            reachable_knee_target([0, .85, 0], [.32, .05, 0], .365, .367, [1, 0, 0])

    def test_arm_fit_can_reach_a_target_without_overwriting_body_quaternion(self):
        import numpy as np

        class FakePose:
            joints = [.1, .2, .3, .9, 0., 0., 0., 1.]

            def apply(self):
                return self

        pose = FakePose()
        original_body = pose.joints[:4]

        def arm_endpoint():
            x, y, z, w = pose.joints[4:8]
            # First column of a native xyzw quaternion's rotation matrix.
            return np.asarray([1-2*(y*y+z*z), 2*(x*y+z*w), 2*(x*z-y*w)])

        target = np.asarray([.5, .866025403784, 0.])
        result = _solve_fk(pose, [{"start": 4, "name": "left_shoulder"}],
                           arm_endpoint, target, iterations=40, tolerance=.002)
        self.assertLess(result["final_error_m"], .002)
        self.assertEqual(pose.joints[:4], original_body)
        self.assertAlmostEqual(float(np.linalg.norm(pose.joints[4:8])), 1.)

    def test_quaternion_increment_is_xyzw_and_normalized(self):
        import numpy as np
        q = _q_increment([0, 0, 0, 2], 2, np.pi/2)
        np.testing.assert_allclose(q, [0, 0, 2**-.5, 2**-.5], atol=1e-10)
        with self.assertRaises(ValueError):
            _q_increment([0, 0, 0, 0], 0, .1)

    def test_native_joint_offsets_are_used_and_nonspherical_joints_rejected(self):
        class Body:
            def get_link_num_joint_pos(self, link):
                return 4 if link == 7 else 1

            def get_link_joint_pos_offset(self, link):
                return 28

            def get_link_name(self, link):
                return "left_hip" if link == 7 else "not_spherical"

        class Human:
            sim_obj = Body()

        self.assertEqual(_joint_groups(Human(), [7, 7]),
                         [{"name": "left_hip", "link_id": 7, "start": 28, "count": 4}])
        with self.assertRaises(ValueError):
            _joint_groups(Human(), [8])

    def test_world_coordinate_validation_and_python39_grammar(self):
        self.assertEqual(_xyz([1, 2, 3], "seat"), (1., 2., 3.))
        for value in ([1, 2], [0, float("nan"), 0], [0, 0, float("inf")]):
            with self.assertRaises(ValueError):
                _xyz(value, "seat")
        source = Path(__file__).resolve().parents[1]/"src/household_state_bench/native_family_pose.py"
        ast.parse(source.read_text(encoding="utf-8"), feature_version=(3, 9))

    def test_urdf_foot_box_origin_rotation_and_native_fk_fallback(self):
        import math
        import sys
        from types import SimpleNamespace
        import xml.etree.ElementTree as ET
        import numpy as np

        xml = (f'<robot><link name="left_foot"><visual><origin xyz="1 2 3" '
               f'rpy="0 0 {math.pi/2}"/><geometry><box size="2 4 6"/>'
               '</geometry></visual></link></robot>').encode()
        with patch("xml.etree.ElementTree.parse", return_value=ET.ElementTree(ET.fromstring(xml))), \
                patch.object(Path, "read_bytes", return_value=xml):
            geometry = _urdf_visual_boxes("actual-foot.urdf")
        corners = np.asarray(geometry["boxes"]["left_foot"][0])
        np.testing.assert_allclose(corners.min(0), [-1, 1, 0], atol=1e-10)
        np.testing.assert_allclose(corners.max(0), [3, 3, 6], atol=1e-10)

        class NativeMatrix:
            def transform_point(self, value):
                return np.asarray(value)+[10, 20, 30]

        class NativeNode:
            def absolute_transformation(self):
                return NativeMatrix()

        class NativeBody:
            # Intentionally has no get_link_visual_scene_nodes API.
            def get_link_scene_node(self, link):
                self.last_requested_link = link
                return NativeNode()

        human = SimpleNamespace(sim_obj=NativeBody())
        fake_magnum = SimpleNamespace(Vector3=lambda value: np.asarray(value))
        with patch.dict(sys.modules, {"magnum": fake_magnum}):
            rows = _feet_geometry(human, {"left_foot": 4}, geometry)
            missing = _feet_geometry(human, {"left_foot": 4})
        self.assertEqual(missing, [])
        self.assertEqual(len(rows), 1)
        self.assertEqual(human.sim_obj.last_requested_link, 4)
        np.testing.assert_allclose(rows[0]["min_world"], [9, 21, 30])
        np.testing.assert_allclose(rows[0]["max_world"], [13, 23, 36])
        self.assertEqual(rows[0]["geometry_source"],
                         "actual_URDF_skeleton_visual_box_via_native_link_FK")
        self.assertIs(rows[0]["full_skin_geometry"], False)


if __name__ == "__main__":
    unittest.main()
