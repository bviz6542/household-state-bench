"""CPU render-frame and immersion regression tests; not native visual proof."""
from copy import deepcopy
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from household_state_bench import dinner_stir_motion_v7 as motion
from household_state_bench.dinner_stir_motion_v6 import ladle_grip_geometry
from household_state_bench.dinner_cooking_motion_v6 import _matmul, _transpose
from household_state_bench.dinner_cooking_motion import _matvec


class Matrix:
    def __init__(self, rotation=None, translation=(0., 0., 0.)):
        self.rotation = rotation or ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
        self.translation = tuple(translation)
    def transform_point(self, value):
        return motion._add(_matvec(self.rotation, value), self.translation)
    def __matmul__(self, other):
        return Matrix(_matmul(self.rotation, other.rotation), self.transform_point(other.translation))
    def inverted(self):
        rotation = _transpose(self.rotation)
        return Matrix(rotation, motion._mul(_matvec(rotation, self.translation), -1.))


def native_object(identity, frame=None, transform=None):
    obj = SimpleNamespace(object_id=identity, handle='actual_%d' % identity,
                          transformation=transform or Matrix())
    obj.visual_scene_nodes = [SimpleNamespace(absolute_transformation=lambda: obj.transformation @ (frame or Matrix()))]
    return obj


class LiquidGeometryTests(unittest.TestCase):
    def test_surface_is_actual_upper_triangles_not_nominal_center_plane(self):
        triangles = motion.soup_upper_triangles()
        self.assertAlmostEqual(motion.soup_surface_height(0., 0., triangles), .008)
        self.assertAlmostEqual(motion.soup_surface_height(.125, 0., triangles), 0.)
        self.assertIsNone(motion.soup_surface_height(.13, 0., triangles))
        for x, z in ((.032, 0.), (.02, .02), (.07, .025)):
            actual = motion.soup_surface_height(x, z, triangles)
            analytic = .008 * math.sqrt(1. - (x * x + z * z) / .125 ** 2)
            self.assertLessEqual(actual, analytic + 1e-10)
            self.assertGreater(actual, analytic - .0005)

    def test_whole_real_bowl_shell_is_immersed_four_and_half_centimetres(self):
        triangles = motion.soup_upper_triangles()
        self.assertEqual(len(motion.bowl_mesh_vertices()), 432)
        for index in range(16):
            target = motion.immersed_bowl_target(index / 16., triangles)
            geometry = ladle_grip_geometry(target, (1., 0., 0.))
            mesh = Matrix(geometry['ladle_rotation'], geometry['grip'])
            evidence = motion.bowl_liquid_evidence([mesh.transform_point(p) for p in motion.bowl_mesh_vertices()], target, triangles)
            self.assertTrue(evidence['liquid_contact_valid'])
            self.assertAlmostEqual(evidence['center_depth_below_surface_m'], .045)
            self.assertEqual(evidence['bowl_submerged_fraction'], 1.)
            self.assertGreater(evidence['bowl_surface_depth_range_m'][0], .02)

    def test_inside_pot_does_not_mean_immersed_in_liquid(self):
        triangles = motion.soup_upper_triangles()
        geometry = ladle_grip_geometry((.032, .014, 0.), (1., 0., 0.))
        mesh = Matrix(geometry['ladle_rotation'], geometry['grip'])
        points = [mesh.transform_point(p) for p in motion.bowl_mesh_vertices()]
        self.assertTrue(all(-.12 < p[1] + .095 < .122 for p in points))
        evidence = motion.bowl_liquid_evidence(points, (.032, .014, 0.), triangles)
        self.assertFalse(evidence['liquid_contact_valid'])
        self.assertLess(evidence['center_depth_below_surface_m'], 0.)


class ActualFrameDoubleTests(unittest.TestCase):
    def setUp(self):
        self.native = patch.dict('sys.modules', {'magnum': SimpleNamespace(Vector3=lambda x: tuple(x))})
        self.native.start(); self.addCleanup(self.native.stop)

    def test_native_drawable_recentring_is_measured_and_ambiguity_rejected(self):
        obj = native_object(43, Matrix(translation=(0., .1335, 0.)), Matrix(translation=(2., 3., 4.)))
        frame, receipt = motion.bind_native_drawable_frame(obj)
        self.assertAlmostEqual(frame.translation[1], .1335)
        self.assertEqual(receipt['native_object_id'], 43)
        obj.visual_scene_nodes.append(SimpleNamespace(absolute_transformation=lambda: obj.transformation @ Matrix()))
        with self.assertRaises(RuntimeError): motion.bind_native_drawable_frame(obj)

    def make_pose(self):
        sim = SimpleNamespace(now=1., get_world_time=lambda: sim.now)
        pot = native_object(42); pot.translation = (0., 0., 0.)
        # Native OBJ visual origin is 13.35cm from the rigid-body origin.
        ladle_frame = Matrix(translation=(0., .1335, 0.))
        soup_frame = Matrix(translation=(0., .002, 0.))
        ladle = native_object(43, ladle_frame)
        soup = native_object(44, soup_frame, Matrix(translation=(0., .095, 0.)))
        triangles = motion.soup_upper_triangles(); left = (-.15, .132, 0.)
        human = SimpleNamespace(base_pos=(.55, 0., 0.), params=SimpleNamespace(gripper_joints=[]))
        def update_hands():
            local = motion.immersed_bowl_target((sim.now - 1.) / 3.2, triangles)
            bowl = (soup.transformation @ soup_frame).transform_point(local)
            geometry = ladle_grip_geometry(bowl, (1., 0., 0.))
            human.hands = (left, geometry['right'])
            human.right_transform = Matrix(geometry['wrist_rotation'], geometry['right'])
        update_hands()
        human.ee_transform = lambda i: human.right_transform if i == 1 else Matrix(translation=left)
        work = SimpleNamespace(uid=1, human=human, joints=[0., 0., 0., 1.], apply=update_hands, restore=lambda: None)
        keep = Matrix(motion.LADLE_IN_WRIST_ROTATION, motion.PALM_GRIP_WRIST_LOCAL) @ ladle_frame.inverted()
        gm = SimpleNamespace(ee_index=1, is_grasped=True, snap_idx=43, _kinematic_mode=True, _keep_T=Matrix())
        gm.update_object_to_grasp = lambda: setattr(ladle, 'transformation', human.ee_transform(1) @ gm._keep_T)
        obj = motion.ImmersedLadleStirPose(SimpleNamespace(sim=sim), work, pot, ladle, soup, gm,
                                          ((0., 0., 0., 1.),) * 4, (0,), left, (1., 0., 0.), 1., keep,
                                          ladle_frame, soup_frame, triangles, {})
        helper = SimpleNamespace(_sim=lambda env: env.sim, _measure_hands=lambda h: h.hands)
        return obj, sim, helper

    def test_actual_drawable_grip_and_immersion_are_valid_with_nonidentity_com_frame(self):
        obj, sim, helper = self.make_pose()
        with patch.object(motion, '_legacy', return_value=helper):
            obj.apply(); self.assertFalse(obj.audit()['stir_motion_valid'])
            sim.now += .1; obj.apply(); original = deepcopy(obj._sample)
            evidence = obj.audit()
            self.assertTrue(evidence['stir_motion_valid']); self.assertTrue(evidence['liquid_contact_valid'])
            self.assertEqual(evidence['bowl_submerged_fraction'], 1.)
            self.assertAlmostEqual(evidence['center_depth_below_surface_m'], .045)
            self.assertLess(evidence['right_hand_grip_distance_m'], 1e-9)
            self.assertGreater(math.dist(obj.ladle.transformation.translation, evidence['ladle_grip_world']), .13)
            self.assertEqual(obj._sample, original)

    def test_render_surface_move_or_wrong_native_owner_cannot_validate_stir(self):
        obj, sim, helper = self.make_pose()
        with patch.object(motion, '_legacy', return_value=helper):
            obj.apply(); sim.now += .1; obj.apply()
            obj.soup.transformation = Matrix(translation=(0., .025, 0.))
            evidence = obj.audit()
            self.assertTrue(evidence['bowl_inside_pot'])
            self.assertFalse(evidence['liquid_contact_valid']); self.assertFalse(evidence['stir_motion_valid'])
            obj.grasp_manager.ee_index = 0
            with self.assertRaises(RuntimeError): obj.apply()


if __name__ == '__main__':
    unittest.main()
