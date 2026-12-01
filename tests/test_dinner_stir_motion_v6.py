"""CPU-only geometry/ownership contracts, not native visual validation."""
from copy import deepcopy
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from household_state_bench import dinner_stir_motion_v6 as motion


class Matrix:
    def __init__(self, rotation=None, translation=(0., 0., 0.)):
        self.rotation = rotation or ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
        self.translation = tuple(translation)
    def transform_point(self, value):
        return motion._add(motion._matvec(self.rotation, value), self.translation)
    def __matmul__(self, other):
        return Matrix(motion._matmul(self.rotation, other.rotation), self.transform_point(other.translation))
    def inverted(self):
        rotation = motion._transpose(self.rotation)
        return Matrix(rotation, motion._mul(motion._matvec(rotation, self.translation), -1.))


class StirGeometryTests(unittest.TestCase):
    def test_fixed_palm_grip_preserves_actual_ladle_bowl_target_and_length(self):
        keep = Matrix(motion.LADLE_IN_WRIST_ROTATION, motion.PALM_GRIP_WRIST_LOCAL)
        for right in ((1., 0., 0.), (0., 0., 1.), (-1., 0., 0.)):
            for phase in (0., .25, .5, .75):
                bowl = motion.stir_bowl_local(phase)
                geometry = motion.ladle_grip_geometry(bowl, right)
                wrist = Matrix(geometry['wrist_rotation'], geometry['right']); ladle = wrist @ keep
                self.assertLess(math.dist(ladle.transform_point(motion.BOWL_CENTER_LOCAL), bowl), 1e-9)
                self.assertLess(math.dist(ladle.transform_point((0., 0., 0.)), geometry['grip']), 1e-9)
                self.assertLess(math.dist(wrist.transform_point(motion.PALM_GRIP_WRIST_LOCAL), geometry['grip']), 1e-9)
                self.assertAlmostEqual(math.dist(geometry['grip'], bowl), motion._norm(motion.BOWL_CENTER_LOCAL))

    def test_circle_bowl_and_full_bowl_mesh_stay_inside_pot(self):
        for phase in (n / 24. for n in range(24)):
            geometry = motion.ladle_grip_geometry(motion.stir_bowl_local(phase), (1., 0., 0.))
            ladle = Matrix(geometry['ladle_rotation'], geometry['grip'])
            points = [ladle.transform_point(p) for p in motion._bowl_vertices()]
            self.assertLess(max(math.hypot(p[0], p[2]) for p in points), .135)
            self.assertLess(max(p[1] for p in points), .122)
            self.assertGreater(min(p[1] for p in points), -.106)


class StirNativeDoubleTests(unittest.TestCase):
    def make_pose(self):
        sim = SimpleNamespace(now=1., get_world_time=lambda: sim.now)
        human = SimpleNamespace(base_pos=(.55, 0., 0.), params=SimpleNamespace(gripper_joints=[]))
        pot = SimpleNamespace(translation=(0., 0., 0.), transformation=Matrix())
        ladle = SimpleNamespace(object_id=43, handle='actual_ladle', transformation=Matrix())
        left = (-.15, .13, 0.)
        def update_hands():
            bowl = motion.stir_bowl_local((sim.now - 1.) / 3.2)
            geometry = motion.ladle_grip_geometry(bowl, (1., 0., 0.))
            human.hands = (left, geometry['right'])
            human.right_transform = Matrix(geometry['wrist_rotation'], geometry['right'])
        update_hands()
        human.ee_transform = lambda i: human.right_transform if i == 1 else Matrix(translation=left)
        work = SimpleNamespace(uid=1, human=human, joints=[0., 0., 0., 1.], apply=update_hands, restore=lambda: None)
        gm = SimpleNamespace(ee_index=1, is_grasped=True, snap_idx=43, _kinematic_mode=True, _keep_T=Matrix())
        gm.update_object_to_grasp = lambda: setattr(ladle, 'transformation', human.ee_transform(1) @ gm._keep_T)
        keep = Matrix(motion.LADLE_IN_WRIST_ROTATION, motion.PALM_GRIP_WRIST_LOCAL)
        obj = motion.GrippedLadleStirPose(SimpleNamespace(sim=sim), work, pot, ladle, gm,
                                         ((0., 0., 0., 1.),) * 4, (0,), left, (1., 0., 0.), 1., keep)
        helper = SimpleNamespace(_sim=lambda env: env.sim, _measure_hands=lambda h: h.hands)
        return obj, sim, helper

    def test_native_grasp_moves_ladle_from_palm_and_audit_does_not_mutate(self):
        obj, sim, helper = self.make_pose()
        with patch.object(motion, '_legacy', return_value=helper), patch.dict('sys.modules', {'magnum': SimpleNamespace(Vector3=lambda x: tuple(x))}):
            obj.apply(); self.assertFalse(obj.audit()['stir_motion_valid'])
            sim.now += .1; obj.apply(); before = deepcopy(obj._sample)
            result = obj.audit()
            self.assertTrue(result['stir_motion_valid']); self.assertTrue(result['bowl_inside_pot'])
            self.assertTrue(result['ladle_grasped']); self.assertTrue(result['actual_keep_transform_matches'])
            self.assertLess(result['right_hand_grip_distance_m'], 1e-9)
            self.assertGreater(math.dist(result['actual_hand_world'][1], result['ladle_grip_world']), .06)
            self.assertEqual(obj._sample, before)
            self.assertEqual(obj.pot.translation, (0., 0., 0.))
            obj.grasp_manager.ee_index = 0
            self.assertFalse(obj.audit()['stir_motion_valid'])
            with self.assertRaises(RuntimeError): obj.apply()

    def test_actual_stale_clock_or_wrong_object_cannot_validate_work(self):
        obj, sim, helper = self.make_pose()
        with patch.object(motion, '_legacy', return_value=helper), patch.dict('sys.modules', {'magnum': SimpleNamespace(Vector3=lambda x: tuple(x))}):
            obj.apply(); sim.now += .1; obj.apply()
            sim.now += .1; self.assertFalse(obj.audit()['native_clock_matches_sample'])
            obj.grasp_manager.snap_idx = 99
            self.assertFalse(obj.audit()['ladle_grasped'])
            with self.assertRaises(RuntimeError): obj.apply()

    def test_continuous_four_second_stir_and_repeated_same_tick_capture(self):
        obj, sim, helper = self.make_pose()
        with patch.object(motion, '_legacy', return_value=helper), patch.dict('sys.modules', {'magnum': SimpleNamespace(Vector3=lambda x: tuple(x))}):
            obj.apply()
            for index in range(1, 42):
                sim.now = 1. + index * .1; obj.apply()
                result = obj.audit(); self.assertTrue(result['stir_motion_valid'], index)
                obj.apply(); self.assertTrue(obj.audit()['stir_motion_valid'], index)
                self.assertEqual(obj.audit()['motion_sample_dt_seconds'], result['motion_sample_dt_seconds'])
            with self.assertRaises(RuntimeError): obj.apply(1.)


if __name__ == '__main__':
    unittest.main()
