"""CPU contracts only; native visual hand/knife quality remains a run check."""
from copy import deepcopy
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from household_state_bench import dinner_cooking_motion_v6 as motion


class Matrix:
    def __init__(self, rotation=None, translation=(0., 0., 0.)):
        self.rotation = rotation or ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
        self.translation = tuple(translation)

    def transform_point(self, value):
        return motion._add(motion._matvec(self.rotation, value), self.translation)

    def transform_vector(self, value):
        return motion._matvec(self.rotation, value)

    def __matmul__(self, other):
        return Matrix(motion._matmul(self.rotation, other.rotation), self.transform_point(other.translation))


class GeometryTests(unittest.TestCase):
    def test_handle_center_lands_at_palm_not_wrist_origin(self):
        keep = Matrix(motion.KNIFE_IN_WRIST_ROTATION, motion.knife_keep_translation())
        self.assertLess(math.dist(keep.transform_point(motion.KNIFE_GRIP_LOCAL), motion.PALM_GRIP_WRIST_LOCAL), 1e-10)
        self.assertGreater(math.dist(keep.transform_point(motion.KNIFE_GRIP_LOCAL), (0., 0., 0.)), .06)

    def test_actual_mesh_edge_targets_food_in_small_cycle(self):
        for phase in (0., .25, .5, .75, 1.):
            geometry = motion.chop_geometry((1., 1., 2.), (1., 0., 0.), phase)
            wrist = Matrix(geometry['wrist_rotation'], geometry['right'])
            knife = wrist @ Matrix(motion.KNIFE_IN_WRIST_ROTATION, motion.knife_keep_translation())
            self.assertLess(math.dist(knife.transform_point(motion.KNIFE_EDGE_LOCAL), geometry['edge']), 1e-9)
            self.assertLess(math.dist(knife.transform_point(motion.KNIFE_GRIP_LOCAL), geometry['grip']), 1e-9)
            self.assertGreater(math.dist(geometry['left'], geometry['right']), .12)
            self.assertLess(knife.transform_vector((1., 0., 0.))[0], -.99)
            self.assertLessEqual(geometry['lift'], .030 + 1e-10)
        self.assertAlmostEqual(motion.chop_geometry((0, 0, 0), (1, 0, 0), .5)['lift'], .030)

    def test_only_actual_named_right_spherical_finger_channels_are_curled(self):
        names = ['left_index1', 'right_index1', 'right_index2', 'right_thumb1', 'right_unknown1', 'right_ring3']
        native = SimpleNamespace(get_link_ids=lambda: range(6), get_link_name=lambda i: names[i],
                                 get_link_num_joint_pos=lambda i: 1 if i == 5 else 4,
                                 get_link_joint_pos_offset=lambda i: 4 * i)
        joints = [0., 0., 0., 1.] * 6
        def increment(q, axis, angle):
            result = [0., 0., 0., math.cos(angle / 2.)]
            result[axis] = math.sin(angle / 2.); return result
        result, receipt = motion._finger_curl(joints, native, increment)
        self.assertEqual([r['name'] for r in receipt], ['right_index1', 'right_index2', 'right_thumb1'])
        self.assertEqual(joints, [0., 0., 0., 1.] * 6)
        self.assertEqual(result[:4], joints[:4]); self.assertEqual(receipt[-1]['local_axis'], 0)
        self.assertTrue(all(abs(sum(v * v for v in result[4 * i:4 * i + 4]) - 1) < 1e-9 for i in range(6)))


class NativeContractDoubleTests(unittest.TestCase):
    def make_pose(self, kinematic=True):
        sim = SimpleNamespace(now=1., get_world_time=lambda: sim.now)
        human = SimpleNamespace(params=SimpleNamespace(gripper_joints=[]))
        food = SimpleNamespace(translation=(0., .8, 0.))
        knife = SimpleNamespace(object_id=42, transformation=Matrix())
        def update_hands():
            geometry = motion.chop_geometry(food.translation, (1., 0., 0.), ((sim.now - 1.) / 1.4) % 1.)
            human.hands = (geometry['left'], geometry['right'])
            human.right_transform = Matrix(geometry['wrist_rotation'], geometry['right'])
        update_hands()
        human.ee_transform = lambda i: human.right_transform if i == 1 else Matrix(translation=human.hands[0])
        work = SimpleNamespace(uid=1, human=human, joints=[0., 0., 0., 1.],
                               apply=update_hands, restore=lambda: None)
        gm = SimpleNamespace(ee_index=1, is_grasped=True, snap_idx=42,
                             _kinematic_mode=kinematic, _keep_T=Matrix())
        gm.update_object_to_grasp = lambda: setattr(knife, 'transformation', human.ee_transform(1) @ gm._keep_T)
        keep = Matrix(motion.KNIFE_IN_WRIST_ROTATION, motion.knife_keep_translation())
        if not kinematic:
            gm._keep_T = keep
        obj = motion.GrippedChopPose(SimpleNamespace(sim=sim), work, food, knife, gm,
                                     ((0., 0., 0., 1.),) * 4, (0,), food.translation,
                                     (1., 0., 0.), 1., keep)
        helper = SimpleNamespace(_sim=lambda env: env.sim, _measure_hands=lambda h: h.hands)
        return obj, sim, helper

    def native_patch(self, helper):
        return patch.object(motion, '_legacy', return_value=helper)

    def test_real_right_grasp_drives_tool_and_read_only_audit_uses_palm(self):
        obj, sim, helper = self.make_pose()
        with self.native_patch(helper), patch.dict('sys.modules', {'magnum': SimpleNamespace(Vector3=lambda *v: tuple(v[0]) if len(v) == 1 else v)}):
            obj.apply(); self.assertFalse(obj.audit()['chop_motion_valid'])
            sim.now = 1.1; obj.apply(); before = deepcopy(obj._sample)
            actual = obj.audit()
            self.assertTrue(actual['chop_motion_valid']); self.assertTrue(actual['knife_grasped'])
            self.assertTrue(actual['kinematic_keep_transform_adapter'])
            self.assertTrue(actual['actual_keep_transform_matches'])
            self.assertLess(actual['knife_grip_error_m'], 1e-9)
            self.assertGreater(math.dist(actual['right_hand_grip_world'], actual['actual_hand_world'][1]), .06)
            self.assertEqual(obj._sample, before); self.assertEqual(obj.food.translation, (0., .8, 0.))
            obj.grasp_manager.ee_index = 0
            self.assertFalse(obj.audit()['chop_motion_valid'])
            with self.assertRaises(RuntimeError): obj.apply()

    def test_nonkinematic_uses_public_snap_keep_and_stale_or_wrong_grasp_fails(self):
        obj, sim, helper = self.make_pose(False)
        with self.native_patch(helper), patch.dict('sys.modules', {'magnum': SimpleNamespace(Vector3=lambda *v: tuple(v[0]) if len(v) == 1 else v)}):
            obj.apply(); sim.now += .1; obj.apply(); self.assertTrue(obj.audit()['chop_motion_valid'])
            self.assertFalse(obj.audit()['kinematic_keep_transform_adapter'])
            sim.now += .1; self.assertFalse(obj.audit()['native_clock_matches_sample'])
            obj.grasp_manager.snap_idx = 77
            self.assertFalse(obj.audit()['knife_grasped'])
            with self.assertRaises(RuntimeError): obj.apply()

    def test_smooth_turnarounds_remain_valid_over_four_seconds(self):
        obj, sim, helper = self.make_pose()
        with self.native_patch(helper), patch.dict('sys.modules', {'magnum': SimpleNamespace(Vector3=lambda *v: tuple(v[0]) if len(v) == 1 else v)}):
            obj.apply()
            # Sample symmetrically across an up/down reversal at 0.7s.
            times = [1. + n * .1 for n in range(1, 7)] + [1.65, 1.75] + [1.8 + n * .1 for n in range(34)]
            for now in times:
                sim.now = now; obj.apply()
                self.assertTrue(obj.audit()['chop_motion_valid'], now)
            with self.assertRaises(RuntimeError): obj.apply(1.)


if __name__ == '__main__':
    unittest.main()
