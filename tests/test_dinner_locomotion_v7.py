"""CPU geometry/ownership boundaries; this does not execute a native gait."""
import ast
import importlib
import math
from pathlib import Path
import unittest
from types import SimpleNamespace

from household_state_bench.dinner_locomotion_v7 import (
    horizontal_distance, wrapped_angle, bounded_heading, trot_foot_offset,
    lower_body_slices, merge_lower_body, _leg_label, NativeDinnerLocomotion,
    _assert_path_root,
)


class NativeSkeletonDouble:
    names = ['pelvis', 'left_hip', 'left_knee', 'left_ankle', 'right_hip', 'right_knee',
             'right_ankle', 'spine', 'left_wrist', 'right_wrist', 'right_index1']
    def get_link_ids(self):return range(len(self.names))
    def get_link_name(self, link):return self.names[link]
    def get_link_num_joint_pos(self, link):return 4 if link else 0
    def get_link_joint_pos_offset(self, link):return (link-1)*4 if link else 0


class MatrixDouble:
    def __init__(self, *columns):
        self.columns = [list(column) for column in columns]
    def __getitem__(self, column):return self.columns[column]


class AliasingControllerDouble:
    joint_pose = [2.]
    obj_transform_offset = None
    def reset(self, base):self.obj_transform_base=base
    def translate_and_rotate_with_gait(self, distance, yaw):
        self.obj_transform_base.columns[3][0]+=distance
    def calculate_stop_pose(self):
        # Deliberately mutate the retained reset input to exercise stop's
        # ownership boundary too; actual SDK stop currently only changes joints.
        self.obj_transform_base.columns[3][0]+=10.


class HumanActorDouble:
    base_rot = 0.
    def __init__(self):
        self.base_transformation=MatrixDouble((1,0,0,0),(0,1,0,0),(0,0,1,0),(1,0,0,1))
        self.sim_obj=SimpleNamespace(joint_positions=[1.])
    @property
    def base_pos(self):return self.base_transformation.columns[3][:3]
    def set_joint_transform(self, joints, offset, base):
        self.base_transformation=base;self.sim_obj.joint_positions=joints
    def update(self):pass


class DinnerLocomotionV7Tests(unittest.TestCase):
    def test_sdk_reset_alias_cannot_change_authoritative_step_or_stop_root(self):
        actor=HumanActorDouble();motion=NativeDinnerLocomotion.__new__(NativeDinnerLocomotion)
        motion.mn=SimpleNamespace(Matrix4=MatrixDouble,Vector4=lambda column:tuple(column))
        motion.sim=SimpleNamespace(get_world_time=lambda:0.)
        motion.human_uid=1;motion.robot_uid=0;motion.controller=AliasingControllerDouble()
        motion.distance={1:0.};motion.gait_distance={1:0.};motion.moving={1:False}
        motion.last_yaw={1:0.};motion.last={};motion.human_lower=[]
        motion._actor=lambda uid:actor;motion.audit=lambda uid:dict(base_position=actor.base_pos)
        for previous,current in (((.9,0,0),(1,0,0)),((1,0,0),(1.1,0,0))):
            actor.base_transformation.columns[3][:3]=list(current)
            result=motion.step(1,previous,current,.1)
            self.assertEqual(result['base_position'],list(current))
        motion.stop(1)
        self.assertEqual(actor.base_pos,[1.1,0.,0.])
        self.assertFalse(motion.moving[1])
        self.assertNotEqual(motion.controller.obj_transform_base.columns[3][0],actor.base_pos[0])

    def test_root_guard_keeps_two_mm_threshold_and_includes_diagnostic_values(self):
        _assert_path_root(1,(0,0,0),(.0019,0,0))
        with self.assertRaisesRegex(RuntimeError,r'uid=1 expected=.* actual='):
            _assert_path_root(1,(0,0,0),(.0021,0,0))

    def test_actual_horizontal_distance_ignores_bob_but_not_root_motion(self):
        self.assertAlmostEqual(horizontal_distance((0, 0, 0), (3, 9, 4)), 5.)
        self.assertEqual(horizontal_distance((1, 0, 2), (1, .03, 2)), 0.)
        with self.assertRaises(ValueError):horizontal_distance((math.nan, 0, 0), (0, 0, 0))
        self.assertAlmostEqual(wrapped_angle(2*math.pi+.2), .2)
        self.assertAlmostEqual(wrapped_angle(-2*math.pi-.2), -.2)
        self.assertAlmostEqual(bounded_heading(0.,math.pi/2,.1),.24)
        self.assertAlmostEqual(wrapped_angle(bounded_heading(math.pi-.01,-math.pi+.01,.1)-(-math.pi+.01)),0.)

    def test_planted_foot_trajectory_cancels_actual_forward_root_travel(self):
        stride=.6
        world=[]
        for phase in (0., .1, .2, .3, .4):
            longitudinal, lift, state=trot_foot_offset(phase,stride_distance=stride)
            world.append(stride*phase+longitudinal)
            self.assertEqual((lift,state),(0.,'stance'))
        self.assertLess(max(world)-min(world), 1e-12)

    def test_diagonal_trot_has_one_planted_pair_and_one_lifted_pair(self):
        a=trot_foot_offset(.25);b=trot_foot_offset(.75)
        self.assertEqual(a[2], 'stance');self.assertEqual(a[1],0.)
        self.assertEqual(b[2], 'swing');self.assertAlmostEqual(b[1],.045)
        self.assertAlmostEqual(trot_foot_offset(.5)[1],0.)
        self.assertAlmostEqual(trot_foot_offset(1.)[0],trot_foot_offset(0.)[0])
        for phase in (i/100 for i in range(101)):
            shift, lift, _=trot_foot_offset(phase)
            self.assertLessEqual(abs(shift),.15+1e-12)
            self.assertTrue(0<=lift<=.045+1e-12)

    def test_only_named_native_leg_channels_replace_carrying_pose(self):
        rows=lower_body_slices(NativeSkeletonDouble())
        current=[float(i)for i in range(40)];walking=[-float(i)-1 for i in range(40)]
        result=merge_lower_body(current,walking,rows)
        changed={i for row in rows for i in range(row['start'],row['start']+row['count'])}
        self.assertEqual(len(rows),6)
        for i in range(40):self.assertEqual(result[i],walking[i]if i in changed else current[i])
        self.assertEqual(result[28:],current[28:])
        self.assertEqual(current,list(float(i)for i in range(40)))

    def test_ambiguous_leg_groups_and_invalid_ranges_are_rejected(self):
        self.assertEqual(_leg_label(['fl_hx','fl_hy','fl_kn']),'fl')
        self.assertEqual(_leg_label(['fl.hip','fl.uleg','fl.lleg']),'fl')
        self.assertEqual(_leg_label(['rear_right_hip','rear_right_knee']),'hr')
        self.assertEqual(_leg_label(['rl_hx','rl_hy','rl_kn']),'hl')
        with self.assertRaises(RuntimeError):_leg_label(['hip','knee'])
        with self.assertRaises(ValueError):merge_lower_body([0]*4,[0]*4,[dict(start=3,count=4)])
        for kwargs in (dict(stride_distance=.01),dict(clearance=.2),dict(clearance=math.nan)):
            with self.assertRaises(ValueError):trot_foot_offset(0,**kwargs)

    def test_import_is_native_free_and_uses_python39_grammar(self):
        module=importlib.import_module('household_state_bench.dinner_locomotion_v7')
        source=Path(module.__file__).read_text(encoding='utf-8')
        tree=ast.parse(source,feature_version=(3,9))
        top_imports=[node for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom))]
        text='\n'.join(ast.get_source_segment(source,node)for node in top_imports)
        self.assertNotIn('habitat',text)
        self.assertNotIn('magnum',text)
        self.assertNotIn('numpy',text)


if __name__=='__main__':unittest.main()
