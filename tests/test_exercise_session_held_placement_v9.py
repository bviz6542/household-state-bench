"""Generic held regular placement boundaries, never native clearance proof."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from household_state_bench.exercise_session_held_placement_v9 import ExerciseSessionRuntimeV9,ExerciseSessionQwenV9
from household_state_bench.exercise_session_bar_continuation_v7 import ExerciseSessionRuntimeV7


def rotation(v):
    x,y,z=v
    return np.array([[np.cos(z),-np.sin(z),0],[np.sin(z),np.cos(z),0],[0,0,1]])@\
        np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]])@\
        np.array([[1,0,0],[0,np.cos(x),-np.sin(x)],[0,np.sin(x),np.cos(x)]])


class Actor:
    def __init__(self):
        self.arm_joint_pos=np.array([.12,-.1,.22,.15,-.2,.1,.7])
        self.arm_joint_limits=(np.full(7,-3.),np.full(7,3.))
        self.base_pos=np.zeros(3);self.base_rot=0.;self.calls=0;self.stuck=False
    def ee_transform(self,uid):
        self.calls+=1;q=self.arm_joint_pos
        return SimpleNamespace(translation=np.zeros(3)if self.stuck else q[:3].copy(),
            rotation=lambda:np.eye(3)if self.stuck else rotation(q[3:6]))


class PlacementV9Tests(unittest.TestCase):
    def setUp(self):
        self.out=Path(__file__).resolve().parents[1]/'build'/'exercise-placement-v9'/('test-'+uuid4().hex)
        self.out.mkdir(parents=True)
        def cleanup():
            (self.out/'robot_target_measurements.jsonl').unlink(missing_ok=True);self.out.rmdir()
        self.addCleanup(cleanup)
        self.actor=Actor();self.manager=SimpleNamespace(is_grasped=True,snap_idx=375)
        self.check_calls=0
        def check_held():self.check_calls+=1
        self.attachment=SimpleNamespace(manager=self.manager,object_id=375,K=np.eye(4),check_held=check_held)
        self.runtime=ExerciseSessionRuntimeV9.__new__(ExerciseSessionRuntimeV9)
        self.runtime.w=SimpleNamespace(np=np,actor=lambda uid:self.actor,out=self.out,tick=823,
            grasp=lambda uid:self.manager,items={'hand_towel':SimpleNamespace(object_id=375)})
        self.runtime.robot_job=dict(key='hand_towel',phase='align_release',attachment=self.attachment)
        self.runtime.set_robot_arm=lambda values:setattr(self.actor,'arm_joint_pos',np.asarray(values,dtype=float).copy())

    def solve(self):
        q=self.actor.arm_joint_pos
        return self.runtime.robot_arm_target(q[:3]+[.002,.003,-.001],rotation(q[3:6]+[.03,-.02,.01]))

    def test_regular_goal_single_current_seed_and_arm_K_restoration(self):
        original=self.actor.arm_joint_pos.copy();K=self.attachment.K.copy();result=self.solve()
        np.testing.assert_array_equal(self.actor.arm_joint_pos,original)
        np.testing.assert_array_equal(self.attachment.K,K);self.assertEqual(self.check_calls,2)
        log=json.loads((self.out/'robot_target_measurements.jsonl').read_text())
        np.testing.assert_array_equal(log['solver_seed'],original)
        np.testing.assert_array_equal(result['start'],original)
        self.assertLessEqual(log['final_error_m'],.075);self.assertLessEqual(log['rotation_matrix_error'],.014)
        self.assertLessEqual(len(log['history']),80)
        self.assertEqual(log['precision_profile'],'REGULAR_NATIVE_ARM')
        self.assertEqual(log['solver_initialization'],'ONE_ACTUAL_CURRENT_NATIVE_POSE_CONTINUATION_NO_MULTISTART')

    def test_no_object_type_specific_branch(self):
        for key,index in (('dumbbell',373),('kettlebell',376),('hand_towel',375),('water_bottle',377)):
            with self.subTest(key=key):
                self.runtime.w.items[key]=SimpleNamespace(object_id=index)
                self.manager.snap_idx=index;self.attachment.object_id=index;self.runtime.robot_job['key']=key
                self.solve()

    def test_stale_or_wrong_held_id_rejected_before_measurement(self):
        for held,index in ((False,None),(True,999)):
            with self.subTest(held=held,index=index):
                self.manager.is_grasped=held;self.manager.snap_idx=index
                with self.assertRaisesRegex(RuntimeError,'exact native held object ID'):self.solve()
                self.assertEqual(self.actor.calls,0);self.assertEqual(self.check_calls,0)

    def test_foreign_attachment_or_manager_rejected_before_measurement(self):
        for manager,index in ((self.manager,999),(SimpleNamespace(),375)):
            with self.subTest(manager=manager,index=index):
                self.attachment.manager=manager;self.attachment.object_id=index
                with self.assertRaisesRegex(RuntimeError,'matching original native attachment manager'):self.solve()
                self.assertEqual(self.actor.calls,0)

    def test_measured_held_gate_runs_before_pose_trials(self):
        def failed():raise RuntimeError('actual attachment gate failed')
        self.attachment.check_held=failed
        with self.assertRaisesRegex(RuntimeError,'actual attachment gate failed'):self.solve()
        self.assertEqual(self.actor.calls,0)

    def test_unreachable_goal_remains_failure_and_restores_original_arm_K(self):
        original=self.actor.arm_joint_pos.copy();self.actor.stuck=True
        with self.assertRaisesRegex(RuntimeError,'original regular held placement pose'):
            self.runtime.robot_arm_target(np.ones(3),np.eye(3))
        np.testing.assert_array_equal(self.actor.arm_joint_pos,original);self.assertEqual(self.check_calls,2)
        np.testing.assert_array_equal(self.attachment.K,np.eye(4))

    def test_attachment_K_is_never_repaired_or_retuned(self):
        original=self.actor.arm_joint_pos.copy()
        def mutate(values):
            self.actor.arm_joint_pos=np.asarray(values).copy()
            if not np.array_equal(values,original):self.attachment.K[0,3]=.1
        self.runtime.set_robot_arm=mutate
        with self.assertRaisesRegex(RuntimeError,'attachment K changed'):self.solve()
        np.testing.assert_array_equal(self.actor.arm_joint_pos,original)
        self.assertEqual(self.attachment.K[0,3],.1)

    def test_precise_bar_and_unrelated_phases_delegate_unchanged(self):
        cases=[(None,False,np.eye(3)),(dict(key='barbell',phase='bar_align_above'),True,np.eye(3)),
            (dict(key='hand_towel',phase='reach_grasp'),False,np.eye(3)),
            (dict(key='hand_towel',phase='align_release'),False,None)]
        for job,precise,goal in cases:
            with self.subTest(job=job,precise=precise,goal=goal):
                self.runtime.robot_job=job
                with patch.object(ExerciseSessionRuntimeV7,'robot_arm_target',return_value='unchanged')as old:
                    self.assertEqual(self.runtime.robot_arm_target(np.zeros(3),goal,precise=precise),'unchanged')
                    old.assert_called_once()
        self.assertEqual(self.actor.calls,0)

    def test_invalid_current_joints_fail_without_seed_clamping(self):
        self.actor.arm_joint_pos[0]=3.01
        with self.assertRaisesRegex(RuntimeError,'outside scalar limits'):self.solve()
        self.assertEqual(self.actor.calls,0)

    def test_reference_and_model_share_one_low_level_implementation(self):
        self.assertIs(ExerciseSessionRuntimeV9.robot_arm_target,ExerciseSessionQwenV9.robot_arm_target)


if __name__=='__main__':unittest.main()
