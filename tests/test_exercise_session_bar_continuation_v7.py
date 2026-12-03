"""Precise held-bar current-pose continuation boundaries; no native proof."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from household_state_bench.exercise_session_bar_continuation_v7 import (
    ExerciseSessionRuntimeV7, ExerciseSessionQwenV7,
)
from household_state_bench.exercise_session_bar_lane_v6 import ExerciseSessionRuntimeV6


def rotation(v):
    x,y,z=v
    a=np.array([[1,0,0],[0,np.cos(x),-np.sin(x)],[0,np.sin(x),np.cos(x)]])
    b=np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]])
    c=np.array([[np.cos(z),-np.sin(z),0],[np.sin(z),np.cos(z),0],[0,0,1]])
    return c@b@a


class Actor:
    def __init__(self):
        self.arm_joint_pos=np.array([.12,-.1,.22,.15,-.2,.1,.7])
        self.arm_joint_limits=(np.full(7,-3.),np.full(7,3.))
        self.base_pos=np.zeros(3);self.base_rot=0.;self.calls=0;self.stuck=False
    def ee_transform(self,uid):
        self.calls+=1;q=self.arm_joint_pos
        return SimpleNamespace(translation=np.zeros(3)if self.stuck else q[:3].copy(),
            rotation=lambda:np.eye(3)if self.stuck else rotation(q[3:6]))


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        temporary_root=Path(__file__).resolve().parents[1]/'build'/'exercise-held-lane-v6'
        temporary_root.mkdir(parents=True,exist_ok=True)
        output=temporary_root/('continuation-test-'+uuid4().hex);output.mkdir()
        self.tmp=SimpleNamespace(name=str(output))
        def cleanup():
            (output/'robot_target_measurements.jsonl').unlink(missing_ok=True)
            output.rmdir()
        self.addCleanup(cleanup)
        self.actor=Actor();self.manager=SimpleNamespace(is_grasped=True,snap_idx=372)
        self.runtime=ExerciseSessionRuntimeV7.__new__(ExerciseSessionRuntimeV7)
        self.runtime.w=SimpleNamespace(np=np,actor=lambda uid:self.actor,
            out=Path(self.tmp.name),tick=634,grasp=lambda uid:self.manager,
            items={'barbell':SimpleNamespace(object_id=372)})
        self.runtime.robot_job=dict(key='barbell',phase='bar_align_above',attachment=SimpleNamespace(K=np.eye(4)))
        self.runtime.set_robot_arm=lambda values:setattr(self.actor,'arm_joint_pos',np.array(values,dtype=float))

    def test_exact_goal_uses_only_current_seed_and_restores_actual_arm(self):
        original=self.actor.arm_joint_pos.copy();target=original[:3]+[.002,.003,-.001]
        goal=rotation(original[3:6]+[.03,-.02,.01])
        result=self.runtime.robot_arm_target(target,goal,precise=True)
        np.testing.assert_array_equal(self.actor.arm_joint_pos,original)
        log=json.loads((Path(self.tmp.name)/'robot_target_measurements.jsonl').read_text())
        np.testing.assert_array_equal(log['solver_seed'],original)
        np.testing.assert_array_equal(log['target'],target)
        np.testing.assert_array_equal(log['target_rotation'],goal)
        self.assertLessEqual(log['final_error_m'],.0002)
        self.assertLessEqual(log['rotation_matrix_error'],.0002)
        self.assertLessEqual(len(log['history']),80)
        np.testing.assert_array_equal(result['start'],original)
        self.assertEqual(log['solver_initialization'],'ONE_ACTUAL_CURRENT_NATIVE_POSE_CONTINUATION_NO_MULTISTART')

    def test_unreachable_target_retains_strict_failure_and_restores(self):
        original=self.actor.arm_joint_pos.copy();self.actor.stuck=True
        with self.assertRaisesRegex(RuntimeError,'exact original bar release pose'):
            self.runtime.robot_arm_target(np.array([1.,2.,3.]),np.eye(3),precise=True)
        np.testing.assert_array_equal(self.actor.arm_joint_pos,original)
        log=json.loads((Path(self.tmp.name)/'robot_target_measurements.jsonl').read_text())
        self.assertGreater(log['final_error_m'],.0002)

    def test_same_native_bar_grasp_required_before_any_measurement(self):
        for grasped,index in ((False,372),(True,373)):
            with self.subTest(grasped=grasped,index=index):
                self.manager.is_grasped=grasped;self.manager.snap_idx=index
                with self.assertRaisesRegex(RuntimeError,'exact current native bar grasp'):
                    self.runtime.robot_arm_target(np.zeros(3),np.eye(3),precise=True)
                self.assertEqual(self.actor.calls,0)

    def test_missing_attachment_rejected_without_measurement(self):
        self.runtime.robot_job['attachment']=None
        with self.assertRaisesRegex(RuntimeError,'Original measured attachment required'):
            self.runtime.robot_arm_target(np.zeros(3),np.eye(3),precise=True)
        self.assertEqual(self.actor.calls,0)

    def test_invalid_current_joints_rejected_without_clamping_or_measurement(self):
        self.actor.arm_joint_pos[0]=3.01;original=self.actor.arm_joint_pos.copy()
        with self.assertRaisesRegex(RuntimeError,'outside its scalar limits'):
            self.runtime.robot_arm_target(np.zeros(3),np.eye(3),precise=True)
        np.testing.assert_array_equal(self.actor.arm_joint_pos,original)
        self.assertEqual(self.actor.calls,0)

    def test_unrelated_solvers_delegate_unchanged(self):
        cases=[(None,True,np.eye(3)),
            (dict(key='dumbbell',phase='bar_align_above'),True,np.eye(3)),
            (dict(key='barbell',phase='reach'),True,np.eye(3)),
            (dict(key='barbell',phase='bar_align_above'),False,np.eye(3)),
            (dict(key='barbell',phase='bar_align_above'),True,None)]
        for job,precise,goal in cases:
            with self.subTest(job=job,precise=precise,goal=goal):
                self.runtime.robot_job=job
                with patch.object(ExerciseSessionRuntimeV6,'robot_arm_target',return_value='original')as old:
                    self.assertEqual(self.runtime.robot_arm_target(np.zeros(3),goal,precise=precise),'original')
                    old.assert_called_once()
        self.assertEqual(self.actor.calls,0)

    def test_model_and_reference_share_one_continuation_implementation(self):
        self.assertIs(ExerciseSessionQwenV7.robot_arm_target,ExerciseSessionRuntimeV7.robot_arm_target)


if __name__=='__main__':unittest.main()
