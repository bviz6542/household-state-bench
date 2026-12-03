"""Precise held-towel basket boundaries; no native reach/clearance proof."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from household_state_bench.exercise_session_basket_continuation_v12 import (
 ExerciseSessionRuntimeV12,ExerciseSessionQwenV12,ExerciseSessionCoverageReferenceV12,
 bounded_residual_dls_step_v12,PROFILE)
from household_state_bench.exercise_session_human_bar_symmetry_v11 import ExerciseSessionRuntimeV11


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


class BasketV12Tests(unittest.TestCase):
    def setUp(self):
        self.out=Path(__file__).resolve().parents[1]/'build'/'exercise-basket-v12'/('test-'+uuid4().hex)
        self.out.mkdir(parents=True)
        def cleanup():
            (self.out/'robot_target_measurements.jsonl').unlink(missing_ok=True);self.out.rmdir()
        self.addCleanup(cleanup)
        self.actor=Actor();self.manager=SimpleNamespace(is_grasped=True,snap_idx=375)
        self.check_calls=0
        def check_held():self.check_calls+=1
        self.attachment=SimpleNamespace(manager=self.manager,object_id=375,K=np.eye(4),check_held=check_held)
        self.runtime=ExerciseSessionRuntimeV12.__new__(ExerciseSessionRuntimeV12)
        self.runtime.w=SimpleNamespace(np=np,actor=lambda uid:self.actor,out=self.out,tick=823,
            grasp=lambda uid:self.manager,items={'hand_towel':SimpleNamespace(object_id=375)})
        self.runtime.robot_job=dict(key='hand_towel',action='RETURN_ITEM',target='used_towel_home',phase='basket_align_above',attachment=self.attachment)
        self.runtime.set_robot_arm=lambda values:setattr(self.actor,'arm_joint_pos',np.asarray(values,dtype=float).copy())

    def solve(self):
        q=self.actor.arm_joint_pos
        return self.runtime.robot_arm_target(q[:3]+[.002,.003,-.001],rotation(q[3:6]+[.03,-.02,.01]),precise=True)

    def test_precise_goal_single_current_seed_and_arm_K_restoration(self):
        original=self.actor.arm_joint_pos.copy();K=self.attachment.K.copy();result=self.solve()
        np.testing.assert_array_equal(self.actor.arm_joint_pos,original)
        np.testing.assert_array_equal(self.attachment.K,K);self.assertEqual(self.check_calls,2)
        log=json.loads((self.out/'robot_target_measurements.jsonl').read_text())
        np.testing.assert_array_equal(log['solver_seed'],original)
        np.testing.assert_array_equal(result['start'],original)
        self.assertLessEqual(log['final_error_m'],.0002);self.assertLessEqual(log['rotation_matrix_error'],.0002)
        self.assertLessEqual(len(log['history']),80)
        self.assertEqual(log['precision_profile'],'BAR_CARTESIAN_0P2MM_0P0002FROB')
        self.assertEqual(log['solver_initialization'],'ONE_ACTUAL_CURRENT_NATIVE_POSE_CONTINUATION_NO_MULTISTART')
        self.assertEqual(log['profile'],PROFILE)
        self.assertEqual(log['solver_step_law'],'BOUND_FEASIBLE_ADD_ONLY_RESIDUAL_REDISTRIBUTED_DLS_NOT_GLOBAL_QP')
        self.assertIn('active_set_steps',log)

    def test_all_three_existing_basket_phases_use_one_current_seed(self):
        for phase in ('basket_raise_clear','basket_align_above','basket_vertical_lower'):
            with self.subTest(phase=phase):
                self.runtime.robot_job['phase']=phase;self.solve()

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
        with self.assertRaisesRegex(RuntimeError,'original precise basket pose'):
            self.runtime.robot_arm_target(np.ones(3),np.eye(3),precise=True)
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

    def test_nonbasket_bar_regular_unheld_otherobject_and_action_delegate(self):
        base=dict(key='hand_towel',action='RETURN_ITEM',target='used_towel_home',phase='basket_align_above')
        cases=[(None,True,np.eye(3)),(dict(key='barbell',phase='bar_align_above'),True,np.eye(3)),
            (dict(base,phase='reach_grasp'),True,np.eye(3)),(base,False,np.eye(3)),(base,True,None),
            (dict(base,key='water_bottle'),True,np.eye(3)),(dict(base,action='SUPPLY_ITEM'),True,np.eye(3)),
            (dict(base,target='recovery_station'),True,np.eye(3))]
        for job,precise,goal in cases:
            with self.subTest(job=job,precise=precise,goal=goal):
                self.runtime.robot_job=job
                with patch.object(ExerciseSessionRuntimeV11,'robot_arm_target',return_value='unchanged')as old:
                    self.assertEqual(self.runtime.robot_arm_target(np.zeros(3),goal,precise=precise),'unchanged')
                    old.assert_called_once()
        self.assertEqual(self.actor.calls,0)

    def test_invalid_current_joints_fail_without_seed_clamping(self):
        self.actor.arm_joint_pos[0]=3.01
        with self.assertRaisesRegex(RuntimeError,'outside scalar limits'):self.solve()
        self.assertEqual(self.actor.calls,0)

    def test_reference_and_model_share_one_low_level_implementation(self):
        self.assertIs(ExerciseSessionRuntimeV12.robot_arm_target,ExerciseSessionQwenV12.robot_arm_target)
        self.assertIs(ExerciseSessionRuntimeV12.robot_arm_target,ExerciseSessionCoverageReferenceV12.robot_arm_target)
        self.assertIs(ExerciseSessionRuntimeV12.native_terminal,ExerciseSessionRuntimeV11.native_terminal)


class BoundedStepV12Tests(unittest.TestCase):
    def test_saturated_axis_residual_is_redistributed_to_free_axis(self):
        J=np.array([[1.,1.]]);error=np.array([1.]);lower=np.array([-1.,-1.]);upper=np.array([.2,1.])
        step,records=bounded_residual_dls_step_v12(J,error,lower,upper,np)
        old=J.T@np.linalg.solve(J@J.T+np.eye(1)*.025**2,error)
        old=np.clip(old,lower,upper)
        self.assertEqual(step[0],.2);self.assertGreater(step[1],.79)
        self.assertLess(np.linalg.norm(error-J@step),np.linalg.norm(error-J@old))
        self.assertEqual(records[-1]['fixed_axes'],[0]);self.assertLessEqual(len(records),3)

    def test_all_axes_fixed_remain_feasible_without_new_seed(self):
        lower=np.array([0.,-.1]);upper=np.array([.2,0.])
        step,records=bounded_residual_dls_step_v12(np.eye(2),np.array([3.,-4.]),lower,upper,np)
        np.testing.assert_array_equal(step,[.2,-.1]);self.assertLessEqual(len(records),3)
        self.assertEqual(records[-1]['fixed_axes'],[0,1])

    def test_current_infeasible_or_nonfinite_system_is_rejected(self):
        for lower,upper,error in (([.1,0.],[1.,1.],[1.,1.]),([-1.,-1.],[0.,-.1],[1.,1.]),
                                  ([-1.,-1.],[1.,1.],[float('nan'),1.])):
            with self.subTest(lower=lower,upper=upper,error=error):
                with self.assertRaises(ValueError):
                    bounded_residual_dls_step_v12(np.eye(2),np.asarray(error),np.asarray(lower),np.asarray(upper),np)

    def test_actual_closed_fixture_retains_canonical_goal_and_measured_K(self):
        fixture=json.loads((Path(__file__).parent/'fixtures/exercise_basket_actual_1214_v12.json').read_text())
        row=fixture['actual_1214'];self.assertEqual(row['tick'],1214)
        self.assertGreater(row['final_error_m'],.0002);self.assertGreater(row['rotation_matrix_error'],.0002)
        self.assertEqual(fixture['actual_1213_held']['object_id'],375)
        np.testing.assert_array_equal(np.asarray(fixture['basket_route_event']['goal_body'])[:3,:3],np.eye(3))
        self.assertEqual(len(fixture['actual_1213_held']['command_K']),4)
        self.assertEqual(row['solver_initialization'],'ONE_NATIVE_FINITE_LIMIT_MIDPOINT_NO_MULTISTART')


if __name__=='__main__':unittest.main()
