"""Only new phase/clock boundaries, never native reach/physics proof."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from household_state_bench.exercise_low_source_runtime_v4 import (
    ExerciseLowSourceRuntimeV4,held_step_is_same_clock_jump,
)

class LowSourceRuntimeBoundary(unittest.TestCase):
    def test_original_bilateral_bar_grasp_is_forwarded(self):
        trial=object.__new__(ExerciseLowSourceRuntimeV4);job={}
        with patch('household_state_bench.exercise_low_source_runtime_v4.ExerciseReferenceV2.grasp')as base:
            trial.grasp(1,'barbell',job,bilateral=True)
            base.assert_called_once_with(trial,1,'barbell',job,bilateral=True)

    def test_grasp_returns_before_restore_carry_or_a_same_tick_raise(self):
        calls=[]
        def fit(hands,**kw):calls.append(('fit',hands.copy(),kw));return {'native_pose_verified':True}
        def forbidden():raise AssertionError('Instantaneous restore is forbidden while held')
        pose=SimpleNamespace(fit_work=fit,restore=forbidden)
        actor=SimpleNamespace(base_rot=0.,ee_transform=lambda i:SimpleNamespace(translation=np.array([0.,.04,0.])))
        w=SimpleNamespace(np=np,tick=8,sim=SimpleNamespace(get_world_time=lambda:.8),
            actor=lambda uid:actor,items={'yoga_block':SimpleNamespace(translation=np.array([0.,.04,0.]))})
        trial=object.__new__(ExerciseLowSourceRuntimeV4);trial.w=w
        trial.human_job=dict(kind='HumanSupply',key='yoga_block',phase='reach',source='equipment_storage',
            pose=pose,phase_started=0.,start_hands=np.array([[0.,.7,0.],[0.,.7,.2]]))
        trial.grip_world=lambda key:np.array([0.,.04,0.]);trial.grasp=lambda *args:calls.append(('grasp',))
        trial.event=lambda *args,**kwargs:None
        trial.route=lambda *args:(_ for _ in()).throw(AssertionError('No carry route in grasp interval'))
        trial.advance_human_supply()
        self.assertEqual(trial.human_job['phase'],'recover_source')
        self.assertEqual(calls[1][0],'grasp');self.assertEqual(len(calls),2)
        self.assertEqual(trial.human_job['held_continuity_previous']['tick'],8)
    def test_same_clock_object_jump_is_rejected_without_inventing_velocity(self):
        self.assertTrue(held_step_is_same_clock_jump(8,8,.30))
        self.assertFalse(held_step_is_same_clock_jump(8,9,.03))
        self.assertFalse(held_step_is_same_clock_jump(8,8,0.))
        self.assertFalse(held_step_is_same_clock_jump(None,0,0.))

if __name__=='__main__':unittest.main()
