"""A grasp commits its own interval before any full6D lift IK."""
from types import SimpleNamespace
import unittest
import numpy as np
from household_state_bench.exercise_reference_v2 import ExerciseReferenceV2

class GraspPhaseBoundary(unittest.TestCase):
    def test_no_zero_fraction_lift_solve_after_grasp(self):
        trial=ExerciseReferenceV2.__new__(ExerciseReferenceV2)
        trial.w=SimpleNamespace(items={'barbell':SimpleNamespace(transformation=np.eye(4))},
            mn=SimpleNamespace(Matrix4=lambda x:x.copy()),sim=SimpleNamespace(get_world_time=lambda:26.8),
            actor=lambda uid:SimpleNamespace(arm_joint_pos=[.3],ee_transform=lambda i:SimpleNamespace(translation=[0,0,0])))
        trial.robot_job=dict(phase='reach_grasp',key='barbell',arm_tick=7,
                            arm=dict(start=np.array([0.]),end=np.array([.3])))
        called=[]
        trial.set_robot_arm=lambda v:called.append('arm')
        trial.event=lambda *a,**k:None
        trial.grasp=lambda *a:called.append('grasp')
        trial.robot_arm_target=lambda *a:(_ for _ in ()).throw(AssertionError('No u=0 IK'))
        trial.advance_robot()
        self.assertEqual(called,['arm','grasp'])
        self.assertEqual(trial.robot_job['phase'],'lift_carry')
        self.assertEqual(trial.robot_job['lift_started'],26.8)

if __name__=='__main__':unittest.main()
