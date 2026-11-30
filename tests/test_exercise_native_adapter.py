"""Synthetic native-API doubles, not a Habitat/GPU execution."""
import types
import unittest
import numpy as np

from household_state_bench.exercise_native_reference import ExerciseReference


class FixedArm:
    def __init__(self):
        self._fix_joint_values=[0.,0.,0.]
        self._positions=np.zeros(3)
        self.fixed_set_calls=0
    @property
    def arm_joint_pos(self):return self._positions.copy()
    @arm_joint_pos.setter
    def arm_joint_pos(self,value):self._positions=np.asarray(value,dtype=float)
    def set_fixed_arm_joint_pos(self,value):
        self._fix_joint_values=list(value);self.arm_joint_pos=value;self.fixed_set_calls+=1
    def update(self):self.arm_joint_pos=self._fix_joint_values
    def ee_transform(self,index):return types.SimpleNamespace(translation=self._positions.copy())


class ExerciseNativeAPIContractTests(unittest.TestCase):
    def test_fk_fit_respects_fixed_arm_update_and_restores_original(self):
        actor=FixedArm();driver=ExerciseReference.__new__(ExerciseReference)
        driver.w=types.SimpleNamespace(np=np,actor=lambda uid:actor)
        target=np.array([.14,.17,.12]);result=driver.robot_arm_target(target)
        self.assertLessEqual(result['final_error_m'],.075)
        self.assertTrue(np.allclose(actor.arm_joint_pos,[0.,0.,0.]))
        self.assertTrue(np.allclose(actor._fix_joint_values,[0.,0.,0.]))
        self.assertGreater(actor.fixed_set_calls,2)
        driver.set_robot_arm(result['end'])
        self.assertLessEqual(np.linalg.norm(actor.ee_transform(0).translation-target),.075)


if __name__=='__main__':unittest.main()
