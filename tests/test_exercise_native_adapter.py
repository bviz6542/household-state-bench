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
    @property
    def arm_joint_limits(self):return np.full(3,-.25),np.full(3,.25)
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

    def test_unreachable_arm_target_cannot_exceed_real_limits(self):
        actor=FixedArm();driver=ExerciseReference.__new__(ExerciseReference)
        driver.w=types.SimpleNamespace(np=np,actor=lambda uid:actor)
        with self.assertRaisesRegex(RuntimeError,'cannot reach'):
            driver.robot_arm_target(np.array([10.,0.,0.]))
        self.assertTrue(np.allclose(actor.arm_joint_pos,[0.,0.,0.]))
        with self.assertRaisesRegex(RuntimeError,'limits'):
            driver.set_robot_arm([.26,0.,0.])

    def terminal_driver(self):
        driver=ExerciseReference.__new__(ExerciseReference)
        keys=('barbell','yoga_block','hand_towel','yoga_mat')
        items={k:types.SimpleNamespace(translation=np.zeros(3))for k in keys}
        driver.w=types.SimpleNamespace(np=np,items=items,supported=lambda *args:{'verified':True},
            outside_lift=lambda:True,hands_empty=lambda:True,object_packet=lambda k:{'id':k},
            layout={'object_initials':{'yoga_mat':{'position':[0.,0.,0.]}},'destinations':{
                'equipment_storage':{k:{'position':[0.,0.,0.]}for k in ('barbell','yoga_block')},
                'used_towel_home':{'hand_towel':{'position':[0.,0.,0.]}}}})
        driver.flow=types.SimpleNamespace(terminal=lambda:True)
        driver.robot_job=driver.human_job=None
        return driver

    def test_shared_floor_support_does_not_prove_final_destination(self):
        driver=self.terminal_driver();self.assertTrue(driver.native_terminal()['pass'])
        driver.w.items['barbell'].translation=np.array([2.,0.,0.])
        result=driver.native_terminal()
        self.assertFalse(result['pass'])
        self.assertFalse(result['current_destination_membership']['barbell']['verified'])

    def test_past_departure_cannot_replace_current_human_location(self):
        driver=self.terminal_driver();driver.w.outside_lift=lambda:False
        result=driver.native_terminal()
        self.assertFalse(result['pass']);self.assertFalse(result['human_currently_outside_lift_zone'])


if __name__=='__main__':unittest.main()
