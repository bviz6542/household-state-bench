import math
import unittest
import numpy as np
from household_state_bench.exercise_reference_v2 import native_arm_midpoint_seed

class ArmSeed(unittest.TestCase):
    def test_bounded_joints_open_from_folded_limits_continuous_joint_preserved(self):
        out=native_arm_midpoint_seed([0,-math.pi,.4,3.],[-2.,-math.pi,-1e6,0.],[2.,.5,1e6,math.pi])
        np.testing.assert_allclose(out,[0.,(-math.pi+.5)/2,.4,math.pi/2])
    def test_inverted_or_nonfinite_limits_rejected(self):
        for low,high in (([1.],[0.]),([0.],[float('nan')])):
            with self.assertRaises(ValueError):native_arm_midpoint_seed([0.],low,high)
if __name__=='__main__':unittest.main()
