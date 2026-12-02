import math
import unittest
import numpy as np
from household_state_bench.exercise_heading_binding_v6 import rigid_heading_command

class HeadingBindingBoundary(unittest.TestCase):
    def test_intended_sdk_yaw_is_rigid_and_keeps_translation(self):
        for yaw in (-math.pi,-1.,0.,1.,math.pi):
            m=np.asarray(rigid_heading_command(yaw,-math.pi/2,[-5.9,.85,-4.]))
            np.testing.assert_allclose(m[:3,:3].T@m[:3,:3],np.eye(3),atol=1e-15)
            self.assertAlmostEqual(np.linalg.det(m[:3,:3]),1.)
            self.assertAlmostEqual(math.atan2(m[0,2],m[0,0]),math.atan2(math.sin(yaw+math.pi/2),math.cos(yaw+math.pi/2)))
            np.testing.assert_array_equal(m[:3,3],[-5.9,.85,-4.])
    def test_invalid_command_is_not_repaired(self):
        with self.assertRaises(ValueError):rigid_heading_command(float('nan'),0.,[1.,2.,3.])
        with self.assertRaises(ValueError):rigid_heading_command(0.,0.,[1.,2.])

if __name__=='__main__':unittest.main()
