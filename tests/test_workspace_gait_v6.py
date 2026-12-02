import unittest
import numpy as np
from household_state_bench.workspace_gait_v6 import interval_count,interpolate_rigid
from household_state_bench.workspace_transitions import LIMITS

class GaitMath(unittest.TestCase):
    def test_motion_bound_budget_and_cap(self):
        values=dict.fromkeys(LIMITS,0.);values['foot']=.56
        self.assertEqual(interval_count(values),10)
        values['foot']=100.
        with self.assertRaises(RuntimeError):interval_count(values)
        values['foot']=float('nan')
        with self.assertRaises(ValueError):interval_count(values)
    def test_rigid_half_turn_and_paired_frames(self):
        a=np.eye(4);b=np.eye(4);b[:3,:3]=[[0,0,1],[0,1,0],[-1,0,0]];b[:3,3]=[2.,1.,-3.]
        F=interpolate_rigid(a,b,.5)
        np.testing.assert_allclose(F[:3,3],[1.,.5,-1.5]);self.assertAlmostEqual(np.linalg.det(F[:3,:3]),1.)
        self.assertAlmostEqual(F[0,0],2**-.5)
        B=interpolate_rigid(b,a,.25);C=np.eye(4);C[:3,3]=[.1,-.2,.3]
        O=C@np.linalg.inv(B)@F
        np.testing.assert_allclose(B@np.linalg.inv(C)@O,F,atol=1e-12)

if __name__=='__main__':unittest.main()
