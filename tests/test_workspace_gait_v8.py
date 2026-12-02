import unittest
import numpy as np
from household_state_bench.workspace_gait_v8 import interpolate_rigid,control_joints

class UnitControls(unittest.TestCase):
    def test_roundoff_in_input_does_not_scale_authored_rotation(self):
        a=np.eye(4);a[:3,:3]*=1.+1e-6
        theta=.15;b=np.eye(4);b[:3,:3]=[[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]]
        b[:3,:3]*=1.+1e-6;before=a.copy()
        for t in (0.,.25,.5,.75,1.):
            c=interpolate_rigid(a,b,t)
            np.testing.assert_allclose(c[:3,:3].T@c[:3,:3],np.eye(3),atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(c[:3,:3]),1.,places=12)
        np.testing.assert_array_equal(a,before)
    def test_controls_use_actual_offset_schema_and_leave_scalars(self):
        raw=[0.,0.,0.,1.+1e-7,.2];copy=list(raw)
        result=control_joints(raw,[dict(offset=0,count=4),dict(offset=4,count=1)])
        self.assertEqual(result,[0.,0.,0.,1.,.2]);self.assertEqual(raw,copy)
    def test_invalid_control_is_rejected(self):
        with self.assertRaises(ValueError):control_joints([0.,0.,0.,0.],[dict(offset=0,count=4)])

if __name__=='__main__':unittest.main()
