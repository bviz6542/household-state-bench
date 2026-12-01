import unittest
from types import SimpleNamespace
import numpy as np
from household_state_bench.workspace_transport import robot_plan,reach_residual,reach_goal_jacobian,FK_FIT_M

class ReleaseRegion(unittest.TestCase):
    def world(self,q):
        class Actor:
            arm_joint_limits=([0.,0.,0.],[1.,1.,1.]);_fix_joint_values=None
            def update(self):pass
            def ee_transform(self,index):return SimpleNamespace(translation=list(self.arm_joint_pos))
        a=Actor();a.arm_joint_pos=list(q)
        return SimpleNamespace(np=np,actor=lambda uid:a,event=lambda *args,**kw:None),a
    def test_grasp_point_stays_strict_but_release_can_use_interior_goal_region(self):
        w,a=self.world([1.,.3,.2]);target=np.array([1.05,.3,.2])
        with self.assertRaises(RuntimeError):robot_plan(w,target)
        p=robot_plan(w,target,release_region=True)
        self.assertAlmostEqual(p['endpoint_error_m'],.05)
        self.assertLessEqual(p['goal_residual_m'],FK_FIT_M)
        self.assertEqual(a.arm_joint_pos,[1.,.3,.2])
    def test_region_never_accepts_floating_or_outside_release_bound(self):
        w,a=self.world([.5,1.,.2])
        with self.assertRaises(RuntimeError):robot_plan(w,np.array([.5,1.05,.2]),release_region=True)
        w,a=self.world([1.,.3,.2])
        with self.assertRaises(RuntimeError):robot_plan(w,np.array([1.12,.3,.2]),release_region=True)
        self.assertEqual(a.arm_joint_pos,[1.,.3,.2])
    def test_current_height_is_a_point_even_inside_planar_region(self):
        r=reach_residual([.05,.03,0.],[0.,0.,0.],True)
        np.testing.assert_allclose(r,[0.,-.03,0.])
    def test_region_frees_interior_and_tangent_motion_but_retains_height(self):
        np.testing.assert_allclose(reach_goal_jacobian(np.eye(3),[.05,0.,0.],[0.,0.,0.],True),np.diag([0.,1.,0.]))
        np.testing.assert_allclose(reach_goal_jacobian(np.eye(3),[.1,0.,0.],[0.,0.,0.],True),np.diag([1.,1.,0.]))
        np.testing.assert_array_equal(reach_goal_jacobian(np.eye(3),[.05,0.,0.],[0.,0.,0.]),np.eye(3))

if __name__=='__main__':unittest.main()
