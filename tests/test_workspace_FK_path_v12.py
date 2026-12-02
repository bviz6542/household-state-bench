import unittest
from types import SimpleNamespace
import numpy as np
from household_state_bench.workspace_transport import constrained_FK_update,robot_plan,robot_reach_path


class CanonicalBoundedFK(unittest.TestCase):
    def test_outward_bound_is_removed_but_inward_is_allowed(self):
        J=np.array([[1.,1.],[0.,1.],[0.,0.]])
        q=np.array([1.,0.]);lo=np.array([0.,-2.]);hi=np.array([1.,2.])
        d=constrained_FK_update(J,np.array([1.,.2,0]),q,lo,hi)
        self.assertEqual(d[0],0);self.assertGreater(d[1],0)
        d=constrained_FK_update(np.eye(3),np.array([-1.,0.,0.]),np.ones(3),np.zeros(3),np.ones(3))
        self.assertLess(d[0],0)

    def actor(self,initial):
        class Actor:
            arm_joint_pos=list(initial)
            arm_joint_limits=([-2.]*3,[2.]*3)
            params=SimpleNamespace(arm_init_params=[0.,0.,0.])
            _fix_joint_values=None
            def update(self):pass
            def ee_transform(self,i):return SimpleNamespace(translation=np.array(self.arm_joint_pos))
        a=Actor();return SimpleNamespace(np=np,actor=lambda uid:a,event=lambda *args,**kw:None),a

    def test_solver_endpoint_is_independent_of_incoming_carry_pose(self):
        first,a=self.actor([1.,-.8,.2]);second,b=self.actor([-.6,.9,-.3])
        p=robot_plan(first,[.4,.3,.2]);q=robot_plan(second,[.4,.3,.2])
        np.testing.assert_allclose(p['end'],q['end'])
        np.testing.assert_array_equal(a.arm_joint_pos,[1.,-.8,.2])
        np.testing.assert_array_equal(b.arm_joint_pos,[-.6,.9,-.3])
        robot_reach_path(first,p)
        self.assertLessEqual(p['planned_max_ee_step_m'],.08)
        self.assertLessEqual(float(np.abs(p['end']-p['start']).max())/p['steps'],.12)
        np.testing.assert_array_equal(a.arm_joint_pos,[1.,-.8,.2])

    def test_oversized_single_path_rejects_and_restores(self):
        w,a=self.actor([0.,0.,0.])
        with self.assertRaises(RuntimeError):robot_reach_path(w,dict(start=np.zeros(3),end=np.array([100.,0.,0.])))
        np.testing.assert_array_equal(a.arm_joint_pos,[0.,0.,0.])

if __name__=='__main__':unittest.main()
