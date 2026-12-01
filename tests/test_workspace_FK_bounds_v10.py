import unittest
from types import SimpleNamespace
import numpy as np
from household_state_bench.workspace_transport import bounded_FK_jacobian,robot_plan,FK_FIT_M


class BoundAwareFK(unittest.TestCase):
    def test_derivatives_at_both_limits_and_a_fixed_joint(self):
        seen=[]
        def apply(q):
            self.assertTrue(np.all(q >= 0) and np.all(q <= 1))
            seen.append(q.copy());return q.copy()
        lo=np.array([0.,0.,.3]);hi=np.array([1.,1.,.3]);q=np.array([1.,0.,.3])
        J=bounded_FK_jacobian(apply,q,lo,hi)
        np.testing.assert_allclose(J,np.diag([1.,1.,0.]),atol=1e-12)
        np.testing.assert_array_equal(q,[1.,0.,.3])

    def test_planner_can_move_inward_from_upper_bound_and_restores_actual_pose(self):
        class Actor:
            params=SimpleNamespace(arm_init_params=[1.,.3,.2])
            arm_joint_pos=[1.,.3,.2]
            arm_joint_limits=([0.,0.,0.],[1.,1.,1.])
            _fix_joint_values=None
            def update(self):pass
            def ee_transform(self,index):return SimpleNamespace(translation=list(self.arm_joint_pos))
        a=Actor();events=[];w=SimpleNamespace(np=np,actor=lambda uid:a,event=lambda *args,**kw:events.append(kw))
        p=robot_plan(w,np.array([.5,.3,.2]))
        self.assertLessEqual(p['endpoint_error_m'],FK_FIT_M)
        np.testing.assert_array_equal(a.arm_joint_pos,[1.,.3,.2])
        self.assertEqual(events[-1]['upper_joint_limits'],[1.,1.,1.])

if __name__=='__main__':unittest.main()
