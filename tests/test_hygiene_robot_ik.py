import unittest
import numpy as np
from household_state_bench.hygiene_robot_ik import bounded_fk_fit,BoundedFKError


class BoundedNativeFit(unittest.TestCase):
    def test_continuous_joint_sentinel_is_not_used_as_a_huge_seed_angle(self):
        q=np.asarray([1.]);commands=[]
        def command(value):q[:]=value;commands.append(value.copy())
        with self.assertRaises(BoundedFKError) as caught:
            bounded_fk_fit(q.copy(),[-1e6],[1e6],command,lambda:[0.,0.,0.],[1.,0.,0.],iterations=2)
        r=caught.exception.report
        self.assertEqual(r['lower_limits'],[-1e6]);self.assertEqual(r['upper_limits'],[1e6])
        self.assertTrue(all(abs(x['seed'][0]-1)<=np.pi for x in r['trials']))
        self.assertEqual(q[0],1.)

    def test_singular_current_start_uses_declared_alternate_without_goal_edit(self):
        q=np.zeros(2);commands=[];low=np.asarray([0.,-1.]);high=np.asarray([2*np.pi,1.])
        def command(value):
            self.assertTrue(np.all(np.asarray(value)>=low) and np.all(np.asarray(value)<=high))
            q[:]=value;commands.append(value.copy())
        def measure():return np.asarray([np.sin(q[0]),q[1],0.])
        result=bounded_fk_fit(q.copy(),low,high,command,measure,[-.5,.5,0],tolerance=.001)
        self.assertTrue(result['success']);self.assertLessEqual(result['maximum_point_error_m'],.001)
        self.assertEqual(result['target'],[-.5,.5,0.]);self.assertGreater(result['selected_start'],0);self.assertGreater(len(commands),1)

    def test_unreachable_target_restores_actual_arm_and_attachment_callback(self):
        start=np.asarray([.2]);q=start.copy();samples=[]
        def command(value):q[:]=value
        def measure():samples.append(q.copy());return np.asarray([q[0],0,0])
        with self.assertRaises(BoundedFKError) as caught:
            bounded_fk_fit(start,[-1],[1],command,measure,[4,0,0],iterations=10)
        self.assertFalse(caught.exception.report['success']);self.assertTrue(np.array_equal(q,start));self.assertTrue(np.array_equal(samples[-1],start))

    def test_invalid_actual_start_is_rejected_before_any_command(self):
        calls=[]
        with self.assertRaises(ValueError):bounded_fk_fit([2],[-1],[1],calls.append,lambda:[0,0,0],[0,0,0])
        self.assertEqual(calls,[])
