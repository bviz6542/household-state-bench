import unittest
import numpy as np
from household_state_bench.exercise_motion import empty_hand_targets,rest_to_grip_targets

class EmptyHands(unittest.TestCase):
    def test_rest_offset_fades_exactly_at_grip_without_shifting_shaft(self):
        scene=np.eye(4);scene[:3,3]=[2,0,3]
        native=np.array([[2,1,3],[3,1,3]])
        rest=np.array([[0,.8,0],[1,.8,0]]);grip=np.array([[.1,.2,0],[1.1,.2,0]])
        np.testing.assert_allclose(rest_to_grip_targets(native,rest,rest,grip,scene),native)
        np.testing.assert_allclose(rest_to_grip_targets(native,rest,grip,grip,scene),grip+[2,0,3])
    def test_empty_hands_restore_native_rest_and_rotate_source_delta_only(self):
        native=[[2,3,4],[-2,3,4]];source=[[0,0,0],[1,0,0]]
        r=[[0,-1,0],[1,0,0],[0,0,1]]
        np.testing.assert_allclose(empty_hand_targets(native,source,source,r),native)
        current=[[1,0,0],[1,2,0]]
        np.testing.assert_allclose(empty_hand_targets(native,source,current,r),[[2,4,4],[-4,3,4]])
    def test_scaling_and_nan_not_valid_retargeting(self):
        for r in (np.eye(3)*2,np.eye(3)*np.nan):
            with self.assertRaises(ValueError):empty_hand_targets([[0,0,0]]*2,[[0,0,0]]*2,[[0,0,0]]*2,r)
if __name__=='__main__':unittest.main()


class PoseResidualNormalization(unittest.TestCase):
    def test_same_fraction_of_each_declared_scale_has_equal_objective_weight(self):
        from household_state_bench.exercise_motion import pose_objective_weights
        w=pose_objective_weights(.065,.045)
        for f in (.1,.5,1.):
            self.assertAlmostEqual(w['hands']*.065*f,w['feet']*.045*f)
            self.assertAlmostEqual(w['hands']*.065*f,w['body']*.18*f)
        for value in (0.,-1.,float('nan'),float('inf')):
            with self.assertRaises(ValueError):pose_objective_weights(value,.045)
