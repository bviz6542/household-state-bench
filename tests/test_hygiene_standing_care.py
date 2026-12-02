import unittest
import numpy as np
from household_state_bench.hygiene_standing_care import floor_anchored_offset


class FloorConvention(unittest.TestCase):
    def test_world_vertical_only_for_tilted_base_and_offset(self):
        from household_state_bench.workspace_transitions import rotation_matrix
        def frame(q,p):
            a=np.eye(4);q=np.asarray(q,dtype=float);q/=np.linalg.norm(q)
            a[:3,:3]=rotation_matrix(q);a[:3,3]=p;return a
        B=frame([.2,.4,.1,.9],[2,1,3]);C=frame([.3,.1,.2,.9],[0,0,0]);O=frame([.1,.2,.1,.9],[.1,.2,.3])
        before=B@np.linalg.inv(C)@O;new=floor_anchored_offset(B,C,O,-.052)
        after=B@np.linalg.inv(C)@new
        np.testing.assert_allclose(after[:3,:3],before[:3,:3],atol=1e-14)
        np.testing.assert_allclose(after[:3,3]-before[:3,3],[0,-.052,0],atol=1e-14)
        np.testing.assert_allclose(after@np.linalg.inv(new)@C,B,atol=1e-14)

    def test_nonfinite_or_large_body_control_rejected(self):
        for delta in [float('nan'),float('inf'),.121,-.121]:
            with self.assertRaises(ValueError):floor_anchored_offset(np.eye(4),np.eye(4),np.eye(4),delta)


if __name__=='__main__':unittest.main()
