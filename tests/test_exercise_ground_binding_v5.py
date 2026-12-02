import unittest
import numpy as np
from household_state_bench.exercise_ground_binding_v5 import translated_local_offset

class GroundBindingBoundary(unittest.TestCase):
    def test_conjugated_translation_preserves_original_offset_rotation(self):
        a=.91;b=.27
        g=np.eye(4);g[:3,:3]=[[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]
        g[:3,3]=[-5.9,.18,-4.]
        o=np.eye(4);o[:3,:3]=[[1,0,0],[0,np.cos(b),-np.sin(b)],[0,np.sin(b),np.cos(b)]]
        o[:3,3]=[.03,.11,-.04];d=np.array([0.,.24,0.]);t=np.eye(4);t[:3,3]=d
        fixed=translated_local_offset(g,o,d)
        np.testing.assert_array_equal(fixed[:3,:3],o[:3,:3])
        np.testing.assert_allclose(g@fixed,t@g@o,atol=1e-14)
        np.testing.assert_array_equal(g[:3,3],[-5.9,.18,-4.])

    def test_invalid_or_singular_binding_is_rejected(self):
        for g in (np.full((4,4),np.nan),np.zeros((4,4))):
            with self.assertRaises((ValueError,np.linalg.LinAlgError)):
                translated_local_offset(g,np.eye(4),[0.,.2,0.])

if __name__=='__main__':unittest.main()
