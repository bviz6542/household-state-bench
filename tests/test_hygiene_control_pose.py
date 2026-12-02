import unittest
from types import SimpleNamespace as NS
import numpy as np
from household_state_bench.hygiene_control_pose import rigid_control,spherical_control


class AuthoredControls(unittest.TestCase):
    def test_proper_control_preserves_translation_and_no_input_edit(self):
        q=np.array([.1,.2,.3,.9]);q/=np.linalg.norm(q)
        from household_state_bench.workspace_transitions import rotation_matrix
        a=np.eye(4);a[:3,:3]=rotation_matrix(q*(1+1e-7));a[:3,3]=[1,2,3]
        before=a.copy();out=rigid_control(a)
        np.testing.assert_array_equal(a,before)
        np.testing.assert_array_equal(out[:3,3],before[:3,3])
        np.testing.assert_allclose(out[:3,:3].T@out[:3,:3],np.eye(3),atol=1e-14)

    def test_measured_nonrigid_h9_not_accepted_as_control(self):
        a=np.eye(4);a[0,0]=1.00002
        with self.assertRaises(ValueError):rigid_control(a)
        a[0,0]=float('nan')
        with self.assertRaises(ValueError):rigid_control(a)

    def test_only_spherical_authored_joints_normalized(self):
        sim=NS(get_link_ids=lambda:[0,1],get_link_num_joint_pos=lambda k:4 if k==0 else 1,
               get_link_joint_pos_offset=lambda k:0 if k==0 else 4)
        actor=NS(sim_obj=sim);raw=[0,0,0,1+1e-7,.2]
        self.assertEqual(spherical_control(actor,raw),[0,0,0,1,.2])
        self.assertEqual(raw[3],1+1e-7)
        with self.assertRaises(ValueError):spherical_control(actor,[0,0,0,2,.2])


if __name__=='__main__':unittest.main()
