import math
import unittest
import numpy as np
from household_state_bench.workspace_facing_v9 import logical_heading, yaw_control
from household_state_bench.workspace_transitions import require_remaining


class FacingControl(unittest.TestCase):
    def state(self):
        x=.09;z=-.07;y=1.3
        Rx=np.array([[1,0,0],[0,math.cos(x),-math.sin(x)],[0,math.sin(x),math.cos(x)]])
        Rz=np.array([[math.cos(z),-math.sin(z),0],[math.sin(z),math.cos(z),0],[0,0,1]])
        B=np.eye(4);B[:3,:3]=[[math.cos(y),0,math.sin(y)],[0,1,0],[-math.sin(y),0,math.cos(y)]]
        B[:3,3]=[1,.2,3];O=np.eye(4);O[:3,:3]=Rx@Rz;O[:3,3]=[.02,.1,-.03]
        return dict(F=(B@O).tolist(),B=B.tolist(),O=O.tolist(),C=np.eye(4).tolist(),
                    q=[0,0,0,1],groups=[dict(offset=0,count=4)],offset_rot=math.pi/2)

    def test_world_y_changes_heading_without_erasing_tilt_or_base_anchor(self):
        s=self.state();n=yaw_control(s,.06);n['offset_rot']=s['offset_rot']
        self.assertAlmostEqual(logical_heading(n)-logical_heading(s),.06,places=10)
        np.testing.assert_allclose(np.asarray(n['F'])[1,:3],np.asarray(s['F'])[1,:3],atol=1e-12)
        np.testing.assert_array_equal(np.asarray(n['B'])[:3,3],np.asarray(s['B'])[:3,3])
        np.testing.assert_allclose(n['O'],s['O'],atol=1e-12)
        with self.assertRaises(ValueError):yaw_control(s,.061)

    def test_explicit_budget_and_legacy_default(self):
        with self.assertRaises(TimeoutError):require_remaining(181.,0.)
        self.assertEqual(require_remaining(181.,0.,deadline=300.)['remaining_seconds'],119.)
        with self.assertRaises(TimeoutError):require_remaining(301.,0.,deadline=300.)
        with self.assertRaises(ValueError):require_remaining(1.,0.,deadline=0.)

if __name__=='__main__':unittest.main()
