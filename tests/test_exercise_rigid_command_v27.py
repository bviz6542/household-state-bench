"""A control rotation is proper; raw native observations stay unchanged."""
import copy
import unittest
import numpy as np
from household_state_bench.exercise_attachment_v2 import rigid_offset_command

class RigidOffsetCommand(unittest.TestCase):
    def test_recorded_native_roundoff_forms_only_a_small_rigid_command(self):
        raw=[[-.6842864406782989,-.1389142070198689,.7158554525697646,.0020734243413577103],
             [.7289862632771687,-.106013845480668,.6762649961904954,.0003474208712646032],
             [-.018052232162199155,.9846096911432309,.1738109223321663,.00024692193136388596],
             [0.,0.,0.,1.]]
        saved=copy.deepcopy(raw);command=np.asarray(rigid_offset_command(raw))
        self.assertEqual(raw,saved)
        self.assertTrue(np.allclose(command[:3,:3].T@command[:3,:3],np.eye(3),atol=1e-12,rtol=0))
        self.assertAlmostEqual(np.linalg.det(command[:3,:3]),1.,places=12)
        self.assertTrue(np.array_equal(command[:3,3],np.asarray(raw)[:3,3]))
        self.assertLessEqual(float(np.max(abs(command-np.asarray(raw)))),1e-5)
        bad=copy.deepcopy(raw);bad[0][0]*=1.001
        with self.assertRaises(ValueError):rigid_offset_command(bad)
        reflected=np.eye(4);reflected[0,0]=-1
        with self.assertRaises(ValueError):rigid_offset_command(reflected.tolist())

if __name__=='__main__':unittest.main()
