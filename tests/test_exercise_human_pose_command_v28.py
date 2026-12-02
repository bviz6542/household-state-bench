"""A full human-held pose command cannot carry prior body scale forward."""
import unittest
import numpy as np
from household_state_bench.exercise_reference_v2 import human_held_pose_command

class HumanHeldCommand(unittest.TestCase):
    def test_command_is_rigid_and_retains_the_hand_anchor(self):
        q=[0.,.707107,0.,.707106];saved=q[:];hand=[-4.8,1.4,-2.1];grip=[.01,.02,.03]
        m=np.asarray(human_held_pose_command(q,hand,grip))
        self.assertEqual(q,saved)
        self.assertTrue(np.allclose(m[:3,:3].T@m[:3,:3],np.eye(3),atol=1e-12,rtol=0))
        self.assertAlmostEqual(np.linalg.det(m[:3,:3]),1.,places=12)
        self.assertTrue(np.allclose(m[:3,:3]@grip+m[:3,3],hand,atol=1e-12,rtol=0))
        with self.assertRaises(ValueError):human_held_pose_command([0,0,0,0],hand,grip)

if __name__=='__main__':unittest.main()
