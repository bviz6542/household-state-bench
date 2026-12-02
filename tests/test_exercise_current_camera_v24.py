"""Present hand anchors only; do not encode a chosen future work label."""
import unittest
from household_state_bench.exercise_reference_v2 import current_human_camera_target as target

class CurrentWorkCamera(unittest.TestCase):
    def test_face_hand_is_capped_but_floor_reach_is_unchanged(self):
        self.assertEqual(target([-5,.18,-2],[-4.9,1.4,-2.1]),[-4.9,1.03,-2.1])
        self.assertEqual(target([-5,.18,-2],[-4.9,.2,-2.1]),[-4.9,.2,-2.1])
        with self.assertRaises(ValueError):target([0,float('nan'),0],[0,1,0])

if __name__=='__main__':unittest.main()
