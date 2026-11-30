import hashlib
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from household_state_bench.exercise_motion import Timeline, SOURCE_SHA, playback_indices, rigid_inverse, transform_points, PREREQUISITE_FRAMES

REPO=Path(__file__).resolve().parents[1]
RESOURCE=REPO/'assets/payloads/home_exercise_v1/motions/barbell_deadlift_positions.npz'


class ExerciseMotionTests(unittest.TestCase):
    def test_exact_source_timeline_and_control_resampling(self):
        self.assertEqual(hashlib.sha256(RESOURCE.read_bytes()).hexdigest(),SOURCE_SHA)
        t=Timeline.load(RESOURCE)
        self.assertEqual(len(playback_indices()),169)
        self.assertEqual(playback_indices()[0],0);self.assertEqual(playback_indices()[-1],504)
        self.assertAlmostEqual(t.sample(504)['source_seconds'],16.8)
        self.assertEqual(PREREQUISITE_FRAMES,(0,78,132,186,432,504))
        self.assertEqual(set(t.reps),{0,1,2,3})
        self.assertTrue(all(t.held[i]for i,p in enumerate(t.phases)if p=='floor_hold'))

    def test_changed_source_bytes_are_never_accepted(self):
        changed=RESOURCE.read_bytes()+b'changed'
        with patch.object(Path,'read_bytes',return_value=changed):
            with self.assertRaises(ValueError):Timeline.load(RESOURCE)

    def test_no_scaled_bones_asset_or_reflected_frame(self):
        m=np.eye(4);m[0,0]=.8
        with self.assertRaises(ValueError):rigid_inverse(m)
        m=np.eye(4);m[0,0]=-1
        with self.assertRaises(ValueError):rigid_inverse(m)

    def test_body_mesh_frame_preserves_bilateral_anchor_distance(self):
        m=np.array([[0.,0.,1.,2.],[0.,1.,0.,.4],[-1.,0.,0.,-3.],[0.,0.,0.,1.]])
        points=np.array([[0.,.225,-.3],[0.,.225,.3]])
        actual=transform_points(m,points)
        self.assertAlmostEqual(float(np.linalg.norm(actual[0]-actual[1])),.6)
        self.assertTrue(np.allclose(transform_points(rigid_inverse(m),actual),points))


if __name__=='__main__':unittest.main()
