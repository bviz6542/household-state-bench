"""New CPU candidate boundary only; no native reach/motion validation."""
import unittest
from household_state_bench.exercise_low_source_candidate_v4 import (
    existing_low_reach_body_offsets,candidate_source_fit,
)

class LowSourceCandidateBoundary(unittest.TestCase):
    def test_original_targets_and_original_strict_rejection_are_retained(self):
        targets=[[1.,.04,2.],[1.,.65,1.]];saved=[]
        def original(value,**kw):
            self.assertIs(value,targets)
            self.assertFalse(kw['strict'])
            self.assertLessEqual(kw['pelvis_drop'],.30)
            self.assertNotIn('hand_tolerance',kw)
            return dict(native_pose_verified=False,hand_errors_m=[.10,.004])
        with self.assertRaisesRegex(RuntimeError,'Next-station gesture target unreachable'):
            candidate_source_fit(original,saved.append,targets,fraction=.875,forward=[1,0,0])
        self.assertEqual(saved[0]['hand_errors_m'],[.10,.004])
        self.assertEqual(targets,[[1.,.04,2.],[1.,.65,1.]])
    def test_no_hidden_profile_scale_or_unbounded_fraction(self):
        self.assertEqual(existing_low_reach_body_offsets(0.,[1,0,0])['pelvis_drop'],0.)
        self.assertEqual(existing_low_reach_body_offsets(1.,[1,0,0])['head_offset'],[.12,-.30,0.])
        for fraction,forward in ((1.1,[1,0,0]),(.5,[2,0,0]),(float('nan'),[1,0,0])):
            with self.assertRaises(ValueError):existing_low_reach_body_offsets(fraction,forward)

if __name__=='__main__':unittest.main()
