"""Only the new facing and diagnostic boundary; no old suite/native/model."""
import math
import unittest
from household_state_bench.exercise_face_source_v3 import source_face_step,audited_fit

class SourceFaceBoundary(unittest.TestCase):
    def test_recorded_source_heading_uses_short_wrapped_turn(self):
        row=source_face_step(2.049145010581382,[-5.900000095,.1802,-4.],[-6.225,.0377,-3.35])
        self.assertAlmostEqual(math.degrees(row['remaining_turn']),126.0276,places=3)
        self.assertEqual(row['applied_step'],.15);self.assertFalse(row['done'])
    def test_due_facing_and_nonfinite_anchors(self):
        self.assertTrue(source_face_step(0.,[0.,0.,0.],[1.,0.,0.])['done'])
        with self.assertRaises(ValueError):source_face_step(float('nan'),[0,0,0],[1,0,0])
    def test_rejected_numeric_audit_is_saved_before_original_error(self):
        seen=[]
        def original(target,strict=True):
            self.assertEqual(target,'same-target');self.assertFalse(strict)
            return dict(native_pose_verified=False,hand_errors_m=[.081,.002])
        with self.assertRaisesRegex(RuntimeError,'Next-station gesture target unreachable'):
            audited_fit(original,seen.append,'same-target')
        self.assertEqual(seen[0]['hand_errors_m'],[.081,.002])
    def test_accepted_audit_has_no_target_or_gate_repair(self):
        row=dict(native_pose_verified=True,hand_errors_m=[.064,.001]);seen=[]
        result=audited_fit(lambda target,strict:row,seen.append,'unchanged')
        self.assertIs(result,row);self.assertIs(seen[0],row)

if __name__=='__main__':unittest.main()
