"""New requested-vs-native clock boundaries; no SDK/native construction."""
import unittest
from household_state_bench.exercise_world_v2 import measured_native_interval
from household_state_bench.exercise_reference_v2 import due_deadlift_source_index


class NativeClockV3(unittest.TestCase):
    def test_measured_point096_is_not_mislabeled_as_requested_point1(self):
        row=measured_native_interval(1.,1.096,.1)
        self.assertAlmostEqual(row['native_elapsed_seconds'],.096)
        self.assertFalse(row['requested_is_native_elapsed'])
        for after in (1.,.9,float('nan')):
            with self.assertRaises(RuntimeError):measured_native_interval(1.,after,.1)

    def test_full_source_sequence_uses_native_time_and_keeps_hold_intervals(self):
        previous=None;applied=[];holds=0;finish=None
        for tick in range(200):
            elapsed=tick*.096
            index=due_deadlift_source_index(elapsed,previous)
            if index is None:holds+=1;continue
            applied.append(index);previous=index
            if index==504:finish=elapsed;break
        self.assertEqual(applied,list(range(0,505,3)))
        self.assertEqual(len(applied),169)
        self.assertGreater(holds,0)
        self.assertGreaterEqual(finish,16.8)
        self.assertLess(finish,16.8+.096+1e-8)
        with self.assertRaises(RuntimeError):due_deadlift_source_index(.3,0)


if __name__=='__main__':unittest.main()
