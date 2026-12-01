"""R24's actual near-one native fraction must admit its final landing tick."""
import unittest
from household_state_bench.exercise_reference_v2 import native_phase_fraction

class NativePhaseClock(unittest.TestCase):
    def test_exact_due_interval_and_real_earlier_interval_are_distinct(self):
        self.assertEqual(native_phase_fraction(.79999999999999,.8),1.)
        self.assertEqual(native_phase_fraction(.8,.8),1.)
        self.assertLess(native_phase_fraction(.79999,.8),1.)
        self.assertEqual(native_phase_fraction(-1e-12,.8),0.)
        with self.assertRaises(ValueError):native_phase_fraction(float('nan'),.8)

if __name__=='__main__':unittest.main()
