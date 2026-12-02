import unittest
from household_state_bench.workspace_human_reach_v14 import interval_count

class HumanPathSizing(unittest.TestCase):
    def test_same_measurement_determines_one_bounded_path(self):
        self.assertEqual(interval_count(0),8)
        self.assertEqual(interval_count(.1),39)
        self.assertEqual(interval_count(1),384)
        for value in (1.001,-1,float('nan')):
            with self.assertRaises((RuntimeError,ValueError)):interval_count(value)

if __name__=='__main__':unittest.main()
