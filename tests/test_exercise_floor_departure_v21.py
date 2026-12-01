"""Measured source-floor matrix roundoff is distinct from collision travel."""
import unittest
from household_state_bench.exercise_reference_v2 import source_floor_departure_contact as allowed

class SourceFloorDeparture(unittest.TestCase):
    def test_recorded_r20_contact_is_roundoff_not_a_downward_lift(self):
        self.assertTrue(allowed(.00019993245950900018,.00017763300341589376,.000143,.00064098279455753951,.00020003318786621094))
        self.assertTrue(allowed(.0002,.002,.0018,.0001,.0002))

    def test_real_downward_or_large_sideways_motion_is_not_roundoff(self):
        self.assertFalse(allowed(.0002,-.0008,.001,.0001,.0002))
        self.assertFalse(allowed(.0002,.00018,.01,.0001,.0002))
        self.assertFalse(allowed(.1,.11,.01,.001,0.))
        self.assertFalse(allowed(.0002,.0003,.0002,.004,.0002))
        self.assertFalse(allowed(.0002,float('nan'),.0001,.0001,.0002))

if __name__=='__main__':unittest.main()
