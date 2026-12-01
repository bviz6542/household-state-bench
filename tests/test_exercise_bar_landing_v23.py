"""Contact is allowed only at a declared final vertical landing, never carry."""
import unittest
from household_state_bench.exercise_reference_v2 import vertical_landing_contact as allowed

class BarLanding(unittest.TestCase):
    def test_final_vertical_touch_only(self):
        self.assertTrue(allowed([0,.005,0],[0,.0002,0],.0002,True))
        self.assertFalse(allowed([0,.005,0],[0,.0002,0],.0002,False))
        self.assertFalse(allowed([0,.001,0],[0,-.004,0],.0002,True))
        self.assertFalse(allowed([0,.005,0],[.02,.0002,0],.0002,True))
        self.assertFalse(allowed([0,.0002,0],[0,.005,0],.0002,True))
        self.assertFalse(allowed([0,.005,0],[0,float('nan'),0],.0002,True))

if __name__=='__main__':unittest.main()
