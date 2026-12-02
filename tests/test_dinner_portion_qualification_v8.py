"""The setup observation is not credited toward twelve seconds of portion work."""
from copy import deepcopy
import unittest
from household_state_bench.dinner_portion_motion_v8 import qualify_native_probe


def observations():
    rows=[dict(native_time_seconds=i*.1,portion_motion_valid=i>1,stage='dip',cycle_index=0,
        geometry_and_grasp_valid=True,dip_geometric=True,right_hand_delta_m=0. if i<2 else .005,
        motion_sample_dt_seconds=0. if i==0 else .1)for i in range(122)]
    return rows


class PortionQualificationTests(unittest.TestCase):
    def test_one_initial_rest_earns_zero_then_twelve_actual_seconds(self):
        result=qualify_native_probe(observations())
        self.assertEqual(result['uncredited_initial_rest_samples'],1)
        self.assertEqual(result['initial_rest_credited_seconds'],0)
        self.assertAlmostEqual(result['qualified_native_seconds'],12.)

    def test_an_extra_valid_observation_is_not_required_work(self):
        rows=observations();rows[1]['portion_motion_valid']=True
        self.assertEqual(qualify_native_probe(rows)['uncredited_initial_rest_samples'],0)

    def test_later_or_second_invalid_sample_is_never_excluded(self):
        for index in(2,60,121):
            rows=observations();rows[index]['portion_motion_valid']=False
            with self.subTest(index=index),self.assertRaises(ValueError):qualify_native_probe(rows)

    def test_initial_exclusion_requires_real_geometry_valid_immersed_rest(self):
        for field,value in(('geometry_and_grasp_valid',False),('dip_geometric',False),
                            ('right_hand_delta_m',.01),('stage','pour'),('cycle_index',1)):
            rows=observations();rows[1][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):qualify_native_probe(rows)

    def test_short_credit_interval_or_nonmonotone_clock_fails(self):
        for change in('short','reverse'):
            rows=observations()
            rows[-1]['native_time_seconds']-=.004 if change=='short'else .2
            with self.subTest(change=change),self.assertRaises(ValueError):qualify_native_probe(rows)


if __name__=='__main__':unittest.main()
