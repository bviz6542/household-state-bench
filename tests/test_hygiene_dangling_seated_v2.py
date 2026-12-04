"""Measured-length high-bed target policy; CPU fixtures are not native fits."""
import math
import unittest

import numpy as np

from household_state_bench.native_family_pose import dangling_leg_targets,set_seated_pose
from household_state_bench.hygiene_v2_motions import (
    BED_EDGE_SEATED,UnsupportedMotion,bed_motion_contract,validate_seated_body,
)
import test_hygiene_bed_edge_seated_v1 as fixture
body_audit,contract=fixture.body_audit,fixture.contract


class DanglingBedTargetContracts(unittest.TestCase):
    def test_measured_lengths_give_bent_knee_without_forcing_high_bed_feet_to_floor(self):
        hip=np.asarray([-3.48,.83507,4.975]);forward=np.asarray([-1.,0.,0.]);upper,lower=.365,.367
        knee,ankle=dangling_leg_targets(hip,upper,lower,forward)
        self.assertAlmostEqual(float(np.linalg.norm(knee-hip)),upper)
        self.assertAlmostEqual(float(np.linalg.norm(ankle-knee)),lower)
        angle=math.degrees(math.acos(float(np.dot(hip-knee,ankle-knee)/(upper*lower))))
        self.assertAlmostEqual(angle,90.);self.assertEqual(knee[1],hip[1])
        floor=.177588552236557;self.assertGreater(ankle[1]-.06,floor)
        a=body_audit();a['floor_y']=floor;a['pelvis_world']=hip.tolist()
        a['legs']=[dict(side=s,knee_angle_degrees=angle,knee_forward_of_hip_m=upper,
            hip_world=hip.tolist(),knee_world=knee.tolist()) for s in ('left','right')]
        a['foot_visual_world_bounds']=[dict(min_world=[ankle[0],ankle[1]-.06,ankle[2]])]
        c=contract();c['bed_sit_world']=[hip[0],hip[1]-.10,hip[2]]
        self.assertTrue(validate_seated_body(a,c)['native_seated_body_verified'])

    def test_recorded_straight_leg_failures_remain_failures_and_family_default_is_floor(self):
        a=body_audit();a['legs'][0].update(knee_angle_degrees=146.552,
            hip_world=[1.,.83507,.9],knee_world=[1.256,.83507-.260,.9])
        with self.assertRaises(UnsupportedMotion):validate_seated_body(a,contract())
        self.assertEqual(set_seated_pose.__kwdefaults__['foot_support'],'floor')
        d,c,r,e,restored,calls,saved=fixture.BedEdgeSeatedContracts()._fit(body_audit(),legacy=True)
        self.assertNotIn('foot_support',calls[0][1]);self.assertIsInstance(e,UnsupportedMotion)

    def test_same_declared_edge_faces_outward_only_for_explicit_seated_profile(self):
        g=dict(native_id=9,handle='fixed_bed',mattress_support_world_m=[-2.74,.73507,4.975],
            mattress_usable_world_bounds=dict(min=[-3.6,.73507,4.05],max=[-1.88,.73507,5.9]),
            head_direction_world=[0,0,1])
        entry=[-4.2,.177588552236557,4.35]
        old=bed_motion_contract(g,entry);new=bed_motion_contract(g,entry,bed_rest_profile=BED_EDGE_SEATED)
        self.assertEqual(old['bed_sit_world'],new['bed_sit_world'])
        self.assertEqual(old['bed_min_world'],new['bed_min_world']);self.assertEqual(old['bed_max_world'],new['bed_max_world'])
        seat=np.asarray(new['bed_sit_world']);outward=np.asarray(new['bed_sit_facing_target_world'])-seat
        inward=np.asarray(old['bed_sit_facing_target_world'])-seat
        np.testing.assert_array_equal(outward,-inward)
        self.assertGreater(float(np.dot(outward,np.asarray(entry)-seat)),0.)
        self.assertEqual(new['seated_foot_support'],'dangling');self.assertNotIn('seated_foot_support',old)
        with self.assertRaises(ValueError):bed_motion_contract(g,entry,bed_rest_profile='unknown')

    def test_single_opt_in_native_fit_uses_dangling_and_invalid_measured_targets_reject(self):
        d,c,r,e,restored,calls,saved=fixture.BedEdgeSeatedContracts()._fit(body_audit())
        self.assertIsNone(e);self.assertEqual(len(calls),1);self.assertEqual(len(restored),1)
        self.assertEqual(calls[0][1]['foot_support'],'dangling');self.assertFalse(calls[0][1]['fit_hands'])
        self.assertEqual([x['kind'] for x in r],['sit_on_bed']);self.assertEqual(d.work_acks,[])
        for upper,lower,forward in ((0,.3,[1,0,0]),(.3,-1,[1,0,0]),(.3,.3,[0,0,0]),(.3,.3,[1,.1,0])):
            with self.subTest(upper=upper,lower=lower,forward=forward):
                with self.assertRaises(ValueError):dangling_leg_targets([0,.8,0],upper,lower,forward)


if __name__=='__main__':unittest.main()
