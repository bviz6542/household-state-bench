"""New seated-rest goal CPU contracts; no SDK, Env or VLM."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from household_state_bench.hygiene_v2_motions import (
    BED_EDGE_SEATED, UnsupportedMotion, fit_native_bed_waypoints,
    validate_bed_samples, validate_seated_body,
)


def contract():
    return dict(bed_rest_profile=BED_EDGE_SEATED,bed_sit_world=[1.,.5,1.],
        bed_sit_facing_target_world=[1.45,.5,1.],bed_sit_hand_targets_world=[[1,.525,.9],[1,.525,1.1]],
        bed_min_world=[0,.5,0],bed_max_world=[2,.5,2],bed_support_native_ids=[9],
        maximum_support_ray_gap_m=.40)


def body_audit():
    return dict(legs=[dict(side=s,knee_angle_degrees=90.,knee_forward_of_hip_m=.3,
        hip_world=[1.,.6,z],knee_world=[1.3,.6,z]) for s,z in [('left',.9),('right',1.1)]],
        floor_y=0.,foot_visual_world_bounds=[dict(min_world=[1.,.01,z],max_world=[1.2,.1,z+.05]) for z in (.9,1.1)],
        pelvis_world=[1.,.6,1.],packing_work_pose_fit=False,hand_target_errors_m=[.4,.5],
        hand_fitting_requested=False)


def sample(tick):
    return dict(bed_rest_profile=BED_EDGE_SEATED,tick=tick,native_time_seconds=tick*.1,
        same_native_state=True,hands_empty=True,seated_pose_audit=body_audit(),
        markers=dict(pelvis=[1.,.6,1.],head=[1.,1.4,1.],left_heel=[-1.,.1,1.],right_heel=[-1.,.1,1.2]),
        bed_ray_hits=dict(pelvis=dict(object_id=9,distance_m=.12)))


class BedEdgeSeatedContracts(unittest.TestCase):
    def test_seated_rest_accepts_free_hands_and_feet_on_floor_not_lying(self):
        rows=[sample(i) for i in (10,11,12)]
        out=validate_bed_samples(rows,contract())
        self.assertTrue(out['native_seated_pose_verified'])
        self.assertFalse(out['native_lying_pose_verified'])
        self.assertFalse(out['physiological_sleep_validated'])
        self.assertAlmostEqual(out['measured_rest_seconds'],.2)

    def test_standing_wrong_edge_bad_feet_wrong_support_or_held_hands_fail(self):
        for kind in ('standing','pelvis_not_edge','foot_penetration','missing_foot','wrong_support','held'):
            with self.subTest(kind=kind):
                rows=[sample(i) for i in (10,11,12)]
                for r in rows:
                    a=r['seated_pose_audit']
                    if kind=='standing':a['legs'][0]['knee_angle_degrees']=180.
                    elif kind=='pelvis_not_edge':a['pelvis_world'][0]+=.2
                    elif kind=='foot_penetration':a['foot_visual_world_bounds'][0]['min_world'][1]=-.1
                    elif kind=='missing_foot':a['foot_visual_world_bounds']=[]
                    elif kind=='wrong_support':r['bed_ray_hits']['pelvis']['object_id']=8
                    else:r['hands_empty']=False
                with self.assertRaises(UnsupportedMotion):validate_bed_samples(rows,contract())

    def test_measured_rest_time_and_explicit_profile_are_required(self):
        rows=[sample(i) for i in (10,11,12)]
        rows[1]['native_time_seconds']=rows[0]['native_time_seconds']
        with self.assertRaises(UnsupportedMotion):validate_bed_samples(rows,contract())
        rows=[sample(i) for i in (10,11,12)];rows[0]['bed_rest_profile']='legacy_lying_bed_v1'
        with self.assertRaises(UnsupportedMotion):validate_bed_samples(rows,contract())

    def _fit(self,audit,*,legacy=False,write_error=False):
        restored=[];calls=[];saved=[];human=NS(base_pos=np.asarray([0.,0.,0.]))
        identity=np.eye(4)
        class Original:
            def __init__(self,w):self.joints=[0.,0.,0.,1.];self.offset=identity;self.base=identity
            def restore(self):restored.append(True)
        seat=NS(human=human,joints=[0.,0.,0.,1.],offset=identity,base=identity,audit=lambda:deepcopy(audit))
        def set_seat(*args,**kw):calls.append((args,kw));return seat
        def write(name,row):
            saved.append((name,deepcopy(row)))
            if write_error:raise OSError('diagnostic write failed')
        w=NS(actor=lambda uid:human,np=np,sim=NS(get_world_time=lambda:17.5),env=object(),
            floor_at=lambda p:0.,runtime={'humanoid_urdf':'pinned_native.urdf'},write=write,tick=27)
        d=NS(w=w,sync_held=lambda:None,work_acks=[])
        c=contract()
        if legacy:c.pop('bed_rest_profile')
        with patch('household_state_bench.hygiene_gestures.GesturePose',Original),patch('household_state_bench.native_family_pose.set_seated_pose',set_seat):
            try:result=fit_native_bed_waypoints(d,c);error=None
            except BaseException as e:result=None;error=e
        return d,c,result,error,restored,calls,saved

    def test_one_actual_seated_snapshot_skips_hand_IK_and_recline_without_work_ACK(self):
        d,c,result,error,restored,calls,saved=self._fit(body_audit())
        self.assertIsNone(error);self.assertEqual(len(calls),1);self.assertEqual(len(restored),1)
        self.assertEqual([r['kind'] for r in result],['sit_on_bed'])
        self.assertIs(d.bed_seated_pose.human,d.w.actor(1));self.assertEqual(d.work_acks,[])
        self.assertFalse(calls[0][1]['fit_hands']);self.assertIsNone(calls[0][1]['hand_targets'])
        self.assertEqual(calls[0][1]['leg_iterations'],70);self.assertEqual(calls[0][1]['hand_tolerance'],.025)
        self.assertFalse(saved[0][1]['endpoint_audit']['packing_work_pose_fit'])
        self.assertFalse(saved[0][1]['workflow_committed_here']);self.assertTrue(saved[0][1]['not_model_input'])

    def test_failed_body_or_audit_write_preserves_restore_and_no_fake_success(self):
        bad=body_audit();bad['legs'][0]['knee_angle_degrees']=180.
        d,c,result,error,restored,calls,saved=self._fit(bad)
        self.assertIsInstance(error,UnsupportedMotion);self.assertIsNone(result)
        self.assertEqual(len(restored),1);self.assertEqual(len(calls),1);self.assertEqual(d.work_acks,[])
        self.assertEqual(saved[0][1]['endpoint_audit'],bad);self.assertFalse(hasattr(d,'bed_seated_pose'))
        d,c,result,error,restored,calls,saved=self._fit(body_audit(),write_error=True)
        self.assertIsInstance(error,OSError);self.assertIsNone(result);self.assertEqual(len(restored),1)
        self.assertFalse(hasattr(d,'bed_seated_pose'));self.assertEqual(d.work_acks,[])

    def test_absent_profile_keeps_legacy_packing_gate_and_declared_hands(self):
        d,c,result,error,restored,calls,saved=self._fit(body_audit(),legacy=True)
        self.assertIsInstance(error,UnsupportedMotion)
        self.assertIn('Single declared bed-edge sitting candidate',str(error))
        self.assertNotIn('fit_hands',calls[0][1])
        self.assertEqual(calls[0][1]['hand_targets'],c['bed_sit_hand_targets_world'])
        self.assertEqual(saved,[]);self.assertEqual(len(restored),1)


if __name__=='__main__':unittest.main()
