"""Meaningful CPU motion/axis contracts; no native quality claim."""
import math
import unittest

import numpy as np

from household_state_bench.exercise_session_motion_v2 import (
    centreline_yaw_blindness_counterexample, sample_authored_work,
    shoulder_twist_audit, transverse_frame_targets, work_frame, head_target_frame, head_facing_audit,
)


def anatomy():
    return {
        'pelvis': [0., .9, 0.], 'spine3': [0., 1.2, 0.],
        'neck': [0., 1.35, 0.], 'head': [0., 1.5, 0.],
        'left_collar': [0.,1.22,-.06], 'right_collar': [0.,1.22,.06],
        'left_shoulder': [0.,1.25,-.16], 'right_shoulder': [0.,1.25,.16],
        'left_elbow': [0.,.98,-.18], 'right_elbow': [0.,.98,.18],
        'left_wrist': [0.,.76,-.20], 'right_wrist': [0.,.76,.20],
    }


REST = np.asarray([[.02,.71,-.20],[.02,.71,.20]])


class FixedTransverseFrame(unittest.TestCase):
    def test_old_centreline_gate_cannot_reject_ninety_degree_chest_twist(self):
        evidence = centreline_yaw_blindness_counterexample()
        self.assertEqual(evidence['centreline_cosines']['pelvis->head'], 1.)
        self.assertTrue(evidence['old_hip_to_head_45degree_gate_accepts'])
        self.assertAlmostEqual(evidence['transverse_twist_degrees'], 90.)
        self.assertFalse(evidence['new_transverse_gate_accepts'])

    def test_forward_bend_does_not_count_as_axial_twist_but_swapped_shoulders_do(self):
        a = anatomy()
        body = dict(a, pelvis=np.array([0.,.7,0.]),spine3=np.array([.18,.96,0.]),
                    neck=np.array([.27,1.09,0.]),head=np.array([.36,1.22,0.]))
        targets, frame = transverse_frame_targets(a,body,[1.,0.,0.])
        ok = shoulder_twist_audit(targets['left_shoulder'],targets['right_shoulder'],frame)
        self.assertTrue(ok['verified'])
        self.assertAlmostEqual(ok['absolute_shoulder_twist_degrees'],0.)
        bad=shoulder_twist_audit(targets['right_shoulder'],targets['left_shoulder'],frame)
        self.assertFalse(bad['verified'])
        self.assertAlmostEqual(bad['absolute_shoulder_twist_degrees'],180.)

    def test_fixed_frame_refuses_vertical_and_nonfinite_heading(self):
        for direction in ([0.,1.,0.],[math.nan,0.,1.],[0.,0.,0.]):
            with self.assertRaises(ValueError):work_frame(direction)


class AuthoredWorkMeaning(unittest.TestCase):
    def sample(self,work,t,**kw):
        return sample_authored_work(work,t,anatomy(),REST,**kw)

    def test_curl_has_three_visible_lifts_with_fixed_opposite_hand_and_use_lease(self):
        rows=[self.sample('ArmCurl',float(t))for t in np.linspace(0,12,241)]
        height=np.asarray([x['hands_world'][0,1]for x in rows])
        maxima=[i for i in range(1,len(height)-1)if height[i]>height[i-1]and height[i]>height[i+1]]
        self.assertEqual(len(maxima),3)
        self.assertGreater(float(height.max()-height.min()),.35)
        for row in rows:
            np.testing.assert_allclose(row['hands_world'][1],REST[1])
            self.assertTrue(row['use_lease_required'])
            self.assertTrue(row['must_hold'])
            self.assertFalse(row['completion_ACK'])
            self.assertFalse(row['release_at_rep_bottom'])
        self.assertTrue(self.sample('ArmCurl',4.)['rest_boundary_candidate'])
        self.assertTrue(rows[-1]['qualified_work_finished'])
        np.testing.assert_allclose(rows[0]['hands_world'],rows[-1]['hands_world'])

    def test_squat_lowers_body_and_same_two_hand_handle_without_releasing_between_reps(self):
        top=self.sample('GobletSquat',0.);bottom=self.sample('GobletSquat',2.)
        self.assertAlmostEqual(top['pelvis_drop'],0.)
        self.assertAlmostEqual(bottom['pelvis_drop'],.24)
        self.assertLess(bottom['hands_world'][:,1].mean(),top['hands_world'][:,1].mean()-.20)
        for t in (0.,2.,4.,6.,8.,10.,12.):
            row=self.sample('GobletSquat',t)
            self.assertAlmostEqual(np.linalg.norm(row['hands_world'][1]-row['hands_world'][0]),.104)
            self.assertTrue(row['must_hold'])
            self.assertFalse(row['release_at_rep_bottom'])

    def test_yoga_three_distinct_poses_return_to_rest_without_asset_state_swap(self):
        a=self.sample('YogaSequence',0.);b=self.sample('YogaSequence',3.)
        c=self.sample('YogaSequence',8.);d=self.sample('YogaSequence',11.76)
        z=self.sample('YogaSequence',14.)
        np.testing.assert_allclose(a['hands_world'],REST)
        np.testing.assert_allclose(z['hands_world'],REST)
        self.assertGreater(b['hands_world'][:,1].min(),anatomy()['head'][1])
        self.assertGreater(c['pelvis_drop'],.15)
        self.assertGreater(d['torso_pitch'],math.radians(20.))
        self.assertEqual(z['required_equipment'],'yoga_mat')
        self.assertFalse(z['must_hold'])
        self.assertTrue(z['use_lease_required'])
        self.assertNotIn('swap_asset',z)

    def test_drink_preserves_actual_open_bottle_grip_to_mouth_geometry(self):
        for t in (0.,1.,2.,3.,4.):
            row=self.sample('DrinkWater',t)
            mouth=np.asarray(anatomy()['head'])+[.105,-.085,0.]
            np.testing.assert_allclose(row['hands_world'][0]+row['tool_axis_world']*.14,mouth)
            self.assertAlmostEqual(np.linalg.norm(row['tool_axis_world']),1.)
        start=self.sample('DrinkWater',0.);mid=self.sample('DrinkWater',2.);end=self.sample('DrinkWater',4.)
        np.testing.assert_allclose(start['tool_axis_world'],[0.,1.,0.])
        np.testing.assert_allclose(end['tool_axis_world'],start['tool_axis_world'],atol=1e-12)
        self.assertAlmostEqual(math.degrees(math.acos(mid['tool_axis_world'][1])),55.)

    def test_all_motion_paths_are_continuous_under_yaw_and_translation(self):
        translation=np.asarray([3.,.2,-7.]);rotation=np.asarray([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
        transformed={k:rotation@np.asarray(v)+translation for k,v in anatomy().items()}
        for work in ('ArmCurl','GobletSquat','YogaSequence','TowelWipe','DrinkWater','Rest'):
            for t in (0.,.4,1.2,2.7):
                base=self.sample(work,t)
                turn=sample_authored_work(work,t,transformed,REST@rotation.T+translation,forward=rotation@[1.,0.,0.])
                np.testing.assert_allclose(turn['hands_world'],base['hands_world']@rotation.T+translation,atol=1e-12)
                np.testing.assert_allclose(turn['tool_axis_world'],rotation@base['tool_axis_world'],atol=1e-12)
            duration=self.sample(work,0.)['duration']
            samples=[self.sample(work,float(t))for t in np.linspace(0,duration,501)]
            steps=[np.linalg.norm(b['hands_world']-a['hands_world'])for a,b in zip(samples,samples[1:])]
            self.assertLess(max(steps),.04,work)

    def test_invalid_time_and_deadlift_resampling_are_not_accepted(self):
        for t in (-.1,math.nan,math.inf):
            with self.assertRaises(ValueError):self.sample('ArmCurl',t)
        with self.assertRaises(ValueError):self.sample('DeadliftSet',1.)
        with self.assertRaises(ValueError):self.sample('unknown',1.)


class HeadFacingContract(unittest.TestCase):
    def test_head_yaw_is_rejected_even_with_unchanged_head_position(self):
        frame=head_target_frame({'neck':[0.,1.3,0.],'head':[0.,1.5,0.]},[1.,0.,0.])
        original=head_facing_audit([1.,0.,0.],[0.,0.,1.],frame)
        turned=head_facing_audit([0.,0.,-1.],[1.,0.,0.],frame)
        self.assertTrue(original['verified']);self.assertFalse(turned['verified'])
        self.assertAlmostEqual(turned['forward_error_degrees'],90.)
        self.assertFalse(turned['measured_pose_corrected'])
        self.assertFalse(turned['mouth_landmark_measured'])

    def test_head_pitch_uses_own_neck_axis_and_keeps_raw_readback(self):
        frame=head_target_frame({'neck':[0.,1.3,0.],'head':[.1,1.5,0.]},[1.,0.,0.])
        raw_forward=frame['forward']*1.000004
        report=head_facing_audit(raw_forward,frame['right'],frame)
        self.assertTrue(report['verified'])
        np.testing.assert_array_equal(report['actual_forward_vector'],raw_forward)
        drink=sample_authored_work('DrinkWater',2.,anatomy(),REST)
        self.assertIn('NOT_MEASURED_MOUTH',drink['mouth_target_basis'])


if __name__=='__main__':unittest.main()
