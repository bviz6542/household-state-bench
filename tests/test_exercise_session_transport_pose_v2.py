"""Human posture proposals do not count as native transport success."""
from copy import deepcopy
import math
import unittest

import numpy as np

from household_state_bench.exercise_session_motion_v5 import work_body_targets
from household_state_bench.exercise_session_transport_pose_v2 import (
    transport_profile,transport_zone_for_phase,transport_pose_targets,
)


def anatomy():
    return {k:np.asarray(v,dtype=float)for k,v in dict(pelvis=[0.,.78,0.],
        spine1=[.002,.96,.004],spine2=[.025,1.07,.006],spine3=[.035,1.12,.012],
        neck=[.029,1.30,.028],head=[.065,1.45,.04],
        left_hip=[0.,.783,-.065],right_hip=[-.002,.777,.065],
        left_knee=[-.05,.42,-.095],right_knee=[-.012,.415,.076],
        left_ankle=[-.12,.06,-.088],right_ankle=[-.09,.065,.045],
        left_collar=[.03,1.22,-.05],right_collar=[.03,1.22,.05],
        left_shoulder=[.01,1.24,-.13],right_shoulder=[.01,1.24,.13],
        left_elbow=[.04,.98,-.15],right_elbow=[.04,.98,.15],
        left_wrist=[.08,.69,-.16],right_wrist=[.08,.69,.16]).items()}


def initial_hands(a):return np.asarray([a['left_wrist']+[.02,-.01,0.],a['right_wrist']+[.02,-.01,0.]])


class TransportPosture(unittest.TestCase):
    def test_profile_and_phase_depend_on_actual_source_or_target_not_exercise_role(self):
        self.assertEqual(transport_zone_for_phase('recover_source','deadlift_station','barbell_storage'),'deadlift_station')
        self.assertEqual(transport_zone_for_phase('bar_lower_human','barbell_storage','deadlift_station'),'deadlift_station')
        self.assertEqual(transport_zone_for_phase('basket_align_above','recovery_station','used_towel_home'),'used_towel_home')
        self.assertEqual(transport_profile('barbell','deadlift_station')['pelvis_drop_m'],.35)
        self.assertEqual(transport_profile('barbell','barbell_storage')['pelvis_drop_m'],.24)
        self.assertEqual(transport_profile('dumbbell','deadlift_station')['pelvis_drop_m'],.24)
        with self.assertRaises(ValueError):transport_zone_for_phase('carry','source','target')

    def test_exact_and_extension_hints_preserve_original_numpy_hand_bytes_and_identity(self):
        a=anatomy();rest=initial_hands(a)
        hands=np.asarray([a['left_shoulder']+[.20,-.25,-.03],a['right_shoulder']+[.20,-.25,.03]],dtype=np.float32)
        before=hands.tobytes();result=transport_pose_targets(a,rest,[1.,0.,0.],hands,key='dumbbell',zone='dumbbell_storage',fraction=0.)
        self.assertIs(result['original_hands'],hands);self.assertEqual(before,hands.tobytes())
        self.assertTrue(all(x['nominal_exact_reach']for x in result['diagnostic']))
        for index,side in enumerate(('left','right')):
            upper=np.linalg.norm(a[side+'_elbow']-a[side+'_shoulder'])
            low=np.linalg.norm(a[side+'_wrist']-a[side+'_elbow'])+np.linalg.norm(rest[index]-a[side+'_wrist'])
            hands[index]=a[side+'_shoulder']+[upper+low+.04,0.,0.]
        before=hands.tobytes();extended=transport_pose_targets(a,rest,[1.,0.,0.],hands,key='barbell',zone='barbell_storage',fraction=0.)
        self.assertEqual(before,hands.tobytes());self.assertIs(extended['original_hands'],hands)
        self.assertFalse(extended['native_pose_verified'])
        for index,side in enumerate(('left','right')):
            self.assertEqual(extended['diagnostic'][index]['posture_hint'],'NATIVE_UPPER_BONE_FULL_EXTENSION_SOFT_HINT')
            upper=np.linalg.norm(a[side+'_elbow']-a[side+'_shoulder'])
            self.assertAlmostEqual(np.linalg.norm(extended['elbow_targets'][index]-a[side+'_shoulder']),upper)

    def test_outside_unchanged_error_envelope_rejects_without_modifying_list_commands(self):
        a=anatomy();rest=initial_hands(a);hands=(rest+[[2.,0.,0.],[0.,0.,0.]]).tolist();before=deepcopy(hands)
        with self.assertRaisesRegex(ValueError,r'unchanged shoulder\+hand error envelope'):
            transport_pose_targets(a,rest,[1.,0.,0.],hands,key='barbell',zone='deadlift_station',fraction=0.)
        self.assertEqual(before,hands)
        near=rest.copy();near[0]=a['left_shoulder']+[.001,0.,0.];before=near.tobytes()
        with self.assertRaisesRegex(ValueError,'UNSUPPORTED_NEAR_FOLDED_TRANSPORT_TARGET'):
            transport_pose_targets(a,rest,[1.,0.,0.],near,key='dumbbell',zone='curl_station',fraction=0.)
        self.assertEqual(before,near.tobytes())

    def test_fraction_is_already_eased_and_body_is_exact_v5_parent_profile(self):
        a=anatomy();rest=initial_hands(a)
        result=transport_pose_targets(a,rest,[1.,0.,0.],rest,key='dumbbell',zone='dumbbell_storage',fraction=.25)
        self.assertEqual(result['pelvis_drop_m'],.24*.25)
        self.assertEqual(result['torso_pitch_radians'],math.radians(30.)*.25)
        expected=work_body_targets(a,[1.,0.,0.],pelvis_drop=.24*.25,torso_pitch=math.radians(30.)*.25)
        for key,value in result['body'].items():np.testing.assert_array_equal(value,expected[key])
        for bad in (-.01,1.01,float('nan')):
            with self.assertRaises(ValueError):transport_pose_targets(a,rest,[1.,0.,0.],rest,key='dumbbell',zone='curl_station',fraction=bad)


if __name__=='__main__':unittest.main()
