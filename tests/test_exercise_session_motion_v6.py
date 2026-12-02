"""Deadlift elbow geometry and original command preservation, no native FK."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from household_state_bench.exercise_motion import Timeline
from household_state_bench.exercise_session_motion_v5 import NativeSessionRetargetV5
from household_state_bench.exercise_session_motion_v6 import NativeSessionRetargetV6,deadlift_elbow_targets

ROOT=Path(__file__).resolve().parents[1]


def fixture():
    data=json.loads((ROOT/'docs/evidence/exercise_session_motion_v6/saved_motion04_anatomy_fixture.json').read_text(encoding='utf-8'))
    target=object.__new__(NativeSessionRetargetV6)
    target.np=np;target.anatomy={k:np.asarray(v)for k,v in data['initial_native_links'].items()}
    target.anatomy['pelvis']=(target.anatomy['left_hip']+target.anatomy['right_hip'])/2
    target.initial={k:v for k,v in target.anatomy.items()if k!='pelvis'}
    target.pelvis0=target.anatomy['pelvis'];target.initial_hands=np.asarray(data['initial_hands'])
    target.work_forward=np.asarray(data['fixed_work_forward']);target.scene=np.asarray(data['scene_transform_rows'])
    target.timeline=Timeline.load(ROOT/'assets/payloads/home_exercise_v1/motions/barbell_deadlift_positions.npz')
    target.source0={key:target.timeline.positions[0,target.timeline.names.index(key)]for key in target.timeline.names}
    target.source_pelvis0=target.source0['pelvis']
    return target


class EndpointElbows(unittest.TestCase):
    def test_exact_two_link_and_soft_extension_keep_original_hand_bytes(self):
        pose=fixture();body=NativeSessionRetargetV5._targets(pose,pose.timeline.sample(0))
        hands=body['hands'];before=hands.tobytes()
        elbows,rows=deadlift_elbow_targets(pose.anatomy,pose.initial_hands,body,hands,body['source_elbow_targets'],pose.work_forward)
        self.assertEqual(hands.tobytes(),before)
        for row in rows:
            self.assertEqual(row['mode'],'EXACT_TWO_LINK_SOURCE_BEND_PLANE_POSTURE_HINT')
            self.assertLess(row['target_upper_bone_error_m'],1e-12)
            self.assertLess(row['target_forearm_to_original_hand_error_m'],1e-12)
        stretched=NativeSessionRetargetV6._targets(pose,pose.timeline.sample(66))
        self.assertTrue(any('SOFT' in r['mode']for r in stretched['_v6_elbow_target_diagnostics']))
        self.assertTrue(all(r['nominal_maximum_reach_miss_m']<=.12 for r in stretched['_v6_elbow_target_diagnostics']))

    def test_v6_only_replaces_elbow_targets_and_keeps_all_v5_body_and_hand_values(self):
        pose=fixture();sample=pose.timeline.sample(54)
        body=NativeSessionRetargetV5._targets(pose,sample)
        arrays={k:v.copy()for k,v in body.items()if isinstance(v,np.ndarray)}
        original_hands=body['hands']
        with patch.object(NativeSessionRetargetV5,'_targets',return_value=body):
            result=NativeSessionRetargetV6._targets(pose,sample)
        self.assertIs(result['hands'],original_hands)
        for key,value in arrays.items():
            if key!='source_elbow_targets':np.testing.assert_array_equal(result[key],value)
        self.assertFalse(np.array_equal(result['source_elbow_targets'],arrays['source_elbow_targets']))

    def test_straight_limit_is_continuous_and_far_or_folded_commands_reject(self):
        pose=fixture();body=NativeSessionRetargetV5._targets(pose,pose.timeline.sample(0))
        from household_state_bench.exercise_session_motion_v5 import relative_chest_anatomy_targets
        shoulder,_=relative_chest_anatomy_targets(pose.anatomy,body,pose.work_forward)
        hands=body['hands'].copy();hints=body['source_elbow_targets'].copy()
        for i,side in enumerate(('left','right')):
            upper=np.linalg.norm(pose.anatomy[side+'_elbow']-pose.anatomy[side+'_shoulder'])
            lower=np.linalg.norm(pose.anatomy[side+'_wrist']-pose.anatomy[side+'_elbow'])+np.linalg.norm(pose.initial_hands[i]-pose.anatomy[side+'_wrist'])
            hands[i]=shoulder[side+'_shoulder']+[upper+lower-1e-7,0.,0.]
        near,_=deadlift_elbow_targets(pose.anatomy,pose.initial_hands,body,hands,hints,pose.work_forward)
        hands[:,0]+=2e-7
        straight,_=deadlift_elbow_targets(pose.anatomy,pose.initial_hands,body,hands,hints,pose.work_forward)
        self.assertLess(float(np.max(np.linalg.norm(straight-near,axis=1))),.001)
        hands[:,0]+=1.
        with self.assertRaisesRegex(ValueError,r'unchanged shoulder\+hand error envelope'):
            deadlift_elbow_targets(pose.anatomy,pose.initial_hands,body,hands,hints,pose.work_forward)
        hands[0]=shoulder['left_shoulder']+[.001,0.,0.]
        with self.assertRaisesRegex(ValueError,'UNSUPPORTED_NEAR_FOLDED_DEADLIFT_TARGET'):
            deadlift_elbow_targets(pose.anatomy,pose.initial_hands,body,hands,hints,pose.work_forward)

    def test_all_169_original_samples_remain_finite_continuous_without_bend_side_flips(self):
        pose=fixture();elbows=[];planes=[]
        from household_state_bench.exercise_session_motion_v5 import relative_chest_anatomy_targets
        for index in range(0,505,3):
            old=NativeSessionRetargetV5._targets(pose,pose.timeline.sample(index))
            sample=NativeSessionRetargetV6._targets(pose,pose.timeline.sample(index))
            np.testing.assert_array_equal(old['hands'],sample['hands'])
            elbows.append(sample['source_elbow_targets'])
            shoulder,_=relative_chest_anatomy_targets(pose.anatomy,sample,pose.work_forward)
            local_planes=[]
            for side_i,side in enumerate(('left','right')):
                start=shoulder[side+'_shoulder'];line=sample['hands'][side_i]-start;line/=np.linalg.norm(line)
                v=sample['source_elbow_targets'][side_i]-start;v-=line*np.dot(v,line)
                local_planes.append(v)
            planes.append(local_planes)
        elbows=np.asarray(elbows);planes=np.asarray(planes)
        self.assertTrue(np.isfinite(elbows).all());self.assertEqual(len(elbows),169)
        # A source bend plane is only meaningful off the straight-arm line.
        for prior,current in zip(planes,planes[1:]):
            for a,b in zip(prior,current):
                if min(np.linalg.norm(a),np.linalg.norm(b))>.005:self.assertGreater(np.dot(a,b),0.)
        # Detect a one-tick opposite-side elbow pop, not a fixed FK quality gate.
        self.assertLess(float(np.max(np.linalg.norm(np.diff(elbows,axis=0),axis=2))),.15)


if __name__=='__main__':unittest.main()
