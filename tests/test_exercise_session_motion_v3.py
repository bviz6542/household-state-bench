"""Full anatomical-offset command mapping; synthetic CPU geometry only."""
import math
import unittest

import numpy as np

from household_state_bench.exercise_session_motion_v2 import transverse_frame_targets
from household_state_bench.exercise_session_motion_v3 import full_native_transverse_targets


def asymmetric_anatomy():
    return dict(pelvis=np.array([0.,.9,0.]),spine3=np.array([0.,1.1,0.]),
                neck=np.array([0.,1.3,0.]),head=np.array([0.,1.45,0.]),
                left_collar=np.array([-.018,1.21,-.055]),right_collar=np.array([-.012,1.205,.062]),
                left_shoulder=np.array([-.05,1.22,-.16]),right_shoulder=np.array([-.04,1.20,.145]))


class FullNativeOffsetMapping(unittest.TestCase):
    def test_neutral_command_reproduces_every_asymmetric_native_offset(self):
        a=asymmetric_anatomy();body={k:a[k]for k in ('pelvis','spine3','neck','head')}
        new,_=full_native_transverse_targets(a,body,[1.,0.,0.])
        old,_=transverse_frame_targets(a,body,[1.,0.,0.])
        for name in new:np.testing.assert_allclose(new[name],a[name],atol=1e-14)
        self.assertGreater(np.linalg.norm(old['right_shoulder']-a['right_shoulder']),.04)
        # Retain the individual vertical/fore-aft differences, not just mean span.
        np.testing.assert_allclose(new['right_shoulder']-new['left_shoulder'],a['right_shoulder']-a['left_shoulder'])

    def test_forward_bend_carries_full_fore_aft_component_as_one_rigid_anatomy(self):
        a=asymmetric_anatomy();angle=math.radians(37.);c,s=math.cos(angle),math.sin(angle)
        rot=np.asarray([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
        shift=np.asarray([2.,-.2,-4.]);body={k:rot@a[k]+shift for k in ('pelvis','spine3','neck','head')}
        new,_=full_native_transverse_targets(a,body,[1.,0.,0.])
        for name,value in new.items():
            np.testing.assert_allclose(value,rot@a[name]+shift,atol=1e-13)
            self.assertAlmostEqual(np.linalg.norm(value-body['spine3']),np.linalg.norm(a[name]-a['spine3']))

    def test_scene_yaw_translation_equivariance_and_degenerate_frame_rejection(self):
        a=asymmetric_anatomy();body=dict(a,head=a['head']+np.asarray([.15,-.03,0.]))
        reference,_=full_native_transverse_targets(a,body,[1.,0.,0.])
        rot=np.asarray([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]);shift=np.asarray([-3.,.4,8.])
        moved={k:rot@v+shift for k,v in a.items()};target={k:rot@v+shift for k,v in body.items()}
        transformed,_=full_native_transverse_targets(moved,target,rot@[1.,0.,0.])
        for name in reference:np.testing.assert_allclose(transformed[name],rot@reference[name]+shift,atol=1e-13)
        bad=dict(body,head=body['pelvis'].copy())
        with self.assertRaises(ValueError):full_native_transverse_targets(a,bad,[1.,0.,0.])


if __name__=='__main__':unittest.main()
