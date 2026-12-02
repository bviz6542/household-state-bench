"""Rest-relative body/marker commands, without native forward execution."""
import math
import unittest

import numpy as np

from household_state_bench.exercise_session_motion_v2 import head_facing_audit, head_target_frame
from household_state_bench.exercise_session_motion_v4 import (
    source_relative_body_targets, relative_chest_anatomy_targets,
    relative_head_marker_frame, relative_direction_rotation, work_body_targets,
)


def native_anatomy():
    return {k:np.asarray(v,dtype=float)for k,v in dict(
        pelvis=[0.,.78,0.],spine3=[.04,1.10,.006],neck=[.033,1.28,.018],head=[.069,1.43,.031],
        left_hip=[0.,.783,-.065],right_hip=[-.002,.777,.065],
        left_knee=[-.05,.42,-.095],right_knee=[-.012,.415,.076],
        left_ankle=[-.12,.06,-.088],right_ankle=[-.09,.065,.045],
        left_collar=[.043,1.21,-.037],right_collar=[.030,1.205,.059],
        left_shoulder=[.011,1.22,-.127],right_shoulder=[-.008,1.20,.152]).items()}


def source_rest():
    return {k:np.asarray(v,dtype=float)for k,v in dict(
        pelvis=[0.,1.,0.],chest=[0.,1.4,0.],neck=[0.,1.65,0.],head=[0.,1.85,0.],
        left_hip=[0.,1.,-.1],right_hip=[0.,1.,.1],
        left_knee=[0.,.6,-.1],right_knee=[0.,.6,.1]).items()}


class RelativeBodyCommand(unittest.TestCase):
    def test_source_rest_reproduces_full_native_neutral_not_just_lengths(self):
        a,s=native_anatomy(),source_rest()
        targets=source_relative_body_targets(a,s,s,a['pelvis'],np.eye(3))
        for name,value in targets.items():np.testing.assert_allclose(value,a[name],atol=1e-14)
        collars,frame=relative_chest_anatomy_targets(a,targets,[1.,0.,0.])
        for name,value in collars.items():np.testing.assert_allclose(value,a[name],atol=1e-14)
        np.testing.assert_allclose(frame['forward'],[1.,0.,0.],atol=1e-14)

    def test_relative_source_bend_retains_native_offsets_and_scene_equivariance(self):
        a,s=native_anatomy(),source_rest();angle=math.radians(31.)
        rotation=np.asarray([[math.cos(angle),math.sin(angle),0.],[-math.sin(angle),math.cos(angle),0.],[0.,0.,1.]])
        current={k:rotation@(v-s['pelvis'])+s['pelvis'] for k,v in s.items()}
        target=source_relative_body_targets(a,s,current,a['pelvis'],np.eye(3))
        previous='pelvis'
        for name in ('spine3','neck','head'):
            np.testing.assert_allclose(target[name]-target[previous],rotation@(a[name]-a[previous]),atol=1e-13)
            previous=name
        yaw=np.asarray([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]);shift=np.asarray([2.,.3,-4.])
        moved={k:yaw@v+shift for k,v in a.items()}
        other=source_relative_body_targets(moved,s,current,yaw@a['pelvis']+shift,yaw)
        for name in target:np.testing.assert_allclose(other[name],yaw@target[name]+shift,atol=1e-13)
        with self.assertRaises(ValueError):relative_direction_rotation([0.,1.,0.],[0.,-1.,0.])

    def test_neutral_head_marker_does_not_inject_initial_anatomical_lean(self):
        a=native_anatomy();new=relative_head_marker_frame(a,a,[1.,0.,0.]);old=head_target_frame(a,[1.,0.,0.])
        np.testing.assert_allclose(new['forward'],[1.,0.,0.],atol=1e-14)
        new_readback=head_facing_audit([1.,0.,0.],[0.,0.,1.],new)
        old_readback=head_facing_audit([1.,0.,0.],[0.,0.,1.],old)
        self.assertTrue(new_readback['verified']);self.assertFalse(old_readback['verified'])
        self.assertGreater(old_readback['forward_error_degrees'],12.)

    def test_generic_work_neutral_and_tiny_drop_are_continuous_and_keep_head_length(self):
        a=native_anatomy();neutral=work_body_targets(a,[1.,0.,0.]);tiny=work_body_targets(a,[1.,0.,0.],pelvis_drop=1e-8)
        for name,value in neutral.items():np.testing.assert_allclose(value,a[name],atol=1e-13)
        for name in ('left_knee','right_knee'):self.assertLess(np.linalg.norm(tiny[name]-neutral[name]),1e-6)
        bent=work_body_targets(a,[1.,0.,0.],pelvis_drop=.20,torso_pitch=math.radians(20.),head_offset=[.08,-.2,0.])
        self.assertAlmostEqual(np.linalg.norm(bent['head']-bent['neck']),np.linalg.norm(a['head']-a['neck']))


if __name__=='__main__':unittest.main()
