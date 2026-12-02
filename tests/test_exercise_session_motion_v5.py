"""Parent-pivot geometry boundaries; no native solver or renderer imports."""
import ast
import inspect
import math
import textwrap
import unittest

import numpy as np

from household_state_bench.exercise_session_motion_v4 import source_relative_body_targets as old_targets
from household_state_bench.exercise_session_motion_v5 import (
    NativeSessionRetargetV5,native_parent_torso_targets,source_relative_body_targets,work_body_targets,
    source_relative_elbow_targets,
)


def anatomy():
    return {k:np.asarray(v,dtype=float)for k,v in dict(
        pelvis=[0.,.78,0.],spine1=[.002,.96,.004],spine2=[.025,1.07,.006],spine3=[.035,1.12,.012],
        neck=[.029,1.30,.028],head=[.065,1.45,.04],left_hip=[0.,.783,-.065],right_hip=[-.002,.777,.065],
        left_knee=[-.05,.42,-.095],right_knee=[-.012,.415,.076],left_ankle=[-.12,.06,-.088],right_ankle=[-.09,.065,.045]).items()}


def source():
    return {k:np.asarray(v,dtype=float)for k,v in dict(pelvis=[0.,1.,0.],chest=[0.,1.4,0.],neck=[0.,1.65,0.],head=[0.,1.85,0.],
        left_hip=[0.,1.,-.1],right_hip=[0.,1.,.1],left_knee=[0.,.6,-.1],right_knee=[0.,.6,.1]).items()}


class ParentAwareMotion(unittest.TestCase):
    def test_source_elbow_posture_retains_native_upper_bone_without_moving_hand_target(self):
        a,s=anatomy(),source()
        for side,sign in (('left',-1.),('right',1.)):
            a[side+'_shoulder']=np.asarray([.01,1.24,sign*.13])
            a[side+'_elbow']=a[side+'_shoulder']+np.asarray([.03,-.26,sign*.02])
            a[side+'_collar']=np.asarray([.03,1.22,sign*.05])
            s[side+'_shoulder']=np.asarray([0.,1.5,sign*.15])
            s[side+'_elbow']=s[side+'_shoulder']+np.asarray([0.,-.3,sign*.01])
        body=source_relative_body_targets(a,s,s,a['pelvis'],np.eye(3))
        elbow=source_relative_elbow_targets(a,s,s,body,np.eye(3),[1.,0.,0.])
        for i,side in enumerate(('left','right')):np.testing.assert_allclose(elbow[i],a[side+'_elbow'],atol=1e-13)
        current={k:v.copy()for k,v in s.items()}
        current['left_elbow']=current['left_shoulder']+np.asarray([.3,0.,-.01])
        changed=source_relative_elbow_targets(a,s,current,body,np.eye(3),[1.,0.,0.])
        self.assertAlmostEqual(np.linalg.norm(changed[0]-a['left_shoulder']),np.linalg.norm(a['left_elbow']-a['left_shoulder']))
        np.testing.assert_array_equal(current['head'],s['head'])

    def test_deep_source_bend_keeps_fixed_spine1_and_each_actual_native_edge(self):
        a,s=anatomy(),source();theta=math.radians(60.)
        rotation=np.asarray([[math.cos(theta),math.sin(theta),0.],[-math.sin(theta),math.cos(theta),0.],[0.,0.,1.]])
        current={k:s['pelvis']+rotation@(v-s['pelvis'])for k,v in s.items()}
        delta=np.asarray([-.12,-.20,0.]);new=source_relative_body_targets(a,s,current,a['pelvis']+delta,np.eye(3))
        np.testing.assert_allclose(new['spine1'],a['spine1']+delta,atol=1e-14)
        for lower,upper in (('spine1','spine2'),('spine2','spine3'),('spine3','neck'),('neck','head')):
            np.testing.assert_allclose(new[upper]-new[lower],rotation@(a[upper]-a[lower]),atol=1e-13)
        length=np.linalg.norm(a['spine2']-a['spine1'])+np.linalg.norm(a['spine3']-a['spine2'])
        old=old_targets(a,s,current,a['pelvis']+delta,np.eye(3))
        self.assertGreater(np.linalg.norm(old['spine3']-(a['spine1']+delta)),length+.05)
        self.assertLessEqual(np.linalg.norm(new['spine3']-new['spine1']),length+1e-13)
        neutral=source_relative_body_targets(a,s,s,a['pelvis'],np.eye(3))
        for key,value in neutral.items():np.testing.assert_allclose(value,a[key],atol=1e-13)

    def test_generic_work_uses_the_same_parent_pivot_and_is_rigid_yaw_equivariant(self):
        a=anatomy();target=work_body_targets(a,[1.,0.,0.],pelvis_drop=.24,torso_pitch=math.radians(30.))
        np.testing.assert_allclose(target['spine1'],a['spine1']-[0.,.24,0.],atol=1e-13)
        for lower,upper in (('spine1','spine2'),('spine2','spine3'),('spine3','neck'),('neck','head')):
            self.assertAlmostEqual(np.linalg.norm(target[upper]-target[lower]),np.linalg.norm(a[upper]-a[lower]))
        yaw=np.asarray([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]);shift=np.asarray([3.,.2,-5.])
        moved={k:yaw@v+shift for k,v in a.items()};other=work_body_targets(moved,yaw@np.asarray([1.,0.,0.]),pelvis_drop=.24,torso_pitch=math.radians(30.))
        for key in target:np.testing.assert_allclose(other[key],yaw@target[key]+shift,atol=1e-13)
        with self.assertRaises(ValueError):native_parent_torso_targets(a,a['pelvis'],np.diag([2.,1.,1.]),np.eye(3),np.eye(3))

    def test_new_fitter_delegates_all_numerical_fit_and_checks_to_unchanged_v4(self):
        text=inspect.getsource(NativeSessionRetargetV5._fit_target_bundle)
        tree=ast.parse(textwrap.dedent(text))
        calls=[n.func for n in ast.walk(tree)if isinstance(n,ast.Call)]
        self.assertFalse(any(isinstance(x,ast.Name)and x.id=='_solve_fk'for x in calls))
        self.assertIn('super()._fit_target_bundle',text)
        self.assertIn("not row['native_pose_verified']",text)
        self.assertNotIn('hand_tolerance=',text)


if __name__=='__main__':unittest.main()
