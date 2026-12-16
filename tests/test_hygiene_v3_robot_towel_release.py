import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from household_state_bench.hygiene_v3_robot_towel_release import PROFILE,place_towel_bottom_center
from household_state_bench.hygiene_v2_native_driver import validate_driver_plan

class TowelReleaseRegression(unittest.TestCase):
    def driver(self,release_fails=False):
        actor=SimpleNamespace(arm_joint_pos=np.zeros(2));obj=SimpleNamespace(object_id=384)
        clock=[0.];events=[];releases=[];commands=[]
        w=SimpleNamespace(np=np,plan={'robot_towel_release_profile':PROFILE},tick=10,sim=SimpleNamespace(get_world_time=lambda:clock[0]),
            actor=lambda uid:actor,items={'face_towel':obj},grasp=lambda uid:SimpleNamespace(is_grasped=True,snap_idx=384),
            region_target=lambda *x:np.asarray([1.,.235,2.]),world_bounds=lambda obj:(np.asarray([.9,.235,1.9]),np.asarray([1.1,.5,2.1])),write=lambda *x:None)
        def command(q):actor.arm_joint_pos=np.asarray(q).copy();commands.append(actor.arm_joint_pos.copy())
        def release(*args):
            releases.append(args)
            if release_fails:raise RuntimeError('Actual released support failed')
        d=SimpleNamespace(w=w,flow=SimpleNamespace(hands={'robot':'face_towel'}),sync_held=lambda:None,
            robot_arm_limits=lambda start:(np.full(2,-2.),np.full(2,2.)),command_robot_arm=command,actions={},
            release=release,event=lambda *a,**k:events.append((a,k)))
        def fit(start,low,high,command,measure,goal,**kw):
            self.assertEqual(kw['tolerance'],.005);self.assertEqual(kw['iterations'],70)
            self.assertEqual(np.asarray(goal).shape,(3,));self.assertEqual(measure().shape,(3,))
            command(np.ones(2));return {'success':True,'maximum_point_error_m':0.}
        return d,fit,clock,commands,releases,events
    def test_no_completion_before_native_reach_and_release(self):
        d,fit,clock,commands,releases,events=self.driver()
        with patch('household_state_bench.hygiene_robot_ik.bounded_fk_fit',fit):
            task=place_towel_bottom_center(d,'face_towel','used_towel_receiver')
            for _ in range(8):next(task);self.assertEqual(releases,[]);self.assertEqual(events,[])
            next(task)
        self.assertEqual(len(releases),1);self.assertEqual(events[0][0],('native_transport_ack',))
        self.assertFalse(events[0][1]['post_release_pose_correction'])
        self.assertTrue(np.array_equal(commands[-1],np.ones(2)))
    def test_failed_original_support_guard_never_gets_transport_credit(self):
        d,fit,clock,commands,releases,events=self.driver(release_fails=True)
        with patch('household_state_bench.hygiene_robot_ik.bounded_fk_fit',fit):
            with self.assertRaisesRegex(RuntimeError,'support failed'):list(place_towel_bottom_center(d,'face_towel','used_towel_receiver'))
        self.assertEqual(events,[])
    def test_paused_fit_must_not_advance_world_time(self):
        d,fit,clock,*_=self.driver()
        def bad(*args,**kwargs):r=fit(*args,**kwargs);clock[0]=.1;return r
        with patch('household_state_bench.hygiene_robot_ik.bounded_fk_fit',bad):
            with self.assertRaisesRegex(RuntimeError,'advanced native time'):list(place_towel_bottom_center(d,'face_towel','used_towel_receiver'))
    def test_profile_cannot_silently_apply_to_another_object(self):
        d,*_=self.driver()
        with self.assertRaises(ValueError):list(place_towel_bottom_center(d,'shampoo','used_towel_receiver'))
    def test_unknown_profile_rejected_before_native_loading(self):
        with self.assertRaisesRegex(ValueError,'robot towel release profile'):validate_driver_plan({'robot_towel_release_profile':'typo'})
