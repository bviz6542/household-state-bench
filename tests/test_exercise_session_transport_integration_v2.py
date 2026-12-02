"""New V5 transport adapter wiring only, under explicit CPU pose doubles."""
from copy import deepcopy
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from household_state_bench.exercise_session_runtime_v2 import ExerciseSessionRuntimeV2
import household_state_bench.exercise_session_transport_pose_v2 as helper
import household_state_bench.exercise_session_motion_v5 as v5


class TransportAdapter(unittest.TestCase):
    def runtime(self):
        runtime=ExerciseSessionRuntimeV2.__new__(ExerciseSessionRuntimeV2)
        actor=SimpleNamespace(sim_obj=SimpleNamespace(joint_positions=[0.,0.,0.,1.]))
        runtime.w=SimpleNamespace(np=np,tick=10,sim=SimpleNamespace(get_world_time=lambda:1.),actor=lambda uid:actor)
        runtime.transport_rows=[];runtime.rows=[]
        runtime._hands=lambda:np.asarray([[0.,1.,-.3],[0.,1.,.3]])
        runtime._write_row=lambda name,row:runtime.rows.append((name,deepcopy(row)))
        return runtime

    def job(self,phase='recover_source'):
        calls=[]
        def fit(hands,**kwargs):
            calls.append((hands,kwargs))
            return dict(native_pose_verified=True,actual_gate_double=True)
        pose=SimpleNamespace(anatomy={'explicit_fixture':True},initial_hands=np.zeros((2,3)),
            work_forward=np.asarray([1.,0.,0.]),fit_targets=fit)
        return dict(key='barbell',source='deadlift_station',target='barbell_storage',phase=phase,pose=pose),calls

    def test_adapter_uses_exact_phase_zone_and_only_one_easing_without_hand_repair(self):
        runtime=self.runtime();job,calls=self.job();hands=np.asarray([[0.,1.,-.3],[0.,1.,.3]])
        elbows=np.asarray([[.2,1.,-.3],[.2,1.,.3]]);seen=[]
        def proposal(anatomy,initial,forward,supplied,**kwargs):
            seen.append((supplied,kwargs))
            profile=helper.transport_profile(kwargs['key'],kwargs['zone']);amount=kwargs['fraction']
            return dict(original_hands=supplied,profile=profile,pelvis_drop_m=profile['pelvis_drop_m']*amount,
                torso_pitch_radians=profile['torso_pitch_radians']*amount,elbow_targets=elbows,
                diagnostic=[dict(native_FK_geometry_contact_or_success_verified=False)],body=dict(pelvis=np.zeros(3)))
        with patch.object(helper,'transport_pose_targets',proposal):
            runtime._fit_transport(job,hands,.25)
        u=.25*.25*(3.-2.*.25)
        self.assertIs(seen[0][0],hands);self.assertEqual(seen[0][1]['zone'],'deadlift_station')
        self.assertEqual(seen[0][1]['fraction'],u);self.assertIs(calls[0][0],hands)
        self.assertAlmostEqual(calls[0][1]['pelvis_drop'],.35*u)
        self.assertAlmostEqual(calls[0][1]['torso_pitch'],math.radians(40)*u)
        self.assertIs(calls[0][1]['elbow_targets'],elbows)
        self.assertTrue(job['last_fit']['native_pose_verified'])
        self.assertTrue(runtime.rows[0][1]['proposal_is_not_native_success'])

    def test_failed_proposal_is_saved_before_any_native_fit_call(self):
        runtime=self.runtime();job,calls=self.job('bar_lower_human')
        with patch.object(helper,'transport_pose_targets',side_effect=ValueError('explicit unreachable original hand')):
            with self.assertRaises(ValueError):runtime._fit_transport(job,np.zeros((2,3)),.5)
        self.assertEqual(calls,[]);self.assertNotIn('last_fit',job)
        self.assertEqual(runtime.rows[0][0],'session_human_transport_proposals.jsonl')
        self.assertFalse(runtime.rows[0][1]['native_fit_requested'])
        self.assertEqual(runtime.rows[0][1]['current_profile_zone'],'barbell_storage')

    def test_invalid_fraction_is_rejected_without_clamping_or_helper_call(self):
        runtime=self.runtime();job,calls=self.job()
        with patch.object(helper,'transport_pose_targets')as proposal:
            for value in (-.01,1.01,float('nan')):
                with self.subTest(value=value),self.assertRaises(RuntimeError):
                    runtime._fit_transport(job,np.zeros((2,3)),value)
            proposal.assert_not_called()
        self.assertEqual(calls,[])

    def test_staged_item_stances_are_used_both_ways_without_relocating_declared_sources(self):
        runtime=self.runtime()
        runtime.w.session_candidate=dict(human_pickup_stances={
            'hand_towel':dict(position=[-4.65,.18,-.6]),'water_bottle':dict(position=[-4.65,.18,-.3])})
        runtime.w.layout=dict(human_approaches=dict(recovery_station=[-4.65,.18,-.9],clean_towel_home=[-5.78,.18,-.89]),
            robot_approaches=dict(recovery_station=[-3.4,.18,-.9]))
        before=deepcopy(runtime.w.session_candidate)
        self.assertEqual(runtime.transport_approach(1,'hand_towel','recovery_station'),[-4.65,.18,-.6])
        self.assertEqual(runtime.transport_approach(1,'water_bottle','recovery_station'),[-4.65,.18,-.3])
        self.assertEqual(runtime.transport_approach(1,'hand_towel','clean_towel_home'),[-5.78,.18,-.89])
        self.assertEqual(runtime.transport_approach(0,'hand_towel','recovery_station'),[-3.4,.18,-.9])
        self.assertEqual(runtime.w.session_candidate,before)

    def test_factory_constructs_new_v5_using_measured_work_floor_not_item_shelf(self):
        runtime=self.runtime();runtime.timeline=object();runtime.w.work_floor_heights={'DeadliftSet':.003}
        runtime.w.layout=dict(scene_transform_rows=np.eye(4).tolist())
        runtime.w.runtime=dict(humanoid_urdf='explicit_fake_urdf')
        pose=SimpleNamespace(native_metadata={})
        with patch.object(v5,'NativeSessionRetargetV5',return_value=pose)as constructor:
            result=runtime.session_pose('DeadliftSet')
        self.assertIs(result,pose);self.assertEqual(constructor.call_args.args[3],.003)
        self.assertEqual(pose.native_metadata['session_floor_scope'],'DECLARED_WORK_STANCE_MEASURED_FLOOR')


if __name__=='__main__':unittest.main()
