"""New human-work boundaries with explicit mock measurements, no simulator."""
from copy import deepcopy
import math
import types
import unittest

import numpy as np

from household_state_bench.exercise_reference_v2 import human_held_pose_command
from household_state_bench.exercise_session_human_work_v2 import (
    HumanWorkMixin,json_ready,qualified_unit_metrics,tool_body_rotation,
)
from household_state_bench.exercise_session_workflow_v2 import ExerciseSessionWorkflowV2,ExerciseSessionError


def good_curl():
    rows=[]
    for index in range(41):
        time=index/10;wave=.5-.5*math.cos(2*math.pi*time/4)
        rows.append(dict(qualified_elapsed_seconds=time,
            audit=dict(native_pose_verified=True,feet_verified=True,transverse_pose_verified=True,head_facing=dict(verified=True)),
            actual_manager_snap_idx=7,actual_holder='human',actual_hands_world=[[.2,.70+.25*wave,-.15],[.2,.70,.15]],
            actual_pelvis_world=[0.,.9,0.],authored_sample=dict(phase='curl_raise'if time<2. or time==4. else'curl_lower')))
    return rows


class Harness(HumanWorkMixin):
    def require(self,value,message):
        if not value:raise RuntimeError(message)
    def _clock(self):return self.now
    def _hands(self):return np.asarray([[0.,.7,-.15],[0.,.7,.15]])
    def _fit_work_pose(self,*args,**kwargs):self.fit_calls+=1;return dict(native_pose_verified=True)
    def _write_row(self,*args):pass
    def event(self,*args,**kwargs):pass


class HumanWorkBoundaries(unittest.TestCase):
    def test_actual_flat_hand_path_rejected_despite_every_fk_flag_true(self):
        proper=good_curl();metrics=qualified_unit_metrics(proper,'ArmCurl',0.,4.,7)
        self.assertGreater(metrics['left_hand_path_length_m'],.49)
        flat=deepcopy(proper)
        for row in flat:row['actual_hands_world'][0]=[.2,.7,-.15]
        with self.assertRaisesRegex(ValueError,'complete raise/lower/return'):
            qualified_unit_metrics(flat,'ArmCurl',0.,4.,7)

    def test_missing_sample_and_wrong_current_native_id_are_rejected(self):
        gap=good_curl();del gap[10]
        with self.assertRaisesRegex(ValueError,'missing or reordered'):
            qualified_unit_metrics(gap,'ArmCurl',0.,4.,7)
        wrong=good_curl();wrong[18]['actual_manager_snap_idx']=8
        with self.assertRaisesRegex(ValueError,'exact actual native ownership'):
            qualified_unit_metrics(wrong,'ArmCurl',0.,4.,7)

    def test_nested_actual_elbow_arrays_serialize_without_flattening(self):
        import json
        sample=dict(elbows_world=[np.array([1.,2.,3.]),np.array([4.,5.,6.])],nested=(np.array([7.]),None))
        decoded=json.loads(json.dumps(json_ready(sample),allow_nan=False))
        self.assertEqual(decoded['elbows_world'],[[1.,2.,3.],[4.,5.,6.]])
        self.assertEqual(decoded['nested'],[[7.],None])

    def test_tool_rotation_uses_body_from_source_and_preserves_semantic_axes(self):
        frame=np.eye(4);angle=.6
        frame[:3,:3]=[[math.cos(angle),0,math.sin(angle)],[0,1,0],[-math.sin(angle),0,math.cos(angle)]]
        frame[:3,3]=[.1,-.2,.3];before=frame.copy()
        for key in ('dumbbell','kettlebell','water_bottle'):
            axis=np.array([-.5,math.sqrt(.75),0.])if key=='water_bottle'else np.array([0.,1.,0.])
            quat=tool_body_rotation(key,[1.,0.,0.],axis,frame)
            body=np.asarray(human_held_pose_command(quat,[0.,0.,0.],[0.,0.,0.]))
            source_world=body[:3,:3]@frame[:3,:3]
            if key in ('dumbbell','kettlebell'):np.testing.assert_allclose(source_world[:,0],[0.,0.,1.],atol=1e-7)
            expected=-np.array([0.,1.,0.])if key=='kettlebell'else axis
            np.testing.assert_allclose(source_world[:,1],expected,atol=1e-7)
        np.testing.assert_array_equal(frame,before)
        with self.assertRaises(ValueError):tool_body_rotation('dumbbell',[1.,0.,0.],[0.,1.,0.],np.diag([2.,1.,1.,1.]))

    def test_actual_unheld_pause_keeps_same_use_lease_and_does_not_finish_work(self):
        flow=ExerciseSessionWorkflowV2(initial_zones={'dumbbell':'curl_station'},native_ids={'dumbbell':7})
        evidence=dict(actor='human',object_id='dumbbell',native_id=7,same_native_id=True,supported=True,reachable=True,work_pose_verified=True)
        flow.begin_exercise('ArmCurl',evidence)
        flow.ack_grasp('human','dumbbell',dict(evidence,grasp_verified=True,hand_fit_verified=True))
        flow.ack_work_release('dumbbell',dict(evidence,zone='curl_station',released=True,hand_empty=True,at_declared_target=True),final=False)
        flow.advance_clock(10.);flow.pause_exercise('Test observed supported pause',dict(actor='human',work_pose_verified=True))
        runtime=Harness();runtime.now=10.5;runtime.flow=flow;runtime.fit_calls=0
        runtime.w=types.SimpleNamespace(np=np,grasp=lambda uid:types.SimpleNamespace(is_grasped=False),
            holder=lambda key:None,supported=lambda *args:dict(verified=True),step=lambda:(_ for _ in ()).throw(AssertionError('No internal simulator step')))
        runtime.human_job=dict(kind='session_work',work_kind='ArmCurl',key='dumbbell',phase='supported_pause',phase_started=10.,
            pose=types.SimpleNamespace(initial_hands=runtime._hands()))
        runtime.advance_human_work();self.assertEqual(runtime.human_job['phase'],'supported_pause')
        with self.assertRaises(ExerciseSessionError)as context:flow.claim_transport('robot','RETURN_ITEM','dumbbell')
        self.assertEqual(context.exception.code,'ACTIVE_USE_LEASE')
        runtime.now=12.;runtime.advance_human_work()
        self.assertEqual(runtime.human_job['phase'],'reach_grasp')
        self.assertTrue(runtime.human_job['resuming'])
        state=flow.private_audit();self.assertIsNotNone(state['objects']['dumbbell']['use_lease'])
        self.assertNotIn('ArmCurl',state['completed']);self.assertEqual(runtime.fit_calls,2)

    def test_release_without_current_support_or_membership_cannot_ack(self):
        for support,membership in ((False,True),(True,False)):
            runtime=Harness();runtime.now=1.;runtime.acks=[]
            runtime.w=types.SimpleNamespace(tick=1,items={'dumbbell':types.SimpleNamespace(object_id=7)},
                grasp=lambda uid:types.SimpleNamespace(is_grasped=False),holder=lambda key:None,
                supported=lambda *args:dict(verified=support))
            runtime.flow=types.SimpleNamespace(_position_membership=lambda *args:dict(at_declared_target=membership),
                ack_work_release=lambda *args,**kw:runtime.acks.append((args,kw)))
            runtime.release=lambda *args:None
            with self.assertRaisesRegex(RuntimeError,'support/8cm'):
                runtime._work_release_ack(dict(key='dumbbell',work_kind='ArmCurl'),True)
            self.assertEqual(runtime.acks,[])

    def test_between_exercise_rest_uses_current_stance_without_a_route(self):
        runtime=Harness();runtime.human_job=None
        actor=types.SimpleNamespace(base_pos=[-5.1,.18,-4.7],base_rot=.6)
        runtime.w=types.SimpleNamespace(actor=lambda uid:actor,layout=dict(human_workstations={'Rest':dict(position=[9.,9.,9.],yaw=0.)}))
        runtime.route=lambda *args:(_ for _ in ()).throw(AssertionError('Rest must not issue a route'))
        runtime.begin_human_work('Rest')
        self.assertEqual(runtime.human_job['route'],[])
        self.assertEqual(runtime.human_job['target'],dict(position=actor.base_pos,yaw=.6))


if __name__=='__main__':unittest.main()
