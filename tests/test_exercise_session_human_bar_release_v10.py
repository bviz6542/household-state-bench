"""Fixed bilateral release phases and captured1151 necessary reach, CPU only."""
import json,math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from household_state_bench.exercise_motion import quaternion_slerp_xyzw,transform_points
from household_state_bench.exercise_session_motion_v2 import work_frame
from household_state_bench.exercise_session_motion_v4 import relative_chest_anatomy_targets
from household_state_bench.exercise_session_motion_v5 import native_parent_torso_targets
from household_state_bench.exercise_session_human_bar_release_v10 import (
    human_bar_release_plan,human_bar_release_phase,ExerciseSessionRuntimeV10,ExerciseSessionQwenV10,
    ExerciseSessionCoverageReferenceV10,CONTROLLED_REFERENCE_PROFILE,STAGES,
)
from household_state_bench.exercise_session_held_placement_v9 import ExerciseSessionRuntimeV9,ExerciseSessionQwenV9
from household_state_bench.exercise_session_workflow_v2 import STATIC_ACTIONS,parse_action

FIXTURE=Path(__file__).parent/'fixtures/exercise_human_bar_release_actual1151_v1.json'


def quat(m):
    t=float(np.trace(m))
    if t>0:
        s=2*math.sqrt(t+1);q=np.array([(m[2,1]-m[1,2])/s,(m[0,2]-m[2,0])/s,(m[1,0]-m[0,1])/s,s/4])
    else:
        i=int(np.argmax(np.diag(m)));j=(i+1)%3;k=(i+2)%3;s=2*math.sqrt(1+m[i,i]-m[j,j]-m[k,k])
        q=np.empty(4);q[i]=s/4;q[j]=(m[j,i]+m[i,j])/s;q[k]=(m[k,i]+m[i,k])/s;q[3]=(m[k,j]-m[j,k])/s
    return q/np.linalg.norm(q)


def rotation(q):
    x,y,z,w=np.asarray(q)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def phase_body(phase):
    a,b=np.asarray(phase['from_body']),np.asarray(phase['to_body']);v=phase['eased_fraction'];r=np.eye(4)
    r[:3,:3]=b[:3,:3]if phase['constant_canonical_rotation']else rotation(
        quaternion_slerp_xyzw(quat(a[:3,:3]),quat(b[:3,:3]),v))
    r[:3,3]=a[:3,3]*(1-v)+b[:3,3]*v;return r


class Matrix:
    def __init__(self,v):self.a=v.a.copy()if isinstance(v,Matrix)else np.asarray(v,dtype=float).copy()
    @property
    def translation(self):return self.a[:3,3]
    def rotation(self):return self.a[:3,:3]
    @classmethod
    def from_(cls,R,t):
        a=np.eye(4);a[:3,:3]=R;a[:3,3]=t;return cls(a)


class Quaternion:
    def __init__(self,vector,scalar):self.vector=np.asarray(vector);self.scalar=scalar
    @classmethod
    def from_matrix(cls,m):
        q=quat(m);return cls(q[:3],q[3])
    def to_matrix(self):return rotation(np.r_[self.vector,self.scalar])


class ReleaseV10Tests(unittest.TestCase):
    def setUp(self):
        self.fixture=json.loads(FIXTURE.read_text(encoding='utf-8'))
        self.start=np.asarray(self.fixture['actual_release_from']);self.above=np.asarray(self.fixture['canonical_above'])
        self.goal=np.asarray(self.fixture['canonical_goal']);self.contacts=np.asarray(self.fixture['contacts_unchanged'])
        self.plan=human_bar_release_plan(self.start,self.above,self.goal)

    def test_plan_keeps_current_XZ_and_exact_original_above_goal(self):
        rotate=np.asarray(self.plan['rotation_target_body'])
        np.testing.assert_array_equal(rotate[[0,2],3],self.start[[0,2],3])
        np.testing.assert_array_equal(rotate[:3,:3],self.above[:3,:3])
        self.assertEqual(rotate[1,3],self.above[1,3])
        np.testing.assert_array_equal(self.plan['canonical_goal_body'],self.goal)
        self.assertEqual(self.plan['stage_seconds'],[.8,.8,.8])
        self.assertEqual(self.plan['added_nominal_native_seconds'],.8)

    def test_phase_boundaries_and_continuous_existing_body_fraction(self):
        expected=((0.,.65),(.65,.65),(.65,1.))
        for stage,(first,last)in enumerate(expected):
            a=human_bar_release_phase(self.plan,stage,0);b=human_bar_release_phase(self.plan,stage,.8)
            self.assertEqual(a['fraction'],0);self.assertEqual(b['fraction'],1)
            self.assertEqual(a['body_fraction'],first);self.assertEqual(b['body_fraction'],last)
            self.assertEqual(b['use_original_vertical_lower'],stage==2)
        with self.assertRaises(ValueError):human_bar_release_phase(self.plan,3,0.)
        with self.assertRaises(ValueError):human_bar_release_phase(self.plan,0,float('nan'))

    def test_translation_keeps_canonical_rotation_and_actual_stage_start(self):
        actual=np.asarray(self.plan['rotation_target_body']);actual[1,3]+=.0001
        p=human_bar_release_phase(self.plan,1,.4,actual.tolist());body=phase_body(p)
        self.assertEqual(p['from_body'],actual.tolist())
        np.testing.assert_array_equal(body[:3,:3],self.above[:3,:3])
        np.testing.assert_allclose(body[:3,3],(actual[:3,3]+self.above[:3,3])/2)

    def test_captured_failed_hand_target_and_new_entire_path_envelope(self):
        f=self.fixture;anatomy={k:np.asarray(v)for k,v in f['cached_torso_reconstruction'].items()}
        anatomy.update(left_collar=anatomy['left_shoulder'],right_collar=anatomy['right_shoulder'])
        forward=np.asarray(f['fixed_forward']);axis=work_frame(forward)['right']
        maximum={d['side']:d['maximum_nominal_m']for d in f['actual1151necessary_reach']}
        def miss(hands,raw):
            u=raw*raw*(3-2*raw);pitch=math.radians(30)*u;x,y,z=axis
            k=np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])
            R=np.eye(3)+math.sin(-pitch)*k+(1-math.cos(-pitch))*(k@k)
            body=native_parent_torso_targets(anatomy,anatomy['pelvis']-[0,.24*u,0],R,R,R)
            shoulders,_=relative_chest_anatomy_targets(anatomy,body,forward)
            return [max(float(np.linalg.norm(hands[i]-shoulders[side+'_shoulder']))-maximum[side],0.)
                for i,side in enumerate(('left','right'))]
        old=human_bar_release_phase(self.plan,0,.8*.62)
        old['to_body']=self.above.tolist()
        oldhands=transform_points(phase_body(old),self.contacts)
        np.testing.assert_allclose(oldhands,f['failed_original_hand_targets'],atol=1e-6)
        self.assertGreater(miss(oldhands,f['failed_raw_fraction'])[1],.12)
        for stage in (0,1,2):
            for elapsed in np.linspace(0,.8,101):
                p=human_bar_release_phase(self.plan,stage,float(elapsed))
                hands=transform_points(phase_body(p),self.contacts)
                self.assertLessEqual(max(miss(hands,p['body_fraction'])),.12)

    def runtime_fixture(self):
        t=ExerciseSessionRuntimeV10.__new__(ExerciseSessionRuntimeV10);events=[];fits=[];updates=[]
        body=SimpleNamespace(object_id=372,transformation=Matrix(self.start));manager=SimpleNamespace(is_grasped=True,snap_idx=372)
        t.w=SimpleNamespace(np=np,tick=1,grasp=lambda uid:manager,items={'barbell':body},
            matrix_rows=lambda m:Matrix(m).a.tolist(),native_matrix=Matrix,
            mn=SimpleNamespace(Matrix4=Matrix,Quaternion=Quaternion,Vector3=lambda *v:np.asarray(v[0]if len(v)==1 else v)),
            object_packet=lambda key:{'native_id':372})
        t._clock=lambda:0.;t._destination_body=lambda job:Matrix(self.goal)
        t._write_row=lambda name,row:events.append((name,row));t.event=lambda name,**kw:events.append((name,kw))
        def fit(job,hands,fraction):fits.append((hands.copy(),fraction))
        t._fit_transport=fit
        def held(uid,key,job):
            updates.append((uid,key));R=job['held_rotation_override'].to_matrix()
            body.transformation=Matrix.from_(R,fits[-1][0][0]-R@self.contacts[0])
        t.held_update=held
        job=dict(phase='bar_align_human',actual_contact_body=self.contacts.copy(),
            release_body_from=Matrix(self.start),release_body_to=Matrix(self.above),phase_started=0.,
            pose=SimpleNamespace(work_forward=np.array([-1,0,0.])))
        return t,job,manager,body,events,fits,updates

    def test_runtime_uses_existing_fit_held_update_and_original_lower(self):
        t,job,manager,body,events,fits,updates=self.runtime_fixture()
        t._advance_human_bar_release(job,.8)
        self.assertEqual(job['bar_release_v10_stage'],1);self.assertEqual(job['phase'],'bar_align_human')
        t._advance_human_bar_release(job,1.6)
        self.assertEqual(job['bar_release_v10_stage'],2);self.assertEqual(job['phase'],'bar_lower_human')
        self.assertEqual(updates,[(1,'barbell'),(1,'barbell')])
        self.assertEqual([x[1]for x in fits],[.65,.65])
        np.testing.assert_allclose(body.transformation.a,self.above,atol=1e-7)
        np.testing.assert_array_equal(job['actual_contact_body'],self.contacts)
        with patch.object(ExerciseSessionRuntimeV9,'_advance_human_bar_release',return_value='old_lower')as old:
            self.assertEqual(t._advance_human_bar_release(job,2.4),'old_lower');old.assert_called_once_with(job,2.4)

    def test_stale_grasp_or_changed_contacts_reject_before_fit(self):
        t,job,manager,body,events,fits,updates=self.runtime_fixture();manager.snap_idx=999
        with self.assertRaisesRegex(RuntimeError,'original current native human grasp'):t._advance_human_bar_release(job,.1)
        self.assertFalse(fits)
        manager.snap_idx=372;t._advance_human_bar_release(job,.1);job['actual_contact_body'][0,0]+=.01
        count=len(fits)
        with self.assertRaisesRegex(RuntimeError,'contact identity changed'):t._advance_human_bar_release(job,.2)
        self.assertEqual(count,len(fits))

    def test_reference_model_share_human_motor_and_both_keep_V9_robot(self):
        self.assertIs(ExerciseSessionRuntimeV10._advance_human_bar_release,ExerciseSessionQwenV10._advance_human_bar_release)
        self.assertIs(ExerciseSessionRuntimeV10.robot_arm_target,ExerciseSessionRuntimeV9.robot_arm_target)

    def test_original_clearance_and_goal_are_required(self):
        bad=self.above.copy();bad[1,3]+=.02
        with self.assertRaisesRegex(ValueError,'original canonical'):human_bar_release_plan(self.start,bad,self.goal)

    def test_coverage_reference_filters_only_robot_bar_return_preserving_human_order(self):
        t=ExerciseSessionCoverageReferenceV10.__new__(ExerciseSessionCoverageReferenceV10)
        original=['RETURN_ITEM dumbbell','RETURN_ITEM barbell','SUPPLY_ITEM hand_towel','WAIT']
        before=original.copy()
        with patch.object(ExerciseSessionRuntimeV10,'_ordered_transport_choices',return_value=original)as old:
            self.assertEqual(t._ordered_transport_choices('robot'),[original[0],original[2],original[3]])
            old.assert_called_once_with('robot')
        with patch.object(ExerciseSessionRuntimeV10,'_ordered_transport_choices',return_value=original):
            self.assertIs(t._ordered_transport_choices('human'),original)
        self.assertEqual(original,before)

    def test_model_and_environment_keep_all_eleven_actions_and_original_choice_methods(self):
        self.assertEqual(len(STATIC_ACTIONS),11)
        self.assertIn('RETURN_ITEM barbell',STATIC_ACTIONS)
        self.assertEqual(parse_action('RETURN_ITEM barbell'),('RETURN_ITEM','barbell'))
        protocol=json.loads((Path(__file__).resolve().parents[1]/'benchmark/scenarios/home_exercise_v2/inference_protocol.json').read_text())
        self.assertEqual(list(STATIC_ACTIONS),protocol['complete_static_grammar'])
        self.assertIs(ExerciseSessionQwenV10.start_robot,ExerciseSessionQwenV9.start_robot)
        self.assertIs(ExerciseSessionQwenV10._ordered_transport_choices,ExerciseSessionRuntimeV10._ordered_transport_choices)
        self.assertNotEqual(ExerciseSessionCoverageReferenceV10._ordered_transport_choices,ExerciseSessionQwenV10._ordered_transport_choices)

    def test_controlled_reference_requires_actual_return_and_phase_evidence(self):
        t=ExerciseSessionCoverageReferenceV10.__new__(ExerciseSessionCoverageReferenceV10);writes=[]
        observed=[dict(event='human_action_attempt',tick=10,action='RETURN_ITEM',object_id='barbell',target='barbell_storage'),
            dict(event='human_bar_release_v10_stage_transition',tick=20,from_stage=STAGES[0],to_stage=STAGES[1]),
            dict(event='human_bar_release_v10_stage_transition',tick=21,from_stage=STAGES[1],to_stage=STAGES[2]),
            dict(event='human_bar_rigid_bilateral_release_sample',tick=22,phase='bar_lower_human',fraction=1.,final_vertical_landing=True)]
        t.w=SimpleNamespace(events=observed,
            write=lambda name,row:writes.append((name,row)))
        # Exact RuntimeV2 human completion schema: object_id, never robot key.
        completion=dict(actor='human',action='RETURN_ITEM',object_id='barbell',source='deadlift_station',
            target='barbell_storage',tick=99,native_seconds=9.9)
        t._completed_human_transports=[completion]
        with patch.object(ExerciseSessionRuntimeV10,'run_session',return_value=dict(current_native_terminal_pass=True)):
            result=t.run_session()
        self.assertEqual(result['reference_controller'],CONTROLLED_REFERENCE_PROFILE)
        self.assertTrue(result['controlled_reference_human_bar_return_covered'])
        self.assertFalse(result['optimal_GT_or_unchanged_default_reference_policy'])
        self.assertEqual(writes[-1][0],'controlled_reference_human_bar_return_coverage.json')
        t._completed_human_transports=[]
        with patch.object(ExerciseSessionRuntimeV10,'run_session',return_value=dict(current_native_terminal_pass=True)):
            with self.assertRaisesRegex(RuntimeError,'did not complete'):t.run_session()
        t._completed_human_transports=[completion]
        t.w.events=[dict(row,tick=5)if row['event']!='human_action_attempt'else row for row in observed]
        with patch.object(ExerciseSessionRuntimeV10,'run_session',return_value=dict(current_native_terminal_pass=True)):
            with self.assertRaisesRegex(RuntimeError,'did not complete'):t.run_session()
        t._completed_human_transports=[completion];t.w.events=[]
        with patch.object(ExerciseSessionRuntimeV10,'run_session',return_value=dict(current_native_terminal_pass=True)):
            with self.assertRaisesRegex(RuntimeError,'did not complete'):t.run_session()


if __name__=='__main__':unittest.main()
