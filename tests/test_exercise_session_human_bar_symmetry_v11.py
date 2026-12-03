"""Fixed mesh-C2 binding and captured bilateral path; no native success."""
import copy,hashlib,json,math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from household_state_bench.exercise_motion import transform_points
from household_state_bench.exercise_session_motion_v2 import work_frame
from household_state_bench.exercise_session_motion_v4 import relative_chest_anatomy_targets
from household_state_bench.exercise_session_motion_v5 import native_parent_torso_targets
from household_state_bench.exercise_session_human_bar_release_v10 import human_bar_release_plan,human_bar_release_phase,ExerciseSessionRuntimeV10
from household_state_bench.exercise_session_human_bar_symmetry_v11 import (
    bar_home_goal_binding,bar_home_orientation_membership,BAR_MESH_SHA256,ExerciseSessionRuntimeV11,ExerciseSessionQwenV11,
    ExerciseSessionCoverageReferenceV11,
)
from test_exercise_session_human_bar_release_v10 import phase_body

ROOT=Path(__file__).resolve().parents[1]
FIXTURE=ROOT/'tests/fixtures/exercise_bar_home_C2_actual_v11.json'
MESH='assets/payloads/home_exercise_v1/objects/barbell/mesh.glb'


class Matrix:
    def __init__(self,value):self.a=value.a.copy()if isinstance(value,Matrix)else np.asarray(value).copy()
    @property
    def translation(self):return self.a[:3,3]
    @translation.setter
    def translation(self,value):self.a[:3,3]=value


def actual_path_metrics(fixture,binding):
    contacts=np.array(fixture['actual_contacts']);before=contacts.tobytes()
    selected=np.array(binding['selected_body']);above=selected.copy();above[1,3]+=.30
    plan=human_bar_release_plan(fixture['held_body_at_binding'],above,selected)
    forward=np.array(fixture['human_forward']);right=work_frame(forward)['right']
    anatomy={k:np.array(v)for k,v in fixture['cached_torso_command_input'].items()}
    anatomy.update(left_collar=anatomy['left_shoulder'],right_collar=anatomy['right_shoulder'])
    limits=fixture['native_arm_maximum_reach_m'];span=float(np.linalg.norm(contacts[1]-contacts[0]))
    rows=[]
    for stage in range(3):
        for elapsed in np.linspace(0,.8,101):
            p=human_bar_release_phase(plan,stage,float(elapsed));body=phase_body(p);hands=transform_points(body,contacts)
            amount=p['body_fraction']**2*(3-2*p['body_fraction']);pitch=math.radians(30)*amount;x,y,z=right
            K=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
            R=np.eye(3)+math.sin(-pitch)*K+(1-math.cos(-pitch))*(K@K)
            torso=native_parent_torso_targets(anatomy,anatomy['pelvis']-[0,.24*amount,0.],R,R,R)
            shoulders,_=relative_chest_anatomy_targets(anatomy,torso,forward)
            misses=[max(float(np.linalg.norm(hands[i]-shoulders[side+'_shoulder']))-limits[side],0.)
                for i,side in enumerate(('left','right'))]
            rows.append(dict(stage=stage,elapsed=float(elapsed),hand_order_projection_m=float(np.dot(hands[1]-hands[0],right)),
                contact_span_error_m=abs(float(np.linalg.norm(hands[1]-hands[0]))-span),necessary_sphere_miss_m=misses))
    assert contacts.tobytes()==before
    return dict(rows=rows,minimum_hand_order_projection_m=min(r['hand_order_projection_m']for r in rows),
        max_contact_span_error_m=max(r['contact_span_error_m']for r in rows),
        max_necessary_sphere_miss_m=max(max(r['necessary_sphere_miss_m'])for r in rows),
        selected_goal_body=selected.tolist(),nominal_seconds=plan['nominal_release_seconds'])


class C2BindingV11Tests(unittest.TestCase):
    def setUp(self):
        self.f=json.loads(FIXTURE.read_text());self.canonical=np.array(self.f['canonical_goal_body'])
        self.held=np.array(self.f['held_body_at_binding']);self.B=np.array(self.f['runtime_frame']['body_from_mesh_rows'])
        self.binding=bar_home_goal_binding(self.canonical,self.held,self.B,BAR_MESH_SHA256)

    def test_actual_frame_conjugation_and_unchanged_position(self):
        S=np.diag([-1.,1.,-1.,1.]);expected=self.B@S@np.linalg.inv(self.B)
        np.testing.assert_array_equal(self.binding['body_symmetry'],expected)
        np.testing.assert_array_equal(self.binding['selected_body'],self.canonical@expected)
        np.testing.assert_array_equal(np.array(self.binding['selected_body'])[:3,3],self.canonical[:3,3])
        self.assertEqual(self.binding['selected_member'],1)
        self.assertGreater(self.binding['rotation_distances_rad'][0],3.14)
        self.assertLess(self.binding['rotation_distances_rad'][1],.001)

    def test_conjugation_is_not_blind_native_Y_rotation(self):
        B=np.eye(4);B[:3,:3]=[[1,0,0],[0,0,-1],[0,1,0]]
        expected=B@np.diag([-1.,1.,-1.,1.])@np.linalg.inv(B)
        r=bar_home_goal_binding(np.eye(4),expected,B,BAR_MESH_SHA256)
        np.testing.assert_array_equal(r['selected_body'],expected)
        self.assertFalse(np.array_equal(expected,np.diag([-1.,1.,-1.,1.])))

    def test_canonical_member_is_retained_when_already_closest(self):
        r=bar_home_goal_binding(self.canonical,self.canonical,self.B,BAR_MESH_SHA256)
        self.assertEqual(r['selected_member'],0);np.testing.assert_array_equal(r['selected_body'],self.canonical)
        tie=np.eye(4);tie[:3,:3]=[[0,0,1],[0,1,0],[-1,0,0]]
        r=bar_home_goal_binding(np.eye(4),tie,self.B,BAR_MESH_SHA256)
        self.assertEqual(r['rotation_distances_rad'][0],r['rotation_distances_rad'][1])
        self.assertEqual(r['selected_member'],0)

    def test_wrong_symmetry_mesh_and_frame_fail_without_repair(self):
        with self.assertRaisesRegex(ValueError,'Pinned symmetric'):bar_home_goal_binding(self.canonical,self.held,self.B,'0'*64)
        with self.assertRaisesRegex(ValueError,'mesh-Y pi'):bar_home_goal_binding(self.canonical,self.held,self.B,BAR_MESH_SHA256,np.diag([1.,-1.,-1.,1.]))
        wrong=self.B.copy();wrong[0,3]=.1
        with self.assertRaisesRegex(ValueError,'translation exactly'):bar_home_goal_binding(self.canonical,self.held,wrong,BAR_MESH_SHA256)
        wrong=self.B.copy();wrong[:,0]*=2
        with self.assertRaisesRegex(ValueError,'proper rigid'):bar_home_goal_binding(self.canonical,self.held,wrong,BAR_MESH_SHA256)

    def runtime_fixture(self):
        t=ExerciseSessionRuntimeV11.__new__(ExerciseSessionRuntimeV11)
        manager=SimpleNamespace(is_grasped=True,snap_idx=372);obj=SimpleNamespace(object_id=372,transformation=Matrix(self.held));logs=[]
        t.w=SimpleNamespace(np=np,repo=ROOT,rows={'barbell':{'mesh':MESH}},grasp=lambda uid:manager,items={'barbell':obj},
            frames={'barbell':copy.deepcopy(self.f['runtime_frame'])},native_matrix=Matrix,matrix_rows=lambda m:Matrix(m).a.tolist(),tick=1154,
            mn=SimpleNamespace(Matrix4=Matrix,Vector3=lambda *v:np.array(v)))
        above=self.canonical.copy();above[1,3]+=.3
        job=dict(kind='session_transport',key='barbell',action='RETURN_ITEM',target='barbell_storage',source='deadlift_station',
            phase='bar_align_human',phase_started=115.3,actual_contact_body=np.array(self.f['actual_contacts']),pose=SimpleNamespace(work_forward=self.f['human_forward']),
            release_body_from=Matrix(self.held),release_body_to=Matrix(above))
        t.human_job=job;t._clock=lambda:115.4;t._write_row=lambda name,row:logs.append((name,row))
        return t,job,manager,obj,logs

    def test_binding_occurs_once_after_facing_not_by_destination_lookup(self):
        t,job,manager,obj,logs=self.runtime_fixture();actual=obj.transformation.a.copy()
        with patch.object(ExerciseSessionRuntimeV10,'_destination_body',return_value=Matrix(self.canonical)),\
                patch.object(ExerciseSessionRuntimeV10,'_advance_human_bar_release',return_value='V10'):
            np.testing.assert_array_equal(t._destination_body(job).a,self.canonical)
            self.assertNotIn('human_bar_home_C2_binding',job)
            self.assertEqual(t._advance_human_bar_release(job,115.4),'V10')
            selected=t._destination_body(job).a.copy();self.assertEqual(len(logs),2)
            self.assertFalse(job['bar_release_v10_plan']['source_goal_contacts_posture_profile_and_numeric_gates_unchanged'])
            self.assertTrue(job['bar_release_v10_plan']['canonical_actuator_representative_changed'])
            self.assertFalse(job['human_bar_home_C2_binding']['strict_frame_or_anchor_authority_claimed'])
            self.assertEqual(logs[1][0],'session_human_bar_release_v10_plan.jsonl')
            np.testing.assert_array_equal(job['bar_release_v10_plan']['original_authored_canonical_body'],self.canonical)
            obj.transformation=Matrix(self.canonical);job['phase']='bar_lower_human'
            self.assertEqual(t._advance_human_bar_release(job,116.),'V10')
            np.testing.assert_array_equal(t._destination_body(job).a,selected)
            self.assertEqual(len(logs),2)
        np.testing.assert_array_equal(actual,self.held)
        t,job,manager,obj,logs=self.runtime_fixture()
        with patch.object(ExerciseSessionRuntimeV10,'_destination_body',return_value=Matrix(self.canonical)),\
                patch.object(ExerciseSessionRuntimeV10,'_advance_human_bar_release',side_effect=RuntimeError('native gate failure'))as old:
            with self.assertRaisesRegex(RuntimeError,'native gate failure'):t._advance_human_bar_release(job,115.4)
            old.assert_called_once_with(job,115.4)
        self.assertEqual(job['human_bar_home_C2_binding']['selected_member'],1)
        self.assertEqual(len(logs),2)  # No alternative-member retry after failure.

    def test_missing_grasp_wrong_native_frame_or_early_phase_reject(self):
        for invalid in ('grasp','frame','early'):
            with self.subTest(invalid=invalid):
                t,job,manager,obj,logs=self.runtime_fixture()
                if invalid=='grasp':manager.is_grasped=False
                elif invalid=='frame':t.w.frames['barbell']['native_object_id']=999
                else:job['phase']='face_release'
                with self.assertRaises(RuntimeError):t._advance_human_bar_release(job,115.4)
                self.assertFalse(logs);np.testing.assert_array_equal(obj.transformation.a,self.held)

    def test_supply_robot_and_all_other_jobs_keep_old_destination_and_motor(self):
        t,job,manager,obj,logs=self.runtime_fixture();job['action']='SUPPLY_ITEM'
        with patch.object(ExerciseSessionRuntimeV10,'_advance_human_bar_release',return_value='old')as old:
            self.assertEqual(t._advance_human_bar_release(job,1.),'old');old.assert_called_once_with(job,1.)
        job['action']='RETURN_ITEM';robot=copy.deepcopy(job)
        with patch.object(ExerciseSessionRuntimeV10,'_destination_body',return_value='canonical')as old:
            self.assertEqual(t._destination_body(robot),'canonical');old.assert_called_once_with(robot)
        self.assertIs(ExerciseSessionRuntimeV11.robot_arm_target,ExerciseSessionRuntimeV10.robot_arm_target)
        self.assertIs(ExerciseSessionRuntimeV11._advance_human_bar_release,ExerciseSessionQwenV11._advance_human_bar_release)
        self.assertIs(ExerciseSessionRuntimeV11._advance_human_bar_release,ExerciseSessionCoverageReferenceV11._advance_human_bar_release)

    def test_actual_new_path_keeps_hand_order_span_and_original_posture_gates(self):
        metrics=actual_path_metrics(self.f,self.binding)
        self.assertGreater(metrics['minimum_hand_order_projection_m'],0.)
        self.assertLess(metrics['max_contact_span_error_m'],1e-6)
        self.assertLessEqual(metrics['max_necessary_sphere_miss_m'],.12)
        self.assertEqual(metrics['nominal_seconds'],2.4)
        goal=np.array(self.binding['selected_body']);above=goal.copy();above[1,3]+=.3
        plan=human_bar_release_plan(self.held,above,goal)
        for stage in (0,1):
            np.testing.assert_allclose(phase_body(human_bar_release_phase(plan,stage,.8)),
                phase_body(human_bar_release_phase(plan,stage+1,0.)),atol=1e-7)

    def test_pinned_mesh_proof_and_package_bytes(self):
        self.assertEqual(hashlib.sha256((ROOT/MESH).read_bytes()).hexdigest(),BAR_MESH_SHA256)
        a=ROOT/'benchmark/scenarios/home_exercise_v2/barbell_storage_C2_equivalence_v11.json'
        b=ROOT/'src/household_state_bench/data/scenarios/home_exercise_v2/barbell_storage_C2_equivalence_v11.json'
        self.assertEqual(a.read_bytes(),b.read_bytes())
        proof=json.loads(a.read_text());self.assertTrue(proof['body_symmetry_translation_exactly_zero'])
        self.assertFalse(proof['existing_runtime_frame']['FRAME_BOUND'])

    def test_common_orientation_predicate_accepts_both_members_rejects_quarter_turn(self):
        for pose in (self.canonical,np.array(self.binding['selected_body'])):
            result=bar_home_orientation_membership(self.canonical,pose,self.B,BAR_MESH_SHA256)
            self.assertTrue(result['at_physical_goal_orientation']);self.assertEqual(result['tolerance_frob'],.0002)
        quarter=np.eye(4);quarter[:3,3]=self.canonical[:3,3]
        result=bar_home_orientation_membership(self.canonical,quarter,self.B,BAR_MESH_SHA256)
        self.assertFalse(result['at_physical_goal_orientation'])
        raw=self.canonical.copy();raw[:3,:3]+=np.eye(3)*1e-5;before=raw.copy()
        result=bar_home_orientation_membership(self.canonical,raw,self.B,BAR_MESH_SHA256)
        self.assertTrue(result['at_physical_goal_orientation'])
        self.assertAlmostEqual(result['minimum_rotation_matrix_error_frob'],math.sqrt(3)*1e-5)
        np.testing.assert_array_equal(raw,before)  # Compare raw; never normalize a readback.
        with self.assertRaises(ValueError):bar_home_orientation_membership(self.canonical,quarter,self.B,'wrongmesh')

    def terminal_fixture(self,pose,position=True,released=True,semantic=True):
        t,job,manager,obj,logs=self.runtime_fixture();obj.transformation=Matrix(pose);manager.is_grasped=not released
        evidence=dict(current_native_state=True,both_hands_empty=released,no_pending_jobs=True,
            workflow_terminal=semantic,current_geometry_and_ownership_pass=bool(position and released),
            current_native_terminal_pass=bool(position and released and semantic),pass_current=bool(position and released and semantic),
            objects={'barbell':dict(native_id=372,released=released,supported=True,at_final_target=position)})
        t.flow=SimpleNamespace(terminal=lambda:semantic,current_terminal=lambda e:bool(semantic and
            e['both_hands_empty']and e['no_pending_jobs']and all(r['released']and r['supported']and r['at_final_target']for r in e['objects'].values())))
        t.w.write=lambda name,row:logs.append((name,row))
        return t,evidence,logs

    def test_common_terminal_keeps_position_release_and_other_flags(self):
        for pose in (self.canonical,np.array(self.binding['selected_body'])):
            t,evidence,logs=self.terminal_fixture(pose)
            with patch.object(ExerciseSessionRuntimeV10,'native_terminal',return_value=evidence),\
                    patch.object(ExerciseSessionRuntimeV10,'_destination_body',return_value=Matrix(self.canonical)):
                result=t.native_terminal()
            self.assertTrue(result['pass_current']);self.assertTrue(result['objects']['barbell']['at_final_target'])
        for position,released in ((False,True),(True,False)):
            t,evidence,logs=self.terminal_fixture(self.canonical,position,released)
            with patch.object(ExerciseSessionRuntimeV10,'native_terminal',return_value=evidence),\
                    patch.object(ExerciseSessionRuntimeV10,'_destination_body',return_value=Matrix(self.canonical)):
                self.assertFalse(t.native_terminal()['pass_current'])
        self.assertIs(ExerciseSessionRuntimeV11.native_terminal,ExerciseSessionQwenV11.native_terminal)
        self.assertIs(ExerciseSessionRuntimeV11.native_terminal,ExerciseSessionCoverageReferenceV11.native_terminal)

    def test_completed_wrong_orientation_is_unscored_backend_error_not_model_deadline(self):
        quarter=np.eye(4);quarter[:3,3]=self.canonical[:3,3]
        t,evidence,logs=self.terminal_fixture(quarter)
        with patch.object(ExerciseSessionRuntimeV10,'native_terminal',return_value=evidence),\
                patch.object(ExerciseSessionRuntimeV10,'_destination_body',return_value=Matrix(self.canonical)):
            with self.assertRaisesRegex(RuntimeError,'UNSCORED_NATIVE_BAR_HOME_C2'):t.native_terminal()
        self.assertEqual(logs[-1][0],'bar_home_C2_backend_terminal_violation_v11.json')
        self.assertFalse(logs[-1][1]['pass_current'])
        t,evidence,logs=self.terminal_fixture(quarter,semantic=False)
        with patch.object(ExerciseSessionRuntimeV10,'native_terminal',return_value=evidence),\
                patch.object(ExerciseSessionRuntimeV10,'_destination_body',return_value=Matrix(self.canonical)):
            self.assertFalse(t.native_terminal()['pass_current'])
        t,evidence,logs=self.terminal_fixture(self.canonical);t.w.frames['barbell']['native_object_id']=999
        with patch.object(ExerciseSessionRuntimeV10,'native_terminal',return_value=evidence):
            with self.assertRaisesRegex(RuntimeError,'same native bar'):t.native_terminal()


if __name__=='__main__':unittest.main()
