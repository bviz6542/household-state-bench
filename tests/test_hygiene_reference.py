"""Full-reference CPU contracts; no SDK, actor or native video is constructed."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import uuid
import unittest
from unittest.mock import patch

from household_state_bench.hygiene_reference import HygieneReference,standing_visual_feet_valid,current_terminal_valid,face_landmark_diagnostic,CONTROLS
from household_state_bench.hygiene_reference_plan import validate_reference_controls,validate_prerequisites,REFERENCE_SOURCES,ASSET_IDS
from household_state_bench.hygiene_reference_world import HygieneReferenceWorld,validate_frame_timeline,validate_saved_frame_files
from household_state_bench.hygiene_workflow import HygieneWorkflow,ITEMS,MAP,POLICIES,WORKS,PHASES
from test_hygiene_workflow import transport,phase,held_use


def completed_contract():
    # Synthetic measured-attestation fixtures exercise only the pure contract.
    f=HygieneWorkflow(dict(zip(ITEMS,range(100,106))))
    for item in ITEMS:transport(f,item)
    f.begin_work('BrushTeeth')
    for item,name in [('toothpaste','toothpaste_dispense'),('toothbrush','brush_strokes'),('rinse_cup','rinse')]:held_use(f,item,name)
    f.commit_work('BrushTeeth');f.begin_work('WashFace');f.claim_use('face_cleanser')
    phase(f,'cleanser_dispense','face_cleanser');f.finish_use('face_cleanser');phase(f,'face_rub');f.commit_work('WashFace')
    f.begin_work('DryFace');held_use(f,'face_towel','towel_dry','used_towel_stage');f.commit_work('DryFace')
    f.begin_work('Moisturize');f.claim_use('moisturizer');phase(f,'moisturizer_dispense','moisturizer')
    f.finish_use('moisturizer');phase(f,'lotion_rub');f.commit_work('Moisturize')
    return f


def raw_frame(tick):
    return dict(tick=tick,frame_index=tick,native_time_seconds=tick*.1,capture_time_before=tick*.1,capture_time_after=tick*.1,
        cameras={k:{} for k in ('bird','human','robot')},model_images=['bird.png','human.png','robot.png'],
        same_native_state_three_images=True,model_input_is_viewer_frame=False,final_hold=False,
        input_metadata_sha256='a'*64,viewer_png_sha256='b'*64)


class ReferenceContractTests(unittest.TestCase):
    def test_face_proxy_keeps_fixed_sign_and_never_promotes_getter_or_visible_gaze(self):
        points=dict(head=[0,1,0],jaw=[0,.99,0],left_eye_smplhf=[-.03,1.03,.06],right_eye_smplhf=[.03,1.03,.06])
        row=face_landmark_diagnostic(points,[0,0,-1],[0,1,-1])
        self.assertLess(row['getter_proxy_cosine_diagnostic'],0);self.assertGreater(row['signed_proxy_forward_world'][2],0)
        self.assertFalse(row['work_success_gate']);self.assertFalse(row['rendered_skin_normal_or_eye_gaze_validated'])
        self.assertEqual(face_landmark_diagnostic({},[0,0,1],[0,1,1])['status'],'UNKNOWN')
    def bare(self):
        r=HygieneReference.__new__(HygieneReference);r.flow=HygieneWorkflow(dict(zip(ITEMS,range(100,106))))
        r.jobs={};r.actions={0:'WAIT',1:'WAIT'};r.access={0:None,1:None};r.policy='oral_first_if_available'
        r.transport=lambda uid,action,item,target:iter(());r.event=lambda *a,**k:None
        r.human_work=lambda work:iter(())
        return r
    def test_floating_or_missing_foot_is_not_a_standing_work_pose(self):
        rows=[dict(link='left_foot',min_world=[0,.002,0]),dict(link='right_foot',min_world=[0,.001,0])]
        self.assertTrue(standing_visual_feet_valid(rows,0.));rows[1]['min_world'][1]=.15
        self.assertFalse(standing_visual_feet_valid(rows,0.));self.assertFalse(standing_visual_feet_valid(rows[:1],0.))
    def test_concurrent_self_fetch_claims_different_item(self):
        r=self.bare();r.schedule();self.assertEqual(r.flow.claims['toothbrush'],'robot')
        self.assertEqual(r.flow.claims['toothpaste'],'human');self.assertEqual(set(r.jobs),{0,1})
    def test_existing_reservation_is_not_a_robot_candidate(self):
        r=self.bare();r.flow.claims['toothbrush']='human';r.schedule()
        self.assertNotEqual(r.actions[0],'SUPPLY_ITEM toothbrush');self.assertEqual(r.flow.claims['toothbrush'],'human')
    def test_all_private_policies_adapt_to_current_ready_face_work(self):
        for policy in POLICIES:
            r=self.bare();r.policy=policy;transport(r.flow,'face_cleanser',actor='human');r.schedule()
            self.assertEqual(r.access[1]['work'],'WashFace');self.assertNotEqual(r.actions[1],'WashFace')
    def test_human_can_clear_after_work_while_robot_returns_another_tool(self):
        r=self.bare();r.flow=completed_contract();r.schedule()
        self.assertEqual(r.flow.claims['toothpaste'],'robot');self.assertEqual(r.flow.claims['rinse_cup'],'human')
        self.assertEqual(r.flow.transports['human']['action'],'RETURN_ITEM')
        self.assertEqual(r.flow.return_target('face_towel'),'used_towel_receiver')
    def test_private_policy_does_not_change_static_robot_menu(self):
        r=self.bare();before=set(r.flow.private_helpful_actions());r.policy='face_chain_preferred'
        self.assertEqual(before,set(r.flow.private_helpful_actions()))
    def test_current_terminal_rejects_latched_contract_with_wrong_physical_state(self):
        f=completed_contract()
        for item in ITEMS:
            if f.support[item]!=MAP[item][3]:transport(f,item,'RETURN_ITEM',actor='human')
        yes={item:True for item in ITEMS};leases={0:None,1:None}
        self.assertTrue(current_terminal_valid(f,yes,dict(f.ids),True,{},leases))
        bad=dict(yes,face_towel=False)
        self.assertFalse(current_terminal_valid(f,bad,dict(f.ids),True,{},leases))
        self.assertFalse(current_terminal_valid(f,yes,dict(f.ids,toothbrush=999),True,{},leases))
        self.assertFalse(current_terminal_valid(f,yes,dict(f.ids),False,{},leases))
        self.assertFalse(current_terminal_valid(f,yes,dict(f.ids),True,{0:'inflight'},leases))
        self.assertFalse(current_terminal_valid(f,yes,dict(f.ids),True,{},dict(leases,**{'0':'active'})))
    def test_uncut_timeline_rejects_missing_ticks_capture_advance_and_viewer_input(self):
        rows=[raw_frame(i) for i in range(3)];self.assertEqual(validate_frame_timeline(rows,2,.1)['frames'],3)
        with self.assertRaises(ValueError):validate_frame_timeline(rows[1:],2,.1)
        for field,value in [('capture_time_after',.9),('model_input_is_viewer_frame',True),('final_hold',True)]:
            bad=copy.deepcopy(rows);bad[1][field]=value
            with self.assertRaises(ValueError):validate_frame_timeline(bad,2,.1)
    def test_writer_failure_still_attempts_actual_owned_environment_close(self):
        class Writer:
            def close(self):raise RuntimeError('CPU writer failure')
        world=HygieneReferenceWorld.__new__(HygieneReferenceWorld);world.writer=Writer()
        with patch('household_state_bench.hygiene_native_world.HygieneWorld.close',return_value={'owned_environment_closed':True,'errors':[]}) as closed:
            receipt=world.close();self.assertTrue(closed.called);self.assertTrue(receipt['owned_environment_closed'])
            self.assertEqual(receipt['errors'][0]['stage'],'writer_close')
    def test_full_controls_have_no_invented_approach_or_private_camera_fallback(self):
        layout=dict(stage='REVIEWED_LAYOUT_CANDIDATE',regions={'work':{}},approach_offsets_m={'work':{'0':[0,0,0],'1':[0,0,0]}},
            reference_overhead=dict(eye=[1,3,2],target=[0,0,0]),reference_human_work_target=dict(mode='observed_human_root_plus_offset',offset_m=[0,1,0]))
        p=dict(control_parameters=CONTROLS,observation_condition='identity_captioned',private_policy='oral_first_if_available')
        validate_reference_controls(layout,p)
        for field in ('approach_offsets_m','reference_overhead','reference_human_work_target'):
            bad=copy.deepcopy(layout);bad.pop(field)
            with self.assertRaises(ValueError):validate_reference_controls(bad,p)
        bad=dict(p,observation_condition='current_caption')
        with self.assertRaises(ValueError):validate_reference_controls(layout,bad)
    def test_full_sources_are_python39_and_native_imports_are_delayed(self):
        repo=Path(__file__).resolve().parents[1]
        for relative in REFERENCE_SOURCES:
            if 'hygiene_reference' not in relative or not relative.endswith('.py'):continue
            tree=ast.parse((repo/relative).read_text(),feature_version=(3,9))
            for node in tree.body:
                if isinstance(node,(ast.Import,ast.ImportFrom)):
                    name=getattr(node,'module','') or ' '.join(a.name for a in getattr(node,'names',[]))
                    self.assertFalse(any(x in name for x in ('habitat_sim','magnum','torch','numpy','imageio')))
    def test_exact_three_raw_images_and_static_prompt_exclude_policy_and_viewer_notes(self):
        try:from PIL import Image
        except ImportError:self.skipTest('Optional CPU Pillow unavailable')
        from household_state_bench.hygiene_protocol import export_inputs,prompt
        parent=Path(__file__).resolve().parents[1]/'build';parent.mkdir(exist_ok=True);out=parent/('hygiene_export_'+uuid.uuid4().hex)
        views=dict(frames={k:Image.new('RGB',(320,240),c) for k,c in [('bird','red'),('human','green'),('robot','blue')]},cameras={},projected_labels=[])
        try:
            receipt=export_inputs(out,views,dict(tick=7,native_time_seconds=.7,captions=['VIEWER_ONLY_CPU_FIXTURE']),condition='raw_vision')
            self.assertEqual(receipt['model_images'],['bird.png','human.png','robot.png']);self.assertFalse(receipt['model_request_sent'])
            self.assertEqual((out/'prompt.txt').read_text(),prompt());self.assertNotIn('VIEWER_ONLY_CPU_FIXTURE',prompt())
            for policy in POLICIES:self.assertNotIn(policy,prompt())
            for name in receipt['model_images']:self.assertEqual(receipt['hashes'][name],hashlib.sha256((out/name).read_bytes()).hexdigest())
            self.assertEqual(Image.open(out/'bird.png').getpixel((0,0)),(255,0,0));self.assertEqual(Image.open(out/'robot.png').getpixel((0,0)),(0,0,255))
        finally:
            if out.exists():shutil.rmtree(out)
    def test_saved_raw_file_mutation_is_detected_before_video_pass(self):
        try:from PIL import Image
        except ImportError:self.skipTest('Optional CPU Pillow unavailable')
        from household_state_bench.hygiene_protocol import export_inputs
        parent=Path(__file__).resolve().parents[1]/'build';parent.mkdir(exist_ok=True);root=parent/('hygiene_input_audit_'+uuid.uuid4().hex);root.mkdir()
        try:
            folder=root/'inputs/000000';views=dict(frames={k:Image.new('RGB',(16,16),'red') for k in ('bird','human','robot')},cameras={},projected_labels=[])
            raw=export_inputs(folder,views,dict(tick=0,native_time_seconds=0.),condition='raw_vision')
            (root/'frames').mkdir();viewer=root/'frames/000000.png';views['frames']['bird'].save(viewer)
            row=raw_frame(0);row['input_metadata_sha256']=hashlib.sha256((folder/'metadata.json').read_bytes()).hexdigest();row['viewer_png_sha256']=hashlib.sha256(viewer.read_bytes()).hexdigest()
            self.assertEqual(validate_saved_frame_files(root,[row],'raw_vision')['viewer_sources_rehashed'],1)
            (folder/'human.png').write_bytes(b'CHANGED')
            with self.assertRaisesRegex(ValueError,'Raw input file changed'):validate_saved_frame_files(root,[row],'raw_vision')
        finally:shutil.rmtree(root)


class PrerequisiteFileTests(unittest.TestCase):
    def test_no_prerequisite_file_or_self_declaration_can_replace_actual_exit(self):
        parent=Path(__file__).resolve().parents[1]/'build';parent.mkdir(exist_ok=True);folder=parent/('hygiene_prereq_'+uuid.uuid4().hex);folder.mkdir()
        def write(path,value):
            path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value));return hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            proof=dict(kind='independent_actual_hygiene_prerequisites',status='PASS',fixture_only_not_native=True)
            for index,mode in enumerate(('layout','gesture_component')):
                root=folder/mode;root.mkdir();pid=900000000+index;row=dict(folder=str(root))
                row['result_sha256']=write(root/'result.json',dict(status='LAYOUT_PROBE_PASS' if mode=='layout' else 'GESTURE_COMPONENTS_PASS',reference_rollout=False,work_commits=0,phases=list(PHASES)))
                row['freeze_sha256']=write(root/'execution_freeze.json',dict(pid=pid,plan_sha256='a'*64))
                row['cleanup_sha256']=write(root/'owned_cleanup.json',dict(pid=pid,owned_environment_closed=True,errors=[]))
                row['owned_exit']=str(root/'exit.json');row['owned_exit_sha256']=write(root/'exit.json',dict(pid=pid,actual_returncode=0,owned_pid_absent=True,plan_sha256='a'*64))
                frames={item:dict(status='FRAME_BOUND',FRAME_BOUND=True,native_authority=True,anchor_ready=item in ITEMS,
                    observation=dict(collection_mode='LIVE_SDK_CLASS_DESCRIPTOR_BOUND',native_object_id=100+i)) for i,item in enumerate(ASSET_IDS)}
                row['frame_diagnostics_sha256']=write(root/'native_asset_frame_diagnostics.json',frames)
                if mode=='gesture_component':
                    row['phase_sha256']={};row['restore_sha256']={}
                    for name,(unused,item,held) in PHASES.items():
                        rows=[dict(tick=t+1,native_time_seconds=(t+1)*.1,target=[0,0,0],actual=[0,0,0],hands_world=[t*.01,0,0],native_id=frames[item]['observation']['native_object_id'] if item else None,same_id_held=held) for t in range(3)]
                        row['phase_sha256'][name]=write(root/('gesture_'+name+'.json'),dict(rows=rows,samples=3,declared_tolerance_m=.025,trajectory_complete=True,gesture_component_only=True,workflow_committed=False))
                        values=dict(joints=[0,0,0],offset=[[1]],base=[[1]],articulated_transform=[[1]])
                        row['restore_sha256'][name]=write(root/('gesture_'+name+'_restore.json'),dict(restore_verified=True,before=values,after=values))
                proof[mode]=row
            path=folder/'audit.json';digest=write(path,proof);self.assertEqual(validate_prerequisites(path,digest,require_exited=False)['status'],'PASS')
            bad=Path(proof['layout']['owned_exit']);proof['layout']['owned_exit_sha256']=write(bad,dict(pid=900000000,returncode_intended=0,owned_pid_absent=True,plan_sha256='a'*64))
            digest=write(path,proof)
            with self.assertRaisesRegex(ValueError,'actual|Actual'):validate_prerequisites(path,digest,require_exited=False)
        finally:shutil.rmtree(folder)


if __name__=='__main__':unittest.main()
