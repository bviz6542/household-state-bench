"""Teacher capture/label/real-ACK contract without Habitat or a model."""
from copy import deepcopy
import json
import importlib.util
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from household_state_bench.dinner_native_teacher import DinnerNativeTeacherLoop, teacher_action, write_teacher_dataset

ROOT=Path(__file__).resolve().parents[1]


class TeacherTests(unittest.TestCase):
    def setUp(self):
        self.base=ROOT/'build/dt'/uuid.uuid4().hex[:8];self.base.mkdir(parents=True)
        self.addCleanup(lambda:shutil.rmtree(self.base))

    def save(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),encoding='utf-8')

    def test_teacher_uses_only_current_tasks_and_unchanged_twelve_actions(self):
        class Flow:
            def __getattr__(self,key):raise AssertionError('No human future/private policy reads: '+key)
            def robot_tasks(self):return self.options
        flow=Flow();flow.options=[];self.assertEqual(teacher_action(flow),'WAIT')
        flow.options=[dict(actor='robot',object_id='tomato_a',destination='input_counter')]
        self.assertEqual(teacher_action(flow),'SUPPLY_INGREDIENT tomato_a')
        flow.options.append(dict(actor='robot',object_id='meal_pot',destination='dining_table'))
        self.assertEqual(teacher_action(flow),'SERVE_POT')
        flow.options=[dict(actor='robot',object_id='plate_1',destination='dining_table')]
        self.assertEqual(teacher_action(flow),'PLACE_SETTING plate_1')

    def bridge(self,advance_clock=False):
        out=self.base/'episode';out.mkdir();clock=[2.];exported=[];calls=[]
        camera=dict(width=1200,height=900,view=[[0]*4]*4,projection=[[0]*4]*4,private_future='POISON')
        packet=dict(tick=20,native_time_seconds=2.,frame_id=21,
            frames={v:'raw-'+v for v in('bird','human','robot')},cameras={v:camera for v in('bird','human','robot')},
            identity_positions=[dict(key='meal_pot',world_point=[0.,1.,0.])],
            operator_stove_closeup=dict(image='raw-stove',camera=camera,tick=20,native_time_seconds=2.,frame_id=21),
            private_future='POISON')
        class Dispatch:
            pending=None
            rows=[{'old':'own-ACK before capture'}]
            @property
            def feedback(self):return deepcopy(self.rows)
            def dispatch(self,action,**kwargs):calls.append((action,kwargs));return {'status':'WAIT_STARTED'}
        dispatcher=Dispatch()
        def capture(**kwargs):
            dispatcher.rows.append({'later':'same-tick after capture'})
            if advance_clock:clock[0]+=.1
            return deepcopy(packet)
        def export(sample,capture,info,**kwargs):
            sample.mkdir();exported.append(deepcopy(dict(capture=capture,info=info,**kwargs)))
        loop=DinnerNativeTeacherLoop(out,workflow=SimpleNamespace(robot_tasks=lambda:[]),region_anchors={'stove':[0,1,0]},
            native_clock=lambda:clock[0],exporter=export)
        return loop,SimpleNamespace(capture_for_model=capture),dispatcher,exported,calls,out

    def test_capture_freezes_prefix_and_keeps_gt_label_outside_public_export(self):
        loop,recorder,dispatcher,exported,calls,out=self.bridge()
        loop.choose(tick=20,recorder=recorder,dispatcher=dispatcher,event_prefix_length=7,dispatch_kwargs={'actual_locations':{}})
        self.assertEqual(exported[0]['own_ack_prefix'],[{'old':'own-ACK before capture'}])
        self.assertNotIn('POISON',json.dumps(exported));self.assertNotIn('target_action',json.dumps(exported))
        self.assertEqual(calls[0][0],'WAIT');self.assertEqual(exported[0]['info']['ack_id'],7)
        label=json.loads((out/'teacher_inputs/decision_0000/teacher_label.json').read_text())
        self.assertFalse(label['model_request_sent']);self.assertFalse(label['label_is_model_input'])
        self.assertTrue((out/'teacher_decisions.json').is_file());self.assertFalse((out/'model_decisions.json').exists())
        self.assertEqual(list(out.rglob('inference_request.json')),[]);self.assertEqual(list(out.rglob('inference_response.json')),[])

    def test_moving_clock_rejects_before_export_selection_or_dispatch(self):
        loop,recorder,dispatcher,exported,calls,out=self.bridge(advance_clock=True)
        with self.assertRaisesRegex(RuntimeError,'capture advanced'):loop.choose(tick=20,recorder=recorder,dispatcher=dispatcher,event_prefix_length=7,dispatch_kwargs={})
        self.assertEqual(exported,[]);self.assertEqual(calls,[]);self.assertEqual(loop.decisions,[])

    def recovery_bridge(self,outcome='REJECTED_PRECONDITION',first_success=True):
        loop,recorder,dispatcher,exported,calls,out=self.bridge()
        loop.teacher_perturbation='duplicate_first_supply_once'
        loop.decisions=[dict(index=0,target_action='SUPPLY_INGREDIENT tomato_a')]
        dispatcher.rows=[dict(action='SUPPLY_INGREDIENT tomato_a',outcome='SUCCESS'if first_success else'EXECUTION_FAILED',
                              success=first_success,tick_start=0,tick_end=1,detail='Actual first completion fixture')]
        base_capture=recorder.capture_for_model
        def idle_capture(**kwargs):
            rows=deepcopy(dispatcher.rows);packet=base_capture(**kwargs);dispatcher.rows=rows
            return packet
        recorder.capture_for_model=idle_capture
        def dispatch(action,**kwargs):
            calls.append((action,kwargs))
            if action=='SUPPLY_INGREDIENT tomato_a':
                if outcome!='REJECTED_PRECONDITION':return dict(status=outcome,feedback=None)
                ack=dict(action=action,outcome=outcome,success=False,tick_start=kwargs['tick'],tick_end=kwargs['tick'],detail='Actual fixture source rejection')
                dispatcher.rows.append(ack);return dict(status=outcome,feedback=deepcopy(ack))
            return dict(status='WAIT_STARTED',feedback=None)
        dispatcher.dispatch=dispatch
        return loop,recorder,dispatcher,exported,calls,out

    def test_recovery_mode_is_explicit_and_training_policies_only(self):
        for mode,policy in [('duplicate_first_supply_once','private_dinner_priority_03'),('unknown','private_dinner_priority_01')]:
            with self.subTest(mode=mode,policy=policy),self.assertRaises(ValueError):
                DinnerNativeTeacherLoop(self.base/'unsupported',workflow=None,region_anchors={},native_clock=lambda:0,
                    teacher_perturbation=mode,private_policy=policy)

    def test_cli_rejects_other_controller_or_reference_only_policy_before_gpu(self):
        spec=importlib.util.spec_from_file_location('teacher_reference_cli_boundary',ROOT/'scripts/run_dinner_reference.py')
        cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
        base=['run_dinner_reference.py','--repo','unused','--runtime','unused','--assets','unused','--out','unused',
              '--seed','1','--teacher-perturbation','duplicate_first_supply_once']
        for extra in ([],['--robot-controller','scripted_teacher','--private-policy','private_dinner_priority_03',
                         '--seconds','500','--stove-closeup-qa']):
            with self.subTest(extra=extra),patch.object(sys,'argv',base+extra),self.assertRaisesRegex(ValueError,'training policy01/02'):
                cli.main()

    def test_single_duplicate_uses_real_rejection_then_resumes_teacher_without_input_hint(self):
        loop,recorder,dispatcher,exported,calls,out=self.recovery_bridge()
        loop.choose(tick=20,recorder=recorder,dispatcher=dispatcher,event_prefix_length=7,dispatch_kwargs={})
        self.assertEqual(loop.perturbation_attempts,1);self.assertEqual(calls[0][0],'SUPPLY_INGREDIENT tomato_a')
        label=json.loads((out/'teacher_inputs/decision_0001/teacher_label.json').read_text())
        self.assertTrue(label['is_teacher_perturbation']);self.assertIn('NOT_A_POSITIVE',label['label_source'])
        self.assertNotIn('perturbation',json.dumps(exported[0]));self.assertNotIn('target_action',json.dumps(exported[0]))
        loop.choose(tick=20,recorder=recorder,dispatcher=dispatcher,event_prefix_length=8,dispatch_kwargs={})
        self.assertEqual(calls[1][0],'WAIT');self.assertEqual(loop.perturbation_attempts,1)
        self.assertFalse(loop.decisions[-1]['is_teacher_perturbation'])
        self.assertEqual(exported[1]['own_ack_prefix'][1]['outcome'],'REJECTED_PRECONDITION')

    def test_recovery_missing_first_success_preserves_capture_and_stops_without_dispatch(self):
        loop,recorder,dispatcher,exported,calls,out=self.recovery_bridge(first_success=False)
        with self.assertRaisesRegex(RuntimeError,'first actual'):
            loop.choose(tick=20,recorder=recorder,dispatcher=dispatcher,event_prefix_length=7,dispatch_kwargs={})
        self.assertEqual(calls,[]);self.assertEqual(len(exported),1)
        self.assertFalse(json.loads((out/'teacher_perturbation_failure.json').read_text())['training_eligible'])

    def test_recovery_does_not_fabricate_ack_when_dispatch_did_not_reject(self):
        loop,recorder,dispatcher,exported,calls,out=self.recovery_bridge(outcome='ACCEPTED')
        with self.assertRaisesRegex(RuntimeError,'not actually rejected'):
            loop.choose(tick=20,recorder=recorder,dispatcher=dispatcher,event_prefix_length=7,dispatch_kwargs={})
        self.assertEqual(len(dispatcher.feedback),1)
        self.assertEqual(len(json.loads((out/'teacher_decisions.json').read_text())),2)
        self.assertFalse(json.loads((out/'teacher_perturbation_failure.json').read_text())['training_eligible'])

    def dataset_fixture(self,policy='private_dinner_priority_03',complete=True):
        repo=self.base/'repo';out=repo/'outputs'/('teacher_'+policy[-2:]);out.mkdir(parents=True)
        rows=[]
        for i,action in enumerate(('SUPPLY_INGREDIENT tomato_a','WAIT')):
            sample='teacher_inputs/decision_%04d'%i
            rows.append(dict(index=i,sample=sample,tick=i*2,target_action=action,model_request_sent=False))
            for name,value in [('teacher_label.json',dict(target_action=action,label_is_model_input=False)),
                               ('metadata.json',dict(protocol_version='v3')),('own_ack_prefix.json',[])]:self.save(out/sample/name,value)
        acks=[dict(action=rows[0]['target_action'],outcome='SUCCESS',success=True,tick_start=0,tick_end=2,detail='Native completed')]
        if complete:acks.append(dict(action='WAIT',outcome='WAIT_COMPLETED',success=True,tick_start=2,tick_end=12,detail='One second elapsed'))
        for name,value in [('teacher_decisions.json',rows),('robot_feedback.json',acks),('execution_freeze.json',dict(private_policy=policy)),
            ('owned_cleanup.json',dict(owned_environment_closed=True)),('result.json',dict(private_policy=policy,
             mode='scripted_teacher_native_collection_no_model',model_calls=0,teacher_steps=2,status='complete'if complete else'DECISION_LIMIT',success=complete))]:self.save(out/name,value)
        return repo,out

    def test_dataset_links_successful_native_acks_and_excludes_inflight_without_hiding_failure(self):
        repo,out=self.dataset_fixture(complete=False);manifest=write_teacher_dataset(repo,out);episode=manifest['episodes'][0]
        self.assertFalse(manifest['native_reference_success']);self.assertEqual(episode['status'],'DECISION_LIMIT')
        self.assertEqual(len(episode['samples']),1);self.assertEqual(episode['excluded_samples'][0]['reason'],'INFLIGHT_AT_CUTOFF')
        self.assertEqual(episode['samples'][0]['ack_index'],0);self.assertTrue(episode['samples'][0]['sample_id'].startswith(out.name+'/'))
        self.assertTrue((out/'teacher_inputs/decision_0001/teacher_label.json').is_file())
        self.assertEqual(set(episode['source_files']),{'result.json','execution_freeze.json','teacher_decisions.json','robot_feedback.json','owned_cleanup.json'})

    def test_complete_policy03_is_reference_only_and_actual_policy_mismatch_is_rejected(self):
        repo,out=self.dataset_fixture();manifest=write_teacher_dataset(repo,out);episode=manifest['episodes'][0]
        self.assertTrue(episode['native_reference_success']);self.assertEqual(episode['split'],'heldout')
        self.assertEqual(episode['usage'],'REFERENCE_ONLY_NOT_TRAINING');self.assertEqual(len(episode['samples']),2)
        rows=json.loads((out/'teacher_decisions.json').read_text());self.assertEqual(rows[1]['native_outcome'],'WAIT_COMPLETED')
        self.assertEqual(rows[1]['ack_index'],1)
        result=json.loads((out/'result.json').read_text());result['private_policy']='private_dinner_priority_01';self.save(out/'result.json',result)
        with self.assertRaisesRegex(ValueError,'policy differs'):write_teacher_dataset(repo,out)

    def recovery_dataset_fixture(self,*,outcome='REJECTED_PRECONDITION',complete=True):
        repo,out=self.dataset_fixture(policy='private_dinner_priority_01')
        actions=['SUPPLY_INGREDIENT tomato_a','SUPPLY_INGREDIENT tomato_a','WAIT'];rows=[];acks=[]
        for i,action in enumerate(actions):
            sample='teacher_inputs/decision_%04d'%i;injected=i==1
            rows.append(dict(index=i,sample=sample,tick=i*2,target_action=action,model_request_sent=False,is_teacher_perturbation=injected))
            label=dict(target_action=action,label_is_model_input=False,is_teacher_perturbation=injected)
            self.save(out/sample/'teacher_label.json',label);self.save(out/sample/'metadata.json',dict(protocol_version='v3'));self.save(out/sample/'own_ack_prefix.json',[])
            actual=outcome if injected else'SUCCESS'if i==0 else'WAIT_COMPLETED'
            acks.append(dict(action=action,outcome=actual,success=actual in('SUCCESS','WAIT_COMPLETED'),
                             tick_start=i*2,tick_end=i*2,detail='Actual ACK fixture'))
        for name,value in [('teacher_decisions.json',rows),('robot_feedback.json',acks)]:self.save(out/name,value)
        freeze=json.loads((out/'execution_freeze.json').read_text());freeze['teacher_perturbation']='duplicate_first_supply_once';self.save(out/'execution_freeze.json',freeze)
        result=json.loads((out/'result.json').read_text());result.update(teacher_steps=3,teacher_perturbation='duplicate_first_supply_once',
            teacher_perturbation_attempts=1,success=complete,status='complete'if complete else'DECISION_LIMIT');self.save(out/'result.json',result)
        return repo,out

    def test_recovery_dataset_excludes_duplicate_and_labels_only_actual_success(self):
        repo,out=self.recovery_dataset_fixture();manifest=write_teacher_dataset(repo,out);episode=manifest['episodes'][0]
        self.assertTrue(manifest['training_eligible']);self.assertEqual(episode['perturbation_attempts'],1)
        self.assertEqual([r['teacher_decision_index']for r in episode['samples']],[0,2])
        self.assertEqual(episode['excluded_samples'][0]['reason'],'INJECTED_DUPLICATE_PERTURBATION')
        self.assertEqual(episode['excluded_samples'][0]['native_outcome'],'REJECTED_PRECONDITION')
        self.assertEqual(episode['samples'][1]['ack_index'],2)

    def test_recovery_wrong_outcome_or_incomplete_goal_saves_ineligible_manifest_and_raises(self):
        for outcome,complete in [('SUCCESS',True),('REJECTED_PRECONDITION',False)]:
            with self.subTest(outcome=outcome,complete=complete):
                # Separate fixture roots preserve each rejected attempt.
                original=self.base;self.base=original/('wrong'if complete else'incomplete');self.base.mkdir()
                try:
                    repo,out=self.recovery_dataset_fixture(outcome=outcome,complete=complete)
                    with self.assertRaises(RuntimeError):write_teacher_dataset(repo,out)
                    manifest=json.loads((out/'teacher_dataset.json').read_text())
                    self.assertEqual(manifest['status'],'PERTURBATION_CONTRACT_FAILED');self.assertFalse(manifest['training_eligible'])
                    self.assertTrue(manifest['perturbation_contract_errors']);self.assertTrue((out/'robot_feedback.json').is_file())
                    self.assertNotIn(1,[r['teacher_decision_index']for r in manifest['episodes'][0]['samples']])
                finally:self.base=original


if __name__=='__main__':unittest.main()
