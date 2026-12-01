"""Teacher capture/label/real-ACK contract without Habitat or a model."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest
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


if __name__=='__main__':unittest.main()
