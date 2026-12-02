"""CPU request-freeze/192-token boundaries; no model, native or processes."""
import base64
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import uuid

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('full_ack_probe_controller_tests',ROOT/'scripts/run_dinner_full_own_ack_probe.py')
CTRL=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(CTRL)
SHARED=CTRL.load_shared()
NAMES=('metadata.json','model_bird.png','human.png','robot.png','prompt.txt','own_ack_prefix.json',
    'inference_request.json','inference_response.json','decision.json')+tuple('source_v2/'+name for name in
    ('bird.png','human.png','robot.png','stove.png','model_bird.png','prompt.txt','own_ack_prefix.json','metadata.json'))


class FullOwnAckControllerTests(unittest.TestCase):
    def setUp(self):
        self.base=ROOT/'build/full-own-ack-controller-tests'/uuid.uuid4().hex;self.base.mkdir(parents=True)
        self.addCleanup(lambda:shutil.rmtree(self.base))

    def save(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),encoding='utf8');return path

    def test_condition_labels_keep_default_and_reject_unknown_before_any_lifetime(self):
        self.assertIn('full-own-ACK',CTRL.condition_scope())
        self.assertIn('last-eight-ACK',CTRL.condition_scope('ack_semantics_v1'))
        self.assertEqual(set(CTRL.CONDITION_SCOPES),{'full_own_ack_v1','ack_semantics_v1'})
        for label in('native_v4','full_own_ack_v2','',None,True,[]):
            with self.subTest(label=label),self.assertRaisesRegex(RuntimeError,'Unknown counterfactual'):
                CTRL.run_group(None,None,None,None,None,None,None,None,condition_name=label)

    def fixture(self):
        repo=self.base/'repo';repo.mkdir();packets={};cases=[]
        png=b'\x89PNG\r\n\x1a\n'+b'\x00\x00\x00\rIHDR'+struct.pack('>II',1200,800)+b'CPU header fixture'
        for case_id,count in zip(CTRL.CASE_IDS,CTRL.PREFIX_COUNTS):
            sample=repo/'outputs/original'/case_id;sample.mkdir(parents=True)
            for name in NAMES:
                path=sample/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(png if name.endswith('.png')else b'{}')
            self.save(sample/'inference_response.json',dict(prompt_token_ids=[1,2],choices=[{'token_ids':[3]}]))
            content=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(png).decode('ascii')))for _ in range(3)]
            content.append(dict(type='text',text='original mission + original static menu + FULL OWN ACK ONLY'))
            payload=dict(model='qwen3.8-27b',messages=[dict(role='user',content=content)],temperature=0,top_p=1,
                repetition_penalty=1,max_tokens=192,return_token_ids=True,chat_template_kwargs={'enable_thinking':False})
            files={name:SHARED.sha(sample/name)for name in NAMES};ih=hashlib.sha256(png).hexdigest()
            binding=dict(probe_only=True,max_tokens=192,static_action_count=12,source_files=files,metadata_sha256=files['metadata.json'],
                original_request_sha256=files['inference_request.json'],original_response_sha256=files['inference_response.json'],
                image_sha256=[ih]*3,own_ack_prefix_sha256=files['own_ack_prefix.json'],own_ack_prefix_count=count,full_window_count=count,original_window_count=8)
            case=dict(case_id=case_id,sample_dir=sample.relative_to(repo).as_posix(),counterfactual_request_sha256=hashlib.sha256(CTRL.request_bytes(payload)).hexdigest(),
                **{k:binding[k]for k in('source_files','metadata_sha256','original_request_sha256','original_response_sha256','image_sha256','own_ack_prefix_sha256','own_ack_prefix_count')})
            cases.append(case);packets[str(sample)]=(payload,binding)
        plan=self.save(repo/'draft.json',dict(schema='dinner_full_own_ack_counterfactual_probe_plan_v1',status='DRAFT_PENDING_COMPLETE_ORIGINAL_SOURCE_BINDING',
            condition='PROBE_ONLY_FULL_PREQUERY_OWN_ACK_PREFIX',generation=CTRL.GENERATION,model=dict(repo_id='MODEL',revision='REV',served_model='qwen3.8-27b')))
        manifest=self.save(repo/'frozen.json',dict(schema='dinner_full_own_ack_probe_frozen_v1',status='FROZEN_BEFORE_QUERY',draft_plan_sha256=SHARED.sha(plan),cases=cases))
        config=dict(draft_plan=str(plan),draft_plan_sha256=SHARED.sha(plan),frozen_manifest=str(manifest),frozen_manifest_sha256=SHARED.sha(manifest))
        probe=SimpleNamespace(SERVED_MODEL='qwen3.8-27b',build_probe_request=lambda sample:deepcopy(packets[str(sample)]))
        return repo,config,probe,SimpleNamespace(MODEL='MODEL',REVISION='REV'),manifest

    def response(self,text,images,completion_tokens=1):
        return dict(model='qwen3.8-27b',choices=[dict(message={'role':'assistant','content':text},token_ids=list(range(completion_tokens)),finish_reason='stop')],
            prompt_token_ids=[248056,1,248056,1,248056],processor_metadata=dict(image_grid_thw=[[1,2,2]]*3,images=images))

    def parse(self,text):
        if text=='WAIT':return dict(text=text,verb='WAIT',object_id=None)
        if text=='SERVE_POT':return dict(text=text,verb='SERVE_POT',object_id=None)
        raise ValueError('strict twelve-action parser')

    def test_both_exact_http_bodies_are_frozen_before_first_single_attempt(self):
        self.assertTrue(SHARED.SOURCE_FILES<=CTRL.SOURCE_FILES)
        repo,config,probe,helper,_=self.fixture();inputs=CTRL.prepare_inputs(config,probe,helper,repo,SHARED)
        out=self.base/'answers';out.mkdir();CTRL.freeze_requests(inputs,out,SHARED);calls=[]
        def query(raw):
            for case in inputs['prepared']:
                path=out/case['case_id']/'inference_request.json'
                self.assertEqual(path.read_bytes(),case['request_raw']);self.assertIn(str(path.resolve()),inputs['frozen'])
            i=len(calls);self.assertEqual(raw,inputs['prepared'][i]['request_raw']);calls.append(raw)
            return CTRL.request_bytes(self.response(['WAIT','```SERVE_POT```'][i],inputs['prepared'][i]['images'],64))
        rows=CTRL.run_queries(inputs['prepared'],out,query,self.parse,Mock(),SHARED)
        self.assertEqual(len(calls),2);self.assertEqual(rows[0]['format_status'],'VALID_ACTION')
        self.assertEqual(rows[1]['format_status'],'FORMAT_ERROR');self.assertEqual(rows[1]['raw_text'],'```SERVE_POT```')
        self.assertTrue(all(not r['native_action_dispatched']and not r['task_success_scored']and not r['output_repaired']for r in rows))

    def test_manifest_changed_new_request_or_prefix_hash_cannot_query(self):
        repo,config,probe,helper,path=self.fixture();manifest=SHARED.read(path)
        manifest['cases'][0]['counterfactual_request_sha256']='0'*64;self.save(path,manifest);config['frozen_manifest_sha256']=SHARED.sha(path)
        with self.assertRaisesRegex(RuntimeError,'counterfactual request bytes'):CTRL.prepare_inputs(config,probe,helper,repo,SHARED)
        manifest['cases'][0]['source_files']['own_ack_prefix.json']='0'*64;self.save(path,manifest);config['frozen_manifest_sha256']=SHARED.sha(path)
        with self.assertRaisesRegex(RuntimeError,'17-file'):CTRL.prepare_inputs(config,probe,helper,repo,SHARED)

    def test_response_boundary_uses192_not32_and_verifies_exact_three_images(self):
        images=[dict(sha256='a'*64,size=[1200,800])]*3
        _,meta=CTRL.response_text(self.response('WAIT',images,192),images);self.assertEqual(meta['completion_token_count'],192)
        for bad in(self.response('WAIT',images,193),dict(self.response('WAIT',images),prompt_token_ids=[248056]),self.response('WAIT',[],1)):
            with self.assertRaises(RuntimeError):CTRL.response_text(bad,images)

    def test_query_failure_is_recorded_once_without_repair_retry_or_native_dispatch(self):
        repo,config,probe,helper,_=self.fixture();inputs=CTRL.prepare_inputs(config,probe,helper,repo,SHARED)
        out=self.base/'failure';out.mkdir();CTRL.freeze_requests(inputs,out,SHARED);calls=[]
        def query(raw):
            calls.append(raw)
            if len(calls)==1:raise OSError('one failed request')
            return CTRL.request_bytes(self.response('SERVE_POT',inputs['prepared'][1]['images']))
        rows=CTRL.run_queries(inputs['prepared'],out,query,self.parse,Mock(),SHARED)
        self.assertEqual(len(calls),2);self.assertEqual([r['status']for r in rows],['INFERENCE_ERROR','RESPONSE_RECEIVED'])
        self.assertFalse((out/'case01/inference_response.json').exists());self.assertEqual(rows[1]['action_pattern'],'SERVE_POT')
        self.assertTrue(all(not r['native_preconditions_scored']for r in rows))

    def test_exited_owned_server_never_allows_a_replacement_endpoint_query(self):
        server=SimpleNamespace(pid=101,poll=Mock(return_value=0));helper=SimpleNamespace(process=Mock())
        with self.assertRaisesRegex(RuntimeError,'exited.*never query or adopt'):
            CTRL.verify_owned_server(server,{'pid':101},helper)
        helper.process.assert_not_called()
        server.poll.return_value=None;helper.process.return_value={'pid':101,'start_tick':999}
        with self.assertRaisesRegex(RuntimeError,'PID/start-tick/argv changed'):
            CTRL.verify_owned_server(server,{'pid':101,'start_tick':100},helper)

    def test_post_http_owned_server_death_preserves_raw_but_never_accepts_action(self):
        repo,config,probe,helper,_=self.fixture();inputs=CTRL.prepare_inputs(config,probe,helper,repo,SHARED)
        out=self.base/'dead_after_query';out.mkdir();CTRL.freeze_requests(inputs,out,SHARED)
        identity={'pid':101,'start_tick':200,'argv':['owned_server']}
        server=SimpleNamespace(pid=101,poll=Mock(side_effect=[None,0,0]));owner=SimpleNamespace(process=Mock(return_value=identity))
        query=Mock(return_value=CTRL.request_bytes(self.response('SERVE_POT',inputs['prepared'][0]['images'])))
        parse=Mock(side_effect=self.parse);rows=[]
        with self.assertRaisesRegex(RuntimeError,'exited.*never query or adopt'):
            CTRL.run_queries(inputs['prepared'],out,query,parse,lambda:CTRL.verify_owned_server(server,identity,owner),SHARED,rows)
        query.assert_called_once();parse.assert_not_called();self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['status'],'INFERENCE_ERROR');self.assertNotIn('parsed_action',rows[0])
        self.assertTrue((out/'case01/inference_response.json').is_file())
        self.assertFalse((out/'case02/inference_response.json').exists())

    def test_optional_real_two_source_packets_and_frozen_manifest(self):
        manifest_path=ROOT/'configs/dinner_full_own_ack_probe_v1.frozen.json'
        locals_=[ROOT/'build/dinner-reference/full-own-ack-probe-v1/original'/case_id for case_id in CTRL.CASE_IDS]
        required=[source/name for source in locals_ for name in NAMES]
        if not any(p.exists()or p.is_symlink()for p in required):self.skipTest('All34 external original files absent; no fake real-data claim')
        self.assertFalse([str(p)for p in required if not p.is_file()],'Partial full-own-ACK source fixture')
        self.assertTrue(manifest_path.is_file(),'Real source packets exist but frozen manifest is missing')
        sys.path.insert(0,str(ROOT/'src'))
        from household_state_bench import dinner_full_own_ack_probe as probe
        manifest=SHARED.read(manifest_path);repo=self.base/'actual_repo';repo.mkdir()
        for case,source in zip(manifest['cases'],locals_):
            target=repo/case['sample_dir'];target.mkdir(parents=True)
            for name in NAMES:
                path=target/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/name,path)
        draft=ROOT/'configs/dinner_full_own_ack_probe_v1.plan.json'
        config=dict(draft_plan=str(draft),draft_plan_sha256=SHARED.sha(draft),frozen_manifest=str(manifest_path),frozen_manifest_sha256=SHARED.sha(manifest_path))
        inputs=CTRL.prepare_inputs(config,probe,SimpleNamespace(MODEL=probe.MODEL_ID,REVISION=probe.MODEL_REVISION),repo,SHARED)
        self.assertEqual(len(inputs['prepared']),2);self.assertEqual([r['input_binding']['full_window_count']for r in inputs['prepared']],[51,63])
        self.assertEqual([hashlib.sha256(r['request_raw']).hexdigest()for r in inputs['prepared']],[c['counterfactual_request_sha256']for c in manifest['cases']])


if __name__=='__main__':unittest.main()
