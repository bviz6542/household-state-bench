"""CPU format/provenance/controller boundaries; no process or model launch."""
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
SPEC=importlib.util.spec_from_file_location('dinner_surface_controller_tests',ROOT/'scripts/run_dinner_surface_probe.py')
CTRL=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(CTRL)
LABELS=('PIECES_VISIBLE','SMOOTH_SURFACE','NOT_VISIBLE','UNKNOWN')


class SurfaceControllerTests(unittest.TestCase):
    def setUp(self):
        self.base=ROOT/'build/dinner-surface-controller-tests'/uuid.uuid4().hex;self.base.mkdir(parents=True)
        self.addCleanup(lambda:shutil.rmtree(self.base))

    def save(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),encoding='utf8');return path

    def fixture(self):
        repo=self.base/'repo';repo.mkdir();rows=[]
        raw=b'\x89PNG\r\n\x1a\n'+b'\x00\x00\x00\rIHDR'+struct.pack('>II',1200,800)+b'CPU header fixture'
        ih=hashlib.sha256(raw).hexdigest()
        for case_id in CTRL.CASE_IDS:
            sample=repo/'outputs/original'/case_id;sample.mkdir(parents=True)
            for name in('model_bird.png','human.png','robot.png'):(sample/name).write_bytes(raw)
            metadata=self.save(sample/'metadata.json',{'secret_future':'DO_NOT_SEND','source_phase':'PRIVATE'})
            rows.append(dict(case_id=case_id,sample_dir=sample.relative_to(repo).as_posix(),metadata_sha256=CTRL.sha(metadata),image_sha256=[ih]*3,
                assistant_reference={'reference':'SMOOTH_SURFACE','rationale':'PRIVATE'}))
        question='Return exactly one physical surface label.'
        plan=self.save(repo/'plan.json',dict(schema='dinner_surface_probe_plan_v1',status='PROSPECTIVE_NOT_RUN',question=question,max_tokens=32,
            model=dict(repo_id='MODEL',revision='REV',served_model='qwen3.8-27b'),generation=dict(temperature=0,top_p=1,repetition_penalty=1,enable_thinking=False,max_tokens=32,
                exact_image_count=3,required_image_groups=3,queries_per_case=1,retries=0,output_repairs=0),cases=rows))
        annotation=self.save(repo/'annotations.json',dict(status='FROZEN_BEFORE_QUERY',model_requests=0,plan_sha256=CTRL.sha(plan),
            cases=[dict(case_id=r['case_id'],image_sha256=r['image_sha256'],scorable=True,reference='SMOOTH_SURFACE',rationale='PRIVATE')for r in rows]))
        def builder(sample,**kwargs):
            content=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode((sample/name).read_bytes()).decode('ascii')))for name in('model_bird.png','human.png','robot.png')]
            content.append(dict(type='text',text=kwargs['question']))
            return dict(model='qwen3.8-27b',messages=[dict(role='user',content=content)],max_tokens=32),{'metadata_sha256':CTRL.sha(sample/'metadata.json')}
        probe=SimpleNamespace(PHYSICAL_QUESTION=question,SERVED_MODEL='qwen3.8-27b',SURFACE_LABELS=LABELS,build_probe_request=builder)
        config=dict(plan=str(plan),plan_sha256=CTRL.sha(plan),annotations=str(annotation),annotations_sha256=CTRL.sha(annotation))
        return repo,config,probe,SimpleNamespace(MODEL='MODEL',REVISION='REV'),annotation,plan

    def test_frozen_four_image_inputs_keep_annotation_metadata_and_paths_out_of_payload(self):
        repo,config,probe,helper,annotation,plan=self.fixture()
        inputs=CTRL.prepare_inputs(config,probe,helper,repo)
        self.assertEqual(len(inputs['prepared']),4);self.assertEqual(len(inputs['frozen']),18)
        for case in inputs['prepared']:
            texts=[r['text']for r in case['payload']['messages'][0]['content']if r['type']=='text']
            self.assertEqual(texts,[probe.PHYSICAL_QUESTION])
            wire=json.dumps(case['payload'])
            for forbidden in('PRIVATE','DO_NOT_SEND','source_phase','assistant_reference',str(repo)):
                self.assertNotIn(forbidden,wire)

    def test_changed_annotation_or_original_image_fails_before_queries(self):
        repo,config,probe,helper,annotation,plan=self.fixture()
        value=CTRL.read(annotation);value['cases'][0]['image_sha256'][0]='0'*64
        self.save(annotation,value);config['annotations_sha256']=CTRL.sha(annotation)
        with self.assertRaisesRegex(RuntimeError,'SHA binding differs'):CTRL.prepare_inputs(config,probe,helper,repo)
        value['cases'][0]['image_sha256'][0]=CTRL.read(plan)['cases'][0]['image_sha256'][0]
        self.save(annotation,value);config['annotations_sha256']=CTRL.sha(annotation)
        (repo/'outputs/original/case01/human.png').write_bytes(b'changed')
        with self.assertRaises(Exception):CTRL.prepare_inputs(config,probe,helper,repo)

    def response(self,label,images):
        return dict(model='qwen3.8-27b',choices=[dict(message={'role':'assistant','content':label},token_ids=[10],finish_reason='stop')],
            prompt_token_ids=[248056,12,248056,12,248056],processor_metadata={'image_grid_thw':[[1,2,2]]*3,'images':images})

    def test_actual_response_must_attest_three_exact_images_and_real_token_ids(self):
        images=[dict(sha256='a'*64,size=[1200,800])]*3;response=self.response('UNKNOWN',images)
        raw,meta=CTRL.response_text(response,images);self.assertEqual(raw,'UNKNOWN');self.assertEqual(meta['image_groups'],3)
        for mutate in(lambda r:r.update(prompt_token_ids=[248056]),lambda r:r['choices'][0].update(token_ids=list(range(33))),
            lambda r:r['processor_metadata'].update(images=[])):
            bad=deepcopy(response);mutate(bad)
            with self.assertRaises(RuntimeError):CTRL.response_text(bad,images)

    def test_four_once_queries_preserve_format_error_unknown_and_query_error_without_repair(self):
        images=[dict(sha256='a'*64,size=[1200,800])]*3
        prepared=[dict(case_id=case_id,payload={'max_tokens':32},images=images,input_binding={'frozen':True})for case_id in CTRL.CASE_IDS]
        calls=[]
        def query(payload):
            i=len(calls);calls.append(payload)
            if i==3:raise OSError('single query failed')
            return self.response(['PIECES_VISIBLE','```SMOOTH_SURFACE```','UNKNOWN'][i],images)
        def parse(raw):
            if raw not in LABELS:raise ValueError('strict label only')
            return raw
        before=Mock();out=self.base/'answers';out.mkdir()
        rows=CTRL.run_queries(prepared,out,query,parse,before)
        self.assertEqual(len(calls),4);self.assertEqual(before.call_count,4);self.assertEqual(len(rows),4)
        self.assertEqual([r.get('format_status')for r in rows],['VALID_LABEL','FORMAT_ERROR','VALID_LABEL',None])
        self.assertTrue(rows[2]['unknown']);self.assertEqual(rows[3]['status'],'INFERENCE_ERROR')
        self.assertEqual(rows[1]['raw_text'],'```SMOOTH_SURFACE```')
        self.assertTrue(all(not r['task_trial']and not r['output_repaired']for r in rows))
        self.assertFalse(any((out/r['case_id']/'own_ack_prefix.json').exists()for r in rows))

    def test_actual_frozen_plan_and_twelve_original_pngs_pass_real_builder(self):
        sys.path.insert(0,str(ROOT/'src'))
        from household_state_bench import dinner_surface_probe as probe
        plan_path=ROOT/'configs/dinner_surface_probe_v1.plan.json';plan=CTRL.read(plan_path)
        required=[ROOT/case['local_source_dir']/name for case in plan['cases']
            for name in('metadata.json','model_bird.png','human.png','robot.png')]
        if not any(path.exists()or path.is_symlink()for path in required):
            self.skipTest('External native media unavailable in fresh clone: all 16 source files are absent')
        missing=[str(path)for path in required if not path.is_file()]
        self.assertFalse(missing,'Partial external native media fixture; missing required files: '+', '.join(missing))
        repo=self.base/'actual_repo';repo.mkdir()
        annotations=[]
        for case in plan['cases']:
            source=ROOT/case['local_source_dir'];target=repo/case['sample_dir'];target.mkdir(parents=True)
            for name in('metadata.json','model_bird.png','human.png','robot.png'):
                shutil.copyfile(source/name,target/name)
            annotations.append(dict(case_id=case['case_id'],image_sha256=case['image_sha256'],**case['assistant_reference']))
        ap=self.save(repo/'annotations.frozen.json',dict(status='FROZEN_BEFORE_QUERY',model_requests=0,
            plan_sha256=CTRL.sha(plan_path),cases=annotations))
        config=dict(plan=str(plan_path),plan_sha256=CTRL.sha(plan_path),annotations=str(ap),annotations_sha256=CTRL.sha(ap))
        helper=SimpleNamespace(MODEL=probe.MODEL_ID,REVISION=probe.MODEL_REVISION)
        inputs=CTRL.prepare_inputs(config,probe,helper,repo)
        self.assertEqual([r['case_id']for r in inputs['prepared']],CTRL.CASE_IDS)
        for row,case in zip(inputs['prepared'],plan['cases']):
            self.assertEqual([i['sha256']for i in row['images']],case['image_sha256'])
            self.assertEqual(row['input_binding']['metadata_sha256'],case['metadata_sha256'])
            content=row['payload']['messages'][0]['content']
            self.assertEqual([c['text']for c in content if c['type']=='text'],[probe.PHYSICAL_QUESTION])
            self.assertEqual(row['payload']['max_tokens'],32)
            self.assertNotIn(case['sample_dir'],json.dumps(row['payload']))


if __name__=='__main__':unittest.main()
