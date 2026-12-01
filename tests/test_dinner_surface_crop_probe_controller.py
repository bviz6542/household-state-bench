"""CPU-only PROBE_ONLY crop validation; no endpoint/model/native launch."""
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import shutil
import types
import unittest
from unittest.mock import patch
import uuid

from household_state_bench import dinner_surface_crop_probe as probe
from household_state_bench.dinner_stove_crop import build_crop_probe_sample
from household_state_bench.dinner_qwen_policy import digest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('crop_controller_under_test', ROOT/'scripts/run_dinner_surface_crop_probe.py')
RUNNER = importlib.util.module_from_spec(spec); spec.loader.exec_module(RUNNER)
SHARED = RUNNER.load_shared()


class CropProbeControllerTests(unittest.TestCase):
    def setUp(self):
        self.base=ROOT/'build/dinner-surface-crop-controller-tests'/uuid.uuid4().hex
        self.base.mkdir(parents=True)

    def sample(self):
        from PIL import Image, ImageDraw
        source=self.base/'original';source.mkdir()
        stove=Image.new('RGB',(600,600),'orange');ImageDraw.Draw(stove).ellipse((280,280,300,300),fill='green')
        canvas=Image.new('RGB',(1200,800),'black');canvas.paste(stove,(600,100));canvas.save(source/'model_bird.png')
        rows=[]
        for view,name,color in [('bird','model_bird.png',None),('human','human.png','green'),('robot','robot.png','blue')]:
            if color:Image.new('RGB',(128,128),color).save(source/name)
            rows.append(dict(view=view,path=name,sha256=digest((source/name).read_bytes()),tick=7))
        buf=io.BytesIO();stove.save(buf,format='PNG');ss=digest(buf.getvalue())
        native=[dict(view=v,path=v+'.png',sha256='0'*64)for v in ('bird','human','robot')]
        native.append(dict(view='stove',path='stove.png',sha256=ss,width=600,height=600,tick=7,
                           native_time_seconds=.7,frame_id=8,rgb_pixel_sha256=digest(stove.tobytes())))
        metadata=dict(schema='dinner_model_input_sample_v2',scenario_id='dinner_preparation_v4',protocol_version='v2',
            condition='identity_captioned',native_source_count=4,tick=7,native_time_seconds=.7,frame_id=8,
            viewer_progress_in_model_inputs=False,future_human_plan_included=False,model_image_order=['bird','human','robot'],
            model_images=rows,raw_images=native,native_source_cameras={v:{}for v in ('bird','human','robot','stove')},
            composition=dict(schema='dinner_overview_stove_composite_v2',canvas_size=[1200,800],single_projection=False,
                composite_sha256=rows[0]['sha256'],panes=[dict(source_view='bird',destination_rect=[0,175,600,450]),
                    dict(source_view='stove',destination_rect=[600,100,600,600],source_sha256=ss,resampling='NONE',
                         affine=[[1,0,600],[0,1,100],[0,0,1]])]),private_policy='SECRET_POLICY_NOT_INPUT')
        (source/'metadata.json').write_text(json.dumps(metadata),encoding='utf-8')
        out=self.base/'crop';build_crop_probe_sample(out,source)
        return out

    def test_physical_payload_only_and_whole_crop_reconstruction(self):
        sample=self.sample()
        with patch('urllib.request.urlopen',side_effect=AssertionError('No model/network')):
            payload,binding=probe.build_probe_request(sample)
        self.assertEqual(payload['messages'][0]['content'][-1],dict(type='text',text=probe.PHYSICAL_QUESTION))
        self.assertEqual(len(payload['messages'][0]['content']),4)
        self.assertEqual(payload['max_tokens'],32);self.assertEqual(binding['image_count'],3)
        self.assertTrue(binding['probe_only']);self.assertTrue(binding['original_pixel_transform_verified'])
        self.assertEqual(len(binding['source_files']),7)
        self.assertNotIn('SECRET_POLICY',json.dumps(payload));self.assertNotIn(str(sample),json.dumps(payload))

    def test_coherently_rehashed_outside_pane_mutation_rejected(self):
        from PIL import Image
        sample=self.sample();m=RUNNER.read(sample/'metadata.json')
        with Image.open(sample/'model_bird.png')as image:
            image.putpixel((5,5),(0,200,0));image.save(sample/'model_bird.png')
        m['model_images'][0]['sha256']=digest((sample/'model_bird.png').read_bytes())
        (sample/'metadata.json').write_text(json.dumps(m),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'outside-pane'):
            probe.build_probe_request(sample)

    def test_source_schema_affine_and_original_tracking_are_strict(self):
        sample=self.sample();m=RUNNER.read(sample/'metadata.json')
        changed=deepcopy(m);changed['schema']='dinner_model_input_sample_v2'
        (sample/'metadata.json').write_text(json.dumps(changed),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'PROBE_ONLY'):probe.build_probe_request(sample)
        changed=deepcopy(m);changed['transform']['scale']=2
        (sample/'metadata.json').write_text(json.dumps(changed),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'transform'):probe.build_probe_request(sample)
        (sample/'metadata.json').write_text(json.dumps(m),encoding='utf-8')
        (sample/'human.png').write_bytes((sample/'robot.png').read_bytes())
        with self.assertRaisesRegex(ValueError,'hash'):probe.build_probe_request(sample)

    def test_question_decode_and_output_format_remain_frozen(self):
        sample=self.sample()
        for kwargs in [dict(max_tokens=192),dict(question=probe.PHYSICAL_QUESTION+'\nAct now'),dict(served_model='other')]:
            with self.assertRaises(ValueError):probe.build_probe_request(sample,**kwargs)
        with self.assertRaises(ValueError):probe.parse_surface('```SMOOTH_SURFACE```')
        self.assertEqual(probe.parse_surface(' SMOOTH_SURFACE\n'),'SMOOTH_SURFACE')

    def test_optional_all_four_actual_packets_prepare_with_frozen_new_manifest(self):
        plan_path=ROOT/'configs/dinner_surface_crop_probe_v1.plan.json';plan=RUNNER.read(plan_path)
        sources=[ROOT/c['local_source_dir']for c in plan['cases']]
        if not any(p.exists()for p in sources):
            self.skipTest('All four external crop packets are absent; no fake real-data claim')
        self.assertTrue(all(p.is_dir()for p in sources),'Partial external crop packet set is an error')
        repo=self.base/'real-source-repo'
        for case,source in zip(plan['cases'],sources):
            target=repo/case['sample_dir'];target.mkdir(parents=True)
            for name in ['metadata.json','original_metadata.json','source_model_bird.png','source_stove_pane.png',
                         'model_bird.png','human.png','robot.png']:
                self.assertTrue((source/name).is_file(),'Partial external sample missing '+str(source/name))
                shutil.copyfile(source/name,target/name)
        annotation=dict(schema='dinner_surface_crop_probe_annotations_v1',status='FROZEN_BEFORE_QUERY',
            model_requests=0,plan_sha256=RUNNER.sha(plan_path),cases=[dict(case_id=c['case_id'],
                scorable=c['assistant_reference']['scorable'],reference=c['assistant_reference']['reference'],
                metadata_sha256=c['metadata_sha256'],image_sha256=c['image_sha256'])for c in plan['cases']])
        ap=self.base/'fixture_new_annotations.json';ap.write_text(json.dumps(annotation),encoding='utf-8')
        config=dict(plan=str(plan_path),plan_sha256=RUNNER.sha(plan_path),annotations=str(ap),annotations_sha256=RUNNER.sha(ap),
            previous_plan=str(ROOT/'configs/dinner_surface_probe_v1.plan.json'),
            previous_annotations=str(ROOT/'configs/dinner_surface_probe_v1.annotations.json'))
        with patch('urllib.request.urlopen',side_effect=AssertionError('No model/network')):
            inputs=RUNNER.prepare_inputs(config,probe,types.SimpleNamespace(MODEL=probe.MODEL_ID,REVISION=probe.MODEL_REVISION),repo=repo,shared=SHARED)
        self.assertEqual([c['case_id']for c in inputs['prepared']],RUNNER.CASE_IDS)
        self.assertEqual(len(inputs['frozen']),32)
        changed=RUNNER.read(ap);changed['cases'][0]['image_sha256'][0]='0'*64
        ap.write_text(json.dumps(changed),encoding='utf-8');config['annotations_sha256']=RUNNER.sha(ap)
        with self.assertRaisesRegex(RuntimeError,'annotation/PNG'):
            RUNNER.prepare_inputs(config,probe,types.SimpleNamespace(MODEL=probe.MODEL_ID,REVISION=probe.MODEL_REVISION),repo=repo,shared=SHARED)

    def test_processor_review_is_separate_pinned_gate(self):
        from PIL import Image
        hashes=['1'*64,'2'*64,'3'*64]
        prepared=dict(prepared=[dict(case_id=cid,images=[dict(sha256=h,size=[128,128])for h in hashes],
            input_binding=dict(metadata_sha256='a'*64))for cid in RUNNER.CASE_IDS])
        samples=[]
        for cid in RUNNER.CASE_IDS:
            images=[]
            for view,h in zip(('bird','human','robot'),hashes):
                name=cid+'_'+view+'.png';Image.new('RGB',(256,256),'orange').save(self.base/name)
                images.append(dict(view=view,input_sha256=h,input_size=[128,128],image_grid_thw=[1,16,16],
                    actual_processed_size=[256,256],preview_path=name,preview_sha256=RUNNER.sha(self.base/name)))
            samples.append(dict(case_id=cid,metadata_sha256='a'*64,images=images,probe_only=True,task_trial=False))
        raw=dict(schema='dinner_surface_crop_actual_processor_qa_v1',status='PIXELS_EXPORTED_REVIEW_PENDING',
            plan_sha256='4'*64,model_requests=0,model_weights_loaded=False,training_steps=0,native_rollouts=0,
            processor_class='Qwen2VLImageProcessor',processor_source_sha256='7'*64,patch_size=16,
            temporal_patch_size=2,merge_size=2,min_pixels=65536,max_pixels=1048576,samples=samples)
        raw_path=self.base/'raw_processor.json';raw_path.write_text(json.dumps(raw),encoding='utf-8')
        receipt=dict(schema='dinner_surface_crop_processor_qa_v1',status='PASS',plan_sha256='4'*64,
            model_requests=0,weights_loaded=False,verifier_source_sha256='5'*64,inverse_helper_source_sha256='6'*64,
            processor_class='Qwen2VLImageProcessor',processor_source_sha256='7'*64,raw_processor_report_sha256=RUNNER.sha(raw_path),
            cases=[dict(case_id=cid,input_image_sha256=hashes,image_groups=3)for cid in RUNNER.CASE_IDS])
        rp=self.base/'review.json';rp.write_text(json.dumps(receipt),encoding='utf-8')
        config=dict(processor_preview=str(rp),processor_preview_sha256=RUNNER.sha(rp),plan_sha256='4'*64,
                    processor_raw_report=str(raw_path),processor_raw_report_sha256=RUNNER.sha(raw_path),
                    source_pins={'scripts/verify_dinner_surface_crop_processor.py':'5'*64,
                                 'scripts/verify_dinner_composite_processor.py':'6'*64})
        self.assertEqual(len(RUNNER.processor_gate(config,prepared)),14)
        broken=dict(config,source_pins=dict(config['source_pins'],**{'scripts/verify_dinner_composite_processor.py':'8'*64}))
        with self.assertRaisesRegex(RuntimeError,'inverse helper'):RUNNER.processor_gate(broken,prepared)
        receipt['status']='PIXELS_EXPORTED_REVIEW_PENDING';rp.write_text(json.dumps(receipt),encoding='utf-8')
        config['processor_preview_sha256']=RUNNER.sha(rp)
        with self.assertRaisesRegex(RuntimeError,'review PASS'):RUNNER.processor_gate(config,prepared)

    def test_source_closure_requires_new_helper_and_verifier(self):
        self.assertIn('src/household_state_bench/dinner_surface_crop_probe.py',RUNNER.SOURCE_FILES)
        self.assertIn('scripts/run_dinner_surface_probe.py',RUNNER.SOURCE_FILES)
        self.assertIn('scripts/verify_dinner_surface_crop_processor.py',RUNNER.SOURCE_FILES)
        self.assertIn('scripts/verify_dinner_composite_processor.py',RUNNER.SOURCE_FILES)
        with self.assertRaises(RuntimeError):RUNNER.source_gate(ROOT,{})


if __name__=='__main__':unittest.main()
