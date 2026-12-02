"""Native v3 crop/input/version checks; CPU doubles, not model/native results."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import uuid

from household_state_bench.dinner_native_crop_input import export_dinner_native_crop_input
from household_state_bench.dinner_qwen_policy import action_catalog, build_request, digest, load_inference_protocol, protocol_path
from household_state_bench.dinner_native_model import DinnerNativeModelLoop
from household_state_bench.dinner_composite_input import export_dinner_composite_input

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('native_v3_controller_tests',ROOT/'scripts/run_dinner_qwen_pilot.py')
CTRL=importlib.util.module_from_spec(spec);spec.loader.exec_module(CTRL)


class NativeDinnerCropTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image,ImageDraw
        self.base=ROOT/'build/dinner-native-crop-tests'/uuid.uuid4().hex;self.base.mkdir(parents=True)
        matrix=[[1.,0,0,0],[0,1.,0,0],[0,0,1.,0],[0,0,0,1.]]
        self.frames=dict(bird=Image.new('RGB',(1200,900),'red'),human=Image.new('RGB',(128,128),'green'),robot=Image.new('RGB',(128,128),'blue'))
        self.capture=dict(frames=self.frames,cameras={v:dict(view=deepcopy(matrix),projection=deepcopy(matrix),width=f.width,height=f.height)for v,f in self.frames.items()},identity_positions=[dict(key='meal_pot',world_point=[.2,.1,0.])])
        self.info=dict(tick=7,native_time_seconds=.7,frame_id=8,ack_id=12,same_simulation_tick=True,simulation_advanced=False,view_ticks={v:7 for v in self.frames},view_native_times={v:.7 for v in self.frames})
        image=Image.new('RGB',(600,600),'orange');ImageDraw.Draw(image).ellipse((280,280,300,300),fill='green')
        self.stove=dict(frame=image,camera=dict(view=deepcopy(matrix),projection=deepcopy(matrix),width=600,height=600),tick=7,native_time_seconds=.7,frame_id=8)
        keys=['fridge','input_counter','sink','chopping_board','stove','cupboard','dining_table']
        self.anchors=dict(zip(keys,[[-.75,.7,0],[-.25,.7,0],[.25,.7,0],[.75,.7,0],[-.65,-.65,0],[0,-.65,0],[.65,-.65,0]]))
        self.out=self.base/'sample'

    def export(self):
        return export_dinner_native_crop_input(self.out,self.capture,self.info,region_anchors=self.anchors,own_ack_prefix=[],stove_capture=self.stove)

    def test_live_v3_preserves_four_raw_sources_and_current_ack_and_action_contract(self):
        from PIL import Image
        self.export();m=json.loads((self.out/'metadata.json').read_text(encoding='utf-8'))
        self.assertEqual(m['schema'],'dinner_model_input_sample_v3');self.assertFalse(m['probe_only'])
        self.assertEqual(len(m['raw_images']),4)
        for v in ('bird','human','robot','stove'):self.assertTrue((self.out/'source_v2'/(v+'.png')).is_file())
        with Image.open(self.out/'source_v2/model_bird.png')as original,Image.open(self.out/'model_bird.png')as actual:
            self.assertEqual(actual.crop((0,0,600,800)).tobytes(),original.crop((0,0,600,800)).tobytes())
            expected=self.stove['frame'].crop((200,200,400,400)).resize((600,600),Image.Resampling.LANCZOS)
            self.assertEqual(actual.crop((600,100,1200,700)).tobytes(),expected.tobytes())
        payload,binding=build_request(self.out,[],load_inference_protocol('v3'))
        self.assertEqual(binding['protocol_version'],'v3');self.assertEqual(binding['static_action_count'],12)
        self.assertEqual(payload['max_tokens'],192);self.assertEqual(len(payload['messages'][0]['content']),4)
        self.assertNotIn('PIECES_VISIBLE',payload['messages'][0]['content'][-1]['text'])
        self.assertEqual((self.out/'own_ack_prefix.json').read_bytes(),(self.out/'source_v2/own_ack_prefix.json').read_bytes())
        for v in ('human','robot'):self.assertEqual((self.out/(v+'.png')).read_bytes(),(self.out/'source_v2'/(v+'.png')).read_bytes())

    def test_same_tick_future_ack_and_mixed_live_source_fail_before_any_http(self):
        self.export()
        later=dict(action='WAIT',outcome='WAIT_COMPLETED',success=True,tick_start=7,tick_end=7,detail='AFTER_CAPTURE')
        with self.assertRaisesRegex(ValueError,'frozen pre-capture'):build_request(self.out,[later],load_inference_protocol('v3'))
        self.out=self.base/'mixed';self.stove['tick']=8
        with self.assertRaisesRegex(ValueError,'must match'):self.export()

    def test_rehashed_wrong_crop_or_probe_only_schema_is_rejected(self):
        from PIL import Image
        self.export();m=json.loads((self.out/'metadata.json').read_text(encoding='utf-8'))
        with Image.open(self.out/'model_bird.png')as image:image.putpixel((10,10),(0,200,0));image.save(self.out/'model_bird.png')
        changed=deepcopy(m);sha=digest((self.out/'model_bird.png').read_bytes());changed['model_images'][0]['sha256']=sha;changed['composition']['composite_sha256']=sha
        (self.out/'metadata.json').write_text(json.dumps(changed),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'outside-pane'):build_request(self.out,[],load_inference_protocol('v3'))
        changed['schema']='dinner_stove_center_crop_probe_sample_v1';(self.out/'metadata.json').write_text(json.dumps(changed),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'protocol/sample'):build_request(self.out,[],load_inference_protocol('v3'))

    def test_v1_v2_protocol_bytes_defaults_and_goal_actions_remain_unchanged(self):
        self.assertEqual(digest(protocol_path('v1').read_bytes()),'b1a9faa8788c1b681a1c69479b88e9fcca7c10e025757e01dbec0b8b0f8ceb24')
        self.assertEqual(digest(protocol_path('v2').read_bytes()),'b93b397873fe2b6dd76ea6b7a0f85595a6bf5b371114be0cc977af29ff1a7e9c')
        v2,v3=load_inference_protocol('v2'),load_inference_protocol('v3')
        for key in ('public_mission','public_recipe','public_action_semantics','public_evaluation_limits','cooking_cue','static_action_catalog'):
            self.assertEqual(v2[key],v3[key])
        self.assertEqual(action_catalog(v2),action_catalog(v3));self.assertEqual(load_inference_protocol()['public_protocol_version'],'v1')
        self.assertEqual(protocol_path('v3').read_bytes(),(ROOT/'benchmark/scenarios/dinner_preparation_v4/inference_protocol_v3.json').read_bytes())

    def test_bridge_requires_explicit_matching_native_v3_exporter_and_protocol(self):
        def make(**kwargs):
            out=self.base/uuid.uuid4().hex;out.mkdir()
            return DinnerNativeModelLoop(out,port=8851,model_root='unused',region_anchors=self.anchors,native_clock=lambda:.7,
                model=SimpleNamespace(choose=None),**kwargs)
        loop=make(protocol_version='v3')
        self.assertIs(loop.exporter,export_dinner_native_crop_input);self.assertEqual(loop.protocol['public_protocol_version'],'v3')
        self.assertEqual(make().protocol['public_protocol_version'],'v2')
        with self.assertRaisesRegex(ValueError,'bound version'):make(protocol=load_inference_protocol('v3'))
        with self.assertRaisesRegex(ValueError,'versioned native-v3'):make(protocol_version='v3',exporter=export_dinner_composite_input)

    def test_v3_worker_argv_and_camera_gate_cannot_reuse_v2_camera_approval(self):
        audit=dict(status='PASS',scenario='dinner_preparation_v4',seed=104620011,native_reference_only=True,model_requests=0,training_steps=0,check_count=10,checks={k:True for k in CTRL.AUDIT_CHECKS})
        ap=self.base/'audit.json';ap.write_text(json.dumps(audit),encoding='utf-8')
        sha=digest(protocol_path('v3').read_bytes())
        camera=dict(schema='dinner_native_crop_camera_gate_v3',status='PASS',scenario_id='dinner_preparation_v4',protocol_version='v3',model_requests=0,source_view_count=4,model_image_count=3,raw_reference_audit_sha256=CTRL.sha(ap),evidence={'scope':'source-only'},validation_scope='PRELAUNCH_INPUT_PACKAGING_QA',fixed_crop_box=[200,200,400,400],scale=3,resampling='LANCZOS',native_camera_geometry_changed=False,protocol_sha256=sha)
        cp=self.base/'camera.json';cp.write_text(json.dumps(camera),encoding='utf-8')
        config=dict(protocol_version='v3',reference_audit=str(ap),reference_audit_sha256=CTRL.sha(ap),camera_gate=str(cp),camera_gate_sha256=CTRL.sha(cp),source_pins={'src/household_state_bench/data/scenarios/dinner_preparation_v4/inference_protocol_v3.json':sha},native_python='/native/python',repo='/repo',runtime='/runtime',assets='/assets',output='/repo/outputs/new',seed=123,model_root='/model')
        CTRL.reference_and_camera_gate(config)
        argv=CTRL.worker_command(config,Path('/binding'),'a'*64,Path('/freeze'),{'pid':1,'start_tick':2},17)
        self.assertEqual(argv[argv.index('--protocol-version')+1],'v3')
        camera['schema']='dinner_composite_camera_gate_v1';camera['protocol_version']='v2';cp.write_text(json.dumps(camera),encoding='utf-8');config['camera_gate_sha256']=CTRL.sha(cp)
        with self.assertRaisesRegex(RuntimeError,'composite camera'):CTRL.reference_and_camera_gate(config)


if __name__=='__main__':unittest.main()
