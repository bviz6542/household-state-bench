"""Dinner export privacy, PNG, timestamp and real client boundary; CPU only."""
import builtins
from copy import deepcopy
import io
import json
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from household_state_bench.dinner_model_input import export_dinner_model_input, REGIONS, VIEWS
from household_state_bench.dinner_qwen_policy import build_request, load_inference_protocol


class DinnerModelInputTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.base=ROOT/'build/dinner-model-input-tests'/uuid.uuid4().hex;self.base.mkdir(parents=True)
        self.addCleanup(lambda:shutil.rmtree(self.base))
        self.frames={v:Image.new('RGB',(256,256),(30+i*20,60,80))for i,v in enumerate(VIEWS)}
        matrix=[[1.,0,0,0],[0,1.,0,0],[0,0,1.,0],[0,0,0,1.]]
        self.capture=dict(frames=self.frames,cameras={v:dict(view=deepcopy(matrix),projection=deepcopy(matrix),width=256,height=256)for v in VIEWS},
            identity_positions=[dict(key='meal_pot',world_point=[0.,0.,0.]),dict(key='human',world_point=[.1,.2,0.])])
        self.info=dict(tick=7,native_time_seconds=.7,frame_id=9,ack_id=12,same_simulation_tick=True,simulation_advanced=False,
            view_ticks={v:7 for v in VIEWS},view_native_times={v:.7 for v in VIEWS})
        self.own_ack_prefix=[]
        points=[[-.75,.7,0],[-.25,.7,0],[.25,.7,0],[.75,.7,0],[-.65,-.65,0],[0,-.65,0],[.65,-.65,0]]
        self.anchors=dict(zip(REGIONS,points))

    def export(self,**kwargs):
        return export_dinner_model_input(self.base/'sample',self.capture,self.info,region_anchors=self.anchors,
                                        own_ack_prefix=self.own_ack_prefix,**kwargs)

    def test_lossless_raw_frames_seven_regions_prompt_and_real_client(self):
        pixels={k:v.tobytes()for k,v in self.frames.items()};info=deepcopy(self.info)
        self.export(provenance=dict(source_run_id='SECRET_FUTURE_POLICY_ONLY_OPERATOR'))
        metadata=json.loads((self.base/'sample/metadata.json').read_text())
        self.assertEqual(self.info,info);self.assertEqual({k:v.tobytes()for k,v in self.frames.items()},pixels)
        self.assertEqual([r['view']for r in metadata['model_images']],list(VIEWS))
        self.assertEqual({r['id']for r in metadata['public_region_captions']},set(REGIONS))
        self.assertTrue(all(r['tick']==7 for r in metadata['model_images']))
        protocol=load_inference_protocol();self.assertEqual((self.base/'sample/prompt.txt').read_bytes(),protocol['neutral_prompt'].encode())
        payload,receipt=build_request(self.base/'sample',[],protocol)
        self.assertEqual(receipt['static_action_count'],12);self.assertEqual(len(payload['messages'][0]['content']),4)
        self.assertNotIn('SECRET_FUTURE_POLICY_ONLY_OPERATOR',json.dumps(payload))
        self.assertFalse(metadata['model_request_sent']);self.assertEqual(metadata['identity_position_assistance'],'NATIVE_CURRENT_PROJECTION_NOT_PURE_RGB')
        from PIL import Image
        for v in VIEWS:
            with Image.open(self.base/'sample'/(v+'.png'))as im:self.assertEqual(im.tobytes(),pixels[v])

    def test_supplied_png_bytes_preserved_exactly(self):
        for view,image in self.frames.items():
            buffer=io.BytesIO();image.save(buffer,format='PNG');self.capture['frames'][view]=buffer.getvalue()
        originals=dict(self.capture['frames']);self.export()
        for view,raw in originals.items():self.assertEqual((self.base/'sample'/(view+'.png')).read_bytes(),raw)

    def test_future_progress_and_private_provenance_poison_rejected_before_output(self):
        for field in ('future_human_order','progress','meal_ready','recommended_action'):
            self.capture[field]='SECRET'
            with self.subTest(field=field),self.assertRaises(ValueError):self.export()
            del self.capture[field]
        self.capture['identity_positions'][0]['current_state']='SECRET_READY_TRUE'
        with self.assertRaises(ValueError):self.export()
        self.capture['identity_positions'][0].pop('current_state')
        with self.assertRaises(ValueError):self.export(provenance=dict(human_policy='SECRET'))
        self.assertFalse((self.base/'sample').exists())

    def test_mixed_tick_or_time_or_private_camera_field_rejected(self):
        self.info['view_ticks']['human']=8
        with self.assertRaises(ValueError):self.export()
        self.info['view_ticks']['human']=7;self.info['view_native_times']['robot']=.8
        with self.assertRaises(ValueError):self.export()
        self.info['view_native_times']['robot']=.7;self.capture['cameras']['human']['next_target']='SECRET'
        with self.assertRaises(ValueError):self.export()
        self.assertFalse((self.base/'sample').exists())

    def test_unknown_or_offscreen_regions_and_existing_output_rejected(self):
        self.anchors['stove']=[5.,0,0]
        with self.assertRaisesRegex(ValueError,'seven fixed region'):self.export()
        self.anchors['stove']=[-.65,-.65,0];self.export()
        with self.assertRaises(FileExistsError):self.export()

    def test_export_has_no_native_model_or_gpu_imports(self):
        original=builtins.__import__
        def guarded(name,*args,**kwargs):
            if name.split('.')[0]in('torch','transformers','habitat','habitat_sim','magnum','numpy'):
                raise AssertionError('Unexpected native/model import: '+name)
            return original(name,*args,**kwargs)
        with patch('builtins.__import__',side_effect=guarded):self.export()

    def test_real_export_binds_pre_capture_prefix_and_rejects_later_same_tick_ack(self):
        from hashlib import sha256
        self.own_ack_prefix=[dict(action='WAIT',outcome='WAIT_COMPLETED',success=True,
                                  tick_start=0,tick_end=7,detail='Actual completed own wait')]
        self.export()
        sample=self.base/'sample'
        metadata=json.loads((sample/'metadata.json').read_text(encoding='utf-8'))
        raw=(sample/'own_ack_prefix.json').read_bytes()
        boundary=metadata['own_ack_boundary']
        self.assertEqual(boundary['sha256'],sha256(raw).hexdigest())
        self.assertEqual(boundary['prefix_count'],1)
        self.assertEqual(boundary['event_prefix_ack_id'],12)
        self.assertTrue(boundary['prefix_frozen_before_capture'])
        later=dict(action='SERVE_POT',outcome='REJECTED_PRECONDITION',success=False,
                   tick_start=7,tick_end=7,detail='Same-tick ACK after this capture')
        protocol=load_inference_protocol()
        with self.assertRaisesRegex(ValueError,'frozen pre-capture'):
            build_request(sample,self.own_ack_prefix+[later],protocol)
        payload,_=build_request(sample,self.own_ack_prefix,protocol)
        self.assertNotIn(later['detail'],json.dumps(payload))
        # Mutating the caller's list cannot rewrite the saved prefix.
        self.own_ack_prefix.append(later)
        self.assertEqual((sample/'own_ack_prefix.json').read_bytes(),raw)

    def test_future_ack_rejected_before_sample_directory_creation(self):
        self.own_ack_prefix=[dict(action='WAIT',outcome='WAIT_COMPLETED',success=True,
                                  tick_start=0,tick_end=8,detail='Future to capture')]
        with self.assertRaisesRegex(ValueError,'Future'):
            self.export()
        self.assertFalse((self.base/'sample').exists())


if __name__=='__main__':unittest.main()
