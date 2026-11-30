"""CPU-only boundary between observable captions and privileged native facts."""
import hashlib
import json
from pathlib import Path
import unittest
import uuid

from household_state_bench.family_qwen_policy import action_catalog,build_request
from household_state_bench.family_visualization import export_model_input_sample,load_inference_protocol

ROOT=Path(__file__).resolve().parents[1]
V2_SHA='7bdccad2ffd45472171b45ebad171f832e716f25c04ff3ff448ebc7aef4d6da1'


class NativeStateProtocolTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.out=ROOT/'build/native-state-protocol-tests'/uuid.uuid4().hex;self.out.mkdir(parents=True)
        self.raw={name:Image.new('RGB',(480,320),(i*70,50,40))for i,name in enumerate(('bird','human','robot'))}
        self.capture=dict(frames=self.raw,projected_labels=[
            dict(key='backpack',x=150,y=100,on_screen=True,label='SECRET_READINESS'),
            *[dict(key=key,x=x,y=y,on_screen=True)for key,x,y in
              [('pack_station',60,50),('ready_station',300,50),('entrance',360,270)]]])
        self.current=dict(tick=1,native_time_seconds=.1,frame_id=1,ack_id=0,
            human_action='SECRET_FUTURE_BAG',robot_action='idle',captions=['SECRET_OBSERVABLE_TEXT'],
            current_objects=[dict(id='backpack',position=[1.,.8,2.],support='pack_station',held_by=None,
                                  inside='SECRET_SEMANTIC_MEMBERSHIP')])

    def metadata(self,name):return json.loads((self.out/name/'metadata.json').read_text(encoding='utf-8'))

    def test_v2_preserved_v3_base_prompt_actions_images_and_prior_conditions_identical(self):
        v2=load_inference_protocol('v2');v3=load_inference_protocol('v3')
        for base in ('benchmark','src/household_state_bench/data'):
            p=ROOT/base/'scenarios/family_travel_packing_v2/inference_protocol_v2.json'
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),V2_SHA)
        for key in ('neutral_prompt','object_ids','image_order','action_grammar','public_region_ids'):
            self.assertEqual(v2[key],v3[key])
        for key,value in v2['conditions'].items():self.assertEqual(value,v3['conditions'][key])
        self.assertEqual(action_catalog(v2),action_catalog(v3));self.assertEqual(len(action_catalog(v3)),29)
        a=ROOT/'benchmark/scenarios/family_travel_packing_v2/inference_protocol_v3.json'
        b=ROOT/'src/household_state_bench/data/scenarios/family_travel_packing_v2/inference_protocol_v3.json'
        self.assertEqual(a.read_bytes(),b.read_bytes())

    def test_explicit_privileged_text_and_metadata_never_observable_or_fourth_image(self):
        export_model_input_sample(self.out/'native',self.capture,self.current,
                                  protocol_version='v3',condition='native_state_diagnostic')
        export_model_input_sample(self.out/'baseline',self.capture,self.current,protocol_version='v2')
        record=self.metadata('native');baseline=self.metadata('baseline')
        text=(self.out/'native/prompt.txt').read_text(encoding='utf-8')
        self.assertIn('PRIVILEGED NATIVE CURRENT STATE (NOT VISION-DERIVED)',text)
        self.assertNotIn('CURRENT OBSERVABLE FACTS',text);self.assertNotIn('SECRET',text)
        self.assertTrue(record['privileged_current_state']);self.assertEqual(record['protocol_version'],'v3')
        self.assertIsNone(record['current_caption_facts'])
        self.assertEqual(record['native_state_diagnostic_facts']['current_objects'],
                         [dict(id='backpack',position=[1.,.8,2.],support='pack_station',held_by=None)])
        self.assertEqual({row['id']for row in record['public_region_captions']},{'pack_station','ready_station','entrance'})
        self.assertEqual(record['model_images'],baseline['model_images'])
        self.assertEqual(record['model_image_order'],['bird','human','robot'])
        for name in ('bird.png','human.png','robot.png','model_bird.png'):
            self.assertEqual((self.out/'native'/name).read_bytes(),(self.out/'baseline'/name).read_bytes())
        payload,info=build_request(self.out/'native',[],load_inference_protocol('v3'))
        self.assertEqual(len(payload['messages'][0]['content']),4);self.assertEqual(info['static_action_count'],29)

    def test_new_condition_requires_regions_and_is_not_available_under_v2(self):
        with self.assertRaisesRegex(ValueError,'Unknown'):
            export_model_input_sample(self.out/'v2',self.capture,self.current,
                                      protocol_version='v2',condition='native_state_diagnostic')
        capture=dict(self.capture,projected_labels=self.capture['projected_labels'][:-1])
        with self.assertRaisesRegex(ValueError,'three'):
            export_model_input_sample(self.out/'missing',capture,self.current,
                                      protocol_version='v3',condition='native_state_diagnostic')
        self.assertFalse((self.out/'missing').exists())

    def test_v3_observable_condition_keeps_its_original_meaning_and_raw_has_no_facts(self):
        export_model_input_sample(self.out/'observable',self.capture,self.current,
                                  protocol_version='v3',condition='current_caption')
        record=self.metadata('observable');text=(self.out/'observable/prompt.txt').read_text(encoding='utf-8')
        self.assertIn('CURRENT OBSERVABLE FACTS',text);self.assertFalse(record['privileged_current_state'])
        self.assertNotIn('native_state_diagnostic_facts',record)
        export_model_input_sample(self.out/'raw',self.raw,self.current,protocol_version='v3',condition='raw_vision')
        raw=self.metadata('raw')
        self.assertEqual(raw['raw_images'],raw['model_images']);self.assertFalse(raw['privileged_current_state'])
        self.assertIsNone(raw['current_caption_facts'])


if __name__=='__main__':unittest.main()
