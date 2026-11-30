"""Prospective joint-control wiring with real exporters and CPU-only doubles."""
import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import uuid

from household_state_bench.family_qwen_policy import build_request
from household_state_bench.family_visualization import export_model_input_sample,load_inference_protocol
from household_state_bench.native_family_qwen import export_decision_input,select_public_protocol

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('family_v5_pilot',ROOT/'scripts/run_family_qwen_pilot.py')
PILOT=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(PILOT)
SERVER_SPEC=importlib.util.spec_from_file_location('family_original_action_server',ROOT/'scripts/serve_family_qwen.py')
SERVER=importlib.util.module_from_spec(SERVER_SPEC);SERVER_SPEC.loader.exec_module(SERVER)


class World:
    items={'toiletry_bag':SimpleNamespace(object_id=11,translation=[1.,.8,2.]),
           'snack_cup':SimpleNamespace(object_id=12,translation=[2.,.8,3.])}
    def grasp(self,uid):return SimpleNamespace(is_grasped=False)
    def supported(self,key,surface):return surface=='work'
    def __getattr__(self,key):raise AssertionError('Private/evaluator API read: '+key)


class ProtocolV5WiringTests(unittest.TestCase):
    def test_explicit_joint_pair_and_privileged_declaration_required_defaults_unchanged(self):
        for condition,version in [('identity_captioned','v2'),('current_caption','v2'),('native_state_diagnostic','v3')]:
            self.assertEqual(select_public_protocol(condition),version)
            self.assertEqual(PILOT.public_protocol_gate({'condition':condition}),version)
        self.assertEqual(select_public_protocol('identity_captioned','v4'),'v4')
        self.assertEqual(select_public_protocol('native_state_diagnostic','v5'),'v5')
        config=json.loads((ROOT/'configs/family_qwen_rules_state_diagnostic_v1.example.json').read_text(encoding='utf-8'))
        self.assertEqual(PILOT.public_protocol_gate(config),'v5')
        for condition in ('identity_captioned','current_caption','raw_vision'):
            with self.assertRaises(ValueError):select_public_protocol(condition,'v5')
        for value in (None,'none'):
            with self.assertRaises(RuntimeError):PILOT.public_protocol_gate({'condition':'native_state_diagnostic','protocol_version':'v5','observation_assistance':value})

    def test_actual_v5_export_keeps_v3_images_facts_and_sidecar_adds_only_v4_rules(self):
        from PIL import Image
        out=ROOT/'build/v5-wiring-tests'/uuid.uuid4().hex;out.mkdir(parents=True)
        capture=dict(frames={name:Image.new('RGB',(480,320),(i*50,30,60))for i,name in enumerate(('bird','human','robot'))},
            projected_labels=[dict(key=key,x=x,y=y,on_screen=True)for key,x,y in
                [('pack_station',60,50),('ready_station',300,50),('entrance',360,270),('toiletry_bag',200,120)]])
        current=dict(tick=1,native_time_seconds=.1,current_objects=[],human_action='SECRET_FUTURE_BAG',captions=['SECRET_FUTURE_ORDER'])
        for version in ('v3','v5'):
            export_decision_input(out/version,capture,current,World(),condition='native_state_diagnostic',protocol_version=version)
        old=json.loads((out/'v3/metadata.json').read_text(encoding='utf-8'))
        joint=json.loads((out/'v5/metadata.json').read_text(encoding='utf-8'))
        self.assertEqual(joint['protocol_version'],'v5');self.assertTrue(joint['privileged_current_state'])
        self.assertTrue(joint['public_mechanics_control']);self.assertIsNone(joint['current_caption_facts'])
        self.assertEqual(joint['native_state_diagnostic_facts'],old['native_state_diagnostic_facts'])
        for name in ('bird.png','human.png','robot.png','model_bird.png','native_state_provenance.json'):
            self.assertEqual((out/'v3'/name).read_bytes(),(out/'v5'/name).read_bytes())
        payload,info=build_request(out/'v5',[],load_inference_protocol('v5'))
        text=payload['messages'][0]['content'][-1]['text']
        self.assertIn('PUBLIC MECHANICS',text);self.assertIn('PRIVILEGED NATIVE CURRENT STATE (NOT VISION-DERIVED)',text)
        self.assertNotIn('CURRENT OBSERVABLE FACTS',text);self.assertNotIn('SECRET',text)
        self.assertEqual(info['static_action_count'],29);self.assertEqual(payload['max_tokens'],192)
        messages,images=SERVER.decode_messages(payload,'qwen3.8-27b')
        self.assertEqual(len(images),3);self.assertEqual(len(messages[0]['content']),4)
        payload['max_tokens']=512
        with self.assertRaises(ValueError):SERVER.decode_messages(payload,'qwen3.8-27b')
        with self.assertRaisesRegex(ValueError,'V5'):
            export_model_input_sample(out/'wrong',capture,current,condition='identity_captioned',protocol_version='v5')

    def test_joint_pins_both_actual_v5_protocol_copies_without_changing_default_pins(self):
        default=PILOT.source_hashes(ROOT);joint=PILOT.source_hashes(ROOT,protocol_version='v5')
        expected={'benchmark/scenarios/family_travel_packing_v2/inference_protocol_v5.json',
                  'src/household_state_bench/data/scenarios/family_travel_packing_v2/inference_protocol_v5.json'}
        self.assertEqual({key.replace('\\','/')for key in set(joint)-set(default)},expected)
        self.assertEqual(len(joint),22);self.assertTrue(all(joint[k]==v for k,v in default.items()))
        for path in ('scripts/run_family_qwen.py','scripts/run_family_qwen_pilot.py',
                     'src/household_state_bench/native_family_qwen.py','src/household_state_bench/family_visualization.py'):
            ast.parse((ROOT/path).read_text(encoding='utf-8'),feature_version=(3,9))


if __name__=='__main__':unittest.main()
