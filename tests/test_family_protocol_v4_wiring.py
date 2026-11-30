"""Prospective V4 runtime wiring; actual exporters, no model/native execution."""
import ast
import importlib.util
import json
from pathlib import Path
import unittest
import uuid

from household_state_bench.family_qwen_policy import action_catalog,build_request
from household_state_bench.family_visualization import export_model_input_sample,load_inference_protocol
from household_state_bench.native_family_qwen import export_decision_input,select_public_protocol

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('family_v4_pilot',ROOT/'scripts/run_family_qwen_pilot.py')
PILOT=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(PILOT)


class ForbiddenWorld:
    def __getattr__(self,key):raise AssertionError('V4 must not read native current-state assistance: '+key)


class ProtocolV4WiringTests(unittest.TestCase):
    def test_defaults_preserved_and_unsupported_profile_pairs_rejected(self):
        self.assertEqual(select_public_protocol('identity_captioned'),'v2')
        self.assertEqual(select_public_protocol('current_caption'),'v2')
        self.assertEqual(select_public_protocol('native_state_diagnostic'),'v3')
        self.assertEqual(select_public_protocol('identity_captioned','v4'),'v4')
        for condition,version in [('current_caption','v4'),('raw_vision','v4'),('native_state_diagnostic','v4'),
                                  ('native_state_diagnostic','v2'),('identity_captioned','v3')]:
            with self.assertRaises(ValueError):select_public_protocol(condition,version)
        for condition,expected in [('identity_captioned','v2'),('current_caption','v2'),('native_state_diagnostic','v3')]:
            self.assertEqual(PILOT.public_protocol_gate({'condition':condition}),expected)
        self.assertEqual(PILOT.public_protocol_gate({'condition':'identity_captioned','protocol_version':'v4','observation_assistance':'none'}),'v4')
        for config in [{'condition':'native_state_diagnostic','protocol_version':'v4'},
                       {'condition':'identity_captioned','protocol_version':'v4','observation_assistance':'PRIVILEGED_NATIVE_CURRENT_STATE_ASSISTANCE'}]:
            with self.assertRaises(RuntimeError):PILOT.public_protocol_gate(config)

    def test_real_v4_export_has_same_three_images_static_rules_and_no_native_facts(self):
        from PIL import Image
        out=ROOT/'build/v4-wiring-tests'/uuid.uuid4().hex;out.mkdir(parents=True)
        capture=dict(frames={name:Image.new('RGB',(480,320),(i*50,30,60))for i,name in enumerate(('bird','human','robot'))},
            projected_labels=[dict(key=key,x=x,y=y,on_screen=True)for key,x,y in
                [('pack_station',60,50),('ready_station',300,50),('entrance',360,270),('backpack',200,120)]])
        current=dict(tick=1,native_time_seconds=.1,current_objects=[dict(id='backpack',position=[999.,888.,777.])],
                     human_action='SECRET_FUTURE',captions=['SECRET_NATIVE_STATE'])
        for version in ('v2','v4'):
            export_decision_input(out/version,capture,current,ForbiddenWorld(),condition='identity_captioned',protocol_version=version)
        metadata=json.loads((out/'v4/metadata.json').read_text(encoding='utf-8'))
        self.assertEqual(metadata['protocol_version'],'v4');self.assertTrue(metadata['public_mechanics_control'])
        self.assertFalse(metadata['privileged_current_state']);self.assertIsNone(metadata['current_caption_facts'])
        self.assertFalse((out/'v4/native_state_provenance.json').exists())
        for name in ('bird.png','human.png','robot.png','model_bird.png'):
            self.assertEqual((out/'v4'/name).read_bytes(),(out/'v2'/name).read_bytes())
        payload,info=build_request(out/'v4',[],load_inference_protocol('v4'))
        text=payload['messages'][0]['content'][-1]['text']
        self.assertIn('PUBLIC MECHANICS',text);self.assertIn('one of two item slots',text)
        self.assertNotIn('SECRET',text);self.assertNotIn('999',text)
        self.assertEqual(info['static_action_count'],29);self.assertEqual(len(payload['messages'][0]['content']),4)
        for condition in ('raw_vision','current_caption','native_state_diagnostic'):
            with self.assertRaisesRegex(ValueError,'V4'):
                export_model_input_sample(out/condition,capture,current,protocol_version='v4',condition=condition)

    def test_v4_freeze_adds_source_and_packaged_protocol_without_changing_default_set(self):
        default=PILOT.source_hashes(ROOT);v4=PILOT.source_hashes(ROOT,protocol_version='v4')
        extra={'benchmark/scenarios/family_travel_packing_v2/inference_protocol_v4.json',
               'src/household_state_bench/data/scenarios/family_travel_packing_v2/inference_protocol_v4.json'}
        self.assertEqual({key.replace('\\','/')for key in set(v4)-set(default)},extra)
        self.assertEqual(len(v4),len(default)+2)
        self.assertTrue(all(v4[key]==value for key,value in default.items()))
        self.assertEqual(action_catalog(load_inference_protocol('v4')),action_catalog(load_inference_protocol('v2')))

    def test_changed_worker_controller_exporter_parse_python39(self):
        for path in ('scripts/run_family_qwen.py','scripts/run_family_qwen_pilot.py',
                     'src/household_state_bench/native_family_qwen.py','src/household_state_bench/family_visualization.py'):
            ast.parse((ROOT/path).read_text(encoding='utf-8'),feature_version=(3,9))


if __name__=='__main__':unittest.main()
