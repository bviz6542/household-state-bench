"""Actual saved-packet CPU boundaries for the one-sentence ACK diagnostic."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest
import uuid

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('dinner_ack_semantics_tests',ROOT/'scripts/run_dinner_ack_semantics_probe.py')
PROBE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(PROBE)
CTRL=PROBE.load_controller();SHARED=CTRL.load_shared()


class AckSemanticsProbeTests(unittest.TestCase):
    def setUp(self):
        self.base=ROOT/'build/das'/uuid.uuid4().hex[:8];self.base.mkdir(parents=True)
        self.addCleanup(lambda:shutil.rmtree(self.base))

    def original_sources(self):
        validator=PROBE.load_probe()
        sources=[ROOT/'build/dinner-reference/full-own-ack-probe-v1/original'/case for case in PROBE.CASE_IDS]
        paths=[source/name for source in sources for name in validator.REQUIRED_FILES]
        if not any(path.exists()or path.is_symlink()for path in paths):self.skipTest('All external original sources absent')
        self.assertFalse([str(path)for path in paths if not path.is_file()],'Partial original packet is not a valid real-data fixture')
        return sources,validator

    def test_original_two_requests_change_only_constant_before_ack_and_keep_last_eight(self):
        sources,validator=self.original_sources()
        for sample,count in zip(sources,(51,63)):
            payload,binding=PROBE.build_probe_request(sample);original=json.loads((sample/'inference_request.json').read_text(encoding='utf-8'))
            text=payload['messages'][0]['content'][-1]['text'];offset=binding['inserted_text_offset'];insertion='\n\n'+PROBE.CLARIFICATION
            restored=deepcopy(payload);restored['messages'][0]['content'][-1]['text']=text[:offset]+text[offset+len(insertion):]
            self.assertEqual(restored,original);self.assertEqual(payload['messages'][0]['content'][:3],original['messages'][0]['content'][:3])
            self.assertEqual(text[offset:offset+len(insertion)],insertion)
            displayed,end=json.JSONDecoder().raw_decode(text,text.index(validator.ACK_HEADER)+len(validator.ACK_HEADER))
            prefix=json.loads((sample/'own_ack_prefix.json').read_text(encoding='utf-8'))
            self.assertEqual(displayed,prefix[-8:]);self.assertEqual(len(displayed),8)
            self.assertEqual(binding['own_ack_prefix_count'],count);self.assertEqual(binding['displayed_ack_count'],8)
            self.assertTrue(binding['history_unchanged']);self.assertFalse(binding['history_extended'])
            self.assertNotIn('full_window_count',binding);self.assertEqual(payload['max_tokens'],192)
            self.assertFalse(binding['task_state_added']);self.assertFalse(binding['action_advice_added'])
            self.assertEqual(binding['counterfactual_request_sha256'],hashlib.sha256(CTRL.request_bytes(payload)).hexdigest())

    def test_preparation_freezes_two_new_wires_and_rejects_changed_condition(self):
        sources,validator=self.original_sources();source=SHARED.read(ROOT/'configs/dinner_full_own_ack_probe_v1.frozen.json')
        for case,original in zip(source['cases'],sources):
            target=self.base/case['sample_dir']
            for name in validator.REQUIRED_FILES:
                path=target/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(original/name,path)
        def save(path,value):path.write_text(json.dumps(value),encoding='utf-8');return path
        source_path=save(self.base/'source.json',source);cases=deepcopy(source['cases'])
        for case in cases:
            payload,_=PROBE.build_probe_request(self.base/case['sample_dir'])
            case['counterfactual_request_sha256']=hashlib.sha256(CTRL.request_bytes(payload)).hexdigest()
        manifest=dict(schema='dinner_ack_semantics_probe_frozen_v1',status='FROZEN_BEFORE_QUERY',condition=PROBE.CONDITION,
            clarification=PROBE.CLARIFICATION,displayed_ack_count=8,history_unchanged=True,source_manifest_sha256=SHARED.sha(source_path),
            generation=CTRL.GENERATION,model=source['model'],cases=cases)
        manifest_path=save(self.base/'new.json',manifest)
        config=dict(source_manifest=str(source_path),source_manifest_sha256=SHARED.sha(source_path),
            frozen_manifest=str(manifest_path),frozen_manifest_sha256=SHARED.sha(manifest_path))
        helper=SimpleNamespace(MODEL=validator.MODEL_ID,REVISION=validator.MODEL_REVISION)
        inputs=PROBE.prepare_inputs(config,helper,self.base,CTRL,SHARED)
        out=self.base/'answers';out.mkdir();CTRL.freeze_requests(inputs,out,SHARED)
        for case in inputs['prepared']:
            self.assertEqual((out/case['case_id']/'inference_request.json').read_bytes(),case['request_raw'])
            self.assertIn(str((out/case['case_id']/'inference_request.json').resolve()),inputs['frozen'])
        manifest['displayed_ack_count']=51;save(manifest_path,manifest);config['frozen_manifest_sha256']=SHARED.sha(manifest_path)
        with self.assertRaisesRegex(RuntimeError,'constant-only'):PROBE.prepare_inputs(config,helper,self.base,CTRL,SHARED)
        manifest['displayed_ack_count']=8;manifest['cases'][0]['counterfactual_request_sha256']='0'*64
        save(manifest_path,manifest);config['frozen_manifest_sha256']=SHARED.sha(manifest_path)
        with self.assertRaisesRegex(RuntimeError,'Frozen clarification wire'):PROBE.prepare_inputs(config,helper,self.base,CTRL,SHARED)

    def test_output_remains_original_twelve_action_grammar_without_repair(self):
        self.assertEqual(PROBE.parse_action('WAIT')['verb'],'WAIT')
        self.assertEqual(PROBE.parse_action('SERVE_POT')['verb'],'SERVE_POT')
        for bad in('```WAIT```','WAIT because time passed','SUPPLY_INGREDIENT banana'):
            with self.assertRaises(ValueError):PROBE.parse_action(bad)


if __name__=='__main__':unittest.main()
