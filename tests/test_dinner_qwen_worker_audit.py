"""CPU audit rejects ghost generations and incomplete viewer recording."""
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch
import uuid

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('dinner_worker_audit_test',ROOT/'scripts/run_dinner_qwen_worker.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


class Reader:
    def __iter__(self):
        from types import SimpleNamespace
        yield SimpleNamespace(shape=(1200,1600,3))
        yield SimpleNamespace(shape=(1200,1600,3))
    def close(self):pass


class DinnerWorkerAuditTests(unittest.TestCase):
    def fixture(self,missing_response=False):
        out=ROOT/'build'/'test-dinner-worker-audit'/uuid.uuid4().hex
        sample=out/'model_inputs/decision_0000';sample.mkdir(parents=True)
        self.addCleanup(__import__('shutil').rmtree,out)
        def write(path,value):path.write_text(json.dumps(value),encoding='utf-8')
        rows=[dict(tick=0,native_time_seconds=0.,frame_id=0,final_hold=False),
              dict(tick=1,native_time_seconds=.1,frame_id=1,final_hold=False)]
        (out/'frame_metadata.jsonl').write_text('\n'.join(json.dumps(row)for row in rows),encoding='utf-8')
        write(out/'owned_cleanup.json',{'owned_environment_closed':True})
        write(out/'private_policy_binding.json',dict(private_policy='private_dinner_priority_01',native_argument_private_policy='private_dinner_priority_01'))
        write(out/'model_decisions.json',[dict(sample='model_inputs/decision_0000',tick=0,
            native_time_seconds=0.,inference_advanced_native_time=False)])
        write(sample/'metadata.json',dict(protocol_version='v2',native_source_count=4,
            model_images=[{}, {}, {}],tick=0,native_time_seconds=0.))
        write(sample/'inference_request.json',{})
        if not missing_response:write(sample/'inference_response.json',{})
        write(sample/'decision.json',dict(image_groups=3))
        return out

    def audit(self,out,expected_version='v2',result_version='v2',model_calls=1,private_policy='private_dinner_priority_01',result_extra=None,freeze_extra=None):
        module=ModuleType('imageio.v2');module.get_reader=lambda path:Reader()
        parent=ModuleType('imageio');parent.v2=module
        with patch.dict(sys.modules,{'imageio':parent,'imageio.v2':module}):
            return worker.audit_model_episode(out,dict(model_calls=model_calls,frames=2,optimizer_steps=0,protocol_version=result_version,**(result_extra or{})),
                dict(source_sha256={},protocol_version=expected_version,private_policy=private_policy,**(freeze_extra or{})))

    def test_actual_four_source_field_and_recorded_response_are_required(self):
        result=self.audit(self.fixture())
        self.assertTrue(result['checks']['three_images_four_sources_and_paused_clock'])
        self.assertTrue(result['checks']['verified_responses_match_decisions'])
        self.assertEqual(result['decoded_frames'],2)

    def test_authored_request_and_claimed_decision_cannot_stand_in_for_missing_response(self):
        result=self.audit(self.fixture(missing_response=True))
        self.assertEqual(result['status'],'FAIL')
        self.assertFalse(result['checks']['verified_responses_match_decisions'])

    def test_actual_result_must_match_frozen_input_version(self):
        with self.assertRaisesRegex(ValueError,'frozen native protocol'):
            self.audit(self.fixture(),expected_version='v3',result_version='v2')

    def test_zero_responses_cannot_produce_native_v3_input_proof_pass(self):
        out=self.fixture();(out/'model_decisions.json').write_text('[]',encoding='utf-8')
        audit=self.audit(out,expected_version='v3',result_version='v3',model_calls=0)
        proof=json.loads((out/'native_v3_first_final_input_proof.json').read_text(encoding='utf-8'))
        self.assertEqual(proof['status'],'FAIL');self.assertEqual(proof['samples'],[])
        self.assertEqual(audit['status'],'FAIL')

    def test_audit_requires_native_launch_policy_to_match_frozen_variant(self):
        for policy in ('private_dinner_priority_02','private_dinner_priority_03'):
            with self.subTest(policy=policy):
                out=self.fixture();binding=out/'private_policy_binding.json'
                binding.write_text(json.dumps(dict(private_policy=policy,native_argument_private_policy=policy)),encoding='utf-8')
                audit=self.audit(out,private_policy=policy)
                self.assertEqual(audit['status'],'PASS');self.assertEqual(audit['private_policy'],policy)
                binding.write_text(json.dumps(dict(private_policy=policy,native_argument_private_policy='private_dinner_priority_01')),encoding='utf-8')
                audit=self.audit(out,private_policy=policy)
                self.assertEqual(audit['status'],'FAIL');self.assertFalse(audit['checks']['private_policy_launch_bound'])

    def test_head_artifacts_and_real_forward_counts_are_separate_from_generations(self):
        out=self.fixture();sample=out/'model_inputs/decision_0000'
        rows=json.loads((out/'model_decisions.json').read_text());rows[0].update(policy_kind='frozen_mlp_head',raw_text='WAIT')
        (out/'head_decisions.json').write_text(json.dumps(rows),encoding='utf-8')
        meta=json.loads((sample/'metadata.json').read_text());meta.update(protocol_version='v3',source_v2={'metadata_sha256':'x'*64},model_images=[{'sha256':'a'*64}]*3)
        (sample/'metadata.json').write_text(json.dumps(meta),encoding='utf-8')
        body=dict(policy_kind='frozen_mlp_head',generation_mode='NONE_CLASSIFIER_ARGMAX',image_groups=3,
            backbone_forward_calls=1,head_forward_calls=1,head_predictions=1,generated_tokens=0,head_checkpoint_sha256='a'*64,head_config_sha256='b'*64)
        for name,value in [('head_request.json',{}),('head_response.json',dict(body,schema='dinner_frozen_head_action_response_v1',action='WAIT')),
                           ('head_decision.json',dict(body,raw_text='WAIT'))]:(sample/name).write_text(json.dumps(value),encoding='utf-8')
        result=dict(policy_kind='frozen_mlp_head',mode='frozen_backbone_sft_head_native_evaluation',llm_generation_calls=0,
            **{k:body[k]for k in('generated_tokens','backbone_forward_calls','head_forward_calls','head_predictions','head_checkpoint_sha256','head_config_sha256')})
        freeze=dict(robot_controller='frozen_mlp_head',head_checkpoint_sha256='a'*64,head_config_sha256='b'*64)
        with patch('household_state_bench.dinner_native_crop_input.validate_native_crop_sample'):
            audit=self.audit(out,'v3','v3',result_extra=result,freeze_extra=freeze)
        self.assertEqual(audit['status'],'PASS');self.assertTrue(audit['checks']['explicit_head_counts_without_text_generation'])
        (out/'native_v3_first_final_input_proof.json').unlink();result['generated_tokens']=1
        with patch('household_state_bench.dinner_native_crop_input.validate_native_crop_sample'):
            audit=self.audit(out,'v3','v3',result_extra=result,freeze_extra=freeze)
        self.assertEqual(audit['status'],'FAIL');self.assertFalse(audit['checks']['explicit_head_counts_without_text_generation'])


if __name__=='__main__':unittest.main()
