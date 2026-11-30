"""CPU request/privacy/decoding checks; mocked responses are not Qwen evidence."""
import ast
import importlib.util
import json
from pathlib import Path
import unittest
import uuid

from household_state_bench.family_qwen_policy import (
    IMAGE_TOKEN, MODEL_ID, MODEL_REVISION, SERVED_MODEL, LocalFamilyQwen,
    action_catalog, build_request, feedback_prompt, parse_action,
)
from household_state_bench.family_visualization import export_model_input_sample, load_inference_protocol

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('family_qwen_server_source',ROOT/'scripts/serve_family_qwen.py')
SERVER=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(SERVER)


class FamilyQwenPolicyTests(unittest.TestCase):
    def setUp(self):
        self.out=ROOT/'build/family-qwen-tests'/uuid.uuid4().hex;self.out.mkdir(parents=True)
        self.protocol=load_inference_protocol()

    def sample(self,condition='identity_captioned'):
        from PIL import Image
        frames={name:Image.new('RGB',(128,128),color)for name,color in
                [('bird',(255,0,0)),('human',(0,255,0)),('robot',(0,0,255))]}
        capture={'frames':frames,'projected_labels':[{'key':'reading_book','label':'SECRET_NEXT_ACTION',
                    'current_state':'PRIVATE_FUTURE','x':50,'y':60,'on_screen':True,'occlusion_tested':False}]}
        path=self.out/'sample'
        export_model_input_sample(path,capture,{'tick':7,'native_time_seconds':.7,'frame_id':7,'ack_id':2,
            'robot_action':'WAIT','human_action':'moving','captions':[],'current_objects':[]},condition=condition)
        return path

    def source(self,revision=MODEL_REVISION):
        root=self.out/'model';root.mkdir()
        (root/'download_provenance.json').write_text(json.dumps({'repo_id':MODEL_ID,'revision':revision}),encoding='utf-8')
        (root/'config.json').write_text('{"model_type":"qwen3_5"}',encoding='utf-8')
        return root

    def test_strict_static_grammar_rejects_repair_and_never_filters(self):
        self.assertEqual(len(action_catalog(self.protocol)),29)
        self.assertEqual(parse_action('  SUPPLY_ITEM reading_book\n',self.protocol)['object_id'],'reading_book')
        for raw in ('WAIT\nBecause I think so','```WAIT```','SUPPLY_ITEM pot','Wait','WAIT WAIT'):
            with self.assertRaises(ValueError):parse_action(raw,self.protocol)

    def test_only_three_current_images_static_goal_and_own_ack_enter_wire(self):
        path=self.sample()
        feedback=[dict(action='WAIT',outcome='WAIT_COMPLETED',success=True,tick_start=0,tick_end=7,detail='elapsed')]
        payload,info=build_request(path,feedback,self.protocol)
        content=payload['messages'][0]['content']
        self.assertEqual([row['type']for row in content],['image_url']*3+['text'])
        text=content[-1]['text']
        self.assertNotIn('SECRET_NEXT_ACTION',text);self.assertNotIn('PRIVATE_FUTURE',text)
        self.assertNotIn('private_priority_',text);self.assertNotIn('packed_count',text)
        self.assertIn('WAIT_COMPLETED',text)
        self.assertEqual(info['static_action_count'],29)
        self.assertEqual([r['view']for r in info['model_images']],['bird','human','robot'])
        messages,images=SERVER.decode_messages(payload,SERVED_MODEL)
        self.assertEqual(len(images),3);self.assertEqual(len(messages[0]['content']),4)

    def test_hash_protocol_and_image_order_are_enforced(self):
        path=self.sample();metadata=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
        (path/'human.png').write_bytes((path/'robot.png').read_bytes())
        with self.assertRaisesRegex(ValueError,'hash'):build_request(path,[],self.protocol)
        metadata['protocol_sha256']='0'*64;(path/'metadata.json').write_text(json.dumps(metadata),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'protocol'):build_request(path,[],self.protocol)

    def test_feedback_private_future_channels_rejected(self):
        row=dict(action='WAIT',outcome='WAIT_COMPLETED',success=True,tick_start=0,tick_end=7,detail='elapsed')
        for key in ('next_human_action','private_policy','packed_counts','recommended_action'):
            with self.assertRaises(ValueError):feedback_prompt([{**row,key:'secret'}])
        with self.assertRaises(ValueError):feedback_prompt([{**row,'tick_start':10}])

    def test_mock_client_keeps_raw_invalid_output_and_pinned_source(self):
        path=self.sample();root=self.source();calls=[]
        def transport(route,payload):
            calls.append(route)
            if route=='/v1/models':return {'data':[{'id':SERVED_MODEL,'root':str(root)}]}
            return dict(model=SERVED_MODEL,choices=[{'message':{'content':'WAIT\nSome explanation'},'finish_reason':'stop'}],
                        prompt_token_ids=[1,IMAGE_TOKEN,IMAGE_TOKEN,2,IMAGE_TOKEN,3,IMAGE_TOKEN])
        client=LocalFamilyQwen(8038,transport=transport)
        result=client.choose(path,[],self.protocol)
        self.assertIsNone(result['action']);self.assertEqual(result['raw_text'],'WAIT\nSome explanation')
        self.assertFalse(result['output_repaired']);self.assertTrue(result['model_request_sent'])
        self.assertEqual(result['image_groups'],3)
        self.assertTrue((path/'inference_request.json').exists());self.assertTrue((path/'inference_response.json').exists())
        with self.assertRaises(FileExistsError):client.choose(path,[],self.protocol)
        self.assertEqual(calls,['/v1/models','/v1/chat/completions'])

    def test_wrong_model_revision_rejected_before_any_completion(self):
        root=self.source('wrong');calls=[]
        def transport(route,payload):
            calls.append(route);return {'data':[{'id':SERVED_MODEL,'root':str(root)}]}
        with self.assertRaisesRegex(ValueError,'provenance'):LocalFamilyQwen(8038,transport=transport)
        self.assertEqual(calls,['/v1/models'])

    def test_wrong_image_processor_count_is_infrastructure_error_not_wait(self):
        path=self.sample();root=self.source()
        def transport(route,payload):
            if route=='/v1/models':return {'data':[{'id':SERVED_MODEL,'root':str(root)}]}
            return dict(model=SERVED_MODEL,choices=[{'message':{'content':'WAIT'}}],prompt_token_ids=[1,IMAGE_TOKEN])
        client=LocalFamilyQwen(8038,transport=transport)
        with self.assertRaisesRegex(ValueError,'three'):client.choose(path,[],self.protocol)
        self.assertTrue((path/'inference_error.json').exists());self.assertFalse((path/'decision.json').exists())

    def test_server_rejects_remote_image_or_changed_decoding(self):
        payload,_=build_request(self.sample(),[],self.protocol)
        payload['messages'][0]['content'][0]['image_url']['url']='https://example.invalid/image.png'
        with self.assertRaises(ValueError):SERVER.decode_messages(payload,SERVED_MODEL)
        payload['temperature']=.2
        with self.assertRaises(ValueError):SERVER.decode_messages(payload,SERVED_MODEL)

    def test_all_new_native_entry_sources_parse_in_python39(self):
        for name in ('scripts/run_family_qwen.py','scripts/serve_family_qwen.py',
                     'src/household_state_bench/family_qwen_policy.py','src/household_state_bench/native_family_qwen.py'):
            ast.parse((ROOT/name).read_text(encoding='utf-8'),feature_version=(3,9))


if __name__=='__main__':unittest.main()
