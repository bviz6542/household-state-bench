"""Read-only wire-span/own-prefix regressions using CPU native-input doubles."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import uuid

from household_state_bench import dinner_full_own_ack_probe as probe
from household_state_bench.dinner_native_crop_input import export_dinner_native_crop_input
from household_state_bench.dinner_qwen_policy import build_request, freeze_own_ack_prefix, load_inference_protocol

ROOT=Path(__file__).resolve().parents[1]


class FullOwnAckProbeTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.sample=ROOT/'build/dinner-full-own-ack-tests'/uuid.uuid4().hex
        matrix=[[1.,0,0,0],[0,1.,0,0],[0,0,1.,0],[0,0,0,1.]]
        frames=dict(bird=Image.new('RGB',(1200,900),'red'),human=Image.new('RGB',(128,128),'green'),robot=Image.new('RGB',(128,128),'blue'))
        capture=dict(frames=frames,cameras={v:dict(view=deepcopy(matrix),projection=deepcopy(matrix),width=f.width,height=f.height)for v,f in frames.items()},identity_positions=[dict(key='meal_pot',world_point=[0.,0.,0.])])
        info=dict(tick=100,native_time_seconds=10.,frame_id=101,ack_id=200,same_simulation_tick=True,
            simulation_advanced=False,view_ticks={v:100 for v in frames},view_native_times={v:10. for v in frames})
        stove=dict(frame=Image.new('RGB',(600,600),'orange'),camera=dict(view=deepcopy(matrix),projection=deepcopy(matrix),width=600,height=600),tick=100,native_time_seconds=10.,frame_id=101)
        keys=['fridge','input_counter','sink','chopping_board','stove','cupboard','dining_table']
        anchors=dict(zip(keys,[[-.75,.7,0],[-.25,.7,0],[.25,.7,0],[.75,.7,0],[-.65,-.65,0],[0,-.65,0],[.65,-.65,0]]))
        self.prefix=[dict(action='WAIT',outcome='WAIT_COMPLETED',success=True,tick_start=i*10,tick_end=(i+1)*10,detail='actual_own_ack_'+str(i))for i in range(10)]
        export_dinner_native_crop_input(self.sample,capture,info,region_anchors=anchors,own_ack_prefix=self.prefix,stove_capture=stove)
        self.protocol=load_inference_protocol('v3')
        self.original,self.inputs=build_request(self.sample,self.prefix,self.protocol)
        self.save('inference_request.json',self.original)
        images=[]
        for view,name in [('bird','model_bird.png'),('human','human.png'),('robot','robot.png')]:
            with Image.open(self.sample/name)as image:size=[image.width,image.height]
            images.append(dict(sha256=probe.digest((self.sample/name).read_bytes()),size=size))
        self.response=dict(model=probe.SERVED_MODEL,choices=[dict(message=dict(content='WAIT'),finish_reason='stop',token_ids=[7])],
            prompt_token_ids=[1,probe.IMAGE_TOKEN,probe.IMAGE_TOKEN,2,probe.IMAGE_TOKEN,3,probe.IMAGE_TOKEN],
            processor_metadata=dict(image_grid_thw=[[1,1,1]]*3,images=images))
        self.save('inference_response.json',self.response)
        self.decision=dict(status='RESPONSE_RECEIVED',model_request_sent=True,model=probe.MODEL_ID,revision=probe.MODEL_REVISION,
            served_model=probe.SERVED_MODEL,image_groups=3,output_repaired=False,raw_text='WAIT',
            request_sha256=probe.digest(probe.wire_bytes(self.original)),input_metadata=self.inputs)
        self.save('decision.json',self.decision)

    def save(self,name,value):
        (self.sample/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

    def test_only_list_span_changes_and_every_source_file_remains_unchanged(self):
        before={p:probe.digest((self.sample/p).read_bytes())for p in probe.REQUIRED_FILES}
        with patch('urllib.request.urlopen',side_effect=AssertionError('No model/network calls')):
            payload,binding=probe.build_probe_request(self.sample)
        original=deepcopy(self.original);newtext=payload['messages'][0]['content'][-1]['text']
        oldtext=original['messages'][0]['content'][-1]['text'];start,end=binding['changed_json_span']
        full=json.dumps(json.loads((self.sample/'own_ack_prefix.json').read_text(encoding='utf-8')),ensure_ascii=False)
        self.assertEqual(newtext[:start],oldtext[:start]);self.assertEqual(newtext[start+len(full):],oldtext[end:])
        original['messages'][0]['content'][-1]['text']=newtext;self.assertEqual(original,payload)
        self.assertIn('actual_own_ack_0',newtext);self.assertNotIn('actual_own_ack_0',oldtext)
        self.assertEqual(binding['original_window_count'],8);self.assertEqual(binding['full_window_count'],10)
        self.assertEqual(binding['source_files'],before)
        self.assertEqual(before,{p:probe.digest((self.sample/p).read_bytes())for p in probe.REQUIRED_FILES})
        self.assertEqual(len(binding['source_files']),17);self.assertEqual(payload['max_tokens'],192)
        self.assertEqual(binding['counterfactual_request_sha256'],probe.digest(probe.wire_bytes(payload)))
        self.assertNotEqual(binding['original_request_sha256'],binding['original_wire_request_sha256'])
        self.assertFalse(binding['native_execution']);self.assertEqual(binding['native_action_acceptance'],'NOT_EVALUATED')

    def test_later_same_tick_ack_cannot_extend_saved_capture_history(self):
        later=dict(action='WAIT',outcome='WAIT_COMPLETED',success=True,tick_start=100,tick_end=100,detail='POST_CAPTURE')
        (self.sample/'own_ack_prefix.json').write_bytes(freeze_own_ack_prefix(self.prefix+[later],tick=100))
        with self.assertRaisesRegex(ValueError,'hash/count'):probe.build_probe_request(self.sample)

    def test_original_wire_goal_or_image_change_cannot_be_silently_rebuilt(self):
        changed=deepcopy(self.original);changed['messages'][0]['content'][-1]['text']+='\nAct now'
        self.save('inference_request.json',changed)
        with self.assertRaisesRegex(ValueError,'Original wire'):probe.build_probe_request(self.sample)
        changed=deepcopy(self.original);changed['messages'][0]['content'][0]=deepcopy(changed['messages'][0]['content'][1])
        self.save('inference_request.json',changed)
        with self.assertRaisesRegex(ValueError,'Original wire'):probe.build_probe_request(self.sample)

    def test_response_and_recorded_decision_must_refer_to_that_exact_wire(self):
        self.decision['request_sha256']='0'*64;self.save('decision.json',self.decision)
        with self.assertRaisesRegex(ValueError,'response/decision/request'):probe.build_probe_request(self.sample)

    def test_missing_archive_is_not_a_guessed_or_partial_source_binding(self):
        (self.sample/'source_v2/stove.png').unlink()
        with self.assertRaises(FileNotFoundError):probe.build_probe_request(self.sample)

    def test_strict_action_parser_never_claims_native_acceptance(self):
        self.assertEqual(probe.parse_action(' SERVE_POT\n')['text'],'SERVE_POT')
        for raw in ('SERVE_POT meal_pot','```WAIT```','WAIT because','SMOOTH_SURFACE'):
            with self.assertRaises(ValueError):probe.parse_action(raw)


if __name__=='__main__':unittest.main()
