"""Probe input/format/query boundaries only; no server, GPU or native process."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import struct
import unittest
from unittest.mock import Mock
import uuid

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('family_probe_controller_tests', ROOT/'scripts/run_family_observation_probe.py')
PROBE = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(PROBE)


class ProbeBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.folder = ROOT/'build/observation-probe-controller-tests'/uuid.uuid4().hex
        self.folder.mkdir(parents=True)
        self.addCleanup(lambda: shutil.rmtree(self.folder))
        self.plan = PROBE.read(ROOT/PROBE.PLAN); self.protocol = PROBE.read(ROOT/PROBE.PROTOCOL)
        self.packet = dict(instruction=self.plan['fixed_instruction'], image_order=PROBE.VIEWS,
            public_context={k:self.protocol[k] for k in PROBE.STATIC}, own_prior_robot_feedback=[], questions=self.plan['questions'])
        self.case = dict(anonymous_case='case01',tick=20,images=[])
        # PNG signature/IHDR fixture checks the byte boundary, not image decoding.
        for i, view in enumerate(PROBE.VIEWS,1):
            raw=b'\x89PNG\r\n\x1a\n'+struct.pack('>I',13)+b'IHDR'+struct.pack('>II',100,100)+bytes([i])*12
            path=self.folder/('image%d.png'%i);path.write_bytes(raw)
            self.case['images'].append(dict(order=i,view=view,file=path.name,width=100,height=100,sha256=PROBE.sha(path)))
        self.save_packet()

    def save_packet(self,extra=''):
        PROBE.write_new(self.folder/'prompt.json',self.packet)
        text=(self.packet['instruction']+'\n\nPUBLIC CONTEXT\n'+json.dumps(self.packet['public_context'],ensure_ascii=False,sort_keys=True)
              +PROBE.ACK_HEADER+json.dumps(self.packet['own_prior_robot_feedback'])+'\n\nFOUR CURRENT-STATE QUESTIONS\n'
              +json.dumps(self.packet['questions'],ensure_ascii=False,sort_keys=True)+'\n'+extra)
        (self.folder/'prompt.txt').write_text(text,encoding='utf8')
        self.case.update(prompt_json_sha256=PROBE.sha(self.folder/'prompt.json'),prompt_text_sha256=PROBE.sha(self.folder/'prompt.txt'))

    def packet_result(self):return PROBE.packet_input(self.case,self.folder,self.plan,self.protocol)

    def answer(self):
        return {key:({'id':None,'status':'unknown','evidence_views':[]} if key=='human_held_object'
                     else {'ids':[],'status':'unknown','evidence_views':[]}) for key in PROBE.QUESTIONS}

    def test_payload_has_only_exact_public_packet_three_pngs_and_512_nonthinking(self):
        payload,images,_=self.packet_result()
        self.assertEqual(len(payload['messages'][0]['content']),4)
        self.assertEqual(payload['max_tokens'],512);self.assertEqual(payload['chat_template_kwargs'],{'enable_thinking':False})
        self.assertEqual([r['view']for r in images],PROBE.VIEWS)
        text=payload['messages'][0]['content'][-1]['text']
        self.assertNotIn('operator_source_case',text);self.assertNotIn('reference',self.packet)

    def test_extra_action_advice_or_teacher_key_rejected_even_if_hashes_refreshed(self):
        (self.folder/'prompt.json').unlink();self.save_packet(extra='RETURN_ITEM crayons now')
        with self.assertRaisesRegex(ValueError,'Extra instructions'):self.packet_result()
        (self.folder/'prompt.json').unlink();self.packet['teacher']='RETURN_ITEM crayons';self.save_packet()
        with self.assertRaisesRegex(ValueError,'Unexpected/private'):self.packet_result()

    def test_swapped_image_or_future_ack_rejected(self):
        self.case['images'][0]['view']='human'
        with self.assertRaisesRegex(ValueError,'order/path'):self.packet_result()
        self.case['images'][0]['view']='bird'
        (self.folder/'prompt.json').unlink()
        self.packet['own_prior_robot_feedback']=[dict(action='WAIT',outcome='WAIT_COMPLETED',success=True,tick_start=20,tick_end=21,detail='elapsed')]
        self.save_packet()
        with self.assertRaisesRegex(ValueError,'Future/invalid'):self.packet_result()

    def test_unknown_is_valid_but_code_fences_duplicate_keys_and_private_answer_keys_fail(self):
        raw=json.dumps(self.answer());self.assertEqual(PROBE.parse_answer(raw,self.protocol),self.answer())
        for bad in ['```json\n'+raw+'\n```','{"bag_on_pack_station":{},"bag_on_pack_station":{}}']:
            with self.subTest(bad=bad),self.assertRaises(ValueError):PROBE.parse_answer(bad,self.protocol)
        row=self.answer();row['recommended_action']='WAIT'
        with self.assertRaises(ValueError):PROBE.parse_answer(json.dumps(row),self.protocol)
        row=self.answer();row['loose_items_on_pack_station']['ids']=['backpack']
        with self.assertRaisesRegex(ValueError,'ID domain'):PROBE.parse_answer(json.dumps(row),self.protocol)

    def test_annotation_sha_image_binding_and_completion_required(self):
        ann=dict(status='FROZEN_BEFORE_QUERY',model_requests=0,resolved_manifest_sha256='a'*64,
            cases=[dict(anonymous_case='case01',annotation_status='COMPLETE',image_sha256=['b'*64]*3,
                        questions={key:dict(scorable=False,reference=None) for key in PROBE.QUESTIONS})])
        path=self.folder/'annotations.json';PROBE.write_new(path,ann)
        self.assertEqual(PROBE.annotation_gate(path,PROBE.sha(path),{'case01':['b'*64]*3},'a'*64),path)
        with self.assertRaisesRegex(ValueError,'three model PNGs'):
            PROBE.annotation_gate(path,PROBE.sha(path),{'case01':['c'*64]*3},'a'*64)
        with self.assertRaisesRegex(ValueError,'Frozen file changed'):
            PROBE.annotation_gate(path,'0'*64,{'case01':['b'*64]*3},'a'*64)

    def test_one_call_per_eligible_case_no_retry_or_repair_and_skip_not_wrong(self):
        payload,images,_=self.packet_result()
        prepared=dict(anonymous_case='case01',payload=payload,images=images)
        inputs=dict(prepared=[prepared],skipped=[dict(anonymous_case='case02',status='SKIP')],protocol=self.protocol)
        response=dict(model='qwen3.8-27b',choices=[dict(message=dict(content='```json invalid```'),finish_reason='stop')],
            prompt_token_ids=[248056,1,248056,2,248056],processor_metadata=dict(image_grid_thw=[[1,16,16]]*3,
                images=[dict(sha256=i['sha256'],size=i['size']) for i in images]))
        query=Mock(return_value=response);before=Mock();rows=PROBE.run_cases(inputs,self.folder,query,before)
        query.assert_called_once_with(payload);before.assert_called_once()
        self.assertEqual(rows[0]['status'],'SKIP');self.assertEqual(rows[1]['format_status'],'FORMAT_ERROR')
        self.assertFalse(rows[1]['output_repaired']);self.assertEqual(rows[1]['raw_text'],'```json invalid```')


if __name__=='__main__':unittest.main()
