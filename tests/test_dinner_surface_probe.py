"""CPU privacy/source-binding/strict-output checks; no real model queries."""
import json
from pathlib import Path
import unittest
import uuid

from household_state_bench.dinner_surface_probe import (
    PHYSICAL_QUESTION, SURFACE_LABELS, build_probe_request, parse_surface,
)
from household_state_bench.dinner_qwen_policy import digest

ROOT = Path(__file__).resolve().parents[1]


class DinnerSurfaceProbeTests(unittest.TestCase):
    def sample(self):
        from PIL import Image
        out = ROOT/'build/dinner-surface-probe-tests'/uuid.uuid4().hex
        out.mkdir(parents=True)
        rows = []
        for view, name, size, color in [('bird', 'model_bird.png', (1200,800), 'orange'),
                                        ('human', 'human.png', (128,128), 'green'),
                                        ('robot', 'robot.png', (128,128), 'blue')]:
            Image.new('RGB',size,color).save(out/name)
            rows.append(dict(view=view,path=name,sha256=digest((out/name).read_bytes()),tick=7))
        metadata = dict(schema='dinner_model_input_sample_v2',scenario_id='dinner_preparation_v4',
            protocol_version='v2',condition='identity_captioned',native_source_count=4,tick=7,
            viewer_progress_in_model_inputs=False,future_human_plan_included=False,
            model_image_order=['bird','human','robot'],model_images=rows,
            composition=dict(schema='dinner_overview_stove_composite_v2',canvas_size=[1200,800],
                single_projection=False,panes=[dict(source_view='bird',destination_rect=[0,175,600,450]),
                                               dict(source_view='stove',destination_rect=[600,100,600,600])]),
            private_policy='SECRET_POLICY',phase='SECRET_STAGE',own_ack_boundary='SECRET_ACK')
        (out/'metadata.json').write_text(json.dumps(metadata),encoding='utf-8')
        (out/'prompt.txt').write_text('SECRET_MISSION_AND_ACTION_LIST',encoding='utf-8')
        return out, metadata

    def test_strict_labels_have_no_repairs_or_semantic_labels(self):
        for label in SURFACE_LABELS:
            self.assertEqual(parse_surface(' \n'+label+'\n'),label)
        for raw in ('```SMOOTH_SURFACE```','SMOOTH_SURFACE because','{"label":"SMOOTH_SURFACE"}',
                    'READY','COOKED','smooth_surface','PIECES_VISIBLE\nUNKNOWN',None):
            with self.assertRaises(ValueError):parse_surface(raw)

    def test_only_three_original_images_and_one_physical_question_enter_wire(self):
        path, metadata = self.sample()
        payload,binding = build_probe_request(path)
        content = payload['messages'][0]['content']
        self.assertEqual([p['type']for p in content],['image_url']*3+['text'])
        self.assertEqual(content[-1]['text'],PHYSICAL_QUESTION)
        for secret in ('SECRET_POLICY','SECRET_STAGE','SECRET_ACK','SECRET_MISSION',str(path)):
            self.assertNotIn(secret,json.dumps(payload))
        self.assertEqual(binding['metadata_sha256'],digest((path/'metadata.json').read_bytes()))
        self.assertEqual([r['sha256']for r in binding['model_images']],
                         [r['sha256']for r in metadata['model_images']])
        self.assertEqual(payload['max_tokens'],32);self.assertEqual(payload['temperature'],0)
        self.assertFalse(payload['chat_template_kwargs']['enable_thinking'])

    def test_hash_order_and_right_stove_layout_fail_closed(self):
        path,m = self.sample()
        m['model_images'][1]['path']='robot.png'
        (path/'metadata.json').write_text(json.dumps(m),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'order/path'):build_probe_request(path)
        m['model_images'][1]['path']='human.png';m['composition']['panes'][1]['destination_rect'][0]=599
        (path/'metadata.json').write_text(json.dumps(m),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'right-stove'):build_probe_request(path)
        m['composition']['panes'][1]['destination_rect'][0]=600
        (path/'metadata.json').write_text(json.dumps(m),encoding='utf-8')
        (path/'human.png').write_bytes((path/'robot.png').read_bytes())
        with self.assertRaisesRegex(ValueError,'hash'):build_probe_request(path)

    def test_question_and_decoding_cannot_be_changed(self):
        path,_ = self.sample()
        for kwargs in (dict(question=PHYSICAL_QUESTION+'\nWhat should the robot do?'),dict(max_tokens=192),
                       dict(served_model='different-model')):
            with self.assertRaises(ValueError):build_probe_request(path,**kwargs)

    def test_plan_freezes_four_nonblind_assistant_references_not_task_trials(self):
        plan=json.loads((ROOT/'configs/dinner_surface_probe_v1.plan.json').read_text(encoding='utf-8'))
        self.assertEqual(plan['question'],PHYSICAL_QUESTION)
        self.assertEqual(plan['model_requests_sent'],0)
        self.assertEqual(plan['max_tokens'],32)
        self.assertEqual([r['case_id']for r in plan['cases']],['case01','case02','case03','case04'])
        self.assertEqual([r['assistant_reference']['reference']for r in plan['cases']],
                         ['PIECES_VISIBLE','SMOOTH_SURFACE','PIECES_VISIBLE','SMOOTH_SURFACE'])
        for case in plan['cases']:
            self.assertEqual(len(case['image_sha256']),3)
            self.assertTrue(case['assistant_reference']['frozen_before_queries'])
            self.assertEqual(case['assistant_reference']['annotator'],'assistant')
            self.assertEqual(case['assistant_reference']['blinding'],'NONBLIND_TO_SOURCE_PHASE_AND_PRIOR_OUTCOMES')


if __name__=='__main__':unittest.main()
