"""CPU doubles verify Dinner wire binding; no real model/native evidence."""
import ast
import base64
import importlib.util
import json
from pathlib import Path
import unittest
import uuid

from household_state_bench.dinner_qwen_policy import (
    ASSISTANCE, IMAGE_TOKEN, MODEL_ID, MODEL_REVISION, SERVED_MODEL,
    LocalDinnerQwen, action_catalog, build_request, digest,
    freeze_own_ack_prefix, load_inference_protocol, parse_action, protocol_path,
)

ROOT = Path(__file__).resolve().parents[1]


class DinnerQwenPolicyTests(unittest.TestCase):
    def setUp(self):
        self.out = ROOT/'build/dinner-qwen-tests'/uuid.uuid4().hex
        self.out.mkdir(parents=True)
        self.protocol = load_inference_protocol()

    def sample(self, ack_prefix=None):
        from PIL import Image
        path = self.out/'sample'
        path.mkdir()
        images = []
        for view, color in [('bird', 'red'), ('human', 'green'), ('robot', 'blue')]:
            name = 'model_bird.png' if view == 'bird' else view+'.png'
            Image.new('RGB', (128, 128), color).save(path/name)
            images.append(dict(view=view, path=name, sha256=digest((path/name).read_bytes()), tick=9))
        prompt = self.protocol['neutral_prompt'].encode('utf-8')
        (path/'prompt.txt').write_bytes(prompt)
        prefix = [] if ack_prefix is None else ack_prefix
        ack_raw = freeze_own_ack_prefix(prefix, tick=9)
        (path/'own_ack_prefix.json').write_bytes(ack_raw)
        metadata = dict(schema='dinner_model_input_sample_v1', scenario_id='dinner_preparation_v4',
            protocol_version='v1', protocol_sha256_kind='packaged_file_bytes',
            protocol_sha256=digest(protocol_path().read_bytes()), condition='identity_captioned',
            identity_position_assistance=ASSISTANCE, privileged_current_state=False,
            viewer_progress_in_model_inputs=False, future_human_plan_included=False,
            same_simulation_tick=True, tick=9, native_time_seconds=.9, frame_id=9, ack_id=3,
            model_image_order=['bird', 'human', 'robot'], model_images=images,
            prompt=dict(path='prompt.txt', sha256=digest(prompt)),
            own_ack_boundary=dict(schema='dinner_own_ack_boundary_v1', path='own_ack_prefix.json',
                sha256=digest(ack_raw), prefix_count=len(prefix), selected_count=min(8, len(prefix)),
                event_prefix_ack_id=3, capture_tick=9, capture_frame_id=9,
                prefix_frozen_before_capture=True, selection='LAST_EIGHT_FROM_FROZEN_PREFIX'),
            operator_phase='SECRET_PRIVATE_FUTURE', native_progress={'meal_ready': True})
        (path/'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
        return path

    def metadata(self, path):
        return json.loads((path/'metadata.json').read_text(encoding='utf-8'))

    def save_metadata(self, path, metadata):
        (path/'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')

    def source(self, revision=MODEL_REVISION):
        path = self.out/'model'
        path.mkdir()
        (path/'download_provenance.json').write_text(json.dumps(dict(repo_id=MODEL_ID, revision=revision)), encoding='utf-8')
        (path/'config.json').write_text('{"model_type":"qwen3_5"}', encoding='utf-8')
        return path

    def ack(self, **changes):
        return dict(dict(action='WAIT', outcome='WAIT_COMPLETED', success=True,
            tick_start=0, tick_end=9, detail='elapsed one native second'), **changes)

    def test_protocol_copies_bind_actual_definition_and_static_twelve(self):
        source = ROOT/'benchmark/scenarios/dinner_preparation_v4/inference_protocol_v1.json'
        self.assertEqual(source.read_bytes(), protocol_path().read_bytes())
        definition = json.loads(source.with_name('definition.json').read_text(encoding='utf-8'))
        for key in ('ingredient_ids', 'table_setting_ids', 'final_dining_object_ids'):
            self.assertEqual(self.protocol[key], definition[key])
        self.assertEqual(self.protocol['object_ids'], [row['id'] for row in definition['task_objects']])
        self.assertEqual(self.protocol['task_object_count'], 11)
        self.assertEqual(self.protocol['final_dining_object_count'], 8)
        self.assertEqual(len(action_catalog(self.protocol)), 12)
        self.assertEqual(self.protocol['model_requests_sent'], 0)
        self.assertEqual(self.protocol['authoring_snapshot'], 'NOT_RUN')

    def test_exact_grammar_no_family_actions_old_draft_or_output_repair(self):
        for action in action_catalog(self.protocol):
            self.assertEqual(parse_action(' \n'+action+'\n', self.protocol)['text'], action)
        for raw in ['SET_TABLE plate_1', 'SERVE_POT meal_pot', 'SUPPLY_ITEM tomato_a',
                    'PLACE_SETTING tomato_a', 'WAIT\nBecause', '```WAIT```', 'WAIT WAIT']:
            with self.assertRaises(ValueError):
                parse_action(raw, self.protocol)
        protocol = dict(self.protocol, static_action_catalog=['WAIT'])
        with self.assertRaisesRegex(ValueError, 'twelve'):
            action_catalog(protocol)

    def test_wire_uses_only_three_exact_images_static_prompt_and_own_ack(self):
        path = self.sample([self.ack()])
        payload, info = build_request(path, [self.ack()], self.protocol)
        content = payload['messages'][0]['content']
        self.assertEqual([row['type'] for row in content], ['image_url']*3+['text'])
        for wire, image in zip(content[:3], info['model_images']):
            actual = base64.b64decode(wire['image_url']['url'].split(',', 1)[1])
            self.assertEqual(digest(actual), image['sha256'])
        text = content[-1]['text']
        self.assertNotIn('SECRET_PRIVATE_FUTURE', text)
        self.assertNotIn('meal_ready', text)
        self.assertNotIn(str(path), text)
        self.assertIn('WAIT_COMPLETED', text)
        self.assertEqual(info['static_action_count'], 12)
        self.assertEqual(payload['max_tokens'], 192)
        self.assertEqual(payload['temperature'], 0)
        self.assertFalse(payload['chat_template_kwargs']['enable_thinking'])
        spec = importlib.util.spec_from_file_location('unchanged_action_server', ROOT/'scripts/serve_family_qwen.py')
        server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(server)
        _, decoded = server.decode_messages(payload, SERVED_MODEL)
        self.assertEqual(len(decoded), 3)

    def test_current_tick_image_hash_and_privacy_declarations_are_required(self):
        path = self.sample()
        base = self.metadata(path)
        for change in [dict(protocol_sha256='0'*64), dict(privileged_current_state=True),
                       dict(future_human_plan_included=True), dict(viewer_progress_in_model_inputs=True),
                       dict(same_simulation_tick=False), dict(tick=True),
                       dict(model_image_order=['bird', 'robot', 'human'])]:
            self.save_metadata(path, dict(base, **change))
            with self.assertRaises(ValueError):
                build_request(path, [], self.protocol)
        changed = json.loads(json.dumps(base))
        changed['model_images'][2]['tick'] = 10
        self.save_metadata(path, changed)
        with self.assertRaisesRegex(ValueError, 'tick'):
            build_request(path, [], self.protocol)
        self.save_metadata(path, base)
        (path/'human.png').write_bytes((path/'robot.png').read_bytes())
        with self.assertRaisesRegex(ValueError, 'hash'):
            build_request(path, [], self.protocol)

    def test_self_consistent_hash_cannot_enable_dynamic_prompt_or_future_ack(self):
        path = self.sample()
        with self.assertRaisesRegex(ValueError, 'Future'):
            build_request(path, [self.ack(tick_end=10)], self.protocol)
        with self.assertRaisesRegex(ValueError, 'past'):
            build_request(path, [dict(self.ack(), next_human_action='secret')], self.protocol)
        metadata = self.metadata(path)
        raw = (path/'prompt.txt').read_bytes()+b'\nmeal_ready=true'
        (path/'prompt.txt').write_bytes(raw)
        metadata['prompt']['sha256'] = digest(raw)
        self.save_metadata(path, metadata)
        with self.assertRaisesRegex(ValueError, 'dynamic'):
            build_request(path, [], self.protocol)

    def test_same_tick_post_capture_ack_is_rejected_by_frozen_prefix(self):
        prior = self.ack()
        path = self.sample([prior])
        later = self.ack(action='SERVE_POT', outcome='REJECTED_PRECONDITION', success=False,
                         tick_start=9, tick_end=9, detail='POST_CAPTURE_SAME_TICK')
        with self.assertRaisesRegex(ValueError, 'frozen pre-capture'):
            build_request(path, [prior, later], self.protocol)
        payload, info = build_request(path, [prior], self.protocol)
        self.assertNotIn('POST_CAPTURE_SAME_TICK', payload['messages'][0]['content'][-1]['text'])
        self.assertEqual(info['own_ack_boundary']['prefix_count'], 1)

    def test_last_eight_are_selected_only_from_hash_bound_full_prefix(self):
        prefix = [self.ack(tick_start=i, tick_end=i, detail='captured_ack_'+str(i)) for i in range(10)]
        path = self.sample(prefix)
        payload, info = build_request(path, prefix, self.protocol)
        text = payload['messages'][0]['content'][-1]['text']
        self.assertNotIn('captured_ack_0', text)
        self.assertNotIn('captured_ack_1', text)
        self.assertIn('captured_ack_2', text)
        self.assertIn('captured_ack_9', text)
        self.assertEqual(info['own_ack_boundary']['prefix_count'], 10)
        self.assertEqual(info['own_ack_boundary']['selected_count'], 8)
        with self.assertRaisesRegex(ValueError, 'frozen pre-capture'):
            build_request(path, prefix[-8:], self.protocol)
        (path/'own_ack_prefix.json').write_bytes(freeze_own_ack_prefix(prefix[:-1], tick=9))
        with self.assertRaisesRegex(ValueError, 'hash/count'):
            build_request(path, prefix, self.protocol)

    def test_client_preserves_invalid_text_and_never_sends_duplicate_query(self):
        path, root = self.sample(), self.source()
        calls = []
        def transport(route, payload):
            calls.append(route)
            if route == '/v1/models':
                return dict(data=[dict(id=SERVED_MODEL, root=str(root))])
            return dict(model=SERVED_MODEL, choices=[dict(message=dict(content='SERVE_POT meal_pot'), finish_reason='stop')],
                prompt_token_ids=[1, IMAGE_TOKEN, IMAGE_TOKEN, 2, IMAGE_TOKEN, 3, IMAGE_TOKEN])
        client = LocalDinnerQwen(8847, transport=transport)
        result = client.choose(path, [], self.protocol)
        self.assertIsNone(result['action'])
        self.assertEqual(result['raw_text'], 'SERVE_POT meal_pot')
        self.assertFalse(result['output_repaired'])
        self.assertEqual(result['image_groups'], 3)
        with self.assertRaises(FileExistsError):
            client.choose(path, [], self.protocol)
        self.assertEqual(calls, ['/v1/models', '/v1/chat/completions'])

    def test_pinned_source_handshake_prevents_wrong_revision_query(self):
        root = self.source('wrong-revision')
        calls = []
        def transport(route, payload):
            calls.append(route)
            return dict(data=[dict(id=SERVED_MODEL, root=str(root))])
        with self.assertRaisesRegex(ValueError, 'provenance'):
            LocalDinnerQwen(8847, transport=transport)
        self.assertEqual(calls, ['/v1/models'])

    def test_full_prefix_validates_older_rows_and_keeps_execution_failure_truthful(self):
        failure=self.ack(action='SERVE_POT',outcome='EXECUTION_FAILED',success=False,
                         tick_start=0,tick_end=9,detail='Accepted macro failed during transport')
        path=self.sample([failure])
        payload,_=build_request(path,[failure],self.protocol)
        self.assertIn('EXECUTION_FAILED',payload['messages'][0]['content'][-1]['text'])
        self.assertNotIn('REJECTED_PRECONDITION',payload['messages'][0]['content'][-1]['text'])
        rows=[self.ack(tick_start=i,tick_end=i,detail='row_'+str(i))for i in range(10)]
        rows[0]['next_human_action']='PRIVATE_POISON_OUTSIDE_LAST_EIGHT'
        with self.assertRaisesRegex(ValueError,'past'):
            freeze_own_ack_prefix(rows,tick=9)
        with self.assertRaisesRegex(ValueError,'outcome/success'):
            freeze_own_ack_prefix([dict(failure,success=True)],tick=9)

    def test_wrong_processor_group_count_is_error_not_repaired_wait(self):
        path, root = self.sample(), self.source()
        def transport(route, payload):
            if route == '/v1/models':
                return dict(data=[dict(id=SERVED_MODEL, root=str(root))])
            return dict(model=SERVED_MODEL, choices=[dict(message=dict(content='WAIT'))], prompt_token_ids=[1, IMAGE_TOKEN])
        with self.assertRaisesRegex(ValueError, 'three'):
            LocalDinnerQwen(8847, transport=transport).choose(path, [], self.protocol)
        self.assertTrue((path/'inference_error.json').is_file())
        self.assertFalse((path/'decision.json').exists())

    def test_new_module_python39_and_no_native_imports(self):
        path = ROOT/'src/household_state_bench/dinner_qwen_policy.py'
        tree = ast.parse(path.read_text(encoding='utf-8'), feature_version=(3, 9))
        imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        forbidden={'habitat','habitat_sim','magnum','torch','transformers'}
        self.assertFalse(any((name or '').split('.')[0] in forbidden for name in imports))


if __name__ == '__main__':
    unittest.main()
