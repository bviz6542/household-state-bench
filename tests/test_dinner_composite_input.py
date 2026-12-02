"""CPU-only four-source composite/privacy/integrity checks; not model evidence."""
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest
import uuid

from household_state_bench.dinner_composite_input import export_dinner_composite_input, REGIONS
from household_state_bench.dinner_qwen_policy import (
    action_catalog, build_request, digest, load_inference_protocol, protocol_path,
)

ROOT = Path(__file__).resolve().parents[1]


class DinnerCompositeTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.base = ROOT/'build/dinner-composite-tests'/uuid.uuid4().hex
        self.base.mkdir(parents=True)
        self.out = self.base/'sample'
        matrix = [[1., 0, 0, 0], [0, 1., 0, 0], [0, 0, 1., 0], [0, 0, 0, 1.]]
        self.frames = dict(bird=Image.new('RGB', (1200, 900), 'red'),
                           human=Image.new('RGB', (128, 128), 'green'),
                           robot=Image.new('RGB', (128, 128), 'blue'))
        self.cameras = {v:dict(view=deepcopy(matrix), projection=deepcopy(matrix),
                              width=f.width, height=f.height) for v, f in self.frames.items()}
        self.capture = dict(frames=self.frames, cameras=self.cameras,
                            identity_positions=[dict(key='meal_pot', world_point=[.2, .1, 0.])])
        self.info = dict(tick=7, native_time_seconds=.7, frame_id=9, ack_id=12,
            same_simulation_tick=True, simulation_advanced=False,
            view_ticks={v:7 for v in self.frames}, view_native_times={v:.7 for v in self.frames})
        self.stove = dict(frame=Image.new('RGB', (600, 600), 'orange'),
            camera=dict(view=deepcopy(matrix), projection=deepcopy(matrix), width=600, height=600),
            tick=7, native_time_seconds=.7, frame_id=9)
        points = [[-.75, .7, 0], [-.25, .7, 0], [.25, .7, 0], [.75, .7, 0],
                  [-.65, -.65, 0], [0, -.65, 0], [.65, -.65, 0]]
        self.anchors = dict(zip(REGIONS, points))

    def export(self, **kwargs):
        return export_dinner_composite_input(self.out, self.capture, self.info,
            region_anchors=self.anchors, own_ack_prefix=[], stove_capture=self.stove, **kwargs)

    def metadata(self):
        return json.loads((self.out/'metadata.json').read_text(encoding='utf-8'))

    def save_metadata(self, metadata):
        (self.out/'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')

    def test_four_raw_sources_three_wire_images_and_unmodified_stove_pane(self):
        from PIL import Image
        self.export(provenance=dict(source_run_id='SECRET_OPERATOR_PHASE_NOT_PUBLIC'))
        m = self.metadata()
        self.assertEqual(m['raw_image_order'], ['bird', 'human', 'robot', 'stove'])
        self.assertEqual(len(m['native_source_cameras']), 4)
        self.assertFalse(m['composition']['single_projection'])
        self.assertNotIn('camera', m['composition'])
        with Image.open(self.out/'model_bird.png') as image:
            self.assertEqual(image.size, (1200, 800))
            self.assertEqual(image.crop((600, 100, 1200, 700)).tobytes(), self.stove['frame'].tobytes())
        for view in ('bird', 'human', 'robot'):
            with Image.open(self.out/(view+'.png')) as image:
                self.assertEqual(image.tobytes(), self.frames[view].tobytes())
        payload, info = build_request(self.out, [], load_inference_protocol('v2'))
        self.assertEqual(len(payload['messages'][0]['content']), 4)
        self.assertEqual(info['protocol_version'], 'v2')
        self.assertNotIn('SECRET_OPERATOR_PHASE', payload['messages'][0]['content'][-1]['text'])
        self.assertEqual(payload['max_tokens'], 192)
        self.assertEqual(info['static_action_count'], 12)
        label = next(r for r in m['identity_captions'] if r['id'] == 'meal_pot')
        self.assertEqual(label['canvas_pixel'], [label['native_source_pixel'][0]*.5,
                                                label['native_source_pixel'][1]*.5+175])

    def test_mixed_stove_time_or_extra_private_data_rejected_before_output(self):
        for field, value in [('tick', 8), ('native_time_seconds', .8), ('frame_id', 10), ('meal_ready', True)]:
            old = deepcopy(self.stove)
            self.stove[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.export()
            self.stove = old
        self.capture['identity_positions'][0]['current_state'] = 'SECRET_NEXT_ACTION'
        with self.assertRaises(ValueError):
            self.export()
        self.assertFalse(self.out.exists())

    def test_affine_mismatch_missing_source_and_same_tick_ack_rejected(self):
        self.export()
        protocol = load_inference_protocol('v2'); original = self.metadata()
        changed = deepcopy(original); changed['composition']['panes'][0]['affine'][1][2] = 174
        self.save_metadata(changed)
        with self.assertRaisesRegex(ValueError, 'affine'):
            build_request(self.out, [], protocol)
        self.save_metadata(original)
        later = dict(action='WAIT', outcome='WAIT_COMPLETED', success=True,
                     tick_start=7, tick_end=7, detail='POST_CAPTURE_SAME_TICK')
        with self.assertRaisesRegex(ValueError, 'frozen pre-capture'):
            build_request(self.out, [later], protocol)
        (self.out/'stove.png').unlink()
        with self.assertRaises(FileNotFoundError):
            build_request(self.out, [], protocol)

    def test_composite_stove_pixel_changes_fail_even_with_updated_png_hashes(self):
        from PIL import Image
        self.export(); m = self.metadata()
        with Image.open(self.out/'model_bird.png') as image:
            image.putpixel((700, 200), (0, 0, 0)); image.save(self.out/'model_bird.png')
        sha = digest((self.out/'model_bird.png').read_bytes())
        m['composition']['composite_sha256'] = sha; m['model_images'][0]['sha256'] = sha
        self.save_metadata(m)
        with self.assertRaisesRegex(ValueError, 'raw pixels'):
            build_request(self.out, [], load_inference_protocol('v2'))

    def test_source_hash_and_tracking_view_linkage_are_verified(self):
        self.export(); m = self.metadata()
        changed = deepcopy(m); changed['model_images'][1]['sha256'] = m['raw_images'][2]['sha256']
        self.save_metadata(changed)
        with self.assertRaisesRegex(ValueError, 'linkage'):
            build_request(self.out, [], load_inference_protocol('v2'))
        self.save_metadata(m)
        (self.out/'stove.png').write_bytes((self.out/'bird.png').read_bytes())
        with self.assertRaisesRegex(ValueError, 'source PNG hash'):
            build_request(self.out, [], load_inference_protocol('v2'))

    def test_v1_bytes_defaults_and_action_catalog_preserved(self):
        self.assertEqual(digest(protocol_path('v1').read_bytes()),
                         'b1a9faa8788c1b681a1c69479b88e9fcca7c10e025757e01dbec0b8b0f8ceb24')
        v1, v2 = load_inference_protocol(), load_inference_protocol('v2')
        self.assertEqual(v1['public_protocol_version'], 'v1')
        self.assertEqual(action_catalog(v1), action_catalog(v2))
        self.assertEqual(v1['public_mission'], v2['public_mission'])
        self.assertEqual(v2['public_evaluation_limits']['invalid_or_rejected_control_step_nominal_seconds'], .1)
        self.assertTrue(v2['public_evaluation_limits']['actual_elapsed_native_world_time_recorded'])
        self.assertIn('nominal dt 0.1 seconds', v2['neutral_prompt'])
        source = ROOT/'benchmark/scenarios/dinner_preparation_v4/inference_protocol_v2.json'
        self.assertEqual(source.read_bytes(), protocol_path('v2').read_bytes())
        with self.assertRaises(ValueError):
            load_inference_protocol('v4')


if __name__ == '__main__':
    unittest.main()
