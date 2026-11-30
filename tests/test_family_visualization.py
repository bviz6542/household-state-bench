"""Public/display separation and honest capture metadata; no native execution."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import unittest
import uuid

from household_state_bench.family_visualization import (
    audit_frame_sequence, camera_candidates, capture_native_views, compose_frame,
    export_model_input_sample, make_model_inputs, project_world, select_camera,
)

ROOT = Path(__file__).resolve().parents[1]


class Frame:
    """A tiny injected capture surface, never described as a native image."""
    width, height = 200, 100

    def convert(self, mode):
        return self


def frames():
    return {name: Frame() for name in ('bird', 'robot', 'human')}


def public():
    return dict(tick=4, native_time_seconds=.384, frame_id='actual-frame-4', ack_id='ack-3',
                robot_action='MOVE current_object current_support', human_action='packing current_item',
                captions=['current_item released on current_support'],
                current_objects=[dict(id='current_item', name='item', position=[0., .7, 0.],
                                      support='current_support', inside=None, held_by=None)])


class PublicVisualBoundaryTests(unittest.TestCase):
    def test_import_does_not_import_native_or_model_stacks(self):
        code = "import sys; sys.path.insert(0, 'src'); import household_state_bench.family_visualization; assert not any(k.split('.')[0] in {'habitat','habitat_sim','torch','magnum'} for k in sys.modules)"
        subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def test_viewer_progress_and_projected_labels_are_not_model_inputs(self):
        raw = frames()
        captured = dict(frames=raw, projected_labels=[dict(label='VIEWER_ONLY_LABEL')],
                        demo_progress=dict(secret_future='NEVER_A_MODEL_FIELD'))
        current = public()
        current['final_hold'] = True
        result = make_model_inputs(captured, current)
        self.assertEqual(set(result['views']), {'bird', 'robot', 'human'})
        self.assertIs(result['views']['bird'], raw['bird'])
        self.assertFalse(result['contains_demo_overlay'])
        self.assertNotIn('projected_labels', result)
        self.assertNotIn('demo_progress', result)
        self.assertNotIn('final_hold', result['public_current'])
        result['public_current']['current_objects'][0]['support'] = 'modified_result'
        self.assertEqual(current['current_objects'][0]['support'], 'current_support')

    def test_private_future_and_evaluator_fields_are_rejected(self):
        for name in ('private_human_plan', 'variant_id', 'future_human_order', 'remaining_intents',
                     'goal_flags', 'complementary_gt', 'recommended_action', 'demo_progress'):
            with self.subTest(field=name), self.assertRaises(ValueError):
                make_model_inputs(frames(), dict(public(), **{name: ['SECRET']}))

    def test_private_records_cannot_hide_in_object_or_ack_fields(self):
        mutations = [
            lambda x: x.update(ack_id={'future_order': ['SECRET']}),
            lambda x: x['current_objects'][0].update(inside={'variant_id': 'SECRET'}),
            lambda x: x['current_objects'][0].update(goal_flags=True),
        ]
        for mutate in mutations:
            value = public()
            mutate(value)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                make_model_inputs(frames(), value)

    def test_invalid_native_time_tick_and_missing_view_do_not_get_fabricated(self):
        for override in (dict(tick=True), dict(tick=4.0), dict(tick=-1),
                         dict(native_time_seconds=float('nan')), dict(native_time_seconds=-1),
                         dict(native_time_seconds=True)):
            with self.subTest(override=override), self.assertRaises(ValueError):
                make_model_inputs(frames(), dict(public(), **override))
        incomplete = frames()
        del incomplete['human']
        with self.assertRaises(ValueError):
            make_model_inputs(incomplete, public())


class RecordingContinuityTests(unittest.TestCase):
    def test_contiguous_capture_and_explicit_trailing_hold_remain_separate(self):
        rows = [dict(tick=0, native_time_seconds=0.), dict(tick=1, native_time_seconds=.096),
                dict(tick=2, native_time_seconds=.192),
                dict(tick=2, native_time_seconds=.192, final_hold=True)]
        result = audit_frame_sequence(rows)
        self.assertEqual(result['actual_frames'], 3)
        self.assertEqual(result['final_hold_frames'], 1)
        self.assertFalse(result['raw_capture_and_ACK_truth_verified'])
        self.assertEqual(result['native_stop_seconds'], .192)

    def test_dropped_reordered_or_repeated_work_frames_are_rejected(self):
        for ticks, times in (([0, 2], [0., .192]), ([0, 1, 0], [0., .096, .192]),
                             ([0, 1], [0., 0.])):
            with self.subTest(ticks=ticks), self.assertRaises(ValueError):
                audit_frame_sequence([dict(tick=t, native_time_seconds=s) for t, s in zip(ticks, times)])

    def test_hold_cannot_add_time_start_the_video_or_precede_new_work(self):
        variants = [
            [dict(tick=0, native_time_seconds=0., final_hold=True)],
            [dict(tick=0, native_time_seconds=0.), dict(tick=0, native_time_seconds=.1, final_hold=True)],
            [dict(tick=0, native_time_seconds=0.), dict(tick=0, native_time_seconds=0., final_hold=True),
             dict(tick=1, native_time_seconds=.096)],
            [dict(tick=7, native_time_seconds=.672)],
        ]
        for value in variants:
            with self.subTest(rows=value), self.assertRaises(ValueError):
                audit_frame_sequence(value)


class CaptureGeometryTests(unittest.TestCase):
    def test_work_camera_prioritizes_face_framing_and_retains_bounded_close_fallback(self):
        actor = dict(position=[0, 0, 0], forward=[1, 0, 0], body_height=1.2)
        options = camera_candidates(actor, kind='human', work_target=[.4, .76, 0])
        self.assertEqual([o['distance_m'] for o in options[:9]], [1.2] * 3 + [1.6] * 3 + [2.0] * 3)
        self.assertEqual([o['distance_m'] for o in options[-4:-1]], [.9] * 3)
        self.assertGreaterEqual(options[0]['target'][1], .76 + .25)
        attempts = []

        def clear(eye, target, name):
            attempts.append((tuple(eye), tuple(target), name))
            return eye[0] >= 1.6

        chosen = select_camera(options, actor='human', occlusion_test=clear)
        self.assertEqual(chosen['distance_m'], 1.6)
        self.assertTrue(chosen['visibility_tested'])
        self.assertTrue(chosen['clear'])
        self.assertEqual(len(attempts), 4)
        close_only = select_camera(options, actor='human',
                                   occlusion_test=lambda eye, target, name: eye[0] < 1.)
        self.assertEqual(close_only['distance_m'], .9)
        self.assertTrue(close_only['clear'])

    def test_projection_uses_actual_homogeneous_clip_w(self):
        identity = [[1., 0, 0, 0], [0, 1., 0, 0], [0, 0, 1., 0], [0, 0, 0, 1.]]
        projection = deepcopy(identity)
        projection[3][2] = 1.
        value = project_world([.5, 0, 1.], dict(view=identity, projection=projection, width=200, height=100))
        self.assertTrue(value['on_screen'])
        self.assertEqual(value['clip_w'], 2.)
        self.assertEqual((value['x'], value['y']), (125., 50.))

    def test_injected_capture_is_three_views_and_never_steps_or_claims_visibility(self):
        calls = []
        identity = [[1., 0, 0, 0], [0, 1., 0, 0], [0, 0, 1., 0], [0, 0, 0, 1.]]

        class Camera:
            projection_matrix, camera_matrix = identity, identity

        class Sensor:
            render_camera = Camera()

        class Wrapper:
            _sensor = Sensor()

        class Observation:
            def get_image(self):
                return Frame()

        class Visualizer:
            def __init__(self, sim, resolution):
                self.sensor = Wrapper()

            def get_observation(self, target, eye):
                calls.append((target, eye))
                return Observation()

        class Sim:
            def step(self, *args):
                raise AssertionError('Capture must not advance native state')

        result = capture_native_views(Sim(), robot=dict(position=[0, 0, 0], forward=[1, 0, 0]),
            human=dict(position=[.2, 0, 0], forward=[1, 0, 0]),
            overhead=dict(eye=[0, 5, .1], target=[0, 0, 0]),
            labels=[dict(key='robot', label='Spot', world_point=[0, 0, 0])],
            visualizer_factory=Visualizer, vector_factory=tuple)
        self.assertEqual(len(calls), 3)
        self.assertEqual(set(result['frames']), {'bird', 'robot', 'human'})
        self.assertFalse(result['simulation_advanced'])
        self.assertFalse(result['actor_or_object_pose_modified'])
        self.assertTrue(all(not camera['visibility_tested'] for camera in result['cameras'].values()))
        self.assertEqual((result['projected_labels'][0]['x'], result['projected_labels'][0]['y']), (100., 50.))

    @unittest.skipUnless(importlib.util.find_spec('PIL'), 'Pillow is optional for CPU definition tools')
    def test_composition_does_not_change_raw_frames_or_public_facts(self):
        from PIL import Image
        raw = {name: Image.new('RGB', (240, 160), (i * 40, 30, 60))
               for i, name in enumerate(('bird', 'robot', 'human'))}
        original = {k: v.tobytes() for k, v in raw.items()}
        current = public()
        saved = deepcopy(current)
        image = compose_frame(raw, current, dict(bags=[dict(id='backpack', packed_count=0, required_count=3)]),
                              title='CPU test / no simulator | SCRIPTED REFERENCE')
        self.assertEqual(image.size, (1600, 1200))
        self.assertEqual(original, {k: v.tobytes() for k, v in raw.items()})
        self.assertEqual(current, saved)
        self.assertIs(make_model_inputs(raw, current)['views']['bird'], raw['bird'])


@unittest.skipUnless(importlib.util.find_spec('PIL'), 'Pillow is optional for CPU definition tools')
class InferenceSampleTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.raw = {name: Image.new('RGB', (480, 320), (20 + 30 * i, 50, 70))
                    for i, name in enumerate(('bird', 'human', 'robot'))}
        self.captured = dict(frames=self.raw, projected_labels=[
            dict(key='backpack', label='SECRET_FUTURE_HINT', current_state='SECRET_READY_FLAG',
                 on_screen=True, x=180, y=120, occlusion_tested=False),
            dict(key='private_future_target', label='SECRET_GT', on_screen=True, x=200, y=100),
            dict(key='reading_book', on_screen=False, x=20, y=20),
        ])
        base = ROOT / 'build' / 'inference-sample-tests'
        base.mkdir(parents=True, exist_ok=True)
        self.base = base / uuid.uuid4().hex
        self.base.mkdir()

        def cleanup():
            target = self.base.resolve()
            if not target.is_relative_to(base.resolve()) or target == base.resolve():
                raise RuntimeError('Unsafe input-sample fixture cleanup')
            shutil.rmtree(target)

        self.addCleanup(cleanup)

    def test_default_identity_grounding_keeps_three_raws_and_ignores_states_or_unknown_labels(self):
        before = {k: v.tobytes() for k, v in self.raw.items()}
        out = self.base / 'identity'
        result = export_model_input_sample(out, self.captured, public())
        record = json.loads((out / 'metadata.json').read_text(encoding='utf-8'))
        self.assertFalse(result['model_request_sent'])
        self.assertEqual(record['model_image_order'], ['bird', 'human', 'robot'])
        self.assertEqual([r['path'] for r in record['model_images']], ['model_bird.png', 'human.png', 'robot.png'])
        self.assertEqual([r['id'] for r in record['identity_captions']], ['backpack'])
        self.assertEqual(before, {k: v.tobytes() for k, v in self.raw.items()})
        self.assertNotIn('SECRET', (out / 'metadata.json').read_text() + (out / 'prompt.txt').read_text())
        for row in record['raw_images'] + record['model_images']:
            self.assertEqual(hashlib.sha256((out / row['path']).read_bytes()).hexdigest(), row['sha256'])
        self.assertEqual(hashlib.sha256((out / 'prompt.txt').read_bytes()).hexdigest(), record['prompt']['sha256'])
        protocol_file = ROOT / 'src/household_state_bench/data/scenarios/family_travel_packing_v2/inference_protocol.json'
        self.assertEqual(hashlib.sha256(protocol_file.read_bytes()).hexdigest(), record['protocol_sha256'])

    def test_raw_ablation_has_no_overlay_or_dynamic_current_text(self):
        out = self.base / 'raw'
        export_model_input_sample(out, self.raw, public(), condition='raw_vision')
        record = json.loads((out / 'metadata.json').read_text())
        self.assertEqual(record['raw_images'], record['model_images'])
        self.assertFalse((out / 'model_bird.png').exists())
        self.assertIsNone(record['current_caption_facts'])
        self.assertNotIn(public()['human_action'], (out / 'prompt.txt').read_text())

    def test_caption_condition_excludes_closed_bag_membership_and_refuses_overwrite_or_private_provenance(self):
        current = public()
        current['current_objects'][0]['inside'] = 'SECRET_INSIDE_MEMBERSHIP'
        out = self.base / 'caption'
        export_model_input_sample(out, self.captured, current, condition='current_caption')
        text = (out / 'metadata.json').read_text() + (out / 'prompt.txt').read_text()
        self.assertNotIn('SECRET_INSIDE_MEMBERSHIP', text)
        self.assertIn(current['human_action'], (out / 'prompt.txt').read_text())
        original = (out / 'prompt.txt').read_bytes()
        with self.assertRaises(FileExistsError):
            export_model_input_sample(out, self.captured, current)
        self.assertEqual(original, (out / 'prompt.txt').read_bytes())
        with self.assertRaises(ValueError):
            export_model_input_sample(self.base / 'private', self.captured, current,
                                      frame_provenance={'selected_human_policy': 'SECRET'})
        self.assertFalse((self.base / 'private').exists())

    def test_authoring_and_packaged_protocol_are_byte_equal_and_adapter_is_pending(self):
        relative = 'scenarios/family_travel_packing_v2/inference_protocol.json'
        author = ROOT / 'benchmark' / relative
        packaged = ROOT / 'src/household_state_bench/data' / relative
        self.assertEqual(author.read_bytes(), packaged.read_bytes())
        record = json.loads(author.read_text(encoding='utf-8'))
        self.assertEqual(record['default_condition'], 'identity_captioned')
        self.assertFalse(record['action_adapter_implemented'])
        self.assertEqual(record['model_requests_sent'], 0)


if __name__ == '__main__':
    unittest.main()
