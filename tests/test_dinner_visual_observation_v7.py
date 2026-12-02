"""CPU observation boundaries; synthetic matrices are not native validation."""
from copy import deepcopy
import ast
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from PIL import Image

from household_state_bench.dinner_visual_observation_v7 import (
    FixedKitchenObservation, audit_station_patch, compose_bird_observation,
    kitchen_candidates, public_stations, select_kitchen_camera,
)

ROOT = Path(__file__).resolve().parents[1]
IDENTITY = [[float(i == j) for j in range(4)] for i in range(4)]
STATIONS = dict(stove=[-.35, 0., 0.], serving_counter=[.35, 0., 0.],
                input_counter=[0., 0., 2.], sink=[-.5, 0., .3])


def camera(eye=(0., 2., 2.)):
    return dict(eye=list(eye), target=[0., .16, 0.], view=deepcopy(IDENTITY),
                projection=deepcopy(IDENTITY), width=600, height=600)


class DinnerVisualObservationV7Tests(unittest.TestCase):
    def test_import_is_native_free_and_python39_compatible(self):
        path = ROOT/'src/household_state_bench/dinner_visual_observation_v7.py'
        source = path.read_text(encoding='utf-8')
        ast.parse(source, feature_version=(3, 9))
        spec = importlib.util.spec_from_file_location('isolated_dinner_observation', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.CANVAS_SIZE, (1200, 800))

    def test_candidates_read_only_the_exact_static_geometry_contract(self):
        original = deepcopy(STATIONS)
        candidates = kitchen_candidates(STATIONS)
        self.assertEqual(len(candidates), 9)
        self.assertEqual(candidates, kitchen_candidates(STATIONS))
        self.assertEqual(STATIONS, original)
        self.assertEqual(len({tuple(c['target']) for c in candidates}), 1)
        self.assertTrue(all(c['eye'][2] > c['target'][2] for c in candidates))
        with self.assertRaises(ValueError):
            public_stations(dict(STATIONS, meal_ready=True))
        with self.assertRaises(ValueError):
            kitchen_candidates(dict(STATIONS, input_counter=[0., 0., 0.]))

    def test_real_ray_blockers_cannot_be_ignored_as_target_pot(self):
        cam = camera()
        blocker = lambda eye, target: [dict(object_id=99, ray_distance=.1)]
        audit = audit_station_patch(STATIONS['stove'], cam, blocker, target_ids=(7,))
        self.assertTrue(audit['padded'])
        self.assertFalse(audit['rays_clear'])
        own_surface = lambda eye, target: [dict(object_id=7, ray_distance=.1)]
        self.assertTrue(audit_station_patch(STATIONS['stove'], cam, own_surface,
                                          target_ids=(7,))['rays_clear'])

    def test_selector_preserves_failure_and_records_both_station_patches(self):
        def render(candidate):
            return Image.new('RGB', (600, 600), 'green'), dict(candidate,
                view=deepcopy(IDENTITY), projection=deepcopy(IDENTITY), width=600, height=600)
        selected = select_kitchen_camera(STATIONS, render_candidate=render,
                                          ray_hits=lambda eye, point: [])
        self.assertIsNotNone(selected['camera'])
        self.assertEqual(selected['audit']['candidate_count'], 9)
        self.assertEqual(set(selected['audit']['candidates'][0]['patches']), {'stove', 'serving_counter'})
        refused = select_kitchen_camera(STATIONS, render_candidate=render,
            ray_hits=lambda eye, point: [dict(object_id=123, ray_distance=.1)], initial_pot_native_id=7)
        self.assertIsNone(refused['camera'])
        self.assertIsNone(refused['image'])
        self.assertEqual(refused['audit']['status'], 'NOT_SELECTED')
        # An initial pot is only its own stove target, never a blanket occluder exemption.
        blocked_serving = select_kitchen_camera(STATIONS, render_candidate=render,
            ray_hits=lambda eye, point: [dict(object_id=7, ray_distance=.1)], initial_pot_native_id=7)
        self.assertIsNone(blocked_serving['camera'])

    def test_composite_preserves_pixels_aspect_and_separate_panel_transforms(self):
        global_bird = Image.new('RGB', (1200, 900), (220, 20, 20))
        kitchen = Image.new('RGB', (600, 600), (20, 220, 20))
        before = global_bird.tobytes(), kitchen.tobytes()
        image, metadata = compose_bird_observation(global_bird, kitchen)
        self.assertEqual(image.size, (1200, 800))
        self.assertEqual(metadata['panels']['global_bird']['content_rect'], [0, 175, 600, 625])
        self.assertEqual(metadata['panels']['kitchen']['content_rect'], [600, 100, 1200, 700])
        self.assertEqual(image.getpixel((300, 400)), (220, 20, 20))
        self.assertEqual(image.getpixel((900, 400)), (20, 220, 20))
        self.assertEqual(image.getpixel((300, 100)), (0, 0, 0))
        self.assertEqual((global_bird.tobytes(), kitchen.tobytes()), before)
        self.assertFalse(metadata['has_single_world_projection'])
        self.assertFalse(metadata['dynamic_text'])
        self.assertFalse(metadata['progress_or_readiness_drawn'])

    def test_capture_rejects_mixed_time_and_camera_drift_without_repair(self):
        item = object.__new__(FixedKitchenObservation)
        item.sim = SimpleNamespace(get_world_time=lambda: 1.696)
        item.closed, item.sequence, item.records = False, 0, io.StringIO()
        item.camera = camera(); item._frozen = deepcopy(item.camera)
        item._render = lambda candidate: (Image.new('RGB', (600, 600), 'green'), deepcopy(candidate))
        global_bird = Image.new('RGB', (1200, 900), 'red')
        global_camera = dict(camera(), width=1200, height=900,
                             capture_tick=17, capture_native_time_seconds=1.696)
        packet = item.capture(tick=17, native_time=1.696,
                              global_bird_image=global_bird, global_bird_camera=global_camera)
        self.assertEqual(packet['metadata']['total_proposed_model_images'], 3)
        self.assertEqual(packet['metadata']['total_policy_source_views'], 4)
        self.assertFalse(packet['metadata']['dynamic_state_text'])
        self.assertEqual(set(packet['metadata']['source_cameras']), {'global_bird', 'kitchen'})
        self.assertEqual(json.loads(item.records.getvalue())['model_queries'], 0)
        with self.assertRaises(ValueError):
            item.capture(tick=18, native_time=1.696,
                         global_bird_image=global_bird, global_bird_camera=global_camera)
        with self.assertRaises(RuntimeError):
            item.capture(tick=17, native_time=1.7,
                         global_bird_image=global_bird, global_bird_camera=global_camera)
        item.camera['eye'][0] += .1
        with self.assertRaises(RuntimeError):
            item.capture(tick=17, native_time=1.696,
                         global_bird_image=global_bird, global_bird_camera=global_camera)


if __name__ == '__main__':
    unittest.main()
