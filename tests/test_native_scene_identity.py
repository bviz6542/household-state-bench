"""Read-only native identity API doubles; no simulator/model import or launch."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from household_state_bench.native_scene_identity import capture_native_scene_identity
from household_state_bench.exercise_session_qwen_v3 import ExerciseSessionRuntimeV3
from household_state_bench.exercise_session_runtime_v2 import ExerciseSessionRuntimeV2


class Transform:
    def __init__(self):
        self.value = np.eye(4)
        self.value[:3, 3] = [1., 2., 3.]

    def transform_point(self, value):
        return self.value[:3, :3]@np.asarray(value)+self.value[:3, 3]

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.value, dtype=dtype)


def node(empty=False):
    return SimpleNamespace(cumulative_bb=SimpleNamespace(
        min=[float('inf')]*3 if empty else [-.1, -.2, -.3],
        max=[float('-inf')]*3 if empty else [.1, .2, .3]), absolute_transformation=Transform())


def world():
    rigid = SimpleNamespace(object_id=92, motion_type='STATIC', root_scene_node=node())
    ao = SimpleNamespace(object_id=230, motion_type='STATIC', root_scene_node=node(),
        get_link_ids=lambda: [2, 3], link_object_ids={237: 2, 238: 3},
        get_link_name=lambda index: {2: 'door', 3: 'empty_visual'}[index],
        get_link_scene_node=lambda index: node(empty=index == 3))
    rom = SimpleNamespace(get_object_handles=lambda: ['rug'], get_object_by_handle=lambda handle: rigid)
    aom = SimpleNamespace(get_object_handles=lambda: ['cabinet'], get_object_by_handle=lambda handle: ao)
    sim = SimpleNamespace(get_world_time=lambda: 0., get_rigid_object_manager=lambda: rom,
        get_articulated_object_manager=lambda: aom,
        step=Mock(side_effect=AssertionError('Read-only capture stepped')),
        cast_ray=Mock(side_effect=AssertionError('Read-only capture issued an extra ray')))
    mn = SimpleNamespace(Vector3=lambda *value: np.asarray(value))
    return sim, mn, ao


class CurrentIdentities(unittest.TestCase):
    def test_actual_object_id_maps_to_local_link_and_world_visual_bounds(self):
        sim, mn, ao = world()
        before = ao.root_scene_node.absolute_transformation.value.copy()
        result = capture_native_scene_identity(sim, mn, np, actor_objects={1: ao}, requested_ids=(237,), tick=73)
        match = result['requested_id_matches']['237']
        self.assertEqual(len(match), 1)
        self.assertEqual((match[0]['native_id'], match[0]['local_link_index']), (237, 2))
        self.assertEqual(match[0]['actual_link_name'], 'door')
        self.assertEqual(match[0]['parent_root_native_id'], 230)
        self.assertEqual(match[0]['actor_uid'], 1)
        np.testing.assert_allclose(match[0]['min_world'], [.9, 1.8, 2.7])
        np.testing.assert_array_equal(ao.root_scene_node.absolute_transformation.value, before)
        sim.step.assert_not_called(); sim.cast_ray.assert_not_called()
        self.assertFalse(result['policy_input'])

    def test_unavailable_visual_geometry_is_retained_without_erasing_target_identity(self):
        sim, mn, _ = world()
        result = capture_native_scene_identity(sim, mn, np, requested_ids=(237, 238, 999))
        self.assertTrue(result['requested_id_matches']['237'][0]['bounds_available'])
        empty = result['requested_id_matches']['238'][0]
        self.assertFalse(empty['bounds_available'])
        self.assertIn('bounds_error', empty)
        self.assertEqual(empty['actual_link_name'], 'empty_visual')
        self.assertEqual(result['requested_id_matches']['999'], [])

    def test_inverted_mapping_and_native_clock_advance_cannot_pass(self):
        sim, mn, ao = world()
        ao.link_object_ids = {2: 237}
        with self.assertRaisesRegex(ValueError, 'orientation'):
            capture_native_scene_identity(sim, mn, np)
        sim, mn, _ = world()
        sim.get_world_time = Mock(side_effect=[0., .1])
        with self.assertRaisesRegex(RuntimeError, 'advanced'):
            capture_native_scene_identity(sim, mn, np)

    def test_original_bar_guard_exception_survives_failed_diagnostic_and_io(self):
        runtime = object.__new__(ExerciseSessionRuntimeV3)
        event = dict(event='bar_sweep_blocked', tick=73, hits=[dict(id=237)])
        runtime.w = SimpleNamespace(tick=73, events=[event], sim=object(), mn=object(), np=np,
            actor=lambda uid: SimpleNamespace(sim_obj=object()), write=Mock(side_effect=OSError('disk error')))
        original = RuntimeError('Original full2.2m bar obstruction')
        with patch.object(ExerciseSessionRuntimeV2, 'sweep', side_effect=original), \
                patch('household_state_bench.native_scene_identity.capture_native_scene_identity', side_effect=ValueError('API error')):
            with self.assertRaises(RuntimeError) as error:
                runtime.sweep('barbell', None, None, 0)
        self.assertIs(error.exception, original)

    def test_passing_original_sweep_does_not_add_diagnostic_queries(self):
        runtime = object.__new__(ExerciseSessionRuntimeV3)
        with patch.object(ExerciseSessionRuntimeV2, 'sweep', return_value=None) as original, \
                patch('household_state_bench.native_scene_identity.capture_native_scene_identity') as capture:
            runtime.sweep('barbell', None, None, 0)
        original.assert_called_once(); capture.assert_not_called()


if __name__ == '__main__':
    unittest.main()
