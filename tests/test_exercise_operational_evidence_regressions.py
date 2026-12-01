"""Three new evidence regressions only; no old trial/SDK/native execution."""
import copy
import importlib.util
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest
import uuid

import numpy as np

from household_state_bench.exercise_operational_prerequisite_v1 import (
    fit_sample_preserving_failure, stored_joint_values,
)


class EvidenceRegressions(unittest.TestCase):
    def setUp(self):
        self.repo = Path(__file__).resolve().parents[1]
        self.folder = self.repo/'build'/('operational-evidence-'+uuid.uuid4().hex)
        self.folder.mkdir(parents=True)

    def tearDown(self):
        assert self.folder.resolve().is_relative_to((self.repo/'build').resolve())
        shutil.rmtree(self.folder)

    def test_failed_fit_history_and_current_pose_are_durable_before_restore(self):
        events = []
        matrix = [[float(i == j) for j in range(4)] for i in range(4)]
        native = SimpleNamespace(joint_positions=[np.float32(.6)], transformation=matrix,
            get_link_scene_node=lambda index:SimpleNamespace(absolute_transformation=SimpleNamespace(
                translation=np.asarray([index, .2, .3], dtype=np.float32))))
        human = SimpleNamespace(sim_obj=native, base_transformation=matrix, offset_transform=matrix,
            ee_transform=lambda index:SimpleNamespace(translation=np.asarray([index, .4, .5], dtype=np.float32)))
        world = SimpleNamespace(out=self.folder, tick=0, actor=lambda uid:human,
            sim=SimpleNamespace(get_world_time=lambda:0.), matrix_rows=lambda value:copy.deepcopy(value),
            items={'barbell':SimpleNamespace(transformation=matrix)})
        failure = RuntimeError('Synthetic native fit residual rejected')
        names = {name:i for i, name in enumerate(('left_ankle', 'right_ankle', 'left_foot', 'right_foot',
                                                  'left_knee', 'right_knee', 'spine3', 'neck', 'head'))}
        retarget = SimpleNamespace(history=[], names=names)
        def fit(index):
            events.append('fit_failed')
            retarget.history.append(dict(source_index=index, hand_errors_m=[np.float32(.2)],
                                         native_joint_positions=list(native.joint_positions), native_pose_verified=False))
            raise failure
        def restore():
            saved = json.loads((self.folder/'component_static_fit_failure_before_restore.json').read_text(encoding='utf-8'))
            events.append('failure_record_already_saved')
            self.assertEqual(saved['source_index'], 78)
            self.assertIn('Synthetic native fit', saved['exception'])
            self.assertAlmostEqual(saved['current_native_pose']['joint_positions'][0], .6)
            self.assertIn('hand_EE1', saved['current_native_pose'])
            self.assertIn('left_foot', saved['current_native_pose'])
            self.assertIn('spine3', saved['current_native_pose'])
            self.assertFalse(saved['retarget_history'][0]['native_pose_verified'])
            native.joint_positions = [np.float32(0.)]
            events.append('restore')
        retarget.fit, retarget.restore = fit, restore
        with self.assertRaises(RuntimeError) as caught:
            try:
                fit_sample_preserving_failure(world, retarget, 78)
            finally:
                retarget.restore()
        self.assertIs(caught.exception, failure)
        self.assertEqual(events, ['fit_failed', 'failure_record_already_saved', 'restore'])
        saved = json.loads((self.folder/'component_static_fit_failure_before_restore.json').read_text(encoding='utf-8'))
        self.assertAlmostEqual(saved['retarget_history'][0]['native_joint_positions'][0], .6)
        self.assertEqual(float(native.joint_positions[0]), 0.)

    def test_constructor_attempt_one_is_retained_without_world_env_assignment(self):
        spec = importlib.util.spec_from_file_location('exercise_attempt_counter_cpu', self.repo/'scripts/probe_exercise_operational_prerequisite_v1.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        partial = SimpleNamespace(init_audit={'environment_constructor_calls':1,
            'initializer_error':'synthetic constructor failed', 'initializer_cleanup_attempted':True})
        outcome = {'Env':0}
        module.record_initialization_attempt(outcome, partial)
        self.assertEqual(outcome['Env'], 1)
        self.assertFalse(outcome['owned_environment_attribute_assigned'])
        self.assertTrue(outcome['initialization_audit']['initializer_cleanup_attempted'])
        self.assertIn('not completed', outcome['Env_counter_semantics'])
        json.dumps(outcome, allow_nan=False)

    def test_float32_saved_joint_copy_serializes_without_changing_restore_values(self):
        original = [np.float32(.1), np.float32(-.2)]
        before_types = [type(value) for value in original]
        saved = stored_joint_values(original)
        after = stored_joint_values(original)
        self.assertTrue(all(type(value) is float for value in saved+after))
        self.assertEqual([type(value) for value in original], before_types)
        self.assertTrue(all(type(value) is np.float32 for value in original))
        packet = json.loads(json.dumps({'before':{'joints':saved}, 'after':{'joints':after}}, allow_nan=False))
        self.assertEqual(packet['before']['joints'], packet['after']['joints'])


if __name__ == '__main__':
    unittest.main()
