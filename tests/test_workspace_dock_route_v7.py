"""Dock route regression contracts. Native reach/support still need execution."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from household_state_bench.workspace_dock_route_v7 import (
    DockRouteWorkspaceWorld, DockRouteReferenceWorld, dock_approach,
    human_dock_job, dock_destination_job, require_human_dock_coverage)
from household_state_bench.workspace_interdependent_v6 import InterdependentWorkspaceWorld
from household_state_bench.workspace_qwen_v7 import QwenWorkspaceV7World
from household_state_bench.workspace_qwen_v6 import QwenWorkspaceV6World

ROOT = Path(__file__).resolve().parents[1]


class DockRouteV7(unittest.TestCase):
    def test_claim_before_job_and_live_job_are_both_detected(self):
        self.assertTrue(human_dock_job({}, {'usb_dock': {'actor': 'human'}}))
        self.assertTrue(human_dock_job({'type': 'transport', 'key': 'usb_dock'}, {}))
        self.assertFalse(human_dock_job({}, {'usb_dock': {'actor': 'robot'}}))
        self.assertFalse(human_dock_job({'type': 'work_transition', 'key': 'usb_dock'}, {}))
        self.assertFalse(human_dock_job({'type': 'transport', 'key': 'mouse'}, {}))

    def test_existing_fixed_side_rule_source_and_destination(self):
        self.assertEqual(dock_approach([2, 0, 3], [4, 0, 5], 3, False), [2.685, .18, 5.625])
        self.assertEqual(dock_approach([2, 0, 3], [4, 0, 5], 1, True), [1.315, .18, 4.375])

    def test_qualified_legacy_source_is_retained_destination_only_repaired(self):
        self.assertFalse(dock_destination_job({}, {'usb_dock': {'actor': 'human'}}))
        self.assertFalse(dock_destination_job(dict(type='transport', key='usb_dock', held=False), {}))
        self.assertTrue(dock_destination_job(dict(type='transport', key='usb_dock', held=True), {}))
        self.assertFalse(dock_destination_job(dict(type='transport', key='mouse', held=True), {}))

    def test_runtime_and_qwen_inherit_same_repair_and_original_guards(self):
        self.assertIs(QwenWorkspaceV7World.route, DockRouteWorkspaceWorld.route)
        for name in ('advance_job', 'update_held', 'runtime_terminal', 'observation',
                     'capture_now', 'camera_clear', 'make_pose', 'schedule'):
            self.assertIs(getattr(QwenWorkspaceV7World, name), getattr(InterdependentWorkspaceWorld, name))
        self.assertIs(QwenWorkspaceV7World._schedule_robot, QwenWorkspaceV6World._schedule_robot)
        self.assertEqual(QwenWorkspaceV7World.WAIT_NATIVE_SECONDS, 1.)
        self.assertIsNot(DockRouteReferenceWorld._schedule_robot, QwenWorkspaceV7World._schedule_robot)

    def test_task_targets_timing_and_public_input_are_unchanged(self):
        old = json.loads((ROOT/'benchmark/scenarios/workspace_relocation_v6/definition.json').read_text())
        new = json.loads((ROOT/DockRouteWorkspaceWorld.PROFILE).read_text())
        for key in ('ultimate_goal', 'subgoals', 'current_terminal', 'human_work_seconds',
                    'human_capability', 'anchors_world_xz_offsets', 'chair_offsets_world_xz', 'timing', 'human_carry'):
            self.assertEqual(old[key], new[key], key)
        old = json.loads((ROOT/InterdependentWorkspaceWorld.PROTOCOL).read_text())
        new = json.loads((ROOT/DockRouteWorkspaceWorld.PROTOCOL).read_text())
        self.assertEqual(old['neutral_prompt'], new['neutral_prompt'])
        self.assertEqual(old['object_ids'], new['object_ids'])
        self.assertFalse(new['model_executed'])
        for name in ('definition.json', 'inference_protocol.json'):
            self.assertEqual((ROOT/'benchmark/scenarios/workspace_relocation_v7'/name).read_bytes(),
                             (ROOT/'src/household_state_bench/data/scenarios/workspace_relocation_v7'/name).read_bytes())

    def test_reference_must_actually_cover_human_dock_release(self):
        w = SimpleNamespace(events=[], runtime_terminal=lambda: True)
        with self.assertRaisesRegex(RuntimeError, 'actual human Dock release'):
            require_human_dock_coverage(w)
        w.events = [dict(type='release_ACK', actor='robot', item='usb_dock', success=True)]
        with self.assertRaises(RuntimeError): require_human_dock_coverage(w)
        w.events[0]['actor'] = 'human'
        require_human_dock_coverage(w)
        w.runtime_terminal = lambda: False
        with self.assertRaises(RuntimeError): require_human_dock_coverage(w)

    def test_explicit_worker_binding_and_mixed_plans_rejected(self):
        p = ROOT/'scripts/run_workspace_qwen_v5.py'
        spec = importlib.util.spec_from_file_location('v7_guard', p)
        w = importlib.util.module_from_spec(spec); spec.loader.exec_module(w)
        self.assertIs(w.world_type('v7'), QwenWorkspaceV7World)
        self.assertIs(w.world_type('v7', reference=True), DockRouteReferenceWorld)
        plan = dict(runtime_version=DockRouteWorkspaceWorld.VERSION,
                    controls=dict(version=DockRouteWorkspaceWorld.VERSION))
        w.validate_variant(plan, 'v7')
        for old in ('v5', 'v6'):
            with self.assertRaises(ValueError): w.validate_variant(plan, old)
        with self.assertRaises(ValueError):
            w.validate_variant(dict(controls=plan['controls']), 'v5')
        with self.assertRaises(ValueError): w.validate_variant({}, 'v7')


if __name__ == '__main__':
    unittest.main()
