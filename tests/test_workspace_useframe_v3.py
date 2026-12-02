"""Only new profile/decision contracts; no native SDK, server or old suite."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from household_state_bench.workspace_useframe_v3 import WorkspaceUseFrameWorld, rotate_offset, VERSION
from household_state_bench.workspace_transition_world import WorkspaceTransitionWorld

ROOT = Path(__file__).resolve().parents[1]


class UseFrameContracts(unittest.TestCase):
    def test_one_profile_rotates_goal_and_context_without_changing_base_task(self):
        base = json.loads((ROOT/'benchmark/scenarios/workspace_relocation_v2/definition.json').read_text())
        profile = json.loads((ROOT/'benchmark/scenarios/workspace_relocation_v2/useframe_pi_v3.json').read_text())
        self.assertEqual((profile['movable_count'], profile['context_count'], profile['work_count']), (4, 5, 5))
        self.assertEqual(profile['snap_tolerance_m'], .04)
        world = WorkspaceUseFrameWorld.__new__(WorkspaceUseFrameWorld)
        world.centers = {k: np.asarray(v) for k, v in base['source_layout'].items() if k in ('old_desk', 'new_desk')}
        world.anchors = base['prospective_layout_candidate']['anchors']; world.tops = {'new_desk': .76}
        np.testing.assert_allclose(world.destination('keyboard')[[0, 2]], [-3.02099, -2.21221])
        self.assertEqual(rotate_offset('old_desk', [-.29, .1]), [-.29, .1])
        self.assertEqual(rotate_offset('new_desk', [.394, -.16]), [-.394, .16])
        self.assertEqual(base['prospective_layout_candidate']['goal_yaw_constraint'], 'none; actual initial/carried yaw recorded')

    def test_single_new_side_route_refuses_same_old_tolerance_without_fallback(self):
        w = WorkspaceUseFrameWorld.__new__(WorkspaceUseFrameWorld); calls = []
        w.np = np; w.mn = SimpleNamespace(Vector3=lambda v: np.asarray(v))
        w.centers = {'old_desk': np.array([-6.81024, .001, -7.67095]), 'new_desk': np.array([-2.88099, .001, -2.06221])}
        def snap(point): calls.append(list(point)); return np.asarray(point)+[.05, 0., 0.]
        w.sim = SimpleNamespace(pathfinder=SimpleNamespace(snap_point=snap))
        w.event = lambda *args, **kwargs: None
        with self.assertRaises(RuntimeError): w.route(1, [-3.02099, .76, -2.21221])
        self.assertEqual(len(calls), 1)
        np.testing.assert_allclose(calls[0], [-3.02099, .18, -2.68721])

    def make_decision_world(self, reply):
        w = WorkspaceUseFrameWorld.__new__(WorkspaceUseFrameWorld)
        w.repo = ROOT; w.out = ROOT/'build'/'cpu_only_no_output_written'
        w.mode = 'qwen'; w.jobs = {}; w.robot_pending = None; w.decisions = []; w.robot_feedback = []
        w.policy_requests = 0
        w.tick = 5; w.frames = 6; w.events = []; w.max_decisions = 64; w.wait_intervals = 10
        w.sim = SimpleNamespace(get_world_time=lambda: 2.)
        w.flow = SimpleNamespace(claims={}, help_set=lambda obs: (_ for _ in ()).throw(AssertionError('Private help set leaked into Qwen branch')))
        w.capture_now = lambda: {'actual_current_views_fixture': True}
        w.current_action = lambda uid: 'WAIT'
        w._operator_heartbeat = lambda phase: None
        w.write = lambda *args: None
        w.robot_client = SimpleNamespace(choose=lambda sample, feedback, protocol: reply)
        return w

    def test_invalid_raw_output_waits_actual_intervals_without_oracle_substitution(self):
        w = self.make_decision_world(dict(valid=False, action=None, raw_text='MOVE guessed new_desk'))
        public = dict(complete_static_grammar=['MOVE keyboard new_desk', 'WAIT'], neutral_prompt='Public mission')
        with patch('household_state_bench.workspace_useframe_v3.export_useframe_input', return_value=(
                dict(model_images=[dict(sha256='a'*64) for _ in range(3)]), public)):
            w._schedule_robot()
        self.assertEqual(w.robot_pending['outcome'], 'INVALID_OUTPUT'); self.assertEqual(w.robot_pending['remaining'], 10)
        self.assertEqual(w.jobs, {}); self.assertEqual(len(w.decisions), 1)
        self.assertEqual(w.policy_requests, 1)
        with patch.object(WorkspaceTransitionWorld, 'after_interval', lambda *args: None):
            for _ in range(9): w.tick += 1; w.after_interval(.1)
            self.assertEqual(w.robot_feedback, [])
            w.tick += 1; w.after_interval(.1)
        self.assertIsNone(w.robot_pending)
        self.assertEqual(w.robot_feedback[0]['outcome'], 'INVALID_OUTPUT')
        self.assertFalse(w.robot_feedback[0]['success'])
        self.assertEqual((w.robot_feedback[0]['start_tick'], w.robot_feedback[0]['end_tick']), (5, 15))

    def test_valid_literal_move_is_dispatched_and_pending_wait_is_not_terminal(self):
        w = self.make_decision_world(dict(valid=True, action='MOVE keyboard new_desk', raw_text='MOVE keyboard new_desk'))
        dispatched = []
        def start(uid, key): dispatched.append((uid, key)); w.jobs[uid] = dict(key=key, phase='approach')
        w.start_transport = start
        with patch('household_state_bench.workspace_useframe_v3.export_useframe_input', return_value=(
                dict(model_images=[dict(sha256='b'*64) for _ in range(3)]), dict(complete_static_grammar=['MOVE keyboard new_desk'], neutral_prompt='Public mission'))):
            w._schedule_robot()
        self.assertEqual(dispatched, [(0, 'keyboard')]); self.assertEqual(w.jobs[0]['public_action'], 'MOVE keyboard new_desk')
        self.assertEqual(w.policy_requests, 1)
        with patch.object(WorkspaceTransitionWorld, 'runtime_terminal', return_value=True):
            w.robot_pending = {'remaining': 1}; self.assertFalse(w.runtime_terminal())
            w.robot_pending = None; self.assertTrue(w.runtime_terminal())

    def test_source_only_native39_grammar_and_no_sdk_import(self):
        for relative in ('src/household_state_bench/workspace_useframe_v3.py', 'scripts/run_workspace_useframe_v3.py'):
            ast.parse((ROOT/relative).read_text(encoding='utf-8'), feature_version=(3, 9))
        self.assertNotIn('habitat_sim', sys.modules); self.assertNotIn('magnum', sys.modules)


if __name__ == '__main__': unittest.main()
