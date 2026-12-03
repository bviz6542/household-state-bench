"""Pregrasp cancellation state transitions; fake native readers, no Habitat."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from household_state_bench.exercise_session_pregrasp_obstruction_v13 import (
    ExerciseSessionRuntimeV13, ExerciseSessionQwenV13,
    ExerciseSessionCoverageReferenceV13, cancel_pregrasp_transport_v13, _FLAGS)
from household_state_bench.exercise_session_basket_continuation_v12 import ExerciseSessionRuntimeV12
from household_state_bench.exercise_session_runtime_v2 import CurrentRouteBlocked
from household_state_bench.exercise_session_workflow_v2 import (
    ExerciseSessionWorkflowV2, ExerciseSessionError, ITEMS)
from household_state_bench.family_navigation import path_clear


IDS = dict(zip(ITEMS, (372, 373, 376, 375, 377, 374)))


class PregraspV13(unittest.TestCase):
    def make(self, actor='robot', mode='reference'):
        workflow = ExerciseSessionWorkflowV2(native_ids=IDS)
        workflow.advance_clock(.2)
        workflow.claim_transport(actor, 'SUPPLY_ITEM', 'water_bottle')
        claim = deepcopy(workflow.private_audit()['objects']['water_bottle']['claim'])
        body = np.eye(4); body[:3, 3] = [-5.42, .4602, -1.4]
        job = dict(kind='session_transport', action='SUPPLY_ITEM', key='water_bottle',
                   source='bottle_home', target='recovery_station', phase='approach', route=[],
                   pregrasp_source_v13=dict(native_id=377, source='bottle_home', body=body.tolist(),
                                            claim=claim, start_tick=2, start_native_seconds=.2))
        workflow.advance_clock(2.)
        runtime = ExerciseSessionRuntimeV13.__new__(ExerciseSessionRuntimeV13)
        runtime.robot_job = job if actor == 'robot' else None
        runtime.human_job = job if actor == 'human' else None
        runtime.human_state = 'session_transport' if actor == 'human' else 'next'
        runtime.robot_policy = mode
        runtime.flow = SimpleNamespace(workflow=workflow, private_audit=workflow.private_audit,
                                       terminal=workflow.terminal)
        managers = [SimpleNamespace(is_grasped=False, snap_idx=None) for _ in (0, 1)]
        runtime.now = 2.
        runtime.w = SimpleNamespace(np=np, tick=20,
            items={'water_bottle': SimpleNamespace(object_id=377, transformation=body.copy())},
            grasp=lambda uid: managers[uid], holder=lambda key: None,
            matrix_rows=lambda matrix: np.asarray(matrix).tolist(),
            supported=lambda key, zone: dict(verified=True),
            layout=dict(robot_approaches={'bottle_home': [-5.55, .1802, -2.02]},
                        human_approaches={'bottle_home': [-5.7, .1802, -1.95]}),
            session_candidate={}, events=[],
            sim=SimpleNamespace(pathfinder=SimpleNamespace(snap_point=lambda point: np.asarray(point)),
                                get_world_time=lambda: runtime.now),
            mn=SimpleNamespace(Vector3=lambda values: np.asarray(values)))
        partner_position = [-5.7, .1802, -2.35] if actor == 'robot' else [-5.55, .0002, -2.02]
        radius = .22 if actor == 'robot' else .30
        runtime._route_obstacles = lambda uid: [dict(
            object_id='current_other_actor',
            min_world=[partner_position[0]-radius, partner_position[1], partner_position[2]-radius],
            max_world=[partner_position[0]+radius, partner_position[1]+2, partner_position[2]+radius])]
        runtime._current_route_blocks = []
        runtime.logs = []; runtime.feedback = []; runtime.own_feedback = []
        runtime._write_row = lambda name, row: runtime.logs.append((name, deepcopy(row)))
        runtime.idle_ticks = 10; runtime.next_decision_tick = 0
        runtime._feedback = lambda action, success, outcome, **fields: runtime.own_feedback.append(
            dict(action=action, success=success, outcome=outcome, **fields))
        def blocked(uid, target):
            runtime._current_route_blocks.append(dict(actor_uid=uid, tick=runtime.w.tick,
                target=list(target),
                current_dynamic_blocked=True, native_action_issued=False))
            raise CurrentRouteBlocked('Actual dynamic blocked fixture')
        runtime.route = blocked
        return runtime, workflow, job, managers

    def test_robot_cancel_only_own_claim_then_human_semantic_selftransport_is_available(self):
        runtime, flow, job, _ = self.make()
        before = flow.private_audit()['objects']
        source = runtime.w.items['water_bottle'].transformation.copy()
        self.assertTrue(runtime._cancel_if_idle_partner_blocks_pregrasp('robot'))
        self.assertIsNone(runtime.robot_job)
        after = flow.private_audit()['objects']
        expected = deepcopy(before); expected['water_bottle']['claim'] = None
        self.assertEqual(after, expected)
        np.testing.assert_array_equal(runtime.w.items['water_bottle'].transformation, source)
        self.assertEqual(flow.claim_transport('human', 'SUPPLY_ITEM', 'water_bottle'), 'recovery_station')
        self.assertEqual(runtime.logs[0][1]['success'], False)
        self.assertEqual(runtime.logs[0][1]['native_elapsed_seconds'], 1.8)
        receipt = runtime.logs[0][1]
        self.assertTrue(all(not row['is_grasped'] for row in receipt['actual_grasp_readbacks']))
        self.assertIsNone(receipt['actual_target_holder'])
        self.assertIsNotNone(receipt['workflow_item_before']['claim'])
        self.assertIsNone(receipt['workflow_item_after']['claim'])
        self.assertFalse(any(row['event'] in ('grasp_ack', 'transport_release_ack')
                             for row in flow.private_audit()['events']))

    def test_human_cancel_has_same_state_semantics_without_robot_own_feedback(self):
        runtime, flow, _, _ = self.make('human', 'qwen')
        self.assertTrue(runtime._cancel_if_idle_partner_blocks_pregrasp('human'))
        self.assertIsNone(runtime.human_job); self.assertEqual(runtime.human_state, 'next')
        self.assertEqual(runtime.own_feedback, []); self.assertEqual(runtime.feedback, [])
        self.assertEqual(flow.claim_transport('robot', 'SUPPLY_ITEM', 'water_bottle'), 'recovery_station')

    def test_qwen_robot_failed_feedback_and_original_idle_interval(self):
        runtime, _, _, _ = self.make(mode='qwen')
        self.assertTrue(runtime._cancel_if_idle_partner_blocks_pregrasp('robot'))
        self.assertEqual(len(runtime.own_feedback), 1)
        row = runtime.own_feedback[0]
        self.assertFalse(row['success']); self.assertEqual(row['outcome'], 'PHYSICAL_APPROACH_BLOCKED')
        self.assertEqual((row['start_tick'], row['end_tick']), (2, 20))
        self.assertEqual(runtime.next_decision_tick, 30)

    def test_both_actor_advance_calls_return_after_cancel_without_same_call_restart(self):
        for actor, method in (('robot', 'advance_robot'), ('human', 'advance_human')):
            with self.subTest(actor=actor):
                runtime, _, _, _ = self.make(actor)
                with patch.object(ExerciseSessionRuntimeV12, method) as parent:
                    getattr(runtime, method)()
                    parent.assert_not_called()

    def test_nonqualifying_held_busy_partner_and_other_phases_keep_original_behavior(self):
        for case in ('self_held', 'partner_held', 'partner_job', 'work', 'carry', 'reach_grasp'):
            with self.subTest(case=case):
                runtime, flow, job, managers = self.make()
                if case == 'self_held': managers[0].is_grasped = True
                elif case == 'partner_held': managers[1].is_grasped = True
                elif case == 'partner_job': runtime.human_job = {'kind': 'session_work'}
                elif case == 'work': flow._work = {'kind': 'ArmCurl'}
                else: job['phase'] = case
                before = deepcopy(flow._item('water_bottle'))
                self.assertFalse(runtime._cancel_if_idle_partner_blocks_pregrasp('robot'))
                self.assertEqual(flow._item('water_bottle'), before)

    def test_changed_source_pose_zone_id_claim_or_lease_never_cancels(self):
        for case in ('pose', 'zone', 'id', 'claim', 'lease'):
            with self.subTest(case=case):
                runtime, flow, _, _ = self.make(); item = flow._item('water_bottle')
                if case == 'pose': runtime.w.items['water_bottle'].transformation[0, 3] += 1e-7
                elif case == 'zone': item['zone'] = 'recovery_station'
                elif case == 'id': runtime.w.items['water_bottle'].object_id = 999
                elif case == 'claim': item['claim']['actor'] = 'human'
                else: item['use_lease'] = {'actor': 'human'}
                before = deepcopy(item)
                self.assertFalse(runtime._cancel_if_idle_partner_blocks_pregrasp('robot'))
                self.assertEqual(item, before)

    def test_endpoint_clear_or_route_success_is_not_failure(self):
        runtime, flow, _, _ = self.make()
        runtime._route_obstacles = lambda uid: [dict(object_id='current_other_actor',
            min_world=[10, 0, 10], max_world=[11, 2, 11])]
        runtime.route = lambda *args: self.fail('Endpoint clear must not invoke cancel route query')
        self.assertFalse(runtime._cancel_if_idle_partner_blocks_pregrasp('robot'))
        runtime, flow, _, _ = self.make(); runtime.route = lambda *args: []
        self.assertFalse(runtime._cancel_if_idle_partner_blocks_pregrasp('robot'))
        self.assertIsNotNone(flow._item('water_bottle')['claim'])

    def test_original_static_error_propagates_without_cancellation(self):
        runtime, flow, _, _ = self.make()
        def failed(*args): raise RuntimeError('Original static path failure')
        runtime.route = failed
        with self.assertRaisesRegex(RuntimeError, 'Original static'): runtime.advance_robot()
        self.assertIsNotNone(flow._item('water_bottle')['claim'])

    def test_missing_failure_record_bad_support_or_native_clock_change_reject(self):
        for case in ('missing_record', 'support', 'clock', 'native_grasp'):
            with self.subTest(case=case):
                runtime, flow, _, managers = self.make(); original = runtime.route
                def route(uid, target):
                    if case == 'missing_record': raise CurrentRouteBlocked('No original proof')
                    try: return original(uid, target)
                    finally:
                        if case == 'clock': runtime.now += .1
                        if case == 'native_grasp': managers[0].is_grasped = True
                runtime.route = route
                if case == 'support': runtime.w.supported = lambda *args: dict(verified=False)
                with self.assertRaises(RuntimeError): runtime.advance_robot()
                self.assertIsNotNone(flow._item('water_bottle')['claim'])

    def test_api_rejects_foreign_claim_and_false_evidence_without_mutation(self):
        runtime, flow, job, _ = self.make()
        evidence = dict(actor='robot', object_id='water_bottle', phase='approach', **{flag: True for flag in _FLAGS})
        for case in ('foreign_claim', 'false_evidence'):
            with self.subTest(case=case):
                claim = deepcopy(job['pregrasp_source_v13']['claim']); proof = deepcopy(evidence)
                if case == 'foreign_claim': claim['actor'] = 'human'
                else: proof['actual_dynamic_route_blocked'] = False
                before = deepcopy(flow._item('water_bottle'))
                with self.assertRaises(ExerciseSessionError):
                    cancel_pregrasp_transport_v13(flow, 'robot', 'water_bottle', claim, 'bottle_home', 377, proof)
                self.assertEqual(flow._item('water_bottle'), before)

    def test_pending_semantic_terminal_waits_then_delegates_unchanged_strict_snapshot(self):
        runtime, _, _, _ = self.make(); runtime.flow.terminal = lambda: True
        with patch.object(ExerciseSessionRuntimeV12, 'native_terminal', return_value={'pass_current': True}) as old:
            result = runtime.native_terminal()
            self.assertFalse(result['pass_current']); self.assertFalse(result['no_pending_jobs'])
            self.assertFalse(result['current_native_state']); old.assert_not_called()
            runtime.robot_job = None
            self.assertTrue(runtime.native_terminal()['pass_current']); old.assert_called_once()

    def test_same_common_methods_under_reference_qwen_and_coverage(self):
        for name in ('advance_human', 'advance_robot', '_start_transport', 'native_terminal'):
            self.assertIs(getattr(ExerciseSessionRuntimeV13, name), getattr(ExerciseSessionQwenV13, name))
            self.assertIs(getattr(ExerciseSessionRuntimeV13, name), getattr(ExerciseSessionCoverageReferenceV13, name))

    def test_start_snapshot_is_paused_actual_source_copy_for_both_actors(self):
        for actor in ('human', 'robot'):
            with self.subTest(actor=actor):
                runtime, _, job, _ = self.make(actor)
                with patch.object(ExerciseSessionRuntimeV12, '_start_transport', return_value=True):
                    self.assertTrue(runtime._start_transport(actor, 'SUPPLY_ITEM water_bottle'))
                recorded = deepcopy(job['pregrasp_source_v13'])
                self.assertEqual(recorded['start_tick'], 20)
                self.assertEqual(recorded['start_native_seconds'], 2.)
                runtime.w.items['water_bottle'].transformation[0, 3] += .001
                self.assertEqual(job['pregrasp_source_v13'], recorded)

    def test_normal_unfinished_move_false_does_not_cancel(self):
        runtime, flow, _, _ = self.make()
        runtime._route_obstacles = lambda uid: [dict(object_id='current_other_actor',
            min_world=[10, 0, 10], max_world=[11, 2, 11])]
        with patch.object(ExerciseSessionRuntimeV12, 'advance_robot', return_value=False) as parent:
            self.assertFalse(runtime.advance_robot()); parent.assert_called_once()
        self.assertIsNotNone(flow._item('water_bottle')['claim'])

    def test_closed_actual_occupancy_fixture_is_dynamic_endpoint_block_not_native_replay(self):
        fixture = json.loads((Path(__file__).parent/'fixtures/exercise_pregrasp_occupancy_actual_v13.json').read_text())
        blocked = fixture['actual_route_block']
        self.assertTrue(blocked['current_dynamic_blocked'])
        self.assertFalse(blocked['native_action_issued'])
        boxes = [row for row in blocked['obstacles'] if row['object_id'] == 'current_other_actor']
        self.assertEqual(len(boxes), 1)
        self.assertFalse(path_clear([blocked['target']], boxes, radius=.30))
        self.assertEqual(fixture['actual_live_summary']['robot_max_position_drift'], 0.)
        self.assertTrue(fixture['actual_live_summary']['private_claim_not_directly_memory_read'])

    def test_cancellation_is_not_water_object_specific(self):
        runtime, flow, job, _ = self.make()
        flow._item('water_bottle')['claim'] = None  # Synthetic fixture setup only.
        flow.claim_transport('robot', 'SUPPLY_ITEM', 'dumbbell')
        item = runtime.w.items.pop('water_bottle'); item.object_id = IDS['dumbbell']
        runtime.w.items['dumbbell'] = item
        runtime.w.layout['robot_approaches']['dumbbell_storage'] = [-5.55, .1802, -2.02]
        job.update(key='dumbbell', source='dumbbell_storage', target='curl_station')
        job['pregrasp_source_v13'].update(native_id=IDS['dumbbell'], source='dumbbell_storage',
            claim=deepcopy(flow._item('dumbbell')['claim']))
        self.assertTrue(runtime._cancel_if_idle_partner_blocks_pregrasp('robot'))
        self.assertIsNone(flow._item('dumbbell')['claim'])
        self.assertEqual(flow._item('dumbbell')['zone'], 'dumbbell_storage')


if __name__ == '__main__': unittest.main()
