"""Focused new CPU boundaries; no Habitat/SDK/Env/old native audit."""
import copy
import json
import math
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from household_state_bench.workspace_transitions import (
    InteractionLeases, PlanningClock, absolute_path, check_interval,
    require_remaining, rotation_matrix, rotation_quaternion)
from household_state_bench.workspace_transition_state import PlanningSnapshot
from household_state_bench.workspace_transition_world import WorkspaceTransitionWorld, prerequisite_gate
from household_state_bench.workspace_native import WorkspaceWorld
from household_state_bench.workspace_workflow import WorkspaceWorkflow, ITEMS, WORK_ITEM, DESTINATIONS


def obs():
    return dict(native_ids=dict(zip(ITEMS, range(40, 44))), supports=dict.fromkeys(ITEMS, 'old_desk'),
                held_by=dict.fromkeys(ITEMS), stable=dict.fromkeys(ITEMS, True),
                human_hands_free=True, both_hands_free=True, human_reach_valid=True)


def pose(angle=0., distance=0.):
    F = np.eye(4); F[:3, :3] = rotation_matrix([0, math.sin(angle/2), 0, math.cos(angle/2)])
    F[0, 3] = distance
    return dict(F=F.tolist(), B=np.eye(4).tolist(), C=np.eye(4).tolist(), O=F.tolist(),
                q=[0., 0., 0., 1.], hands={'0': [distance, 1, 0], '1': [distance, 1, .2]},
                feet={'2': [distance, 0, 0], '3': [distance, 0, .2]})


class TransitionBoundaries(unittest.TestCase):
    def test_absolute_path_and_final_barrier_do_not_replay_yaw(self):
        a, b = pose(.4), pose(.9, .1)
        groups = [dict(offset=0, count=4)]
        b['q'] = [0., 0., 0., -1.]
        path = absolute_path(a, b, groups)
        self.assertEqual((path['N'], path['planned_states']), (8, 9))
        self.assertTrue(path['states'][-1]['barrier'])
        np.testing.assert_allclose(path['states'][-1]['F'], b['F'], atol=1e-12)
        np.testing.assert_allclose(path['states'][-2]['F'], b['F'], atol=1e-12)
        # Absolute goal .9, not initial .4 plus the .9 endpoint orientation.
        self.assertAlmostEqual(rotation_quaternion(path['states'][-1]['F'])[1], math.sin(.9/2))
        for state in path['states']:
            np.testing.assert_allclose(np.asarray(state['B']) @ np.linalg.inv(state['C']) @ state['O'], state['F'])
        with self.assertRaises(RuntimeError): absolute_path(a, pose(.9, 10.), groups)
        broken = pose(); broken['B'][0][3] = .01
        with self.assertRaises(RuntimeError): absolute_path(pose(), broken, groups)

    def test_real_fk_overshoot_and_unsupported_joint_refuse_without_subdivision(self):
        a, b = pose(), pose(distance=.13)
        with self.assertRaises(RuntimeError): check_interval(a, b, [dict(offset=0, count=4)])
        a['q'], b['q'] = [0., 0.], [.1, 0.]
        with self.assertRaises(ValueError): absolute_path(a, b, [dict(offset=0, count=2)])

    def test_atomic_lease_retract_conflict_and_exit_aware_terminal(self):
        state = obs(); flow = WorkspaceWorkflow(); flow.bind(state['native_ids'])
        leases = InteractionLeases(); calls = []
        jobs = {0: dict(key='laptop', phase='retract', held=False)}
        factory = lambda: calls.append('factory') or dict(key='laptop', phase='APPROACH')
        self.assertFalse(leases.admit_work('prepare_laptop', 'laptop', 40, state, flow, jobs, factory, None))
        self.assertEqual(calls, []); self.assertNotIn(1, jobs)
        jobs.clear()
        self.assertTrue(leases.admit_work('prepare_laptop', 'laptop', 40, state, flow, jobs, factory, None))
        with self.assertRaises(RuntimeError): leases.check_transport(0, 'laptop', 40, jobs)
        leases.check_transport(0, 'mouse', 42, jobs)  # useful unrelated help remains possible
        state['supports'] = dict(DESTINATIONS); flow.completed_work = set(WORK_ITEM)
        self.assertTrue(flow.complete(state))
        self.assertFalse(leases.runtime_terminal(state, flow, jobs, None, None, None))
        with self.assertRaises(RuntimeError): leases.release('laptop', jobs, False)
        leases.release('laptop', jobs, True)
        self.assertTrue(leases.runtime_terminal(state, flow, jobs, None, None, None))

    def test_planning_and_restore_wall_budgets_and_native_ack_reserve(self):
        now = [0.]; ledger = []
        clock = PlanningClock(ledger.append, lambda: now[0])
        clock.check('one_endpoint')
        now[0] = 60.01
        with self.assertRaises(TimeoutError): clock.check('after_endpoint')
        clock.check('restore_start', restoration=True)
        now[0] += 10.01
        with self.assertRaises(TimeoutError): clock.check('restore_end', restoration=True)
        self.assertTrue(clock.timed_out)
        self.assertEqual([x['limit_seconds'] for x in ledger], [60., 60., 10., 10.])
        require_remaining(0., 0., intervals=8, work_seconds=6., reserve_exit=True)
        with self.assertRaises(TimeoutError): require_remaining(175., 0., reserve_exit=True)
        with self.assertRaises(TimeoutError): require_remaining(180., 0., intervals=1)

    def test_entry_interval_not_work_credit_and_ack_does_not_clear_lease(self):
        state = obs(); w = WorkspaceTransitionWorld.__new__(WorkspaceTransitionWorld)
        w.flow = WorkspaceWorkflow(durations={k: .1 for k in WORK_ITEM}); w.flow.bind(state['native_ids'])
        w.jobs = {1: dict(type='work_transition', key='laptop', work_kind='prepare_laptop', phase='ENTER')}
        w.interactions = InteractionLeases(); w.interactions.items['laptop'] = dict(native_id=40, phase='ENTER')
        w.transition = dict(index=8, direction='ENTRY', path=dict(N=8))
        w.sim = SimpleNamespace(get_world_time=lambda: 1.)
        w.world_start = 0.; w.max_seconds = 180.; w.tick = 8; w.work_samples = []
        w.observation = lambda: state
        w.validate_work_endpoint = lambda kind: None
        w.start_work_measurement = lambda kind: None
        w.hand_distances = lambda: [.01, .01]
        w.event = lambda *args, **kwargs: None
        w.after_interval(.1)
        self.assertEqual(w.flow.work['elapsed'], 0.)
        self.assertEqual(w.jobs[1]['phase'], 'WORK')
        w.sample_work_measurement = lambda: dict(joint_component_change_from_start=.01)
        w.actor = lambda uid: SimpleNamespace(sim_obj=SimpleNamespace(joint_positions=[np.float32(0)]))
        w.measure_hands = lambda actor: [np.zeros(3), np.zeros(3)]
        w.native_work_ack = lambda: dict(measurement_source='native_adapter', actor='human', item='laptop', native_id=40,
            samples=3, max_joint_component_change=.01, max_native_link_rotation_change=.01)
        w.after_interval(.1)
        self.assertIn('prepare_laptop', w.flow.completed_work)
        self.assertEqual(w.jobs[1]['phase'], 'EXIT_PLAN')
        self.assertIn('laptop', w.interactions.items)

    def test_unknown_plan_fails_before_native_import(self):
        with self.assertRaises(ValueError): prerequisite_gate(None, '.')
        with patch.object(WorkspaceWorld, '__init__', side_effect=AssertionError('Native constructor must not run')):
            with self.assertRaises(ValueError): WorkspaceTransitionWorld('.', 'none', 'none', 0, controls=None)
        self.assertNotIn('habitat_sim', sys.modules)
        self.assertNotIn('magnum', sys.modules)

    def test_final_diagnostic_io_failure_still_calls_owned_cleanup(self):
        w = WorkspaceTransitionWorld.__new__(WorkspaceTransitionWorld)
        w.transition_records = []; w.transition_enabled = True; w.runtime_terminal = lambda: False
        w.transition = None; w.jobs = {}; w.interactions = InteractionLeases()
        w.write = lambda *args: (_ for _ in ()).throw(OSError('Preserve diagnostic I/O failure'))
        closed = []
        with patch('household_state_bench.workspace_transition_world.native_state', lambda w: {}), \
             patch.object(WorkspaceWorld, 'close', lambda w, setup: closed.append('owned_close')):
            with self.assertRaises(OSError): w.close()
        self.assertEqual(closed, ['owned_close'])


class SnapshotBoundaries(unittest.TestCase):
    def make_world(self):
        identity = np.eye(4)
        actor = SimpleNamespace(sim_obj=SimpleNamespace(joint_positions=[np.float32(0), np.float32(0), np.float32(0), np.float32(1)],
                               transformation=identity.copy(), awake=False),
                               offset_transform=identity.copy(), base_transformation=identity.copy(), _fix_joint_values=None)
        def apply(q, O, B):
            actor.sim_obj.joint_positions = list(q); actor.offset_transform = np.asarray(O).copy()
            actor.base_transformation = np.asarray(B).copy(); actor.sim_obj.transformation = np.asarray(B) @ np.asarray(O)
        actor.set_joint_transform = apply
        actor.update = lambda: setattr(actor.sim_obj, 'awake', True)
        controller = SimpleNamespace(obj_transform_offset=identity.copy(), obj_transform_base=identity.copy(),
            joint_pose=[np.float32(0), np.float32(0), np.float32(0), np.float32(1)],
            prev_orientation=np.array([1., 0, 0]), walk_mocap_frame=7,
            stop_pose=SimpleNamespace(joints=[np.float32(0), np.float32(0), np.float32(0), np.float32(1)], root_transform=identity.copy()))
        controller.joint_pose = controller.stop_pose.joints  # meaningful cache alias
        world = SimpleNamespace(walk=controller, mn=SimpleNamespace(Matrix4=lambda x: np.asarray(x).copy()),
            flow=WorkspaceWorkflow(), jobs={1: dict(phase='PLAN', key='laptop')},
            interactions=InteractionLeases(), items={}, context={}, tick=4, events=[], work_samples=[],
            sim=SimpleNamespace(get_world_time=lambda: 2.), actor=lambda uid: actor,
            grasp=lambda uid: SimpleNamespace(snap_idx=None))
        for key in PlanningSnapshot.WORLD_FIELDS: setattr(world, key, None if key != 'work_motion_links' else [])
        def packet(w):
            a = w.actor(1)
            return dict(F=a.sim_obj.transformation.tolist(), B=a.base_transformation.tolist(), O=a.offset_transform.tolist(),
                C=identity.tolist(), q=[float(v) for v in a.sim_obj.joint_positions], base_anchor=[0., 0, 0],
                fixed=None, awake=a.sim_obj.awake, held=[None, None], native_time=2., sensors={})
        return world, actor, packet

    def test_typed_controller_alias_native_restore_and_unknown_mutation_refuse(self):
        w, actor, packet = self.make_world()
        with patch('household_state_bench.workspace_transition_state.native_state', packet), \
             patch('household_state_bench.workspace_transition_state.controllers', lambda w: [('self.walk', w.walk)]), \
             patch('household_state_bench.workspace_transition_state.sensor_nodes', lambda w: {}):
            snapshot = PlanningSnapshot(w); alias = w.walk.joint_pose
            actor.set_joint_transform([0., 0., .2, .98], np.eye(4), np.eye(4))
            w.walk.joint_pose = [1., 0., 0., 0.]; w.walk.prev_orientation = np.zeros(3)
            w.walk.walk_mocap_frame = 22; w.pose = object()
            restored = snapshot.restore(PlanningClock(lambda row: None))
            self.assertIs(w.walk.joint_pose, alias)
            self.assertIs(w.walk.joint_pose, w.walk.stop_pose.joints)
            self.assertEqual(w.walk.walk_mocap_frame, 7); self.assertFalse(actor.sim_obj.awake)
            self.assertEqual(restored['q'], [0., 0., 0., 1.]); self.assertIsNone(w.pose)
            json.dumps(restored, allow_nan=False)
            w.walk.unclassified_mutable = []
            with self.assertRaises(RuntimeError): snapshot.verify_constants()
            del w.walk.unclassified_mutable
            w.walk.stop_pose.joints[0] = .1
            with self.assertRaises(RuntimeError): snapshot.verify_constants()

    def test_paused_semantic_mutation_cannot_be_erased_as_success(self):
        w, _, packet = self.make_world()
        with patch('household_state_bench.workspace_transition_state.native_state', packet), \
             patch('household_state_bench.workspace_transition_state.controllers', lambda w: [('self.walk', w.walk)]), \
             patch('household_state_bench.workspace_transition_state.sensor_nodes', lambda w: {}):
            snapshot = PlanningSnapshot(w)
            w.flow.events.append({'event': 'forbidden_ACK'})
            with self.assertRaises(RuntimeError): snapshot.restore(PlanningClock(lambda row: None))
            self.assertEqual(w.flow.events, [{'event': 'forbidden_ACK'}])

    def test_retained_entry_snapshot_survives_work_ack_into_exit_transaction(self):
        w, actor, packet = self.make_world()
        state = obs(); w.flow = WorkspaceWorkflow(durations={kind: .1 for kind in WORK_ITEM})
        w.flow.bind(state['native_ids'])
        job = w.jobs[1]; job.update(type='work_transition', work_kind='prepare_laptop', phase='PLAN')
        w.interactions.items['laptop'] = dict(owner='human', native_id=40, phase='PLAN')
        with patch('household_state_bench.workspace_transition_state.native_state', packet), \
             patch('household_state_bench.workspace_transition_state.controllers', lambda w: [('self.walk', w.walk)]), \
             patch('household_state_bench.workspace_transition_state.sensor_nodes', lambda w: {}):
            entry = PlanningSnapshot(w)
            job['entry_snapshot'] = entry
            job['phase'] = 'WORK'; w.interactions.items['laptop']['phase'] = 'WORK'
            w.flow.start_work('prepare_laptop', state); w.flow.advance(.1, state)
            w.flow.commit_work(state, dict(measurement_source='native_adapter', actor='human', item='laptop',
                native_id=40, samples=3, max_joint_component_change=.01, max_native_link_rotation_change=.01))
            job['phase'] = 'EXIT_PLAN'; w.interactions.items['laptop']['phase'] = 'EXIT'
            exit_snapshot = PlanningSnapshot(w)  # the independently found failing boundary
            actor.set_joint_transform([0., 0., .1, .99], np.eye(4), np.eye(4))
            w.walk.joint_pose = [1., 0., 0., 0.]
            exit_snapshot.restore(PlanningClock(lambda row: None))
            self.assertIs(w.jobs[1]['entry_snapshot'], entry)
            self.assertEqual(job['phase'], 'EXIT_PLAN')
            self.assertIn('prepare_laptop', w.flow.completed_work)
            self.assertIn('laptop', w.interactions.items)
            w.flow.unclassified_mutable = []
            with self.assertRaises(RuntimeError): exit_snapshot.adapter_packet()
            del w.flow.unclassified_mutable
            job['phase'] = 'unexpected_phase'
            with self.assertRaises(RuntimeError): exit_snapshot.restore(PlanningClock(lambda row: None))
            job['phase'] = 'EXIT_PLAN'
            job['entry_snapshot'] = exit_snapshot
            with self.assertRaises(RuntimeError): exit_snapshot.restore(PlanningClock(lambda row: None))
            job['entry_snapshot'] = entry
            entry.native['q'][0] = .1
            with self.assertRaises(RuntimeError): exit_snapshot.adapter_packet()
            entry.native['q'][0] = 0.
            job['other_opaque_value'] = entry
            with self.assertRaises(ValueError): exit_snapshot.adapter_packet()


if __name__ == '__main__': unittest.main()
