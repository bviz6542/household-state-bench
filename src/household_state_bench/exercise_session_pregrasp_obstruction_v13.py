"""Symmetric failed pregrasp tools release only their own unheld reservation.

No parking, arm retraction, object motion, fake release ACK or replacement
action is introduced. Original goals, route margins, V12 IK and V11 C2 remain.
"""
from copy import deepcopy

from .exercise_session_basket_continuation_v12 import (
    ExerciseSessionRuntimeV12, ExerciseSessionQwenV12,
    ExerciseSessionCoverageReferenceV12)
from .exercise_session_runtime_v2 import CurrentRouteBlocked
from .exercise_session_workflow_v2 import need
from .family_navigation import path_clear


PROFILE = 'pregrasp_obstruction_v13_layout_v8_world_v4'
_FLAGS = ('both_native_managers_empty', 'target_native_unheld',
          'source_pose_exactly_unchanged', 'source_support_verified',
          'partner_actual_job_none', 'endpoint_inside_current_partner_box',
          'actual_dynamic_route_blocked', 'static_route_available',
          'paused_native_clock_verified')


def cancel_pregrasp_transport_v13(workflow, actor, key, expected_claim,
                                 source, native_id, evidence):
    """Typed semantic cancellation, distinct from a grasp/release success ACK.

    Native evidence is read/qualified by the paused controller below, like the
    existing semantic workflow's other typed adapter attestations. Only this
    exact claim field may change. The item never becomes staged or completed.
    """
    need(actor in ('human', 'robot'), 'Known cancelling actor required')
    need(isinstance(evidence, dict) and evidence.get('actor') == actor and
         evidence.get('object_id') == key and evidence.get('phase') == 'approach' and
         all(evidence.get(flag) is True for flag in _FLAGS),
         'Qualified current native pregrasp obstruction evidence required')
    obj = workflow._item(key)
    need(obj['claim'] == expected_claim and isinstance(expected_claim, dict) and
         expected_claim.get('actor') == actor and
         expected_claim.get('action') in ('SUPPLY_ITEM', 'RETURN_ITEM'),
         'Cancellation requires the exact actor-owned transport claim')
    need(obj['zone'] == source and obj['held_by'] is None and obj['use_lease'] is None and
         type(native_id) is int and obj['native_id'] == native_id,
         'Cancellation requires unchanged same-ID unheld source and no use lease')
    before = deepcopy(obj)
    obj['claim'] = None
    workflow._event('transport_cancelled_before_grasp', actor=actor,
                    object_id=key, original_claim=deepcopy(expected_claim),
                    source=source, native_id=native_id,
                    outcome='PHYSICAL_APPROACH_BLOCKED', success=False,
                    only_own_reservation_cancelled=True, release_ack_issued=False)
    need(all(obj[name] == value for name, value in before.items() if name != 'claim'),
         'Pregrasp cancellation changed more than its own claim')
    return dict(actor=actor, object_id=key, source=source, native_id=native_id,
                cancelled_claim=deepcopy(expected_claim), success=False,
                outcome='PHYSICAL_APPROACH_BLOCKED', release_ack_issued=False)


class _PregraspObstructionV13:
    def _start_transport(self, actor, command):
        tick, now = self.w.tick, self._clock()
        started = super()._start_transport(actor, command)
        if started:
            job = self.human_job if actor == 'human' else self.robot_job
            key = job['key']
            job['pregrasp_source_v13'] = dict(
                native_id=int(self.w.items[key].object_id), source=job['source'],
                body=deepcopy(self.w.matrix_rows(self.w.items[key].transformation)),
                claim=deepcopy(self.flow.private_audit()['objects'][key]['claim']),
                start_tick=tick, start_native_seconds=now)
            self.require(self.w.tick == tick and abs(self._clock()-now) <= 1e-9,
                         'Native world advanced during pregrasp source snapshot')
        return started

    def _cancel_if_idle_partner_blocks_pregrasp(self, actor):
        uid = 1 if actor == 'human' else 0
        job = self.human_job if uid else self.robot_job
        partner = self.robot_job if uid else self.human_job
        if job is None or job.get('kind') != 'session_transport' or job.get('phase') != 'approach' or partner is not None:
            return False
        w, np = self.w, self.w.np
        if any(w.grasp(i).is_grasped for i in (0, 1)):
            return False
        initial = job.get('pregrasp_source_v13')
        if initial is None:
            return False
        tick, now = w.tick, self._clock()
        audit = self.flow.private_audit()
        if audit['work'] is not None or audit['recovery'] is not None:
            return False
        key = job['key']; obj = audit['objects'][key]; item = w.items[key]
        current = np.asarray(w.matrix_rows(item.transformation), dtype=float)
        before = np.asarray(initial['body'], dtype=float)
        if not (int(item.object_id) == initial['native_id'] == obj['native_id'] and
                obj['zone'] == initial['source'] == job['source'] and
                obj['claim'] == initial['claim'] and
                initial['claim'] == dict(actor=actor, action=job['action'], target=job['target']) and
                obj['held_by'] is None and obj['use_lease'] is None and w.holder(key) is None and
                current.shape == before.shape == (4, 4) and np.isfinite(current).all() and
                np.array_equal(current, before)):
            return False
        target = self.transport_approach(uid, key, job['source'])
        snapped = np.asarray(w.sim.pathfinder.snap_point(w.mn.Vector3(target)), dtype=float)
        if not (snapped.shape == (3,) and np.isfinite(snapped).all() and
                np.linalg.norm(snapped-np.asarray(target)) <= .08):
            return False  # The original route still owns its original fatal gate.
        boxes = [row for row in self._route_obstacles(uid)
                 if row.get('object_id') == 'current_other_actor']
        self.require(len(boxes) == 1, 'One exact current partner footprint required')
        if path_clear([snapped], boxes, radius=.22 if uid else .30):
            return False
        count = len(self._current_route_blocks)
        try:
            self.route(uid, target)
        except CurrentRouteBlocked:
            self.require(len(self._current_route_blocks) > count,
                         'Cancellation requires the actual current dynamic route failure record')
            blocked = self._current_route_blocks[-1]
            self.require(blocked['actor_uid'] == uid and blocked['tick'] == tick and
                         np.array_equal(np.asarray(blocked['target']), np.asarray(target)) and
                         blocked['current_dynamic_blocked'] is True and
                         blocked['native_action_issued'] is False,
                         'Current route failure is not a same-tick static-feasible dynamic block')
        else:
            return False
        support = w.supported(key, job['source'])
        self.require(support.get('verified') is True,
                     'Cancelled pregrasp item lost its original source support')
        self.require(w.tick == tick and abs(self._clock()-now) <= 1e-9 and
                     abs(float(self.flow.workflow.seconds)-now) <= 1e-9 and
                     np.array_equal(np.asarray(w.matrix_rows(item.transformation)), current),
                     'Native state advanced during read-only pregrasp obstruction gate')
        self.require(not any(w.grasp(i).is_grasped for i in (0, 1)) and
                     w.holder(key) is None and int(item.object_id) == initial['native_id'] and
                     (self.robot_job if uid else self.human_job) is None and
                     (self.human_job if uid else self.robot_job) is job,
                     'Native ownership or actor jobs changed during pregrasp obstruction gate')
        evidence = dict(actor=actor, object_id=key, phase='approach',
                        **{flag: True for flag in _FLAGS})
        receipt = cancel_pregrasp_transport_v13(
            self.flow.workflow, actor, key, initial['claim'], job['source'],
            initial['native_id'], evidence)
        receipt.update(tick=tick, native_seconds=now,
                       action=job['action'], target=job['target'],
                       start_tick=initial['start_tick'], end_tick=tick,
                       native_elapsed_seconds=now-initial['start_native_seconds'],
                       original_source_body=initial['body'], current_source_body=current.tolist(),
                       blocked_endpoint=snapped.tolist(), current_partner_box=deepcopy(boxes[0]),
                       actual_route_block=deepcopy(blocked), source_support=deepcopy(support),
                       native_gate_evidence=deepcopy(evidence),
                       actual_grasp_readbacks=[dict(actor_uid=i,
                           is_grasped=bool(w.grasp(i).is_grasped),
                           held_native_id=int(w.grasp(i).snap_idx) if w.grasp(i).is_grasped else None)
                           for i in (0, 1)],
                       actual_target_holder=w.holder(key), partner_actual_job=None,
                       workflow_item_before=deepcopy(audit['objects'][key]),
                       workflow_item_after=deepcopy(self.flow.workflow._item(key)),
                       profile=PROFILE, actual_failed_macro_not_model_output_repair=True)
        if uid:
            self.human_job, self.human_state = None, 'next'
        else:
            self.robot_job = None
        self._write_row('pregrasp_failure_acks_v13.jsonl', receipt)
        self.event('transport_tool_failed_before_grasp',
                   **{name: value for name, value in receipt.items() if name != 'tick'})
        if not uid:
            command = job['action']+' '+key
            if self.robot_policy == 'qwen':
                self.require(self.idle_ticks == 10, 'Original rejected-tool idle interval required')
                self._feedback(command, False, 'PHYSICAL_APPROACH_BLOCKED',
                               start_tick=initial['start_tick'], end_tick=tick,
                               native_elapsed_seconds=receipt['native_elapsed_seconds'],
                               reservation_cancelled=True,
                               detail='Current idle partner blocks approach before grasp; item unchanged')
                self.next_decision_tick = tick+self.idle_ticks
            else:
                self.feedback.append(dict(action=command, success=False,
                                          outcome='PHYSICAL_APPROACH_BLOCKED'))
        return True

    def advance_human(self):
        if self._cancel_if_idle_partner_blocks_pregrasp('human'):
            return
        return super().advance_human()

    def advance_robot(self):
        if self._cancel_if_idle_partner_blocks_pregrasp('robot'):
            return
        return super().advance_robot()

    def native_terminal(self):
        # A semantic last release can precede empty-hand retract completion.
        # Do not attest no_pending_jobs or suppress its existing failed guard.
        if self.flow.terminal() and (self.human_job is not None or self.robot_job is not None):
            return dict(pass_current=False, current_native_terminal_pass=False,
                        current_geometry_and_ownership_pass=False, no_pending_jobs=False,
                        workflow_terminal=True, current_native_state=False,
                        strict_native_snapshot_deferred=True,
                        reason='Actual controller jobs must drain before existing strict attestation')
        return super().native_terminal()


class ExerciseSessionRuntimeV13(_PregraspObstructionV13, ExerciseSessionRuntimeV12):
    pass


class ExerciseSessionQwenV13(_PregraspObstructionV13, ExerciseSessionQwenV12):
    pass


class ExerciseSessionCoverageReferenceV13(_PregraspObstructionV13, ExerciseSessionCoverageReferenceV12):
    pass
