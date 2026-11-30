"""Strict twelve-action Dinner dispatch and truthful own-ACK lifecycle, CPU only.

Native integration is NOT implemented by this module. The adapter calls dispatch
only when the previous robot choice has terminated. ACCEPTED starts a workflow
claim and emits its existing transport_requested event exactly once; the
returned transport is correlation data, NOT another event to enqueue. Drain the
native adapter's existing pending_requests queue rather than duplicating it.

ACCEPTED and WAIT_STARTED are internal results and produce NO success ACK.
For robot native completion, replace its direct workflow.finish_transport call
with dispatcher.finish_transport using the same actual native evidence. Human
completion keeps its existing workflow API. Only the workflow's native proof
gate may produce SUCCESS/EXECUTION_FAILED. finish_wait needs the completed native
interval. No method advances clocks/physics, chooses a human task, calls a model,
filters the static catalog, repairs an output, or chooses an alternative action.
"""
from copy import deepcopy
from dataclasses import asdict
import math

from .dinner_qwen_policy import (
    INGREDIENT_IDS, SETTING_IDS, action_catalog, freeze_own_ack_prefix,
    load_inference_protocol, parse_action,
)
from .dinner_workflow import WorkflowError


class _Rejected(ValueError):
    pass


def _need(condition, detail):
    if not condition: raise _Rejected(detail)


def _tick(value):
    if type(value) is not int or value < 0: raise ValueError('Nonnegative native tick required')
    return value


def _time(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError('Finite nonnegative measured native time required')
    return float(value)


class DinnerActionDispatcher:
    """One robot macro at a time; current guards remain runtime-only.

    native_held_object(actor) returns the CURRENT actual gripper object ID or
    None. native_at_source(id, station) must attest CURRENT same-native-ID source
    geometry (fridge/storage interior or the actual stove support for 'pot').
    Supply mapping uses native/internal 'storage', public name 'cupboard'.
    moving_object_ids and robot_busy come from current native jobs and the
    pending-request queue, never a future schedule. None of these are payloads.
    on_feedback optionally mirrors completed six-field own ACKs into the actual
    robot event log. Capture/freeze that full prefix BEFORE taking model images.
    """
    def __init__(self, workflow, *, dt_seconds=.1, on_feedback=None):
        if (tuple(workflow.config.ingredients) != INGREDIENT_IDS
                or tuple(workflow.config.table_settings) != SETTING_IDS
                or workflow.config.meal_container != 'meal_pot'):
            raise ValueError('Dispatcher requires the exact public Dinner object contract')
        if type(dt_seconds) not in (int, float) or not math.isfinite(dt_seconds) or not 0 < dt_seconds <= 1:
            raise ValueError('Finite native control dt in (0,1] required')
        if on_feedback is not None and not callable(on_feedback): raise ValueError('Feedback sink must be callable')
        self.workflow = workflow
        self.dt_seconds = float(dt_seconds)
        self._catalog = tuple(action_catalog(load_inference_protocol()))
        self._feedback, self._pending = [], None
        self._on_feedback = on_feedback

    @property
    def catalog(self):
        """Always all twelve strings, regardless of current availability."""
        return self._catalog

    @property
    def feedback(self):
        return deepcopy(self._feedback)

    @property
    def pending(self):
        return deepcopy(self._pending)

    def _ack(self, text, outcome, success, start, end, detail):
        row = dict(action=text, outcome=outcome, success=success, tick_start=start, tick_end=end, detail=detail)
        # Dinner-only validator includes EXECUTION_FAILED; Family stays unchanged.
        freeze_own_ack_prefix(self._feedback+[row], tick=end)
        self._feedback.append(row)
        if self._on_feedback is not None: self._on_feedback(deepcopy(row))
        return deepcopy(row)

    def dispatch(self, raw_text, *, tick, native_time_seconds, actual_locations,
                 native_held_object, native_at_source, robot_busy=False, moving_object_ids=()):
        tick = _tick(tick); seconds = _time(native_time_seconds)
        if self._pending is not None:
            raise RuntimeError('Adapter cannot issue another model decision during an active robot choice')
        if self._feedback and tick < self._feedback[-1]['tick_end']:
            raise ValueError('Dispatch precedes the completed own-ACK prefix')
        protocol = load_inference_protocol()
        try: action = parse_action(raw_text, protocol)
        except ValueError:
            text = (raw_text if isinstance(raw_text, str) else repr(raw_text))[:1000]
            ack = self._ack(text, 'INVALID_OUTPUT', False, tick, tick, 'Output was not one exact declared Dinner action line')
            return dict(status='INVALID_OUTPUT', action=None, feedback=ack, native_started=False)
        text, verb, key = action['text'], action['verb'], action['object_id']
        if verb == 'SERVE_POT': key = 'meal_pot'  # bare public action, explicit internal payload identity
        if type(robot_busy) is not bool: raise ValueError('Current native robot-busy flag must be boolean')
        try:
            _need(not robot_busy and not any(t.actor == 'robot' for t in self.workflow.pending_transports.values()),
                  'Robot already has an active native or claimed transport')
            if verb == 'WAIT':
                self._pending = dict(kind='wait', action=text, tick_start=tick, native_time_start=seconds,
                    minimum_end_tick=tick+math.ceil(1./self.dt_seconds), native_duration_seconds=1.)
                return dict(status='WAIT_STARTED', action=action, feedback=None, native_started=False,
                    wait_native_seconds=1., minimum_end_tick=self._pending['minimum_end_tick'],
                    wait_until_native_time=seconds+1.)
            if not callable(native_held_object) or not callable(native_at_source):
                raise ValueError('Actual native ownership/source callbacks required')
            held = {actor:native_held_object(actor) for actor in ('robot', 'human')}
            if any(value is not None and (not isinstance(value, str) or not value) for value in held.values()):
                raise ValueError('Native holder callback returns object ID or None')
            if held['robot'] is not None and held['robot'] == held['human']:
                raise RuntimeError('Actual native grippers disagree about exclusive ownership')
            _need(held['robot'] is None and held['human'] != key, 'Object or robot gripper is currently owned')
            _need(self.workflow._claims[key] is None and self.workflow._held[key] is None
                  and not any(owner == 'robot' for owner in self.workflow._held.values()),
                  'Object or robot is already claimed or held')
            if isinstance(moving_object_ids, str): raise ValueError('Current moving IDs must be a collection, not text')
            moving = set(moving_object_ids)
            _need(key not in moving, 'Object has an active native movement')
            if verb == 'SUPPLY_INGREDIENT':
                source, destination = 'fridge', 'input_counter'
                _need(key not in self.workflow.washed and key not in self.workflow.chopped and key not in self.workflow.added
                      and key != self.workflow.washing_object and key != self.workflow.chopping_object,
                      'Only a fresh unprocessed ingredient can be supplied')
            elif verb == 'PLACE_SETTING':
                source, destination = 'storage', 'dining_table'
            else:
                source, destination = 'pot', 'dining_table'
                _need(self.workflow.meal_ready is True and not self.workflow.meal_served and not self.workflow.cooking
                      and self.workflow._pot_complete(), 'Cooking or same-pot transport preconditions are not satisfied')
            _need(self.workflow.locations[key] == source and actual_locations.get(key) == source,
                  'Object is not currently at the declared native macro source')
            _need(native_at_source(key, source) is True, 'Current native same-object source geometry was not verified')
            transfer = self.workflow.start_transport('robot', key, destination)
        except (_Rejected, WorkflowError) as error:
            ack = self._ack(text, 'REJECTED_PRECONDITION', False, tick, tick, str(error)[:1000])
            return dict(status='REJECTED_PRECONDITION', action=action, feedback=ack, native_started=False)
        self._pending = dict(kind='transport', action=text, tick_start=tick, transfer=asdict(transfer))
        return dict(status='ACCEPTED', action=action, feedback=None, native_started=False,
                    transport=asdict(transfer), transport_id=transfer.transport_id,
                    adapter_instruction='Consume the existing transport_requested event once; this return is not another event.')

    def finish_transport(self, transport_id, *, tick, succeeded=True, actual_location=None, native_evidence):
        """SOLE robot completion bridge; do not call workflow completion first.

        Native evidence is passed unchanged to the existing workflow gate. A
        rejected/invalid proof raises without a fabricated terminal ACK. An
        observed failed execution is separate from a precondition rejection;
        the adapter decides whether that failure requires terminating its run.
        """
        tick = _tick(tick); pending = self._pending
        if (pending is None or pending['kind'] != 'transport'
                or pending['transfer']['transport_id'] != transport_id or tick < pending['tick_start']):
            raise ValueError('Matching in-flight robot transport and terminal native tick required')
        if type(succeeded) is not bool: raise ValueError('Native execution success must be boolean')
        transfer = self.workflow.pending_transports.get(transport_id)
        if transfer is None or asdict(transfer) != pending['transfer']:
            raise ValueError('Workflow transport changed or was already completed outside this bridge')
        self.workflow.finish_transport(transport_id, succeeded, actual_location=actual_location, native_evidence=native_evidence)
        outcome = 'SUCCESS' if succeeded else 'EXECUTION_FAILED'
        detail = ('Required native same-ID transport, release/support and source-closure acknowledgements verified'
                  if succeeded else 'Native transport failed; current partial location and ownership were observed')
        ack = self._ack(pending['action'], outcome, succeeded, pending['tick_start'], tick, detail)
        self._pending = None
        return dict(status='TRANSPORT_COMPLETED' if succeeded else 'TRANSPORT_FAILED', feedback=ack,
                    transport_id=transport_id, native_execution_succeeded=succeeded)

    def finish_wait(self, *, tick, native_time_seconds):
        tick = _tick(tick); seconds = _time(native_time_seconds); pending = self._pending
        if pending is None or pending['kind'] != 'wait': raise ValueError('No own WAIT interval is active')
        # Native world time can have sub-millisecond float accumulation error.
        if tick < pending['minimum_end_tick'] or seconds-pending['native_time_start']+1e-3 < 1.:
            raise ValueError('WAIT has not completed one native simulation second')
        ack = self._ack(pending['action'], 'WAIT_COMPLETED', True, pending['tick_start'], tick,
                        'One native-second wait interval completed with the human and environment active')
        self._pending = None
        return dict(status='WAIT_COMPLETED', feedback=ack, measured_native_elapsed_seconds=seconds-pending['native_time_start'])
