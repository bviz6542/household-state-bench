"""Paused native planning and timed upright recovery after a low human pickup.

The caller retains the same native grasp and updates its held object after each
apply(). This helper never steps physics, moves the object, or writes the GM.
Cabinet/counter clearance remains unverified until native visual inspection.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math

from .dinner_human_transport_motion_v9 import (
    ENDPOINT_FIT_M, EXISTING_ROOT_GUARD_M, HANDOFF_DISTANCE_M,
    MAX_HAND_STEP_M, MAX_NATIVE_SAMPLE_DT, NativePoseState,
    _apply_state, _blend_states, _canonical_root_state,
    _choose_native_duration, _lift_invariant_links, _root_roundtrip_receipt,
    _state, smooth_fraction,
)
from .dinner_cooking_motion import _legacy, _norm, _sub, _v3
from .dinner_locomotion_v7 import _matrix_from_snapshot, _matrix_snapshot


def comfortable_carry_target(base_position, forward, *, hand=0):
    """Fixed public body-relative hand point, with +X forward/+Y up."""
    base, direction = _v3(base_position), _v3(forward)
    length = math.hypot(direction[0], direction[2])
    if hand not in (0, 1) or not all(math.isfinite(x) for x in base+direction) or length < 1e-6:
        raise ValueError('Finite horizontal native heading and selected hand required')
    x, z = direction[0]/length, direction[2]/length
    side = .10 if hand == 0 else -.10
    return (base[0]+.30*x+side*z, base[1]+.90, base[2]+.30*z-side*x)


def recovery_phase(elapsed, duration_seconds):
    if not math.isfinite(elapsed) or elapsed < 0 or not math.isfinite(duration_seconds) or not 1.2 <= duration_seconds <= 6.:
        raise ValueError('Bounded duration and monotone finite elapsed time required')
    complete = elapsed >= duration_seconds-1e-7
    return dict(stage='upright_carry' if complete else 'recovering_upright_carry',
                fraction=smooth_fraction(elapsed/duration_seconds), complete=complete)


def _owner_snapshot(gm):
    keep = getattr(gm, '_keep_T', None)
    return (bool(gm.is_grasped), gm.snap_idx, int(gm.ee_index),
            None if keep is None else _matrix_snapshot(keep))


def _held(gm, obj, hand):
    return bool(gm.is_grasped and gm.snap_idx == obj.object_id and int(gm.ee_index) == hand)


def _finger_channels(human, hand):
    side = 'left' if hand == 0 else 'right'
    channels = set()
    for link in human.sim_obj.get_link_ids():
        name = human.sim_obj.get_link_name(link).lower()
        if side in name and any(part in name for part in ('thumb', 'index', 'middle', 'ring', 'pinky', 'little')):
            start = int(human.sim_obj.get_link_joint_pos_offset(link))
            count = int(human.sim_obj.get_link_num_joint_pos(link))
            channels.update(range(start, start+count))
    return tuple(sorted(channels))


def _fit_upright_endpoint(env, human, original, target, *, human_uid, hand):
    """Full SDK standing body, then only the existing selected-arm FK fit."""
    import magnum as mn
    from .workspace_pose import controller
    from .native_family_pose import refine_standing_reach, _arm_groups, _named_links
    fit = None
    try:
        sdk = controller(env, human_uid)
        sdk.reset(_matrix_from_snapshot(mn, original.base)); sdk.calculate_stop_pose()
        values = [float(v) for v in sdk.joint_pose]
        fingers = _finger_channels(human, hand)
        for index in fingers: values[index] = original.joints[index]
        stopped = NativePoseState(tuple(values), _matrix_snapshot(sdk.obj_transform_offset), original.base)
        _apply_state(human, stopped)
        stopped, stop_root = _canonical_root_state(_state(human), original.base, 'upright_SDK_stop')
        _apply_state(human, stopped)
        anchors_before = _lift_invariant_links(human, hand)
        groups = _arm_groups(human, _named_links(human), 'left' if hand == 0 else 'right')
        active = {i for group in groups for i in range(group['start'], group['start']+group['count'])}
        fit = refine_standing_reach(env, target, human_uid=human_uid, hand=hand,
                                    tolerance=ENDPOINT_FIT_M, allow_spine=False, strict=True)
        fitted = _state(human); values = list(stopped.joints)
        for index in active: values[index] = fitted.joints[index]
        upright = NativePoseState(tuple(values), stopped.offset, original.base)
        _apply_state(human, upright)
        upright, root = _canonical_root_state(_state(human), original.base, 'upright_arm_only_endpoint')
        _apply_state(human, upright)
        anchors_after = _lift_invariant_links(human, hand)
        if anchors_before.keys() != anchors_after.keys(): raise RuntimeError('Upright native anatomy changed')
        anchor_deltas = {name: _norm(_sub(anchors_after[name], point)) for name, point in anchors_before.items()}
        nonactive_error = max([0.]+[abs(upright.joints[i]-stopped.joints[i]) for i in range(len(values)) if i not in active])
        offset_error = max(abs(upright.offset[c][r]-stopped.offset[c][r]) for c in range(4) for r in range(4))
        error = _norm(_sub(_v3(human.ee_transform(hand).translation), target))
        if error > ENDPOINT_FIT_M: raise RuntimeError('Upright arm-only carry fit failed unchanged25mm target: '+str(error))
        if nonactive_error > 1e-6 or offset_error > 1e-5 or max(anchor_deltas.values()) > EXISTING_ROOT_GUARD_M:
            raise RuntimeError('Upright carry arm fit changed SDK standing spine/feet/opposite arm')
        return upright, dict(source='Habitat_SDK_stop_pose_plus_existing_arm_only_refine_standing_reach',
            target_world=list(target), actual_hand_world=list(_v3(human.ee_transform(hand).translation)),
            endpoint_error_m=error, endpoint_tolerance_m=ENDPOINT_FIT_M, allow_spine=False,
            active_arm_native_groups=groups, active_grasp_finger_channels_preserved=list(fingers),
            maximum_nonactive_joint_change=nonactive_error, fixed_standing_offset_max_error=offset_error,
            invariant_native_link_displacements_m=anchor_deltas, stopped_root=stop_root, final_root=root,
            fitting=fit.audit(), standing_reference='Full native SDK stop body, not crouched pickup body')
    finally:
        if fit is not None: fit.restore()
        _apply_state(human, original)


@dataclass
class UprightCarryRecovery:
    env: object=field(repr=False)
    human: object=field(repr=False)
    obj: object=field(repr=False)
    grasp_manager: object=field(repr=False)
    human_uid: int
    hand: int
    start_time: float
    duration_seconds: float
    states: tuple=field(repr=False)
    spherical_starts: tuple
    target: tuple
    grip_local_body: tuple
    start_hands: tuple
    source_receipt: dict=field(repr=False)
    duration_forecast: dict=field(repr=False)
    _last_time: object=field(default=None, init=False, repr=False)
    _last_hands: object=field(default=None, init=False, repr=False)
    _sample: dict=field(default_factory=dict, init=False, repr=False)

    def apply(self, native_time_seconds=None):
        sim = _legacy()._sim(self.env)
        now = float(sim.get_world_time() if native_time_seconds is None else native_time_seconds)
        previous_time = self.start_time if self._last_time is None else self._last_time
        if (not math.isfinite(now) or now < previous_time-1e-7 or now-previous_time > MAX_NATIVE_SAMPLE_DT+1e-7
                or abs(now-float(sim.get_world_time())) > .01):
            raise RuntimeError('Carry recovery requires consecutive actual native clock samples')
        if not _held(self.grasp_manager, self.obj, self.hand): raise RuntimeError('Carry recovery lost same-ID native grasp')
        before_root = _root_roundtrip_receipt(_state(self.human).base, self.states[0].base, 'before_carry_recovery_sample')
        if not before_root['within_existing_root_envelope']: raise RuntimeError('Carry recovery refuses an externally moved native root')
        before_object = _matrix_snapshot(self.obj.transformation); before_owner = _owner_snapshot(self.grasp_manager)
        phase = recovery_phase(max(0., now-self.start_time), self.duration_seconds)
        state = _blend_states(self.states[0], self.states[1], phase['fraction'], self.spherical_starts)
        _apply_state(self.human, state)
        hands = tuple(_v3(self.human.ee_transform(h).translation) for h in (0, 1))
        previous = self.start_hands if self._last_hands is None else self._last_hands
        deltas = tuple(_norm(_sub(point, old)) for point, old in zip(hands, previous))
        if max(deltas) > MAX_HAND_STEP_M: raise RuntimeError('Carry recovery hand jumped more than12cm per sample')
        root = _root_roundtrip_receipt(_state(self.human).base, self.states[0].base, 'after_carry_recovery_sample')
        if not root['within_existing_root_envelope']: raise RuntimeError('Carry recovery changed authoritative native root')
        if _matrix_snapshot(self.obj.transformation) != before_object or _owner_snapshot(self.grasp_manager) != before_owner:
            raise RuntimeError('Carry recovery modified caller-owned object or native grasp')
        if abs(float(sim.get_world_time())-now) > 1e-7: raise RuntimeError('Carry recovery advanced native physics')
        self._sample = dict(native_time_seconds=now, elapsed_native_seconds=now-self.start_time,
            duration_seconds=self.duration_seconds, actual_hand_positions_world=[list(v) for v in hands],
            both_hand_motion_deltas_m=list(deltas), before_root=before_root, after_root=root, **phase)
        self._last_time, self._last_hands = now, hands
        return self

    def audit(self):
        if not self._sample: return {}
        import magnum as mn
        sim = _legacy()._sim(self.env); result = deepcopy(self._sample)
        hand = _v3(self.human.ee_transform(self.hand).translation)
        grip = _v3(self.obj.transformation.transform_point(mn.Vector3(self.grip_local_body)))
        grip_error = _norm(_sub(hand, grip)); target_error = _norm(_sub(hand, self.target))
        root = _root_roundtrip_receipt(_state(self.human).base, self.states[0].base, 'carry_recovery_audit')
        fresh = abs(float(sim.get_world_time())-result['native_time_seconds']) < .01
        valid = bool(fresh and root['within_existing_root_envelope'] and _held(self.grasp_manager, self.obj, self.hand)
                     and grip_error <= HANDOFF_DISTANCE_M)
        result.update(mode='native_timed_upright_carry_recovery_v9', human_uid=self.human_uid, human_ee_index=self.hand,
            native_object_id=int(self.obj.object_id), actual_grip_world=list(grip), actual_hand_world=list(hand),
            target_world=list(self.target), hand_to_actual_grip_m=grip_error, hand_target_error_m=target_error,
            native_same_id_grasp_held=_held(self.grasp_manager, self.obj, self.hand), native_clock_matches_sample=fresh,
            measured_root=root, carry_recovery_valid=valid,
            completed=bool(result['complete'] and valid and target_error <= ENDPOINT_FIT_M),
            source_receipt=deepcopy(self.source_receipt), duration_forecast=deepcopy(self.duration_forecast),
            object_updated_by_helper=False, native_grasp_updated_by_helper=False,
            grasp_ack_changed=False, cabinet_counter_clearance_validated=False,
            physical_contact_validated=False, visual_only=True)
        return result

    def restore(self):
        """Abort-only pose restoration; no object/GM update or native ACK."""
        _apply_state(self.human, self.states[0])


def set_upright_carry_recovery(env, obj, native_time_seconds, grasp_manager, *,
                              human_uid=1, hand=0, minimum_duration_seconds=1.2):
    """Construct a same-root, same-grasp recovery; caller animates and updates GM."""
    import magnum as mn
    legacy = _legacy(); sim = legacy._sim(env)
    human = legacy._human(sim, human_uid); obj = legacy._object(env, obj)
    now = float(native_time_seconds)
    if not math.isfinite(now) or now < 0 or abs(now-float(sim.get_world_time())) > .01:
        raise ValueError('Actual current native clock required')
    if hand not in (0, 1) or not _held(grasp_manager, obj, hand): raise RuntimeError('Upright carry requires same-ID actual native grasp')
    if not math.isfinite(minimum_duration_seconds) or not 1.2 <= minimum_duration_seconds <= 6.:
        raise ValueError('Bounded minimum recovery duration required')
    original = _state(human); before_object = _matrix_snapshot(obj.transformation)
    before_owner = _owner_snapshot(grasp_manager)
    hands = tuple(_v3(human.ee_transform(h).translation) for h in (0, 1))
    target = comfortable_carry_target(human.base_pos, original.base[0][:3], hand=hand)
    grip_local = _v3(obj.transformation.inverted().transform_point(mn.Vector3(hands[hand])))
    try:
        upright, receipt = _fit_upright_endpoint(env, human, original, target, human_uid=human_uid, hand=hand)
        starts = tuple(int(human.sim_obj.get_link_joint_pos_offset(link)) for link in human.sim_obj.get_link_ids()
                       if int(human.sim_obj.get_link_num_joint_pos(link)) == 4)
        duration, forecast = _choose_native_duration(env, human, obj, (original, upright, upright), hand, starts, minimum_duration_seconds)
        forecast = deepcopy(forecast)
        forecast.update(execution_uses_full_chosen_duration=True, forecast_first_segment_fraction_of_duration=.5,
                        execution_is_slower_than_forecast=True, cabinet_counter_clearance_validated=False)
        return UprightCarryRecovery(env, human, obj, grasp_manager, human_uid, hand, now, duration,
            (original, upright), starts, target, grip_local, hands, receipt, forecast)
    finally:
        _apply_state(human, original)
        if abs(float(sim.get_world_time())-now) > 1e-7: raise RuntimeError('Upright carry planning advanced native physics')
        if _matrix_snapshot(obj.transformation) != before_object or _owner_snapshot(grasp_manager) != before_owner:
            raise RuntimeError('Upright carry planning modified caller-owned object or native grasp')
