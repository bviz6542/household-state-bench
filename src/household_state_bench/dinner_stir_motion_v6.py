"""Dinner-v6 native palm grip for the authored ladle stirring cycle.

Caller selects the anatomical right wrist as EE1 before construction and owns
snap/desnap, clock and workflow. No simulator tick, food or pot is changed.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math

from .dinner_cooking_motion import (
    _legacy, _v3, _add, _sub, _mul, _norm, _cross, _unit, _matvec,
    _native_transform, alignment_rotation, interpolate_joints,
    BOWL_CENTER_LOCAL, STIR_PERIOD_SECONDS, stir_bowl_local, _bowl_vertices,
    stir_work_valid,
)
from .dinner_cooking_motion_v6 import (
    PALM_GRIP_WRIST_LOCAL, _transpose, _matmul, _refine_right_wrist, _finger_curl,
)

# Ladle local +Y (handle axis) is wrist local +Z, across the curled fingers.
LADLE_IN_WRIST_ROTATION = ((1., 0., 0.), (0., 0., -1.), (0., 1., 0.))


def ladle_grip_geometry(bowl_world, actor_right, *, palm_grip=PALM_GRIP_WRIST_LOCAL):
    """Keep actual handle-to-bowl geometry and a stable twist around handle."""
    bowl, right = _v3(bowl_world), _unit(actor_right)
    forward = _unit(_cross((0., 1., 0.), right))
    length = _norm(BOWL_CENTER_LOCAL)
    grip = _add(_add(bowl, _mul(right, .09)), (0., math.sqrt(length * length - .09 ** 2), 0.))
    # Establish a bowl-up orientation using the actor frame, then tilt the
    # complete real mesh so its offset bowl centre reaches the circle exactly.
    axes = (_mul(right, -1.), (0., 1., 0.), forward)
    initial = tuple(tuple(axes[column][row] for column in range(3)) for row in range(3))
    correction = alignment_rotation(_matvec(initial, BOWL_CENTER_LOCAL), _sub(bowl, grip))
    ladle_rotation = _matmul(correction, initial)
    wrist_rotation = _matmul(ladle_rotation, _transpose(LADLE_IN_WRIST_ROTATION))
    wrist = _sub(grip, _matvec(wrist_rotation, _v3(palm_grip)))
    return dict(right=wrist, wrist_rotation=wrist_rotation, grip=grip,
                ladle_rotation=ladle_rotation, bowl=bowl)


def _point(transform, value):
    import magnum as mn
    return _v3(transform.transform_point(mn.Vector3(value)))


@dataclass
class GrippedLadleStirPose:
    env: object = field(repr=False)
    pose: object = field(repr=False)
    pot: object = field(repr=False)
    ladle: object = field(repr=False)
    grasp_manager: object = field(repr=False)
    keyframes: tuple = field(repr=False)
    spherical_starts: tuple
    left_target: tuple
    actor_right: tuple
    start_time: float
    keep_transform: object = field(repr=False)
    finger_channels: tuple = field(default=(), repr=False)
    ik_receipts: tuple = field(default=(), repr=False)
    period: float = STIR_PERIOD_SECONDS
    surface_y: float = .095
    pot_radius: float = .15
    pot_height: float = .24
    palm_grip_local: tuple = PALM_GRIP_WRIST_LOCAL
    _sample: dict = field(default_factory=dict, init=False, repr=False)
    _last_time: object = field(default=None, init=False, repr=False)
    _last_hand: object = field(default=None, init=False, repr=False)
    _recent_hands: list = field(default_factory=list, init=False, repr=False)
    _kinematic_keep_adapter: bool = field(default=False, init=False, repr=False)

    def apply(self, native_time_seconds=None):
        legacy = _legacy(); sim = legacy._sim(self.env)
        now = float(sim.get_world_time() if native_time_seconds is None else native_time_seconds)
        if not math.isfinite(now) or now < self.start_time - 1e-7 or (self._last_time is not None and now < self._last_time - 1e-7):
            raise RuntimeError('Stir motion requires the actual monotone native clock')
        gm = self.grasp_manager
        if int(gm.ee_index) != 1 or not gm.is_grasped or gm.snap_idx != self.ladle.object_id:
            raise RuntimeError('Runner must install the actual right EE1 ladle grasp before apply')
        phase = ((now - self.start_time) / self.period) % 1.
        position = phase * len(self.keyframes); index = int(position) % len(self.keyframes)
        self.pose.joints = interpolate_joints(self.keyframes[index], self.keyframes[(index + 1) % len(self.keyframes)],
                                              position - math.floor(position), self.spherical_starts)
        self.pose.apply()
        # Verified SDK kinematic snap branch ignores the public keep_T argument.
        # Confine the compatibility bridge to that branch; audit actual output.
        if getattr(gm, '_kinematic_mode', False) is True:
            if not hasattr(gm, '_keep_T'):
                raise RuntimeError('Unsupported native kinematic grasp keep-transform layout')
            gm._keep_T = self.keep_transform; self._kinematic_keep_adapter = True
        gm.update_object_to_grasp()
        hands = tuple(_v3(p) for p in legacy._measure_hands(self.pose.human))
        dt = 0. if self._last_time is None else now - self._last_time
        instant_delta = 0. if self._last_hand is None else _norm(_sub(hands[1], self._last_hand))
        delta = instant_delta
        if self._last_time is not None and abs(dt) < 1e-7:
            delta = self._sample.get('right_hand_delta_m', 0.); dt = self._sample.get('motion_sample_dt_seconds', 0.)
        else:
            self._recent_hands = [(t, p) for t, p in self._recent_hands if 0 <= now - t <= .35]
            delta = max([instant_delta] + [_norm(_sub(hands[1], p)) for _, p in self._recent_hands])
            self._recent_hands.append((now, hands[1])); self._last_time, self._last_hand = now, hands[1]
        bowl = _point(self.pot.transformation, stir_bowl_local(phase, surface_y=self.surface_y))
        geometry = ladle_grip_geometry(bowl, self.actor_right, palm_grip=self.palm_grip_local)
        self._sample = dict(mode='native_right_palm_gripped_ladle_stir_v6', native_time_seconds=now,
                            motion_phase=phase, period_seconds=self.period, keyframe_count=len(self.keyframes),
                            target_hand_world=[list(self.left_target), list(geometry['right'])],
                            bowl_target_world=list(bowl), right_hand_delta_m=delta,
                            instantaneous_hand_delta_m=instant_delta, motion_evidence_window_seconds=.35,
                            motion_sample_dt_seconds=dt)
        return self

    def audit(self):
        """Read actual wrist, palm, mesh, native grasp and clock; no mutations."""
        result = deepcopy(self._sample)
        if not result:
            return result
        legacy = _legacy(); sim = legacy._sim(self.env); human = self.pose.human; gm = self.grasp_manager
        hands = tuple(_v3(v) for v in legacy._measure_hands(human))
        palm = _point(human.ee_transform(1), self.palm_grip_local)
        grip = _point(self.ladle.transformation, (0., 0., 0.))
        local_points = [_point(self.pot.transformation.inverted(), _point(self.ladle.transformation, p))
                        for p in _bowl_vertices()]
        radial = max(math.hypot(p[0], p[2]) for p in local_points)
        low, high = min(p[1] for p in local_points), max(p[1] for p in local_points)
        inside = radial <= self.pot_radius - .015 and low >= -self.pot_height / 2 + .014 and high <= self.pot_height / 2 + .002
        errors = [_norm(_sub(hands[i], result['target_hand_world'][i])) for i in (0, 1)]
        ee_index = int(gm.ee_index)
        grasped = bool(ee_index == 1 and gm.is_grasped and gm.snap_idx == self.ladle.object_id)
        at_stove = math.hypot(*(_sub(_v3(human.base_pos), _v3(self.pot.translation))[i] for i in (0, 2))) < 1.2
        fresh = abs(float(sim.get_world_time()) - result['native_time_seconds']) < .01
        grip_error = _norm(_sub(palm, grip)); actual_keep = getattr(gm, '_keep_T', None)
        keep_error = None if actual_keep is None else max(_norm(_sub(_point(actual_keep, p), _point(self.keep_transform, p)))
                                                         for p in ((0., 0., 0.), (.1, 0., 0.), (0., .1, 0.), (0., 0., .1)))
        keep_matches = keep_error is not None and keep_error < 1e-5
        result.update(human_uid=self.pose.uid, actual_hand_world=[list(p) for p in hands],
                      hand_target_distances_m=errors, right_hand_grip_distance_m=grip_error,
                      right_hand_grip_world=list(palm), ladle_grip_world=list(grip),
                      palm_grip_wrist_local=list(self.palm_grip_local), ladle_handle=self.ladle.handle,
                      ladle_native_id=int(self.ladle.object_id), ladle_grasped=grasped,
                      human_ee_index=ee_index, grasped_native_id=gm.snap_idx,
                      bowl_inside_pot=bool(inside), bowl_world=list(_point(self.ladle.transformation, BOWL_CENTER_LOCAL)),
                      bowl_radial_extent_m=radial, bowl_local_height_range_m=[low, high], human_at_stove=at_stove,
                      native_clock_matches_sample=fresh, actual_keep_transform_matches=keep_matches,
                      keep_transform_probe_error_m=keep_error, kinematic_keep_transform_adapter=self._kinematic_keep_adapter,
                      finger_channels=deepcopy(list(self.finger_channels)), finger_pose_authored=bool(self.finger_channels),
                      native_gripper_channels=list(getattr(human.params, 'gripper_joints', [])),
                      finger_contact_simulated=False, physical_contact_simulated=False, fluid_simulated=False,
                      visual_only=True, static_pose=False, original_archive_modified=False,
                      stir_motion_valid=fresh and keep_matches and grip_error < .025 and stir_work_valid(errors,
                          grasped=grasped, bowl_inside=inside, at_stove=at_stove,
                          hand_delta=result['right_hand_delta_m'], delta_seconds=result['motion_sample_dt_seconds']))
        return result

    def restore(self):
        """Runner must desnap first, then park tool and restore default EE."""
        self.pose.restore()


def set_gripped_ladle_stir_pose(env, pot, ladle, native_time_seconds, grasp_manager, *, human_uid=1,
                                keyframes=4, period_seconds=STIR_PERIOD_SECONDS,
                                soup_surface_y=.095, pot_radius=.15, pot_height=.24,
                                palm_grip_local=PALM_GRIP_WRIST_LOCAL):
    """Prepare while right-wrist EE1 is selected and its GM is empty.

    Caller snaps with ``keep_T=pose.keep_transform``, then calls apply(now).
    Four precomputed native arm poses share one root; no per-frame IK occurs.
    """
    legacy = _legacy(); sim = legacy._sim(env); human = legacy._human(sim, human_uid)
    pot, ladle = legacy._object(env, pot), legacy._object(env, ladle)
    now = float(native_time_seconds)
    if not math.isfinite(now) or now < 0 or keyframes != 4 or not math.isfinite(period_seconds) or period_seconds < 1.5:
        raise ValueError('Actual native time, four keyframes and period >=1.5 seconds required')
    if int(grasp_manager.ee_index) != 1 or grasp_manager.is_grasped:
        raise RuntimeError('Prepare ladle IK with empty anatomical right-wrist EE1 manager')
    palm_grip_local = _v3(palm_grip_local); origin = _v3(pot.translation)
    provisional = legacy.set_human_work_pose(env, _add(origin, (0., soup_surface_y + .12, 0.)),
                                            human_uid=human_uid, face_target=True, allow_manual_fallback=False)
    right = _v3(legacy._right_axis(human)); provisional.restore()
    left = _add(_add(origin, _mul(right, -pot_radius)), (0., soup_surface_y + .035, 0.))
    initial_bowl = _point(pot.transformation, stir_bowl_local(0., surface_y=soup_surface_y))
    initial = ladle_grip_geometry(initial_bowl, right, palm_grip=palm_grip_local)
    center = _mul(_add(left, initial['right']), .5)
    first, frames, receipts, finger_channels = None, [], [], []
    try:
        first = legacy._merge_pose(env, center, [left, initial['right']], human_uid=human_uid,
                                  face_target=True, correction_rounds=4)
        for index in range(keyframes):
            bowl = _point(pot.transformation, stir_bowl_local(index / keyframes, surface_y=soup_surface_y))
            geometry = ladle_grip_geometry(bowl, right, palm_grip=palm_grip_local)
            first.apply()
            receipts.append(_refine_right_wrist(first, geometry['right'], geometry['wrist_rotation'], first.details['chain_info']))
            values, finger_channels = _finger_curl(first.joints, human.sim_obj, legacy._quaternion_increment)
            frames.append(tuple(float(v) for v in values))
        starts = tuple(int(human.sim_obj.get_link_joint_pos_offset(link)) for link in human.sim_obj.get_link_ids()
                       if int(human.sim_obj.get_link_num_joint_pos(link)) == 4)
        first.joints = list(frames[0]); first.apply()
        keep = _native_transform(LADLE_IN_WRIST_ROTATION, palm_grip_local)
        ladle.transformation = human.ee_transform(1) @ keep
        return GrippedLadleStirPose(env, first, pot, ladle, grasp_manager, tuple(frames), starts,
                                   left, right, now, keep, tuple(finger_channels), tuple(receipts),
                                   period_seconds, soup_surface_y, pot_radius, pot_height, palm_grip_local)
    except BaseException:
        if first is not None:
            first.restore()
        raise
