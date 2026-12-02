"""Native-right-hand knife grip and a small authored chopping cycle.

The runner releases the ingredient onto the board, owns EE1 grasp lifetime,
and advances native time. This module never moves food or advances physics.
Finger curling and arm motion are presentation, not cutting/contact physics.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math

from .dinner_cooking_motion import (
    _v3, _add, _sub, _mul, _dot, _norm, _cross, _unit, _matvec,
    _legacy, _native_transform, knife_rotation, interpolate_joints,
)

KNIFE_GRIP_LOCAL = (-.047, 0., 0.)
KNIFE_EDGE_LOCAL = (.105, -.046, 0.)
PALM_GRIP_WRIST_LOCAL = (-.065, -.025, 0.)
# Knife +X runs across the curled fingers, along the wrist's local +Z.
KNIFE_IN_WRIST_ROTATION = ((0., 0., -1.), (0., 1., 0.), (1., 0., 0.))
CHOP_PERIOD_SECONDS = 1.4
CHOP_STROKE_M = .030


def _transpose(matrix):
    return tuple(tuple(matrix[j][i] for j in range(3)) for i in range(3))


def _matmul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3))
                       for j in range(3)) for i in range(3))


def knife_keep_translation(palm_grip=PALM_GRIP_WRIST_LOCAL):
    """Keep the mesh's handle centre at the anatomical palm, not the wrist."""
    return _sub(_v3(palm_grip), _matvec(KNIFE_IN_WRIST_ROTATION, KNIFE_GRIP_LOCAL))


def chop_geometry(food_position, actor_right, phase, *, stroke_m=CHOP_STROKE_M,
                  palm_grip=PALM_GRIP_WRIST_LOCAL):
    """Desired wrist/blade geometry, independent of any simulator ordering."""
    food, right = _v3(food_position), _unit(actor_right)
    if not math.isfinite(phase) or not .01 <= stroke_m <= .045:
        raise ValueError('Finite phase and a 0.01..0.045m chopping stroke required')
    # A nearly horizontal blade points from the right hand toward the food.
    rotation = knife_rotation(_add(_mul(right, -1.), (0., -.045, 0.)))
    lift = stroke_m * (.5 - .5 * math.cos(2. * math.pi * (phase % 1.)))
    edge = _add(food, (0., .012 + lift, 0.))
    grip = _sub(edge, _matvec(rotation, _sub(KNIFE_EDGE_LOCAL, KNIFE_GRIP_LOCAL)))
    wrist_rotation = _matmul(rotation, _transpose(KNIFE_IN_WRIST_ROTATION))
    wrist = _sub(grip, _matvec(wrist_rotation, _v3(palm_grip)))
    forward = _unit(_cross((0., 1., 0.), right))
    left = _add(_add(_add(food, _mul(right, -.025)), _mul(forward, -.028)), (0., .025, 0.))
    return dict(left=left, right=wrist, wrist_rotation=wrist_rotation,
                edge=edge, knife_rotation=rotation, grip=grip, lift=lift)


def _rotation_of(transform):
    import magnum as mn
    columns = [_v3(transform.transform_vector(mn.Vector3(*v)))
               for v in ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))]
    return tuple(tuple(columns[column][row] for column in range(3)) for row in range(3))


def _finger_curl(joints, native_object, increment):
    """Apply only discovered spherical right-finger joints, with exact receipt."""
    result, applied = list(joints), []
    for link in native_object.get_link_ids():
        name = native_object.get_link_name(link).lower()
        if not ('right' in name or name.startswith('r_')):
            continue
        finger = next((f for f in ('index', 'middle', 'ring', 'pinky', 'thumb') if f in name), None)
        if finger is None or int(native_object.get_link_num_joint_pos(link)) != 4:
            continue
        number = next((n for n in (1, 2, 3) if name.endswith(str(n)) or '_%d' % n in name), None)
        if number is None:
            continue
        # Finger flexion is authored from actual named URDF channels. Thumb
        # proximal opposition uses X; the other flexions use local Z.
        axis = 0 if finger == 'thumb' and number == 1 else 2
        angle = ((.65, .60, .45) if finger == 'thumb' else (1.10, 1.40, .70))[number - 1]
        start = int(native_object.get_link_joint_pos_offset(link))
        result[start:start + 4] = increment(result[start:start + 4], axis, angle)
        applied.append(dict(name=native_object.get_link_name(link), start=start,
                            local_axis=axis, angle_radians=angle))
    return result, applied


def _refine_right_wrist(pose, target, rotation, chain_info, *, iterations=42):
    """Bounded native FK positional+orientation IK, once per keyframe only."""
    import numpy as np
    legacy = _legacy()
    joints = np.asarray(pose.joints, dtype=float).copy()
    groups = [j for j in chain_info['joint_slices'][1] if j['count'] == 4
              and not any(f in j['name'].lower() for f in ('index', 'middle', 'ring', 'pinky', 'thumb'))]
    variables = [(j['start'], axis) for j in groups for axis in range(3)]
    if not variables:
        raise RuntimeError('No native right-arm spherical joints for wrist orientation')
    target, rotation = np.asarray(target), np.asarray(rotation)
    weight, epsilon = .055, .008

    def apply(values):
        pose.human.set_joint_transform(list(values), pose.offset, pose.base)
        pose.human.update()

    def observation():
        transform = pose.human.ee_transform(1)
        return np.concatenate((np.asarray(transform.translation, dtype=float),
                               np.asarray(_rotation_of(transform)).reshape(9) * weight))

    desired = np.concatenate((target, rotation.reshape(9) * weight))
    history = []
    apply(joints)
    for _ in range(iterations):
        actual = observation(); error = desired - actual
        history.append(float(np.linalg.norm(error)))
        if np.linalg.norm(error[:3]) < .006 and np.linalg.norm(error[3:]) < .007:
            break
        columns = []
        for start, axis in variables:
            candidate = joints.copy()
            candidate[start:start + 4] = legacy._quaternion_increment(joints[start:start + 4], axis, epsilon)
            apply(candidate); columns.append((observation() - actual) / epsilon)
        apply(joints)
        jacobian = np.stack(columns, axis=1)
        step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + np.eye(12) * .018 ** 2, error)
        largest = max(float(np.linalg.norm(step[i:i + 3])) for i in range(0, len(step), 3))
        if largest > .16:
            step *= .16 / largest
        improved = False
        for fraction in (1., .5, .25, .1):
            candidate = joints.copy()
            for (start, axis), amount in zip(variables, step * fraction):
                candidate[start:start + 4] = legacy._quaternion_increment(candidate[start:start + 4], axis, float(amount))
            apply(candidate)
            if np.linalg.norm(desired - observation()) < history[-1] - 1e-7:
                joints = candidate; improved = True; break
        if not improved:
            apply(joints); break
    pose.joints = list(joints); pose.apply()
    return dict(method='native_FK_right_wrist_position_and_orientation_DLS',
                iterations=len(history), weighted_error_history=history,
                final_position_error_m=float(np.linalg.norm(target - np.asarray(pose.human.ee_transform(1).translation))))


def chop_work_valid(errors, *, grasped, grip_error, edge_error, hand_delta, delta_seconds,
                    clock_matches=True):
    return bool(len(errors) == 2 and all(math.isfinite(v) and 0 <= v < .065 for v in errors)
                and grasped and math.isfinite(grip_error) and grip_error < .018
                and math.isfinite(edge_error) and edge_error < .055
                and math.isfinite(hand_delta) and hand_delta > 1e-5
                and math.isfinite(delta_seconds) and 0 < delta_seconds <= .5 and clock_matches)


@dataclass
class GrippedChopPose:
    env: object = field(repr=False)
    pose: object = field(repr=False)
    food: object = field(repr=False)
    knife: object = field(repr=False)
    grasp_manager: object = field(repr=False)
    keyframes: tuple = field(repr=False)
    spherical_starts: tuple
    food_position: tuple
    actor_right: tuple
    start_time: float
    keep_transform: object = field(repr=False)
    finger_channels: tuple = field(default=(), repr=False)
    ik_receipts: tuple = field(default=(), repr=False)
    period: float = CHOP_PERIOD_SECONDS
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
            raise RuntimeError('Chop motion requires the actual monotone native clock')
        if int(self.grasp_manager.ee_index) != 1:
            raise RuntimeError('Knife motion requires anatomical right EE1 grasp manager')
        if not self.grasp_manager.is_grasped or self.grasp_manager.snap_idx != self.knife.object_id:
            raise RuntimeError('Runner must install the native right-hand knife grasp before apply')
        phase = ((now - self.start_time) / self.period) % 1.
        position = phase * len(self.keyframes); index = int(position) % len(self.keyframes)
        self.pose.joints = interpolate_joints(self.keyframes[index], self.keyframes[(index + 1) % len(self.keyframes)],
                                              position - math.floor(position), self.spherical_starts)
        self.pose.apply()
        # Verified Habitat SDK compatibility: its kinematic snap branch returns
        # before assigning the supplied keep_T. No public setter exists there.
        # Restrict this adapter to that exact native branch and audit the result.
        if getattr(self.grasp_manager, '_kinematic_mode', False) is True:
            if not hasattr(self.grasp_manager, '_keep_T'):
                raise RuntimeError('Unsupported native kinematic grasp keep-transform layout')
            self.grasp_manager._keep_T = self.keep_transform
            self._kinematic_keep_adapter = True
        # Public native GM maintains the fixed wrist->knife transform. No
        # independent per-frame knife rotation or fake grasp is installed here.
        self.grasp_manager.update_object_to_grasp()
        hands = tuple(_v3(v) for v in legacy._measure_hands(self.pose.human))
        dt = 0. if self._last_time is None else now - self._last_time
        instant_delta = 0. if self._last_hand is None else _norm(_sub(hands[1], self._last_hand))
        delta = instant_delta
        if self._last_time is not None and abs(dt) < 1e-7:
            delta = self._sample.get('right_hand_delta_m', 0.); dt = self._sample.get('motion_sample_dt_seconds', 0.)
        else:
            # A valid smooth turnaround has zero instantaneous velocity. Use a
            # short observed-FK window so a normal reversal is not interpreted
            # as stalled work; a hand frozen for >0.35s still loses validity.
            self._recent_hands = [(t, p) for t, p in self._recent_hands if 0 <= now - t <= .35]
            delta = max([instant_delta] + [_norm(_sub(hands[1], p)) for _, p in self._recent_hands])
            self._recent_hands.append((now, hands[1]))
            self._last_time, self._last_hand = now, hands[1]
        geometry = chop_geometry(self.food_position, self.actor_right, phase, palm_grip=self.palm_grip_local)
        self._sample = dict(mode='native_right_hand_gripped_chop_v6', native_time_seconds=now,
                            motion_phase=phase, period_seconds=self.period,
                            target_hand_world=[list(geometry['left']), list(geometry['right'])],
                            blade_edge_target_world=list(geometry['edge']), right_hand_delta_m=delta,
                            instantaneous_hand_delta_m=instant_delta, motion_evidence_window_seconds=.35,
                            motion_sample_dt_seconds=dt, keyframe_count=len(self.keyframes))
        return self

    def audit(self):
        """Observe FK, actual mesh and GM only; never apply or advance clock."""
        import magnum as mn
        result = deepcopy(self._sample)
        if not result:
            return result
        legacy = _legacy(); sim = legacy._sim(self.env); human = self.pose.human
        hands = tuple(_v3(v) for v in legacy._measure_hands(human))
        palm = _v3(human.ee_transform(1).transform_point(mn.Vector3(self.palm_grip_local)))
        grip = _v3(self.knife.transformation.transform_point(mn.Vector3(KNIFE_GRIP_LOCAL)))
        edge = _v3(self.knife.transformation.transform_point(mn.Vector3(KNIFE_EDGE_LOCAL)))
        errors = [_norm(_sub(hands[i], result['target_hand_world'][i])) for i in (0, 1)]
        ee_index = int(self.grasp_manager.ee_index)
        grasped = bool(ee_index == 1 and self.grasp_manager.is_grasped and self.grasp_manager.snap_idx == self.knife.object_id)
        grip_error = _norm(_sub(palm, grip)); edge_error = _norm(_sub(edge, result['blade_edge_target_world']))
        fresh = abs(float(sim.get_world_time()) - result['native_time_seconds']) < .01
        actual_keep = getattr(self.grasp_manager, '_keep_T', None)
        keep_error = None
        if actual_keep is not None:
            keep_error = max(_norm(_sub(
                _v3(actual_keep.transform_point(mn.Vector3(point))),
                _v3(self.keep_transform.transform_point(mn.Vector3(point)))))
                for point in ((0., 0., 0.), (.1, 0., 0.), (0., .1, 0.), (0., 0., .1)))
        keep_matches = keep_error is not None and keep_error < 1e-5
        result.update(human_uid=self.pose.uid, actual_hand_world=[list(v) for v in hands],
                      hand_target_distances_m=errors, knife_native_id=int(self.knife.object_id),
                      knife_grasped=grasped, ee_index=ee_index, human_ee_index=ee_index,
                      grasped_native_id=self.grasp_manager.snap_idx,
                      right_hand_grip_world=list(palm), knife_grip_world=list(grip),
                      knife_grip_error_m=grip_error, blade_edge_world=list(edge), blade_edge_target_error_m=edge_error,
                      knife_grip_local=list(KNIFE_GRIP_LOCAL), palm_grip_wrist_local=list(self.palm_grip_local),
                      native_clock_matches_sample=fresh, finger_channels=deepcopy(list(self.finger_channels)),
                      actual_keep_transform_matches=keep_matches, keep_transform_probe_error_m=keep_error,
                      kinematic_keep_transform_adapter=self._kinematic_keep_adapter,
                      finger_pose_authored=bool(self.finger_channels), finger_contact_simulated=False,
                      native_gripper_channels=list(getattr(human.params, 'gripper_joints', [])),
                      physical_cutting_simulated=False, original_archive_modified=False,
                      chop_motion_valid=keep_matches and chop_work_valid(errors, grasped=grasped, grip_error=grip_error,
                          edge_error=edge_error, hand_delta=result['right_hand_delta_m'],
                          delta_seconds=result['motion_sample_dt_seconds'], clock_matches=fresh))
        return result

    def restore(self):
        """Runner must desnap knife first, then park it and restore EE index."""
        self.pose.restore()


def set_gripped_chop_pose(env, targetobj, station, *, native_time_seconds, grasp_manager,
                          human_uid=1, food_position=None, keyframes=4,
                          period_seconds=CHOP_PERIOD_SECONDS, palm_grip_local=PALM_GRIP_WRIST_LOCAL):
    """Build keyframes while EE1 manager is empty, expose keep_transform.

    Caller: pose = set_gripped_chop_pose(...); gm.snap_to_obj(knife_id,
    force=True, keep_T=pose.keep_transform); pose.apply(actual_native_time).
    Ingredient must already be released on the board; it is never moved here.
    """
    import numpy as np
    legacy = _legacy(); sim = legacy._sim(env); human = legacy._human(sim, human_uid)
    food = legacy._object(env, targetobj); knife = legacy._object(env, station.knife)
    now = float(native_time_seconds)
    if not math.isfinite(now) or now < 0 or keyframes not in (2, 4) or not math.isfinite(period_seconds) or period_seconds < .8:
        raise ValueError('Actual native time, two/four keyframes and period >=0.8 seconds required')
    if int(grasp_manager.ee_index) != 1 or grasp_manager.is_grasped:
        raise RuntimeError('Prepare knife IK only with empty anatomical right EE1 manager')
    if food_position is None:
        food_position = _v3(food.translation)
    food_position, palm_grip_local = _v3(food_position), _v3(palm_grip_local)
    provisional = legacy.set_human_work_pose(env, food_position, human_uid=human_uid,
                                            face_target=True, allow_manual_fallback=False)
    right = _v3(legacy._right_axis(human)); provisional.restore()
    initial = chop_geometry(food_position, right, 0., palm_grip=palm_grip_local)
    center = _mul(_add(initial['left'], initial['right']), .5)
    first, frames, receipts, finger_channels = None, [], [], []
    try:
        # Solve once, then keep one root and solve each arm frame in that root.
        first = legacy._merge_pose(env, center, [initial['left'], initial['right']],
                                  human_uid=human_uid, face_target=True, correction_rounds=4)
        chain_info = first.details['chain_info']
        for index in range(keyframes):
            geometry = chop_geometry(food_position, right, index / keyframes, palm_grip=palm_grip_local)
            first.apply()
            receipts.append(_refine_right_wrist(first, geometry['right'], geometry['wrist_rotation'], chain_info))
            values, finger_channels = _finger_curl(first.joints, human.sim_obj, legacy._quaternion_increment)
            frames.append(tuple(float(v) for v in values))
        starts = tuple(int(human.sim_obj.get_link_joint_pos_offset(link)) for link in human.sim_obj.get_link_ids()
                       if int(human.sim_obj.get_link_num_joint_pos(link)) == 4)
        first.joints = list(frames[0]); first.apply()
        keep = _native_transform(KNIFE_IN_WRIST_ROTATION, knife_keep_translation(palm_grip_local))
        knife.transformation = human.ee_transform(1) @ keep
        return GrippedChopPose(env, first, food, knife, grasp_manager, tuple(frames), starts,
                               food_position, right, now, keep, tuple(finger_channels), tuple(receipts),
                               period_seconds, palm_grip_local)
    except BaseException:
        if first is not None:
            first.restore()
        raise
