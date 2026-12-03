"""Held-bar translation with a declared storage turn lane, never auto-yaw.

The source, destination, full2.2m asset, lift, arm/attachment and sampled native
sweep gates are retained. One storage approach is the turnpoint for both public
directions. Native translations preserve actual heading; the original face
primitive follows an explicit north-side arc so +/-pi cannot choose its side.
No simulator is constructed and no model is loaded by importing this module.
"""
import math

from .exercise_motion import transform_points
from .exercise_reference_v2 import ExerciseReferenceV2
from .exercise_session_bar_workspace_v5 import (
    ExerciseSessionRuntimeV5, ExerciseSessionQwenV5, terminal_plan,
)
from .exercise_session_runtime_v2 import CurrentRouteBlocked
from .family_navigation import path_clear


PROFILE = 'FULL_BAR_FIXED_HEADING_STORAGE_TURN_LANE_V6'
POINT_TOLERANCE_M = .003
FACE_TOLERANCE_RAD = .015
MAX_TURN_STEP_RAD = .15
HEADING_READBACK_RAD = 1e-5
BASE_READBACK_M = 2e-5


def wrapped_angle(value):
    return (float(value)+math.pi)%(2*math.pi)-math.pi


def held_lane_plan(current_base, current_body, current_yaw, end_base, goal_body,
                   storage_approach, target_zone):
    """One fixed lane and reciprocal north-side arc, from actual held offset."""
    if target_zone not in ('deadlift_station', 'barbell_storage'):
        raise ValueError('Only the two original bar transport destinations are supported')
    plan = terminal_plan(current_base, current_body, current_yaw, end_base, goal_body)
    if not plan['accepted']:
        raise ValueError('Actual held radius does not match the unchanged destination')
    lane = [float(v) for v in storage_approach]
    if len(lane) != 3 or not all(math.isfinite(v) for v in lane):
        raise ValueError('Exact finite declared storage approach required')
    supply = target_zone == 'deadlift_station'
    source_reference, target_reference = (-math.pi, 0.) if supply else (0., -math.pi)
    source_angle = source_reference+wrapped_angle(float(current_yaw)-source_reference)
    target_angle = target_reference+wrapped_angle(plan['target_yaw']-target_reference)
    if abs(source_angle-source_reference) > FACE_TOLERANCE_RAD or \
            abs(target_angle-target_reference) > FACE_TOLERANCE_RAD:
        raise ValueError('Measured bar source/target facing is outside the declared storage-lane geometry')
    sign = 1 if supply else -1
    distance = sign*(target_angle-source_angle)
    if not 0. < distance <= math.pi+2*FACE_TOLERANCE_RAD:
        raise ValueError('Unexpected north-side turn extent; no alternate arc')
    entry = [plan['actual_current_base'][0], lane[1], lane[2]]
    return dict(plan, profile=PROFILE, target_zone=target_zone,
        source_yaw=float(current_yaw), source_yaw_unwrapped=source_angle,
        target_yaw_unwrapped=target_angle, turn_direction=sign,
        declared_lane_entry=entry, declared_storage_turnpoint=lane,
        declared_final_endpoint=list(plan['declared_end_base']),
        turn_lane_z=lane[2], selected_arc='NORTH_SIDE_RECIPROCAL_UNWRAPPED_MINUS_PI_TO_ZERO',
        prior_evidence_scope='Older accepted SUPPLY turn at storage point only; this new execution and reverse arc still require native sweep',
        translation_heading_law='SOURCE_YAW_TO_LANE_AND_TURNPOINT_THEN_ACTUAL_COMPLETED_TARGET_YAW_TO_ENDPOINT',
        alternate_lane_search=False, source_goal_or_asset_changed=False)


def corner_turn_envelope(base, world_corners, current_yaw, turnpoint, start_angle, end_angle):
    """Analytic horizontal extrema of all current native body/root corners.

    These are visual/AABB corner commands around an actual base, not collision
    geometry or proof that the sector is clear. No centre-only radius is used.
    """
    import numpy as np
    origin, corners, pivot = (np.asarray(v, dtype=float) for v in (base, world_corners, turnpoint))
    values = [float(current_yaw), float(start_angle), float(end_angle)]
    if origin.shape != (3,) or pivot.shape != (3,) or corners.shape != (8, 3) or \
            not np.isfinite(np.r_[origin, pivot, corners.reshape(-1), values]).all():
        raise ValueError('Actual finite base, eight native corners and declared turn required')
    c, s = math.cos(values[0]), math.sin(values[0])
    relative = corners-origin
    local = relative.copy()
    local[:, 0] = c*relative[:, 0]-s*relative[:, 2]
    local[:, 2] = s*relative[:, 0]+c*relative[:, 2]
    low, high = sorted(values[1:])
    samples = []
    for point in local:
        angles = [low, high]
        for critical in (math.atan2(point[2], point[0]), math.atan2(-point[0], point[2])):
            for multiple in range(-3, 4):
                angle = critical+multiple*math.pi
                if low <= angle <= high:
                    angles.append(angle)
        for angle in angles:
            ca, sa = math.cos(angle), math.sin(angle)
            samples.append([pivot[0]+ca*point[0]+sa*point[2],
                pivot[1]+point[1], pivot[2]-sa*point[0]+ca*point[2]])
    points = np.asarray(samples)
    return dict(actual_base=list(origin), actual_world_corners=corners.tolist(),
        measured_base_heading_local_corners=local.tolist(),
        declared_turnpoint=list(pivot), unwrapped_arc=[values[1], values[2]],
        horizontal_full_corner_radius_m=float(np.max(np.linalg.norm(local[:, [0, 2]], axis=1))),
        analytic_corner_arc_aabb=[points.min(0).tolist(), points.max(0).tolist()],
        scope='Rigid current body/root corner extrema; not collider or native clearance proof')


def _overlap(low, high, box):
    return all(float(high[i]) >= float(box['min_world'][i]) and
               float(low[i]) <= float(box['max_world'][i]) for i in range(3))


class _HeldBarLane:
    def _lane_nav_base(self):
        w = self.w
        result = w.np.asarray(w.actor(0).base_pos, dtype=float).copy()
        result[1] += w.robot_navmesh_floor_delta
        return result

    def _lane_corners(self):
        w = self.w
        return transform_points(w.matrix_rows(w.items['barbell'].transformation), self._bar_local_corners())

    def _lane_same_grasp(self, job):
        w = self.w
        gm = w.grasp(0)
        self.require(gm.is_grasped and int(gm.snap_idx) == int(w.items['barbell'].object_id),
            'Storage-lane movement requires the exact current native bar grasp')
        self.require(job.get('attachment') is not None, 'Original measured attachment required')

    def _lane_native_leg(self, job, declared_target, label):
        w, np = self.w, self.w.np
        start = self._lane_nav_base()
        target = np.asarray(declared_target, dtype=float)
        self.require(target.shape == (3,) and np.isfinite(target).all(),
            'One declared finite storage-lane endpoint required')
        snapped = np.asarray(w.sim.pathfinder.snap_point(w.mn.Vector3(target)), dtype=float)
        self.require(snapped.shape == (3,) and np.isfinite(snapped).all() and
            float(np.linalg.norm(snapped-target)) <= .08 and
            float(np.linalg.norm((snapped-target)[[0, 2]])) <= POINT_TOLERANCE_M,
            'Fixed storage-lane point is not at its declared native XZ; no replacement point')
        delta = snapped-start
        length = float(np.linalg.norm(delta))
        if length <= POINT_TOLERANCE_M:
            row = dict(leg=label, tick=w.tick, start=start.tolist(), declared_target=target.tolist(),
                actual_snapped_target=snapped.tolist(), actual_native_points=[],
                already_at_endpoint_within_original_3mm=True, native_path_query=False,
                no_translation_issued=True)
            self._write_row('bar_lane_native_legs.jsonl', row)
            return []
        leg = self._native_leg(start, snapped)
        self.require(leg is not None and len(leg) >= 2, 'No native path for the fixed lane leg')
        points = np.asarray(leg, dtype=float)
        self.require(points.ndim == 2 and points.shape[1] == 3 and np.isfinite(points).all() and
            float(np.linalg.norm(points[0]-start)) <= POINT_TOLERANCE_M and
            float(np.linalg.norm(points[-1]-snapped)) <= POINT_TOLERANCE_M,
            'Actual native lane path does not retain its declared endpoints')
        direction = delta/length
        deviations = [float(np.linalg.norm((point-start)-direction*float(np.dot(point-start, direction)))) for point in points]
        total = sum(float(np.linalg.norm(b-a)) for a, b in zip(points, points[1:]))
        self.require(max(deviations) <= POINT_TOLERANCE_M and total <= length+POINT_TOLERANCE_M,
            'Fixed storage-lane leg bends; no corner graph or alternate route')
        static = self._route_obstacles(0, dynamic=False)
        self.require(path_clear(points, static, radius=.30), 'Fixed storage-lane body path intersects a fixture')
        if not path_clear(points, self._route_obstacles(0), radius=.30):
            raise CurrentRouteBlocked('Current partner blocks the same declared storage-lane leg')
        self._write_row('bar_lane_native_legs.jsonl', dict(leg=label, tick=w.tick,
            start=start.tolist(), declared_target=target.tolist(), actual_snapped_target=snapped.tolist(),
            actual_native_points=points.tolist(), native_path_query=True, total_native_length_m=total,
            max_line_deviation_m=max(deviations), alternate_route=False))
        return [snapped.copy()]

    def route(self, uid, target):
        job = self.robot_job
        if uid != 0 or job is None or job.get('key') != 'barbell' or \
                job.get('phase') not in ('lift_carry', 'await_carry_route', 'carry'):
            return super().route(uid, target)
        w, np = self.w, self.w.np
        self._lane_same_grasp(job)
        if 'bar_lane_plan' not in job:
            actual = np.asarray(w.matrix_rows(w.items['barbell'].transformation), dtype=float)
            expected = np.asarray(w.matrix_rows(job['lift_body']), dtype=float)
            expected = expected.copy(); expected[1, 3] += job['payload_lift_plan']['lift_delta_y']
            self.require(float(np.linalg.norm(actual[:3, 3]-expected[:3, 3])) <= .075 and
                float(np.linalg.norm(actual[:3, :3]-expected[:3, :3])) <= .014,
                'Current lifted bar differs from the original source lift geometry; no repair')
            plan = held_lane_plan(w.actor(0).base_pos, w.items['barbell'].translation,
                w.actor(0).base_rot, target, self._destination_body(job).translation,
                w.layout['robot_approaches']['barbell_storage'], job['target'])
            pivot = list(plan['declared_storage_turnpoint']); pivot[1] = float(w.actor(0).base_pos[1])
            envelope = corner_turn_envelope(w.actor(0).base_pos, self._lane_corners(),
                w.actor(0).base_rot, pivot, plan['source_yaw_unwrapped'], plan['target_yaw_unwrapped'])
            plan.update(tick=w.tick, native_seconds=self._clock(), action=job['action'],
                source=job['source'], target=job['target'], actual_corner_turn_envelope=envelope,
                actual_current_body_rows=actual.tolist(),
                actual_body_from_root_rows=w.frames['barbell']['body_from_root_rows'],
                actual_body_local_corners=self._bar_local_corners().tolist())
            job['bar_lane_plan'] = plan
            job['bar_lane_fixed_yaw'] = float(w.actor(0).base_rot)
            self._write_row('bar_lane_plans.jsonl', plan)
        return self._lane_native_leg(job, job['bar_lane_plan']['declared_lane_entry'], 'SOURCE_TO_LANE_ENTRY')

    def _lane_dynamic_payload_blocked(self, low, high, boxes):
        return [box for box in boxes if box.get('current_only') is True and _overlap(low, high, box)]

    def _lane_wait(self, job, reason):
        self.held_update(0, 'barbell', job)
        self._wait('robot', reason)

    def _lane_translate(self, job):
        """One bounded native base translation; do not call auto-heading move."""
        w, np = self.w, self.w.np
        self._lane_same_grasp(job)
        actor = w.actor(0)
        yaw = float(actor.base_rot)
        self.require(abs(wrapped_angle(yaw-job['bar_lane_fixed_yaw'])) <= HEADING_READBACK_RAD,
            'Actual source/target heading changed during fixed-heading translation')
        if not job['route']:
            self.held_update(0, 'barbell', job)
            return True
        start = self._lane_nav_base()
        target = np.asarray(job['route'][0], dtype=float)
        delta = target-start; distance = float(np.linalg.norm(delta))
        elapsed = float(w.last_native_elapsed)
        self.require(math.isfinite(elapsed) and elapsed > 0. and math.isfinite(float(w.dt)) and w.dt > 0.,
            'Actual positive native control interval required for bounded translation')
        step_limit = min(float(w.dt), elapsed)
        amount = min(distance, step_limit)
        end = start+delta/distance*amount if distance > 1e-9 else start.copy()
        boxes = self._route_obstacles(0)
        corners = self._lane_corners()
        moved = corners+(end-start)
        low, high = np.minimum(corners.min(0), moved.min(0)), np.maximum(corners.max(0), moved.max(0))
        if not path_clear([start, end], boxes, radius=.30) or self._lane_dynamic_payload_blocked(low, high, boxes):
            self.event('bar_lane_current_interval_wait', phase=job['phase'],
                current_obstacles=boxes, current_start=start.tolist(), next_fixed_point=end.tolist(),
                predicted_rigid_payload_interval_aabb=[low.tolist(), high.tolist()], alternate_route=False)
            self._lane_wait(job, 'Current partner/body blocks the same fixed-heading storage-lane interval')
            return False
        before = np.asarray(actor.base_pos, dtype=float).copy()
        arm = np.asarray(actor.arm_joint_pos, dtype=float).copy()
        keep = np.asarray(job['attachment'].K, dtype=float).copy()
        physical = end-np.asarray([0., w.robot_navmesh_floor_delta, 0.])
        actor.base_pos = w.mn.Vector3(physical)
        actor.update()
        actual = np.asarray(actor.base_pos, dtype=float)
        after_yaw = float(actor.base_rot)
        self.require(float(np.linalg.norm(actual-physical)) <= BASE_READBACK_M and
            float(np.linalg.norm(actual-before)) <= step_limit+BASE_READBACK_M,
            'Actual fixed-heading base movement differs from the native bounded command')
        self.require(abs(wrapped_angle(after_yaw-yaw)) <= HEADING_READBACK_RAD and
            np.allclose(np.asarray(actor.arm_joint_pos), arm, atol=1e-6, rtol=0.) and
            np.array_equal(np.asarray(job['attachment'].K), keep),
            'Fixed-heading native movement changed heading, arm joints or attachment')
        packet = dict(tick=w.tick, native_seconds=self._clock(), phase=job['phase'],
            before_base=before.tolist(), commanded_base=physical.tolist(), actual_base=actual.tolist(),
            actual_before_yaw=yaw, actual_after_yaw=after_yaw, yaw_setter_used=False,
            measured_previous_native_interval_seconds=elapsed, nominal_control_interval_seconds=float(w.dt),
            maximum_step_m=step_limit, actual_step_m=float(np.linalg.norm(actual-before)),
            actual_arm_joints_before=arm.tolist(), actual_arm_joints_after=[float(v) for v in actor.arm_joint_pos],
            original_attachment_unchanged=True, original_full_bar_sweep_required=True)
        self._write_row('bar_lane_translation_steps.jsonl', packet)
        self.held_update(0, 'barbell', job)
        if distance <= amount+1e-8:
            job['route'].pop(0)
        return not job['route']

    def _lane_begin_leg(self, job, phase, target):
        job.update(phase=phase, route=None, bar_lane_leg_target=list(target))

    def _lane_finish_endpoint(self, job):
        w, np = self.w, self.w.np
        self._lane_same_grasp(job)
        end = np.asarray(job['bar_lane_plan']['declared_final_endpoint'])
        base_error = float(np.linalg.norm((np.asarray(w.actor(0).base_pos)-end)[[0, 2]]))
        actual = np.asarray(w.items['barbell'].translation)
        goal = np.asarray(self._destination_body(job).translation)
        error = float(np.linalg.norm((actual-goal)[[0, 2]]))
        self.event('bar_lane_actual_endpoint', actual_body=actual.tolist(), declared_goal=goal.tolist(),
            actual_base_xz_error_m=base_error, endpoint_xz_error_m=error,
            original_target_tolerance_m=.08, no_object_repair=True)
        self.require(base_error <= POINT_TOLERANCE_M and error <= .08,
            'Actual fixed-lane bar endpoint misses the original declared base/body target')
        job['phase'] = 'align_release'

    def _lane_turn(self, job):
        w, np = self.w, self.w.np
        self._lane_same_grasp(job)
        plan = job['bar_lane_plan']; actor = w.actor(0)
        turnpoint = np.asarray(plan['declared_storage_turnpoint'])
        self.require(float(np.linalg.norm((np.asarray(actor.base_pos)-turnpoint)[[0, 2]])) <= POINT_TOLERANCE_M,
            'Actual storage turnpoint differs from its unchanged declared approach')
        previous = job['bar_lane_turn_unwrapped']
        before_yaw = float(actor.base_rot)
        current = previous+wrapped_angle(before_yaw-previous)
        self.require(abs(current-previous) <= HEADING_READBACK_RAD,
            'Held-bar heading changed outside the explicit reciprocal north arc')
        sign = plan['turn_direction']; target = plan['target_yaw_unwrapped']
        remaining = sign*(target-current)
        self.require(-FACE_TOLERANCE_RAD <= remaining <= math.pi+2*FACE_TOLERANCE_RAD and
            -math.pi-FACE_TOLERANCE_RAD <= current <= FACE_TOLERANCE_RAD,
            'Actual held-bar turn left the declared north-side arc')
        command = target if remaining <= FACE_TOLERANCE_RAD else current+sign*min(MAX_TURN_STEP_RAD, remaining)
        base = np.asarray(actor.base_pos, dtype=float).copy()
        pivot = base.copy()
        envelope = corner_turn_envelope(base, self._lane_corners(), before_yaw, pivot, current, command)
        boxes = self._route_obstacles(0)
        low, high = envelope['analytic_corner_arc_aabb']
        if not path_clear([self._lane_nav_base(), self._lane_nav_base()], boxes, radius=.30) or \
                self._lane_dynamic_payload_blocked(low, high, boxes):
            self.event('bar_lane_current_turn_wait', phase=job['phase'], current_obstacles=boxes,
                predicted_rigid_corner_interval=envelope, alternate_arc=False)
            self._lane_wait(job, 'Current partner blocks the same declared north-side held-bar turn')
            return
        elapsed = float(w.last_native_elapsed)
        self.require(math.isfinite(elapsed) and elapsed > 0., 'Actual native interval required for held-turn budget')
        job['bar_lane_turn_active_seconds'] += elapsed
        self.require(job['bar_lane_turn_active_seconds'] <= 4.,
            'Actual north-side held-bar turn exceeded four active native seconds')
        aim = base+np.asarray([math.cos(command), 0., -math.sin(command)])
        arm = np.asarray(actor.arm_joint_pos, dtype=float).copy()
        keep = np.asarray(job['attachment'].K, dtype=float).copy()
        faced = ExerciseReferenceV2.robot_face(self, aim)
        after_yaw = float(actor.base_rot)
        delta = wrapped_angle(after_yaw-before_yaw)
        self.require(sign*delta >= -HEADING_READBACK_RAD and abs(delta) <= MAX_TURN_STEP_RAD+HEADING_READBACK_RAD and
            float(np.linalg.norm(np.asarray(actor.base_pos)-base)) <= BASE_READBACK_M,
            'Actual original face command reversed arc, exceeded step bound or moved the storage base')
        self.require(np.allclose(np.asarray(actor.arm_joint_pos), arm, atol=1e-6, rtol=0.) and
            np.array_equal(np.asarray(job['attachment'].K), keep),
            'Actual original face update changed arm joints or the measured attachment')
        job['bar_lane_turn_unwrapped'] = current+delta
        self.event('bar_lane_actual_held_turn', tick_native=self._clock(), before_yaw=before_yaw,
            actual_after_yaw=after_yaw, actual_unwrapped_yaw=current+delta,
            command_unwrapped_yaw=command, selected_arc=plan['selected_arc'],
            source_target_direction=sign, analytic_actual_corner_interval=envelope,
            actual_arm_joints_before=arm.tolist(), actual_arm_joints_after=[float(v) for v in actor.arm_joint_pos],
            original_attachment_unchanged=True,
            active_turn_native_seconds=job['bar_lane_turn_active_seconds'],
            waiting_native_time_also_counted_in_global_task_clock=True)
        self.held_update(0, 'barbell', job)
        self.require(np.allclose(np.asarray(actor.arm_joint_pos), arm, atol=1e-6, rtol=0.) and
            np.array_equal(np.asarray(job['attachment'].K), keep),
            'Held-bar update changed the fixed arm or measured attachment after turning')
        if remaining <= FACE_TOLERANCE_RAD and faced:
            job['bar_lane_fixed_yaw'] = float(actor.base_rot)
            self._lane_begin_leg(job, 'bar_lane_to_end', plan['declared_final_endpoint'])

    def advance_robot(self):
        job = self.robot_job
        if job is None or job.get('key') != 'barbell':
            return super().advance_robot()
        phase = job.get('phase')
        if phase == 'carry' and 'bar_lane_plan' in job:
            job['phase'] = phase = 'bar_lane_entry'
        if phase == 'bar_lane_turn':
            return self._lane_turn(job)
        if phase not in ('bar_lane_entry', 'bar_lane_to_turn', 'bar_lane_to_end'):
            return super().advance_robot()
        self._lane_same_grasp(job)
        if job['route'] is None:
            try:
                job['route'] = self._lane_native_leg(job, job['bar_lane_leg_target'], phase)
            except CurrentRouteBlocked:
                self._lane_wait(job, 'Current partner blocks the same fixed storage-lane leg; no replan')
                return
        if not self._lane_translate(job):
            return
        plan = job['bar_lane_plan']
        if phase == 'bar_lane_entry':
            self._lane_begin_leg(job, 'bar_lane_to_turn', plan['declared_storage_turnpoint'])
        elif phase == 'bar_lane_to_turn':
            job.update(phase='bar_lane_turn', route=None,
                bar_lane_turn_unwrapped=plan['source_yaw_unwrapped'], bar_lane_turn_active_seconds=0.)
        else:
            self._lane_finish_endpoint(job)


class ExerciseSessionRuntimeV6(_HeldBarLane, ExerciseSessionRuntimeV5):
    pass


class ExerciseSessionQwenV6(_HeldBarLane, ExerciseSessionQwenV5):
    pass
