"""Explicit terminal heading/short approach for the unchanged full bar.

The preceding V4 controller inferred endpoint heading from an arbitrary last
navmesh leg. This version walks to one declared pre-approach, turns the actual
held payload there, then walks the fixed final ten centimetres. Every actual
turn/translation retains the attachment and original sampled full-bar sweep.
"""
import math

from .exercise_motion import transform_points
from .exercise_reference_v2 import ExerciseReferenceV2, measured_attachment_inverse
from .exercise_session_bar_transport_v4 import (
    ExerciseSessionRuntimeV4, ExerciseSessionQwenV4, lift_plan,
    ENDPOINT_XZ_TOLERANCE_M,
)
from .exercise_session_qwen_v3 import ExerciseSessionRuntimeV3
from .exercise_session_runtime_v2 import CurrentRouteBlocked
from .family_navigation import path_clear

PROFILE = 'FULL_BAR_EXPLICIT_TERMINAL_APPROACH_V5'
FINAL_APPROACH_M = .10


def terminal_plan(current_base, current_body, current_yaw, end_base, goal_body):
    """Solve the yaw of the measured rigid held frame; never repair its radius."""
    rows = [[float(v) for v in row] for row in (current_base, current_body, end_base, goal_body)]
    yaw = float(current_yaw)
    if any(len(r) != 3 for r in rows) or not all(math.isfinite(v) for r in rows for v in r) or not math.isfinite(yaw):
        raise ValueError('Finite measured held frame and declared destination required')
    base, body, end, goal = rows
    dx, dz = body[0]-base[0], body[2]-base[2]
    c, s = math.cos(yaw), math.sin(yaw)
    local_x, local_z = c*dx-s*dz, s*dx+c*dz
    gx, gz = goal[0]-end[0], goal[2]-end[2]
    radius, goal_radius = math.hypot(local_x, local_z), math.hypot(gx, gz)
    if radius < .003 or goal_radius < .003:
        raise ValueError('Nonzero actual held radius and declared manipulation direction required')
    target_yaw = math.atan2(local_z, local_x)-math.atan2(gz, gx)
    target_yaw = (target_yaw+math.pi)%(2*math.pi)-math.pi
    forward = [math.cos(target_yaw), 0., -math.sin(target_yaw)]
    pre = [end[i]-FINAL_APPROACH_M*forward[i] for i in range(3)]
    error = abs(radius-goal_radius)
    return dict(actual_current_base=base, actual_current_body_translation=body,
        actual_current_yaw=yaw, measured_body_offset_base_heading_xz=[local_x, local_z],
        declared_end_base=end, declared_goal_body=goal, target_yaw=target_yaw,
        declared_preapproach=pre, final_approach_m=FINAL_APPROACH_M,
        actual_held_radius_m=radius, required_radius_m=goal_radius,
        endpoint_radius_error_m=error, original_target_tolerance_m=ENDPOINT_XZ_TOLERANCE_M,
        accepted=error <= ENDPOINT_XZ_TOLERANCE_M,
        scope='Deterministic terminal kinematics only; actual FK/navmesh/sweep still required')


class _BarWorkspace:
    def route(self, uid, target):
        job = self.robot_job
        if uid != 0 or job is None or job.get('key') != 'barbell' or job.get('phase') not in ('lift_carry', 'await_carry_route', 'carry'):
            return super().route(uid, target)
        w = self.w
        plan = terminal_plan(w.actor(0).base_pos, w.items['barbell'].translation,
            w.actor(0).base_rot, target, self._destination_body(job).translation)
        plan.update(tick=w.tick, native_seconds=self._clock(), action=job['action'],
            source=job['source'], target=job['target'], profile=PROFILE)
        self._write_row('bar_terminal_plans.jsonl', plan)
        self.require(plan['accepted'], 'Declared bar endpoint radius does not match actual held frame; no repair/search')
        # This skips only V4's arbitrary-last-leg-heading prediction, retaining
        # the exact current native route, fixture and partner capsule gates.
        points = ExerciseSessionRuntimeV3.route(self, uid, plan['declared_preapproach'])
        job['bar_terminal_plan'] = plan
        return points

    def _advance_bar_lift(self, job):
        w, np = self.w, self.w.np
        if 'payload_lift_plan' not in job:
            corners = self._bar_local_corners()
            source_bottom = float(transform_points(w.matrix_rows(job['lift_body']), corners)[:, 1].min())
            destination_bottom = float(transform_points(w.matrix_rows(self._destination_body(job)), corners)[:, 1].min())
            job['payload_lift_plan'] = lift_plan(source_bottom, destination_bottom)
            self.event('bar_payload_lift_plan', **job['payload_lift_plan'], action=job['action'],
                source=job['source'], target=job['target'], actual_grasp_already_acknowledged=True,
                object_position_setter=False, profile=PROFILE)
        plan = job['payload_lift_plan']
        alpha = min(1., max(0., (self._clock()-job['lift_started'])/plan['lift_duration_seconds']))
        ease = alpha*alpha*(3.-2.*alpha)
        body = w.mn.Matrix4(job['lift_body'])
        body.translation += w.mn.Vector3(0., plan['lift_delta_y']*ease, 0.)
        ee = body@w.native_matrix(measured_attachment_inverse(job['attachment'].K))
        arm = self.robot_arm_target(np.asarray(ee.translation), np.asarray(ee.rotation()))
        self.set_robot_arm(arm['end'])
        self.held_update(0, 'barbell', job)
        self.event('native_robot_held_lift', object_id='barbell', fraction=alpha,
            declared_clearance_m=plan['declared_clearance_m'], actual_object=w.object_packet('barbell'),
            endpoint_lift_plan=plan, profile=PROFILE)
        if alpha < 1.:
            return
        try:
            route = self.route(0, w.layout['robot_approaches'][job['target']])
        except CurrentRouteBlocked:
            job.update(phase='await_carry_route', route=None)
            self._wait('robot', 'Current other actor blocks the newly lifted item route')
            return
        job.update(phase='carry', route=route)

    def _begin_terminal_approach(self, job):
        w, np = self.w, self.w.np
        plan = job['bar_terminal_plan']
        start = np.asarray(w.actor(0).base_pos, dtype=float).copy()
        start[1] += w.robot_navmesh_floor_delta
        target = np.asarray(plan['declared_end_base'], dtype=float)
        snapped = np.asarray(w.sim.pathfinder.snap_point(w.mn.Vector3(target)), dtype=float)
        self.require(np.isfinite(snapped).all() and float(np.linalg.norm(snapped-target)) <= .08,
            'Declared bar final approach is not on actual native navmesh')
        self.require(float(np.linalg.norm((snapped-target)[[0, 2]])) <= .003,
            'Native final bar target changes the declared horizontal manipulation position')
        leg = self._native_leg(start, snapped)
        # No bend/detour may substitute for this explicit last straight leg.
        delta = snapped-start
        length = float(np.linalg.norm(delta))
        self.require(leg is not None and length > 1e-8, 'Native final bar approach has no exact short leg')
        direction = delta/length
        deviations = [float(np.linalg.norm((p-start)-direction*float(np.dot(p-start, direction)))) for p in leg]
        total = sum(float(np.linalg.norm(b-a)) for a, b in zip(leg, leg[1:]))
        self.require(max(deviations) <= .003 and total <= length+.003 and length <= FINAL_APPROACH_M+.08,
            'Native final bar approach bends or exceeds the declared short segment; no alternate route')
        self._write_row('bar_terminal_native_legs.jsonl', dict(tick=w.tick, start=start.tolist(),
            declared_target=target.tolist(), actual_snapped_target=snapped.tolist(),
            actual_native_points=[p.tolist() for p in leg], total_native_length_m=total,
            max_line_deviation_m=max(deviations), target_not_replaced=True))
        job.update(phase='bar_terminal_approach', route=[snapped.copy()])

    def advance_robot(self):
        job = self.robot_job
        if job is None or job.get('key') != 'barbell':
            return super().advance_robot()
        w, np = self.w, self.w.np
        manager = w.grasp(0)
        phase = job.get('phase')
        if phase in ('lift_carry', 'await_carry_route', 'carry', 'bar_terminal_face', 'bar_terminal_approach'):
            self.require(manager.is_grasped and int(manager.snap_idx) == int(w.items['barbell'].object_id),
                'Explicit terminal transport lost exact native bar grasp')
        if phase == 'lift_carry':
            return self._advance_bar_lift(job)
        if phase == 'await_carry_route':
            try:
                route = self.route(0, w.layout['robot_approaches'][job['target']])
            except CurrentRouteBlocked:
                self.held_update(0, 'barbell', job)
                self._wait('robot', 'Current other actor blocks the held-item route')
                return
            job.update(phase='carry', route=route)
            return
        if phase == 'carry':
            arrived = self.move(0, job['route'])
            self.held_update(0, 'barbell', job)
            if arrived:
                job['phase'] = 'bar_terminal_face'
                job['terminal_turn_started'] = self._clock()
            return
        if phase == 'bar_terminal_face':
            plan = job['bar_terminal_plan']
            self.require(self._clock()-job['terminal_turn_started'] <= 4.,
                'Actual held-bar terminal turn did not converge within four native seconds')
            pre_error = float(np.linalg.norm((np.asarray(w.actor(0).base_pos)-np.asarray(plan['declared_preapproach']))[[0, 2]]))
            self.require(pre_error <= .003, 'Actual bar pre-approach misses declared horizontal turn position')
            target = np.asarray(w.actor(0).base_pos, dtype=float)+np.asarray([
                math.cos(plan['target_yaw']), 0., -math.sin(plan['target_yaw'])])
            before = np.asarray(w.actor(0).base_pos, dtype=float).copy()
            faced = ExerciseReferenceV2.robot_face(self, target)
            self.held_update(0, 'barbell', job)
            self.require(float(np.linalg.norm(np.asarray(w.actor(0).base_pos)-before)) <= 2e-5,
                'Actual bar terminal turn changed the declared pre-approach base')
            self.event('bar_terminal_held_turn', target_yaw=plan['target_yaw'],
                actual_yaw=float(w.actor(0).base_rot), actual_same_ID_grasp=True,
                original_full_bar_sweep_executed=True, completed=faced)
            if faced:
                self._begin_terminal_approach(job)
            return
        if phase == 'bar_terminal_approach':
            start = np.asarray(w.actor(0).base_pos, dtype=float).copy()
            start[1] += w.robot_navmesh_floor_delta
            delta = np.asarray(job['route'][0])-start
            length = float(np.linalg.norm(delta))
            end = start+delta/length*min(length, w.dt) if length > 1e-9 else start
            if not path_clear([start, end], self._route_obstacles(0), radius=.30):
                self.held_update(0, 'barbell', job)
                self._wait('robot', 'Current body/fixture blocks the fixed final bar approach; no alternate route')
                return
            arrived = ExerciseReferenceV2.move(self, 0, job['route'])
            self.held_update(0, 'barbell', job)
            if arrived:
                actual, goal = np.asarray(w.items['barbell'].translation), np.asarray(self._destination_body(job).translation)
                error = float(np.linalg.norm((actual-goal)[[0, 2]]))
                self.event('bar_terminal_actual_endpoint', actual_body=actual.tolist(), declared_goal=goal.tolist(),
                    endpoint_xz_error_m=error, original_target_tolerance_m=ENDPOINT_XZ_TOLERANCE_M)
                self.require(error <= ENDPOINT_XZ_TOLERANCE_M, 'Actual bar terminal endpoint misses declared placement; no body repair')
                job['phase'] = 'align_release'
            return
        return super().advance_robot()


class ExerciseSessionRuntimeV5(_BarWorkspace, ExerciseSessionRuntimeV4):
    pass


class ExerciseSessionQwenV5(_BarWorkspace, ExerciseSessionQwenV4):
    pass
