"""Endpoint-derived bar transport on unchanged native arm/attachment/sweep gates.

The former east-side deadlift approach carried the2.2m bar beyond its placement
point into a native cabinet. The new west approach is declared in layout V6;
the measured held frame must also predict a valid payload endpoint before use.
The same.30m clearance applies above the higher of source and destination.
There is no height search, ignored collider, shortened bar or position setter.
"""
import math

from .exercise_motion import transform_points
from .exercise_reference_v2 import measured_attachment_inverse
from .exercise_session_qwen_v3 import ExerciseSessionRuntimeV3, ExerciseSessionQwenV3
from .exercise_session_runtime_v2 import CurrentRouteBlocked

PROFILE = 'BAR_PAYLOAD_ENDPOINT_TRANSPORT_V4'
CLEARANCE_M = .30
ENDPOINT_XZ_TOLERANCE_M = .08


def lift_plan(source_bottom, destination_bottom):
    values = [float(source_bottom), float(destination_bottom)]
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Measured current and declared destination payload bottoms required')
    carry_bottom = max(values)+CLEARANCE_M
    return dict(source_bottom_y=values[0], destination_bottom_y=values[1],
        declared_clearance_m=CLEARANCE_M, carry_bottom_y=carry_bottom,
        lift_delta_y=carry_bottom-values[0], lift_duration_seconds=.8,
        endpoint_derived_no_height_search=True, actual_native_FK_and_sweep_still_required=True)


def payload_endpoint(current_base, current_body, current_yaw, last_leg_start, end_base, goal_body):
    """Read current rigid offset and predict last-leg carry XZ, without command.

    Native ``base_rot`` uses forward (cos(yaw),0,-sin(yaw)). The held arm and
    attachment stay unchanged while walking. Actual interval readbacks and the
    original complete bar sweep remain authoritative after this planning gate.
    """
    rows = [[float(v) for v in value] for value in
        (current_base, current_body, last_leg_start, end_base, goal_body)]
    yaw = float(current_yaw)
    if any(len(r) != 3 for r in rows) or not all(math.isfinite(v) for r in rows for v in r) or not math.isfinite(yaw):
        raise ValueError('Finite actual base/body, last native leg and declared goal required')
    base, body, start, end, goal = rows
    dx, dz = body[0]-base[0], body[2]-base[2]
    c, s = math.cos(yaw), math.sin(yaw)
    local_x, local_z = c*dx-s*dz, s*dx+c*dz
    leg_x, leg_z = end[0]-start[0], end[2]-start[2]
    final_yaw = math.atan2(-leg_z, leg_x) if math.hypot(leg_x, leg_z) > .003 else yaw
    c, s = math.cos(final_yaw), math.sin(final_yaw)
    predicted = [end[0]+c*local_x+s*local_z, end[2]-s*local_x+c*local_z]
    error = math.hypot(predicted[0]-goal[0], predicted[1]-goal[2])
    return dict(actual_current_base=base, actual_current_body_translation=body,
        actual_current_yaw=yaw, measured_body_offset_base_heading_xz=[local_x, local_z],
        last_leg_start=start, declared_end_base=end, planned_last_leg_yaw=final_yaw,
        predicted_carry_body_xz=predicted, declared_goal_body_xz=[goal[0], goal[2]],
        endpoint_xz_error_m=error, original_target_membership_tolerance_m=ENDPOINT_XZ_TOLERANCE_M,
        accepted=error <= ENDPOINT_XZ_TOLERANCE_M,
        scope='Held-frame endpoint planning only; no collision or native path execution proof')


class _BarPayloadTransport:
    def _bar_local_corners(self):
        w, np = self.w, self.w.np
        box = w.items['barbell'].root_scene_node.cumulative_bb
        corners = np.asarray([[x, y, z] for x in (box.min.x, box.max.x)
            for y in (box.min.y, box.max.y) for z in (box.min.z, box.max.z)], dtype=float)
        return transform_points(w.frames['barbell']['body_from_root_rows'], corners)

    def route(self, uid, target):
        points = super().route(uid, target)
        job = self.robot_job
        if uid == 0 and job is not None and job.get('key') == 'barbell' and job.get('phase') in ('lift_carry', 'await_carry_route', 'carry'):
            w = self.w
            start = [float(v) for v in w.actor(0).base_pos]
            last_start = points[-2] if len(points) > 1 else start
            row = payload_endpoint(start, w.items['barbell'].translation, float(w.actor(0).base_rot),
                last_start, points[-1], self._destination_body(job).translation)
            row.update(tick=w.tick, native_seconds=self._clock(), action=job['action'],
                source=job['source'], target=job['target'], profile=PROFILE)
            self._write_row('bar_payload_endpoint_plans.jsonl', row)
            self.require(row['accepted'], 'Declared robot approach would carry the full bar beyond its target; no alternate pose/route fallback')
        return points

    def advance_robot(self):
        job = self.robot_job
        if job is None or job.get('key') != 'barbell' or job.get('phase') != 'lift_carry':
            return super().advance_robot()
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
        self.held_update(0, 'barbell', job)  # original measured attachment + full2.2m sweep
        self.event('native_robot_held_lift', object_id='barbell', fraction=alpha,
            declared_clearance_m=CLEARANCE_M, actual_object=w.object_packet('barbell'),
            endpoint_lift_plan=plan, profile=PROFILE)
        if alpha < 1.:
            return
        try:
            points = self.route(0, w.layout['robot_approaches'][job['target']])
        except CurrentRouteBlocked:
            job.update(phase='await_carry_route', route=None)
            self.event('robot_held_route_pending', object_id='barbell', target=job['target'],
                physical_body_retained=True, alternate_target=False, native_action_issued=False)
            self._wait('robot', 'Current other actor blocks the newly lifted item route')
            return
        job.update(phase='carry', route=points)
        return super().advance_robot()


class ExerciseSessionRuntimeV4(_BarPayloadTransport, ExerciseSessionRuntimeV3):
    pass


class ExerciseSessionQwenV4(_BarPayloadTransport, ExerciseSessionQwenV3):
    pass
