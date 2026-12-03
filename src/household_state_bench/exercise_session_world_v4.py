"""One declared rigid translation of the retained deadlift source workspace."""
import math

from .exercise_motion import transform_points
from .exercise_session_world_v3 import ExerciseSessionWorldV3


def translated_source_frame(rows, delta):
    matrix = [[float(v) for v in row] for row in rows]
    offset = [float(v) for v in delta]
    if len(matrix) != 4 or any(len(row) != 4 for row in matrix) or len(offset) != 3 or not all(
            math.isfinite(v) for row in matrix for v in row) or not all(math.isfinite(v) for v in offset):
        raise ValueError('Finite explicit source frame and three-axis authoring translation required')
    if matrix[3] != [0., 0., 0., 1.]:
        raise ValueError('Source world frame must remain homogeneous')
    for i in range(3):
        matrix[i][3] += offset[i]
    return matrix


def declared_stage_start_contact(native_id, distance, start, end, stage_id, floor_y, hit_point, hit_normal):
    """Only the exact stage at a declared floor endpoint, never another rug."""
    return (math.isfinite(float(distance)) and 0. <= float(distance) <= .003 and
        all(math.isfinite(float(v)) for value in (start, end, hit_point, hit_normal) for v in value) and
        int(native_id) == int(stage_id) and
        abs(float(start[1])-float(floor_y)) <= .003 and float(end[1]) >= float(start[1])-.000001 and
        abs(float(hit_point[1])-float(floor_y)) <= .003 and float(hit_normal[1]) > .8)


def validated_hits(hits):
    """Reject invalid raw API values before nearest/support/range selection."""
    rows = list(hits)
    for hit in rows:
        distance = float(hit.ray_distance)
        point, normal = list(hit.point), list(hit.normal)
        int(hit.object_id)
        if distance < 0 or not math.isfinite(distance) or len(point) != 3 or len(normal) != 3 or not all(
                math.isfinite(float(v)) for v in point+normal):
            raise ValueError('Native declared-workspace ray returned invalid raw hit geometry')
    return sorted(rows, key=lambda hit:float(hit.ray_distance))


class ExerciseSessionWorldV4(ExerciseSessionWorldV3):
    def _bind_session_layout(self, candidate):
        super()._bind_session_layout(candidate)
        delta = candidate['deadlift_workspace_translation']['source_rigid_translation_xyz_m']
        previous = self.layout['scene_transform_rows']
        self.layout['scene_transform_rows'] = translated_source_frame(previous, delta)
        self.layout['deadlift_source_authoring_translation'] = dict(
            previous_source_world_frame=previous, translation_xyz_m=list(delta),
            unchanged_source_motion=True, setup_before_first_native_control_tick=True)
        region = candidate['use_regions']['deadlift']
        self.layout['lift_region_xz'] = dict(min=list(region['min_xz']), max=list(region['max_xz']))

    def validate_session_setup(self):
        setup = super().validate_session_setup()
        before = float(self.sim.get_world_time())
        tick = self.tick
        np = self.np
        obj = self.items['barbell']
        box = obj.root_scene_node.cumulative_bb
        root_corners = np.asarray([[x, y, z] for x in (box.min.x, box.max.x)
            for y in (box.min.y, box.max.y) for z in (box.min.z, box.max.z)], dtype=float)
        body_corners = transform_points(self.frames['barbell']['body_from_root_rows'], root_corners)
        pose = self.layout['destinations']['deadlift_station']['barbell']
        q = pose['rotation_xyzw']
        rotation = self.mn.Quaternion(self.mn.Vector3(q[:3]), q[3])
        goal = self.mn.Matrix4.from_(rotation.to_matrix(), self.mn.Vector3(pose['position']))
        corners = transform_points(self.matrix_rows(goal), body_corners)
        low, high = corners.min(0), corners.max(0)
        floor = self.support_plane_heights['deadlift_station']
        floor_rows, edge_rows = [], []
        # This is a static authored-workspace prerequisite, like the retained
        # setup stance rays. Initial owned actors can leave this area before
        # supply. Their actual later clearance remains mandatory in routes and
        # every full-bar sweep; this exclusion is not a transport exception.
        ignored = {int(obj.object_id)}
        ignored_actors = []
        for uid in (0, 1):
            actor = self.actor(uid).sim_obj
            ids = {int(actor.object_id)}|{int(v) for v in getattr(actor, 'link_object_ids', {})}
            ignored.update(ids)
            ignored_actors.append(dict(actor_uid=uid, actual_native_ids=sorted(ids)))
        # Fixed 3x5 grid across the entire full-bar AABB footprint. This checks
        # the declared stage support, not only the human stance or bar centre.
        for x in np.linspace(low[0], high[0], 3):
            for z in np.linspace(low[2], high[2], 5):
                origin = [float(x), float(low[1]+.5), float(z)]
                hits = validated_hits(self.sim.cast_ray(self.hs.geo.Ray(self.mn.Vector3(origin), self.mn.Vector3(0, -1, 0))).hits)
                hit = next((h for h in hits if int(h.object_id) not in ignored), None)
                accepted = bool(hit is not None and int(hit.object_id) == int(self.stage_id) and
                    abs(float(hit.point[1])-floor) <= .015 and float(hit.normal[1]) > .8)
                floor_rows.append(dict(origin=origin, actual_id=None if hit is None else int(hit.object_id),
                    actual_hit=None if hit is None else list(hit.point),
                    actual_normal=None if hit is None else list(hit.normal), expected_stage_id=int(self.stage_id),
                    expected_floor_y=floor, accepted=accepted,
                    raw_hits=[dict(native_id=int(h.object_id),distance=float(h.ray_distance),
                        point=list(h.point),normal=list(h.normal)) for h in hits]))
        # Fixed twelve box edges, with no object pose writes, steps, search or
        # modified obstacle IDs. A zero-distance stage start is contact with
        # this exact declared floor; ID92/other surfaces never receive it.
        for i, left in enumerate(corners):
            for j in range(i+1, len(corners)):
                if bin(i ^ j).count('1') != 1:
                    continue
                right = corners[j]; delta = right-left; length = float(np.linalg.norm(delta))
                self.require_geometry(length > 1e-8, 'Full bar declared envelope has degenerate edge')
                hits = validated_hits(self.sim.cast_ray(self.hs.geo.Ray(self.mn.Vector3(left), self.mn.Vector3(delta/length))).hits)
                relevant = [h for h in hits if int(h.object_id) not in ignored and float(h.ray_distance) <= length+.002]
                blocking = [h for h in relevant if not declared_stage_start_contact(
                    h.object_id, h.ray_distance, left, right, self.stage_id, floor, h.point, h.normal)]
                edge_rows.append(dict(corner_indices=[i,j], start=left.tolist(), end=right.tolist(),
                    raw_hits=[dict(native_id=int(h.object_id), distance=float(h.ray_distance), point=list(h.point), normal=list(h.normal)) for h in hits],
                    hits=[dict(native_id=int(h.object_id), distance=float(h.ray_distance), point=list(h.point), normal=list(h.normal)) for h in relevant],
                    blocking_ids=[int(h.object_id) for h in blocking], accepted=not blocking))
        unchanged = self.tick == tick and abs(float(self.sim.get_world_time())-before) <= 1e-8
        accepted = unchanged and all(r['accepted'] for r in floor_rows+edge_rows)
        self.write('session_declared_full_bar_workspace_gate.json', dict(
            status='DECLARED_FULL_BAR_WORKSPACE_PREREQUISITE_PASS' if accepted else 'FAIL',
            tick=tick, native_seconds=before, actual_source_root_corners=root_corners.tolist(),
            actual_source_body_corners=body_corners.tolist(), declared_goal_body=self.matrix_rows(goal),
            declared_world_corners=corners.tolist(), declared_world_aabb=[low.tolist(),high.tolist()],
            footprint_stage_rays=floor_rows, fixed_envelope_edge_rays=edge_rows,
            static_prerequisite_excluded_self_native_id=int(obj.object_id),
            static_prerequisite_excluded_current_owned_actors=ignored_actors,
            actual_transport_actor_and_collider_guards_unchanged=True,
            same_native_clock=unchanged, object_pose_changed=False, object_removed=False,
            scope='Fixed declared target static sampled support/envelope prerequisite only; not current actor clearance, actual transport, continuous collider or whole-motion proof'))
        self.require_geometry(accepted, 'Declared full2.2m bar work footprint/envelope lacks stage clearance; no pose/height/obstacle fallback')
        setup['declared_full_bar_footprint_rays'] = len(floor_rows)
        setup['declared_full_bar_envelope_edges'] = len(edge_rows)
        return setup

    @staticmethod
    def require_geometry(value, message):
        if not value:
            raise RuntimeError(message)
