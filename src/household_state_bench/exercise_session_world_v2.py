"""New session setup on the retained native SDK/rig/floor scaffold.

All new object/fixture placement occurs before tick zero. Historical scene
initialisation records remain as scaffold provenance, not new-session evidence.
The new current scene and source/asset declarations are saved separately.
"""
import copy
import hashlib
import json
import math
from pathlib import Path

from .exercise_all_heading_runtime_v9 import ExerciseAllHeadingWorldV9


def bottom_centre_source_translation(bounds, rotation, desired_bottom):
    """Translate measured source bounds; never confuse mesh and body origins."""
    import numpy as np
    low, high = np.asarray(bounds, dtype=float)
    r, desired = np.asarray(rotation, dtype=float), np.asarray(desired_bottom, dtype=float)
    if low.shape != (3,) or high.shape != (3,) or r.shape != (3, 3) or desired.shape != (3,):
        raise ValueError('Explicit source bounds, rotation and desired bottom centre required')
    if not np.isfinite(np.r_[low, high, r.reshape(-1), desired]).all() or not np.all(high > low):
        raise ValueError('Finite nondegenerate source bounds required')
    if np.max(np.abs(r.T@r-np.eye(3))) > 1e-6 or abs(float(np.linalg.det(r))-1.) > 1e-6:
        raise ValueError('Proper commanded source rotation required')
    corners = np.asarray([[x, y, z] for x in (low[0], high[0])
        for y in (low[1], high[1]) for z in (low[2], high[2])]) @ r.T
    lo, hi = corners.min(0), corners.max(0)
    anchor = np.asarray([(lo[0]+hi[0])/2, lo[1], (lo[2]+hi[2])/2])
    return (desired-anchor).tolist()


class ExerciseSessionWorldV2(ExerciseAllHeadingWorldV9):
    def __init__(self, repo, runtime_path, candidate_path, out, seed):
        candidate = json.loads(Path(candidate_path).read_text(encoding='utf-8'))
        if candidate['scenario_id'] != 'home_exercise_v2' or candidate['scene_id'] != '102817140':
            raise ValueError('Explicit new four-exercise candidate required')
        super().__init__(repo, runtime_path,
            Path(repo)/'benchmark/scenarios/home_exercise_v1/layout_v20.json', out, seed)
        assert self.tick == 0 and self.hands_empty()
        self.session_candidate = copy.deepcopy(candidate)
        self.scaffold_layout = copy.deepcopy(self.layout)
        self.session_assets = json.loads((self.repo/candidate['asset_manifest']).read_text(encoding='utf-8'))
        rows = {r['id']: r for r in self.session_assets['assets']}
        assert set(rows) == {'barbell', 'dumbbell', 'kettlebell', 'yoga_mat', 'hand_towel', 'water_bottle',
            'barbell_rack', 'equipment_rack', 'refreshment_table', 'used_towel_basket', 'ready_equipment_pad'}
        old_block = self.items.pop('yoga_block')
        self.rom.remove_object_by_id(int(old_block.object_id))
        for d in (self.rows, self.frames, self.template_metadata, self.frame_diagnostics):
            d.pop('yoga_block', None)
        self.rows.update(rows)
        self.canonical_source_bounds = {}
        for key, row in rows.items():
            if key not in self.items:
                self._load_session_asset(key, row)
            # Obtain numeric bounds in the commanded source frame using the
            # actual imported node hierarchy and measured mesh/body mapping.
            source_identity = dict(position=[0., 0., 0.], rotation_xyzw=[0., 0., 0., 1.])
            body = self.source_pose_to_body(key, source_identity)
            q = body['rotation_xyzw']
            self.items[key].rotation = self.mn.Quaternion(self.mn.Vector3(q[:3]), q[3])
            self.items[key].translation = self.mn.Vector3(body['position'])
            lo, hi = self.world_bounds(key)
            self.canonical_source_bounds[key] = [lo.tolist(), hi.tolist()]
        self.fixture_keys = tuple(candidate['fixtures'])
        self.logical_keys = tuple(candidate['objects'])
        self.setup_pose_records = []
        for key, row in candidate['fixtures'].items():
            self._setup_bottom_pose(key, row['pose'])
            self.items[key].motion_type = self.hs.physics.MotionType.STATIC
        for key, row in candidate['objects'].items():
            self._setup_bottom_pose(key, row['initial'])
        self.items['yoga_mat'].motion_type = self.hs.physics.MotionType.STATIC
        self.fixture_objects = {k: self.items[k] for k in self.fixture_keys}
        self._bind_session_layout(candidate)
        for uid, name in ((0, 'robot'), (1, 'human')):
            row = candidate['actor_starts'][name]
            if uid == 1:
                self.command_human_heading(float(row['yaw']), row['position'], 'new_session_initial')
            else:
                a = self.actor(uid)
                a.base_rot = float(row['yaw'])
                pos = list(row['position']); pos[1] -= self.robot_navmesh_floor_delta
                a.base_pos = self.mn.Vector3(pos); a.update()
        self.stand()
        self.write('session_initial_geometry.json', dict(scenario_id='home_exercise_v2',
            tick=self.tick, native_seconds=float(self.sim.get_world_time()),
            setup_before_first_control_step=True, old_yoga_block_removed_before_initial_state=True,
            canonical_source_bounds=self.canonical_source_bounds, setup_poses=self.setup_pose_records,
            objects={k: self.object_packet(k) for k in self.logical_keys},
            fixtures={k: self.object_packet(k) for k in self.fixture_keys},
            native_ready=False, fixture_collision_and_route_validation='PENDING'))
        self.write('session_runtime_layout.json', self.layout)
        self.write('session_candidate.frozen.json', candidate)
        self.write('session_asset_manifest.frozen.json', self.session_assets)

    def _load_session_asset(self, key, row):
        for field, digest in (('mesh', 'mesh_sha256'), ('object_config', 'config_sha256')):
            assert hashlib.sha256((self.repo/row[field]).read_bytes()).hexdigest() == row[digest], key
        tm = self.sim.get_object_template_manager()
        ids = tm.load_configs(str(self.repo/row['object_config']), True)
        if len(ids) != 1:
            raise RuntimeError('One exact session template required: '+key)
        attr = tm.get_template_by_id(ids[0]); metadata = {}
        for field in ('scale', 'com', 'com_is_set', 'orient_up', 'orient_front', 'margin',
                      'render_asset_handle', 'collision_asset_handle'):
            value = getattr(attr, field, None)
            if value is None or isinstance(value, (str, bool, int, float)):
                metadata[field] = value
            else:
                try:
                    metadata[field] = [float(x) for x in value]
                except TypeError:
                    metadata[field] = str(value)
        self.template_metadata[key] = metadata
        self.items[key] = self.rom.add_object_by_template_id(ids[0])
        self.items[key].motion_type = self.hs.physics.MotionType.KINEMATIC
        self.frames[key] = self.calibrate_mesh_frame(key)

    def body_pose_for_bottom(self, key, pose):
        q = pose['rotation_xyzw']
        if len(q) != 4 or abs(sum(float(x)*float(x) for x in q)-1.) > 1e-6:
            raise ValueError('Explicit unit commanded object quaternion required')
        native_q = self.mn.Quaternion(self.mn.Vector3(q[:3]), q[3])
        rotation = self.np.asarray(native_q.to_matrix())
        source_position = bottom_centre_source_translation(self.canonical_source_bounds[key], rotation,
            pose['position'])
        return self.source_pose_to_body(key, dict(position=source_position, rotation_xyzw=q))

    def _setup_bottom_pose(self, key, pose):
        if self.tick != 0 or not self.hands_empty():
            raise RuntimeError('Setup placement is forbidden after tick zero or while holding')
        body = self.body_pose_for_bottom(key, pose)
        q = body['rotation_xyzw']
        self.items[key].rotation = self.mn.Quaternion(self.mn.Vector3(q[:3]), q[3])
        self.items[key].translation = self.mn.Vector3(body['position'])
        lo, hi = self.world_bounds(key)
        actual = [(float(lo[0])+float(hi[0]))/2, float(lo[1]), (float(lo[2])+float(hi[2]))/2]
        error = float(self.np.max(self.np.abs(self.np.asarray(actual)-pose['position'])))
        row = dict(object_id=key, desired_bottom=pose['position'], actual_bottom=actual,
            max_error_m=error, body_pose=body, source_pose_convention='oriented AABB bottom centre')
        self.setup_pose_records.append(row)
        if error > 2e-5:
            raise RuntimeError('Actual imported mesh bottom placement mismatch: '+key)

    def _bind_session_layout(self, candidate):
        self.layout['robot_approaches'] = {k: v['robot'] for k, v in candidate['zones'].items()
            if v['robot'] is not None}
        self.layout['human_approaches'] = {k: v['human'] for k, v in candidate['zones'].items()}
        self.layout['human_workstations'] = copy.deepcopy(candidate['human_workstations'])
        if 'Yoga' in self.layout['human_workstations']:
            self.layout['human_workstations']['YogaSequence'] = self.layout['human_workstations'].pop('Yoga')
        self.layout['human_lift'] = self.layout['human_workstations']['DeadliftSet']
        self.layout['grip_anchors_mesh'] = {k: v['grip_anchor_mesh_m'] for k, v in candidate['objects'].items()
            if 'grip_anchor_mesh_m' in v}
        self.layout['support_ids'] = {}
        self.support_plane_heights = {}
        rug_ids = self.scaffold_layout['support_ids']['next_station']
        for zone, row in candidate['zones'].items():
            fixture = row['fixture']
            if fixture == 'stage_floor':
                ids, y = [self.stage_id], self.floor_y
            elif fixture == 'static_rug':
                ids, y = list(rug_ids)+[int(self.items['yoga_mat'].object_id)], candidate['rug_top_y_reference']
            else:
                ids = [int(self.items[fixture].object_id)]
                y = candidate['fixtures'][fixture]['support_top_world_y_m']
            self.layout['support_ids'][zone] = ids
            self.support_plane_heights[zone] = float(y)
        self.layout['destinations'] = {}
        for key, row in candidate['objects'].items():
            for name, zone_name in (('home', 'home_zone'), ('unused_home', 'unused_home_zone'),
                                   ('staging', 'staging_zone'), ('final', 'final_zone')):
                if name in row and zone_name in row:
                    self.layout['destinations'].setdefault(row[zone_name], {})[key] = self.body_pose_for_bottom(key, row[name])
        # Old helper uses this map only for its sampled bar support contact
        # exceptions. Native foot floors are measured independently below.
        self.floor_heights.update(self.support_plane_heights)
        self.layout['object_initials'] = {k: dict(position=list(self.items[k].translation),
            rotation_xyzw=list(self.items[k].rotation.vector)+[float(self.items[k].rotation.scalar)])
            for k in self.logical_keys}
        self.work_floor_heights = {k: float(v['position'][1])-.18
            for k, v in self.layout['human_workstations'].items()}

    def current_session_support(self, key, zone):
        return self.supported(key, zone)

    def validate_session_setup(self):
        """Actual current support/ray gates; does not declare collision safety."""
        ignored = set()
        for uid in (0, 1):
            obj = self.actor(uid).sim_obj
            ignored.add(int(obj.object_id))
            ignored.update(int(x) for x in getattr(obj, 'link_object_ids', {}))
        floors = {}
        candidate = self.session_candidate
        allowed_floor = set(self.scaffold_layout['support_ids']['lift_zone'])
        allowed_floor.update(self.scaffold_layout['support_ids']['next_station'])
        allowed_floor.add(int(self.items['yoga_mat'].object_id))
        for work, row in self.layout['human_workstations'].items():
            x, _, z = row['position']
            hits = self.sim.cast_ray(self.hs.geo.Ray(self.mn.Vector3(x, self.floor_y+1., z),
                self.mn.Vector3(0, -1, 0))).hits
            hit = next((h for h in hits if int(h.object_id) not in ignored), None)
            ok = hit is not None and int(hit.object_id) in allowed_floor
            measured_y = None if hit is None else float(hit.point[1])
            predicted_y = float(row['position'][1])-.18
            ok = bool(ok and abs(measured_y-predicted_y) <= .015)
            floors[work] = dict(native_id=None if hit is None else int(hit.object_id),
                actual_floor_y=measured_y, declared_floor_y=predicted_y, accepted=ok,
                scope='One declared stance-point ray; not all foot contact or reach proof')
            self.write('session_work_floor_gate.json', dict(status='PARTIAL', floors=floors))
            if not ok:
                raise RuntimeError('New work stance lacks expected measured support: '+work)
            self.work_floor_heights[work] = measured_y
        basket = candidate['fixtures']['used_towel_basket']
        centre = basket['pose']['position']; bottom = basket['support_top_world_y_m']
        basket_rows = []
        for dx, dz in ((0., 0.), (-.12, -.12), (-.12, .12), (.12, -.12), (.12, .12)):
            origin = self.mn.Vector3(centre[0]+dx, basket['rim_top_world_y_m']+.15, centre[2]+dz)
            hits = self.sim.cast_ray(self.hs.geo.Ray(origin, self.mn.Vector3(0, -1, 0))).hits
            hit = next((h for h in hits if int(h.object_id) not in ignored), None)
            accepted = bool(hit is not None and int(hit.object_id) == int(self.items['used_towel_basket'].object_id)
                and abs(float(hit.point[1])-bottom) <= .005)
            basket_rows.append(dict(origin=list(origin), actual_id=None if hit is None else int(hit.object_id),
                actual_hit=None if hit is None else list(hit.point), expected_bottom_y=bottom, accepted=accepted))
        self.write('session_basket_open_collision_gate.json', dict(rays=basket_rows,
            status='PASS' if all(x['accepted'] for x in basket_rows) else 'FAIL',
            scope='Five current native rays reach basket interior bottom, not convex rim closure'))
        if not all(x['accepted'] for x in basket_rows):
            raise RuntimeError('Native basket collision closes its declared opening or lacks bottom')
        supports = {}
        for key, row in candidate['objects'].items():
            supports[key] = self.supported(key, row['initial_zone'])
        self.write('session_initial_support_gate.json', supports)
        if not all(x['verified'] for x in supports.values()):
            raise RuntimeError('New session initial released object lacks actual declared support')
        return dict(status='SESSION_POINT_SUPPORT_AND_OPEN_BASKET_PASS',
            work_floor_points=len(floors), basket_bottom_rays=len(basket_rows),
            initial_objects=len(supports), collision_and_all_transport_reach_validated=False)
