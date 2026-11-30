"""NEW travel-packing pilot; imports native dependencies only on construction.

Transport is scripted kinematic navmesh movement with native grasp ownership and
explicit position placement. Packing is a timed/static-pose abstraction followed
by same-ID visual hiding and logical bag membership, never cloth/inside physics.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ITEMS = ('reading_book', 'crayons', 'handheld_game')
LABELS = {'backpack': 'Backpack', 'reading_book': 'Reading book',
          'crayons': 'Crayon box', 'handheld_game': 'Nintendo 3DS XL'}
TOOLS = ['Supply[reading_book]', 'Supply[crayons]', 'Supply[handheld_game]', 'Deliver[backpack]', 'Wait[]']
STATIONS = {'work_table': 'table_32', 'source_a': 'counter_53',
            'source_b': 'counter_19', 'entrance': 'bench_51'}
INPUT_OFFSETS = {'reading_book': (-.57, .25), 'crayons': (-.18, .25), 'handheld_game': (.21, .25)}
BAG_OFFSET = (.50, -.19)
WORK_TABLE_HALF_EXTENTS = (.8114, .4558)


def robot_camera_mount(base_position, yaw):
    """Explicit custom robot-base-mounted forward mast camera, metres/Y-up."""
    forward = (math.cos(yaw), 0.0, -math.sin(yaw))
    eye = [float(base_position[i]) + (.85 if i == 1 else .30 * forward[i]) for i in range(3)]
    target = [eye[0] + forward[0], eye[1] - .15, eye[2] + forward[2]]
    return {'mount': 'custom_robot_base_forward_mast_not_stock_head_sensor',
            'base_position': list(base_position), 'base_yaw': float(yaw),
            'eye_world': eye, 'look_at_world': target,
            'height_above_ground_m': .85, 'forward_offset_m': .30}


def footprint_audit(collision_bounds):
    """Declared table32 edge layout; actual native local collision AABBs supplied."""
    rectangles = {}
    for key, bounds in collision_bounds.items():
        x, z = BAG_OFFSET if key == 'backpack' else INPUT_OFFSETS[key]
        lo, hi = bounds
        rectangles[key] = [x + lo[0], z + lo[2], x + hi[0], z + hi[2]]
    hx, hz = WORK_TABLE_HALF_EXTENTS
    inside = {k: r[0] >= -hx and r[1] >= -hz and r[2] <= hx and r[3] <= hz for k, r in rectangles.items()}
    overlaps = []
    names = list(rectangles)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            a, b = rectangles[first], rectangles[second]
            if min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]):
                overlaps.append([first, second])
    return {'declared_table32_half_extents_xz_m': list(WORK_TABLE_HALF_EXTENTS),
            'native_collision_footprints_relative_to_surface_center': rectangles,
            'inside_declared_surface': inside, 'overlapping_pairs': overlaps,
            'pass': all(inside.values()) and not overlaps,
            'scope': 'Axis-aligned placement precondition, not physics or accessible bag interior'}


def numeric_max_delta(first, second):
    if isinstance(first, dict):
        if set(first) != set(second):
            return float('inf')
        return max([numeric_max_delta(first[k], second[k]) for k in first] or [0])
    if isinstance(first, (list, tuple)):
        if len(first) != len(second):
            return float('inf')
        return max([numeric_max_delta(a, b) for a, b in zip(first, second)] or [0])
    return abs(float(first) - float(second))


def parse_action(action):
    if action not in TOOLS:
        raise ValueError('Action must exactly match one advertised tool')
    if action.startswith('Supply['):
        return 'supply', action[7:-1]
    return ('deliver', 'backpack') if action == 'Deliver[backpack]' else ('wait', None)


def project_world_point(rows_projection, rows_view, point, width, height):
    """Ordinary row-major matrices, homogeneous clip-W division; no guessed FOV."""
    def mul(matrix, vector):
        return [sum(float(matrix[i][j]) * float(vector[j]) for j in range(4)) for i in range(4)]
    clip = mul(rows_projection, mul(rows_view, list(point) + [1.0]))
    if not all(math.isfinite(x) for x in clip) or clip[3] <= 1e-9:
        return {'x': None, 'y': None, 'on_screen': False, 'clip_w': clip[3]}
    ndc = [clip[i] / clip[3] for i in range(3)]
    return {'x': (ndc[0] + 1) * width / 2, 'y': (1 - ndc[1]) * height / 2,
            'on_screen': all(-1 <= x <= 1 for x in ndc), 'clip_w': clip[3], 'ndc': ndc}


class PackingState:
    """Small tested contract; native adapter supplies actual grasp/release gates."""
    def __init__(self, pack_seconds=6.0):
        if not math.isfinite(pack_seconds) or pack_seconds <= 0:
            raise ValueError('Positive finite packing duration required')
        self.pack_seconds = float(pack_seconds)
        self.locations = {key: ('input_table' if key == 'reading_book' else 'source') for key in ITEMS}
        self.held_by = dict.fromkeys(ITEMS)
        self.claims = {}
        self.reserved = set()
        self.members = []
        self.packing = None
        self.pack_elapsed = 0.0
        self.bag_location = 'work_table'
        self.bag_held_by = None
        self.delivered = False
        self.last_carrier = None

    @property
    def robot_goal_complete(self):
        return self.delivered and self.last_carrier == 'robot'

    @property
    def ready(self):
        return (set(self.members) == set(ITEMS) and len(self.members) == 3
                and self.packing is None and not self.reserved and not self.claims)

    @property
    def released(self):
        return [key for key in ITEMS if self.locations[key] == 'input_table']

    def claim_supply(self, actor, key):
        if key not in ITEMS or self.locations[key] != 'source' or key in self.claims:
            raise ValueError('Supply requires an unclaimed source item')
        if len(self.released) + len(self.reserved) >= 3:
            raise ValueError('Input capacity full including reservations')
        if actor == 'human' and self.packing:
            raise ValueError('Human is packing')
        self.claims[key] = actor
        self.reserved.add(key)

    def grasp_item(self, actor, key, actual_grasped):
        if self.claims.get(key) != actor or not actual_grasped:
            raise ValueError('Missing matching native grasp')
        self.locations[key] = 'held_' + actor
        self.held_by[key] = actor

    def release_input(self, actor, key, actual_released, actual_on_table):
        if (self.claims.get(key) != actor or self.held_by[key] != actor
                or not actual_released or not actual_on_table):
            raise ValueError('Missing actual input-surface release/support')
        self.locations[key] = 'input_table'
        self.held_by[key] = None
        self.reserved.remove(key)
        del self.claims[key]

    def start_pack(self, key):
        if self.packing or key not in self.released or self.held_by[key] is not None or key in self.claims:
            raise ValueError('Packing needs one released, unclaimed input')
        self.packing = key
        self.pack_elapsed = 0.0

    def tick_pack(self, dt):
        if dt < 0 or not math.isfinite(dt):
            raise ValueError('Invalid control duration')
        if self.packing:
            self.pack_elapsed += dt
        return bool(self.packing and self.pack_elapsed + 1e-8 >= self.pack_seconds)

    def commit_pack(self, key, actual_unheld_on_table, actual_hidden):
        if (key != self.packing or self.pack_elapsed + 1e-8 < self.pack_seconds
                or not actual_unheld_on_table or not actual_hidden or key in self.members):
            raise ValueError('Packing cannot commit before elapsed native work and actual hide')
        self.members.append(key)
        self.locations[key] = 'packed'
        self.packing = None
        self.pack_elapsed = 0.0

    def claim_bag(self, actor):
        if not self.ready or self.bag_location != 'work_table' or self.bag_held_by is not None:
            raise ValueError('Backpack is not ready/released at the work table')
        self.bag_held_by = actor  # Current reservation, not yet a grasp or location change.

    def grasp_bag(self, actor, actual_grasped):
        if self.bag_held_by != actor or not actual_grasped:
            raise ValueError('Missing matching bag grasp')
        self.bag_location = 'held_' + actor

    def release_bag(self, actor, actual_released, actual_on_entry, both_hands_free):
        if (self.bag_held_by != actor or self.bag_location != 'held_' + actor or not self.ready
                or not actual_released or not actual_on_entry or not both_hands_free):
            raise ValueError('Final delivery needs actual released entry support and both hands free')
        self.bag_location = 'entrance'
        self.bag_held_by = None
        self.delivered = True
        self.last_carrier = actor

    def human_choice(self, allow_final_delivery=False):
        if self.packing:
            return 'packing', self.packing
        inputs = [key for key in self.released if key not in self.claims]
        if inputs:
            return 'pack', inputs[0]
        sources = [key for key in ITEMS if self.locations[key] == 'source' and key not in self.claims]
        if sources and len(self.released) + len(self.reserved) < 3:
            return 'supply', sources[0]
        if allow_final_delivery and self.ready and self.bag_location == 'work_table' and self.bag_held_by is None:
            return 'deliver', 'backpack'  # Capability exists; this pilot waits for Spot's final delivery.
        return 'idle', None


class NativePacking:
    def __init__(self, root, assets, dinner_assets, out, seed, pack_seconds=6.0,
                 wait_seconds=2.0, max_seconds=240.0):
        import numpy as np
        import magnum as mn
        import habitat_sim
        import imageio
        from PIL import Image
        from habitat.sims.habitat_simulator.debug_visualizer import DebugVisualizer
        from partnr_bridge.dinner_native_setup import initialize_dinner, get_all_furnitures
        from partnr_bridge.dinner_visuals import set_human_work_pose, hide_ingredient, _controller
        self.np, self.mn, self.hs, self.Image = np, mn, habitat_sim, Image
        self.set_work_pose, self.hide_item = set_human_work_pose, hide_ingredient
        self.get_human_controller = _controller
        self.root, self.assets, self.out = Path(root).resolve(), Path(assets).resolve(), Path(out).resolve()
        self.dt, self.tick, self.wait_seconds, self.max_seconds = .1, 0, float(wait_seconds), float(max_seconds)
        self.state = PackingState(pack_seconds)
        self.events, self.jobs, self.hidden, self.pose_records = [], {}, [], []
        self.pose, self.pack_start_position, self.writer = None, None, None
        self.frame_count = 0
        self.observation_index = 0
        self.fatal_error = None
        self.env = None
        self.out.mkdir(parents=True, exist_ok=False)
        (self.out / 'observations').mkdir()
        self.validate_assets()
        try:
            self.env, _, self.config, self.episode = initialize_dinner(
                self.root, dinner_assets, self.out / 'bootstrap', int(seed))
            from habitat_llm.agent.env.evaluation.predicate_wrappers import SimBasedPredicates
            self.predicate = SimBasedPredicates
            self.sim = self.env.sim
            self.rom = self.sim.get_rigid_object_manager()
            self.furniture = {f['name']: f for f in get_all_furnitures(self.env)}
            self.stations, self.station_furniture, self.station_recs = {}, {}, {}
            for station, alias in STATIONS.items():
                if alias not in self.furniture:
                    raise RuntimeError('Declared furniture missing: ' + alias)
                furniture = self.furniture[alias]
                recs = self.env.perception.fur_obj_handle_to_recs[furniture['handle']]['on']
                if not recs:
                    raise RuntimeError('No declared on-surface: ' + alias)
                rec = recs[0]  # Fixed first filtered receptacle, no alternative surface search.
                center = rec.get_global_transform(self.sim).transform_point(rec.bounds.center())
                self.stations[station] = np.asarray(center, dtype=float)
                self.station_furniture[station] = furniture
                self.station_recs[station] = rec.unique_name
            self.objects = {}
            for key in ('backpack',) + ITEMS:
                cfg = self.assets / self.asset_rows[key]['object_config']
                ids = self.sim.get_object_template_manager().load_configs(str(cfg))
                if not ids:
                    raise RuntimeError('Native template failed: ' + key)
                obj = self.rom.add_object_by_template_id(ids[0])
                obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
                self.objects[key] = obj
            self.layout_audit = footprint_audit({key: (list(obj.collision_shape_aabb.min),
                                         list(obj.collision_shape_aabb.max)) for key, obj in self.objects.items()})
            self.write('work_layout_audit.json', self.layout_audit)
            if not self.layout_audit['pass']:
                raise RuntimeError('Declared edge layout collision footprints fail; no layout search')
            for obj in self.rom.get_objects_by_handle_substring('Bread_5').values():
                obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
                obj.translation = mn.Vector3(0, -1000, 0)
            self.last_placed = {}
            self.place('backpack', 'work_table')
            self.place('reading_book', 'work_table')
            self.place('crayons', 'source_a')
            self.place('handheld_game', 'source_b')
            initial_support = {key: self.on_station(key, 'work_table' if key in ('backpack', 'reading_book')
                               else 'source_a' if key == 'crayons' else 'source_b') for key in self.objects}
            if not all(initial_support.values()):
                self.write('initial_support_failure.json', initial_support)
                raise RuntimeError('Declared initial surface placement unsupported; no placement retry')
            for uid, station in ((1, 'work_table'), (0, 'source_a')):
                target = self.objects['reading_book'].translation if uid == 1 else self.stations[station]
                point = self.route(uid, target)[-1]
                agent = self.agent(uid)
                agent.base_pos = mn.Vector3(point)
                agent.base_rot = math.atan2(-(target[2] - point[2]), target[0] - point[0])
                agent.update()
                self.event('setup_agent_pose', actor_uid=uid, position=point.tolist())
            self.bird = DebugVisualizer(self.sim, resolution=(768, 1024))
            self.write('setup.json', {'mode': 'new_kinematic_native_packing_pilot', 'seed': int(seed),
                'control_dt_seconds': self.dt, 'pack_seconds': self.state.pack_seconds,
                'initial_preload': ['reading_book'], 'capacity': 3, 'initial_native_support': initial_support,
                'edge_layout_footprint_audit': self.layout_audit,
                'stations': {k: v.tolist() for k, v in self.stations.items()},
                'station_furniture': self.station_furniture, 'station_receptacles': self.station_recs,
                'objects': self.object_audit(), 'asset_manifest_sha256': self.asset_manifest_sha,
                'abstractions': ['kinematic navmesh transport and force-grasp ownership',
                                 'direct native placement, no contact/force dynamics claim',
                                 'timed static human packing pose and same-ID below-world hide',
                                 'logical bag membership, not closed-bag interior physics'],
                'source_sha256': {name: hashlib.sha256((self.root / name).read_bytes()).hexdigest() for name in
                    ['partnr_bridge/travel_packing_native_v1.py', 'tools/run_travel_packing_native_v1.py',
                     'partnr_bridge/dinner_native_setup.py', 'partnr_bridge/dinner_visuals.py']}})
            self.video_factory = imageio.get_writer
        except BaseException:
            if self.env is not None:
                self.env.env.close()
            raise

    def validate_assets(self):
        path = self.assets / 'manifest.json'
        raw = path.read_bytes()
        manifest = json.loads(raw)
        self.asset_manifest_sha = hashlib.sha256(raw).hexdigest()
        self.asset_rows = {row['key']: row for row in manifest['assets']}
        file_rows = {row['path']: row for row in manifest['files']}
        for key in ('backpack',) + ITEMS:
            if key not in self.asset_rows:
                raise ValueError('Missing selected asset: ' + key)
            for field in ('mesh', 'object_config'):
                rel = self.asset_rows[key][field]
                path = (self.assets / rel).resolve()
                if self.assets not in path.parents or not path.is_file():
                    raise ValueError('Out-of-root or absent selected asset')
                if hashlib.sha256(path.read_bytes()).hexdigest() != file_rows[rel]['sha256']:
                    raise ValueError('Selected asset SHA mismatch: ' + rel)

    def write(self, name, data):
        (self.out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')

    def event(self, kind, **data):
        self.events.append({'type': kind, 'control_tick': self.tick,
                            'world_time_seconds': float(self.sim.get_world_time()), **data})

    def agent(self, uid):
        return self.sim.agents_mgr[uid].articulated_agent

    def grasp(self, uid):
        return self.sim.agents_mgr[uid].grasp_mgr

    def on_station(self, key, station):
        return bool(self.predicate.is_on_top(self.sim, [self.objects[key].handle],
                    [self.station_furniture[station]['handle']]).is_satisfied)

    def is_held(self, key):
        return any(self.grasp(uid).is_grasped and self.grasp(uid).snap_idx == self.objects[key].object_id for uid in (0, 1))

    def place(self, key, station):
        obj = self.objects[key]
        p = self.stations[station].copy()
        if station == 'work_table':
            ox, oz = BAG_OFFSET if key == 'backpack' else INPUT_OFFSETS[key]
            p[0] += ox
            p[2] += oz
        p[1] += -float(obj.collision_shape_aabb.min[1]) + .006
        obj.translation = self.mn.Vector3(p)
        self.last_placed[key] = p.copy()
        return p

    def route(self, uid, target):
        np, mn = self.np, self.mn
        start = self.sim.pathfinder.snap_point(self.agent(uid).base_pos)
        best = None
        for radius in (.55, .75, .95, 1.15):
            for angle in np.linspace(0, 2 * math.pi, 16, endpoint=False):
                point = self.sim.pathfinder.snap_point(mn.Vector3(float(target[0] + radius * math.cos(angle)),
                        .18, float(target[2] + radius * math.sin(angle))))
                a = np.asarray(point, dtype=float)
                if not np.isfinite(a).all() or np.linalg.norm(a[[0, 2]] - np.asarray(target)[[0, 2]]) >= 1.6:
                    continue
                path = self.hs.ShortestPath()
                path.requested_start, path.requested_end = start, mn.Vector3(a)
                if self.sim.pathfinder.find_path(path):
                    actual_horizontal_distance = float(np.linalg.norm(a[[0, 2]] - np.asarray(target)[[0, 2]]))
                    score = (actual_horizontal_distance, float(path.geodesic_distance), radius)
                    if best is None or score < best[0]:
                        points = [np.asarray(p, dtype=float) for p in path.points][1:]
                        best = score, (points or [a])
        if best is None:
            raise RuntimeError('No native navmesh path for actor ' + str(uid))
        return best[1]

    def start_transport(self, uid, key, destination):
        actor = 'robot' if uid == 0 else 'human'
        if uid in self.jobs or self.grasp(uid).is_grasped:
            raise ValueError('Actor busy or hand already occupied')
        if key == 'backpack':
            self.state.claim_bag(actor)
        else:
            self.state.claim_supply(actor, key)
        self.jobs[uid] = {'key': key, 'destination': destination, 'phase': 'approach',
                          'points': self.route(uid, self.objects[key].translation), 'held': False}
        self.event('transport_requested', actor=actor, object_key=key, destination=destination)

    def advance_job(self, uid, job):
        np, mn = self.np, self.mn
        agent, obj = self.agent(uid), self.objects[job['key']]
        p = np.asarray(agent.base_pos, dtype=float)
        budget = 1.35 * self.dt
        while job['points'] and budget > 0:
            delta = job['points'][0] - p
            distance = float(np.linalg.norm(delta))
            if distance <= budget:
                p = job['points'].pop(0)
                budget -= distance
            else:
                p = p + delta * (budget / distance)
                budget = 0
            if np.linalg.norm(delta[[0, 2]]) > .001:
                agent.base_rot = math.atan2(-float(delta[2]), float(delta[0]))
        agent.base_pos = mn.Vector3(p)
        agent.update()
        if job['held']:
            obj.translation = agent.ee_transform().translation
            obj.rotation = mn.Quaternion()
        if job['points']:
            return False
        actor, key = ('robot' if uid == 0 else 'human'), job['key']
        if job['phase'] == 'work_approach':
            self.begin_packing_pose(key)
            return True
        grasp = self.grasp(uid)
        if job['phase'] == 'approach':
            grasp.snap_to_obj(obj.object_id, force=True)
            matched = bool(grasp.is_grasped and grasp.snap_idx == obj.object_id)
            if key == 'backpack':
                self.state.grasp_bag(actor, matched)
            else:
                self.state.grasp_item(actor, key, matched)
            self.event('native_grasp', actor=actor, object_key=key, native_id=int(obj.object_id),
                       matched=matched, position=list(obj.translation))
            job.update(phase='carry', held=True, points=self.route(uid, self.stations[job['destination']]))
            return False
        grasp.desnap(force=True)
        released = not bool(grasp.is_grasped)
        if not released:
            raise RuntimeError('Native release failed')
        p = self.place(key, job['destination'])
        supported = self.on_station(key, job['destination'])
        self.event('native_release', actor=actor, object_key=key, native_id=int(obj.object_id),
                   destination=job['destination'], released=released, native_support=supported, position=p.tolist())
        if key == 'backpack':
            self.state.release_bag(actor, released, supported,
                                   all(not self.grasp(i).is_grasped for i in (0, 1)))
        else:
            self.state.release_input(actor, key, released, supported)
        return True

    def begin_packing_pose(self, key):
        if not self.on_station(key, 'work_table') or self.is_held(key):
            raise RuntimeError('Human packing input lacks actual released table support')
        self.pose = self.set_work_pose(self.env, self.objects[key].translation, face_target=True,
                                      allow_manual_fallback=False)
        self.pose_records.append(self.pose.audit())
        if self.pose_records[-1].get('hand_target_distance_m', 999) > .30:
            self.pose.restore()
            self.pose = None
            raise RuntimeError('Native packing hand pose is not near the input')
        self.state.start_pack(key)
        self.pack_start_position = self.np.asarray(self.objects[key].translation, dtype=float).copy()
        self.event('packing_started', object_key=key, native_id=int(self.objects[key].object_id),
                   position=self.pack_start_position.tolist(), pose=self.pose_records[-1])

    def human_scheduler(self):
        if 1 in self.jobs or self.state.packing:
            return
        kind, key = self.state.human_choice()
        if kind == 'pack':
            self.jobs[1] = {'key': key, 'destination': 'work_table', 'phase': 'work_approach',
                            'points': self.route(1, self.objects[key].translation), 'held': False}
            self.event('human_approach_packing', object_key=key)
        elif kind == 'supply':
            self.start_transport(1, key, 'work_table')
        elif kind == 'deliver':
            self.start_transport(1, 'backpack', 'entrance')

    def advance_tick(self):
        self.human_scheduler()
        for uid, job in list(self.jobs.items()):
            if self.advance_job(uid, job):
                del self.jobs[uid]
        self.sim.step_physics(self.dt)
        if self.pose:
            self.pose.apply()
        self.tick += 1
        if self.state.packing:
            key = self.state.packing
            stable = (not self.is_held(key) and self.on_station(key, 'work_table') and
                      float(self.np.linalg.norm(self.np.asarray(self.objects[key].translation) - self.pack_start_position)) <= .10)
            if not stable:
                raise RuntimeError('Packing input moved or was grasped; no membership committed')
            if self.state.tick_pack(self.dt):
                elapsed = self.state.pack_elapsed
                before = list(self.objects[key].translation)
                hidden = self.hide_item(self.env, self.objects[key].handle)
                actual_hidden = float(self.objects[key].translation[1]) < -999
                self.state.commit_pack(key, stable, actual_hidden)
                self.hidden.append(hidden)
                self.event('packing_committed', object_key=key, native_id=int(self.objects[key].object_id),
                           elapsed_seconds=elapsed, configured_seconds=self.state.pack_seconds, before_position=before,
                           after_position=list(self.objects[key].translation), hidden=hidden.audit(),
                           logical_membership=list(self.state.members))
                self.pose.restore()
                self.pose = None
        if self.writer is not None:
            robot, bird, _ = self.render_views()
            a = self.Image.fromarray(robot).resize((512, 384))
            combined = self.Image.new('RGB', (1024, 384))
            combined.paste(a, (0, 0))
            combined.paste(bird.resize((512, 384)), (512, 0))
            self.writer.append_data(self.np.asarray(combined))
            self.frame_count += 1
        if self.tick % 20 == 0:
            self.write('progress.json', {'control_tick': self.tick, 'public_state': self.public_state(),
                                        'world_time_seconds': float(self.sim.get_world_time())})

    def render_views(self):
        choices = [key for key in self.sim._sensors if key.startswith('agent_0') and 'rgb' in key.lower() and 'third' not in key.lower()]
        preferred = ['agent_0_head_rgb', 'agent_0_articulated_agent_arm_rgb', 'agent_0_articulated_agent_jaw_rgb']
        choices.sort(key=lambda key: (preferred.index(key) if key in preferred else 99, key))
        if not choices:
            raise RuntimeError('No actual robot-mounted RGB sensor; no third-person substitution')
        self.robot_sensor = choices[0]
        # Generic head_rgb is not a SpotRobot camera attachment. Bind this native
        # RGB sensor explicitly to the current robot base before every render.
        robot_agent = self.agent(0)
        robot_agent.update()
        mount = robot_camera_mount(list(robot_agent.base_pos), float(robot_agent.base_rot))
        rgb_sensor = self.sim._sensors[self.robot_sensor]._sensor_object
        rgb_sensor.node.transformation = self.sim._default_agent.scene_node.transformation.inverted() @ self.mn.Matrix4.look_at(
            self.mn.Vector3(mount['eye_world']), self.mn.Vector3(mount['look_at_world']), self.mn.Vector3.y_axis())
        observations = self.sim.get_sensor_observations()
        mount['actual_world_eye'] = list(rgb_sensor.render_camera.camera_matrix.inverted().translation)
        mount['actual_eye_error_m'] = float(self.np.linalg.norm(self.np.asarray(mount['actual_world_eye']) - self.np.asarray(mount['eye_world'])))
        if mount['actual_eye_error_m'] > 1e-4:
            raise RuntimeError('Actual native robot camera does not match its declared base-mounted eye')
        robot = self.np.asarray(observations[self.robot_sensor])
        if robot.ndim != 3 or robot.shape[2] < 3:
            raise RuntimeError('Robot RGB sensor has unsupported shape')
        robot = robot[:, :, :3].astype('uint8')
        bird = self.bird.get_observation(self.mn.Vector3(-6.6, .3, -4.7),
                                       self.mn.Vector3(-6.6, 13.3, -4.69)).get_image().convert('RGB')
        wrapper = self.bird.sensor
        sensor = getattr(wrapper, '_sensor', None) or getattr(wrapper, '_sensor_object', None)
        if sensor is None:
            raise RuntimeError('Native birdview sensor camera unavailable for exact caption projection')
        camera = sensor.render_camera
        projection, view = camera.projection_matrix, camera.camera_matrix
        def rows(matrix):
            return [[float(matrix[col][row]) for col in range(4)] for row in range(4)]
        matrices = {'projection': rows(projection), 'view': rows(view),
                    'matrix_layout': 'row_major_rows_from_magnum_column_indexing',
                    'width': bird.width, 'height': bird.height,
                    'robot_sensor': self.robot_sensor, 'robot_view_kind': 'first_person',
                    'robot_camera_mount': mount,
                    'world_time_seconds': float(self.sim.get_world_time()), 'control_tick': self.tick}
        return robot, bird, matrices

    def anchors(self, matrices):
        points = []
        for key, obj in self.objects.items():
            if key in ITEMS and self.state.locations[key] == 'packed':
                continue
            points.append((key, LABELS[key], list(obj.translation)))
        for uid, name in ((0, 'robot'), (1, 'human')):
            points.append((name, name.title(), list(self.agent(uid).base_pos)))
        for key, label in [('work_table', 'Packing table'), ('source_a', 'Supply counter A'),
                           ('source_b', 'Supply counter B'), ('entrance', 'Entrance bench')]:
            points.append(('input_table' if key == 'work_table' else key, label, self.stations[key].tolist()))
        return [{'key': key, 'label': label, 'world_point': position,
                 **project_world_point(matrices['projection'], matrices['view'],
                    position, matrices['width'], matrices['height']), 'occlusion_tested': False}
                for key, label, position in points]

    def public_state(self):
        if self.state.packing:
            human = {'activity': 'packing', 'item': self.state.packing}
        elif 1 in self.jobs:
            human = {'activity': 'approaching_table' if self.jobs[1]['phase'] == 'work_approach' else 'transporting',
                     'item': self.jobs[1]['key']}
        else:
            human = {'activity': 'idle', 'item': None}
        return {'items': {key: {'label': LABELS[key], 'location': self.state.locations[key],
                               'packed': key in self.state.members, 'held_by': self.state.held_by[key]} for key in ITEMS},
                'bag': {'id': 'backpack', 'location': self.state.bag_location,
                        'ready': self.state.ready, 'packed_items': list(self.state.members), 'delivered': self.state.delivered},
                'human': human, 'table': {'capacity': 3, 'occupancy': len(self.state.released),
                 'released_items': self.state.released, 'reserved_inbound': sorted(self.state.reserved)},
                'elapsed_native_ticks': self.tick, 'tools': TOOLS}

    def packet(self, kind, request_id=None, action=None, start=None, success=True, result=''):
        robot, bird, matrices = self.render_views()
        name = '%05d' % self.observation_index
        self.observation_index += 1
        rgb_path, bird_path = self.out / 'observations' / (name + '_robot_rgb.png'), self.out / 'observations' / (name + '_birdview.png')
        self.Image.fromarray(robot).save(rgb_path)
        bird.save(bird_path)
        detailed_anchors = self.anchors(matrices)
        matrices['caption_anchor_projection_audit'] = detailed_anchors
        self.write('observations/' + name + '_camera.json', matrices)
        state = self.public_state()
        state['caption_anchors'] = [{'key': row['key'], 'label': row['label'],
                                    'x': row['x'] if row['on_screen'] else None,
                                    'y': row['y'] if row['on_screen'] else None} for row in detailed_anchors]
        return {'type': kind, 'request_id': request_id, 'action': action,
                'tick_start': self.tick if start is None else start, 'tick_end': self.tick,
                'success': bool(success), 'result': result, 'terminated': bool(self.state.delivered or self.fatal_error or self.tick * self.dt >= self.max_seconds),
                'strict_success': bool(self.state.robot_goal_complete), 'team_complete': bool(self.state.delivered),
                'last_bag_carrier': self.state.last_carrier, 'public_state': state,
                'robot_view_kind': 'first_person', 'images': {'robot_rgb': str(rgb_path), 'birdview': str(bird_path), 'robot_view_kind': 'first_person'}}

    def capture_human_pose(self):
        human = self.agent(1)
        joints = [float(x) for x in human.sim_obj.joint_positions]
        offset = self.mn.Matrix4(human.offset_transform)
        base = self.mn.Matrix4(human.base_transformation)
        return {'joints': joints, 'offset': offset, 'base': base,
                'audit': {'joints': joints, 'offset': self.np.asarray(offset).tolist(),
                          'base': self.np.asarray(base).tolist(), 'base_pos': list(human.base_pos)}}

    def restore_human_pose(self, saved):
        human = self.agent(1)
        human.set_joint_transform(saved['joints'], saved['offset'], saved['base'])
        controller = self.get_human_controller(self.env, 1)
        controller.reset(saved['base'])
        controller.calculate_stop_pose()
        human.update()

    def future_input_position(self, key):
        p = self.stations['work_table'].copy()
        p[0] += INPUT_OFFSETS[key][0]
        p[2] += INPUT_OFFSETS[key][1]
        p[1] += -float(self.objects[key].collision_shape_aabb.min[1]) + .006
        return p

    def setup_pose_probe(self):
        """Three declared future input positions; no object moves or native steps."""
        if self.tick != 0 or self.state.packing or self.state.members or self.jobs:
            raise RuntimeError('Setup pose probe requires untouched initial workflow')
        before_time = float(self.sim.get_world_time())
        before_objects, before_public = self.object_audit(), self.public_state()
        saved_human = self.capture_human_pose()
        def hands():
            return [{'grasped': bool(self.grasp(uid).is_grasped),
                     'native_id': int(self.grasp(uid).snap_idx) if self.grasp(uid).is_grasped else None}
                    for uid in (0, 1)]
        before_hands = hands()
        record = {'mode': 'three_fixed_future_input_targets_zero_step_setup_diagnostic_not_task_execution',
                  'control_tick_before': self.tick, 'world_time_before': before_time,
                  'packed_members_before': [], 'native_hands_before': before_hands,
                  'human_pose_before': saved_human['audit'], 'cases': []}
        try:
            for key in ITEMS:
                self.restore_human_pose(saved_human)
                target = self.future_input_position(key)
                route = self.route(1, target)
                human = self.agent(1)
                human.base_pos = self.mn.Vector3(route[-1])
                human.update()
                case = {'input_key': key, 'target_world': list(target),
                        'future_target_not_current_object_position': key != 'reading_book',
                        'chosen_native_navmesh_ground': list(human.base_pos)}
                record['cases'].append(case)
                pose = None
                try:
                    pose = self.set_work_pose(self.env, self.mn.Vector3(target), face_target=True,
                                              allow_manual_fallback=False)
                    case['native_pose'] = pose.audit()
                    case['hand_distance_pass'] = case['native_pose'].get('hand_target_distance_m', 999) <= .30
                    # Preserve every declared target's image BEFORE the final distance gate.
                    robot, bird, matrices = self.render_views()
                    self.Image.fromarray(robot).save(self.out / ('setup_pose_probe_' + key + '_robot_rgb.png'))
                    bird.save(self.out / ('setup_pose_probe_' + key + '_birdview.png'))
                    case['camera'] = matrices
                finally:
                    if pose is not None:
                        pose.restore()
                    self.restore_human_pose(saved_human)
        finally:
            self.restore_human_pose(saved_human)
            record['control_tick_after'] = self.tick
            record['world_time_after'] = float(self.sim.get_world_time())
            record['packed_members_after'] = list(self.state.members)
            record['native_hands_after'] = hands()
            record['native_hands_unchanged'] = before_hands == record['native_hands_after']
            record['object_transforms_unchanged'] = before_objects == self.object_audit()
            record['workflow_unchanged'] = before_public == self.public_state()
            record['human_pose_after'] = self.capture_human_pose()['audit']
            record['human_pose_restore_max_numeric_delta'] = numeric_max_delta(
                record['human_pose_before'], record['human_pose_after'])
            record['human_pose_restore_tolerance'] = 1e-5
            record['native_steps'] = self.tick - record['control_tick_before']
            record['hand_distance_pass'] = len(record['cases']) == 3 and all(
                case.get('hand_distance_pass', False) and 'camera' in case for case in record['cases'])
            record['native_pose'] = record['cases'][0].get('native_pose') if record['cases'] else None
            record['status'] = 'PASS' if (record['hand_distance_pass'] and record['native_steps'] == 0
                and record['world_time_after'] == before_time and record['object_transforms_unchanged']
                and record['workflow_unchanged'] and record['native_hands_unchanged']
                and record['human_pose_restore_max_numeric_delta'] <= 1e-5) else 'FAILED'
            self.write('setup_pose_probe.json', record)
        if record['status'] != 'PASS':
            raise RuntimeError('Declared three-target reach/setup invariance gate failed')
        return record

    def step(self, action, request_id=None):
        if self.state.delivered or self.fatal_error or self.tick * self.dt >= self.max_seconds:
            return self.packet('step', request_id, action, result='Episode already terminal', success=False)
        start, before_ready = self.tick, self.state.ready
        success, text = True, ''
        try:
            try:
                kind, key = parse_action(action)
                if kind == 'supply':
                    self.start_transport(0, key, 'work_table')
                elif kind == 'deliver':
                    self.start_transport(0, 'backpack', 'entrance')
            except ValueError as error:
                success, text, kind = False, str(error), 'wait'
                self.event('rejected_model_action', action=action, reason=text,
                           control='separate_literal_wait_not_a_repaired_model_choice')
            wait_ticks = max(1, int(round(self.wait_seconds / self.dt)))
            while self.tick * self.dt < self.max_seconds and not self.state.delivered:
                self.advance_tick()
                if kind == 'wait':
                    if self.tick - start >= wait_ticks or (not before_ready and self.state.ready):
                        break
                elif 0 not in self.jobs:
                    break
            if not text:
                text = 'Waited while the native human continued' if kind == 'wait' else 'Native macro completed with grasp/release support checks'
        except BaseException as error:
            self.fatal_error = repr(error)
            success, text = False, self.fatal_error
            self.event('native_error', action=action, error=self.fatal_error)
        response = self.packet('step', request_id, action, start, success, text)
        self.write('last_step.json', response)
        return response

    def start_video(self):
        if self.writer is None:
            self.writer = self.video_factory(str(self.out / 'packing_native_views.mp4'), fps=10,
                                              codec='libx264', quality=7, macro_block_size=1)

    def object_audit(self):
        return {key: {'handle': obj.handle, 'native_id': int(obj.object_id),
                      'position': list(obj.translation), 'transform': self.np.asarray(obj.transformation).tolist(),
                      'collision_aabb_min': list(obj.collision_shape_aabb.min),
                      'collision_aabb_max': list(obj.collision_shape_aabb.max)} for key, obj in self.objects.items()}

    def close(self, setup_only=False):
        try:
            if self.writer is not None:
                self.writer.close()
            self.write('events.json', self.events)
            self.write('result.json', {'status': 'native_error' if self.fatal_error else 'setup_only' if setup_only else 'complete' if self.state.robot_goal_complete else 'team_complete_without_robot_delivery' if self.state.delivered else 'stopped_incomplete',
                'success': bool(self.state.robot_goal_complete), 'team_complete': bool(self.state.delivered),
                'last_bag_carrier': self.state.last_carrier, 'error': self.fatal_error,
                'mode': 'perception_assisted_custom_kinematic_packing_pilot_not_benchmark',
                'control_tick': self.tick, 'control_dt_seconds': self.dt,
                'world_time_seconds': float(self.sim.get_world_time()), 'public_state': self.public_state(),
                'objects': self.object_audit(), 'human_work_poses': self.pose_records,
                'hidden_items': [obj.audit() for obj in self.hidden], 'video_frames': self.frame_count,
                'final_entry_native_support': self.on_station('backpack', 'entrance') if self.state.delivered else False,
                'both_native_hands_free': all(not self.grasp(i).is_grasped for i in (0, 1)),
                'packing_is_timed_hide_membership_abstraction': True})
        finally:
            self.env.env.close()
