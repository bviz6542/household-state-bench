"""Task-local v2 authored operational exercise world; no frame authority.

No FamilyWorld/goals/exporter is used. Native imports happen only in explicit
construction by the reviewed, flock-guarded entry point. Layout is an operator
reviewed input, never inferred by searching heights/surfaces until one works.
"""
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil

from .exercise_recording import write_json, sha

NATIVE_CLOCK_PROFILE = 'exercise_requested_0p1_measured_native_elapsed_v3'
FLOOR_SUPPORT_PROFILE = 'exercise_exact_rug_per_zone_floor_v4'
FLOOR_COVER_TEMPLATE = '6612b8bbaa15f88ff679932eb9b370d843831c75'


def sdk_stage_id(sdk):
    """Use the installed SDK export, never a guessed stage object ID."""
    value = getattr(sdk, 'stage_id', None)
    if type(value) is not int:
        raise RuntimeError('Actual habitat_sim.stage_id integer export is required')
    return value


def measured_native_interval(before, after, requested_seconds):
    """A requested step is not the SDK's accumulated native duration."""
    values = (before, after, requested_seconds)
    if not all(type(x) in (int, float) and math.isfinite(x) for x in values):
        raise RuntimeError('Finite requested/native clock values are required')
    elapsed = after-before
    if requested_seconds <= 0 or elapsed <= 0:
        raise RuntimeError('Native clock must advance positively for each requested step')
    return dict(requested_seconds=requested_seconds, before=before, after=after,
                native_elapsed_seconds=elapsed, requested_is_native_elapsed=False)


def validate_layout_v2(layout):
    from .exercise_motion import rigid_inverse
    keys = {'schema_version', 'scene_id', 'scene_transform_rows', 'floor_y', 'actor_starts',
            'human_lift', 'human_next', 'robot_approaches', 'object_initials', 'destinations',
            'lift_region_xz', 'overhead', 'grip_anchors_mesh', 'support_ids'}
    if not isinstance(layout, dict) or not keys <= set(layout) <= keys|{'robot_safety_waypoint','floor_measurement_points','human_workstations'} or layout['scene_id'] != '102817140':
        raise ValueError('Explicit authored exercise v2 layout schema/known house required')
    rigid_inverse(layout['scene_transform_rows'])
    def xyz(value):
        if not isinstance(value, list) or len(value) != 3 or not all(type(x) in (int, float) and math.isfinite(x) for x in value):
            raise ValueError('Three finite declared world coordinates required')
    def pose(row):
        if set(row) != {'position', 'rotation_xyzw'}: raise ValueError('Exact authored pose required')
        xyz(row['position']); q = row['rotation_xyzw']
        if len(q) != 4 or not all(type(x) in (int, float) and math.isfinite(x) for x in q) or abs(sum(x*x for x in q)-1) > 1e-6:
            raise ValueError('Normalized authored xyzw quaternion required')
    if type(layout['floor_y']) not in (int, float) or not math.isfinite(layout['floor_y']):
        raise ValueError('Measured floor height required')
    for name in ('robot', 'human'):
        xyz(layout['actor_starts'][name]['position'])
        if not math.isfinite(layout['actor_starts'][name]['yaw']): raise ValueError('Finite actor yaw required')
    for name in ('human_lift', 'human_next'):
        xyz(layout[name]['position'])
        if not math.isfinite(layout[name]['yaw']): raise ValueError('Finite work yaw required')
    if 'robot_safety_waypoint' in layout:xyz(layout['robot_safety_waypoint'])
    if 'human_workstations' in layout:
        if set(layout['human_workstations'])!={'BlockStretch','TowelWipe'}:raise ValueError('Exact two human work poses required')
        for row in layout['human_workstations'].values():
            xyz(row['position'])
            if not math.isfinite(row['yaw']):raise ValueError('Finite work heading required')
    if 'floor_measurement_points' in layout:
        if set(layout['floor_measurement_points'])!=set(layout['robot_approaches']):raise ValueError('Exact floor anchor for each zone required')
        for point in layout['floor_measurement_points'].values():xyz(point)
    for row in layout['object_initials'].values(): pose(row)
    if set(layout['object_initials']) != {'barbell', 'yoga_block', 'hand_towel', 'yoga_mat'}:
        raise ValueError('Four exact initial object poses required')
    for zone in ('lift_zone', 'next_station', 'equipment_storage', 'linen_home', 'used_towel_home'):
        xyz(layout['robot_approaches'][zone])
        ids = layout['support_ids'][zone]
        if not isinstance(ids, list) or not ids or not all(type(x) is int for x in ids):
            raise ValueError('Declare expected support IDs; v2 measures and binds current floor before placement')
    for zone, rows in layout['destinations'].items():
        if zone not in layout['support_ids']: raise ValueError('Unknown destination zone')
        for row in rows.values(): pose(row)
    needed = {'next_station': ('yoga_block', 'hand_towel'),
              'equipment_storage': ('barbell', 'yoga_block'),
              'linen_home': ('hand_towel',), 'used_towel_home': ('hand_towel',)}
    if any(zone not in layout['destinations'] or any(k not in layout['destinations'][zone] for k in items)
           for zone, items in needed.items()): raise ValueError('Missing public supply/return destination pose')
    for key in ('barbell', 'yoga_block', 'hand_towel'): xyz(layout['grip_anchors_mesh'][key])
    region = layout['lift_region_xz']
    if set(region) != {'min', 'max'} or any(len(region[x]) != 2 for x in region) or any(a >= b for a,b in zip(region['min'], region['max'])):
        raise ValueError('Frozen exercise safety region required')
    xyz(layout['overhead']['eye']); xyz(layout['overhead']['target'])
    return layout


class ExerciseWorldV2:
    def __init__(self, repo, runtime_path, layout_path, out, seed):
        import numpy as np
        import magnum as mn
        import habitat_sim as hs
        from .native_runtime_adapter import build_scene_survey_dataset, write_survey_dataset, initialize_native_scene
        from .family_visualization import capture_native_views
        from habitat.articulated_agent_controllers.humanoid_rearrange_controller import HumanoidRearrangeController
        self.np, self.mn, self.hs = np, mn, hs
        self.repo, self.out = Path(repo).resolve(), Path(out).resolve()
        self.layout = validate_layout_v2(json.loads(Path(layout_path).read_text(encoding='utf-8')))
        self.runtime = json.loads(Path(runtime_path).read_text(encoding='utf-8'))
        self.runtime.update(output=str(self.out), object_template_dirs=[])
        self.out.mkdir(parents=True, exist_ok=False)
        self.declared_floor_y=float(self.layout['floor_y'])
        self.dt, self.tick, self.events, self.visualizers = .1, 0, [], {}
        self.last_native_elapsed, self.native_clock_samples = 0., []
        self.font = next((p for d in ('/usr/share/fonts', '/usr/local/share/fonts') for p in Path(d).rglob('*')
                          if p.suffix.lower() in ('.ttf','.otf','.ttc') and any(x in p.name.lower() for x in ('notosanscjk','notosanskr','nanum'))), None)
        inventory = json.loads((self.repo/'assets/home_exercise_v1.json').read_text(encoding='utf-8'))
        self.rows = {row['id']: row for row in inventory['assets']}
        if set(self.rows) != {'barbell', 'yoga_block', 'hand_towel', 'yoga_mat'}:
            raise ValueError('Exercise inventory must retain the exact large barbell and selected props')
        snapshot = self.out/'source_snapshot'; snapshot.mkdir()
        sources = list((self.repo/'src/household_state_bench').glob('exercise_*.py')) + list((self.repo/'scripts').glob('run_exercise_*.py'))
        sources += [self.repo/'src/household_state_bench'/x for x in
                    ('native_runtime_adapter.py','native_family_pose.py','family_navigation.py','family_visualization.py')]
        sources += [self.repo/'assets/home_exercise_v1.json']
        sources += list((self.repo/'benchmark/scenarios/home_exercise_v1').rglob('*.json'))
        pins = []
        for path in sources:
            rel = path.relative_to(self.repo); target = snapshot/rel; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target); pins.append({'path':rel.as_posix(),'sha256':sha(path)})
        shutil.copyfile(layout_path, self.out/'layout.frozen.json')
        write_json(self.out/'runtime_paths.json', self.runtime)
        write_json(self.out/'source_freeze.json', {'seed':seed,'sources':pins,'layout_sha256':sha(layout_path),
            'scope':'NEW authored kinematic exercise reference; source9502 is house scaffold only',
            'geometry_scaled':False,'model_runs':0,'physical_contact_forces_validated':False,
            'clock_profile':NATIVE_CLOCK_PROFILE,'requested_step_seconds':self.dt,
            'floor_support_profile':FLOOR_SUPPORT_PROFILE,
            'duration_authority':'actual sim.get_world_time; requested .1 is not assumed native elapsed'})
        with gzip.open(self.runtime['dataset'], 'rt', encoding='utf-8') as stream: source = json.load(stream)
        episode_id = 'survey_exercise_reference_'+str(seed)
        scaffold = build_scene_survey_dataset(source, '9502', episode_id)
        dataset = self.out/'empty_scene_scaffold.json.gz'; write_survey_dataset(dataset, scaffold)
        self.init_audit = {}
        self.env, _, _ = initialize_native_scene(self.runtime, dataset, episode_id, int(seed), self.out,
                                                  initialization_audit=self.init_audit)
        self.sim = self.env.sim; self.rom = self.sim.get_rigid_object_manager()
        # Retain the actual already-built native map for CPU-only diagnosis;
        # neither rebuild geometry nor select an alternate live route here.
        navfile=self.out/'actual_native_navmesh.navmesh'
        saved=self.sim.pathfinder.save_nav_mesh(str(navfile))
        if not saved or not navfile.is_file():raise RuntimeError('Could not preserve actual native navigation map')
        self.write('native_navmesh_snapshot.json',dict(path=navfile.name,sha256=sha(navfile),
            geometry_or_settings_changed=False,scope='Already built map; no route/target search'))
        self.capture_native = capture_native_views
        self.items, self.frames, self.template_metadata, self.frame_diagnostics = {}, {}, {}, {}
        self.bind_declared_floor_once()
        self.bind_human_work_floors()
        for key, row in self.rows.items():
            config, mesh = self.repo/row['object_config'], self.repo/row['mesh']
            if sha(config) != row['config_sha256'] or sha(mesh) != row['mesh_sha256']:
                raise RuntimeError('Pinned original mesh/config changed: '+key)
            tm = self.sim.get_object_template_manager(); ids = tm.load_configs(str(config), True)
            if len(ids) != 1: raise RuntimeError('One exact template required: '+key)
            attr=tm.get_template_by_id(ids[0]);metadata={}
            for field in ('scale','com','com_is_set','orient_up','orient_front','margin','render_asset_handle','collision_asset_handle'):
                value=getattr(attr,field,None)
                if value is None or isinstance(value,(str,bool,int,float)):metadata[field]=value
                else:
                    try:metadata[field]=[float(x)for x in value]
                    except TypeError:metadata[field]=str(value)
            self.template_metadata[key]=metadata
            obj = self.rom.add_object_by_template_id(ids[0])
            obj.motion_type = hs.physics.MotionType.KINEMATIC
            self.items[key] = obj
            self.frames[key] = self.calibrate_mesh_frame(key)
            self.set_pose(key, self.layout['object_initials'][key])
        for zone, targets in self.layout['destinations'].items():
            for key, pose in targets.items():
                targets[key] = self.source_pose_to_body(key, pose)
        self.layout['support_ids']['next_station'].append(int(self.items['yoga_mat'].object_id))
        self.write('initial_runtime_layout.json', self.layout)
        for uid, name in ((0,'robot'), (1,'human')):
            actor = self.actor(uid); row = self.layout['actor_starts'][name]
            actor.base_rot, actor.base_pos = float(row['yaw']), mn.Vector3(row['position']); actor.update()
            if uid==0:
                nav=np.asarray(self.sim.pathfinder.snap_point(mn.Vector3(row['position'])),dtype=float)
                if not np.isfinite(nav).all() or np.linalg.norm(nav-np.asarray(row['position']))>.08:
                    raise RuntimeError('Initial robot navmesh frame cannot be bound')
                floor=float(self.floor_heights['equipment_storage'])
                self.robot_navmesh_floor_delta=float(nav[1]-floor)
                if abs(self.robot_navmesh_floor_delta)>.5:raise RuntimeError('Robot navmesh/ground frame offset exceeds declared bound')
                root_before=np.asarray(actor.sim_obj.transformation).tolist()
                actor.base_pos=mn.Vector3(float(nav[0]),floor,float(nav[2]));actor.update()
                self.write('robot_navmesh_ground_frame.json',dict(navmesh_point=nav.tolist(),measured_native_floor_y=floor,
                    navmesh_minus_physical_ground_y=self.robot_navmesh_floor_delta,actual_native_base_pos=list(actor.base_pos),
                    original_root_transform=root_before,grounded_root_transform=np.asarray(actor.sim_obj.transformation).tolist(),
                    original_native_base_offset=list(actor.params.base_offset),joint_or_URDF_geometry_changed=False,
                    convention='Native base_pos is physical ground; routes remain native navmesh coordinates; fixed Y mapping only'))
        self.walk = HumanoidRearrangeController(self.runtime['humanoid_motion'])
        self.stand()
        self.capture_native = capture_native_views
        self.floor_y = float(self.layout['floor_y'])
        self.write('initial_geometry.json', {'native_template_frames':self.frames,
            'objects':{key:self.object_packet(key) for key in self.items},'initialization':self.init_audit,
            'world_time':float(self.sim.get_world_time()),'native_ready':False})

    def write(self, name, value): write_json(self.out/name, value)
    def actor(self, uid): return self.sim.agents_mgr[uid].articulated_agent
    def grasp(self, uid): return self.sim.agents_mgr[uid].grasp_mgr

    def matrix_rows(self, matrix): return [[float(matrix[c][r]) for c in range(4)] for r in range(4)]
    def native_matrix(self, rows): return self.mn.Matrix4(*[self.mn.Vector4([rows[r][c] for r in range(4)]) for c in range(4)])

    def bind_declared_floor_once(self):
        """One down-ray per declared zone, before object/actor authored placements.

        Stage is required except for the next station, which may stand on the
        exact source-pinned static rug. Resolve its actual native ID/handle;
        neither ID92 nor arbitrary low-height objects are accepted. No search.
        """
        self.stage_id = sdk_stage_id(self.hs)
        records = getattr(getattr(self, 'descriptor_binding', None), 'records', {})
        identity = dict(export='habitat_sim.stage_id', value=self.stage_id,
                        module_file=getattr(self.hs, '__file__', None),
                        verified_loaded_sdk_files={name: row for name, row in records.items()
                            if name in ('habitat_sim', 'habitat_sim._ext.habitat_sim_bindings')},
                        hardcoded_stage_id=False, FRAME_BOUND=False, anchor_ready=False)
        self.write('stage_identity.json', identity)
        zones = self.layout.get('floor_measurement_points',self.layout['robot_approaches']); rows = {}; heights = {}; stage_heights = []
        own = set()
        for uid in (0, 1):
            actor = self.actor(uid).sim_obj
            own.add(int(actor.object_id)); own.update(int(x) for x in getattr(actor, 'link_object_ids', {}))
        for zone, point in zones.items():
            origin = self.mn.Vector3(float(point[0]), float(self.layout['floor_y'])+1., float(point[2]))
            hits = self.sim.cast_ray(self.hs.geo.Ray(origin, self.mn.Vector3(0,-1,0))).hits
            hit = next((h for h in hits if int(h.object_id) not in own), None)
            row = dict(declared_point=list(point), ray_origin=list(origin), expected_kind='stage_floor',
                       expected_stage_id=self.stage_id,
                       actual_id=None if hit is None else int(hit.object_id),
                       actual_point=None if hit is None else [float(x) for x in hit.point])
            accepted_id = hit is not None and int(hit.object_id) == self.stage_id
            if hit is not None and not accepted_id and zone == 'next_station':
                obj = self.rom.get_object_by_id(int(hit.object_id))
                row['floor_cover'] = dict(expected_template=FLOOR_COVER_TEMPLATE,
                    actual_native_id=None if obj is None else int(obj.object_id),
                    actual_handle=None if obj is None else str(obj.handle),
                    actual_motion_type=None if obj is None else str(obj.motion_type),
                    exact_source_provenance=getattr(self,'floor_cover_provenance',None))
                accepted_id = (obj is not None and int(obj.object_id) == int(hit.object_id)
                    and str(obj.handle).split('_:',1)[0] == FLOOR_COVER_TEMPLATE
                    and obj.motion_type == self.hs.physics.MotionType.STATIC
                    and getattr(self,'floor_cover_provenance',None) is not None)
                row['expected_kind'] = 'stage_or_exact_source_pinned_static_rug'
            row['identity_verified'] = bool(accepted_id)
            rows[zone] = row
            self.write('initial_floor_binding.json', dict(status='PARTIAL', zones=rows, search=False))
            if not accepted_id or abs(float(hit.point[1])-float(self.layout['floor_y'])) > .10:
                raise RuntimeError('Declared single floor point is missing/blocked: '+zone)
            heights[zone] = float(hit.point[1])
            self.layout['support_ids'][zone] = list(dict.fromkeys([self.stage_id,int(hit.object_id)]))
            if int(hit.object_id) == self.stage_id: stage_heights.append(float(hit.point[1]))
        if max(stage_heights)-min(stage_heights) > .015:
            raise RuntimeError('Single exercise plane is not established at all fixed zone points')
        declared = float(self.layout['floor_y'])
        self.floor_heights = heights
        deltas = {zone: y-declared for zone,y in heights.items()}
        measured = heights['lift_zone']; delta = deltas['lift_zone']
        self.layout['floor_y'] = measured
        self.layout['scene_transform_rows'][1][3] += delta
        self.layout['actor_starts']['human']['position'][1] += deltas['lift_zone']
        self.layout['actor_starts']['robot']['position'][1] += deltas['equipment_storage']
        self.layout['human_lift']['position'][1] += deltas['lift_zone']
        self.layout['human_next']['position'][1] += deltas['next_station']
        initial_zones = dict(barbell='lift_zone',yoga_block='equipment_storage',hand_towel='linen_home',yoga_mat='next_station')
        for key,row in self.layout['object_initials'].items(): row['position'][1] += deltas[initial_zones[key]]
        for zone,targets in self.layout['destinations'].items():
            for row in targets.values(): row['position'][1] += deltas[zone]
        for zone,point in self.layout['robot_approaches'].items(): point[1] += deltas[zone]
        for key in ('eye', 'target'): self.layout['overhead'][key][1] += delta
        self.write('initial_floor_binding.json', dict(status='MEASURED_INITIAL_FLOOR_ONLY', zones=rows,
            lift_plane_floor_y=measured, per_zone_floor_y=heights, per_zone_initial_translation_y=deltas,
            initial_authored_lift_plane_translation_y=delta, floor_support_profile=FLOOR_SUPPORT_PROFILE,
            actual_support_or_route_success=False, FRAME_BOUND=False, semantic_grip=False))

    def bind_human_work_floors(self):
        """One fixed foot-support ray per authored work pose; no alternatives."""
        rows={};allowed=set(self.layout['support_ids']['next_station'])
        own=set()
        for uid in (0,1):
            actor=self.actor(uid).sim_obj;own.add(int(actor.object_id));own.update(int(x)for x in getattr(actor,'link_object_ids',{}))
        for kind,row in self.layout.get('human_workstations',{}).items():
            p=row['position'];origin=self.mn.Vector3(float(p[0]),self.declared_floor_y+1.,float(p[2]))
            hits=self.sim.cast_ray(self.hs.geo.Ray(origin,self.mn.Vector3(0,-1,0))).hits
            hit=next((h for h in hits if int(h.object_id)not in own),None)
            ok=hit is not None and int(hit.object_id)in allowed and abs(float(hit.point[1])-self.declared_floor_y)<=.1
            rows[kind]=dict(declared_position=list(p),actual_support_id=None if hit is None else int(hit.object_id),
                floor_y=None if hit is None else float(hit.point[1]),accepted=bool(ok))
            self.write('human_work_support_binding.json',rows)
            if not ok:raise RuntimeError('Fixed human work pose has no verified floor: '+kind)
            floor=float(hit.point[1]);self.floor_heights['work_'+kind]=floor;p[1]+=floor-self.declared_floor_y

    def calibrate_mesh_frame(self, key):
        from .native_mesh_frames import collect_native_mesh_observation
        from .native_visual_candidate_v1 import evaluate_provisional_visual_candidate
        observation = collect_native_mesh_observation(self.items[key], descriptor_binding=self.descriptor_binding)
        candidate = evaluate_provisional_visual_candidate(observation, (self.repo/self.rows[key]['mesh']).read_bytes(),
                        template_attributes=self.template_metadata[key])
        self.frame_diagnostics[key] = dict(raw=observation, candidate=candidate)
        self.write('template_frame_diagnostics.json', self.frame_diagnostics)
        if candidate.get('status') != 'PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE':
            raise RuntimeError('No single measured numeric-bounds authoring map: '+key)
        # Numeric min/max compatibility remains scoped to the reviewed23b
        # helper; no strict FRAME_BOUND/bound_anchor token is synthesized.
        return dict(body_from_mesh_rows=candidate['provisional_body_from_source_rows'], body_from_root_rows=candidate['body_from_root_rows'],
            native_object_id=int(self.items[key].object_id), operational_mapping_verified=True,
            frame_verified=False, FRAME_BOUND=False, anchor_ready=False, native_authority=False,
            semantic_anchor_validated=False, physical_contact_validated=False)

    def source_pose_to_body(self, key, pose):
        from .geometry_inspection import trs_matrix, multiply
        from .exercise_motion import rigid_inverse
        source = trs_matrix(pose['position'], pose['rotation_xyzw'])
        body = multiply(source, rigid_inverse(self.frames[key]['body_from_mesh_rows']).tolist())
        value = self.native_matrix(body); q = self.mn.Quaternion.from_matrix(value.rotation())
        return dict(position=[float(x) for x in value.translation], rotation_xyzw=[float(x) for x in q.vector]+[float(q.scalar)])

    def set_pose(self, key, pose):
        # Exactly one authored SOURCE-to-BODY placement before work. Never
        # used to correct an acquired/transported/released object.
        body = self.source_pose_to_body(key, pose); obj = self.items[key]; q = body['rotation_xyzw']
        obj.rotation = self.mn.Quaternion(self.mn.Vector3(q[:3]), q[3]); obj.translation = self.mn.Vector3(body['position'])
        self.layout['object_initials'][key] = body

    def object_packet(self, key):
        obj = self.items[key]; low, high = self.world_bounds(key)
        return {'native_id':int(obj.object_id),'position':list(obj.translation),
                'rotation_xyzw':list(obj.rotation.vector)+[float(obj.rotation.scalar)],
                'min_world':low.tolist(),'max_world':high.tolist(),'held_by':self.holder(key)}

    def world_bounds(self, key):
        obj = self.items[key]; node = obj.root_scene_node; bb = node.cumulative_bb
        lo, hi = [float(x) for x in bb.min], [float(x) for x in bb.max]
        if not all(math.isfinite(x) for x in lo+hi) or any(a>=b for a,b in zip(lo,hi)):
            raise RuntimeError('Actual finite positive numeric root bounds required: '+key)
        value = node.absolute_transformation; world = value() if callable(value) else value
        points = [self.np.asarray(world.transform_point(self.mn.Vector3(x,y,z)))
                  for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]
        return self.np.min(points,0), self.np.max(points,0)

    def holder(self, key):
        owners = [name for uid,name in ((0,'robot'),(1,'human')) if self.grasp(uid).is_grasped and
                  int(self.grasp(uid).snap_idx) == int(self.items[key].object_id)]
        if len(owners)>1: raise RuntimeError('Duplicate native object owner')
        return owners[0] if owners else None

    def hands_empty(self): return all(not self.grasp(uid).is_grasped for uid in (0,1))

    def supported(self, key, zone):
        """Nine current downward rays, expected native IDs; not merely proximity."""
        obj = self.items[key]; lo,hi = self.world_bounds(key); rows=[]
        for x in self.np.linspace(lo[0]+.005,hi[0]-.005,3):
            for z in self.np.linspace(lo[2]+.005,hi[2]-.005,3):
                origin=self.mn.Vector3(float(x),float(lo[1]+.025),float(z))
                hits=[h for h in self.sim.cast_ray(self.hs.geo.Ray(origin,self.mn.Vector3(0,-1,0))).hits
                      if int(h.object_id)!=int(obj.object_id)]
                hit=next((h for h in hits if float(h.point[1])<=lo[1]+.026),None)
                rows.append({'x':float(x),'z':float(z),'id':None if hit is None else int(hit.object_id),
                             'gap':None if hit is None else float(lo[1]-hit.point[1]),
                             'accepted':bool(hit is not None and int(hit.object_id) in self.layout['support_ids'][zone]
                                             and -.015<=float(lo[1]-hit.point[1])<=.06)})
        return {'verified':sum(r['accepted'] for r in rows)>=5,'rays':rows,'zone':zone,
                'official_upstream_predicate_modified':False,'scope':'declared new exercise released-support contract'}

    def outside_lift(self):
        p=self.actor(1).base_pos; r=self.layout['lift_region_xz']
        return not (r['min'][0]-.35<=p[0]<=r['max'][0]+.35 and r['min'][1]-.35<=p[2]<=r['max'][1]+.35)

    def stand(self):
        actor=self.actor(1); base=self.mn.Matrix4(actor.base_transformation)
        self.walk.reset(base); self.walk.calculate_stop_pose()
        calibrating=not hasattr(self,'human_render_floor_delta')
        if calibrating:
            from .native_family_pose import _named_links,_urdf_visual_boxes,_feet_geometry
            actor.set_joint_transform(list(self.walk.joint_pose),self.walk.obj_transform_offset,base);actor.update()
            geometry=_feet_geometry(actor,_named_links(actor),_urdf_visual_boxes(self.runtime['humanoid_urdf']))
            sole=min(float(row['min_world'][1]) for row in geometry)
            desired=float(self.floor_heights['lift_zone'])+.003
            self.human_render_floor_delta=desired-sole
            if not math.isfinite(self.human_render_floor_delta) or abs(self.human_render_floor_delta)>.40:
                raise RuntimeError('Initial native standing sole convention exceeds one bounded calibration')
            self.write('human_floor_convention.json',dict(profile='ONE_INITIAL_NATIVE_URDF_SOLE_TO_MEASURED_LIFT_FLOOR',
                original_geometry=geometry,original_lowest_visual_y=sole,desired_lowest_visual_y=desired,
                measured_floor_y=self.floor_heights['lift_zone'],world_vertical_offset=self.human_render_floor_delta,
                navmesh_base_position_unchanged=True,per_frame_recalibration=False,physical_contact_validated=False))
        self.apply_human_motion(list(self.walk.joint_pose),self.walk.obj_transform_offset,base)
        if calibrating:
            after=_feet_geometry(actor,_named_links(actor),_urdf_visual_boxes(self.runtime['humanoid_urdf']))
            actual=min(float(row['min_world'][1]) for row in after)
            errors=[]
            for a,b in zip(geometry,after):
                for field in ('min_world','max_world'):
                    expected=self.np.asarray(a[field])+self.np.asarray([0.,self.human_render_floor_delta,0.])
                    errors.append(float(self.np.max(self.np.abs(self.np.asarray(b[field])-expected))))
            accepted=abs(actual-desired)<=1e-5 and max(errors)<=1e-5
            self.write('human_floor_calibration_actual.json',dict(actual_geometry=after,actual_min_y=actual,
                expected_min_y=desired,world_shift_max_error=max(errors),accepted=accepted,
                installed_composition='root = base @ inverse(offset_transform_base) @ offset',
                threshold_unchanged=True,physical_contact_validated=False))
            if not accepted:raise RuntimeError('One initial world-vertical floor convention was not actually applied')

    def apply_human_motion(self,joints,offset,base):
        """Apply one fixed world-vertical render offset, keeping navmesh base."""
        actor=self.actor(1);base=self.mn.Matrix4(base)
        shift=self.mn.Matrix4.translation(self.mn.Vector3(0.,self.human_render_floor_delta,0.))
        rig_base=base@actor.offset_transform_base.inverted()
        corrected=rig_base.inverted()@shift@rig_base@offset
        actor.set_joint_transform(list(joints),corrected,base);actor.update()
        error=float(self.np.max(self.np.abs(self.np.asarray(actor.base_transformation)-self.np.asarray(base))))
        if not math.isfinite(error) or error>1e-5:raise RuntimeError('Render-floor convention changed navmesh base')

    def step(self):
        before=float(self.sim.get_world_time());self.sim.step_physics(self.dt)
        after=float(self.sim.get_world_time())
        row=measured_native_interval(before,after,self.dt)
        self.last_native_elapsed=row['native_elapsed_seconds']
        self.native_clock_samples.append(dict(row,control_tick=self.tick+1))
        self.tick+=1

    def actor_packet(self, uid):
        a=self.actor(uid); yaw=float(a.base_rot)
        return {'position':list(a.base_pos),'forward':[math.cos(yaw),0,-math.sin(yaw)],'body_height':1.3 if uid else .85}

    def capture_now(self, target=None):
        labels=[{'key':key,'label':key,'world_point':list(obj.translation)} for key,obj in self.items.items()]
        labels += [{'key':name,'label':name,'world_point':list(self.actor(uid).base_pos)} for uid,name in ((0,'robot'),(1,'human'))]
        def clear(eye, aim, actor_name):
            start=self.np.asarray(eye); delta=self.np.asarray(aim)-start; distance=float(self.np.linalg.norm(delta))
            if distance<1e-8:return False
            own=self.actor(0 if actor_name=='robot' else 1).sim_obj
            allowed={int(own.object_id)}|{int(x) for x in getattr(own,'link_object_ids',{})}
            hits=self.sim.cast_ray(self.hs.geo.Ray(self.mn.Vector3(eye),self.mn.Vector3(delta/distance))).hits
            return not any(float(h.ray_distance)<distance-.10 and int(h.object_id) not in allowed for h in hits)
        return self.capture_native(self.sim,robot=self.actor_packet(0),human=self.actor_packet(1),
            overhead=self.layout['overhead'],labels=labels,human_work_target=target,
            visualizers=self.visualizers,occlusion_test=clear)

    def close(self):
        for uid in (0,1):
            if self.grasp(uid).is_grasped:self.grasp(uid).desnap(force=True)
        self.env.env.close()
