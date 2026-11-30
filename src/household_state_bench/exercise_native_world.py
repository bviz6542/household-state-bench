"""Exercise-owned native world, exact asset imports and measured frame gates.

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


def validate_layout(layout):
    from .exercise_motion import rigid_inverse
    keys = {'schema_version', 'scene_id', 'scene_transform_rows', 'floor_y', 'actor_starts',
            'human_lift', 'human_next', 'robot_approaches', 'object_initials', 'destinations',
            'lift_region_xz', 'overhead', 'grip_anchors_mesh', 'support_ids'}
    if not isinstance(layout, dict) or set(layout) != keys or layout['scene_id'] != '102817140':
        raise ValueError('Explicit reviewed exercise layout schema/known house required')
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
    for row in layout['object_initials'].values(): pose(row)
    if set(layout['object_initials']) != {'barbell', 'yoga_block', 'hand_towel', 'yoga_mat'}:
        raise ValueError('Four exact initial object poses required')
    for zone in ('lift_zone', 'next_station', 'equipment_storage', 'linen_home', 'used_towel_home'):
        xyz(layout['robot_approaches'][zone])
        ids = layout['support_ids'][zone]
        if not isinstance(ids, list) or not ids or not all(type(x) is int for x in ids):
            raise ValueError('Freeze explicit observed native support IDs per zone')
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


class ExerciseWorld:
    def __init__(self, repo, runtime_path, layout_path, out, seed):
        import numpy as np
        import magnum as mn
        import habitat_sim as hs
        from .native_runtime_adapter import build_scene_survey_dataset, write_survey_dataset, initialize_native_scene
        from .family_visualization import capture_native_views
        from habitat.articulated_agent_controllers.humanoid_rearrange_controller import HumanoidRearrangeController
        self.np, self.mn, self.hs = np, mn, hs
        self.repo, self.out = Path(repo).resolve(), Path(out).resolve()
        self.layout = validate_layout(json.loads(Path(layout_path).read_text(encoding='utf-8')))
        self.runtime = json.loads(Path(runtime_path).read_text(encoding='utf-8'))
        self.runtime.update(output=str(self.out), object_template_dirs=[])
        self.out.mkdir(parents=True, exist_ok=False)
        self.dt, self.tick, self.events, self.visualizers = .1, 0, [], {}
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
            'geometry_scaled':False,'model_runs':0,'physical_contact_forces_validated':False})
        with gzip.open(self.runtime['dataset'], 'rt', encoding='utf-8') as stream: source = json.load(stream)
        episode_id = 'survey_exercise_reference_'+str(seed)
        scaffold = build_scene_survey_dataset(source, '9502', episode_id)
        dataset = self.out/'empty_scene_scaffold.json.gz'; write_survey_dataset(dataset, scaffold)
        self.init_audit = {}
        self.env, _, _ = initialize_native_scene(self.runtime, dataset, episode_id, int(seed), self.out,
                                                  initialization_audit=self.init_audit)
        self.sim = self.env.sim; self.rom = self.sim.get_rigid_object_manager()
        self.items, self.frames, self.template_metadata, self.frame_diagnostics = {}, {}, {}, {}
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
        for uid, name in ((0,'robot'), (1,'human')):
            actor = self.actor(uid); row = self.layout['actor_starts'][name]
            actor.base_rot, actor.base_pos = float(row['yaw']), mn.Vector3(row['position']); actor.update()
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

    def calibrate_mesh_frame(self, key):
        from .exercise_motion import rigid_inverse
        obj = self.items[key]
        nodes = list(obj.visual_scene_nodes)
        if not nodes: raise RuntimeError('No actual native render nodes for '+key)
        def absolute(node):
            value = node.absolute_transformation
            return value() if callable(value) else value
        body = self.np.asarray(self.matrix_rows(obj.transformation))
        relatives = [rigid_inverse(body) @ self.np.asarray(self.matrix_rows(absolute(node))) for node in nodes]
        bb = obj.root_scene_node.cumulative_bb
        self.frame_diagnostics[key]={'native_object_id':int(obj.object_id),'body_world_rows':body.tolist(),
            'all_visual_body_from_node_rows':[x.tolist()for x in relatives],
            'native_root_aabb_min':list(bb.min),'native_root_aabb_max':list(bb.max),
            'template_attributes':self.template_metadata[key],'calibration_status':'OBSERVED_NOT_YET_ACCEPTED'}
        self.write('template_frame_diagnostics.json',self.frame_diagnostics)
        # The retained mesh nodes are pretransformed raw geometry. A divergent
        # child transform requires a separately reviewed mapping, never guessing.
        if any(not self.np.allclose(x, relatives[0], atol=1e-6) for x in relatives):
            raise RuntimeError('Multiple native mesh-node frames need explicit calibration: '+key)
        rigid_inverse(relatives[0])
        if key=='barbell':
            from .exercise_motion import transform_points
            corners=self.np.asarray([[x,y,z]for x in (-.225,.225)for y in (0.,.45)for z in (-1.1,1.1)])
            mapped=transform_points(relatives[0],corners)
            if not self.np.allclose(self.np.min(mapped,0),list(bb.min),atol=.004) or \
               not self.np.allclose(self.np.max(mapped,0),list(bb.max),atol=.004):
                raise RuntimeError('Actual imported2.2m bar bounds disagree with measured body/mesh frame')
        self.frame_diagnostics[key]['calibration_status']='FRAME_AND_RETAINED_BAR_BOUNDS_ACCEPTED'
        self.write('template_frame_diagnostics.json',self.frame_diagnostics)
        return {'body_from_mesh_rows':relatives[0].tolist(),'render_nodes':len(nodes),
                'native_root_aabb_min':list(bb.min),'native_root_aabb_max':list(bb.max),
                'collision_shape_aabb':{'min':list(obj.collision_shape_aabb.min),'max':list(obj.collision_shape_aabb.max)}
                    if hasattr(obj,'collision_shape_aabb')else 'API_UNAVAILABLE_NOT_INFERRED',
                'template_attributes':self.template_metadata[key],
                'native_com':list(obj.com) if hasattr(obj,'com') else 'API_UNAVAILABLE',
                'template_config_preserved':True,'scale_or_COM_override':False,
                'native_object_id':int(obj.object_id), 'frame_verified':True}

    def set_pose(self, key, pose):
        q = pose['rotation_xyzw']; obj = self.items[key]
        obj.rotation = self.mn.Quaternion(self.mn.Vector3(q[:3]), float(q[3]))
        obj.translation = self.mn.Vector3(pose['position'])

    def object_packet(self, key):
        obj = self.items[key]; low, high = self.world_bounds(key)
        return {'native_id':int(obj.object_id),'position':list(obj.translation),
                'rotation_xyzw':list(obj.rotation.vector)+[float(obj.rotation.scalar)],
                'min_world':low.tolist(),'max_world':high.tolist(),'held_by':self.holder(key)}

    def world_bounds(self, key):
        obj = self.items[key]; bb = obj.root_scene_node.cumulative_bb
        points = [self.np.asarray(obj.transformation.transform_point(self.mn.Vector3(x,y,z)))
                  for x in (bb.min.x,bb.max.x) for y in (bb.min.y,bb.max.y) for z in (bb.min.z,bb.max.z)]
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
        actor.set_joint_transform(list(self.walk.joint_pose),self.walk.obj_transform_offset,base);actor.update()

    def step(self):
        before=float(self.sim.get_world_time());self.sim.step_physics(self.dt)
        after=float(self.sim.get_world_time())
        if abs(after-before-self.dt)>.002:raise RuntimeError('Native control clock differs from declared dt')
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
