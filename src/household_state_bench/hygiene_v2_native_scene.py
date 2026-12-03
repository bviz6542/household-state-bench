"""Explicit V2 static scene/full-world initializer; importing creates no SDK/Env.

The constructor is invoked only by the ROOT-owned frozen native child. It never
starts a model, acquires a second GPU lease, steps care, searches a placement or
changes an old frozen source. Geometry survey mode can author static fixtures
and the nine initial tools, but deliberately cannot invent a mattress/head
direction or qualify the full task. The ROOT caller closes the owned world in
its finally path, including after a partial initializer failure.
"""
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil

from .hygiene_task_world import (HygieneTaskWorld, numeric_json, camera_ray_clear,
                                 measured_frame_timeline)
from .hygiene_native_world import HygieneWorld
from .hygiene_v2_layout import (resolve_fixture_poses, resolve_layout,
                               resolve_nonbed_initial_layout, validate_layout_contract)
from .hygiene_v2_workflow import ITEMS, MAP, EveningCareWorkflow

PROFILE = 'hygiene_evening_v2_native_scene_v1'
SURVEY_STATUS = 'BED_GEOMETRY_REVIEW_REQUIRED_NOT_FULL_SCENE'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_pin(row):
    if not isinstance(row, dict) or not {'path', 'sha256'} <= set(row):
        raise ValueError('Explicit file path and SHA required')
    path = Path(row['path']).resolve()
    if _sha(path) != row['sha256']:
        raise ValueError('Pinned input bytes differ: '+str(path))
    return json.loads(path.read_text(encoding='utf-8'))


def asset_rows(inventory):
    """Keep actual source roots/bytes and a separate unchanged mirror instance."""
    rows = {}
    for row in inventory['reused_assets'] + inventory['generated_assets']:
        key = row['id']
        if key in rows:
            raise ValueError('Duplicate inventory ID: '+key)
        rows[key] = copy.deepcopy(row)
    for alias in inventory.get('reused_instance_bindings', []):
        key, parent = alias['instance_id'], alias['template_asset_id']
        if key in rows or parent not in rows:
            raise ValueError('Missing/duplicate reused template instance')
        row = copy.deepcopy(rows[parent])
        if row['mesh_sha256'] != alias['source_mesh_sha256'] or row['config_sha256'] != alias['source_config_sha256']:
            raise ValueError('Reused instance altered original mesh/config')
        row['id'] = key; row['unchanged_template_id'] = parent; rows[key] = row
    if not set(ITEMS) <= set(rows) or inventory.get('logical_movable_count') != 9:
        raise ValueError('Actual nine movable asset definitions required')
    return rows


def validate_scene_inputs(repo, plan, geometry_survey_mode):
    """CPU file/pin gate only; no simulator/model constructors or SDK imports."""
    repo = Path(repo).resolve()
    if plan.get('profile') != PROFILE or plan.get('physical_gpu') != 0:
        raise ValueError('Explicit V2 profile and physical GPU0 required')
    if plan.get('geometry_survey_mode') is not bool(geometry_survey_mode):
        raise ValueError('CLI/plan geometry scope differs')
    if geometry_survey_mode and plan.get('mode') not in ('component', 'reference'):
        raise ValueError('Geometry survey never runs a model')
    if not geometry_survey_mode and plan.get('mode') not in ('reference', 'qwen'):
        raise ValueError('Full scene requires an explicit reference/model mode')
    if not plan.get('source_sha256'):
        raise ValueError('Pinned repository source closure required')
    for rel, digest in plan['source_sha256'].items():
        p = (repo/rel).resolve()
        if not p.is_relative_to(repo) or _sha(p) != digest:
            raise ValueError('Source changed or escaped repository: '+rel)
    docs = {name:_read_pin(plan[name]) for name in ('runtime', 'layout', 'object_locations', 'asset_inventory')}
    validate_layout_contract(docs['layout'], docs['object_locations'])
    docs['descriptor_metadata'] = _read_pin(plan['descriptor_proof']['metadata'])
    docs['descriptor_launch'] = _read_pin(plan['descriptor_proof']['parent_launch'])
    if _sha(plan['predicate_source']['path']) != plan['predicate_source']['sha256']:
        raise ValueError('Predicate source pin changed')
    rows = asset_rows(docs['asset_inventory'])
    needed = set(ITEMS) | set(docs['layout']['fixture_declarations'])
    for key in needed:
        row = rows[key]
        root = repo if row['root'] == 'repository' else Path(docs['runtime']['upstream_handoff_root'])
        for field, digest in (('mesh', 'mesh_sha256'), ('object_config', 'config_sha256'),
                              ('collision_mesh', 'collision_sha256')):
            if field in row and row.get(field):
                p = (root/row[field]).resolve()
                if not p.is_relative_to(root.resolve()) or _sha(p) != row[digest]:
                    raise ValueError('Actual asset path/bytes differ: '+key+':'+field)
    if set(plan.get('actor_initial_yaw_radians', {})) != {'0', '1'}:
        raise ValueError('Explicit initial yaw for both actors required')
    if 'overhead' not in plan or set(plan.get('geometry_survey_camera_offsets_m', {})) != {'overhead', 'side'}:
        raise ValueError('Explicit whole-scene and fixed geometry cameras required')
    if not geometry_survey_mode and 'bed_geometry_proof' not in plan:
        raise ValueError('Full world requires reviewed actual bed geometry; no COM default')
    docs['asset_rows'] = rows
    return docs


def reviewed_bed_evidence(raw, proof):
    """Bind a reviewed declaration to current bed reads; do not infer its head."""
    if proof.get('status') != 'REVIEWED_BED_GEOMETRY_FOR_V2_INITIAL_AUTHORING' or proof.get('reviewed_surface_not_body_COM') is not True:
        raise ValueError('Actual bed geometry review required before full scene')
    if proof.get('scene_id') != '102817140' or proof.get('bed_handle') != raw['handle']:
        raise ValueError('Bed proof belongs to another scene/object')
    for name in ('world_transform_rows', 'actual_world_bounds_min', 'actual_world_bounds_max'):
        a, b = raw[name], proof[name]
        aa = [v for r in a for v in r] if name.endswith('rows') else a
        bb = [v for r in b for v in r] if name.endswith('rows') else b
        if len(aa) != len(bb) or any(not math.isfinite(float(x)) or abs(float(x)-float(y)) > 1e-5 for x,y in zip(aa,bb)):
            raise ValueError('Current bed readback differs from reviewed geometry')
    geometry = copy.deepcopy(proof['bed_geometry'])
    point = raw['center_support_ray'].get('first_named_upward_hit_world_m')
    if point is None or any(abs(float(x)-float(y)) > 1e-5 for x,y in zip(point, geometry['mattress_support_world_m'])):
        raise ValueError('Current center support ray differs from reviewed surface')
    hits=raw['center_support_ray'].get('hits',[])
    valid=bool(hits) and all(type(h.get('distance')) in (int,float) and math.isfinite(h['distance']) and
        h['distance']>=0 and len(h.get('normal',[]))==3 and len(h.get('point_world_m',[]))==3 and
        all(type(v) in (int,float) and math.isfinite(v) for v in h['normal']+h['point_world_m']) for h in hits)
    nearest=min(h['distance'] for h in hits) if valid else None
    front=[h for h in hits if abs(h['distance']-nearest)<=1e-8] if valid else []
    if not front or not all(h['object_id']==raw['native_id'] and h['normal'][1]>.8 for h in front) or not any(
            all(abs(float(x)-float(y))<=1e-5 for x,y in zip(h['point_world_m'],point)) for h in front):
        raise ValueError('Current bed support must be the first unoccluded named upward hit')
    geometry.update(native_id=raw['native_id'], handle=raw['handle'], translation_world_m=raw['translation_world_m'])
    return geometry


def read_v2_native_range(value):
    """V2-only actual min/max reader; installed Range3D may lack is_empty.

    Positive finite ordered measurements need no nonexistent empty API. An
    explicit empty getter, when supplied, must remain literal and consistent.
    Inverse/nonfinite or point ranges without that authority stay unsupported.
    This does not change shared native_mesh_frames or historical frame evidence.
    """
    from .native_mesh_frames import _json_safe
    row=dict(available=False,classification='UNSUPPORTED')
    try:
        low,high=value.min,value.max
        low=low() if callable(low) else low;high=high() if callable(high) else high
        low=[float(v) for v in low];high=[float(v) for v in high]
        row.update(min=low,max=high)
        if len(low)!=3 or len(high)!=3:raise ValueError('Actual range is not xyz')
        finite=all(math.isfinite(v) for v in low+high)
        ordered=all(a<=b for a,b in zip(low,high));positive=any(a<b for a,b in zip(low,high))
        try:empty=value.is_empty
        except AttributeError:row['explicit_empty_API_available']=False;empty=None
        else:
            row['explicit_empty_API_available']=True;empty=empty() if callable(empty) else empty
            row['is_empty']=empty
            if type(empty) is not bool:raise ValueError('Explicit empty API must return literal bool')
        if empty is True:
            if ordered or any(math.isnan(v) for v in low+high):raise ValueError('Explicit empty contradicts actual bounds')
            row.update(available=True,classification='STRUCTURAL_EMPTY')
        else:
            if not finite or not ordered or not positive:
                raise ValueError('Actual range is nonfinite/inverse/point; no geometry or empty fallback')
            row.update(available=True,classification='GEOMETRY_BEARING')
    except (AttributeError,TypeError,ValueError,RuntimeError) as error:row['error']=repr(error)
    return _json_safe(row)


def read_current_native_world_bounds(obj, record_callback, logical_id=None):
    """Union actual owned root/link node boxes through their world transforms.

    Articulated scene links need not have geometry on the base root. A measured
    zero-point articulated transform node is recorded but contributes no points;
    actual positive owned link/visual geometry is still mandatory. Structural
    empty nodes contribute no points; missing/ambiguous/nonfinite measurements
    fail. No catalog/mesh-size/zero box is substituted for a native observation.
    Callback snapshots precede any propagated exception for per-object diagnosis.
    """
    from .geometry_inspection import transform
    from .native_mesh_frames import _json_safe, native_rows
    record=dict(logical_id=logical_id,native_id=int(obj.object_id),handle=obj.handle,
                python_type=type(obj).__module__+'.'+type(obj).__qualname__,
                status='BOUNDS_READ_STARTED',nodes=[],bounds_basis='CURRENT_OWNED_ROOT_LINK_AND_VISUAL_NODE_WORLD_UNION')
    def emit():record_callback(_json_safe(copy.deepcopy(record)))
    emit()
    points=[]
    def read_node(node,source,link=None,*,allow_zero_transform=False,visual_index=None):
        row=dict(source=source,link_id=link,visual_index=visual_index,status='READ_STARTED')
        record['nodes'].append(row);emit()
        box=node.cumulative_bb;box=box() if callable(box) else box
        row['cached_range_before']=read_v2_native_range(box);emit()
        compute=getattr(node,'compute_cumulative_bb',None)
        if not callable(compute):raise RuntimeError('Explicit native compute_cumulative_bb API unavailable; no cached fallback')
        row['compute_cumulative_bb_calls']=1
        row['computed_range']=read_v2_native_range(compute())
        after=node.cumulative_bb;after=after() if callable(after) else after
        row['cached_range_after']=read_v2_native_range(after)
        row['range']=copy.deepcopy(row['computed_range'])
        row['range_basis']='CURRENT_NATIVE_COMPUTE_CUMULATIVE_BB_RETURN_NOT_CACHED_GETTER'
        emit()
        matrix=node.absolute_transformation;matrix=matrix() if callable(matrix) else matrix
        row['world_transform_rows']=native_rows(matrix)
        if not all(math.isfinite(v) for r in row['world_transform_rows'] for v in r) or any(
                abs(row['world_transform_rows'][3][i]-(1. if i==3 else 0.))>1e-6 for i in range(4)):
            raise RuntimeError('Invalid actual native node world transform')
        if row['range']['classification']=='GEOMETRY_BEARING':
            low,high=row['range']['min'],row['range']['max']
            values=[transform([x,y,z],row['world_transform_rows'])
                    for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])]
            if not all(math.isfinite(v) for p in values for v in p):
                raise RuntimeError('Nonfinite native node transformed bounds')
            points.extend(values);row['transformed_corner_count']=len(values)
        elif row['range']['classification']!='STRUCTURAL_EMPTY':
            measured=row['computed_range']
            zero_transform=(allow_zero_transform and measured.get('explicit_empty_API_available') is False
                and measured.get('min')==[0.,0.,0.] and measured.get('max')==[0.,0.,0.])
            if not zero_transform:raise RuntimeError('Unsupported actual native node range: '+source)
            row.update(status='ZERO_POINT_ARTICULATED_TRANSFORM_SKIPPED_NOT_GEOMETRY',
                transformed_corner_count=0,zero_point_is_not_geometry_or_empty_proof=True,
                positive_owned_link_or_visual_geometry_still_required=True)
            emit();return
        row['status']='READ_COMPLETE';emit()
    try:
        getter=getattr(obj,'get_link_ids',None)
        if getter is not None:
            if not callable(getter) or not callable(getattr(obj,'get_link_scene_node',None)):
                raise RuntimeError('Actual articulated link-node accessors unavailable')
            declared=list(getter());record['declared_link_ids']=declared;emit()
            if any(type(i) is not int or i < -1 for i in declared) or len(declared)!=len(set(declared)):
                raise RuntimeError('Ambiguous native articulated link IDs')
            links=declared if -1 in declared else [-1]+declared
            record['link_ids_including_documented_base']=links;emit()
        read_node(obj.root_scene_node,'obj.root_scene_node',allow_zero_transform=getter is not None)
        if getter is not None:
            for link in links:read_node(obj.get_link_scene_node(link),'obj.get_link_scene_node',link,
                                       allow_zero_transform=True)
        # The installed documented property supplies only this object's owned
        # render-asset nodes, not arbitrary scene children or catalog geometry.
        visuals=getattr(obj,'visual_scene_nodes',None)
        if visuals is not None:
            if callable(visuals):raise RuntimeError('Actual visual_scene_nodes property expected')
            visuals=list(visuals);record['owned_visual_node_count']=len(visuals);emit()
            for index,node in enumerate(visuals):read_node(node,'obj.visual_scene_nodes',visual_index=index)
        if not points:raise RuntimeError('No actual geometry-bearing root or articulated link node')
        low=[min(p[i] for p in points) for i in range(3)];high=[max(p[i] for p in points) for i in range(3)]
        if not all(math.isfinite(v) for v in low+high) or any(a>b for a,b in zip(low,high)) or not any(a<b for a,b in zip(low,high)):
            raise RuntimeError('No finite positive actual native node union')
        record.update(status='BOUNDS_READ_COMPLETE',actual_world_bounds_min=low,actual_world_bounds_max=high,
                      geometry_corner_count=len(points),catalog_or_zero_fallback=False)
        emit();return low,high
    except BaseException as error:
        record.update(status='BOUNDS_READ_ERROR',error=repr(error),catalog_or_zero_fallback=False)
        emit();raise


class EveningCareWorld(HygieneTaskWorld):
    def __init__(self, repo, plan, out, geometry_survey_mode=True):
        # All paths/bytes, including the new scope, are checked before SDK import.
        if type(geometry_survey_mode) is not bool:raise ValueError('Explicit literal survey scope required')
        self.repo, self.out = Path(repo).resolve(), Path(out).resolve()
        self.plan = plan; self.geometry_survey_mode = bool(geometry_survey_mode)
        docs = validate_scene_inputs(self.repo, plan, self.geometry_survey_mode)
        self.out.mkdir(parents=True, exist_ok=False)
        self.tick, self.dt, self.events, self.visualizers = 0, .1, [], {}
        self.native_intervals=[]; self.native_clock_log=None; self.camera_ray_log=None
        self.items={}; self.fixtures={}; self.region={}; self.frame_bindings={}; self.frame_diagnostics={}
        self.authored_sources={}; self.support_rays={}; self.writer=None; self.frame_log=None
        self.frame_rows=[]; self.frame_count=0; self.flow=None; self.public_robot_feedback=[]
        self.component=self.geometry_survey_mode; self.profile=PROFILE; self.current_terminal_verified=False
        self.initialization_status='INITIALIZING_V2_STATIC_SCENE'; self.geometry_report={}
        self.rows=docs['asset_rows']; self.layout=docs['layout']; self.object_locations=docs['object_locations']
        self.runtime=docs['runtime']; self.runtime.update(output=str(self.out), object_template_dirs=[])
        self.video_name='hygiene_v2_'+('geometry_component' if self.geometry_survey_mode else plan['mode'])+'.mp4'
        self.write('runtime.json',self.runtime); self.write('layout.json',self.layout); self.write('task_plan.json',plan)
        for rel in plan['source_sha256']:
            p=self.out/'source_snapshot'/rel; p.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(self.repo/rel,p)
        (self.out/'frames').mkdir(); (self.out/'inputs').mkdir()
        import numpy as np
        import magnum as mn
        import habitat_sim as hs
        import habitat_sim.scene
        import imageio.v2 as imageio
        from .native_runtime_adapter import build_scene_survey_dataset,write_survey_dataset,initialize_native_scene
        from .native_mesh_frames import verify_loaded_descriptor_binding
        self.np,self.mn,self.hs,self.imageio=np,mn,hs,imageio
        self.mesh_frame_sdk_binding=verify_loaded_descriptor_binding(docs['descriptor_metadata'],docs['descriptor_launch'])
        self.write('loaded_mesh_frame_sdk_binding.json',self.mesh_frame_sdk_binding.records)
        self.font=next((p for d in ('/usr/share/fonts','/usr/local/share/fonts') for p in Path(d).rglob('*')
                       if p.suffix.lower() in ('.ttf','.otf','.ttc') and any(s in p.name.lower() for s in ('notosanscjk','notosanskr','nanum'))),None)
        with gzip.open(self.runtime['dataset'],'rt',encoding='utf-8') as f: source=json.load(f)
        episode='survey_evening_v2_'+str(plan['seed']); dataset=self.out/'empty_scene.json.gz'
        write_survey_dataset(dataset,build_scene_survey_dataset(source,'9502',episode)); self.init_audit={}
        self.env,_,_=initialize_native_scene(self.runtime,dataset,episode,plan['seed'],self.out,initialization_audit=self.init_audit)
        self.sim=self.env.sim; self.rom=self.sim.get_rigid_object_manager(); self.start_world_time=float(self.sim.get_world_time())
        from habitat_llm.agent.env.evaluation import predicate_wrappers
        if _sha(predicate_wrappers.__file__) != plan['predicate_source']['sha256']:
            raise RuntimeError('Actual loaded predicate source differs')
        self.pred=predicate_wrappers.SimBasedPredicates
        catalog=json.loads((self.repo/'benchmark/definitions/private_tasks.json').read_text(encoding='utf-8'))
        task=next(r for r in catalog if r['case_id']=='9502'); selected=set(self.layout['existing_context'])
        self.furniture={r['id']:self.lookup(r['handles'][0]) for r in task['locations'] if r['id'] in selected}
        if set(self.furniture) != selected: raise RuntimeError('Selected original scene furniture missing')
        self.furniture_evidence={}
        for key,obj in self.furniture.items():
            self.furniture_evidence[key]=self.native_identity(obj,logical_id=key)
            self.write('actual_furniture.json',self.furniture_evidence)
        self.write('actual_furniture.json',self.furniture_evidence)
        self.bed_raw=self.collect_bed_raw(); self.write('bed_geometry_raw.json',self.bed_raw)
        self.fixture_plan=resolve_fixture_poses(self.layout,self.furniture_evidence,self.floor_callback,self.surface_callback)
        self.write('initial_fixture_authoring_requests.json',self.fixture_plan)
        for key,row in self.fixture_plan['fixtures'].items():
            obj=self.spawn_initial(key,row['visual_bottom_center_world_m'],row['source_rotation_xyzw'])
            obj.motion_type=hs.physics.MotionType.STATIC; self.fixtures[key]=obj
        fixtures={k:self.native_identity(o) for k,o in self.fixtures.items()}
        self.write('actual_fixtures.json',fixtures)
        if self.geometry_survey_mode:
            resolved=resolve_nonbed_initial_layout(self.layout,self.object_locations,self.furniture_evidence,fixtures,
                                                  self.surface_callback,self.fixture_plan)
        else:
            proof=_read_pin(plan['bed_geometry_proof'])
            reviewed_raw=_read_pin(proof['source_raw_geometry'])
            if reviewed_raw['handle'] != self.bed_raw['handle'] or any(
                    reviewed_raw.get(k)!=proof.get(k) for k in
                    ('world_transform_rows','actual_world_bounds_min','actual_world_bounds_max')):
                raise RuntimeError('Reviewed raw geometry links another bed')
            self.furniture_evidence['bed_45']=reviewed_bed_evidence(self.bed_raw,proof)
            resolved=resolve_layout(self.layout,self.object_locations,self.furniture_evidence,fixtures,
                                    self.floor_callback,self.surface_callback,self.fixture_plan)
        self.resolved_layout=resolved; self.write('resolved_initial_layout.json',resolved)
        for key,row in resolved['regions'].items():
            parent=self.fixtures.get(row['parent_id']) or self.furniture[row['parent_id']]
            self.region[key]=dict(parent=parent,anchor=np.asarray(row['anchor_world_m'],dtype=float))
        self.initial_supports={}
        for key in ITEMS:
            row=resolved['initial_tools'][key]
            self.items[key]=self.spawn_initial(key,row['visual_bottom_center_world_m'],row['source_rotation_xyzw'])
            self.initial_supports[key]=row['region']
        self.flow=EveningCareWorkflow({k:int(o.object_id) for k,o in self.items.items()})
        self.head_link=self.named_links()['head']; self.work_center=np.asarray(self.furniture['table_37'].translation,dtype=float)
        self.initialize_actors(); self.floor_y=self.floor_at(self.actor(1).base_pos)
        self.layout_audit=self.audit_layout(); self.write('initial_layout_audit.json',self.layout_audit)
        fixture_audit=self.fixture_support_audit();self.write('fixture_support_audit.json',fixture_audit)
        if float(self.sim.get_world_time()) != self.start_world_time:
            raise RuntimeError('Static initialization advanced native time')
        self.capture_frame('STATIC_INITIALIZATION','geometry only' if self.geometry_survey_mode else 'observed idle')
        if self.geometry_survey_mode:
            self.capture_geometry_images()
            self.initialization_status=SURVEY_STATUS
        else:
            self.initialization_status='V2_INITIAL_SCENE_CONFIGURED_NOT_A_REFERENCE_RESULT'
        self.geometry_report=dict(status=self.initialization_status,scenario_id='after_work_hygiene_v2',
            seed=plan['seed'],native_time_seconds=float(self.sim.get_world_time()),tick=self.tick,
            bed_geometry_raw=self.bed_raw,static_initial_tool_count=len(self.items),fixture_count=len(self.fixtures),
            current_initial_supports=self.layout_audit,bed_geometry_review_required=self.geometry_survey_mode,
            full_scene_resolver_executed=not self.geometry_survey_mode,model_calls=0,transport_commands=0,work_commits=0,
            native_ready=False,task_success=False,all_actor_care_motors_executed=0,
            initial_actor_pose_assignments=2,initial_fixture_pose_assignments=len(self.fixtures),
            initial_tool_pose_assignments=len(self.items))
        self.write('geometry_survey_report.json',self.geometry_report)
        if not self.layout_audit['pass'] or not all(r['verified'] for r in fixture_audit.values()):
            self.initialization_status='V2_INITIAL_LAYOUT_UNSUPPORTED'
            self.geometry_report['status']=self.initialization_status
            self.write('geometry_survey_report.json',self.geometry_report)
            raise RuntimeError('New initial nine-tool/fixture support or overlap failed')

    def world_bounds(self,obj,logical_id=None):
        if not hasattr(self,'native_bounds_attempts'):self.native_bounds_attempts=[]
        index=len(self.native_bounds_attempts);self.native_bounds_attempts.append({})
        def snapshot(row):
            self.native_bounds_attempts[index]=row
        try:
            low,high=read_current_native_world_bounds(obj,snapshot,logical_id)
            return self.np.asarray(low,dtype=float),self.np.asarray(high,dtype=float)
        finally:
            # Keep every reader snapshot/exception prefix in memory, but write
            # the same final history once per query, including failed queries.
            self.write('native_bounds_attempts.json',self.native_bounds_attempts)

    def native_identity(self,obj,logical_id=None):
        from .native_mesh_frames import native_rows
        low,high=self.world_bounds(obj,logical_id=logical_id)
        return dict(native_id=int(obj.object_id),handle=obj.handle,translation_world_m=list(obj.translation),
                    world_transform_rows=native_rows(obj.transformation),actual_world_bounds_min=low.tolist(),
                    actual_world_bounds_max=high.tolist(),read_native_time_seconds=float(self.sim.get_world_time()))

    def floor_callback(self,x,z,purpose):
        snap=self.np.asarray(self.sim.pathfinder.snap_point(self.mn.Vector3(x,0.,z)),dtype=float)
        finite=bool(self.np.isfinite(snap).all())
        distance=float(self.np.linalg.norm(snap[[0,2]]-self.np.asarray([x,z]))) if finite else None
        accepted=finite and distance<=.04
        if not hasattr(self,'floor_queries'):self.floor_queries=[]
        self.floor_queries.append(dict(purpose=purpose,requested_world_m=[x,0.,z],
            actual_floor_snap=[float(v) if math.isfinite(float(v)) else None for v in snap],
            finite=finite,xz_distance_m=distance,maximum_xz_distance_m=.04,accepted=accepted,
            read_native_time_seconds=float(self.sim.get_world_time()),
            scope='CURRENT_SDK_NAVMESH_SNAP_NOT_ROUTE_OR_TASK_PROOF'))
        self.write('floor_queries.json',self.floor_queries)
        if not accepted:
            raise RuntimeError('Declared floor request is not on its actual nearby navmesh; no floor search')
        y=float(snap[1])
        return dict(height_y_world_m=y,purpose=purpose,sampled_xz_m=[x,z],actual_floor_snap=snap.tolist(),
                    read_native_time_seconds=float(self.sim.get_world_time()),
                    basis='CURRENT_SDK_NAVMESH_SNAP_Y_NOT_ROUTE_PROOF')

    def surface_callback(self,parent_id,x,z,purpose,declared_y):
        obj=self.fixtures.get(parent_id) or self.furniture[parent_id]
        ids={int(obj.object_id)}
        if hasattr(obj,'get_link_object_ids'):ids.update(int(v) for v in obj.get_link_object_ids())
        # A room-global Y=3 ray can begin above the ceiling and observe its
        # top instead of the local table. This is one explicit local query,
        # never a height search or a ray that discards a foreground hit.
        if declared_y is None:
            low,high=self.world_bounds(obj,logical_id=parent_id)
            expected_y=float(high[1]);clearance=.10
            height_basis='CURRENT_NAMED_PARENT_WORLD_BOUNDS_TOP'
            parent_bounds=dict(min=[float(v) for v in low],max=[float(v) for v in high])
        else:
            expected_y=float(declared_y);clearance=.05
            height_basis='EXPLICIT_DECLARED_SUPPORT_PLANE';parent_bounds=None
        tolerance=float(getattr(self,'layout',{}).get('declared_plane_disambiguation_m',.02))
        if not math.isfinite(expected_y) or not math.isfinite(tolerance) or tolerance<=0:
            raise ValueError('Finite explicit support plane and positive existing plane tolerance required')
        start_y=expected_y+clearance
        ray=self.hs.geo.Ray(self.mn.Vector3(x,start_y,z),self.mn.Vector3(0,-1,0))
        hits=self.sim.cast_ray(ray).hits
        raw=[dict(object_id=int(h.object_id),point_world_m=list(h.point),normal=list(h.normal),distance=float(h.ray_distance)) for h in hits]
        # No hit is ignored: a named plane hidden below a closer foreign object
        # is not an available placement surface. Preserve rejection rays too.
        valid=bool(raw) and all(math.isfinite(h['distance']) and h['distance']>=0 and
            all(math.isfinite(float(v)) for v in h['point_world_m']+h['normal']) for h in raw)
        ordered=sorted(raw,key=lambda h:h['distance']) if valid else []
        first=ordered[0] if ordered else None
        nearest=[h for h in ordered if abs(h['distance']-first['distance'])<=1e-8] if first else []
        named_upward=bool(nearest) and all(h['object_id'] in ids and h['normal'][1]>.8 for h in nearest)
        plane_match=bool(first) and abs(float(first['point_world_m'][1])-expected_y)<=tolerance
        accepted=bool(named_upward and plane_match)
        record=dict(parent_id=parent_id,sampled_xz_m=[x,z],ray_start_world_m=[x,start_y,z],ray_hits=raw,
                    ordered_hit_object_ids=[h['object_id'] for h in ordered],excluded_hit_ids=[],
                    first_hit=first,accepted=accepted,purpose=purpose,
                    read_native_time_seconds=float(self.sim.get_world_time()),
                    query_profile='ONE_LOCAL_NAMED_SUPPORT_RAY_V2',expected_support_y_world_m=expected_y,
                    query_height_basis=height_basis,parent_current_world_bounds=parent_bounds,
                    origin_clearance_m=clearance,plane_height_tolerance_m=tolerance,
                    first_named_upward_hit=named_upward,first_hit_matches_expected_plane=plane_match,
                    declared_plane_is_not_search=True,query_count=1,
                    scope='First unexcluded hit below this local origin, not global overhead clearance')
        if not hasattr(self,'support_rays'):self.support_rays={}
        self.support_rays[purpose]=record
        if hasattr(self,'out'):self.write('support_surface_rays.json',self.support_rays)
        if not named_upward:raise RuntimeError('First unexcluded hit is not current named-parent upward support: '+purpose)
        if not plane_match:raise RuntimeError('Named-parent support differs from measured/declared plane height: '+purpose)
        return dict(record,height_y_world_m=float(first['point_world_m'][1]),support_native_ids=[first['object_id']])

    def collect_bed_raw(self):
        bed=self.furniture['bed_45'];raw=self.native_identity(bed)
        x,z=float(bed.translation[0]),float(bed.translation[2]);top=raw['actual_world_bounds_max'][1]+.10
        hits=self.sim.cast_ray(self.hs.geo.Ray(self.mn.Vector3(x,top,z),self.mn.Vector3(0,-1,0))).hits
        matches=[h for h in hits if int(h.object_id)==int(bed.object_id) and float(h.normal[1])>.8]
        raw.update(scene_id='102817140',object_id='bed_45',status='RAW_BED_GEOMETRY_NOT_REVIEWED',
            center_support_ray=dict(start_world_m=[x,top,z],direction_world=[0,-1,0],query_count=1,
                hits=[dict(object_id=int(h.object_id),point_world_m=list(h.point),normal=list(h.normal),distance=float(h.ray_distance)) for h in hits],
                first_named_upward_hit_world_m=list(matches[0].point) if matches else None),
            head_direction_world=None,mattress_usable_world_bounds=None,
            body_COM_is_not_mattress_surface=True,review_required=True)
        return raw

    def initialize_actors(self):
        rows=[]
        for uid in (0,1):
            offset=self.np.asarray(self.layout['station_approach_offsets_world_m']['basin'][str(uid)],dtype=float)
            point=self.work_center+offset;point[1]=self.floor_at(point)
            snap=self.np.asarray(self.sim.pathfinder.snap_point(self.mn.Vector3(point)),dtype=float)
            if not self.np.isfinite(snap).all() or self.np.linalg.norm(snap[[0,2]]-point[[0,2]])>.04:
                raise RuntimeError('Declared initial actor floor point is unsupported; no start search')
            actor=self.actor(uid);actor.base_rot=float(self.plan['actor_initial_yaw_radians'][str(uid)])
            actor.base_pos=self.mn.Vector3(snap);actor.update()
            rows.append(dict(uid=uid,declared_floor_request=point.tolist(),native_floor_snap=snap.tolist(),
                             actual_base_world=list(actor.base_pos),initial_authoring_not_transport=True))
        self.write('initial_actor_authoring.json',rows)

    def region_target(self,key,region):
        if region=='human_worn_semantic':raise RuntimeError('Worn representation is not a physical support point')
        return self.region[region]['anchor'].copy()

    def support_evidence(self,key,region):
        if region=='human_worn_semantic':
            return dict(verified=False,requires_separate_visual_dressing_adapter=True,not_a_physical_support=True)
        row=super().support_evidence(key,region)
        if region=='used_towel_receiver':
            from .geometry_inspection import transform
            A=self.authored_sources['open_laundry_hamper'];low,high=self.world_bounds(self.items[key])
            source_low=[-.185,.055,-.16];source_high=[.185,.60,.16]
            points=[transform([x,y,z],A) for x in (source_low[0],source_high[0])
                    for y in (source_low[1],source_high[1]) for z in (source_low[2],source_high[2])]
            inner_low=self.np.min(points,axis=0);inner_high=self.np.max(points,axis=0)
            inside=bool(self.np.all(low>=inner_low-.002) and self.np.all(high<=inner_high+.002))
            bottom=abs(float(low[1]-inner_low[1]))<=.02
            row.update(inside_inner_bounds=inside,inner_bottom_supported_range=bottom,
                       current_object_bounds_min=low.tolist(),current_object_bounds_max=high.tolist(),
                       inner_bounds_min=inner_low.tolist(),inner_bounds_max=inner_high.tolist(),
                       rim_release_is_not_inside_success=True)
            row['verified']=bool(row['verified'] and inside and bottom)
        return row

    def fixture_support_audit(self):
        rows={}
        for key,obj in self.fixtures.items():
            declaration=self.layout['fixture_declarations'][key];low,high=self.world_bounds(obj)
            if declaration['kind']=='floor':
                floor=self.floor_at(obj.translation);gap=float(low[1]-floor)
                record=dict(verified=-.005<=gap<=.02,floor_y=floor,bottom_gap_m=gap)
            else:
                parent=self.fixtures.get(declaration['parent_id']) or self.furniture[declaration['parent_id']]
                value=self.pred.is_on_top(self.sim,[obj.handle],[parent.handle])
                if type(value.is_satisfied) is not bool:raise RuntimeError('Literal fixture support bool required')
                record=dict(verified=value.is_satisfied,parent_id=declaration['parent_id'],predicate_info=value.info)
            record.update(native_id=int(obj.object_id),bounds_min=low.tolist(),bounds_max=high.tolist(),physical_contact_validated=False)
            rows[key]=record
        return rows

    def audit_layout(self):
        # Reuse original current support/AABB overlap check, with V2 region_target.
        return HygieneWorld.audit_layout(self)

    def capture_geometry_images(self):
        from .family_visualization import capture_native_views
        folder=self.out/'geometry_images';folder.mkdir(exist_ok=False)
        before=float(self.sim.get_world_time());low=self.np.asarray(self.bed_raw['actual_world_bounds_min']);high=self.np.asarray(self.bed_raw['actual_world_bounds_max']);center=(low+high)/2
        def actor(uid):
            a=self.actor(uid);yaw=float(a.base_rot);return dict(position=list(a.base_pos),forward=[math.cos(yaw),0,-math.sin(yaw)])
        records=[]
        for name,offset in self.plan['geometry_survey_camera_offsets_m'].items():
            v=self.np.asarray(offset,dtype=float)
            if v.shape!=(3,) or not self.np.isfinite(v).all():raise ValueError('Finite fixed bed camera offset required')
            views=capture_native_views(self.sim,robot=actor(0),human=actor(1),
                overhead=dict(eye=(center+v).tolist(),target=center.tolist()),labels=[],
                human_work_target=self.head_point().tolist(),visualizers={})
            path=folder/('bed_'+name+'.png');views['frames']['bird'].save(path,compress_level=1)
            records.append(dict(view=name,path=path.name,sha256=_sha(path),cameras=views['cameras'],
                                native_time_seconds=before,diagnostic_only_not_model_input=True))
        if float(self.sim.get_world_time()) != before:raise RuntimeError('Geometry capture advanced native time')
        self.write('geometry_images/metadata.json',dict(status='FIXED_RAW_BED_CAMERAS_NOT_POSE_VALIDATION',images=records))

    def capture_frame(self,action='WAIT',phase=None):
        from .family_visualization import capture_native_views,compose_frame
        from .hygiene_v2_protocol import export_inputs
        self.ensure_recorder();before=float(self.sim.get_world_time())
        if self.tick!=self.frame_count:raise RuntimeError('Never duplicate or skip a native frame')
        def actor(uid):
            a=self.actor(uid);yaw=float(a.base_rot);return dict(position=list(a.base_pos),forward=[math.cos(yaw),0,-math.sin(yaw)])
        center=getattr(self,'work_center',self.np.asarray(self.actor(1).base_pos,dtype=float))
        overhead=self.plan.get('overhead',dict(eye=(center+self.np.asarray([-2.8,5.5,2.8])).tolist(),target=(center+self.np.asarray([.1,.1,0])).tolist()))
        labels=[dict(key=k,label=k,world_point=list(v.translation)) for k,v in dict(self.fixtures,**self.items).items()]
        labels += [dict(key=k,label=k,world_point=v['anchor'].tolist()) for k,v in self.region.items()]
        labels += [dict(key=k,label=k,world_point=list(self.actor(uid).base_pos)) for uid,k in ((0,'robot'),(1,'human'))]
        from .hygiene_task_visuals import current_head_hand_camera,viewer_views
        framing=current_head_hand_camera(self.head_point(),[self.actor(1).ee_transform(i).translation for i in (0,1)])
        target=framing['shared_camera_anchor_world']
        ray_records=[]
        def clear(eye,aim,actor_name):
            delta=self.np.asarray(aim,dtype=float)-self.np.asarray(eye,dtype=float);distance=float(self.np.linalg.norm(delta))
            own=self.actor(0 if actor_name=='robot' else 1).sim_obj
            allowed={int(own.object_id)}|{int(x) for x in getattr(own,'link_object_ids',{})}
            if distance<1e-8:return False
            hits=self.sim.cast_ray(self.hs.geo.Ray(self.mn.Vector3(eye),self.mn.Vector3(delta/distance))).hits
            raw=[dict(object_id=int(h.object_id),ray_distance=float(h.ray_distance)) for h in hits]
            accepted=camera_ray_clear(distance,raw,allowed)
            ray_records.append(dict(actor=actor_name,eye=list(eye),target=list(aim),ray_length_m=distance,
                current_actor_allowed_ids=sorted(allowed),hits=raw,clear=accepted))
            return accepted
        views=capture_native_views(self.sim,robot=actor(0),human=actor(1),overhead=overhead,labels=labels,human_work_target=target,visualizers=self.visualizers,occlusion_test=clear)
        self.visualizers=views['visualizers']
        if float(self.sim.get_world_time())!=before:raise RuntimeError('Capture changed native time')
        if self.camera_ray_log is None:self.camera_ray_log=(self.out/'camera_visibility_rays.jsonl').open('x',encoding='utf-8')
        self.camera_ray_log.write(json.dumps(numeric_json(dict(tick=self.tick,native_time_seconds=before,camera_profile='hygiene_v2_same_tick_current_head_hand_v1',
            selected={k:dict(candidate=v.get('candidate'),clear=v.get('clear'),visibility_attempts=v.get('visibility_attempts')) for k,v in views['cameras'].items()},checks=ray_records,human_framing=framing)))+'\n');self.camera_ray_log.flush()
        current=dict(tick=self.tick,native_time_seconds=before,robot_action=action,human_action=phase or 'observed idle',captions=[])
        folder=self.out/'inputs'/('%06d'%self.tick);raw=export_inputs(folder,views,current,condition=self.plan['observation_condition'],
            bed_rest_profile=self.plan.get('bed_rest_profile'))
        viewer=copy.deepcopy(current);viewer['captions']=['Authored kinematic care motion; no fluid/skin/oral/force proof.',
            'Observed work ACKs: '+', '.join(sorted(self.flow.completed)) if self.flow else 'INITIALIZATION INCOMPLETE']
        viewer_mode='model_evaluation' if self.plan['mode']=='qwen' and not self.geometry_survey_mode else 'scripted_reference'
        title='After-work hygiene V2 | '+('QWEN27B' if viewer_mode=='model_evaluation' else 'SCRIPTED REFERENCE')
        shown=dict(views);shown['projected_labels']=[r for r in views.get('projected_labels',[]) if r.get('key') in set(ITEMS)|{'human','robot','basin_fixture','dry_vanity_table','open_laundry_hamper'}]
        frame=compose_frame(shown,viewer,title=title,font_path=self.font,mode=viewer_mode)
        if self.geometry_survey_mode:
            from PIL import ImageDraw,ImageFont
            draw=ImageDraw.Draw(frame);draw.rectangle((0,0,frame.width,34),fill=(11,25,30))
            font=ImageFont.truetype(str(self.font),24) if self.font else ImageFont.load_default()
            draw.text((16,6),'After-work hygiene V2 | COMPONENT GEOMETRY SURVEY | NO TASK / MODEL',fill=(225,235,238),font=font)
        image=self.out/'frames'/('%06d.png'%self.tick);frame.save(image,compress_level=1);self.writer.append_data(self.np.asarray(frame))
        row=dict(tick=self.tick,native_time_seconds=before,frame_index=self.frame_count,capture_time_before=before,capture_time_after=before,
            cameras=views['cameras'],model_images=raw['model_images'],input_metadata_sha256=hashlib.sha256((folder/'metadata.json').read_bytes()).hexdigest(),
            prompt_sha256=raw['hashes']['prompt.txt'],viewer_png_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),same_native_state_three_images=True,model_input_is_viewer_frame=False,final_hold=False)
        self.frame_rows.append(row);self.frame_log.write(json.dumps(numeric_json(row))+'\n');self.frame_log.flush();self.frame_count+=1

    def close(self):
        errors=[];had_writer=getattr(self,'writer',None) is not None
        for name in ('writer','frame_log','native_clock_log','camera_ray_log'):
            try:
                value=getattr(self,name,None)
                if value is not None:value.close()
            except BaseException as error:errors.append(dict(stage=name,error=repr(error)))
        try:self.write('native_step_clock.json',dict(clock_profile='hygiene_measured_native_intervals_v3',intervals=self.native_intervals))
        except BaseException as error:errors.append(dict(stage='native_clock_write',error=repr(error)))
        receipt=HygieneWorld.close(self);receipt['errors'].extend(errors)
        if had_writer:
            try:
                timeline=measured_frame_timeline(self.frame_rows,self.native_intervals,self.tick)
                files=validate_v2_frame_files(self.out,self.frame_rows,self.plan['observation_condition'])
                reader=self.imageio.get_reader(str(self.out/self.video_name))
                try:decoded=sum(1 for _ in reader)
                finally:reader.close()
                if decoded!=self.frame_count:raise RuntimeError('Full encoded/source frame count differs')
                self.write('video_receipt.json',dict(encoded_frames=decoded,source_frames=self.frame_count,
                    video=self.video_name,sha256=_sha(self.out/self.video_name),uncut_tick_sequence=True,
                    model_result=self.plan['mode']=='qwen' and not self.geometry_survey_mode,
                    component_only=self.geometry_survey_mode,current_terminal_verified=bool(self.current_terminal_verified and not self.geometry_survey_mode),
                    timeline=timeline,raw_input_files=files,native_ready=False))
            except BaseException as error:receipt['errors'].append(dict(stage='full_video_check',error=repr(error)))
        self.write('owned_cleanup.json',receipt)
        return receipt


def validate_v2_frame_files(out,rows,condition):
    """Check supplied saved files, not model/encoder/visibility computations."""
    out=Path(out);count=0
    expected=['bird.png' if condition=='raw_vision' else 'model_bird.png','human.png','robot.png']
    for row in rows:
        folder=out/'inputs'/('%06d'%row['tick']);metadata=folder/'metadata.json'
        if _sha(metadata)!=row['input_metadata_sha256']:raise ValueError('Saved metadata changed')
        value=json.loads(metadata.read_text(encoding='utf-8'))
        if value['model_images']!=expected or row['model_images']!=expected or value['condition']!=condition:
            raise ValueError('Exact three model views/condition required')
        if value.get('contains_private_future') is not False or value.get('viewer_overlay_is_model_input') is not False:
            raise ValueError('Current input/private boundary differs')
        if value['tick']!=row['tick'] or value['native_time_seconds']!=row['native_time_seconds']:
            raise ValueError('Saved input belongs to another native tick')
        if not set(expected+['prompt.txt'])<=set(value['hashes']):raise ValueError('Input hash inventory incomplete')
        for name,digest in value['hashes'].items():
            p=(folder/name).resolve()
            if not p.is_relative_to(folder.resolve()) or _sha(p)!=digest:raise ValueError('Raw input bytes/path changed')
            count+=1
        if _sha(out/'frames'/('%06d.png'%row['tick']))!=row['viewer_png_sha256']:
            raise ValueError('Saved original viewer frame changed')
    return dict(raw_input_files_rehashed=count,viewer_sources_rehashed=len(rows),scope='Saved bytes only')

