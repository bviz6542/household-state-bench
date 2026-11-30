"""Explicit hygiene-owned native scene/probe; no imports create an environment.

The component probe is not a household rollout. Full-reference navigation and
all actor transfers must use separate recorded controller operations.
"""
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil


def in_declared_region(center,anchor,tolerance):
    if type(tolerance) not in (int,float) or not math.isfinite(tolerance) or not .005<=tolerance<=.10:
        raise ValueError('Declare a fixed 0.005..0.10 m target-region tolerance')
    if len(center)!=3 or len(anchor)!=3 or not all(math.isfinite(float(x)) for x in list(center)+list(anchor)):
        raise ValueError('Finite measured world center/anchor required')
    distance=math.hypot(float(center[0])-float(anchor[0]),float(center[2])-float(anchor[2]))
    return distance<=tolerance,distance


class HygieneWorld:
    def __init__(self, repo, runtime_path, layout_path, out, seed, *, component=False, frozen=None):
        self.repo,self.out=Path(repo).resolve(),Path(out).resolve()
        self.out.mkdir(parents=True,exist_ok=False)
        self.events=[]
        if frozen:
            self.write('execution_freeze.json',frozen)
            for rel in frozen['plan']['source_sha256']:
                target=self.out/'source_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(self.repo/rel,target)
        import numpy as np
        import magnum as mn
        import habitat_sim as hs
        import habitat_sim.scene  # Explicit selected module for pre-Env byte matching.
        from .native_runtime_adapter import build_scene_survey_dataset, write_survey_dataset, initialize_native_scene
        from .family_visualization import capture_native_views, compose_frame
        from .hygiene_workflow import ITEMS, MAP, HygieneWorkflow
        from .native_mesh_frames import verify_loaded_descriptor_binding
        if not frozen:raise ValueError('Exact reviewed SDK metadata/actual-parent-exit freeze required')
        plan=frozen['plan']
        api_docs={}
        for key in ('mesh_frame_api_metadata','mesh_frame_api_launch'):
            raw=Path(plan[key]).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=plan[key+'_sha256']:raise ValueError('Descriptor raw-file pin changed before SDK use')
            (self.out/(key+'.json')).write_bytes(raw);api_docs[key]=json.loads(raw)
        api_metadata=api_docs['mesh_frame_api_metadata'];api_launch=api_docs['mesh_frame_api_launch']
        self.mesh_frame_sdk_binding=verify_loaded_descriptor_binding(api_metadata,api_launch)
        self.write('loaded_mesh_frame_sdk_binding.json',self.mesh_frame_sdk_binding.records)
        (self.out/'frames').mkdir();(self.out/'inputs').mkdir()
        self.np,self.mn,self.hs=np,mn,hs;self.tick=0;self.dt=.1;self.events=[];self.visualizers={}
        self.capture,self.compose=capture_native_views,compose_frame
        self.layout=json.loads(Path(layout_path).read_text(encoding='utf-8'))
        if self.layout.get('stage')!='REVIEWED_LAYOUT_CANDIDATE':raise ValueError('Explicit reviewed layout required')
        self.runtime=json.loads(Path(runtime_path).read_text(encoding='utf-8'))
        self.runtime['output']=str(self.out);self.runtime['object_template_dirs']=[]
        self.write('runtime.json',self.runtime);self.write('layout.json',self.layout)
        with gzip.open(self.runtime['dataset'],'rt',encoding='utf-8') as f:source=json.load(f)
        episode='survey_hygiene_'+str(seed)
        scaffold=build_scene_survey_dataset(source,str(self.layout['source_episode_id']),episode)
        dataset=self.out/'empty_scene.json.gz';write_survey_dataset(dataset,scaffold)
        self.init_audit={}
        self.env,_,_=initialize_native_scene(self.runtime,dataset,episode,int(seed),self.out,initialization_audit=self.init_audit)
        self.sim=self.env.sim;self.rom=self.sim.get_rigid_object_manager()
        from habitat_llm.agent.env.evaluation.predicate_wrappers import SimBasedPredicates
        self.pred=SimBasedPredicates
        self.start_world_time=float(self.sim.get_world_time())
        manifest=json.loads((self.repo/'assets/after_work_hygiene_v1.json').read_text(encoding='utf-8'))
        self.rows={x['id']:x for x in manifest['assets']};self.items={};self.fixtures={};self.region={}
        self.frame_bindings={};self.frame_diagnostics={}
        task=next(x for x in json.loads((self.repo/'benchmark/definitions/private_tasks.json').read_text(encoding='utf-8')) if x['case_id']=='9502')
        self.furniture={x['id']:self.lookup(x['handles'][0]) for x in task['locations']}
        for key,row in self.layout['fixtures'].items():
            obj=self.spawn(key);self.fixtures[key]=obj
            parent=self.furniture[row['parent']]
            anchor=np.asarray(parent.translation,dtype=float)+np.asarray(row['offset_m'],dtype=float)
            if row['height_mode']=='surface':anchor[1]=self.surface_y(parent,anchor)+row['offset_m'][1]
            elif row['height_mode']=='floor':anchor[1]=self.floor_at(anchor)+row['offset_m'][1]
            else:raise ValueError('Unknown fixture height mode')
            self.place_bottom(obj,anchor)
            obj.motion_type=hs.physics.MotionType.STATIC
        for key,row in self.layout['regions'].items():
            parent=self.fixtures.get(row['parent']) or self.furniture.get(row['parent'])
            if parent is None:raise RuntimeError('Region parent missing: '+key)
            anchor=np.asarray(parent.translation,dtype=float)+np.asarray(row['offset_m'],dtype=float)
            anchor[1]=self.surface_y(parent,anchor)+.002
            self.region[key]=dict(parent=parent,anchor=anchor)
        self.initial_supports={}
        for key in ITEMS:
            obj=self.spawn(key);self.items[key]=obj
            region=MAP[key][1] if component else MAP[key][0]
            self.place_bottom(obj,self.region_target(key,region))
            self.initial_supports[key]=region
        self.component=bool(component)
        self.flow=HygieneWorkflow({k:int(v.object_id) for k,v in self.items.items()})
        self.head_link=self.named_links()['head']
        work=self.furniture[self.layout['work_furniture']]
        self.work_center=np.asarray(work.translation,dtype=float)
        # Declared initial authoring positions, never a hidden transport operation.
        for uid,key in ((0,'robot_initial_offset_m'),(1,'human_initial_offset_m')):
            point=self.work_center+np.asarray(self.layout[key],dtype=float)
            point[1]=self.floor_at(point)
            snapped=np.asarray(self.sim.pathfinder.snap_point(mn.Vector3(point)),dtype=float)
            if not np.isfinite(snapped).all() or np.linalg.norm(snapped[[0,2]]-point[[0,2]])>.04:
                raise RuntimeError('Declared actor start is not on navmesh; no layout search')
            actor=self.actor(uid);actor.base_pos=mn.Vector3(snapped)
            actor.base_rot=float(self.layout['human_yaw_radians'] if uid==1 else self.layout['robot_yaw_radians'])
            actor.update()
        self.floor_y=self.floor_at(np.asarray(self.actor(1).base_pos,dtype=float))
        self.layout_audit=self.audit_layout();self.write('initial_layout_audit.json',self.layout_audit)
        self.write('scope.json',dict(component=component,initial_supports=self.initial_supports,
             initialized_empty_scene_then_manually_authored_objects=True,
             reference_rollout=False,work_commits=0,model_runs=0,
             component_initial_supply_is_not_actor_transport=component))
        if not self.layout_audit['pass']:raise RuntimeError('Actual initial layout check failed; preserve raw evidence')

    def write(self,name,data):
        (self.out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

    def lookup(self,handle):
        obj=self.rom.get_object_by_handle(handle)
        if obj is None:obj=self.sim.get_articulated_object_manager().get_object_by_handle(handle)
        if obj is None:raise RuntimeError('Declared furniture absent: '+handle)
        return obj

    def spawn(self,key):
        row=self.rows[key];root=self.repo if row['root']=='repository' else Path(self.runtime['upstream_handoff_root'])
        cfg=root/row['object_config'];mesh=root/row['mesh']
        if hashlib.sha256(mesh.read_bytes()).hexdigest()!=row['mesh_sha256']:raise RuntimeError('Mesh SHA mismatch: '+key)
        if row.get('config_sha256') and hashlib.sha256(cfg.read_bytes()).hexdigest()!=row['config_sha256']:
            raise RuntimeError('Config SHA mismatch: '+key)
        if row.get('collision_mesh'):
            collision=root/row['collision_mesh']
            if hashlib.sha256(collision.read_bytes()).hexdigest()!=row['collision_sha256']:
                raise RuntimeError('Collision SHA mismatch: '+key)
        manager=self.sim.get_object_template_manager();ids=manager.load_configs(str(cfg))
        if len(ids)!=1:raise RuntimeError('Exactly one native object template required: '+key)
        attr=manager.get_template_by_id(ids[0]);attr.compute_COM_from_shape=False;attr.com=self.mn.Vector3(0,0,0);attr.margin=.001
        native_id=manager.register_template(attr,'hygiene_'+key)
        obj=self.rom.add_object_by_template_id(native_id)
        obj.motion_type=self.hs.physics.MotionType.KINEMATIC
        from .hygiene_frames import measure_native_frame,FrameBindingError
        attributes={}
        for field in ('com','compute_COM_from_shape','scale','mass','margin','orient_up','orient_front','render_asset_handle','collision_asset_handle'):
            try:
                value=getattr(attr,field)
                if isinstance(value,(str,bool)) or value is None:attributes[field]=value
                elif hasattr(value,'__iter__'):attributes[field]=[float(x) for x in value]
                else:attributes[field]=float(value)
            except (AttributeError,TypeError,ValueError,RuntimeError) as error:attributes[field]=dict(available=False,error=repr(error))
        attributes['runtime_overrides']=dict(compute_COM_from_shape=False,COM=[0,0,0],margin=.001)
        try:
            binding=measure_native_frame(obj,mesh.read_bytes(),
                anchors=dict(grip=row.get('grip_local_m'),tip=row.get('tip_local_m')),template_attributes=attributes,
                descriptor_binding=self.mesh_frame_sdk_binding)
        except FrameBindingError as error:
            self.frame_diagnostics[key]=error.diagnostics
            self.write('native_asset_frame_diagnostics.json',self.frame_diagnostics)
            raise
        self.frame_bindings[key]=binding;self.frame_diagnostics[key]=binding
        self.write('native_asset_frame_diagnostics.json',self.frame_diagnostics)
        return obj

    def anchor_body(self,key,name):
        from .hygiene_frames import bound_anchor
        return bound_anchor(self.frame_bindings[key],name)

    def surface_y(self,obj,point):
        ids={int(obj.object_id)}
        if hasattr(obj,'get_link_object_ids'):ids.update(int(i) for i in obj.get_link_object_ids())
        hits=self.sim.cast_ray(self.hs.geo.Ray(self.mn.Vector3(float(point[0]),3.,float(point[2])),self.mn.Vector3(0,-1,0))).hits
        match=[h for h in hits if int(h.object_id) in ids and float(h.normal[1])>.8]
        if not match:raise RuntimeError('No native support ray at declared point: '+obj.handle)
        return float(match[0].point[1])

    def floor_at(self,point):
        snap=self.sim.pathfinder.snap_point(self.mn.Vector3(float(point[0]),float(point[1]),float(point[2])))
        if not self.np.isfinite(self.np.asarray(snap)).all():raise RuntimeError('No floor/navmesh at declared point')
        return float(snap[1])

    def place_bottom(self,obj,target):
        box=obj.aabb;lo=self.np.asarray(box.min,dtype=float);hi=self.np.asarray(box.max,dtype=float)
        obj.translation=self.mn.Vector3(float(target[0]-(lo[0]+hi[0])/2),float(target[1]-lo[1]),float(target[2]-(lo[2]+hi[2])/2))

    def actor(self,uid):return self.sim.agents_mgr[uid].articulated_agent
    def grasp(self,uid):return self.sim.agents_mgr[uid].grasp_mgr
    def named_links(self):
        human=self.actor(1)
        return {human.sim_obj.get_link_name(i).lower():i for i in human.sim_obj.get_link_ids()}

    def supported(self,key,region):
        return self.support_evidence(key,region)['verified']

    def region_target(self,key,region):
        from .hygiene_workflow import MAP
        extra=self.layout.get('source_item_offsets_m',{}).get(key,[0,0,0]) if region==MAP[key][0] else [0,0,0]
        return self.region[region]['anchor']+self.np.asarray(extra,dtype=float)

    def support_evidence(self,key,region):
        obj=self.items[key];box=obj.aabb
        center=obj.transformation.transform_point((box.min+box.max)*.5)
        tolerance=self.layout.get('region_xy_tolerance_m',.04)
        anchor=self.region_target(key,region)
        within,distance=in_declared_region(list(center),anchor.tolist(),tolerance)
        on_parent=bool(self.pred.is_on_top(self.sim,[obj.handle],[self.region[region]['parent'].handle]).is_satisfied)
        return dict(verified=bool(on_parent and within),on_parent=on_parent,region_id=region,
            measured_world_center=list(center),region_world_anchor=anchor.tolist(),
            horizontal_error_m=distance,declared_tolerance_m=tolerance)

    def audit_layout(self):
        rows=[]
        for key,obj in self.items.items():
            region=self.initial_supports[key]
            rows.append(dict(id=key,native_id=int(obj.object_id),position=list(obj.translation),
                declared_support=region,native_support=self.supported(key,region),
                support_measurement=self.support_evidence(key,region),
                bbox_min=list(obj.aabb.min),bbox_max=list(obj.aabb.max)))
        overlaps=[]
        keys=list(self.items)
        for i,a in enumerate(keys):
            for b in keys[i+1:]:
                boxes=[]
                for key in (a,b):
                    obj=self.items[key];box=obj.aabb
                    pts=[self.np.asarray(obj.transformation.transform_point(self.mn.Vector3(x,y,z)))
                         for x in (box.min[0],box.max[0]) for y in (box.min[1],box.max[1]) for z in (box.min[2],box.max[2])]
                    boxes.append((self.np.min(pts,axis=0),self.np.max(pts,axis=0)))
                depth=self.np.minimum(boxes[0][1],boxes[1][1])-self.np.maximum(boxes[0][0],boxes[1][0])
                if self.np.all(depth>.001):overlaps.append(dict(items=[a,b],world_AABB_overlap_m=depth.tolist()))
        return dict(**{'pass':all(x['native_support'] for x in rows) and not overlaps},objects=rows,overlaps=overlaps,
                    world_time=float(self.sim.get_world_time()),reach_or_motion_validated=False,
                    native_asset_frame_status={k:v['status'] for k,v in self.frame_bindings.items()},
                    collision_force_or_liquid_validated=False)

    def capture_frame(self,action='WAIT',phase=None):
        np=self.np
        def actor(uid):
            a=self.actor(uid);yaw=float(a.base_rot)
            return dict(position=list(a.base_pos),forward=[math.cos(yaw),0,-math.sin(yaw)])
        labels=[dict(key=k,label=k,world_point=list(v.translation)) for k,v in self.items.items()]
        labels += [dict(key=k,label=k,world_point=v['anchor'].tolist()) for k,v in self.region.items()]
        labels += [dict(key=k,label=k,world_point=list(self.actor(i).base_pos)) for i,k in ((0,'robot'),(1,'human'))]
        center=self.work_center
        views=self.capture(self.sim,robot=actor(0),human=actor(1),
              overhead=dict(eye=(center+np.asarray([-2.8,5.5,2.8])).tolist(),target=(center+np.asarray([.1,.1,0])).tolist()),
              labels=labels,human_work_target=self.head_point().tolist(),visualizers=self.visualizers)
        self.visualizers=views['visualizers']
        current=dict(tick=self.tick,native_time_seconds=float(self.sim.get_world_time()),
                     robot_action=action,human_action=phase or 'observed idle',captions=[])
        from .hygiene_protocol import export_inputs
        folder=self.out/'inputs'/('%06d'%self.tick)
        export_inputs(folder,views,current)
        frame=self.compose(views,current,title='After-work hygiene | SCRIPTED COMPONENT PROBE')
        frame.save(self.out/'frames'/('%06d.png'%self.tick))
        self.events.append(dict(kind='frame',tick=self.tick,native_time_seconds=current['native_time_seconds'],
                                phase=phase,cameras=views['cameras']))

    def head_point(self):
        node=self.actor(1).sim_obj.get_link_scene_node(self.head_link)
        transform=node.absolute_transformation
        if callable(transform):transform=transform()
        return self.np.asarray(transform.translation,dtype=float)

    def step(self):
        before=float(self.sim.get_world_time())
        self.sim.step_physics(self.dt)
        after=float(self.sim.get_world_time())
        if abs((after-before)-self.dt)>1e-6:
            raise RuntimeError('Actual native time delta differs from declared control dt')
        self.tick+=1

    def close(self):
        cleanup=[];errors=[];closed=False;before_time=None
        try:
            try:before_time=float(self.sim.get_world_time())
            except BaseException as error:errors.append(dict(stage='time_snapshot',error=repr(error)))
            for uid in (0,1):
                try:
                    gm=self.grasp(uid)
                    if gm.is_grasped:
                        cleanup.append(dict(uid=uid,native_id=int(gm.snap_idx)));gm.desnap(force=True)
                except BaseException as error:errors.append(dict(stage='grasp_cleanup',uid=uid,error=repr(error)))
        finally:
            # EnvironmentInterface has no close(); its owned Gym wrapper does.
            # Close is attempted even when grasp inspection or logging fails.
            try:self.env.env.close();closed=True
            except BaseException as error:errors.append(dict(stage='owned_gym_close',error=repr(error)))
        receipt=dict(owned_environment_closed=closed,lingering_grasps=cleanup,world_time_before_close=before_time,
                     errors=errors,signals_to_others=0)
        try:self.write('events.json',self.events)
        except BaseException as error:errors.append(dict(stage='events_write',error=repr(error)))
        try:self.write('cleanup_before_close.json',receipt)
        except BaseException as error:errors.append(dict(stage='cleanup_write',error=repr(error)))
        return receipt
