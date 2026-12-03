"""Task-local geometry hypotheses and uncut care-task recording.

This does not mint FRAME_BOUND/bound_anchor capabilities. The original strict
world remains unchanged. Every operational grip/tip still needs actual FK,
same-ID ownership, measured motion and current native support before an ACK.
"""
import copy
import gzip
import hashlib
import json
import math
import numbers
import shutil
from pathlib import Path

from .geometry_inspection import multiply, transform
from .hygiene_native_world import HygieneWorld, in_declared_region
from .hygiene_provisional_layout import source_pose, initial_body_pose, parent_origin, positive_world_boxes
from .native_mesh_frames import native_rows, rigid_inverse

PROFILE = 'hygiene_task_geometry_hypothesis_v1'
CLOCK_PROFILE = 'hygiene_measured_native_intervals_v3'
CAMERA_PROFILE = 'hygiene_current_head_hand_center_v6'


def initial_pose_readback_evidence(expected,actual):
    """Keep the exact existing 1e-5 gate and expose its measured matrix error."""
    values=[float(matrix[r][c]) for matrix in (expected,actual) for r in range(4) for c in range(4)]
    finite=all(math.isfinite(value) for value in values)
    errors=[[abs(float(actual[r][c])-float(expected[r][c])) for c in range(4)] for r in range(4)]
    maximum=max(value for row in errors for value in row) if finite else None
    return dict(actual_readback_finite=finite,absolute_matrix_element_errors=errors,
        maximum_absolute_matrix_error=maximum,unchanged_maximum_absolute_error=1e-5,
        verified=finite and maximum<=1e-5,pose_correction_or_retry=False)


def camera_ray_clear(distance,hits,allowed_ids):
    if not math.isfinite(float(distance)) or distance<1e-8:return False
    for hit in hits:
        ray_distance=float(hit['ray_distance'])
        if not math.isfinite(ray_distance):raise RuntimeError('Nonfinite actual camera obstruction distance')
        if ray_distance<distance-.10 and int(hit['object_id']) not in allowed_ids:return False
    return True


def measured_native_interval(before,after,requested):
    values=[float(before),float(after),float(requested)]
    if not all(math.isfinite(x) for x in values) or values[2]<=0 or values[1]<=values[0]:
        raise RuntimeError('Actual native interval must advance by a finite positive amount')
    return dict(native_before_seconds=values[0],native_after_seconds=values[1],
        elapsed_native_seconds=values[1]-values[0],requested_seconds=values[2],
        requested_duration_is_elapsed_proof=False)


def measured_frame_timeline(rows,intervals,final_tick):
    """Uncut control ticks, with each clock difference bound to its actual step."""
    if type(final_tick) is not int or final_tick<0 or len(rows)!=final_tick+1 or len(intervals)!=final_tick:
        raise ValueError('All native frames and actual step-clock records required')
    for index,row in enumerate(rows):
        now=row['native_time_seconds']
        if type(now) not in (int,float) or not math.isfinite(now):raise ValueError('Actual finite frame clock required')
        if row.get('tick')!=index or row.get('frame_index')!=index or row.get('final_hold') is not False:
            raise ValueError('Missing/duplicate/held native frame')
        if row.get('capture_time_before')!=now or row.get('capture_time_after')!=now:
            raise ValueError('Three-view capture changed actual native time')
        if set(row.get('cameras',{}))!={'bird','human','robot'} or len(row.get('model_images',[]))!=3:
            raise ValueError('Exactly three current model-camera inputs required')
        if row.get('same_native_state_three_images') is not True or row.get('model_input_is_viewer_frame') is not False:
            raise ValueError('Raw current input/viewer separation missing')
        if len(row.get('input_metadata_sha256',''))!=64 or len(row.get('viewer_png_sha256',''))!=64:
            raise ValueError('Raw-input and viewer evidence links required')
        if index:
            interval=intervals[index-1]
            actual=measured_native_interval(interval['native_before_seconds'],interval['native_after_seconds'],interval['requested_seconds'])
            if interval.get('tick')!=index or interval.get('elapsed_native_seconds')!=actual['elapsed_native_seconds'] or abs(interval['native_before_seconds']-rows[index-1]['native_time_seconds'])>1e-6 or abs(interval['native_after_seconds']-now)>1e-6:
                raise ValueError('Frame clocks differ from the recorded actual native interval')
    return dict(frames=len(rows),initial_tick=0,final_tick=final_tick,all_ticks_present=True,
        actual_elapsed_native_seconds=sum(r['elapsed_native_seconds'] for r in intervals),
        requested_seconds=sum(r['requested_seconds'] for r in intervals),clock_profile=CLOCK_PROFILE,
        video_presentation_fps=10,native_clock_is_not_frame_index_divided_by_fps=True)


def needs_failure_frame(tick,frame_count,frame_rows):
    """Capture only the sole current, genuinely missing control interval."""
    if type(tick) is not int or type(frame_count) is not int or tick<0 or frame_count<0:
        raise ValueError('Actual nonnegative tick/frame counts required')
    if len(frame_rows)!=frame_count or any(row.get('tick')!=i for i,row in enumerate(frame_rows)):
        raise ValueError('Earlier frame sequence already incomplete; never conceal a gap')
    if frame_count==tick+1:return False
    if frame_count==tick:return True
    raise ValueError('More than the sole current failure frame is missing or count is ahead')


def numeric_json(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value) if math.isfinite(float(value)) else repr(float(value))
    if isinstance(value, dict):
        return {str(k):numeric_json(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [numeric_json(v) for v in value]
    if hasattr(value, 'tolist'):
        return numeric_json(value.tolist())
    raise TypeError('Unrecordable native value: '+type(value).__name__)


def hypothesis_anchor(candidate, point):
    if candidate.get('status') != 'PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE':
        raise ValueError('One measured task-local mapping hypothesis required')
    if any(candidate.get(k) is not False for k in ('FRAME_BOUND','anchor_ready','semantic_anchor_validated')):
        raise ValueError('Task profile must not impersonate strict frame/semantic authority')
    if not isinstance(point, (list,tuple)) or len(point)!=3 or not all(math.isfinite(float(v)) for v in point):
        raise ValueError('Original finite source grip/tip required')
    matrix=candidate['provisional_body_from_source_rows'];rigid_inverse(matrix)
    return transform(point,matrix)


def approach_offsets(regions):
    """One authored approach per actor/region, never a passing-pose search."""
    result={}
    for key,row in regions.items():
        if row['parent'] in ('bench_48','table_22'):
            result[key]={'0':[.35,0,.55],'1':[-.35,0,.50]}
        elif key=='used_towel_receiver':
            result[key]={'0':[.15,0,.50],'1':[-.15,0,.50]}
        elif key in ('clean_towel_stage','used_towel_stage','moisturizer_stage'):
            # The rear side projects into the floor hamper's footprint.
            # Use the open front, preserving every prop/support destination.
            result[key]={'0':[0,0,.60],'1':[0,0,.55]}
        else:
            result[key]={'0':[0,0,-.60],'1':[0,0,.50]}
    return result


class HygieneTaskWorld(HygieneWorld):
    def __init__(self,repo,plan,out):
        import numpy as np
        import magnum as mn
        import habitat_sim as hs
        import habitat_sim.scene
        import imageio.v2 as imageio
        from .native_runtime_adapter import build_scene_survey_dataset,write_survey_dataset,initialize_native_scene
        from .native_mesh_frames import verify_loaded_descriptor_binding
        from .hygiene_workflow import HygieneWorkflow,ITEMS,MAP
        self.repo,self.out=Path(repo).resolve(),Path(out).resolve();self.out.mkdir(parents=True,exist_ok=False)
        self.np,self.mn,self.hs=np,mn,hs;self.plan=plan;self.profile=PROFILE
        self.tick,self.dt,self.events,self.visualizers=0,.1,[],{}
        self.native_intervals=[];self.native_clock_log=None;self.camera_ray_log=None
        self.items,self.fixtures,self.region,self.frame_bindings,self.frame_diagnostics={},{},{},{},{}
        self.authored_sources={};self.writer=None;self.frame_log=None;self.frame_rows=[];self.frame_count=0
        self.flow=None;self.public_robot_feedback=[];self.component=False
        self.imageio=imageio;self.video_name='hygiene_task_'+plan['mode']+'.mp4'
        (self.out/'frames').mkdir();(self.out/'inputs').mkdir()
        self.layout=json.loads(Path(plan['layout']['path']).read_text(encoding='utf-8'))
        if self.layout.get('candidate_id')!='hygiene_source_fixture_mounts_v2':raise ValueError('Original candidatev2 required')
        self.layout['approach_offsets_m']=approach_offsets(self.layout['regions'])
        self.runtime=json.loads(Path(plan['runtime']['path']).read_text(encoding='utf-8'))
        self.runtime.update(output=str(self.out),object_template_dirs=[])
        self.write('runtime.json',self.runtime);self.write('layout.json',self.layout);self.write('task_plan.json',plan)
        for relative in plan['source_sha256']:
            destination=self.out/'source_snapshot'/relative;destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(self.repo/relative,destination)
        self.font=next((p for d in ('/usr/share/fonts','/usr/local/share/fonts') for p in Path(d).rglob('*')
            if p.suffix.lower() in ('.ttf','.otf','.ttc') and any(s in p.name.lower() for s in ('notosanscjk','notosanskr','nanum'))),None)
        docs=plan['descriptor_proof']
        self.mesh_frame_sdk_binding=verify_loaded_descriptor_binding(
            json.loads(Path(docs['metadata']['path']).read_text()),json.loads(Path(docs['parent_launch']['path']).read_text()))
        with gzip.open(self.runtime['dataset'],'rt',encoding='utf-8') as f:source=json.load(f)
        episode='survey_hygiene_task_'+str(plan['seed']);dataset=self.out/'empty_scene.json.gz'
        write_survey_dataset(dataset,build_scene_survey_dataset(source,'9502',episode));self.init_audit={}
        self.env,_,_=initialize_native_scene(self.runtime,dataset,episode,plan['seed'],self.out,initialization_audit=self.init_audit)
        self.sim=self.env.sim;self.rom=self.sim.get_rigid_object_manager();self.start_world_time=float(self.sim.get_world_time())
        from habitat_llm.agent.env.evaluation import predicate_wrappers
        if hashlib.sha256(Path(predicate_wrappers.__file__).read_bytes()).hexdigest()!=plan['predicate_source']['sha256']:
            raise RuntimeError('Loaded native support predicate differs')
        self.pred=predicate_wrappers.SimBasedPredicates
        self.rows={r['id']:r for r in json.loads((self.repo/'assets/after_work_hygiene_v1.json').read_text())['assets']}
        task=next(t for t in json.loads((self.repo/'benchmark/definitions/private_tasks.json').read_text()) if t['case_id']=='9502')
        self.furniture={r['id']:self.lookup(r['handles'][0]) for r in task['locations']}
        positions={k:list(v.translation) for k,v in self.furniture.items()};self.support_rays={}
        for key,row in self.layout['fixtures'].items():
            parent=self.furniture[row['parent']];point=[positions[row['parent']][i]+row['offset_m'][i] for i in range(3)]
            if row['height_mode']=='surface':
                support_point=list(point)
                if key=='faucet_fixture':support_point=[positions[row['parent']][i]+row['mount_intent']['desired_stem_world_offset_from_parent_surface_m'][i] for i in range(3)]
                point[1]=self.surface_y(parent,support_point)+row['offset_m'][1]
            else:point[1]=self.floor_at(point)+row['offset_m'][1]
            obj=self.spawn_initial(key,point,row['source_rotation_xyzw']);self.fixtures[key]=obj
            obj.motion_type=hs.physics.MotionType.STATIC
        for key,row in self.layout['regions'].items():
            parent=self.fixtures.get(row['parent']) or self.furniture[row['parent']]
            origin=parent_origin(row['parent'],positions,self.authored_sources)
            anchor=[origin[i]+row['offset_m'][i] for i in range(3)];anchor[1]=self.surface_y(parent,anchor)+.002
            self.region[key]=dict(parent=parent,anchor=np.asarray(anchor,dtype=float))
        self.initial_supports={}
        for key in ITEMS:
            region=MAP[key][0];point=self.region_target(key,region).tolist();point[1]=self.surface_y(self.region[region]['parent'],point)+.002
            self.items[key]=self.spawn_initial(key,point,[0,0,0,1]);self.initial_supports[key]=region
        self.flow=HygieneWorkflow({k:int(o.object_id) for k,o in self.items.items()})
        self.head_link=self.named_links()['head'];self.work_center=np.asarray(self.furniture[self.layout['work_furniture']].translation,dtype=float)
        for uid,key in ((0,'robot_initial_offset_m'),(1,'human_initial_offset_m')):
            point=self.work_center+np.asarray(self.layout[key]);point[1]=self.floor_at(point)
            snap=np.asarray(self.sim.pathfinder.snap_point(mn.Vector3(point)),dtype=float)
            if not np.isfinite(snap).all() or np.linalg.norm(snap[[0,2]]-point[[0,2]])>.04:raise RuntimeError('Declared actor start not on navmesh')
            a=self.actor(uid);a.base_rot=float(self.layout['human_yaw_radians'] if uid else self.layout['robot_yaw_radians']);a.base_pos=mn.Vector3(snap);a.update()
        self.floor_y=self.floor_at(self.actor(1).base_pos)
        self.capture_frame('INITIAL_SCENE','observed idle')
        measurements={k:self.support_evidence(k,self.initial_supports[k]) for k in ITEMS}
        fixture_supports={}
        for key,obj in self.fixtures.items():
            row=self.layout['fixtures'][key];low,high=self.world_bounds(obj)
            if row['height_mode']=='surface':
                parent=self.furniture[row['parent']];value=self.pred.is_on_top(self.sim,[obj.handle],[parent.handle])
                verified=value.is_satisfied
                if type(verified) is not bool:raise RuntimeError('Literal native fixture support bool required')
                fixture_supports[key]=dict(verified=verified,parent_native_id=int(parent.object_id),predicate_info=value.info)
            else:
                floor=self.floor_at(obj.translation);gap=float(low[1]-floor)
                fixture_supports[key]=dict(verified=-.005<=gap<=.02,actual_low_y=float(low[1]),navmesh_floor_y=floor,gap_m=gap,
                    scope='Authored floor-range agreement, not physical contact')
            fixture_supports[key].update(native_id=int(obj.object_id),actual_visual_bounds_min=low.tolist(),actual_visual_bounds_max=high.tolist())
        self.write('initial_layout_audit.json',dict(profile=PROFILE,tools=measurements,
            fixtures=fixture_supports,all_current_tool_supports=all(v['verified'] for v in measurements.values()),FRAME_BOUND=False,native_ready=False))
        if not all(v['verified'] for v in list(measurements.values())+list(fixture_supports.values())):raise RuntimeError('Initial native tool/fixture support failed')

    def write(self,name,data):
        (self.out/name).write_text(json.dumps(numeric_json(data),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

    def spawn_initial(self,key,target,rotation):
        from .native_mesh_frames import collect_native_mesh_observation,_source_geometry
        from .native_visual_candidate_v1 import evaluate_provisional_visual_candidate
        row=self.rows[key];root=self.repo if row['root']=='repository' else Path(self.runtime['upstream_handoff_root'])
        raw=(root/row['mesh']).read_bytes();cfg=root/row['object_config']
        if hashlib.sha256(raw).hexdigest()!=row['mesh_sha256'] or hashlib.sha256(cfg.read_bytes()).hexdigest()!=row['config_sha256']:raise RuntimeError('Original asset changed: '+key)
        tm=self.sim.get_object_template_manager();ids=tm.load_configs(str(cfg))
        if len(ids)!=1:raise RuntimeError('One original template required')
        attr=tm.get_template_by_id(ids[0]);attr.compute_COM_from_shape=False;attr.com=self.mn.Vector3(0,0,0);attr.margin=.001
        native=tm.register_template(attr,'hygiene_task_'+key);obj=self.rom.add_object_by_template_id(native);obj.motion_type=self.hs.physics.MotionType.KINEMATIC
        observation=collect_native_mesh_observation(obj,descriptor_binding=self.mesh_frame_sdk_binding)
        candidate=evaluate_provisional_visual_candidate(observation,raw,template_attributes={'scale':list(attr.scale)})
        self.frame_diagnostics[key]=dict(native_id=int(obj.object_id),observation=observation,candidate=candidate,profile=PROFILE,
            FRAME_BOUND=False,anchor_ready=False,semantic_anchor_validated=False)
        self.write('task_geometry_hypotheses.json',self.frame_diagnostics)
        geometry,_=_source_geometry(raw);points=[p for b in geometry['primitive_bounds'] for p in b['points']]
        A=source_pose(points,rotation,target);body=initial_body_pose(candidate,A)
        obj.transformation=self.mn.Matrix4([[body[r][c] for r in range(4)] for c in range(4)])
        actual=native_rows(obj.transformation)
        readback=initial_pose_readback_evidence(body,actual)
        self.frame_diagnostics[key].update(initial_source_pose=A,expected_initial_body=body,
            actual_initial_body=actual,initial_pose_readback=readback)
        self.write('task_geometry_hypotheses.json',self.frame_diagnostics)
        if not readback['verified']:raise RuntimeError('Initial source/body pose readback failed')
        self.authored_sources[key]=A;self.frame_bindings[key]=candidate
        post=collect_native_mesh_observation(obj,descriptor_binding=self.mesh_frame_sdk_binding)
        self.frame_diagnostics[key].update(initial_source_pose=A,actual_initial_body=actual,positive_bounds=positive_world_boxes(post))
        self.write('task_geometry_hypotheses.json',self.frame_diagnostics)
        return obj

    def anchor_body(self,key,name):
        return hypothesis_anchor(self.frame_bindings[key],self.rows[key].get(name+'_local_m'))

    def world_bounds(self,obj):
        node=obj.root_scene_node;matrix=node.absolute_transformation;matrix=matrix() if callable(matrix) else matrix
        bb=node.cumulative_bb;lo,hi=[float(v) for v in bb.min],[float(v) for v in bb.max]
        if not all(math.isfinite(v) for v in lo+hi) or any(a>b for a,b in zip(lo,hi)) or not any(a<b for a,b in zip(lo,hi)):raise RuntimeError('No finite positive actual root range')
        points=[self.np.asarray(matrix.transform_point(self.mn.Vector3(x,y,z)),dtype=float) for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]
        return self.np.min(points,axis=0),self.np.max(points,axis=0)

    def support_evidence(self,key,region):
        obj=self.items[key];lo,hi=self.world_bounds(obj);center=(lo+hi)/2;anchor=self.region_target(key,region)
        within,distance=in_declared_region(center.tolist(),anchor.tolist(),.04)
        p=self.pred.is_on_top(self.sim,[obj.handle],[self.region[region]['parent'].handle])
        if type(p.is_satisfied) is not bool:raise RuntimeError('Literal PropositionResult bool required')
        return dict(verified=bool(p.is_satisfied and within),on_parent=p.is_satisfied,predicate_info=p.info,
            native_id=int(obj.object_id),region_id=region,measured_world_center=center.tolist(),region_world_anchor=anchor.tolist(),horizontal_error_m=distance,declared_tolerance_m=.04,
            FRAME_BOUND=False,physical_contact_validated=False)

    def ensure_recorder(self):
        if self.writer is None:
            self.writer=self.imageio.get_writer(str(self.out/self.video_name),fps=10,codec='libx264',quality=7,macro_block_size=1)
            self.frame_log=(self.out/'frame_metadata.jsonl').open('x',encoding='utf-8')

    def step(self):
        # Physics can quantize the requested 0.1 seconds (observed 0.096 in
        # the retained v2 attempt). It is never counted as requested duration.
        before=float(self.sim.get_world_time());self.sim.step_physics(self.dt)
        after=float(self.sim.get_world_time())
        raw=dict(requested_seconds=self.dt,native_before_seconds=before,native_after_seconds=after,tick_attempt=self.tick+1)
        try:interval=measured_native_interval(before,after,self.dt)
        except BaseException:
            try:self.write('native_step_last_attempt.json',raw)
            except BaseException:pass
            raise
        self.tick+=1;interval['tick']=self.tick;self.native_intervals.append(interval)
        self.write('native_step_last_attempt.json',raw)
        if self.native_clock_log is None:self.native_clock_log=(self.out/'native_step_clock.jsonl').open('x',encoding='utf-8')
        self.native_clock_log.write(json.dumps(interval,allow_nan=False)+'\n');self.native_clock_log.flush()
        return interval['elapsed_native_seconds']

    def capture_frame(self,action='WAIT',phase=None):
        from .family_visualization import capture_native_views,compose_frame
        from .hygiene_protocol import export_inputs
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
        self.camera_ray_log.write(json.dumps(numeric_json(dict(tick=self.tick,native_time_seconds=before,camera_profile=CAMERA_PROFILE,
            selected={k:dict(candidate=v.get('candidate'),clear=v.get('clear'),visibility_attempts=v.get('visibility_attempts')) for k,v in views['cameras'].items()},checks=ray_records,human_framing=framing)))+'\n');self.camera_ray_log.flush()
        current=dict(tick=self.tick,native_time_seconds=before,robot_action=action,human_action=phase or 'observed idle',captions=[])
        folder=self.out/'inputs'/('%06d'%self.tick);raw=export_inputs(folder,views,current,condition=self.plan['observation_condition'])
        viewer=copy.deepcopy(current);viewer['captions']=['Authored kinematic care motion; no fluid/skin/oral/force proof.',
            'Observed work ACKs: '+', '.join(sorted(self.flow.completed)) if self.flow else 'INITIALIZATION INCOMPLETE']
        frame=compose_frame(viewer_views(views),viewer,title='After-work hygiene | '+('SCRIPTED REFERENCE' if self.plan['mode']=='reference' else 'QWEN27B'),font_path=self.font,mode='scripted_reference' if self.plan['mode']=='reference' else 'model_evaluation')
        image=self.out/'frames'/('%06d.png'%self.tick);frame.save(image,compress_level=1);self.writer.append_data(self.np.asarray(frame))
        row=dict(tick=self.tick,native_time_seconds=before,frame_index=self.frame_count,capture_time_before=before,capture_time_after=before,
            cameras=views['cameras'],model_images=raw['model_images'],input_metadata_sha256=hashlib.sha256((folder/'metadata.json').read_bytes()).hexdigest(),
            prompt_sha256=raw['hashes']['prompt.txt'],viewer_png_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),same_native_state_three_images=True,model_input_is_viewer_frame=False,final_hold=False)
        self.frame_rows.append(row);self.frame_log.write(json.dumps(numeric_json(row))+'\n');self.frame_log.flush();self.frame_count+=1

    def close(self):
        errors=[]
        for name in ('writer','frame_log','native_clock_log','camera_ray_log'):
            try:
                value=getattr(self,name,None)
                if value is not None:value.close()
            except BaseException as e:errors.append(dict(stage=name,error=repr(e)))
        try:self.write('native_step_clock.json',dict(clock_profile=CLOCK_PROFILE,intervals=self.native_intervals))
        except BaseException as e:errors.append(dict(stage='native_step_clock_write',error=repr(e)))
        receipt=super().close();receipt['errors'].extend(errors)
        if self.writer is not None:
            try:
                from .hygiene_reference_world import validate_saved_frame_files
                timeline=measured_frame_timeline(self.frame_rows,self.native_intervals,self.tick)
                files=validate_saved_frame_files(self.out,self.frame_rows,self.plan['observation_condition'])
                reader=self.imageio.get_reader(str(self.out/self.video_name))
                try:decoded=sum(1 for frame in reader)
                finally:reader.close()
                if decoded!=self.frame_count:raise RuntimeError('Encoded/source frame count differs')
                self.write('video_receipt.json',dict(encoded_frames=decoded,source_frames=self.frame_count,uncut_tick_sequence=[r['tick'] for r in self.frame_rows]==list(range(self.tick+1)),
                    video=self.video_name,sha256=hashlib.sha256((self.out/self.video_name).read_bytes()).hexdigest(),model_result=self.plan['mode']=='qwen',
                    current_terminal_verified=getattr(self,'current_terminal_verified',False),timeline=timeline,raw_input_files=files,native_ready=False))
            except BaseException as e:receipt['errors'].append(dict(stage='video_decode',error=repr(e)))
        return receipt
