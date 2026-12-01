"""Task-owned native workspace reference. Explicit run only; no top-level native imports.

Navigation/standing-FK patterns preserve the historical313tick prototype, but
this version has one continuous laptopID, task-owned ACK FSM and physical cable
cleanup. No OS/electricity/hinge/force contact or learned human work is simulated.
"""
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil


def measured_native_delta(before,after,requested):
    """Validate actual simulator seconds; the requested step is not elapsed time.

    The bounded 2x gate permits native fixed-step quantization, while rejecting
    a clock jump. It does not replace recording the exact measured interval.
    """
    if any(isinstance(v,bool)or not isinstance(v,(int,float))or not math.isfinite(v)
           for v in (before,after,requested))or requested<=0:
        raise ValueError('Finite actual native timestamps and positive request required')
    elapsed=after-before
    if elapsed<=0 or elapsed>requested*2+1e-8:
        raise RuntimeError('Native clock did not advance within the declared bounded interval')
    return elapsed


class WorkspaceWorld:
    def __init__(self, repo, runtime_path, out, seed, private_policy='prepare_first', max_seconds=180, pose_method='original'):
        import numpy as np
        import magnum as mn
        import habitat_sim as hs
        from .native_runtime_adapter import build_scene_survey_dataset, write_survey_dataset, initialize_native_scene
        from .family_visualization import capture_native_views, compose_frame
        from .workspace_pose import controller, _merge_pose, _merge_pose_heading_aligned_v1, _measure_hands
        from .workspace_workflow import WorkspaceWorkflow, ITEMS
        self.np, self.mn, self.hs = np, mn, hs
        self.repo, self.out = Path(repo).resolve(), Path(out).resolve()
        self.out.mkdir(parents=True, exist_ok=False)
        (self.out/'snapshots').mkdir()
        self.tick, self.dt, self.frames, self.max_seconds = 0, .1, 0, float(max_seconds)
        self.jobs, self.events, self.pose_records, self.visualizers, self.walk_samples = {}, [], [], {}, []
        self.work_samples=[]
        self.native_steps=[]
        self.pose, self.work_targets, self.error, self.writer = None, None, None, None
        self.work_motion = None
        self.work_motion_links=[];self.work_actual_motion=None
        self.diagnostic_pose_kind=None
        self.pose_gate_records=[];self.pose_gate_capture_active=False
        self.pose_alignment_records=[];self.pose_method=pose_method
        self.runtime_version='workspace_root_heading_once_v1_paused_prerequisite'if pose_method=='root_heading_once_v1'else'workspace_original_pose_v1'
        if pose_method not in ('original','root_heading_once_v1'):raise ValueError('Unknown workspace pose method')
        self.capture_views, self.compose = capture_native_views, compose_frame
        self.merge_pose, self.measure_hands = _merge_pose, _measure_hands
        if pose_method=='root_heading_once_v1':
            self.merge_pose=lambda *args,**kwargs:_merge_pose_heading_aligned_v1(*args,**kwargs,
                diagnostic_sink=self.record_pose_alignment)
        self.flow = WorkspaceWorkflow(private_policy)
        self.inventory = json.loads((self.repo/'assets/workspace_relocation_v2.json').read_text())
        self.asset_rows = {r['id']:r for r in self.inventory['assets']}
        source_paths = ['src/household_state_bench/workspace_native.py',
                        'src/household_state_bench/__init__.py',
                        'src/household_state_bench/workspace_pose.py',
                        'src/household_state_bench/workspace_workflow.py',
                        'src/household_state_bench/workspace_inputs.py',
                        'src/household_state_bench/workspace_evidence.py',
                        'src/household_state_bench/workspace_transport.py',
                        'src/household_state_bench/native_family_pose.py',
                        'scripts/run_workspace_reference.py',
                        'scripts/run_workspace_audit.py',
                        'src/household_state_bench/native_runtime_adapter.py',
                        'src/household_state_bench/family_visualization.py',
                        'src/household_state_bench/family_navigation.py',
                        'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py',
                        'benchmark/definitions/private_tasks.json', 'assets/workspace_relocation_v2.json',
                        'benchmark/scenarios/workspace_relocation_v2/definition.json',
                        'benchmark/scenarios/workspace_relocation_v2/motion_bindings.json',
                        'benchmark/scenarios/workspace_relocation_v2/inference_protocol.json',
                        'benchmark/scenarios/workspace_relocation_v2/private/human_policies.json']
        self.source_freeze = []
        for relative in source_paths:
            p = self.repo/relative
            if not p.is_file():
                raise FileNotFoundError('Required source closure missing: '+relative)
            target = self.out/'source_snapshot'/relative
            target.parent.mkdir(parents=True, exist_ok=True);shutil.copyfile(p, target)
            self.source_freeze.append(dict(path=relative, sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        asset_freeze = []
        for row in self.inventory['assets']:
            for field, digest_key in [('mesh','mesh_sha256'),('object_config','config_sha256'),('source_record','source_sha256')]:
                p = self.repo/row[field]
                actual = hashlib.sha256(p.read_bytes()).hexdigest()
                if actual != row[digest_key]:raise RuntimeError('Pinned asset differs: '+row[field])
                asset_freeze.append(dict(path=row[field], sha256=actual))
        self.write('run_config.json',dict(seed=int(seed),private_policy=private_policy,
            pose_method=pose_method,runtime_version=self.runtime_version,pose_transition_implemented=False if pose_method!='original'else None,
            source_snapshot=self.source_freeze, asset_files=asset_freeze,
            stage='PAUSED_ROOT_HEADING_PREREQUISITE'if pose_method!='original'else'NEW_SCRIPTED_KINEMATIC_WORKSPACE_REFERENCE', model_calls=0, training_steps=0,
            one_laptop_native_ID_entire_run=True, physical_hinge_OS_plug_simulation=False,
            attribute_policy=self.inventory['native_attribute_policy']))
        definition=json.loads((self.repo/'benchmark/scenarios/workspace_relocation_v2/definition.json').read_text())
        self.transport_candidate=definition['prospective_layout_candidate']
        self.grip_anchors={k:self.asset_rows['laptop_open'if k=='laptop'else k]['grip_local_m']for k in ITEMS}
        if definition['work_threshold_seconds']!=self.flow.durations:
            raise ValueError('Definition/runtime work thresholds differ')
        self.runtime = json.loads(Path(runtime_path).read_text())
        self.runtime['output'], self.runtime['object_template_dirs'] = str(self.out), []
        api_checks=[]
        for row in definition['installed_native_API_source_pins']:
            p=Path(self.runtime['partnr_root'])/row['partnr_relative_path']
            actual=hashlib.sha256(p.read_bytes()).hexdigest()
            if actual!=row['sha256']:raise RuntimeError('Installed native API source differs: '+str(p))
            api_checks.append(dict(path=str(p),sha256=actual))
        self.write('installed_native_API_checks.json',api_checks)
        self.write('runtime_paths.json', self.runtime)
        self.write('runtime_input_freeze.json',dict(runtime_file_sha256=hashlib.sha256(Path(runtime_path).read_bytes()).hexdigest(),
            files=[dict(role=role,path=self.runtime[role],sha256=hashlib.sha256(Path(self.runtime[role]).read_bytes()).hexdigest())
                   for role in ('dataset','humanoid_urdf','humanoid_motion')],
            limit='Scene configuration SHA is measured by initializer. No claim of whole-scene closure rehash or model payload hash.'))
        with gzip.open(self.runtime['dataset'],'rt') as stream:source=json.load(stream)
        episode_id = 'survey_workspace_reference_'+str(seed)
        scaffold=build_scene_survey_dataset(source,'9502',episode_id)
        dataset=self.out/'scene_scaffold.json.gz';write_survey_dataset(dataset,scaffold)
        self.init_audit={}
        self.env,_,self.episode=initialize_native_scene(self.runtime,dataset,episode_id,int(seed),self.out,
                                                       initialization_audit=self.init_audit)
        self.sim=self.env.sim;self.rom=self.sim.get_rigid_object_manager()
        import sys
        bindings=[]
        for row in definition['installed_native_API_source_pins']:
            module=sys.modules.get(row['module_name'])
            path=Path(module.__file__).resolve()if module is not None and getattr(module,'__file__',None)else None
            if path is None or hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
                raise RuntimeError('Loaded native arm/base API binding differs: '+row['module_name'])
            bindings.append(dict(module=row['module_name'],loaded_path=str(path),sha256=row['sha256']))
        self.write('loaded_native_API_bindings.json',bindings)
        self.write('native_runtime_versions.json',dict(python=sys.version,executable=sys.executable,
            habitat_sim=getattr(self.hs,'__version__','unreported'),numpy=np.__version__,
            torch=getattr(sys.modules.get('torch'),'__version__','unreported')))
        self.world_start=float(self.sim.get_world_time())
        self.flow.time=self.world_start
        from habitat_llm.agent.env.evaluation.predicate_wrappers import SimBasedPredicates
        self.predicate=SimBasedPredicates
        self.walk=controller(self.env,1)
        task_doc=json.loads((self.repo/'benchmark/definitions/private_tasks.json').read_text())
        task=next(t for t in task_doc if t['case_id']=='9502')
        self.furniture={f['id']:f for f in task['locations']}
        self.hidden_furniture=[]
        for name in ('table_10','table_32','chair_33','chair_34','chair_35','chair_36'):
            handle=self.furniture[name]['handles'][0];obj=self.rom.get_object_by_handle(handle)
            if obj is None:raise RuntimeError('Declared replacement furniture missing: '+name)
            self.hidden_furniture.append(dict(name=name,native_id=int(obj.object_id),before_transform=np.asarray(obj.transformation).tolist()))
            obj.motion_type=hs.physics.MotionType.KINEMATIC;obj.collidable=False
            obj.translation=mn.Vector3(0,-1200-len(self.hidden_furniture),0)
        self.spawn_audit=[]
        self.desks={k:self.spawn('desk',k)for k in ('old_desk','new_desk')}
        self.centers={'old_desk':np.asarray([-6.81024,.001,-7.67095]),'new_desk':np.asarray([-2.88099,.001,-2.06221])}
        if any(list(self.centers[k])!=definition['source_layout'][k]for k in self.centers):
            raise ValueError('Definition/runtime desk layout differs')
        self.tops={}
        for name,obj in self.desks.items():
            obj.translation=mn.Vector3(self.centers[name]);self.tops[name]=float(obj.translation[1]+obj.collision_shape_aabb.max[1])
            obj.motion_type=hs.physics.MotionType.STATIC
            if float(np.max(np.abs(np.asarray(obj.translation)-self.centers[name])))>1e-5:raise RuntimeError('Desk pose ignored')
        self.chair=self.spawn('chair','workspace_chair');self.chair.translation=mn.Vector3(-4.10,.002,-2.80)
        self.chair.rotation=mn.Quaternion.rotation(mn.Rad(math.pi/2),mn.Vector3.y_axis());self.chair.motion_type=hs.physics.MotionType.STATIC
        self.items={k:self.spawn('laptop_open'if k=='laptop'else k,k)for k in ITEMS}
        self.initial_ids={k:int(o.object_id)for k,o in self.items.items()}
        self.flow.bind(self.initial_ids)
        self.anchors=self.transport_candidate['anchors']
        for key,obj in self.items.items():
            point=np.asarray(self.grip_anchors[key])
            if np.any(point<np.asarray(obj.aabb.min)-.02)or np.any(point>np.asarray(obj.aabb.max)+.02):
                raise RuntimeError('Declared grip anchor outside measured native body bounds: '+key)
        self.last_placed={}
        for key in ITEMS:self.place_item(key,'old_desk')
        self.context={'monitor':self.spawn('monitor','monitor'),'usb_dock':self.spawn('usb_dock','usb_dock')}
        for key,obj in self.context.items():
            row=self.transport_candidate['new_desk_context'][key]
            self.place_at(obj,'new_desk',row['offset_xz_m'],row['yaw_radians'])
        settings=hs.NavMeshSettings();settings.set_defaults()
        settings.agent_radius,settings.agent_height,settings.agent_max_climb=.25,1.5,.20
        settings.include_static_objects=True
        if not self.sim.recompute_navmesh(self.sim.pathfinder,settings):raise RuntimeError('Custom layout navmesh failed')
        self.set_ground(1,self.route(1,self.focus('prepare_laptop'))[-1],self.focus('prepare_laptop'))
        self.set_ground(0,self.route(0,self.items['keyboard'].translation)[-1],self.items['keyboard'].translation)
        self.font=next((p for directory in ('/usr/share/fonts','/usr/local/share/fonts')for p in Path(directory).rglob('*')
                       if p.suffix.lower()in('.ttf','.otf','.ttc')and any(s in p.name.lower()for s in('notosanscjk','nanumgothic','notosanskr'))),None)
        self.metadata=(self.out/'frame_metadata.jsonl').open('x',encoding='utf-8')
        initial=self.observation()
        if any(initial['supports'][k]!='old_desk'or not initial['stable'][k]for k in ITEMS):raise RuntimeError('Initial released support failed')
        self.flow.validate(initial)
        self.initial_layout=self.layout_audit()
        self.write('initial_layout_audit.json',self.initial_layout)
        if self.initial_layout['conservative_visual_AABB_overlaps']:raise RuntimeError('Initial movable/context mesh AABBs overlap')
        self.write('initial_geometry.json',dict(initialization=self.init_audit,objects=self.object_audit(),
            spawn=self.spawn_audit,hidden_original_furniture=self.hidden_furniture,centers={k:v.tolist()for k,v in self.centers.items()},
            tops=self.tops,source_episode_membership='empty scaffold; task-specific reference FSM, not official PARTNR scoring'))

    def spawn(self,key,instance):
        row=self.asset_rows[key];manager=self.sim.get_object_template_manager()
        ids=manager.load_configs(str(self.repo/row['object_config']))
        if not ids:raise RuntimeError('Missing native template '+key)
        attr=manager.get_template_by_id(ids[0])
        before=dict(com=list(attr.com),compute_COM_from_shape=bool(attr.compute_COM_from_shape),mass=float(attr.mass),margin=float(attr.margin))
        # Explicit frozen policy preserves original author frame/scale. Mass is
        # not overridden; both original and effective values are recorded.
        attr.compute_COM_from_shape=False;attr.com=self.mn.Vector3(0,0,0);attr.margin=.001
        template=manager.register_template(attr,'workspace_v2_'+instance)
        obj=self.rom.add_object_by_template_id(template);obj.motion_type=self.hs.physics.MotionType.KINEMATIC
        self.spawn_audit.append(dict(instance=instance,asset=key,native_id=int(obj.object_id),before_attributes=before,
            after_attributes=dict(com=list(attr.com),compute_COM_from_shape=False,mass=float(attr.mass),margin=float(attr.margin)),
            visual_aabb=[list(obj.aabb.min),list(obj.aabb.max)],collision_aabb=[list(obj.collision_shape_aabb.min),list(obj.collision_shape_aabb.max)]))
        return obj

    def place_at(self,obj,station,offset,yaw=0.):
        q=self.mn.Quaternion.rotation(self.mn.Rad(yaw),self.mn.Vector3.y_axis())
        obj.rotation=q
        lo,hi=self.np.asarray(obj.collision_shape_aabb.min),self.np.asarray(obj.collision_shape_aabb.max)
        # Author origins are bottom-centred and yaw does not change Y bounds.
        p=self.centers[station].copy();p[0]+=offset[0];p[2]+=offset[1];p[1]=self.tops[station]-float(lo[1])+.002
        obj.translation=self.mn.Vector3(p)
        return p

    def place_item(self,key,station):
        physical='new_desk'if station=='cable_storage'else station
        p=self.place_at(self.items[key],physical,self.anchors[physical][key],math.pi if physical=='new_desk'else 0.)
        self.last_placed[key]=p.copy();return p

    def supported(self,obj,station):
        return bool(self.predicate.is_on_top(self.sim,[obj.handle],[self.desks[station].handle]).is_satisfied)

    def observation(self):
        supports,held,stable={},{},{}
        for key,obj in self.items.items():
            held[key]=self.holder(key)
            support=None if held[key]else 'new_desk'if self.supported(obj,'new_desk')else 'old_desk'if self.supported(obj,'old_desk')else None
            stable[key]=bool(held[key]is None and float(self.np.linalg.norm(self.np.asarray(obj.translation)-self.last_placed[key]))<=.10)
            if key=='usb_cable'and support=='new_desk':
                anchor=self.destination(key);delta=self.np.asarray(obj.translation)-anchor
                if float(self.np.linalg.norm(delta[[0,2]]))<=.08:support='cable_storage'
            supports[key]=support
        reach=self.hand_distances()if self.pose else []
        return dict(supports=supports,held_by=held,stable=stable,native_ids={k:int(o.object_id)for k,o in self.items.items()},
            human_hands_free=not self.grasp(1).is_grasped,both_hands_free=all(not self.grasp(i).is_grasped for i in(0,1)),
            human_reach_valid=bool(reach and max(reach)<=.12))

    def destination(self,key):
        p=self.centers['new_desk'].copy();p[0]+=self.anchors['new_desk'][key][0];p[2]+=self.anchors['new_desk'][key][1];p[1]=self.tops['new_desk'];return p

    def destination_root(self,key):
        p=self.destination(key)
        p[1]=self.tops['new_desk']-float(self.items[key].collision_shape_aabb.min[1])+.002
        return p

    def face_target(self,uid,target):
        actor=self.actor(uid);delta=self.np.asarray(target)-self.np.asarray(actor.base_pos)
        desired=math.atan2(-float(delta[2]),float(delta[0]))
        turn=(desired-float(actor.base_rot)+math.pi)%(2*math.pi)-math.pi
        actor.base_rot=float(actor.base_rot)+max(-.15,min(.15,turn));actor.update()
        return abs(turn)<=.015

    def object_audit(self):
        return {k:dict(native_id=int(o.object_id),handle=o.handle,position=list(o.translation),
                       transform=self.np.asarray(o.transformation).tolist(),holder=self.holder(k),
                       rotation_xyzw=list(o.rotation.vector)+[o.rotation.scalar],
                       old_support=self.supported(o,'old_desk'),new_support=self.supported(o,'new_desk'))for k,o in self.items.items()}

    def layout_audit(self):
        objects={**self.items,**self.context};boxes={}
        for key,obj in objects.items():
            points=[self.np.asarray(obj.transformation.transform_point(self.mn.Vector3(x,y,z)))
                    for x in (obj.aabb.min[0],obj.aabb.max[0])
                    for y in (obj.aabb.min[1],obj.aabb.max[1])for z in (obj.aabb.min[2],obj.aabb.max[2])]
            boxes[key]=dict(min_world=self.np.min(points,axis=0).tolist(),max_world=self.np.max(points,axis=0).tolist())
        overlaps=[];keys=list(boxes)
        for i,a in enumerate(keys):
            for b in keys[i+1:]:
                extent=self.np.minimum(boxes[a]['max_world'],boxes[b]['max_world'])-self.np.maximum(boxes[a]['min_world'],boxes[b]['min_world'])
                if self.np.all(extent>.003):overlaps.append([a,b])
        return dict(boxes=boxes,conservative_visual_AABB_overlaps=overlaps,
                    scope='Conservative visual geometry, not force/contact collision validation')

    def apply_work_motion(self):
        """Bounded authored hand-work interpolation; actual FK is checked after.

        No keyboard/OS/connector events are simulated. Normalized native joint
        quaternions avoid invalid linear quaternion interpolation.
        """
        if not self.work_motion:return
        a,b=self.work_motion
        alpha=.5-.5*math.cos(2*math.pi*float(self.sim.get_world_time())/.8)
        joints=self.np.asarray(a)*(1-alpha)+self.np.asarray(b)*alpha
        # Source skeleton stores four-value spherical joint positions. Resolve
        # actual offsets/counts instead of assuming the whole vector is xyzw.
        obj=self.actor(1).sim_obj
        for link in obj.get_link_ids():
            if int(obj.get_link_num_joint_pos(link))==4:
                start=int(obj.get_link_joint_pos_offset(link));q=joints[start:start+4]
                norm=float(self.np.linalg.norm(q))
                if norm<1e-9:raise RuntimeError('Degenerate native work quaternion')
                joints[start:start+4]=q/norm
        self.pose.joints=joints.tolist();self.pose.apply()

    def step_native(self,before_commands=None):
        before=float(self.sim.get_world_time())
        if before_commands is not None and abs(before-before_commands)>1e-8:
            self.native_steps.append(dict(status='UNEXPECTED_COMMAND_CLOCK_ADVANCE',before_commands=before_commands,
                                          before_step=before,requested_seconds=self.dt))
            raise RuntimeError('Kinematic dispatch advanced native time before the explicit step')
        self.sim.step_physics(self.dt)
        after=float(self.sim.get_world_time())
        receipt=dict(attempt_index=len(self.native_steps)+1,before_seconds=before,after_seconds=after,
                     requested_seconds=self.dt,actual_seconds=after-before,status='CLOCK_VALIDATION_PENDING')
        self.native_steps.append(receipt)
        # Preserve the attempted interval even when validation raises.
        elapsed=measured_native_delta(before,after,self.dt)
        self.tick+=1
        receipt.update(tick=self.tick,status='VALID')
        return elapsed

    def start_work_measurement(self,kind):
        from .native_family_pose import _world_transform
        human=self.actor(1)
        matrices={link:self.np.asarray(_world_transform(human.sim_obj.get_link_scene_node(link))).copy()
                  for link in self.work_motion_links}
        if not matrices:raise RuntimeError('No actual native wrist/finger link to measure')
        self.work_actual_motion=dict(kind=kind,baseline_joints=self.np.asarray(human.sim_obj.joint_positions).copy(),
            baseline_links=matrices,samples=0,max_joint_component_change=0.,max_native_link_rotation_change=0.)
        self.event('work_motion_baseline',kind=kind,actor='human',item=self.flow.work['item'],native_id=self.flow.work['native_id'],
            native_joints=self.work_actual_motion['baseline_joints'].tolist(),
            native_link_world_transforms={str(k):m.tolist()for k,m in matrices.items()})

    def sample_work_measurement(self):
        from .native_family_pose import _world_transform
        state=self.work_actual_motion
        if not state or not self.flow.work or state['kind']!=self.flow.work['kind']:
            raise RuntimeError('Work motion measurement is not bound to the active phase')
        human=self.actor(1);joints=self.np.asarray(human.sim_obj.joint_positions,dtype=float)
        links={link:self.np.asarray(_world_transform(human.sim_obj.get_link_scene_node(link)),dtype=float)
               for link in self.work_motion_links}
        if not self.np.isfinite(joints).all()or any(not self.np.isfinite(x).all()for x in links.values()):
            raise RuntimeError('Nonfinite native work joint/link measurement')
        joint_change=float(self.np.max(self.np.abs(joints-state['baseline_joints'])))
        link_change=max(float(self.np.max(self.np.abs(m[:3,:3]-state['baseline_links'][k][:3,:3])))for k,m in links.items())
        state['samples']+=1;state['max_joint_component_change']=max(state['max_joint_component_change'],joint_change)
        state['max_native_link_rotation_change']=max(state['max_native_link_rotation_change'],link_change)
        return dict(joint_component_change_from_start=joint_change,native_link_rotation_change_from_start=link_change,
                    native_link_world_transforms={str(k):m.tolist()for k,m in links.items()})

    def native_work_ack(self):
        state=self.work_actual_motion
        if not state or not self.flow.work:raise RuntimeError('No active work measurement')
        return dict(measurement_source='native_adapter',actor='human',item=self.flow.work['item'],
            native_id=self.flow.work['native_id'],samples=state['samples'],
            max_joint_component_change=state['max_joint_component_change'],
            max_native_link_rotation_change=state['max_native_link_rotation_change'],
            limit='Measured native joints+skeletal link rotation; not OS, keys, skin contact or skinned-vertex validation')

    def start_transport(self,uid,key):
        from .workspace_transport import grip_world
        if uid in self.jobs or self.grasp(uid).is_grasped:raise RuntimeError('Actor busy')
        actor='human'if uid else 'robot';self.flow.claim(actor,key,self.observation())
        self.jobs[uid]=dict(type='transport',key=key,phase='approach',points=self.route(uid,grip_world(self,key)),held=False)
        self.event('transport_started',actor=actor,item=key,native_id=int(self.items[key].object_id),
                   initial_rotation_xyzw=list(self.items[key].rotation.vector)+[self.items[key].rotation.scalar])

    def advance_job(self,uid,job):
        from .workspace_transport import grip_world,plan_reach,apply_reach,held_update,grasp,release_target,release
        key=job['key']
        if job['type']=='work_approach':
            if job['phase']=='approach_work':
                if not self.move_along(uid,job['points']):return False
                job['phase']='align_work'
            if not self.face_target(uid,self.focus(job['work_kind'])):return False
            self.make_pose(job['work_kind']);self.flow.start_work(job['work_kind'],self.observation())
            self.start_work_measurement(job['work_kind'])
            self.event('work_native_pose_started',kind=job['work_kind'],item=key,hand_errors_m=self.hand_distances())
            return True
        if job['phase']=='approach':
            if not self.move_along(uid,job['points']):return False
            job['phase']='align_grasp'
        if job['phase']=='align_grasp':
            if not self.face_target(uid,grip_world(self,key)):return False
            job['reach']=plan_reach(self,uid,grip_world(self,key),item=key,phase='grasp');job['phase']='reach_grasp';return False
        if job['phase']=='reach_grasp':
            if not apply_reach(self,uid,job['reach']):return False
            grasp(self,uid,key,job);job.update(phase='carry',held=True,points=self.route(uid,self.destination_root(key)))
            return False
        if job['phase']=='carry':
            arrived=self.move_along(uid,job['points']);held_update(self,uid,key,job)
            if not arrived:return False
            job['phase']='align_release'
        if job['phase']=='align_release':
            aligned=self.face_target(uid,self.destination_root(key));held_update(self,uid,key,job)
            if not aligned:return False
            # Release reach may move the human's arm: do not restore the carry
            # arm lock over the actual interpolated reach.
            job.pop('carry_arm',None)
            job['reach']=plan_reach(self,uid,release_target(self,uid,key,job),item=key,phase='release');job['phase']='reach_release';return False
        if job['phase']=='reach_release':
            reached=apply_reach(self,uid,job['reach']);held_update(self,uid,key,job)
            if not reached:return False
            release(self,uid,key,job);job['held']=False;job['phase']='retract'
            job['reach']['index']=0;job['reach']['previous_ee']=self.np.asarray(self.actor(uid).ee_transform(0).translation).copy()
            return False
        if job['phase']=='retract':return apply_reach(self,uid,job['reach'],reverse=True)
        return False

    def schedule(self):
        # Simultaneous choices are serialized as ordinary exclusive claims.
        # The human can claim useful cleanup/transport when free; the robot is
        # not banned from it and sees the resulting actual ownership.
        if 1 not in self.jobs and not self.flow.work:
            choice=self.flow.human_choice(self.observation())
            if choice['kind']=='work':
                self.jobs[1]=dict(type='work_approach',key=choice['item'],work_kind=choice['work_kind'],
                    phase='approach_work',points=self.route(1,self.focus(choice['work_kind'])),held=False)
            elif choice['kind']=='transport':self.start_transport(1,choice['item'])
        if 0 not in self.jobs:
            options=self.flow.help_set(self.observation())
            if options[0]!=('WAIT',):self.start_transport(0,options[0][1])

    def current_action(self,uid):
        if uid==1 and self.diagnostic_pose_kind:return 'HYPOTHETICAL_POSE_CHECK '+self.diagnostic_pose_kind
        if uid==1 and self.flow.work:return 'WORK '+self.flow.work['kind']
        job=self.jobs.get(uid)
        if not job:return 'WAIT'
        if job['type']=='work_approach':return 'NAVIGATE '+job['key']
        if job['phase']=='retract':return 'RETRACT_HAND '+job['key']
        if job['phase']in('reach_grasp','reach_release'):return 'REACH '+job['key']
        if job['phase']in('align_grasp','align_release'):return 'TURN '+job['key']
        return ('CARRY 'if job.get('held')else 'APPROACH ')+job['key']

    def capture_now(self):
        labels=[dict(key=k,label=k,world_point=list(o.translation))for k,o in {**self.items,**self.context}.items()]
        labels += [dict(key=k,label=k,world_point=[self.centers[k][0],self.tops[k],self.centers[k][2]])for k in self.desks]
        labels += [dict(key=k,label=k,world_point=list(self.actor(uid).base_pos))for uid,k in((0,'robot'),(1,'human'))]
        before=float(self.sim.get_world_time())
        views=self.capture_views(self.sim,robot=self.actor_packet(0),human=self.actor_packet(1),
            overhead=dict(eye=[-9.3,13.3,-2.0],target=[-9.3,.3,-1.99]),labels=labels,
            human_work_target=self.np.mean(self.work_targets,axis=0).tolist()if self.work_targets else None,
            visualizers=self.visualizers,occlusion_test=self.camera_clear,
            resolutions={'bird':(900,1200),'robot':(400,776),'human':(400,776)})
        self.visualizers=views['visualizers']
        if float(self.sim.get_world_time())!=before:raise RuntimeError('Capture advanced native time')
        return views

    def render(self,snapshot=None,record=True,final_hold=False,export_sample=False):
        from .workspace_inputs import export_input
        views=self.capture_now()
        current=dict(tick=int(self.tick),native_time_seconds=float(self.sim.get_world_time()),frame_id=int(self.frames),
                     ack_id=len(self.events),robot_action=self.current_action(0),human_action=self.current_action(1),
                     captions=[],current_objects=[],final_hold=bool(final_hold))
        if export_sample:
            export_input(self.repo,self.out/'model_input_samples'/snapshot,views,current,
                         provenance=dict(camera_metadata=views['cameras'],ack_record_path='events.json'))
        viewer=dict(current)
        viewer['captions']=['HYPOTHETICAL DIAGNOSTIC / NO WORK COMMIT'if self.pose_gate_capture_active else
                            'HYPOTHETICAL POSE CHECK / NO WORK COMMIT'if self.diagnostic_pose_kind else 'Free shared table and resume at dedicated desk.',
                            'Standing work is an authored kinematic abstraction.',
                            'VIEWER ONLY: '+str(len(self.flow.completed_work))+'/5 work ACKs; cable '+str(self.observation()['supports']['usb_cable'])]
        image=self.compose(views,viewer,dict(both_hands_free=self.observation()['both_hands_free']),
                            size=(1600,1200),font_path=self.font,title='Workspace HYPOTHETICAL DIAGNOSTIC | NO WORK COMMIT'if self.pose_gate_capture_active else
                            'Workspace hypothetical pose probe | SCRIPTED REFERENCE'if self.diagnostic_pose_kind else 'Workspace relocation | SCRIPTED REFERENCE')
        if record:
            raw_rows=[]
            if not final_hold:
                directory=self.out/'raw_frames'/('%06d'%self.frames);directory.mkdir(parents=True,exist_ok=False)
                for name in ('bird','human','robot'):
                    p=directory/(name+'.png');views['frames'][name].save(p,format='PNG',compress_level=1)
                    raw_rows.append(dict(view=name,path=p.relative_to(self.out).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
                self.last_raw_rows=raw_rows
            else:raw_rows=self.last_raw_rows
            if self.writer:self.writer.append_data(self.np.asarray(image))
            self.metadata.write(json.dumps(dict(current,cameras=views['cameras'],raw_images=raw_rows,
                same_tick_native_time=True,contains_demo_overlay=True,model_input=False),ensure_ascii=False)+'\n');self.metadata.flush()
            self.frames+=1
        if snapshot:
            image.save(self.out/'snapshots'/(snapshot+'.png'))
            for name,raw in views['frames'].items():raw.save(self.out/'snapshots'/(snapshot+'_raw_'+name+'.png'))
        return image

    def setup_probe(self):
        # Hypothetical future work targets are diagnostic-only, never model inputs.
        before=dict(time=float(self.sim.get_world_time()),objects=self.object_audit(),workflow=self.flow.snapshot())
        human=self.actor(1);original=(list(human.sim_obj.joint_positions),self.mn.Matrix4(human.offset_transform),self.mn.Matrix4(human.base_transformation))
        records=[]
        try:
            for kind in ('prepare_laptop','install_keyboard','install_mouse','configure_laptop','typing'):
                self.diagnostic_pose_kind=kind
                human.set_joint_transform(*original);target=self.focus(kind,hypothetical=True)
                self.set_ground(1,self.route(1,target)[-1],target);self.make_pose(kind,hypothetical=True)
                self.render('probe_'+kind,record=False);records.append(self.pose_records[-1]);self.release_pose()
        finally:
            self.release_pose();human.set_joint_transform(*original);human.update()
            self.diagnostic_pose_kind=None
        after=dict(time=float(self.sim.get_world_time()),objects=self.object_audit(),workflow=self.flow.snapshot())
        restore=max(float(self.np.max(self.np.abs(self.np.asarray(a)-self.np.asarray(b))))for a,b in zip(
            original,(list(human.sim_obj.joint_positions),human.offset_transform,human.base_transformation)))
        result=dict(status='LAYOUT_AND_HYPOTHETICAL_POSE_PREREQUISITE_PASS'if before==after and restore<=1e-5 else 'FAIL',
            pose_method=self.pose_method,entry_exit_transition_implemented=False,
            records=records,world_time_unchanged=before['time']==after['time'],objects_unchanged=before['objects']==after['objects'],
            workflow_unchanged=before['workflow']==after['workflow'],human_restore_max_error=restore,
            motor_commands=0,control_ticks=self.tick,scope='New layout and hypothetical standing reach only; no task work committed')
        self.write('setup_probe.json',result)
        if result['status']=='FAIL':raise RuntimeError('Setup probe invariance failed')
        self.render('initial',record=False,export_sample=True)
        return result

    def run(self):
        if self.pose_method!='original':raise RuntimeError('Aligned heading runtime is paused setup prerequisite only; entry/exit transition not implemented')
        from .workspace_transport import held_update
        import imageio.v2 as imageio
        self.writer=imageio.get_writer(str(self.out/'workspace_reference.mp4'),fps=10,codec='libx264',quality=7,macro_block_size=1)
        self.render('initial',export_sample=True)
        while float(self.sim.get_world_time())-self.world_start<self.max_seconds and(not self.flow.complete(self.observation())or self.jobs):
            before_commands=float(self.sim.get_world_time())
            self.schedule()
            for uid,job in list(self.jobs.items()):
                if self.advance_job(uid,job):del self.jobs[uid]
            idle_before_step=[uid for uid in (0,1)if uid not in self.jobs and not(uid==1 and self.flow.work)]
            actual_delta=self.step_native(before_commands)
            for uid,job in self.jobs.items():
                if job.get('held'):held_update(self,uid,job['key'],job)
            if self.pose:
                self.apply_work_motion()
                measured_motion=self.sample_work_measurement()
                self.work_samples.append(dict(tick=self.tick,native_time_seconds=float(self.sim.get_world_time()),
                    kind=self.flow.work['kind']if self.flow.work else None,
                    joints=list(self.actor(1).sim_obj.joint_positions),hand_errors_m=self.hand_distances(),
                    actual_hands=[x.tolist()for x in self.measure_hands(self.actor(1))],**measured_motion))
            active=self.flow.work['kind']if self.flow.work else None
            due=self.flow.advance(actual_delta,self.observation())
            if active and self.flow.work is None:raise RuntimeError('Native work invalidated; failure preserved')
            sample=None
            if due:
                ack=self.native_work_ack()
                self.flow.commit_work(self.observation(),ack)
                self.event('work_native_ACK',kind=active,item=ack['item'],native_id=ack['native_id'],
                           hand_errors_m=self.hand_distances(),native_motion_measurement=ack,success=True)
                self.release_pose();sample='commit_'+active
            for uid in idle_before_step:
                self.event('observed_WAIT',actor='human'if uid else 'robot',native_ticks=1,
                           interval_seconds=actual_delta,reason='No active native job throughout this interval')
            self.render(sample,export_sample=bool(sample))
            if self.tick%10==0:self.write('progress.json',dict(tick=self.tick,native_time_seconds=float(self.sim.get_world_time()),
                state=self.flow.snapshot(),robot_action=self.current_action(0),human_action=self.current_action(1)))
        if not self.flow.complete(self.observation())or self.jobs:raise RuntimeError('Current task deadline before full setup/cleanup')
        final_layout=self.layout_audit();self.write('final_layout_audit.json',final_layout)
        if final_layout['conservative_visual_AABB_overlaps']:raise RuntimeError('Final mesh AABBs overlap')
        self.render('final',record=False,export_sample=True)
        for _ in range(20):self.render(final_hold=True)

    def close(self,setup_only=False):
        try:
            self.release_pose()
            if self.writer:self.writer.close()
            if hasattr(self,'metadata'):self.metadata.close()
            self.write('events.json',self.events)
            self.write('private_workflow_events.json',self.flow.events)
            self.write('native_work_samples.json',self.work_samples)
            self.write('native_step_clock.json',self.native_steps)
            obs,observation_error=None,None
            if hasattr(self,'last_placed'):
                try:obs=self.observation()
                except Exception as failure:observation_error=repr(failure)
            self.write('result.json',dict(status='ERROR'if self.error else 'SETUP_ONLY'if setup_only else 'COMPLETE',
                error=self.error,partial_observation_error=observation_error,
                success=bool(obs and self.flow.complete(obs)and not self.jobs),tick=self.tick,
                native_time_seconds=float(self.sim.get_world_time())if hasattr(self,'sim')else None,video_frames=self.frames,
                native_start_seconds=getattr(self,'world_start',None),
                state=self.flow.snapshot(),observation=obs,objects=self.object_audit()if obs else {},
                human_poses=self.pose_records,native_walk_samples=self.walk_samples,model_calls=0,optimizer_steps=0,
                current_native_ids_unchanged=bool(obs and obs['native_ids']==self.initial_ids),
                physical_hinge_OS_electricity_plug_simulated=False))
        finally:
            if hasattr(self,'env'):self.env.env.close()
    def write(self, name, value):
            (self.out / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')

    def event(self, event_type, **fields):
            self.events.append({'type': event_type, 'tick': self.tick,
                                'world_time': float(self.sim.get_world_time()) if hasattr(self, 'sim') else 0., **fields})

    def actor(self, uid):
            return self.sim.agents_mgr[uid].articulated_agent

    def grasp(self, uid):
            return self.sim.agents_mgr[uid].grasp_mgr

    def holder(self, key):
            obj = self.items[key]
            for uid, name in ((0, 'robot'), (1, 'human')):
                if self.grasp(uid).is_grasped and self.grasp(uid).snap_idx == obj.object_id:
                    return name
            return None

    def route(self,uid,target):
        target=self.np.asarray(target,dtype=float)
        station=min(self.centers,key=lambda k:float(self.np.linalg.norm((target-self.centers[k])[[0,2]])))
        desired=self.np.asarray([target[0],.18,self.centers[station][2]+self.transport_candidate['front_approach_dz_m']])
        snapped=self.np.asarray(self.sim.pathfinder.snap_point(self.mn.Vector3(desired)),dtype=float)
        if not self.np.isfinite(snapped).all()or self.np.linalg.norm((snapped-desired)[[0,2]])>.04:
            raise RuntimeError('Single declared front approach is not on navmesh; no angle/radius search')
        path=self.hs.ShortestPath();path.requested_start=self.sim.pathfinder.snap_point(self.actor(uid).base_pos);path.requested_end=self.mn.Vector3(snapped)
        if not self.sim.pathfinder.find_path(path):raise RuntimeError('No native route to fixed front approach')
        self.event('fixed_front_route',actor='human'if uid else 'robot',station=station,
                   declared=desired.tolist(),actual_navmesh_point=snapped.tolist(),geodesic_distance=float(path.geodesic_distance))
        return [self.np.asarray(q,dtype=float)for q in path.points][1:]or[snapped]

    def set_ground(self, uid, point, face):
            actor = self.actor(uid)
            delta = self.np.asarray(face) - self.np.asarray(point)
            actor.base_rot = math.atan2(-float(delta[2]), float(delta[0]))
            actor.base_pos = self.mn.Vector3(point)
            actor.update()

    def move_along(self,uid,points):
        actor=self.actor(uid);p=self.np.asarray(actor.base_pos,dtype=float);before=p.copy()
        if not points:return True
        delta=points[0]-p;distance=float(self.np.linalg.norm(delta));yaw=float(actor.base_rot)
        if self.np.linalg.norm(delta[[0,2]])>.001:
            desired=math.atan2(-float(delta[2]),float(delta[0]));turn=(desired-yaw+math.pi)%(2*math.pi)-math.pi
            actor.base_rot=yaw+max(-.15,min(.15,turn));actor.update()
            if abs(turn)>.17:return False
        if distance<=1.1*self.dt:p=points.pop(0)
        elif distance>1e-8:p=p+delta*(1.1*self.dt/distance)
        actor.base_pos=self.mn.Vector3(p);actor.update();travelled=float(self.np.linalg.norm(p-before))
        if travelled>.12:raise RuntimeError('Native base interval exceeds bounded path step')
        if uid==1 and travelled>1e-6:
            base=self.mn.Matrix4(actor.base_transformation);self.walk.reset(base);self.walk.translate_and_rotate_with_gait(travelled,0.)
            actor.set_joint_transform(list(self.walk.joint_pose),self.walk.obj_transform_offset,base);actor.update()
            if len(self.walk_samples)<12:self.walk_samples.append(dict(tick=self.tick,base_pos=list(actor.base_pos),
                mocap_frame=int(self.walk.walk_mocap_frame),joint_positions=list(actor.sim_obj.joint_positions)))
        return not points

    def focus(self, kind, hypothetical=False):
            key = 'keyboard' if kind == 'install_keyboard' else 'mouse' if kind == 'install_mouse' else 'laptop'
            if hypothetical and kind != 'prepare_laptop':
                p = self.destination(key)
                p[1] += .003
            else:
                p = self.np.asarray(self.items[key].translation, dtype=float).copy()
            station = 'old_desk' if kind == 'prepare_laptop' else 'new_desk'
            p[1] = self.tops[station] + (.025 if key == 'laptop' else .024)
            if key == 'laptop':
                p[2] += .05
            return p

    def make_pose(self, kind, hypothetical=False):
            center = self.focus(kind, hypothetical)
            if kind == 'install_mouse':
                targets = [center.copy(), center + self.np.asarray([-.15, 0, 0])]
            else:
                span = .10 if 'laptop' in kind or kind == 'typing' else .08
                targets = [center + self.np.asarray([-span, 0, 0]), center + self.np.asarray([span, 0, 0])]
            self.work_targets = targets
            self.pose = self.merge_pose(self.env, self.mn.Vector3(self.np.mean(targets, axis=0)),
                [self.mn.Vector3(x) for x in targets], face_target=True)
            key='keyboard'if kind=='install_keyboard'else 'mouse'if kind=='install_mouse'else 'laptop'
            obj=self.items[key];to_person=self.np.asarray(self.actor(1).base_pos)-center
            to_person[1]=0.;norm=float(self.np.linalg.norm(to_person))
            front=self.np.asarray(obj.rotation.transform_vector(self.mn.Vector3(0,0,1)))
            up=self.np.asarray(obj.rotation.transform_vector(self.mn.Vector3(0,1,0)))
            front_cosine=float(self.np.dot(front,to_person/norm))if norm>1e-6 else -1.
            yaw=float(self.actor(1).base_rot);body_forward=self.np.asarray([math.cos(yaw),0,-math.sin(yaw)])
            body_target_cosine=float(self.np.dot(body_forward,-to_person/norm))if norm>1e-6 else -1.
            self.check_pose_facing_gate(kind,hypothetical,center,targets,key,obj,to_person,norm,
                front,up,front_cosine,yaw,body_forward,body_target_cosine)
            errors = self.hand_distances()
            # A small visible wrist/finger work cycle, explicitly authored, not
            # an assertion that software or physical connectors were operated.
            from .workspace_pose import _quaternion_increment
            a=list(self.pose.joints);b=list(a);animated=[];self.work_motion_links=[]
            native=self.actor(1).sim_obj
            for link in native.get_link_ids():
                name=native.get_link_name(link).lower()
                if int(native.get_link_num_joint_pos(link))==4 and ('wrist'in name or 'index1'in name):
                    start=int(native.get_link_joint_pos_offset(link))
                    b[start:start+4]=_quaternion_increment(a[start:start+4],0,.06).tolist();animated.append(name)
                    self.work_motion_links.append(int(link))
            if not animated:raise RuntimeError('Native work cycle lacks supported wrist/finger joints')
            self.work_motion=(a,b);self.pose.joints=b;self.pose.apply()
            endpoint_errors=self.hand_distances();self.pose.joints=a;self.pose.apply()
            self.pose_records.append({'kind': kind, 'tick': self.tick, 'hand_targets': [x.tolist() for x in targets],
                'actual_hand_positions': [x.tolist() for x in self.measure_hands(self.actor(1))],
                'hand_errors_m': errors, 'motion_endpoint_hand_errors_m':endpoint_errors,
                'device_front_cosine_to_human':front_cosine,'human_forward_cosine_to_target':body_target_cosine,
                'device_up_world_y':float(up[1]),'device_front_axis_local':[0,0,1],
                'authored_motion_joints':animated,'motion_amplitude_rad':.06,'motion_period_seconds':.8,
                'native_method': self.pose.method, 'hypothetical_setup_probe': hypothetical})
            if max(errors+endpoint_errors) > .12:
                raise RuntimeError('Actual human hands cannot reach declared workspace target: ' + kind)

    def check_pose_facing_gate(self,kind,hypothetical,center,targets,key,obj,to_person,norm,
                               front,up,front_cosine,yaw,body_forward,body_target_cosine):
        """Persist the current locals, then retain the original three-way gate.

        Stable-base +X is a diagnostic comparison only. It never substitutes
        for the original base_rot getter in the decision or corrects a pose.
        """
        record=dict(kind=kind,hypothetical=bool(hypothetical),tick=self.tick,
            item=key,native_id=int(obj.object_id),center_target=[float(v)for v in center],
            hand_targets=[[float(v)for v in x]for x in targets],to_person=[float(v)for v in to_person],norm=float(norm),
            device_front_world=[float(v)for v in front],device_up_world=[float(v)for v in up],
            device_front_cosine_to_human=float(front_cosine),base_rot_getter=float(yaw),
            getter_body_forward_world=[float(v)for v in body_forward],human_forward_cosine_to_target=float(body_target_cosine),
            device_up_world_y=float(up[1]),thresholds=dict(front=.2,body=.8,up=.95),
            disjuncts=dict(front=bool(front_cosine<.2),body=bool(body_target_cosine<.8),up=bool(float(up[1])<.95)),
            diagnostic_measurement_errors={},diagnostic_capture=dict(status='NOT_ATTEMPTED'))
        record['original_gate_rejected']=any(record['disjuncts'].values())
        human=self.actor(1)
        def measure(name,read):
            try:record[name]=read()
            except Exception as error:record['diagnostic_measurement_errors'][name]=repr(error)
        measure('native_time_seconds',lambda:float(self.sim.get_world_time()))
        measure('actual_EE_world',lambda:[[float(v)for v in x]for x in self.measure_hands(human)])
        measure('actual_EE_target_errors_m',lambda:[float(self.np.linalg.norm(self.np.asarray(a)-b))
            for a,b in zip(record['actual_EE_world'],targets)])
        measure('human_base_pos',lambda:[float(v)for v in human.base_pos])
        measure('human_root_native_id',lambda:int(human.sim_obj.object_id))
        measure('human_root_transform',lambda:self.np.asarray(human.sim_obj.transformation).tolist())
        measure('human_root_rotation_xyzw',lambda:[float(v)for v in human.sim_obj.rotation.vector]+[float(human.sim_obj.rotation.scalar)])
        measure('human_base_transform',lambda:self.np.asarray(human.base_transformation).tolist())
        measure('human_offset_transform',lambda:self.np.asarray(human.offset_transform).tolist())
        measure('human_offset_transform_base',lambda:self.np.asarray(human.offset_transform_base).tolist())
        measure('human_offset_rot',lambda:float(human.offset_rot))
        measure('pose_shared_base_transform',lambda:self.np.asarray(self.pose.base).tolist())
        measure('pose_shared_offset_transform',lambda:self.np.asarray(self.pose.offset).tolist())
        measure('device_transform',lambda:self.np.asarray(obj.transformation).tolist())
        measure('device_rotation_xyzw',lambda:[float(v)for v in obj.rotation.vector]+[float(obj.rotation.scalar)])
        def base_forward_comparison():
            raw=self.np.asarray(human.base_transformation.transform_vector(self.mn.Vector3(1,0,0)),dtype=float)
            planar=raw.copy();planar[1]=0.;length=float(self.np.linalg.norm(planar))
            forward=planar/length if length>1e-12 else None
            return dict(axis_local=[1,0,0],raw_world=raw.tolist(),planar_norm=length,
                normalized_planar_world=forward.tolist()if forward is not None else None,
                cosine_to_target=float(self.np.dot(forward,-to_person/norm))if forward is not None and norm>1e-6 else None,
                used_for_gate=False)
        measure('stable_base_forward_comparison',base_forward_comparison)
        self.pose_gate_records.append(record)
        self.persist_pose_gate_records()
        if front_cosine<.2 or body_target_cosine<.8 or float(up[1])<.95:
            self.capture_failed_pose_gate(record)
            raise RuntimeError('Human/device work facing or upright gate failed; no angle/layout correction')

    def persist_pose_gate_records(self):
        # An I/O failure must not turn the original pose gate into another
        # exception or suppress it. The operator log remains a fallback record.
        try:self.write('pose_gate_samples.json',self.pose_gate_records)
        except Exception as error:
            print('WORKSPACE_POSE_GATE_PERSIST_ERROR '+repr(error),flush=True)
            print('WORKSPACE_POSE_GATE_RAW '+json.dumps(self.pose_gate_records,default=str),flush=True)

    def record_pose_alignment(self,record):
        if not any(row is record for row in self.pose_alignment_records):self.pose_alignment_records.append(record)
        try:self.write('pose_alignment_samples.json',self.pose_alignment_records)
        except Exception as error:
            print('WORKSPACE_HEADING_DIAGNOSTIC_IO_ERROR '+repr(error),flush=True)
            print(json.dumps(self.pose_alignment_records,default=str),flush=True)

    def capture_failed_pose_gate(self,record):
        """One marked paused capture; ordinary camera errors never mask the gate."""
        if record['diagnostic_capture']['status']!='NOT_ATTEMPTED':return
        tag='diagnostic_pose_gate_%04d_%s'%(len(self.pose_gate_records)-1,record['kind'])
        capture=record['diagnostic_capture']=dict(status='ATTEMPTED',snapshot=tag,
            record=False,export_sample=False,model_input=False,hypothetical_diagnostic=True)
        previous_kind=self.diagnostic_pose_kind;previous_active=self.pose_gate_capture_active
        try:
            capture['native_time_before']=float(self.sim.get_world_time())
            capture['tick_before']=self.tick;capture['video_frames_before']=self.frames
            self.diagnostic_pose_kind=record['kind'];self.pose_gate_capture_active=True
            self.render(tag,record=False,export_sample=False)
            capture['status']='CAPTURED'
        except Exception as error:
            capture.update(status='CAMERA_ERROR',error=repr(error))
        finally:
            self.diagnostic_pose_kind=previous_kind;self.pose_gate_capture_active=previous_active
            try:
                capture['native_time_after']=float(self.sim.get_world_time())
                capture['tick_after']=self.tick;capture['video_frames_after']=self.frames
                capture['native_time_unchanged']=capture.get('native_time_before')==capture['native_time_after']
                capture['control_and_frames_unchanged']=capture.get('tick_before')==self.tick and capture.get('video_frames_before')==self.frames
            except Exception as error:capture['post_capture_measurement_error']=repr(error)
            capture['existing_images']=[]
            for suffix in ('','_raw_bird','_raw_human','_raw_robot'):
                path=self.out/'snapshots'/(tag+suffix+'.png')
                try:
                    if path.is_file():capture['existing_images'].append(dict(path=path.relative_to(self.out).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                except Exception as error:capture.setdefault('image_inventory_errors',[]).append(repr(error))
            self.persist_pose_gate_records()

    def hand_distances(self):
            return [float(self.np.linalg.norm(a - t)) for a, t in zip(self.measure_hands(self.actor(1)), self.work_targets)]

    def release_pose(self):
            if self.pose:
                self.pose.restore()
                if self.pose.method=='workspace_root_heading_once_v1_paused_prerequisite':
                    from .workspace_pose import _heading_pose_snapshot, _heading_restore_errors
                    record=self.pose.details['heading_alignment']
                    try:
                        record['after_release_restore']=_heading_pose_snapshot(self.pose,self.env,record['center'])
                        _heading_restore_errors(record,record['after_release_restore'])
                    except Exception as error:record['release_restore_measurement_error']=repr(error)
                    self.record_pose_alignment(record)
                    if record.get('restoration_within_1e5')is not True:
                        raise RuntimeError('Aligned pose restoration measurement failed')
            self.pose, self.work_targets = None, None
            self.work_motion = None

    def actor_packet(self, uid):
            a = self.actor(uid)
            yaw = float(a.base_rot)
            return {'position': list(a.base_pos), 'forward': [math.cos(yaw), 0, -math.sin(yaw)]}

    def camera_clear(self, eye, target, actor_name):
            uid = 0 if actor_name == 'robot' else 1
            a = self.actor(uid).sim_obj
            excluded = {int(a.object_id)} | {int(x) for x in a.link_object_ids}
            if self.grasp(uid).is_grasped:
                excluded.add(int(self.grasp(uid).snap_idx))
            eye, target = self.np.asarray(eye), self.np.asarray(target)
            for shift in ([0, 0, 0], [.08, .06, 0], [-.08, .06, 0]):
                d = target + self.np.asarray(shift) - eye
                length = float(self.np.linalg.norm(d))
                hits = self.sim.cast_ray(self.hs.geo.Ray(self.mn.Vector3(eye), self.mn.Vector3(d / length)), max_distance=length).hits
                if any(int(hit.object_id) not in excluded and float(hit.ray_distance) < length - .22 for hit in hits):
                    return False
            return True
