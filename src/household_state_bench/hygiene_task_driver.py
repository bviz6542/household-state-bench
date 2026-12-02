"""Complete care workflow on the explicitly provisional, task-owned geometry profile.

The original strict reference remains available. This driver does not fabricate
its independent prerequisite receipt: operational FK, support, same-ID release
and all eight measured motions are checked during this recorded attempt.
"""
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys

from .hygiene_reference import HygieneReference, CONTROLS, ROBOT_API_SOURCE_SHA256, HUMAN_API_SOURCE_SHA256, current_terminal_valid
from .hygiene_workflow import ITEMS, MAP, NEEDS, PRIOR, POLICIES, WORKS, ContractError
from .hygiene_protocol import prompt, parse_action
from .native_mesh_frames import native_rows
from .hygiene_human_reach_v5 import HygieneHumanReachV5,HUMAN_REACH_PROFILE

GRASP_SHA = '8c42536450fef1aefc4e8f6b816eaa4e8ccfd923bc1df1d73bc08daf4dbfcb0b'
GRAMMAR = tuple(a+' '+i for a in ('SUPPLY_ITEM','RETURN_ITEM') for i in ITEMS)+('WAIT',)
MOTOR_PROFILE = 'hygiene_oral_source_seed_candidate_v23'
REFERENCE_POLICY_PROFILE = 'supply_first_human_floor_towel_cleanup_v1'


def reference_choice(options):
    """One feasible demonstration; neither a model mask nor an optimal label.

    Low floor towel return is demonstrated by the human because the robot's
    primitive remains unverified. Keep it in the common public grammar and
    retain the failed robot evidence; model evaluation is still gated.
    """
    for wanted in ('SUPPLY_ITEM','RETURN_ITEM'):
        for action,item in options:
            if action==wanted and (action,item)!=('RETURN_ITEM','face_towel'):
                return action+' '+item
    return None


def projected_approach_record(nominal,snapped):
    """One canonical SDK result is the endpoint, not a near-pose acceptance test."""
    a,b=[float(x) for x in nominal],[float(x) for x in snapped]
    if len(a)!=3 or len(b)!=3 or not all(math.isfinite(x) for x in a+b):
        raise RuntimeError('Canonical named-approach navmesh projection is nonfinite')
    delta=[y-x for x,y in zip(a,b)]
    return dict(nominal_world=a,canonical_sdk_endpoint_world=b,projection_delta_world=delta,
        projection_distance_m=math.sqrt(sum(x*x for x in delta)),projection_xz_distance_m=math.hypot(delta[0],delta[2]),
        endpoint_semantics=MOTOR_PROFILE,projection_calls=1,alternate_endpoint_search=False,
        reachability_or_grasp_success_implied=False)


def model_sample(saved, destination):
    """Adapt only three exact saved public images; retain the original exporter."""
    saved,destination=Path(saved),Path(destination)
    old=json.loads((saved/'metadata.json').read_text(encoding='utf-8'))
    if old.get('contains_private_future') is not False or len(old['model_images'])!=3:
        raise ValueError('Exactly three existing current public inputs required')
    destination.mkdir(parents=True,exist_ok=False);rows=[]
    for view,name in zip(('bird','human','robot'),old['model_images']):
        source=(saved/name).resolve()
        if not source.is_relative_to(saved.resolve()) or hashlib.sha256(source.read_bytes()).hexdigest()!=old['hashes'][name]:
            raise ValueError('Original current-image identity differs')
        target=destination/(view+'.png');shutil.copyfile(source,target)
        rows.append(dict(view=view,path=target.name,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    shutil.copyfile(saved/'prompt.txt',destination/'prompt.txt')
    metadata=dict(model_images=rows,tick=old['tick'],native_time_seconds=old['native_time_seconds'],
        original_metadata_sha256=hashlib.sha256((saved/'metadata.json').read_bytes()).hexdigest(),
        viewer_overlay_is_model_input=False,contains_private_future=False)
    (destination/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    return destination


class HygieneTaskDriver(HygieneHumanReachV5,HygieneReference):
    def __init__(self,world):
        if world.profile!='hygiene_task_geometry_hypothesis_v1':raise ValueError('Explicit task-local profile required')
        if world.plan.get('motor_profile')!=MOTOR_PROFILE:raise ValueError('Explicit v2 one-projection motor profile required')
        if world.plan.get('human_reach_profile')!=HUMAN_REACH_PROFILE:raise ValueError('Explicit one-native-mocap-seed human reach profile required')
        self.w,self.flow=world,world.flow;self.policy=world.plan['private_policy'];self.budget=world.plan['control_budget']
        if self.policy not in POLICIES:raise ValueError('Unknown private human policy')
        self.jobs={};self.actions={0:'WAIT',1:'WAIT'};self.attachments={};self.pose_records=[]
        self.access={0:None,1:None};self.motion_rows={};self.private_decisions=[];self.phase=None;self.finished=False
        self.own_feedback=[];self.robot_job=None;self.model_decisions=[];self.model_count=0
        self.actual_work_clocks=[];self.aftercare_cleared=False
        modules={'mobile_manipulator.py':'habitat.articulated_agents.mobile_manipulator',
          'robots/spot_robot.py':'habitat.articulated_agents.robots.spot_robot',
          'manipulator.py':'habitat.articulated_agents.manipulator',
          'articulated_agent_base.py':'habitat.articulated_agents.articulated_agent_base',
          'humanoids/kinematic_humanoid.py':'habitat.articulated_agents.humanoids.kinematic_humanoid',
          'humanoid_rearrange_controller.py':'habitat.articulated_agent_controllers.humanoid_rearrange_controller',
          'humanoid_base_controller.py':'habitat.articulated_agent_controllers.humanoid_base_controller',
          'grasp_manager.py':'habitat.tasks.rearrange.rearrange_grasp_manager',
          'agent_manager.py':'habitat.tasks.rearrange.articulated_agent_manager',
          'relationships.py':'habitat.sims.habitat_simulator.kinematic_relationship_manager'}
        hashes=dict(ROBOT_API_SOURCE_SHA256,**HUMAN_API_SOURCE_SHA256)
        hashes.update({'grasp_manager.py':GRASP_SHA,'agent_manager.py':'0bb334978626c8d206149bbd54e02a68a920e2c61c15182eb5f45006439f2e00',
          'humanoid_base_controller.py':'62dbdd3c3dca7ea0c20155e6ea3c256a303a6cb78f3ca5377b06982e15b6da1e',
          'relationships.py':'d5b7af86a6a025502450c6ce57f6a3487bdd3d5cc1541df2e42395883e12a163'});loaded={}
        for key,name in modules.items():
            module=importlib.import_module(name);path=Path(module.__file__).resolve()
            if hashlib.sha256(path.read_bytes()).hexdigest()!=hashes[key]:raise RuntimeError('Actual loaded native API differs: '+name)
            loaded[name]=dict(path=str(path),sha256=hashes[key])
        if type(world.actor(0)) is not sys.modules[modules['robots/spot_robot.py']].SpotRobot or type(world.actor(1)) is not sys.modules[modules['humanoids/kinematic_humanoid.py']].KinematicHumanoid:
            raise RuntimeError('Actual actor classes differ from pinned native APIs')
        world.write('native_operational_api_loaded.json',loaded)
        self.initial_rotations={k:world.mn.Quaternion(v.rotation.vector,v.rotation.scalar) for k,v in world.items.items()}
        path=world.repo/'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py'
        spec=importlib.util.spec_from_file_location('hygiene_task_walk',path);module=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=module;spec.loader.exec_module(module);self.walk=module._controller(world.env,1)
        if type(self.walk) is not sys.modules[modules['humanoid_rearrange_controller.py']].HumanoidRearrangeController:
            raise RuntimeError('Actual authored reach controller class differs from the pinned native API')
        self.client=None
        if world.plan['mode']=='qwen':
            from .public_scene_qwen import PublicSceneQwenClient
            self.client=PublicSceneQwenClient(world.plan['model_endpoint'],world.out/'model_calls',max_tokens=192)

    def event(self,kind,**fields):
        # Navigation/idle helpers describe a requested control interval before
        # physics advances. Never present that request as measured native time.
        if kind=='observed_wait' and 'duration_seconds' in fields:
            if 'requested_duration_seconds' in fields or 'duration_is_actual_elapsed' in fields:
                raise ValueError('Ambiguous requested/actual wait duration metadata')
            fields=dict(fields);fields['requested_duration_seconds']=fields.pop('duration_seconds')
            fields['duration_is_actual_elapsed']=False
        return super().event(kind,**fields)

    def nav(self,uid,target,region):
        """One fixed final approach with bounded observed-actor avoidance.

        The final goal uses the existing single SDK projection. A blocked actor
        may use two fixed geometric waypoint sides and eight radial points on the actual
        navmesh, against fixtures and the current human clearance. This changes
        its walking route, never its final goal, object poses or task layout.
        """
        if uid==1:yield from self.return_to_standing()
        w,np=self.w,self.w.np;offsets=w.layout.get('approach_offsets_m',{})
        park=uid==0 and region=='internal_robot_initial_park'
        if park:end=np.asarray(w.work_center)+np.asarray(w.layout['robot_initial_offset_m'])
        elif uid==1 and region=='internal_after_care_standby':
            end=np.asarray(w.work_center)+np.asarray(w.layout['human_initial_offset_m'])+np.asarray([0.,0.,1.])
        else:
            if region not in offsets or str(uid) not in offsets[region]:raise RuntimeError('Explicit named actor approach missing: '+region)
            end=np.asarray(target)+np.asarray(offsets[region][str(uid)])
        from .hygiene_actor_routes import connected_floor_approach
        authored_end=end.copy()
        floor_request,snap,island=connected_floor_approach(w.sim.pathfinder,w.mn.Vector3,end,np.asarray(w.actor(uid).base_pos,dtype=float))
        end=np.asarray(floor_request);snapped=np.asarray(snap,dtype=float)
        self.event('native_named_approach_projection_raw',actor_uid=uid,region=region,
            requested_world_from_object_height=authored_end.tolist(),nominal_world=end.tolist(),current_walking_island=island,
            actual_actor_start_world=np.asarray(w.actor(uid).base_pos,dtype=float).tolist(),
            canonical_sdk_endpoint_world=snapped.tolist(),projection_calls=1,motor_profile=MOTOR_PROFILE)
        record=projected_approach_record(end,snapped)
        self.event('native_named_approach_projection',actor_uid=uid,region=region,target_world=np.asarray(target).tolist(),**record)
        path=w.hs.ShortestPath();path.requested_start=w.actor(uid).base_pos;path.requested_end=w.mn.Vector3(snapped)
        if not w.sim.pathfinder.find_path(path):raise RuntimeError('No actual navmesh route to canonical named approach')
        points=[np.asarray(p,dtype=float) for p in path.points[1:]]
        if any(not np.isfinite(p).all() for p in points):raise RuntimeError('Nonfinite actual native route')
        from .family_navigation import path_clear
        added=[]
        for key,row in w.layout['fixtures'].items():
            if row['height_mode']!='floor':continue
            obj=w.fixtures[key];box=obj.aabb
            corners=[np.asarray(obj.transformation.transform_point(w.mn.Vector3(x,y,z)))
                for x in (box.min[0],box.max[0]) for y in (box.min[1],box.max[1]) for z in (box.min[2],box.max[2])]
            added.append(dict(min_world=np.min(corners,axis=0).tolist(),max_world=np.max(corners,axis=0).tolist()))
        direct_clear=path_clear([np.asarray(w.actor(uid).base_pos)]+points,added,radius=CONTROLS['added_fixture_clearance_m'])
        self.event('native_added_fixture_clearance',actor_uid=uid,region=region,boxes=added,
            inflated_radius_m=CONTROLS['added_fixture_clearance_m'],direct_route_clear=direct_clear)
        if not direct_clear:
            from .hygiene_actor_routes import static_fixture_route
            fixed=static_fixture_route(self,w.actor(uid).base_pos,snapped,added)
            self.event('native_fixed_fixture_detour',actor_uid=uid,region=region,**fixed)
            if not fixed['points']:raise RuntimeError('No actual native route around added fixture footprint')
            points=[np.asarray(p,dtype=float) for p in fixed['points']]
        self.event('native_route',actor_uid=uid,region=region,nominal_world=record['nominal_world'],
            canonical_sdk_endpoint_world=record['canonical_sdk_endpoint_world'],points=[p.tolist() for p in points],motor_profile=MOTOR_PROFILE)
        actor=w.actor(uid);self.actions[uid]='WALK toward '+region
        blocked_ticks=0;detours=0;stationary_ticks=0;previous_other_state=None
        while points:
            detour_owner=getattr(self,'access_detour_owner',None)
            if detour_owner is not None and detour_owner!=uid:
                self.actions[uid]='WAIT letting other actor pass';self.event('observed_wait',actor_uid=uid,reason='current_other_actor_collision_detour',duration_seconds=w.dt)
                yield;continue
            position=np.asarray(actor.base_pos,dtype=float);delta=points[0]-position;distance=float(np.linalg.norm(delta))
            amount=min(distance,CONTROLS['nav_speed_m_per_s']*w.dt);candidate=position+delta*(amount/max(distance,1e-9))
            other=np.asarray(w.actor(1-uid).base_pos,dtype=float)
            if np.linalg.norm(candidate[[0,2]]-other[[0,2]])<CONTROLS['actor_clearance_m']:
                blocked_ticks+=1
                from .hygiene_actor_routes import actor_motion_state
                other_actor=w.actor(1-uid)
                other_state=np.asarray(actor_motion_state(other_actor))
                if previous_other_state is None or np.max(np.abs(other_state-previous_other_state))>1e-5:stationary_ticks=0
                else:stationary_ticks+=1
                previous_other_state=other_state
                if blocked_ticks>=3 and detours<2:
                    from .hygiene_actor_routes import plan_actor_detour
                    route=plan_actor_detour(self,position,snapped,other,added)
                    self.event('native_current_actor_detour',actor_uid=uid,region=region,**route)
                    detours+=1
                    if route['points']:
                        points=[np.asarray(p,dtype=float) for p in route['points']];self.access_detour_owner=uid;blocked_ticks=0
                        continue
                # Normal preparation/release takes time. A blocked interval is
                # not a deadlock while the other actor is actually moving.
                if stationary_ticks>=120 and self.actions[1-uid].startswith('WAIT'):
                    self.event('observed_static_access_deadlock',actor_uid=uid,other_actor_uid=1-uid,stationary_ticks=stationary_ticks,
                               other_current_action=self.actions[1-uid],other_actual_EE_count=len(other_actor.params.ee_links),other_base_and_EEs=other_state.tolist())
                    raise RuntimeError('Observed static access deadlock; preserve current-state evidence')
                self.actions[uid]='WAIT occupied actor access';self.event('observed_wait',actor_uid=uid,reason='other_actor_current_footprint',duration_seconds=w.dt)
                yield;continue
            blocked_ticks=0;stationary_ticks=0;previous_other_state=None
            if distance>1e-8:
                self.actions[uid]='WALK toward '+region
                if uid==0:
                    actor.base_rot=math.atan2(-float(delta[2]),float(delta[0]))
                    actor.base_pos=w.mn.Vector3(candidate);actor.update()
            if distance<=amount+1e-8:points.pop(0)
            if uid==1:
                from .hygiene_control_pose import native_walk_controls,human_navigation_base
                yaw=math.atan2(-float(delta[2]),float(delta[0])) if distance>1e-8 else float(actor.base_rot)
                base=human_navigation_base(w,actor,candidate,yaw)
                self.walk.reset(base);self.walk.translate_and_rotate_with_gait(amount,0.)
                joints,offset=native_walk_controls(w,actor,self.walk)
                actor.set_joint_transform(joints,offset,base);actor.update()
            self.sync_held();yield
        if getattr(self,'access_detour_owner',None)==uid:self.access_detour_owner=None
        delta=np.asarray(target)-np.asarray(actor.base_pos)
        yaw=float(w.layout['robot_yaw_radians']) if park else math.atan2(-float(delta[2]),float(delta[0]))
        if uid==0:actor.base_rot=yaw;actor.update();self.sync_held()
        if uid==1:
            from .hygiene_control_pose import native_walk_controls,human_navigation_base
            base=human_navigation_base(w,actor,snapped,yaw)
            self.walk.reset(base);self.walk.calculate_stop_pose()
            joints,offset=native_walk_controls(w,actor,self.walk)
            actor.set_joint_transform(joints,offset,base);actor.update();self.sync_held()
            self.event('native_walk_to_standing_pose',actor_uid=1,physical_contact_validated=False)
            self.event('native_facing_diagnostic',actor_uid=1,diagnostic=self.face_diagnostic(target),gate=False)

    def all_grasps(self):
        result=[]
        for uid in (0,1):
            data=self.w.sim.agents_mgr[uid];managers=list(data.grasp_mgrs)
            if not managers:raise RuntimeError('Actual all-slot grasp inventory absent')
            for index,manager in enumerate(managers):
                if manager._sim is not self.w.sim or manager._managed_articulated_agent is not self.w.actor(uid) or manager.ee_index!=index:
                    raise RuntimeError('Actual grasp-manager ownership differs')
                result.append((uid,index,manager))
        return result

    def acquire(self,uid,item,operation):
        w,np=self.w,self.w.np;obj=w.items[item];gm=w.grasp(uid);expected=int(obj.object_id);actor='human' if uid else 'robot'
        if self.flow.claims.get(item)!=actor or any(m.is_grasped for u,i,m in self.all_grasps() if u==uid):raise RuntimeError('Exclusive claim and all empty actor slots required')
        if expected!=self.flow.ids[item] or any(m.is_grasped and int(m.snap_idx)==expected for u,i,m in self.all_grasps()):raise RuntimeError('Current same-ID ownership differs')
        before=native_rows(obj.transformation);hand=np.asarray(w.actor(uid).ee_transform(0).translation,dtype=float)
        error=float(np.linalg.norm(self.grip(item)-hand))
        if not math.isfinite(error) or error>CONTROLS['fit_tolerance_m']:raise RuntimeError('Actual EE not at authored tool grip hypothesis')
        # Preserve the ACTUAL relative transform; force=False has no acquisition
        # relocation. The pinned kinematic manager returns before setting keep_T.
        relation=getattr(w.sim,'kinematic_relationship_manager',None)
        if relation is not None and relation.relationship_graph.obj_to_children.get(expected):raise RuntimeError('Unexpected tool relationship children')
        keep=w.actor(uid).ee_transform(0).inverted()@obj.transformation
        gm.snap_to_obj(expected,force=False)
        if not gm.is_grasped or int(gm.snap_idx)!=expected:raise RuntimeError('Native same-ID snap acknowledgement absent')
        gm._keep_T=w.mn.Matrix4(keep);gm.update_object_to_grasp()
        after=native_rows(obj.transformation);jump=max(abs(a-b) for ar,br in zip(before,after) for a,b in zip(ar,br))
        self.event('native_acquisition_measurement',actor=actor,item=item,before=before,after=after,force=False,max_transform_jump=jump,grip_to_EE_m=error)
        if not math.isfinite(jump) or jump>1e-5:raise RuntimeError('Native no-force acquisition changed actual object pose')
        self.attachments[uid]=(item,w.mn.Matrix4(keep));self.flow.ack_grasp(actor,item,self.evidence(uid,item,grasp_verified=True))
        self.event('native_grasp_ack',actor=actor,item=item,operation=operation,native_id=expected,actual_grasp_id=int(gm.snap_idx),force_grasp=False,physical_contact_validated=False)

    def sync_held(self):
        for uid,(item,keep) in self.attachments.items():
            gm=self.w.grasp(uid);obj=self.w.items[item]
            if not gm.is_grasped or int(gm.snap_idx)!=int(obj.object_id):raise RuntimeError('Lost current same-ID grasp')
            if max(abs(a-b) for ar,br in zip(native_rows(gm._keep_T),native_rows(keep)) for a,b in zip(ar,br))>1e-6:raise RuntimeError('Native measured attachment changed')
            gm.update_object_to_grasp()
            target=native_rows(self.w.actor(uid).ee_transform(0)@keep);actual=native_rows(obj.transformation)
            if max(abs(a-b) for ar,br in zip(target,actual) for a,b in zip(ar,br))>1e-5:raise RuntimeError('Native held-object update mismatch')

    def release(self,uid,item,target,operation):
        super().release(uid,item,target,operation)
        if any(g.is_grasped and int(g.snap_idx)==self.flow.ids[item] for u,i,g in self.all_grasps()):raise RuntimeError('Released ID still held in a native slot')
        self.w.grasp(uid)._keep_T=None

    def command_robot_arm(self,positions):
        np=self.w.np;actor=self.w.actor(0);low,high=self.robot_arm_limits(actor.arm_joint_pos);value=np.asarray(positions,dtype=float)
        if value.shape!=low.shape or not np.isfinite(value).all() or np.any(value<low) or np.any(value>high):raise RuntimeError('Native arm command outside actual joint limits')
        if getattr(actor,'_fix_joint_values',None) is not None:actor.set_fixed_arm_joint_pos(value.copy())
        else:actor.arm_joint_pos=value.copy()
        actor.update()

    def robot_fit(self,target,measure=None):
        from .hygiene_robot_ik import bounded_fk_fit,BoundedFKError
        w,np=self.w,self.w.np;actor=w.actor(0);clock=float(w.sim.get_world_time())
        start=np.asarray(actor.arm_joint_pos,dtype=float).copy();low,high=self.robot_arm_limits(start)
        hint=None;lease=self.access.get(0) or {}
        if measure is None and lease.get('operation')=='SUPPLY_ITEM' and lease.get('item')=='toothpaste' and self.flow.support['toothpaste']=='care_storage_oral_shelf':
            proof=w.plan.get('robot_oral_source_seed_v1')
            if not isinstance(proof,dict) or proof.get('source_sha256')!='7cf17c91542d7d001edf74c978ba451f58f575df3170a3a05fce4e39e579fc15':
                raise RuntimeError('New executor requires its exact declared H22 native seed evidence')
            hint=proof['joints']
        measure=measure or (lambda:np.asarray(actor.ee_transform(0).translation))
        if not hasattr(self,'robot_ik_records'):self.robot_ik_records=[]
        try:
            result=bounded_fk_fit(start,low,high,self.command_robot_arm,measure,target,
                iterations=CONTROLS['ik_iterations'],tolerance=CONTROLS['fit_tolerance_m'],seed_hint=hint)
        except BoundedFKError as failure:
            self.robot_ik_records.append(dict(tick=w.tick,**failure.report));w.write('robot_ik_fits.json',self.robot_ik_records);raise
        self.robot_ik_records.append(dict(tick=w.tick,**result));w.write('robot_ik_fits.json',self.robot_ik_records)
        if float(w.sim.get_world_time())!=clock:raise RuntimeError('Paused native FK fitting advanced episode time')

    def wait(self,ticks):
        for unused in range(ticks):yield

    def feedback(self,action,success,detail,start):
        self.own_feedback.append(dict(action=action,outcome='ACK' if success else 'REJECTED',success=success,start_tick=start,end_tick=self.w.tick,detail=detail))
        self.w.write('policy_own_feedback.json',self.own_feedback)

    def start_robot(self,text):
        action,item=parse_action(text);start=self.w.tick
        try:
            if action=='WAIT':self.jobs[0]=self.wait(12);self.actions[0]='WAIT';self.access[0]=dict(operation='WAIT')
            else:self.actions[0]=text;self.start_transport(0,action,item)
        except ContractError as error:
            self.feedback(text,False,str(error),start);self.jobs[0]=self.wait(12);self.actions[0]='WAIT after rejected action';self.access[0]=dict(operation='WAIT')
            self.robot_job=None;return
        self.robot_job=(text,start)

    def choose_robot(self):
        if self.client is None:
            options=self.flow.private_helpful_actions();choice=reference_choice(options)
            self.private_decisions.append(dict(tick=self.w.tick,options=[list(x) for x in options],selected=choice,reference_policy=REFERENCE_POLICY_PROFILE,private_not_model_input=True,optimality_claim=False,
                reference_only_exclusion='Robot low floor towel return remains unverified; human may perform it',model_grammar_changed=False))
            if choice:self.start_robot(choice)
            return
        if self.model_count>=self.w.plan['model_choice_budget']:
            self.actions[0]='WAIT model resource budget';return
        saved=self.w.out/'inputs'/('%06d'%self.w.tick)
        sample=model_sample(saved,self.w.out/'policy_inputs'/('%04d'%self.model_count))
        before=float(self.w.sim.get_world_time());tick=self.w.tick
        result=self.client.choose(sample,self.own_feedback,dict(neutral_prompt=prompt(),complete_static_grammar=list(GRAMMAR)))
        if self.w.tick!=tick or float(self.w.sim.get_world_time())!=before:raise RuntimeError('Native state advanced during paused model inference')
        self.model_count+=1;self.model_decisions.append(dict(tick=tick,native_time_seconds=before,result=result));self.w.write('model_action_timeline.json',self.model_decisions)
        if result['valid']:self.start_robot(result['action'])
        else:
            self.feedback(result['raw_text'],False,'Literal output is outside complete static grammar',tick)
            self.jobs[0]=self.wait(12);self.actions[0]='WAIT invalid model output';self.access[0]=dict(operation='WAIT');self.robot_job=None

    def schedule(self):
        if 0 not in self.jobs:self.choose_robot()
        # Reuse the established adaptive human choices without running the
        # reference robot scheduler in model mode.
        if 1 in self.jobs or self.flow.human_work is not None:return
        ready=self.flow.ready_work(self.policy)
        if ready:self.jobs[1]=self.human_work(ready);self.access[1]=dict(operation='observed_human_work',work=ready);return
        for work in POLICIES[self.policy]:
            if work in self.flow.completed or not set(PRIOR[work])<=self.flow.completed:continue
            item=next((i for i in NEEDS[work] if self.flow.support[i]!=MAP[i][1] and i not in self.flow.claims and i not in self.flow.used),None)
            if item:self.actions[1]='self_fetch '+item;self.start_transport(1,'SUPPLY_ITEM',item);return
        item=next((i for a,i in self.flow.private_helpful_actions() if a=='RETURN_ITEM'),None)
        if item:self.start_transport(1,'RETURN_ITEM',item)
        elif set(WORKS)<=self.flow.completed and not self.aftercare_cleared:
            self.jobs[1]=self.leave_care_area();self.access[1]=dict(operation='aftercare_step_back')

    def leave_care_area(self):
        # Finish any self-return first, then physically clear the shared counter
        # while a claimed robot cleanup is still running. No task credit here.
        yield from self.nav(1,self.w.work_center,'internal_after_care_standby')
        self.aftercare_cleared=True
        self.event('human_aftercare_workstation_cleared',actual_base_world=list(self.w.actor(1).base_pos),task_credit=False)

    def transport(self,uid,action,item,target):
        yield from super().transport(uid,action,item,target)
        if uid==1 and action=='RETURN_ITEM':
            # A completed cleanup must not leave an idle person bent over the
            # receiver across the robot's next preparation approach. Actual
            # standing transition and walking count in the recorded episode.
            yield from self.nav(1,self.w.work_center,'internal_after_care_standby')
            if set(WORKS)<=self.flow.completed:self.aftercare_cleared=True
            self.event('transport_access_cleared',actor='human',item=item,
                actual_base_world=list(self.w.actor(1).base_pos),task_credit=False)

    def ensure_tool(self,item):
        while self.flow.support[item]!=MAP[item][1]:
            if item not in self.flow.claims:
                target=self.flow.begin_transport('human','SUPPLY_ITEM',item)
                yield from self.transport(1,'SUPPLY_ITEM',item,target)
            else:self.actions[1]='WAIT current tool occupied';yield

    def held_work(self,item,phase,release_region=None):
        yield from self.ensure_tool(item)
        yield from super().held_work(item,phase,release_region)

    def supported_work(self,item,phase):
        yield from self.ensure_tool(item)
        yield from super().supported_work(item,phase)

    def gesture(self,phase,item=None):
        before=float(self.w.sim.get_world_time());start_tick=self.w.tick
        from .hygiene_standing_care import prepare_standing_care
        yield from prepare_standing_care(self)
        self._care_arm_only=True;self._care_phase=phase
        try:yield from super().gesture(phase,item)
        finally:self._care_arm_only=False;self._care_phase=None
        self.record_work_clock('measured_gesture_phase',phase,before,start_tick)

    def human_fit(self,target,measure=None,bilateral=False):
        if getattr(self,'_care_arm_only',False):
            from .hygiene_standing_care import fit_care_arms
            return fit_care_arms(self,target,measure,bilateral)
        return super().human_fit(target,measure,bilateral)

    def human_work(self,work):
        before=float(self.w.sim.get_world_time());start_tick=self.w.tick
        yield from super().human_work(work)
        self.record_work_clock('complete_authored_work',work,before,start_tick)

    def record_work_clock(self,kind,name,before,start_tick):
        from .hygiene_task_world import measured_native_interval
        after=float(self.w.sim.get_world_time());ticks=self.w.tick-start_tick
        actual=measured_native_interval(before,after,ticks*self.w.dt)
        row=dict(kind=kind,name=name,start_tick=start_tick,end_tick=self.w.tick,**actual)
        self.actual_work_clocks.append(row);self.w.write('actual_work_clocks.json',self.actual_work_clocks)

    def run(self):
        while self.w.tick<self.budget:
            self.schedule()
            for uid in (0,1):
                if uid not in self.jobs:self.actions[uid]='WAIT';continue
                try:next(self.jobs[uid])
                except StopIteration:
                    del self.jobs[uid];self.actions[uid]='WAIT';self.access[uid]=None
                    if uid==0 and self.robot_job:
                        text,start=self.robot_job;self.feedback(text,True,'Native same-ID transport/support completed' if text!='WAIT' else 'Actual passive wait completed',start);self.robot_job=None
            self.sync_held();self.w.step();self.sync_held();self.w.capture_frame(self.actions[0],self.phase or self.actions[1])
            if self.flow.terminal() and not self.jobs:self.finished=True;break
        supports={i:self.w.supported(i,self.flow.support[i]) if self.flow.support[i] is not None else False for i in ITEMS}
        ids={i:int(self.w.items[i].object_id) for i in ITEMS};hands_empty=all(not g.is_grasped for u,i,g in self.all_grasps())
        passed=self.finished and current_terminal_valid(self.flow,supports,ids,hands_empty,self.jobs,self.access)
        result=dict(status='CURRENT_TERMINAL_VERIFIED_PENDING_CLEANUP' if passed else 'INCOMPLETE',mode=self.w.plan['mode'],
            completed_works=sorted(self.flow.completed),measured_phases=sorted(self.flow.phases),current_supports=supports,native_ids=ids,all_native_slots_empty=hands_empty,
            pending_jobs=list(self.jobs),claims=dict(self.flow.claims),access_leases=self.access,model_choices=self.model_count,
            tick=self.w.tick,native_time_seconds=float(self.w.sim.get_world_time()),FRAME_BOUND=False,physical_contact_or_cleanliness=False)
        self.w.current_terminal_verified=bool(passed);self.w.write('task_terminal.json',result)
        if not passed:raise RuntimeError('Current care-task terminal not satisfied; preserve incomplete native video')
        return result
