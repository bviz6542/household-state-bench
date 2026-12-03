"""A cleared work area is a real prerequisite for seated workspace relocation."""
from copy import deepcopy
import math
from .workspace_natural_carry_v5 import NaturalCarryWorkspaceWorld
from .workspace_flow_v6 import InterdependentWorkspaceWorkflow
from .workspace_seated_v4 import SeatedWorkspaceWorld
from .workspace_native import WorkspaceWorld


def boxes_overlap(a,b,epsilon=.001):
    return all(min(a['max'][i],b['max'][i])-max(a['min'][i],b['min'][i])>epsilon for i in range(3))


def human_laptop_route(job,claims):
    # start_transport acquires the current claim BEFORE evaluating the route
    # expression that constructs its job. Do not accidentally use the legacy
    # back-of-table route during this real construction boundary.
    if job:return job.get('type')=='transport'and job.get('key')in('laptop','keyboard','mouse')
    return any(claims.get(k,{}).get('actor')=='human'for k in('laptop','keyboard','mouse'))


def contribution_from_events(events,joint_success):
    """Physical credit is separate from joint success; no counterfactual gain."""
    releases=[dict(actor=e['actor'],item=e['item'],native_id=e['native_id'],
        tick=e['tick'],native_seconds=e['world_time'])for e in events
        if e.get('type')=='release_ACK'and e.get('success')is not False]
    source=[e['world_time']for e in events if e.get('type')=='work_native_ACK'and e.get('kind')=='save_session']
    return dict(joint_goal_success=bool(joint_success),
        robot_deliveries=[e for e in releases if e['actor']=='robot'],
        human_deliveries=[e for e in releases if e['actor']=='human'],
        robot_releases_before_source_finish_ACK=[e for e in releases if e['actor']=='robot'and source and e['native_seconds']<source[0]],
        robot_physical_transport_verified=any(e['actor']=='robot'for e in releases),
        interpretation='Completed same-ID physical transports, not causal speedup or proof that the robot was necessary. Joint success may include human fallback.')


class InterdependentWorkspaceWorld(NaturalCarryWorkspaceWorld):
    VERSION='workspace_interdependent_anatomical_v6'
    PROFILE='benchmark/scenarios/workspace_relocation_v6/definition.json'
    PROTOCOL='benchmark/scenarios/workspace_relocation_v6/inference_protocol.json'
    VIEWER_TITLE='Workspace clearance and handoff V6 | SCRIPTED REFERENCE'
    FLOW_TYPE=InterdependentWorkspaceWorkflow
    WORK_COUNT=2
    HUMAN_CARRY_HAND=1
    PUBLIC_IDS=SeatedWorkspaceWorld.PUBLIC_IDS+['keyboard_area']

    def __init__(self,*args,**kwargs):
        self.v6_ready=False
        super().__init__(*args,**kwargs)
        kb=self.items['keyboard'].aabb
        self.human_grips={'laptop':[.205,.035,.04],
            'keyboard':[float(kb.max[0])-.003,float(kb.max[1])+.005,.02],
            'mouse':[0.,.038,0.],'usb_dock':[0.,.03,0.],'usb_cable':[0.,.012,.08]}
        from .workspace_keyboard_grip_v6 import targets_local
        for key in('keyboard','mouse','usb_dock','usb_cable'):
            self.human_grips[key]=self.np.mean(targets_local(self,key),axis=0).tolist()
        gm=self.grasp(1)
        if gm.is_grasped:raise RuntimeError('Cannot select a hand with a live grasp')
        gm.ee_index=1
        self.write('human_transport_EE_binding.json',dict(selected_hand='right',grasp_manager_EE_index=gm.ee_index,
            actual_native_EE_links=list(map(int,self.actor(1).params.ee_links)),
            end_effector_link_mapping_unchanged=True,selected_before_tick0=True))
        obj=self.actor(1).sim_obj;q=list(obj.joint_positions)
        for link in obj.get_link_ids():
            name=obj.get_link_name(link).lower()
            if any(part in name for part in('index','middle','ring','pinky','thumb')):
                start=int(obj.get_link_joint_pos_offset(link))
                for i in range(start,start+int(obj.get_link_num_joint_pos(link))):self.carry_neutral[i]=q[i]
        # The cable was authored directly into this footprint by place_item
        # during the base layout phase, before its non-overlap validation.
        self.v6_ready=True
        self.phase_checkpoints=[];self.phase_checkpoint_keys=set()
        self.work_area_previous_clear=False;self.work_area_changes=[]
        self.write('v6_initial_work_area.json',dict(observation=self.observation(),layout=self.layout_audit(),
            slot_box=self.slot_box(),human_grips=self.human_grips,source='Declared cable obstruction before tick0',
            extra_work_kinds=False))
        if self.observation()['keyboard_slot_clear']:raise RuntimeError('Declared keyboard area obstruction missing')

    def place_item(self,key,station):
        if (key=='usb_cable'and station=='old_desk'and getattr(self,'configured',False)
                and not getattr(self,'v6_ready',False)):
            p=self.place_at(self.items[key],'new_desk',self.anchors['new_desk']['keyboard'],math.pi)
            self.last_placed[key]=self.np.asarray(p).copy()
            return p
        return super().place_item(key,station)

    def bounds(self,obj,transform=None):
        m=obj.transformation if transform is None else transform
        points=[self.np.asarray(m.transform_point(self.mn.Vector3(x,y,z)))for x in(obj.aabb.min[0],obj.aabb.max[0])for y in(obj.aabb.min[1],obj.aabb.max[1])for z in(obj.aabb.min[2],obj.aabb.max[2])]
        return dict(min=self.np.min(points,axis=0).tolist(),max=self.np.max(points,axis=0).tolist())

    def slot_box(self):
        from .workspace_arm_transport_v6 import object_matrix
        box=self.bounds(self.items['keyboard'],object_matrix(self,self.destination_root('keyboard'),math.pi))
        return dict(min=[x-.008 for x in box['min']],max=[x+.008 for x in box['max']])

    def observation(self):
        obs=super().observation()
        obs['keyboard_slot_clear']=True
        if getattr(self,'v6_ready',False):
            slot=self.slot_box()
            obs['keyboard_slot_clear']=not any(boxes_overlap(slot,self.bounds(o))for k,o in self.items.items()if k!='keyboard')
        return obs

    def route(self,uid,target):
        # Reach the laptop from its keyboard/front side, beside rather than
        # through the physical source chair. One declared point, no search.
        job=self.jobs.get(1,{})if hasattr(self,'jobs')else{}
        if (getattr(self,'v6_ready',False)and uid==1
                and human_laptop_route(job,self.flow.claims)):
            key=job.get('key')or next(k for k in('laptop','keyboard','mouse')if self.flow.claims.get(k,{}).get('actor')=='human')
            station='new_desk'if job.get('held')else'old_desk'
            seat=self.seats[station];c=self.centers[station]
            grip_x=(self.destination_root(key)[0]-self.human_grips[key][0]if station=='new_desk'
                else self.items[key].transformation.transform_point(self.mn.Vector3(self.human_grips[key]))[0])
            side=1. if grip_x>=seat[0]else-1.
            desired=self.np.asarray([seat[0]+side*.685,.18,c[2]+(.625 if station=='old_desk'else-.625)])
            actual=self.np.asarray(self.sim.pathfinder.snap_point(self.mn.Vector3(desired)))
            error=float(self.np.linalg.norm((actual-desired)[[0,2]]))
            self.event('laptop_keyboard_side_approach',declared=desired.tolist(),actual=actual.tolist(),snap_error_m=error)
            if not self.np.isfinite(actual).all()or error>.04:raise RuntimeError('Declared keyboard-side approach blocked')
            path=self.hs.ShortestPath();path.requested_start=self.sim.pathfinder.snap_point(self.actor(1).base_pos);path.requested_end=self.mn.Vector3(actual)
            if not self.sim.pathfinder.find_path(path):raise RuntimeError('No native keyboard-side route')
            return[self.np.asarray(x)for x in path.points][1:]or[actual]
        return super().route(uid,target)

    def _schedule_robot(self):
        if 0 in self.jobs:return
        options=self.flow.help_set(self.observation())
        priority={'usb_cable':0,'usb_dock':1,'keyboard':2,'mouse':3,'laptop':4}
        options.sort(key=lambda a:priority.get(a[1],9)if len(a)>1 else 9)
        for action in options:
            if action==('WAIT',):break
            self.start_transport(0,action[1]);break

    def update_held(self,uid,key,job):
        if uid==0:return super().update_held(uid,key,job)
        from .workspace_arm_transport_v6 import update_attached
        return update_attached(self,key,job)

    def advance_job(self,uid,job):
        if uid==0 or job['type']!='transport':return super().advance_job(uid,job)
        from .workspace_arm_transport_v6 import plan_palm_reach,grasp_edge,carry_object_matrix,object_matrix
        from .workspace_transport import apply_reach
        from .workspace_seated_state_v4 import native_state
        from .workspace_useframe_v3_r15 import WorkspaceUseFrameWorld
        key=job['key'];a=self.actor(1);obj=self.items[key]
        if job.get('support_due_after_interval'):return False
        self.flow.validate(self.observation());self.interactions.check_transport(1,key,int(obj.object_id),self.jobs)
        if job['phase']=='approach':
            if self.move_along(1,job['points']):job['phase']='align_grasp'
            return False
        if job['phase']=='align_grasp':
            target=obj.transformation.transform_point(self.mn.Vector3(self.human_grips[key]))
            if not WorkspaceUseFrameWorld.face_target(self,1,target):return False
            job['upright_native']=native_state(self)
            job['reach']=plan_palm_reach(self,job,self.mn.Matrix4(obj.transformation),'grasp')
            job['phase']='reach_grasp';return False
        if job['phase']=='reach_grasp':
            if apply_reach(self,1,job['reach']):
                grasp_edge(self,key,job);job['phase']='PLAN_CARRY'
            return False
        if job['phase']=='PLAN_CARRY':
            job['reach']=plan_palm_reach(self,job,carry_object_matrix(self,key),'carry',support_other=key=='laptop')
            job['phase']='LIFT_AND_ORIENT';return False
        if job['phase']=='LIFT_AND_ORIENT':
            done=apply_reach(self,1,job['reach']);self.update_held(1,key,job)
            if done:
                q=list(a.sim_obj.joint_positions);job['carry_arm']={i:q[i]for i in self.carry_neutral}
                job.update(phase='carry',points=self.route(1,self.destination_root(key)))
            return False
        if job['phase']=='carry':
            done=self.move_along(1,job['points']);self.update_held(1,key,job)
            if done:job['phase']='align_release'
            return False
        if job['phase']=='align_release':
            if not WorkspaceUseFrameWorld.face_target(self,1,self.destination_root(key)):
                self.update_held(1,key,job);return False
            self.update_held(1,key,job);job.pop('carry_arm',None)
            if key=='keyboard'and not self.observation()['keyboard_slot_clear']:raise RuntimeError('Current keyboard placement area occupied')
            desired=object_matrix(self,self.destination_root(key),math.pi)
            job['reach']=plan_palm_reach(self,job,desired,'place',support_other=key=='laptop')
            job['phase']='reach_release';return False
        if job['phase']=='reach_release':
            done=apply_reach(self,1,job['reach']);self.update_held(1,key,job)
            if not done:return False
            gm=self.grasp(1);root_error=float(self.np.linalg.norm(self.np.asarray(obj.translation)-self.destination_root(key)))
            if root_error>.08:raise RuntimeError('Actual anatomical placement misses original root guard')
            before=self.mn.Matrix4(obj.transformation);gm.desnap(force=True)
            delta=float(self.np.linalg.norm(self.np.asarray(obj.translation)-self.np.asarray(before.translation)))
            if gm.is_grasped or self.holder(key)is not None or delta>.005:raise RuntimeError('Actual same-ID desnap failed')
            job.update(held=False,phase='WITHDRAW_PLAN',pending_release=dict(native_id=int(obj.object_id),actor='human',
                desnap_tick=self.tick,desnap_native_time=float(self.sim.get_world_time()),grip_error_m=job['reach']['endpoint_error_m'],
                initial_root_error_m=root_error,desnap_delta_m=delta,retract_steps=0))
            self.event('native_desnap_pending_retract_support',actor='human',item=key,native_id=int(obj.object_id),claim_retained=True,release_ACK=False,authored_pose_correction_m=0.)
            return False
        if job['phase']=='WITHDRAW_PLAN':
            m=self.mn.Matrix4(obj.transformation);delta=self.np.asarray(a.base_pos)-self.np.asarray(m.translation);delta[1]=0.;delta/=self.np.linalg.norm(delta)
            m.translation=m.translation+self.mn.Vector3(delta*.18+[0.,.18,0.])
            job['reach']=plan_palm_reach(self,job,m,'withdraw',support_other=key=='laptop');job['phase']='retract'
            job['pending_release']['retract_steps']=job['reach']['steps'];return False
        if job['phase']=='retract':
            if apply_reach(self,1,job['reach']):
                job['support_due_after_interval']=True
                job['pending_release'].update(last_retract_command_tick=self.tick,last_retract_command_native_time=float(self.sim.get_world_time()))
            return False
        raise RuntimeError('Unknown human anatomical transport phase')

    def current_action(self,uid):
        job=self.jobs.get(uid,{})
        if uid==1 and job.get('type')=='work_transition':
            name='FINISH current work (18s)'if job['work_kind']=='save_session'else'SET UP and resume seated work (10s)'
            return name+' | '+job['phase']
        return super().current_action(uid)

    def capture_now(self):
        labels=[dict(key=k,label=k,world_point=list(o.translation))for k,o in{**self.items,**self.context}.items()]
        labels+=[dict(key=k,label=k,world_point=[self.centers[k][0],self.tops[k],self.centers[k][2]])for k in self.desks]
        labels+=[dict(key=k,label=k,world_point=list(self.actor(uid).base_pos))for uid,k in((0,'robot'),(1,'human'))]
        labels.append(dict(key='keyboard_area',label='keyboard_area',world_point=list(self.destination('keyboard'))))
        job=self.jobs.get(1,{})
        focus=list(self.items[job['key']].translation)if job.get('type')=='transport'else(self.np.mean(self.work_targets,axis=0).tolist()if self.work_targets else None)
        clock=float(self.sim.get_world_time())
        views=self.capture_views(self.sim,robot=self.actor_packet(0),human=self.actor_packet(1),
            overhead=dict(eye=[-9.3,13.3,-2.0],target=[-9.3,.3,-1.99]),labels=labels,
            human_work_target=focus,visualizers=self.visualizers,occlusion_test=self.camera_clear,
            resolutions={'bird':(900,1200),'robot':(400,776),'human':(600,1164)})
        self.visualizers=views['visualizers']
        if float(self.sim.get_world_time())!=clock:raise RuntimeError('Capture advanced native time')
        return views

    def camera_clear(self,eye,target,actor_name):
        if not super().camera_clear(eye,target,actor_name):return False
        job=getattr(self,'jobs',{}).get(1,{})
        if actor_name!='human'or job.get('key')not in self.items:return True
        # A clear torso ray did not establish visible hands: the destination
        # monitor hid the mouse/place pose in V. Use the same fixed camera
        # candidates, with additional CURRENT hand/prop rays only.
        obj=self.items[job['key']];human=self.actor(1).sim_obj
        excluded={int(human.object_id),int(obj.object_id)}|{int(x)for x in human.link_object_ids}
        eye=self.np.asarray(eye)
        for point in(obj.translation,self.actor(1).ee_transform(self.HUMAN_CARRY_HAND).translation):
            d=self.np.asarray(point)-eye;length=float(self.np.linalg.norm(d))
            if length<1e-6:continue
            hits=self.sim.cast_ray(self.hs.geo.Ray(self.mn.Vector3(eye),self.mn.Vector3(d/length)),max_distance=length).hits
            if any(int(h.object_id)not in excluded and float(h.ray_distance)<length-.03 for h in hits):return False
        return True

    def after_interval(self,elapsed):
        clear=self.observation()['keyboard_slot_clear']
        if clear!=self.work_area_previous_clear:
            row=dict(tick=self.tick,native_seconds=float(self.sim.get_world_time()),clear=clear,
                authority='Current actual object AABBs versus declared keyboard placement volume')
            self.work_area_changes.append(row);self.work_area_previous_clear=clear
            self.event('keyboard_area_occupancy_changed',clear=clear,
                native_seconds=row['native_seconds'],authority=row['authority'])
        job=self.jobs.get(1,{})
        if job.get('type')=='transport'and'reach'in job:
            plan=job['reach'];bucket=min(4,int(4*plan['index']/max(1,plan['steps'])))
            identity=(job['key'],job['phase'],bucket)
            if identity not in self.phase_checkpoint_keys:
                from .dinner_arm_pose_v9 import natural_palm_frame
                self.phase_checkpoint_keys.add(identity)
                self.phase_checkpoints.append(dict(tick=self.tick,native_time=float(self.sim.get_world_time()),
                    item=job['key'],phase=job['phase'],quarter=bucket,
                    palms=[natural_palm_frame(self.actor(1),side,urdf_path=self.runtime['humanoid_urdf'])for side in('left','right')],
                    actual_object_transform=self.np.asarray(self.items[job['key']].transformation).tolist(),
                    raw_human_frame='raw_frames/%06d/human.png'%self.frames,
                    frame_review_required=True,fullskin_contact_validated=False))
        return super().after_interval(elapsed)

    def close(self,setup_only=False):
        if hasattr(self,'phase_checkpoints'):self.write('human_transport_phase_checkpoints.json',self.phase_checkpoints)
        result=super().close(setup_only)
        if hasattr(self,'out')and(self.out/'result.json').exists():
            import json
            terminal=json.loads((self.out/'result.json').read_text())
            complete=bool(terminal['success'])and not setup_only
            credit=contribution_from_events(self.events,complete)
            credit.update(controller=self.mode,whole_episode_evaluated=not setup_only,whole_episode_complete=complete,
                keyboard_area_changes=getattr(self,'work_area_changes',[]))
            self.write('collaboration_contribution.json',credit)
        return result
