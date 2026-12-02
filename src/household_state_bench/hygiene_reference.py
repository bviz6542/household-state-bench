"""Full scripted hygiene reference driver; actual validation remains pending.

Uses actual native navigation, FK, same-ID force-grasp/release and the pure
workflow contract. A successful component probe does not execute this driver.
No model, reward learning, liquid or biological-cleanliness claim is made.
"""
import math
import hashlib
from pathlib import Path
import sys

# ROOT-collected exact installed source, read as text only during authoring.
# These pins document the API used; an actual frozen run must verify its runtime.
ROBOT_API_SOURCE_SHA256={
 'mobile_manipulator.py':'46601ffce891818acface219bb34b14477cc1a1480db3709d3626ad54b76aa29',
 'robots/spot_robot.py':'b598110a269842c359660c827b0db3c9b23b6b07a3eeb82db0db6ca152b66e09',
 'manipulator.py':'5412ce3085393a50e90ff39bc892283de1594e47705e1cbe052c6f6d7cb1e43d',
 'articulated_agent_base.py':'3486a286f4a3719b48c4f207d55553471a5e31229eb688ca485f2a14ebfde156',
}
HUMAN_API_SOURCE_SHA256={
 'humanoids/kinematic_humanoid.py':'14403bb58ea3661db12046c438fa58f1e164ca9c555358e950f344ea3c8e8f5e',
 'humanoid_rearrange_controller.py':'ea9b9982278ee5343e380579ae9b9d59ec266dd381210eb04fcb67ce90491955',
}
CONTROLS=dict(native_dt_seconds=.1,nav_speed_m_per_s=.9,actor_clearance_m=.45,
              added_fixture_clearance_m=.25,reach_ticks=8,gesture_samples=16,
              ik_iterations=70,fit_tolerance_m=.025,grasp_acquisition_jump_m=.05,
              robot_post_release_retreat='declared_initial_position')


def finite_difference_probe(current,lower,upper,epsilon=.005):
    """An in-range one-sided probe and its actual signed denominator.

    A fixed joint has no probe. Invalid starts are rejected, never clipped into
    validity; only the proposed floating-point probe is bounded at an endpoint.
    """
    current,lower,upper,epsilon=map(float,(current,lower,upper,epsilon))
    if not all(math.isfinite(x) for x in (current,lower,upper,epsilon)) or epsilon<=0 or lower>upper:
        raise ValueError('Finite ordered joint limits and positive FD epsilon required')
    if not lower<=current<=upper:raise ValueError('Actual joint starts outside declared limits')
    if lower==upper:return None
    up,down=upper-current,current-lower
    if up>=epsilon:probe=current+epsilon
    elif down>=epsilon:probe=current-epsilon
    elif up>=down and up>0:probe=upper
    else:probe=lower
    probe=min(upper,max(lower,probe));delta=probe-current
    if not math.isfinite(delta) or delta==0:raise ValueError('No representable in-range finite-difference step')
    return probe,delta


def current_terminal_valid(flow,native_supports,native_ids,native_hands_empty,pending_jobs,access_leases):
    """Current physical evidence plus contract state; a latched flag is insufficient."""
    from .hygiene_workflow import ITEMS,MAP,WORKS
    return (flow.terminal() and flow.completed==set(WORKS) and set(native_supports)==set(ITEMS)
        and all(value is True for value in native_supports.values()) and native_ids==flow.ids and native_hands_empty is True
        and not pending_jobs and not any(access_leases.values())
        and all(flow.support[i]==MAP[i][3] for i in ITEMS))


def face_landmark_diagnostic(points,authored_forward,interaction_target):
    """Signed head->eye-mid FK proxy, never a unique rendered-face/gaze proof."""
    result=dict(status='UNKNOWN',visual_face_front='UNKNOWN_PENDING_VISUAL_REVIEW',
        proxy_definition='head_to_midpoint(left_eye_smplhf,right_eye_smplhf); fixed pinned-URDF meaning, no target-directed sign flip',
        work_success_gate=False,landmarks_world=points,interaction_target_world=interaction_target)
    try:
        if set(points)!={'head','jaw','left_eye_smplhf','right_eye_smplhf'}:return result
        if any(len(p)!=3 or not all(math.isfinite(float(x)) for x in p) for p in points.values()):return result
        mid=[(points['left_eye_smplhf'][i]+points['right_eye_smplhf'][i])/2 for i in range(3)]
        proxy=[mid[i]-points['head'][i] for i in range(3)];norm=math.sqrt(sum(x*x for x in proxy))
        if norm<1e-6:return result
        proxy=[x/norm for x in proxy]
        def cosine(vector):
            if len(vector)!=3 or not all(math.isfinite(float(x)) for x in vector):return None
            size=math.sqrt(sum(x*x for x in vector))
            return sum(a*b for a,b in zip(proxy,vector))/size if size>1e-6 else None
        result.update(status='NATIVE_FK_PROXY_RECORDED_NOT_FACE_FRAME_BOUND',signed_proxy_forward_world=proxy,
            authored_getter_forward_world=list(authored_forward),getter_proxy_cosine_diagnostic=cosine(authored_forward),
            current_interaction_proxy_cosine=cosine([interaction_target[i]-mid[i] for i in range(3)]),
            rendered_skin_normal_or_eye_gaze_validated=False)
    except (KeyError,TypeError,ValueError,OverflowError):pass
    return result


def standing_visual_feet_valid(rows,floor_y):
    """Skeleton visual stance check, explicitly not skin/contact/balance proof."""
    for side in ('left','right'):
        values=[float(r['min_world'][1]) for r in rows if side in r['link']]
        if not values or not all(math.isfinite(x) for x in values):return False
        if not floor_y-.005<=min(values)<=floor_y+.04:return False
    return True


class HygieneReference:
    def __init__(self, world, *, private_policy, control_budget, prerequisites):
        from .hygiene_workflow import POLICIES
        if private_policy not in POLICIES:raise ValueError('Unknown private policy')
        if type(control_budget) is not int or control_budget<1:raise ValueError('Explicit watchdog control budget required')
        if prerequisites.get('kind')!='independent_actual_hygiene_prerequisites' or prerequisites.get('status')!='PASS':
            raise ValueError('Independent actual layout/gesture prerequisites required; CPU/component declaration insufficient')
        self.w,self.flow=world,world.flow
        self.policy,self.budget=private_policy,control_budget
        self.jobs={};self.actions={0:'WAIT',1:'WAIT'};self.attachments={};self.pose_records=[]
        self.access={0:None,1:None};self.prerequisites=prerequisites
        self.motion_rows={}
        self.private_decisions=[]
        # Confirm the exact current loaded Python arm API files, not merely an
        # archived source copy with the same basename. No native writes occur.
        import importlib
        api_modules={'mobile_manipulator.py':'habitat.articulated_agents.mobile_manipulator',
            'robots/spot_robot.py':'habitat.articulated_agents.robots.spot_robot',
            'manipulator.py':'habitat.articulated_agents.manipulator',
            'articulated_agent_base.py':'habitat.articulated_agents.articulated_agent_base',
            'humanoids/kinematic_humanoid.py':'habitat.articulated_agents.humanoids.kinematic_humanoid',
            'humanoid_rearrange_controller.py':'habitat.articulated_agent_controllers.humanoid_rearrange_controller'}
        expected_api=dict(ROBOT_API_SOURCE_SHA256,**HUMAN_API_SOURCE_SHA256)
        actual={}
        for key,module in api_modules.items():
            loaded=importlib.import_module(module);path=Path(loaded.__file__).resolve()
            if hashlib.sha256(path.read_bytes()).hexdigest()!=expected_api[key]:
                raise RuntimeError('Actual loaded native arm API differs: '+module)
            actual[module]=dict(path=str(path),sha256=expected_api[key])
        if type(world.actor(0)) is not getattr(sys.modules[api_modules['robots/spot_robot.py']],'SpotRobot'):
            raise RuntimeError('Actual reference robot must be the checked native SpotRobot class')
        if type(world.actor(1)) is not getattr(sys.modules[api_modules['humanoids/kinematic_humanoid.py']],'KinematicHumanoid'):
            raise RuntimeError('Actual reference human must be the checked native KinematicHumanoid class')
        world.write('native_robot_api_loaded.json',actual)
        self.phase=None;self.finished=False
        self.initial_rotations={k:world.mn.Quaternion(v.rotation.vector,v.rotation.scalar) for k,v in world.items.items()}
        # This controller is opened only after the independently validated
        # initial layout/gesture gates. Never infer those gates from this class.
        import importlib.util
        path=world.repo/'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py'
        spec=importlib.util.spec_from_file_location('hygiene_archived_walk',path)
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        self.walk=module._controller(world.env,1)

    def event(self,kind,**fields):
        row=dict(kind=kind,tick=self.w.tick,native_time_seconds=float(self.w.sim.get_world_time()),**fields)
        self.w.events.append(row)
        if fields.get('actor')=='robot' and kind in ('native_grasp_ack','native_release_ack') and hasattr(self.w,'public_robot_feedback'):
            self.w.public_robot_feedback.append(dict(tick=row['tick'],kind=kind,item=fields['item'],native_id=fields['native_id'],
                target=fields.get('support',{}).get('region_id'),acknowledged=True))

    def evidence(self,uid,item,**fields):
        actual=int(self.w.items[item].object_id)
        if actual!=self.flow.ids[item]:raise RuntimeError('Current native item ID differs from frozen workflow binding')
        return dict(measurement_source='native_adapter',actor='robot' if uid==0 else 'human',
                    native_id=actual,same_id_verified=actual==self.flow.ids[item],**fields)

    def acquire(self,uid,item,operation):
        """Named actor + current actual ID/EE/claim measurements before ACK."""
        w,np=self.w,self.w.np;obj=w.items[item];gm=w.grasp(uid);actor='robot' if uid==0 else 'human'
        if self.flow.claims.get(item)!=actor or gm.is_grasped:raise RuntimeError('Exclusive claim and empty native hand required')
        expected=self.flow.ids[item]
        if int(obj.object_id)!=expected or (w.grasp(1-uid).is_grasped and int(w.grasp(1-uid).snap_idx)==expected):
            raise RuntimeError('Actual same-ID/exclusive ownership failed')
        from .native_mesh_frames import native_rows
        before=native_rows(obj.transformation);before_position=np.asarray(obj.translation,dtype=float).copy()
        hand=np.asarray(w.actor(uid).ee_transform(0).translation)
        before_error=float(np.linalg.norm(self.grip(item)-hand))
        if not math.isfinite(before_error) or before_error>CONTROLS['fit_tolerance_m']:raise RuntimeError('Actual hand not at bound grip before acquisition')
        gm.snap_to_obj(expected,force=True)
        if not gm.is_grasped or int(gm.snap_idx)!=expected:raise RuntimeError('Actual same-ID grasp failed')
        after=native_rows(obj.transformation)
        jump=float(np.linalg.norm(np.asarray(obj.translation,dtype=float)-before_position))
        if not math.isfinite(jump) or jump>CONTROLS['grasp_acquisition_jump_m']:raise RuntimeError('Force-grasp acquisition exceeded frozen jump limit')
        self.attachments[uid]=(item,w.actor(uid).ee_transform(0).inverted()@obj.transformation)
        self.flow.ack_grasp(actor,item,self.evidence(uid,item,grasp_verified=True))
        self.event('native_grasp_ack',actor=actor,item=item,operation=operation,native_id=expected,
            actual_grasp_id=int(gm.snap_idx),grip_to_EE_before_m=before_error,acquisition_translation_jump_m=jump,
            body_before_rows=before,body_after_rows=after,force_grasp=True,physical_contact_validated=False)

    def release(self,uid,item,target,operation):
        w,np=self.w,self.w.np;gm=w.grasp(uid);obj=w.items[item];expected=self.flow.ids[item]
        if not gm.is_grasped or int(gm.snap_idx)!=expected or self.flow.hands['human' if uid==1 else 'robot']!=item:
            raise RuntimeError('Actual held native ID differs before release')
        from .native_mesh_frames import native_rows
        before=native_rows(obj.transformation);held_id=int(gm.snap_idx);gm.desnap(force=True)
        if gm.is_grasped or (w.grasp(1-uid).is_grasped and int(w.grasp(1-uid).snap_idx)==expected):raise RuntimeError('Native object still held after release')
        measured=w.support_evidence(item,target)
        self.flow.ack_release('human' if uid==1 else 'robot',item,target,self.evidence(uid,item,
            released=not gm.is_grasped,hand_empty=not gm.is_grasped,support_verified=measured['verified'],support_id=target))
        del self.attachments[uid]
        self.event('native_release_ack',actor='human' if uid==1 else 'robot',item=item,operation=operation,
            native_id=expected,actual_held_id_before=held_id,native_hand_empty_after=not gm.is_grasped,
            support=measured,body_before_rows=before,body_after_rows=native_rows(obj.transformation),
            pose_correction_after_release=False)

    def grip(self,item):
        obj=self.w.items[item]
        return self.w.np.asarray(obj.transformation.transform_point(self.w.mn.Vector3(self.w.anchor_body(item,'grip'))))

    def face_diagnostic(self,target):
        from .native_family_pose import _named_links,_link_position
        try:
            human=self.w.actor(1);names=_named_links(human);points={}
            for name in ('head','jaw','left_eye_smplhf','right_eye_smplhf'):
                if name in names:points[name]=_link_position(human,names[name]).tolist()
            yaw=float(human.base_rot);forward=[math.cos(yaw),0,-math.sin(yaw)]
            values=self.w.np.asarray(target,dtype=float).reshape(-1,3).mean(axis=0).tolist()
            return face_landmark_diagnostic(points,forward,values)
        except (AttributeError,KeyError,TypeError,ValueError,RuntimeError) as error:
            return dict(status='UNKNOWN',visual_face_front='UNKNOWN_PENDING_VISUAL_REVIEW',work_success_gate=False,error=repr(error))

    def sync_held(self):
        for uid,(item,attachment) in self.attachments.items():
            gm=self.w.grasp(uid);obj=self.w.items[item]
            if not gm.is_grasped or int(gm.snap_idx)!=int(obj.object_id):raise RuntimeError('Lost current native grasp ID')
            obj.transformation=self.w.actor(uid).ee_transform(0)@attachment

    def nav(self,uid,target,region):
        """One declared approach point; no runtime search for a passing layout."""
        w,np=self.w,self.w.np
        offsets=w.layout.get('approach_offsets_m',{})
        park=uid==0 and region=='internal_robot_initial_park'
        if park:end=np.asarray(w.work_center)+np.asarray(w.layout['robot_initial_offset_m'])
        else:
            if region not in offsets or str(uid) not in offsets[region]:raise RuntimeError('Full reference requires explicit actor approach at '+region)
            end=np.asarray(target)+np.asarray(offsets[region][str(uid)])
        snapped=np.asarray(w.sim.pathfinder.snap_point(w.mn.Vector3(end)))
        if not np.isfinite(snapped).all() or np.linalg.norm(snapped[[0,2]]-end[[0,2]])>.04:
            raise RuntimeError('Frozen approach is not on native navmesh')
        path=w.hs.ShortestPath();path.requested_start=w.actor(uid).base_pos;path.requested_end=w.mn.Vector3(snapped)
        if not w.sim.pathfinder.find_path(path):raise RuntimeError('No actual navmesh path to fixed approach')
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
        if not path_clear([np.asarray(w.actor(uid).base_pos)]+points,added,radius=CONTROLS['added_fixture_clearance_m']):
            raise RuntimeError('Actual native route crosses added fixture footprint; no hidden navmesh correction')
        self.event('native_route',actor_uid=uid,region=region,points=[p.tolist() for p in points])
        actor=w.actor(uid)
        self.actions[uid]='WALK toward '+region
        while points:
            position=np.asarray(actor.base_pos,dtype=float);delta=points[0]-position;distance=float(np.linalg.norm(delta))
            amount=min(distance,CONTROLS['nav_speed_m_per_s']*w.dt)
            candidate=position+delta*(amount/max(distance,1e-9))
            other=np.asarray(w.actor(1-uid).base_pos,dtype=float)
            if np.linalg.norm(candidate[[0,2]]-other[[0,2]])<CONTROLS['actor_clearance_m']:
                self.actions[uid]='WAIT occupied actor access'
                self.event('observed_wait',actor_uid=uid,reason='other_actor_current_footprint',duration_seconds=w.dt)
                yield
                continue
            if distance>1e-8:
                self.actions[uid]='WALK toward '+region
                actor.base_rot=math.atan2(-float(delta[2]),float(delta[0]))
                actor.base_pos=w.mn.Vector3(candidate);actor.update()
            if distance<=amount+1e-8:points.pop(0)
            if uid==1:
                base=w.mn.Matrix4(actor.base_transformation);self.walk.reset(base)
                self.walk.translate_and_rotate_with_gait(amount,0.)
                actor.set_joint_transform(list(self.walk.joint_pose),self.walk.obj_transform_offset,base);actor.update()
            self.sync_held();yield
        delta=np.asarray(target)-np.asarray(actor.base_pos)
        actor.base_rot=float(w.layout['robot_yaw_radians']) if park else math.atan2(-float(delta[2]),float(delta[0]))
        actor.update();self.sync_held()
        if uid==1:
            base=w.mn.Matrix4(actor.base_transformation)
            self.walk.reset(base);self.walk.calculate_stop_pose()
            actor.set_joint_transform(list(self.walk.joint_pose),self.walk.obj_transform_offset,base);actor.update()
            self.sync_held()
            self.event('native_walk_to_standing_pose',actor_uid=1,physical_contact_validated=False)
            self.event('native_facing_diagnostic',actor_uid=1,diagnostic=self.face_diagnostic(target),gate=False)

    def human_fit(self,target,measure=None,bilateral=False):
        from .hygiene_gestures import GesturePose
        from .native_family_pose import _named_links,_arm_groups,_solve_fk
        w,np=self.w,self.w.np;pose=GesturePose(w);groups=_arm_groups(pose.human,_named_links(pose.human),'left')
        if bilateral:groups+=_arm_groups(pose.human,_named_links(pose.human),'right')
        measure=measure or (lambda:np.asarray(pose.human.ee_transform(0).translation))
        if not np.isfinite(np.asarray(target)).all():raise RuntimeError('Nonfinite human transfer target')
        fit=_solve_fk(pose,groups,measure,target,iterations=CONTROLS['ik_iterations'],tolerance=.012)
        error=float(np.max(np.linalg.norm((np.asarray(measure())-np.asarray(target)).reshape(-1,3),axis=1)))
        self.pose_records.append(dict(tick=w.tick,fit=fit,error_m=error))
        if not math.isfinite(error) or error>CONTROLS['fit_tolerance_m']:raise RuntimeError('Actual human transfer hand/pose fit failed')
        return pose

    def robot_arm_limits(self,positions):
        """Validate actual metadata/start, without repairing an invalid state."""
        np=self.w.np;joints=np.asarray(positions,dtype=float)
        if joints.ndim!=1 or not len(joints) or not np.isfinite(joints).all():raise RuntimeError('Native Spot arm positions unavailable')
        low,high=[np.asarray(x,dtype=float) for x in self.w.actor(0).arm_joint_limits]
        if low.ndim!=1 or high.ndim!=1 or low.shape!=joints.shape or high.shape!=joints.shape or not np.isfinite(np.r_[low,high]).all():
            raise RuntimeError('Actual Spot arm limits missing or malformed')
        if np.any(low>high):raise RuntimeError('Actual Spot arm limits are not ordered')
        if np.any(joints<low) or np.any(joints>high):raise RuntimeError('Actual Spot arm starts outside declared limits')
        return low,high

    def command_robot_arm(self,positions):
        """Every FK probe, accepted candidate and interpolation uses this guard."""
        np=self.w.np;actor=self.w.actor(0)
        low,high=self.robot_arm_limits(actor.arm_joint_pos)
        value=np.asarray(positions,dtype=float)
        if value.shape!=low.shape or not np.isfinite(value).all() or np.any(value<low) or np.any(value>high):
            raise RuntimeError('Robot arm command outside actual declared limits')
        actor.arm_joint_pos=value.copy();actor.update()

    def robot_fit(self,target,measure=None):
        """Bounded numeric native arm FK; missing real metadata is unsupported."""
        w,np=self.w,self.w.np;actor=w.actor(0)
        joints=np.asarray(actor.arm_joint_pos,dtype=float).copy()
        # Exact installed Manipulator source: this property maps arm link IDs
        # through joint_pos_indices into native scalar position limits.
        low,high=self.robot_arm_limits(joints)
        measure=measure or (lambda:np.asarray(actor.ee_transform(0).translation))
        target=np.asarray(target).reshape(-1)
        if not np.isfinite(target).all():raise RuntimeError('Nonfinite robot transfer target')
        for _ in range(CONTROLS['ik_iterations']):
            self.command_robot_arm(joints);actual=np.asarray(measure()).reshape(-1);error=target-actual
            if not np.isfinite(actual).all():raise RuntimeError('Nonfinite actual native arm FK measurement')
            if np.max(np.linalg.norm(error.reshape(-1,3),axis=1))<=.025:return
            columns=[];movable=False
            for i in range(len(joints)):
                probe=finite_difference_probe(joints[i],low[i],high[i])
                if probe is None:columns.append(np.zeros_like(actual));continue
                movable=True;test=joints.copy();test[i],delta=probe
                self.command_robot_arm(test);sample=np.asarray(measure()).reshape(-1)
                if not np.isfinite(sample).all():
                    self.command_robot_arm(joints);raise RuntimeError('Nonfinite finite-difference FK sample')
                columns.append((sample-actual)/delta)
            self.command_robot_arm(joints)
            if not movable:raise RuntimeError('No movable joint can satisfy the required arm target')
            jac=np.stack(columns,axis=1)
            step=jac.T@np.linalg.solve(jac@jac.T+np.eye(len(target))*.035**2,error)
            step=np.clip(step,-.12,.12);joints=np.clip(joints+step,low,high)
        self.command_robot_arm(joints)
        raise RuntimeError('Actual Spot arm FK fit failed; no teleport fallback')

    def fit(self,uid,target,measure=None):
        return self.human_fit(target,measure) if uid==1 else self.robot_fit(target,measure)

    def reach(self,uid,target,measure=None,bilateral=False):
        """Fit offline at fixed root, then show eight actual arm-motion ticks."""
        w,np=self.w,self.w.np;actor=w.actor(uid)
        if uid==1:
            pose=self.human_fit(target,measure,bilateral=bilateral);start=np.asarray(pose.original[0],dtype=float);end=np.asarray(pose.joints,dtype=float)
            pose.restore()
            groups=[]
            for link in actor.sim_obj.get_link_ids():
                if actor.sim_obj.get_link_num_joint_pos(link)==4:
                    groups.append(int(actor.sim_obj.get_link_joint_pos_offset(link)))
            for frame in range(1,CONTROLS['reach_ticks']+1):
                u=frame/CONTROLS['reach_ticks'];values=start.copy()
                for offset in groups:
                    a,b=start[offset:offset+4],end[offset:offset+4]
                    if np.dot(a,b)<0:b=-b
                    q=a*(1-u)+b*u;norm=float(np.linalg.norm(q))
                    if not math.isfinite(norm) or norm<1e-8:raise RuntimeError('Invalid actual human interpolation quaternion')
                    q/=norm;values[offset:offset+4]=q
                pose.joints=values.tolist();pose.apply();self.sync_held();yield
        else:
            start=np.asarray(actor.arm_joint_pos,dtype=float).copy();self.robot_fit(target,measure)
            end=np.asarray(actor.arm_joint_pos,dtype=float).copy();self.command_robot_arm(start)
            for frame in range(1,CONTROLS['reach_ticks']+1):
                u=frame/CONTROLS['reach_ticks'];self.command_robot_arm(start*(1-u)+end*u);self.sync_held();yield
        actual=np.asarray(measure() if measure else actor.ee_transform(0).translation)
        if not np.isfinite(actual).all() or np.max(np.linalg.norm((actual-np.asarray(target)).reshape(-1,3),axis=1))>CONTROLS['fit_tolerance_m']:
            raise RuntimeError('Interpolated actual arm did not reach calibrated target')

    def start_transport(self,uid,action,item):
        target=self.flow.begin_transport('robot' if uid==0 else 'human',action,item)
        self.jobs[uid]=self.transport(uid,action,item,target)
        self.access[uid]=dict(operation=action,item=item,target=target)
        self.event('actor_access_lease_started',actor_uid=uid,lease=dict(self.access[uid]),ownership_authority='workflow exclusive item claim')

    def transport(self,uid,action,item,target):
        w,np=self.w,self.w.np;actor='robot' if uid==0 else 'human'
        source=self.flow.support[item]
        yield from self.nav(uid,self.grip(item),source)
        self.actions[uid]='REACH '+item
        yield from self.reach(uid,self.grip(item))
        obj=w.items[item];self.acquire(uid,item,action)
        yield from self.nav(uid,w.region[target]['anchor'],target)
        # Three actual points (nine scalar coordinates) constrain object origin
        # and two local axes; there is no post-release pose correction.
        desired=w.mn.Matrix4.from_(self.initial_rotations[item].to_matrix(),w.mn.Vector3(obj.translation))
        box=obj.aabb;low=np.asarray(box.min);high=np.asarray(box.max)
        rotation=desired.rotation()
        corners=[np.asarray(desired.transform_vector(w.mn.Vector3(x,y,z))) for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])]
        lo,hi=np.min(corners,axis=0),np.max(corners,axis=0)
        dest=w.region_target(item,target)-np.asarray([(lo[0]+hi[0])/2,lo[1],(lo[2]+hi[2])/2])
        desired.translation=w.mn.Vector3(dest)
        local=[w.mn.Vector3(0,0,0),w.mn.Vector3(0,.08,0),w.mn.Vector3(.08,0,0)]
        def measure():
            self.sync_held();return np.concatenate([np.asarray(obj.transformation.transform_point(p)) for p in local])
        goal=np.concatenate([np.asarray(desired.transform_point(p)) for p in local])
        self.actions[uid]='PLACE '+item+' on '+target
        yield from self.reach(uid,goal,measure)
        self.release(uid,item,target,action)
        self.event('native_transport_ack',actor=actor,item=item,target=target,native_id=int(obj.object_id))
        yield
        if uid==0:
            # Real post-release access clearing uses the already declared start,
            # not a new task action, hidden teleport or searched parking pose.
            yield from self.nav(0,w.work_center,'internal_robot_initial_park')
            self.event('transport_access_cleared',actor='robot',item=item,using_declared_initial_position=True)

    def schedule(self):
        from .hygiene_workflow import NEEDS,PRIOR,MAP,POLICIES
        if 0 not in self.jobs:
            candidates=self.flow.private_helpful_actions()
            useful=[x for x in candidates if x[0]!='WAIT']
            if hasattr(self,'private_decisions'):
                self.private_decisions.append(dict(tick=self.w.tick,available_helpful_diagnostic=[list(x) for x in candidates],
                    selected=list(useful[0]) if useful else ['WAIT',None],not_unique_or_optimal_GT=True,private_not_model_input=True))
            if useful:
                action,item=useful[0];self.actions[0]=action+' '+item;self.start_transport(0,action,item)
        if 1 not in self.jobs and self.flow.human_work is None:
            ready=self.flow.ready_work(self.policy)
            if ready:
                self.jobs[1]=self.human_work(ready);self.access[1]=dict(operation='observed_human_work',work=ready)
            else:
                # Adaptive self-fetch: choose a currently missing unclaimed
                # prerequisite, not an invisible mandatory next-item order.
                for work in POLICIES[self.policy]:
                    if work in self.flow.completed or not set(PRIOR[work])<=self.flow.completed:continue
                    item=next((i for i in NEEDS[work] if self.flow.support[i]!=MAP[i][1]
                               and i not in self.flow.claims and i not in self.flow.used),None)
                    if item:
                        self.actions[1]='self_fetch '+item;self.start_transport(1,'SUPPLY_ITEM',item);break
                if 1 not in self.jobs:
                    # Human can clear already acknowledged tools as well. No
                    # disabled fallback or artificial idle creates robot gain.
                    item=next((i for action,i in self.flow.private_helpful_actions() if action=='RETURN_ITEM'),None)
                    if item:self.start_transport(1,'RETURN_ITEM',item)

    def human_work(self,work):
        self.flow.begin_work(work)
        if work=='BrushTeeth':
            for item,phase in (('toothpaste','toothpaste_dispense'),('toothbrush','brush_strokes'),('rinse_cup','rinse')):
                yield from self.held_work(item,phase)
        elif work=='WashFace':
            yield from self.supported_work('face_cleanser','cleanser_dispense')
            yield from self.gesture('face_rub')
        elif work=='DryFace':yield from self.held_work('face_towel','towel_dry',release_region='used_towel_stage')
        elif work=='Moisturize':
            yield from self.supported_work('moisturizer','moisturizer_dispense')
            yield from self.gesture('lotion_rub')
        self.flow.commit_work(work)
        self.event('native_work_commit',work=work)

    def held_work(self,item,phase,release_region=None):
        from .hygiene_workflow import MAP
        w,np=self.w,self.w.np
        self.flow.claim_use(item)
        yield from self.nav(1,self.grip(item),MAP[item][1])
        self.actions[1]='REACH '+item
        yield from self.reach(1,self.grip(item))
        self.acquire(1,item,'human_tool_use')
        yield from self.gesture(phase,item)
        target=release_region or MAP[item][1]
        yield from self.release_used(item,target)
        if item!='face_towel':self.flow.finish_use(item)

    def release_used(self,item,target):
        w,np=self.w,self.w.np;obj=w.items[item]
        desired=w.mn.Matrix4.from_(self.initial_rotations[item].to_matrix(),w.mn.Vector3(obj.translation))
        box=obj.aabb;rotation=desired.rotation()
        points=[np.asarray(desired.transform_vector(w.mn.Vector3(x,y,z))) for x in (box.min[0],box.max[0])
                for y in (box.min[1],box.max[1]) for z in (box.min[2],box.max[2])]
        lo,hi=np.min(points,axis=0),np.max(points,axis=0)
        desired.translation=w.mn.Vector3(w.region_target(item,target)-np.asarray([(lo[0]+hi[0])/2,lo[1],(lo[2]+hi[2])/2]))
        local=[w.mn.Vector3(0,0,0),w.mn.Vector3(.08,0,0),w.mn.Vector3(0,.08,0)]
        goal=np.concatenate([np.asarray(desired.transform_point(p)) for p in local])
        def measure():
            self.sync_held();return np.concatenate([np.asarray(obj.transformation.transform_point(p)) for p in local])
        self.actions[1]='RELEASE '+item+' on '+target
        yield from self.reach(1,goal,measure)
        self.release(1,item,target,'human_tool_use')
        self.event('native_use_release',item=item,native_id=int(obj.object_id),support=target)
        yield

    def supported_work(self,item,phase):
        from .hygiene_workflow import MAP
        self.flow.claim_use(item)
        yield from self.nav(1,self.w.region[MAP[item][1]]['anchor'],MAP[item][1])
        yield from self.gesture(phase,item)
        self.flow.finish_use(item)

    def gesture(self,phase,item=None):
        from .hygiene_gestures import GesturePose,validate_motion_rows
        from .native_family_pose import _named_links,_arm_groups,_solve_fk,_feet_geometry,_urdf_visual_boxes
        w,np=self.w,self.w.np;human=w.actor(1);pose=GesturePose(w);names=_named_links(human)
        groups=_arm_groups(human,names,'left');bilateral=phase in ('face_rub','lotion_rub')
        if bilateral:groups+=_arm_groups(human,names,'right')
        urdf=_urdf_visual_boxes(w.runtime['humanoid_urdf'])
        rows=[];self.motion_rows[phase]=rows;self.phase=None
        current_floor=w.floor_at(np.asarray(human.base_pos,dtype=float))
        hand=lambda index=0:np.asarray(human.ee_transform(index).translation,dtype=float)
        def tip():
            self.sync_held()
            return np.asarray(w.items[item].transformation.transform_point(w.mn.Vector3(w.anchor_body(item,'tip'))))
        yaw=float(human.base_rot);forward=np.asarray([math.cos(yaw),0,-math.sin(yaw)]);right=np.cross(forward,[0,1,0])
        head=w.head_point();mouth=head+forward*.10+np.asarray([0,-.065,0])
        for frame in range(CONTROLS['gesture_samples']):
            u=frame/(CONTROLS['gesture_samples']-1);wave=math.sin(6*math.pi*u)
            if phase=='brush_strokes':target=mouth+right*.018*wave;measure=tip
            elif phase=='rinse':target=mouth+forward*.035+np.asarray([0,-.03+.02*wave,0]);measure=tip
            elif phase=='toothpaste_dispense':
                point=w.items['toothbrush'].transformation.transform_point(w.mn.Vector3(w.anchor_body('toothbrush','tip')))
                target=np.asarray(point)+np.asarray([0,.02+.008*wave,0]);measure=tip
            elif phase in ('cleanser_dispense','moisturizer_dispense'):
                point=w.items[item].transformation.transform_point(w.mn.Vector3(w.anchor_body(item,'tip')))
                target=np.asarray(point)+np.asarray([0,.015+.01*wave,0]);measure=hand
            elif phase=='towel_dry':target=head+forward*.12+right*.045*wave+np.asarray([0,-.045+.025*math.sin(2*math.pi*u),0]);measure=tip
            else:
                center=head+forward*.10+np.asarray([0,-.025,0])
                target=np.concatenate([center-right*.06+np.asarray([0,.025*wave,0]),center+right*.06+np.asarray([0,-.025*wave,0])])
                measure=lambda:np.concatenate([hand(0),hand(1)])
            if frame==0:
                self.actions[1]='REACH current work target'
                yield from self.reach(1,target,measure,bilateral=bilateral)
                pose=GesturePose(w)
                self.phase=phase
            fit=_solve_fk(pose,groups,measure,target,iterations=70,tolerance=.003)
            self.sync_held();actual=np.asarray(measure())
            error=float(np.max(np.linalg.norm((actual-np.asarray(target)).reshape(-1,3),axis=1)))
            feet=_feet_geometry(human,names,urdf)
            if not math.isfinite(error) or error>CONTROLS['fit_tolerance_m'] or not standing_visual_feet_valid(feet,current_floor):
                self.event('work_motion_failure',phase=phase,error_m=error,fit=fit,feet=feet)
                raise RuntimeError('Actual gesture fit/foot gate failed; no semantic completion')
            yield
            self.sync_held();actual=np.asarray(measure())
            error=float(np.max(np.linalg.norm((actual-np.asarray(target)).reshape(-1,3),axis=1)))
            feet=_feet_geometry(human,names,urdf)
            rows.append(dict(tick=w.tick,native_time_seconds=float(w.sim.get_world_time()),
                target=np.asarray(target).tolist(),actual=actual.tolist(),error_m=error,
                feet=feet,measured_floor_y=current_floor,hands_world=np.concatenate([hand(0),hand(1)]).tolist(),
                tool_native_id=int(w.items[item].object_id) if item else None,
                actual_human_grasp_id=int(w.grasp(1).snap_idx) if w.grasp(1).is_grasped else None,
                joints=list(human.sim_obj.joint_positions),facing_diagnostic=self.face_diagnostic(target)))
            if not math.isfinite(error) or error>CONTROLS['fit_tolerance_m'] or not standing_visual_feet_valid(feet,current_floor):
                raise RuntimeError('Post-step actual motion differs from accepted FK pose')
        metrics=validate_motion_rows(rows,CONTROLS['fit_tolerance_m'])
        evidence=dict(measurement_source='native_adapter',actor='human',phase=phase,samples=len(rows),
             hand_path_length_m=metrics['hand_path_length_m'],max_target_error_m=metrics['max_target_error_m'],declared_tolerance_m=CONTROLS['fit_tolerance_m'],
             work_pose_valid=True,trajectory_complete=True)
        evidence['work_pose_scope']='Measured native hand/tool path and standing skeleton feet; rendered facing/skin/oral contact not validated'
        if item:evidence['native_id']=int(w.items[item].object_id)
        self.flow.commit_phase(phase,evidence)
        self.event('actual_motion_phase',phase=phase,evidence=evidence,rows=rows)
        self.phase=None

    def run(self):
        self.w.capture_frame()
        while self.w.tick<self.budget:
            self.schedule()
            for uid in (0,1):
                if uid not in self.jobs:
                    self.actions[uid]='WAIT'
                    self.event('observed_wait',actor_uid=uid,reason='no_current_unclaimed_enabled_operation',duration_seconds=self.w.dt)
                    continue
                try:next(self.jobs[uid])
                except StopIteration:
                    del self.jobs[uid];self.actions[uid]='WAIT';self.access[uid]=None
                    self.event('actor_access_lease_released',actor_uid=uid)
            self.sync_held();self.w.step();self.sync_held()
            self.w.capture_frame(action=self.actions[0],phase=self.phase or self.actions[1])
            if self.flow.terminal() and not self.jobs:
                self.finished=True;break
        final=dict(current_workflow=self.flow.private_snapshot(),current_native_supports={
            i:self.w.supported(i,self.flow.support[i]) if self.flow.support[i] is not None else False for i in self.w.items},
            native_hands_empty=all(not self.w.grasp(i).is_grasped for i in (0,1)),
            native_ids={k:int(v.object_id) for k,v in self.w.items.items()},pending_jobs=list(self.jobs),access_leases=self.access,
            native_support_measurements={i:self.w.support_evidence(i,self.flow.support[i]) if self.flow.support[i] is not None else None for i in self.w.items})
        passed=self.finished and current_terminal_valid(self.flow,final['current_native_supports'],final['native_ids'],
            final['native_hands_empty'],self.jobs,self.access)
        self.w.write('workflow_events.json',self.flow.events)
        self.w.write('reference_terminal.json',dict(status='CURRENT_TERMINAL_VERIFIED_PENDING_CLEANUP' if passed else 'INCOMPLETE',
            final=final,physical_force_or_medical_cleanliness=False,model_result=False,
            watchdog_exhaustion_is_resource_abort_not_task_deadline=not self.finished))
        if not passed:raise RuntimeError('Reference did not satisfy actual current terminal')
        return final

    def preserve_evidence(self):
        self.w.write('workflow_events.json',self.flow.events)
        self.w.write('reference_pose_queries.json',self.pose_records)
        self.w.write('reference_motion_samples.json',self.motion_rows)
        (self.w.out/'private').mkdir(exist_ok=True)
        self.w.write('private/reference_decisions.json',dict(private_policy=self.policy,
            private_not_model_input=True,heuristic_multiple_help_set_not_optimality_proof=True,decisions=self.private_decisions))
        self.w.write('public_robot_feedback.json',getattr(self.w,'public_robot_feedback',[]))
        self.w.write('reference_partial_state.json',self.flow.private_snapshot())
