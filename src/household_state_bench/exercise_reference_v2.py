"""Task-owned scripted exercise driver. Native execution is an explicit call.

Kinematic FK poses and force-grasp attachment do not establish contact forces,
biomechanics or a real robot's ability to lift a20kg bar. All failed gates stop
and preserve the run; no automatic alternate pose/height/template/seed is tried.
"""
import math
from pathlib import Path

from .exercise_workflow_v2 import ExerciseWorkflowV2, WORK_ITEM, FINAL, parse_action
from .exercise_motion import Timeline, NativeDeadliftRetarget, PREREQUISITE_FRAMES, rigid_inverse, transform_points, quaternion_slerp_xyzw
from .exercise_recording_v2 import ExerciseRecorderV2 as ExerciseRecorder, write_json, sha
from .native_mesh_frames import rigid_inverse as measured_attachment_inverse


def native_arm_midpoint_seed(original,lower,upper):
    """One declared nonsingular seed from actual finite joint limits, no retry."""
    import numpy as np
    a,lo,hi=(np.asarray(v,dtype=float) for v in (original,lower,upper))
    if a.ndim!=1 or a.shape!=lo.shape or a.shape!=hi.shape or not np.isfinite(np.r_[a,lo,hi]).all() or np.any(lo>hi):
        raise ValueError('Same-shaped finite native arm positions and limits required')
    bounded=hi-lo<=2*math.pi+1e-5
    return np.clip(np.where(bounded,(lo+hi)/2,a),lo,hi)


def due_deadlift_source_index(elapsed_native_seconds, previous_source_index):
    """Keep every declared third source frame, timed by the actual clock.

    Some control intervals hold the preceding pose. A delayed clock which skips
    a required source sample is rejected rather than silently dropping it.
    """
    if not math.isfinite(elapsed_native_seconds) or elapsed_native_seconds < 0:
        raise RuntimeError('Finite nonnegative native motion elapsed time required')
    index=min(504,int(math.floor((elapsed_native_seconds+1e-9)/.1))*3)
    expected=0 if previous_source_index is None else previous_source_index+3
    if index>expected:
        raise RuntimeError('Actual exercise clock skipped a required source sample')
    return index if index==expected else None


def human_observed_action(state,job):
    if state=='deadlift':return 'DeadliftSet'
    if state in ('approach','depart','approach_work'):return 'WALK'
    if state=='face_work':return 'TURN'
    return (job or {}).get('kind','WAIT')


def vertical_landing_contact(start,end,floor_y,final_interval):
    """A final vertical Place may touch its exact declared support surface."""
    if final_interval is not True:return False
    if not all(math.isfinite(float(v))for v in (*start,*end,floor_y)):return False
    return (end[1]<start[1] and abs(end[1]-floor_y)<=.003
            and math.hypot(end[0]-start[0],end[2]-start[2])<=.003)


def current_human_camera_target(base_position,hand_position):
    """Keep a face-height hand from aiming the work camera at the ceiling.

    Only actual present base/hand positions are used. The shared camera adds
    its own0.25m head-framing allowance after this task-local target is supplied.
    """
    if not all(math.isfinite(float(v))for v in (*base_position,*hand_position)):
        raise ValueError('Finite actual current camera anchors required')
    result=[float(v)for v in hand_position]
    result[1]=min(result[1],float(base_position[1])+.85)
    return result


def native_phase_fraction(elapsed,duration):
    """Recognize a due native phase despite sub-nanosecond float subtraction."""
    if not math.isfinite(elapsed)or not math.isfinite(duration)or duration<=0:
        raise ValueError('Finite elapsed time and positive phase duration required')
    if elapsed>=duration-1e-9:return 1.
    return min(1.,max(0.,elapsed/duration))


def human_held_pose_command(rotation_xyzw,hand_world,grip_body):
    """One authored rigid pose command; never reuse a measured object's scale."""
    import numpy as np
    q=np.asarray(rotation_xyzw,dtype=float);hand=np.asarray(hand_world,dtype=float);grip=np.asarray(grip_body,dtype=float)
    if q.shape!=(4,)or hand.shape!=(3,)or grip.shape!=(3,)or not np.isfinite(np.r_[q,hand,grip]).all()or np.linalg.norm(q)<1e-12:
        raise ValueError('Finite human attachment command anchors required')
    x,y,z,s=q/np.linalg.norm(q)
    r=np.asarray([[1-2*(y*y+z*z),2*(x*y-z*s),2*(x*z+y*s)],
                  [2*(x*y+z*s),1-2*(x*x+z*z),2*(y*z-x*s)],
                  [2*(x*z-y*s),2*(y*z+x*s),1-2*(x*x+y*y)]])
    result=np.eye(4);result[:3,:3]=r;result[:3,3]=hand-r@grip
    return result.tolist()


class ExerciseReferenceV2:
    def __init__(self, world, private_policy='block_first', max_seconds=240.):
        self.w, self.flow = world, ExerciseWorkflowV2(private_policy)
        self.max_seconds = float(max_seconds)
        self.timeline = Timeline.load(world.repo/'assets/payloads/home_exercise_v1/motions/barbell_deadlift_positions.npz')
        self.protocol = __import__('json').loads((world.repo/'benchmark/scenarios/home_exercise_v1/inference_protocol.json').read_text(encoding='utf-8'))
        self.recorder = None
        self.robot_job, self.human_job, self.retarget = None, None, None
        self.human_state = 'approach'
        self.motion_rows, self.work_rows, self.transport_rows = [], [], []
        self.route_rows, self.prerequisite_rows = [], []
        self.robot_policy = 'reference'; self.qwen_client = None; self.feedback = []; self.next_decision_tick = 0
        self.motion_start = None
        self.last_bar_body = None
        self.sample_name = None
        self.human_route = self.route(1, world.layout['human_lift']['position'])
        self.human_start = world.np.asarray(world.actor(1).base_pos).copy()

    def event(self, kind, **fields):
        row = dict(event=kind,tick=self.w.tick,native_time_seconds=float(self.w.sim.get_world_time()),**fields)
        self.w.events.append(row)
        return row

    def require(self, value, message):
        if not value: raise RuntimeError(message)

    def route(self, uid, target):
        w, np = self.w, self.w.np
        start = np.asarray(w.actor(uid).base_pos,dtype=float)
        if uid==0:start[1]+=w.robot_navmesh_floor_delta
        target = np.asarray(target,dtype=float)
        snapped = np.asarray(w.sim.pathfinder.snap_point(w.mn.Vector3(target)),dtype=float)
        nav_measurement=dict(actor_uid=uid,tick=w.tick,declared_target=target.tolist(),
            actual_snapped_point=snapped.tolist() if np.isfinite(snapped).all() else None,
            residual_m=float(np.linalg.norm(snapped-target)) if np.isfinite(snapped).all() else None,
            accepted=bool(np.isfinite(snapped).all() and np.linalg.norm(snapped-target)<=.08))
        import json
        with (w.out/'native_route_target_measurements.jsonl').open('a') as stream:
            stream.write(json.dumps(nav_measurement,allow_nan=False)+'\n')
        self.require(np.isfinite(snapped).all() and np.linalg.norm(snapped-target)<=.08,
                     'Declared destination is not on the actual native navmesh')
        path=w.hs.ShortestPath();path.requested_start=w.mn.Vector3(start);path.requested_end=w.mn.Vector3(snapped)
        self.require(w.sim.pathfinder.find_path(path),'No native route to the exact declared approach; no alternate search')
        points=[np.asarray(x,dtype=float) for x in path.points]
        if uid==0 and not self.flow.private_audit()['departed']:
            from .family_navigation import path_clear
            r=w.layout['lift_region_xz'];box={'min_world':[r['min'][0],w.floor_y,r['min'][1]],
                                            'max_world':[r['max'][0],w.floor_y+2,r['max'][1]]}
            if not path_clear(points,[box],radius=.25):
                via=w.np.asarray(w.layout['robot_safety_waypoint'],dtype=float)
                snapped_via=w.np.asarray(w.sim.pathfinder.snap_point(w.mn.Vector3(via)),dtype=float)
                self.require(w.np.isfinite(snapped_via).all() and w.np.linalg.norm(snapped_via-via)<=.08,'Declared exercise detour waypoint is not on native navmesh')
                points=[]
                for left,right in ((start,snapped_via),(snapped_via,snapped)):
                    leg=w.hs.ShortestPath();leg.requested_start=w.mn.Vector3(left);leg.requested_end=w.mn.Vector3(right)
                    self.require(w.sim.pathfinder.find_path(leg),'No native route through the single declared detour')
                    pp=[w.np.asarray(x,dtype=float) for x in leg.points]
                    self.require(path_clear(pp,[box],radius=.25),'Declared detour still enters active exercise region')
                    points.extend(pp if not points else pp[1:])
        control=[x.copy() for x in (points[1:] or [snapped])]
        if uid==1:
            # Navmesh Y is not the authored humanoid sole/support convention.
            # Preserve every native XZ point. The final physical leg reaches
            # the already measured zone height (including the thin rug).
            control[-1][1]=target[1]
        if hasattr(self,'route_rows'):
            self.route_rows.append({'uid':uid,'start':start.tolist(),'target':target.tolist(),
                'points':[x.tolist() for x in points],
                'returned_actor_control_points':[x.tolist() for x in control],
                'human_final_support_height_retained':uid==1,
                'native_geodesic_distance':float(path.geodesic_distance)})
        return control

    def move(self, uid, points):
        w,np=self.w,self.w.np;a=w.actor(uid)
        before=np.asarray(a.base_pos,dtype=float); position=before.copy()
        if uid==0:position[1]+=w.robot_navmesh_floor_delta
        if not points:return True
        delta=points[0]-position
        heading=math.atan2(-float(delta[2]),float(delta[0])) if np.linalg.norm(delta[[0,2]])>.003 else float(a.base_rot)
        turn=(heading-float(a.base_rot)+math.pi)%(2*math.pi)-math.pi
        yaw=float(a.base_rot)+max(-.15,min(.15,turn))
        # Turn before moving; carried-bar corner sweeps include these samples.
        if abs(turn)<.18:
            distance=float(np.linalg.norm(delta));amount=min(distance,1.0*w.dt)
            if distance>1e-8:position+=delta/distance*amount
            if distance<=amount+1e-8:points.pop(0)
        a.base_rot=yaw
        physical=position-np.asarray([0.,w.robot_navmesh_floor_delta,0.]) if uid==0 else position
        a.base_pos=w.mn.Vector3(physical);a.update()
        travelled=float(np.linalg.norm(physical-before))
        if uid==1 and travelled>1e-7:
            base=w.mn.Matrix4(a.base_transformation);w.walk.reset(w.mn.Matrix4(base))
            # reset() retains its Matrix4 argument; keep the admitted path base
            # separate from the controller's own forward translation.
            w.walk.translate_and_rotate_with_gait(travelled,0.)
            w.apply_human_motion(list(w.walk.joint_pose),w.walk.obj_transform_offset,base)
            actual_ground=np.asarray(a.base_pos,dtype=float)
            self.require(np.linalg.norm(actual_ground-physical)<=2e-5,'Human gait changed the admitted path position')
        self.event('native_locomotion_sample',actor='human' if uid else 'robot',position=physical.tolist(),
                   native_distance_m=travelled,yaw=yaw,gait_applied=uid==1 and travelled>1e-7)
        return not points

    def grip_local_body(self,key):
        w=self.w
        mesh=w.layout['grip_anchors_mesh'][key]
        return transform_points(w.frames[key]['body_from_mesh_rows'],w.np.asarray(mesh))

    def grip_world(self,key):
        return self.w.np.asarray(self.w.items[key].transformation.transform_point(self.w.mn.Vector3(self.grip_local_body(key))))

    def robot_arm_target(self,target,orientation=None,*,precise=False):
        """Bounded actual scalar arm FK fit; no hardcoded joint-name/index map."""
        w,np=self.w,self.w.np;a=w.actor(0)
        original=np.asarray(a.arm_joint_pos,dtype=float).copy();joints=original.copy()
        self.require(1<=len(joints)<=10,'Unexpected native robot arm')
        lower,upper=(np.asarray(x,dtype=float) for x in a.arm_joint_limits)
        self.require(lower.shape==joints.shape and upper.shape==joints.shape and
                     np.isfinite(lower).all() and np.isfinite(upper).all() and np.all(lower<=upper),
                     'Actual native scalar arm limits are missing or invalid')
        joints=native_arm_midpoint_seed(original,lower,upper)
        solver_seed=joints.copy()
        def measure(values):
            self.set_robot_arm(values)
            return np.asarray(a.ee_transform(0).translation,dtype=float)
        position_measure=measure
        if orientation is not None:
            orientation=np.asarray(orientation,dtype=float)
            desired=np.r_[np.asarray(target),orientation.reshape(-1)*.25]
            def measure(values):
                position=position_measure(values)
                return np.r_[position,np.asarray(a.ee_transform(0).rotation()).reshape(-1)*.25]
        else:desired=np.asarray(target)
        history=[]
        try:
            for _ in range(80):
                actual=measure(joints);error=desired-actual;history.append(float(np.linalg.norm(error)))
                pe=float(np.linalg.norm(np.asarray(a.ee_transform(0).translation)-target))
                re=0. if orientation is None else float(np.linalg.norm(np.asarray(a.ee_transform(0).rotation())-orientation))
                if pe<=(.00002 if precise else .005) and re<=(.00002 if precise else .007):break
                columns=[]
                for index in range(len(joints)):
                    trial=joints.copy()
                    delta=.006 if joints[index]+.006<=upper[index] else -.006
                    trial[index]=np.clip(joints[index]+delta,lower[index],upper[index])
                    applied=trial[index]-joints[index]
                    columns.append((measure(trial)-actual)/applied if abs(applied)>1e-10 else np.zeros(len(desired)))
                jac=np.stack(columns,axis=1)
                step=jac.T@np.linalg.solve(jac@jac.T+np.eye(len(desired))*.025**2,error)
                norm=float(np.linalg.norm(step))
                if norm>.18:step*=.18/norm
                accepted=False
                for fraction in (1.,.5,.25):
                    trial=np.clip(joints+step*fraction,lower,upper)
                    if np.linalg.norm(desired-measure(trial))<history[-1]-(1e-10 if precise else 1e-7):
                        joints=trial;accepted=True;break
                if not accepted:break
            measure(joints)
            final_error=float(np.linalg.norm(np.asarray(a.ee_transform(0).translation)-target))
            rotation_error=0. if orientation is None else float(np.linalg.norm(np.asarray(a.ee_transform(0).rotation())-orientation))
            import json
            with (w.out/'robot_target_measurements.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(tick=w.tick,target=np.asarray(target).tolist(),actual_ee=list(a.ee_transform(0).translation),
                    base_position=list(a.base_pos),base_yaw=float(a.base_rot),final_error_m=final_error,rotation_matrix_error=rotation_error,
                    target_rotation=None if orientation is None else orientation.tolist(),actual_rotation=np.asarray(a.ee_transform(0).rotation()).tolist(),
                    precision_profile='BAR_CARTESIAN_0P2MM_0P0002FROB' if precise else 'REGULAR_NATIVE_ARM',
                    original_joints=original.tolist(),solver_seed=solver_seed.tolist(),solver_initialization='ONE_NATIVE_FINITE_LIMIT_MIDPOINT_NO_MULTISTART',
                    end_joints=joints.tolist(),actual_end_joint_readback=[float(v) for v in a.arm_joint_pos],history=history,lower=lower.tolist(),upper=upper.tolist()))+'\n')
            self.require(final_error<=(.0002 if precise else .075) and rotation_error<=(.0002 if precise else .014),
                         'Robot hand cannot reach exact object/release pose')
            return {'start':original,'end':joints.copy(),'history':history,'final_error_m':final_error,
                    'actual_lower_limits':lower.copy(),'actual_upper_limits':upper.copy()}
        finally:measure(original)

    def set_robot_arm(self,values):
        """Respect the installed update() fixed-arm controller, if enabled."""
        actor=self.w.actor(0)
        ctrl=[float(x)for x in values]
        lower,upper=actor.arm_joint_limits
        self.require(len(ctrl)==len(lower)==len(upper) and
                     all(math.isfinite(x) and float(lo)-1e-7<=x<=float(hi)+1e-7
                         for x,lo,hi in zip(ctrl,lower,upper)),
                     'Native arm command exceeds actual joint limits')
        if getattr(actor,'_fix_joint_values',None)is not None:
            actor.set_fixed_arm_joint_pos(ctrl)
        else:actor.arm_joint_pos=ctrl
        actor.update()

    def held_update(self,uid,key,job):
        w=self.w;gm=w.grasp(uid);obj=w.items[key]
        if uid==0:
            before=w.mn.Matrix4(obj.transformation);job['attachment'].update()
            self.sweep(key,before,obj.transformation,uid,
                departure_zone=job['source'] if job.get('phase')=='lift_carry' else None,
                landing_zone=job['target'] if job.get('phase')=='bar_lower_vertical' and job.get('release_fraction')==1. else None)
            return
        self.require(gm.is_grasped and int(gm.snap_idx)==int(obj.object_id),'Lost actual same-ID grasp')
        rotation=w.mn.Quaternion.rotation(w.mn.Rad(float(w.actor(uid).base_rot)-job['grasp_yaw']),w.mn.Vector3.y_axis())*job['grasp_rotation']
        previous=w.mn.Matrix4(obj.transformation)
        raw_previous=w.matrix_rows(previous);measured_attachment_inverse(raw_previous)
        command=human_held_pose_command(list(rotation.vector)+[float(rotation.scalar)],
            list(w.actor(uid).ee_transform(0).translation),self.grip_local_body(key))
        obj.transformation=w.native_matrix(command)
        self.sweep(key,previous,obj.transformation,uid)
        gm._keep_T=w.actor(uid).ee_transform(0).inverted()@obj.transformation
        gm.update_object_to_grasp()
        observed=w.matrix_rows(obj.transformation);error=float(w.np.max(w.np.abs(w.np.asarray(observed)-w.np.asarray(command))))
        with(w.out/'human_attachment_commands.jsonl').open('a')as stream:
            import json
            stream.write(json.dumps(dict(tick=w.tick,native_time=float(w.sim.get_world_time()),object_id=key,
                raw_previous_body=raw_previous,raw_grasp_rotation_xyzw=list(job['grasp_rotation'].vector)+[float(job['grasp_rotation'].scalar)],
                intended_rigid_body=command,raw_observed_body=observed,command_readback_max_error=error))+'\n')
        self.require(error<=1e-5,'Human rigid pose command/readback exceeded native roundoff budget')
        measured_attachment_inverse(observed)

    def sweep(self,key,before,after,uid,departure_zone=None,landing_zone=None):
        """Bounded actual native ray sweep of full retained object's box/shaft.

        Eight subdivisions of each control interval plus8box corners and17shaft
        samples. This is explicitly a sampled kinematic clearance check, not a
        continuous convex sweep, force/collision simulation or navmesh radius.
        """
        w,np=self.w,self.w.np;obj=w.items[key]
        if key!='barbell':return
        bb=obj.root_scene_node.cumulative_bb
        root_from=w.np.asarray(w.frames[key]['body_from_root_rows'])
        points=[w.mn.Vector3(transform_points(root_from,np.array([x,y,z]))) for x in (bb.min.x,bb.max.x) for y in (bb.min.y,bb.max.y) for z in (bb.min.z,bb.max.z)]
        points += [w.mn.Vector3(transform_points(w.frames[key]['body_from_mesh_rows'],np.array([0.,.225,z])))
                   for z in np.linspace(-1.1,1.1,17)]
        actor=w.actor(uid).sim_obj
        ignored={int(obj.object_id),int(actor.object_id)}|{int(x) for x in getattr(actor,'link_object_ids',{})}
        qa=w.mn.Quaternion.from_matrix(before.rotation());qb=w.mn.Quaternion.from_matrix(after.rotation())
        matrices=[]
        for alpha in np.linspace(0.,1.,9):
            values=quaternion_slerp_xyzw(list(qa.vector)+[qa.scalar],list(qb.vector)+[qb.scalar],float(alpha))
            q=w.mn.Quaternion(w.mn.Vector3(values[:3]),float(values[3]))
            t=before.translation*(1-float(alpha))+after.translation*float(alpha)
            matrices.append(w.mn.Matrix4.from_(q.to_matrix(),t))
        rays=0;landing_contacts=0
        for a,b in zip(matrices,matrices[1:]):
            for point in points:
                start=np.asarray(a.transform_point(point));end=np.asarray(b.transform_point(point));delta=end-start;length=float(np.linalg.norm(delta))
                if length<1e-8:continue
                hits=w.sim.cast_ray(w.hs.geo.Ray(w.mn.Vector3(start),w.mn.Vector3(delta/length))).hits;rays+=1
                def departing_contact(h):
                    return (departure_zone is not None and int(h.object_id) in w.layout['support_ids'][departure_zone]
                        and abs(float(start[1])-w.floor_heights[departure_zone])<=.003
                        and float(h.ray_distance)<=.003 and delta[1]>0 and end[1]>=start[1])
                def arriving_contact(h):
                    return (landing_zone is not None and int(h.object_id)in w.layout['support_ids'][landing_zone]
                        and vertical_landing_contact(start,end,w.floor_heights[landing_zone],True))
                relevant=[h for h in hits if float(h.ray_distance)<=length+.002 and int(h.object_id)not in ignored]
                landing_contacts+=sum(1 for h in relevant if arriving_contact(h))
                blocking=[h for h in relevant if not departing_contact(h) and not arriving_contact(h)]
                if blocking:
                    self.event('bar_sweep_blocked',start=start.tolist(),end=end.tolist(),hits=[dict(id=int(h.object_id),distance=float(h.ray_distance),point=list(h.point)) for h in blocking],departure_zone=departure_zone,landing_zone=landing_zone)
                self.require(not blocking,'Full2.2m carried bar sampled sweep obstructed; no route/size fallback')
        self.transport_rows.append({'tick':w.tick,'object_id':key,'retained_shaft_length_m':2.2,
            'subdivisions':8,'sample_points':len(points),'actual_native_rays':rays,'obstruction':False,
            'final_vertical_landing_support_contacts':landing_contacts,'landing_zone':landing_zone,
            'continuous_convex_sweep_or_force_collision_proof':False})

    def grasp(self,uid,key,job,*,bilateral=False):
        w=self.w;gm=w.grasp(uid);obj=w.items[key]
        if uid==0:
            from .exercise_attachment_v2 import TaskAttachmentV2
            attachment=TaskAttachmentV2(w,w.manager_contract,obj,self.grip_local_body(key),w.layout['support_ids'][job['source']])
            job['attachment']=attachment;attachment.acquire()
            self.flow.ack_grasp('robot',key,dict(actor='robot',object_id=key,same_native_id=True,grasp_verified=True,hand_fit_verified=True))
            self.event('robot_native_grasp',object_id=key,native_id=int(obj.object_id),physical_contact_force_validated=False)
            return
        self.require(not gm.is_grasped and w.holder(key) is None,'Native object ownership conflict')
        hand_error=float(w.np.linalg.norm(w.np.asarray(w.actor(uid).ee_transform(0).translation)-self.grip_world(key)))
        if not bilateral:self.require(hand_error<=.08,'Force attachment cannot bypass hand fit')
        before=w.mn.Matrix4(obj.transformation);gm.snap_to_obj(obj.object_id,force=True)
        # Explicit kinematic authored attachment retains the measured object frame.
        obj.transformation=before
        self.require(gm.is_grasped and int(gm.snap_idx)==int(obj.object_id),'Native same-ID grasp failed')
        job.update(grasp_rotation=w.mn.Quaternion(obj.rotation.vector,obj.rotation.scalar),grasp_yaw=float(w.actor(uid).base_rot))
        self.flow.ack_grasp('human' if uid else 'robot',key,dict(actor='human' if uid else 'robot',object_id=key,
            same_native_id=True,grasp_verified=True,hand_fit_verified=True))
        self.event('native_force_grasp',actor='human' if uid else 'robot',object_id=key,native_id=int(obj.object_id),
            hand_fit_error_m=hand_error,bilateral_visual_fit=bilateral,physical_contact_force_validated=False)

    def release(self,uid,key):
        w=self.w;gm=w.grasp(uid)
        self.require(gm.is_grasped and int(gm.snap_idx)==int(w.items[key].object_id),'Wrong object release')
        if uid==0:
            self.robot_job['attachment'].release()
        else: gm.desnap(force=True)
        self.require(not gm.is_grasped and w.holder(key) is None,'Native release failed')
        self.event('native_release',actor='human' if uid else 'robot',object_id=key,native_id=int(w.items[key].object_id))

    def start_robot(self):
        audit=self.flow.private_audit()
        # SCRIPTED reference scheduler only. Never used as model candidates/GT.
        actions=[]
        for key in ('yoga_block','hand_towel'):
            o=audit['objects'][key]
            if not o['used'] and o['zone']!='next_station' and o['claim'] is None:actions.append(('SUPPLY_ITEM',key))
        for key in ('barbell','yoga_block','hand_towel'):
            o=audit['objects'][key]
            if o['used'] and o['zone']!=FINAL[key] and o['claim'] is None and (key!='barbell' or audit['departed']):
                actions.append(('RETURN_ITEM',key))
        if self.w.tick < self.next_decision_tick: return
        if self.robot_policy == 'qwen':
            if self.qwen_client.count >= 48: raise RuntimeError('48 actual model choices exhausted; no silent rule fallback')
            action, key = self.qwen_action()
            if action == 'WAIT': self.next_decision_tick = self.w.tick+10; return
        else:
            if not actions: self.next_decision_tick = self.w.tick+10; return
            action,key=actions[0]
        source=audit['objects'][key]['zone']
        try: target=self.flow.claim_transport('robot',action,key)
        except Exception as error:
            if self.robot_policy != 'qwen': raise
            self.feedback.append({'action':action+' '+str(key),'success':False,'detail':str(error)})
            self.next_decision_tick=self.w.tick+10; self.event('robot_current_rejection',command=action+' '+str(key),reason=str(error)); return
        self.robot_job={'action':action,'key':key,'source':source,'target':target,'phase':'approach',
                        'route':self.route(0,self.w.layout['robot_approaches'][source]),'route_verified':True}
        self.event('robot_action_attempt',action=action,object_id=key,source=source,target=target)

    def advance_robot(self):
        w=self.w
        if self.robot_job is None:self.start_robot()
        if self.robot_job is None:
            self.flow.observe_wait('robot',w.last_native_elapsed,'No currently unclaimed useful supply/clear',
                                   {'actor':'robot','native_interval_observed':True});return
        job=self.robot_job;key=job['key']
        if job['phase'] in ('bar_align_above','bar_lower_vertical'):
            self.advance_bar_release(job);return
        if job['phase']=='approach':
            if not self.move(0,job['route']):return
            job['phase']='face_grasp'
        if job['phase']=='face_grasp':
            if not self.robot_face(self.grip_world(key)):return
            job.update(phase='reach_grasp',arm=self.robot_arm_target(self.grip_world(key)),arm_tick=0)
            self.arm_fit_event(job)
        if job['phase'] in ('reach_grasp','reach_release'):
            job['arm_tick']+=1;alpha=min(1.,job['arm_tick']/8.)
            arm=job['arm'];self.set_robot_arm((1-alpha)*arm['start']+alpha*arm['end'])
            self.event('native_robot_arm_sample',object_id=key,phase=job['phase'],fraction=alpha,
                actual_joint_positions=[float(x)for x in w.actor(0).arm_joint_pos],
                actual_hand_world=list(w.actor(0).ee_transform(0).translation))
            if job['phase']=='reach_release':self.held_update(0,key,job)
            if alpha<1.:return
            if job['phase']=='reach_grasp':
                self.grasp(0,key,job)
                job.update(phase='lift_carry',lift_started=float(w.sim.get_world_time()),lift_body=w.mn.Matrix4(w.items[key].transformation))
                # The next actual native interval starts lifting. Re-solving
                # the full6D arm at u=0 can rotate a floor-supported long bar
                # into its source before any upward clearance is requested.
                return
            else:
                self.finish_robot_release(job);return
        if job['phase']=='lift_carry':
            u=min(1.,max(0.,(float(w.sim.get_world_time())-job['lift_started'])/.8));v=u*u*(3.-2.*u)
            body=w.mn.Matrix4(job['lift_body']);body.translation+=w.mn.Vector3(0.,.30*v,0.)
            ee=body@w.native_matrix(measured_attachment_inverse(job['attachment'].K))
            arm=self.robot_arm_target(w.np.asarray(ee.translation),w.np.asarray(ee.rotation()))
            self.set_robot_arm(arm['end']);self.held_update(0,key,job)
            self.event('native_robot_held_lift',object_id=key,fraction=u,declared_clearance_m=.30,actual_object=w.object_packet(key))
            if u<1.:return
            job.update(phase='carry',route=self.route(0,w.layout['robot_approaches'][job['target']]))
        if job['phase']=='carry':
            arrived=self.move(0,job['route']);self.held_update(0,key,job)
            if arrived:
                job['phase']='align_release'
        if job['phase']=='align_release':
                pose=w.layout['destinations'][job['target']][key]
                q=w.mn.Quaternion(w.mn.Vector3(pose['rotation_xyzw'][:3]),pose['rotation_xyzw'][3])
                goal_body=w.mn.Matrix4.from_(q.to_matrix(),w.mn.Vector3(pose['position']))
                if not self.robot_face(goal_body.translation):
                    self.held_update(0,key,job);return
                if key=='barbell':
                    above=w.mn.Matrix4(goal_body);above.translation+=w.mn.Vector3(0.,.30,0.)
                    job.update(phase='bar_align_above',release_from=w.mn.Matrix4(w.items[key].transformation),
                        release_to=above,release_goal=goal_body,release_started=float(w.sim.get_world_time()))
                    return
                goal_ee=goal_body@w.native_matrix(measured_attachment_inverse(job['attachment'].K))
                job.update(phase='reach_release',arm=self.robot_arm_target(w.np.asarray(goal_ee.translation),w.np.asarray(goal_ee.rotation())),arm_tick=0)
                self.arm_fit_event(job)

    def advance_bar_release(self,job):
        """Keep the bar clear while aligning, then lower vertically via actual FK."""
        w,np=self.w,self.w.np
        u=native_phase_fraction(float(w.sim.get_world_time())-job['release_started'],.8);v=u*u*(3.-2.*u)
        left,right=job['release_from'],job['release_to']
        qa=w.mn.Quaternion.from_matrix(left.rotation());qb=w.mn.Quaternion.from_matrix(right.rotation())
        values=quaternion_slerp_xyzw(list(qa.vector)+[qa.scalar],list(qb.vector)+[qb.scalar],v)
        q=w.mn.Quaternion(w.mn.Vector3(values[:3]),values[3])
        body=w.mn.Matrix4.from_(q.to_matrix(),left.translation*(1-v)+right.translation*v)
        ee=body@w.native_matrix(measured_attachment_inverse(job['attachment'].K))
        arm=self.robot_arm_target(np.asarray(ee.translation),np.asarray(ee.rotation()),precise=True)
        self.set_robot_arm(arm['end']);job['release_fraction']=u
        self.event('native_bar_cartesian_release_attempt',phase=job['phase'],fraction=u,
            intended_body=w.matrix_rows(body),final_vertical_landing_enabled=job['phase']=='bar_lower_vertical' and u==1.)
        self.held_update(0,'barbell',job)
        self.event('native_bar_cartesian_release',phase=job['phase'],fraction=u,
            intended_body=w.matrix_rows(body),actual_object=w.object_packet('barbell'))
        if u<1.:return
        if job['phase']=='bar_align_above':
            job.update(phase='bar_lower_vertical',release_from=w.mn.Matrix4(w.items['barbell'].transformation),
                release_to=job['release_goal'],release_started=float(w.sim.get_world_time()),release_fraction=0.)
            return
        self.finish_robot_release(job)

    def finish_robot_release(self,job):
        w=self.w;key=job['key'];pose=w.layout['destinations'][job['target']][key]
        expected=w.np.asarray(pose['position']);actual=w.np.asarray(w.items[key].translation)
        self.require(w.np.linalg.norm(expected-actual)<=.08,'Release pose residual too large; no pose snap correction')
        self.release(0,key);support=w.supported(key,job['target'])
        self.require(support['verified'],'Released prop lacks declared current support')
        self.flow.ack_transport_release('robot',key,job['target'],dict(actor='robot',object_id=key,zone=job['target'],
            same_native_id=True,released=True,supported=True,hand_empty=True,route_verified=job['route_verified']))
        self.event('robot_action_completed',action=job['action'],object_id=key,support=support,
            actual_object=w.object_packet(key));self.feedback.append({'action':job['action']+' '+key,'success':True});self.robot_job=None

    def robot_face(self,target):
        w=self.w;a=w.actor(0);delta=w.np.asarray(target)-w.np.asarray(a.base_pos)
        yaw=math.atan2(-float(delta[2]),float(delta[0]));turn=(yaw-float(a.base_rot)+math.pi)%(2*math.pi)-math.pi
        if abs(turn)<=.015:return True
        a.base_rot=float(a.base_rot)+max(-.15,min(.15,turn));a.update()
        self.event('robot_face_current_manipulation',target=[float(x) for x in target],remaining_yaw_radians=turn)
        return False

    def arm_fit_event(self,job):
        arm=job['arm']
        self.event('bounded_native_arm_fit',object_id=job['key'],phase=job['phase'],
            start=arm['start'].tolist(),end=arm['end'].tolist(),error_history_m=arm['history'],
            final_error_m=arm['final_error_m'],actual_lower_limits=arm['actual_lower_limits'].tolist(),
            actual_upper_limits=arm['actual_upper_limits'].tolist())

    def start_human_supply(self):
        """Self-help when no currently available work exists; no forced idle."""
        w,np=self.w,self.w.np;audit=self.flow.private_audit()
        candidates=[key for key in ('yoga_block','hand_towel')if not audit['objects'][key]['used']
                    and audit['objects'][key]['zone']!='next_station' and audit['objects'][key]['claim']is None
                    and audit['objects'][key]['held_by']is None]
        if not candidates:return False
        key=min(candidates,key=lambda k:(float(np.linalg.norm(np.asarray(w.actor(1).base_pos)-np.asarray(w.items[k].translation))),k))
        source=audit['objects'][key]['zone'];target=self.flow.claim_transport('human','SUPPLY_ITEM',key)
        self.human_job={'kind':'HumanSupply','key':key,'phase':'approach','target':target,'source':source,
                        'route':self.route(1,w.layout['robot_approaches'][source])}
        self.human_state='self_supply';self.event('human_self_supply_attempt',object_id=key,source=source,target=target)
        return True

    def advance_human_supply(self):
        w,np=self.w,self.w.np;job=self.human_job;key=job['key']
        if job['phase']=='approach':
            if not self.move(1,job['route']):return
            w.stand();job.update(phase='reach',pose=self.make_retarget(job['source']),start=w.tick,
                start_hands=np.asarray([w.actor(1).ee_transform(i).translation for i in (0,1)]))
        if job['phase']=='reach':
            alpha=min(1.,(w.tick-job['start'])/8.);goal=np.asarray([self.grip_world(key),job['start_hands'][1]])
            job['pose'].fit_work((1-alpha)*job['start_hands']+alpha*goal)
            if alpha<1.:return
            self.grasp(1,key,job);job['pose'].restore();w.stand()
            job.update(phase='carry',route=self.route(1,w.layout['human_next']['position']))
            self.held_update(1,key,job)
        if job['phase']=='carry':
            arrived=self.move(1,job['route']);self.held_update(1,key,job)
            if not arrived:return
            w.stand();job.update(phase='release',pose=self.make_retarget('next_station'),start=w.tick,
                start_hands=np.asarray([w.actor(1).ee_transform(i).translation for i in (0,1)]))
        if job['phase']=='release':
            dest=w.layout['destinations']['next_station'][key]
            current_rotation=w.items[key].rotation
            anchor=np.asarray(w.mn.Vector3(dest['position'])+current_rotation.transform_vector(w.mn.Vector3(self.grip_local_body(key))))
            alpha=min(1.,(w.tick-job['start'])/8.);goal=np.asarray([anchor,job['start_hands'][1]])
            job['pose'].fit_work((1-alpha)*job['start_hands']+alpha*goal);self.held_update(1,key,job)
            if alpha<1.:return
            self.release(1,key);support=w.supported(key,'next_station')
            self.require(support['verified'],'Self-supplied prop release lacks actual station support')
            self.flow.ack_transport_release('human',key,'next_station',dict(actor='human',object_id=key,zone='next_station',
                same_native_id=True,released=True,supported=True,hand_empty=True,route_verified=True))
            self.event('human_self_supply_completed',object_id=key,support=support)
            job['pose'].restore();w.stand();self.human_job=None;self.human_state='next'

    def make_retarget(self, floor_zone='lift_zone'):
        w=self.w
        return NativeDeadliftRetarget(w.actor(1),self.timeline,w.layout['scene_transform_rows'],
                                     w.floor_heights[floor_zone],w.runtime['humanoid_urdf'])

    def apply_bar(self,index):
        w=self.w;s=self.timeline.sample(index)
        matrix=w.np.asarray(w.layout['scene_transform_rows'])@s['bar']@rigid_inverse(w.frames['barbell']['body_from_mesh_rows'])
        w.items['barbell'].transformation=w.native_matrix(matrix.tolist())
        return s

    def prerequisites(self):
        """Six declared zero-time native anatomy samples; NEVER a completed set."""
        w=self.w;actor=w.actor(1)
        original=(list(actor.sim_obj.joint_positions),w.mn.Matrix4(actor.offset_transform),w.mn.Matrix4(actor.base_transformation))
        bar=w.mn.Matrix4(w.items['barbell'].transformation);before=float(w.sim.get_world_time())
        try:
            row=w.layout['human_lift'];actor.base_rot=float(row['yaw']);actor.base_pos=w.mn.Vector3(row['position']);actor.update();w.stand()
            self.retarget=self.make_retarget()
            initial_expected=w.np.asarray(w.layout['scene_transform_rows'])@self.timeline.bar[0]@rigid_inverse(w.frames['barbell']['body_from_mesh_rows'])
            self.require(w.np.max(w.np.abs(w.np.asarray(w.matrix_rows(bar))-initial_expected))<=.01,
                         'Declared initial bar body pose differs from measured mesh/COM authored frame')
            initial_support=w.supported('barbell','lift_zone')
            self.require(initial_support['verified'],'Original bar is not supported at declared exercise floor')
            initial_supports={key:w.supported(key,zone)for key,zone in
                              (('barbell','lift_zone'),('yoga_block','equipment_storage'),
                               ('hand_towel','linen_home'),('yoga_mat','next_station'))}
            self.require(all(r['verified']for r in initial_supports.values()),'One of four exact initial props lacks declared native support')
            for index in PREREQUISITE_FRAMES:
                self.apply_bar(index);audit=self.retarget.fit(index,strict=False)
                self.prerequisite_rows.append(audit)
                w.write('prerequisite_samples.json',self.prerequisite_rows)
                capture=w.capture_now(w.items['barbell'].translation)
                for name,img in capture['frames'].items():
                    target=w.out/'prerequisite_frames';target.mkdir(exist_ok=True);img.save(target/('%03d_%s.png'%(index,name)))
                self.require(audit['native_pose_verified'],'Authored exercise prerequisite failed frame '+str(index))
            self.require(abs(float(w.sim.get_world_time())-before)<1e-8,
                         'A zero-time six-pose prerequisite unexpectedly advanced native world time')
            report={'status':'EXERCISE_SIX_POSE_PREREQUISITES_OBSERVED','scope':'Env initialization and six static native FK samples only',
                    'frames':self.prerequisite_rows,'native_retarget_metadata':self.retarget.native_metadata,'actual_template_frames':w.frames,'initial_bar_support':initial_support,
                    'initial_object_supports':initial_supports,'source_freeze_sha256':sha(w.out/'source_freeze.json'),
                    'native_world_before':before,'native_world_after':float(w.sim.get_world_time()),
                    'layout_sha256':sha(w.out/'layout.frozen.json'),'asset_manifest_sha256':sha(w.repo/'assets/home_exercise_v1.json'),
                    'motion_sha256':self.timeline_sha(),
                    'task_work_completed':False,'actual_transport_grasp_release_or_swept_carry':'PENDING_FULL_REFERENCE',
                    'native_ready':False,'continuous_motion_or_reference_video_validated':False}
            from .exercise_execution import source_files,digest
            report['source_sha256']={path.relative_to(w.repo).as_posix():digest(path)
                                    for path in source_files(w.repo)if path.suffix=='.py'}
            report['external_native_inputs']={key:digest(w.runtime[key])for key in ('humanoid_urdf','humanoid_motion','dataset')}
            w.write('prerequisite_report.json',report)
            return report
        finally:
            if self.retarget is not None:self.retarget.restore()
            actor.set_joint_transform(*original);actor.update();w.items['barbell'].transformation=bar
            self.retarget=None

    def timeline_sha(self):
        return sha(self.w.repo/'assets/payloads/home_exercise_v1/motions/barbell_deadlift_positions.npz')

    def begin_set(self):
        w=self.w;w.actor(1).base_rot=float(w.layout['human_lift']['yaw']);w.actor(1).base_pos=w.mn.Vector3(w.layout['human_lift']['position']);w.actor(1).update();w.stand()
        self.retarget=self.make_retarget();support=w.supported('barbell','lift_zone')
        self.require(support['verified'],'Bar support lost before actual exercise')
        self.flow.begin_deadlift(dict(actor='human',object_id='barbell',supported=True,
            work_pose_verified=True,authored_mapping_consistent=w.frames['barbell']['operational_mapping_verified']))
        self.motion_start=float(w.sim.get_world_time());self.human_job={'kind':'DeadliftSet','previous_source_index':None};self.human_state='deadlift'
        self.sample_name='deadlift_start'

    def advance_deadlift(self):
        w=self.w;elapsed=float(w.sim.get_world_time())-self.motion_start
        index=due_deadlift_source_index(elapsed,self.human_job['previous_source_index'])
        if index is None:
            self.event('authored_deadlift_pose_hold',actual_elapsed_native_seconds=elapsed,
                       previous_source_index=self.human_job['previous_source_index'])
            return
        sample=self.apply_bar(index);row=self.retarget.fit(index,strict=False)
        with (w.out/'actual_pose_measurements.jsonl').open('a') as stream:
            import json
            stream.write(json.dumps(dict(row,tick=w.tick,native_seconds=float(w.sim.get_world_time())))+'\n')
        self.require(row['native_pose_verified'],'Authored exercise sample failed frame '+str(index))
        if sample['held'] and not w.grasp(1).is_grasped:self.grasp(1,'barbell',self.human_job,bilateral=True)
        release=False
        if sample['held'] and w.grasp(1).is_grasped:
            manager=w.grasp(1);manager._keep_T=w.actor(1).ee_transform(0).inverted()@w.items['barbell'].transformation
            manager.update_object_to_grasp()
            self.event('human_authored_bilateral_attachment',same_native_id=int(manager.snap_idx)==int(w.items['barbell'].object_id),
                       rigid_grip_or_force_contact_validated=False, offset_authored_each_motion_sample=True)
        if not sample['held'] and w.grasp(1).is_grasped:
            self.require(sample['phase']=='release','Only the final source release permits native desnap')
            self.release(1,'barbell');release=True
        evidence=dict(row,actor='human',object_id='barbell',source_index=index,
            authored_mapping_consistent=w.frames['barbell']['operational_mapping_verified'],same_native_id=True)
        if release:
            support=w.supported('barbell','lift_zone');self.require(support['verified'],'Final bar release unsupported')
            evidence.update(released=True,supported=True,hand_empty=True)
        self.flow.record_deadlift_sample(index,sample['source_seconds'],sample['phase'],sample['repetition'],sample['held'],evidence)
        self.human_job['previous_source_index']=index
        self.motion_rows.append(dict(row,tick=w.tick,native_seconds=float(w.sim.get_world_time()),
            elapsed_native_seconds=elapsed,source_timing_lag_seconds=elapsed-sample['source_seconds'],native_holder=w.holder('barbell')))
        if index==504:
            self.flow.commit_deadlift(dict(actor='human',object_id='barbell',same_native_id=True,released=True,
                supported=w.supported('barbell','lift_zone')['verified'],hand_empty=not w.grasp(1).is_grasped,all_samples_verified=True))
            self.retarget.restore();self.retarget=None;self.human_job=None;w.stand()
            self.human_state='depart';self.human_route=self.route(1,w.layout['human_next']['position'])
            self.event('deadlift_complete_after_actual_release',source_duration_seconds=16.8,source_frames=505,
                       applied_motion_samples=169,actual_elapsed_native_seconds=elapsed,requested_control_dt=.1,
                       resampling='exact source frames0..504 every3; native-time scheduled with recorded pose holds')
            self.sample_name='deadlift_finished'

    def begin_work(self,kind):
        w=self.w;key=WORK_ITEM[kind]
        support=w.supported(key,'next_station');self.require(support['verified'],'Work prop lacks actual station support')
        self.flow.begin_next_work(kind,dict(actor='human',object_id=key,supported=True,reachable=True,work_pose_verified=True))
        w.stand();pose=self.make_retarget('work_'+kind if 'work_'+kind in w.floor_heights else 'next_station')
        self.human_job={'kind':kind,'key':key,'pose':pose,'start':w.tick,'work_start_native_time':float(w.sim.get_world_time()),'rows':[],'release':False,
            'phase':'reach' if kind=='TowelWipe' else 'work',
            'start_hands':w.np.asarray([w.actor(1).ee_transform(i).translation for i in (0,1)]),
            'fixed_head':pose.initial['head'].copy()}
        self.human_state='work';self.sample_name=kind+'_start'
        self.advance_work()

    def advance_work(self):
        w,np=self.w,self.w.np;job=self.human_job;kind,key=job['kind'],job['key'];pose=job['pose']
        now=float(w.sim.get_world_time())
        forward=np.array([math.cos(float(w.actor(1).base_rot)),0.,-math.sin(float(w.actor(1).base_rot))])
        side=np.cross(forward,[0.,1.,0.])
        def pose_at(hands,drop=0.,head=(0.,0.,0.)):
            audit=pose.fit_work(hands,pelvis_drop=drop,head_offset=head,strict=False)
            import json
            with (w.out/'work_pose_measurements.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(audit,tick=w.tick,work=kind,stage=job['phase']))+'\n')
            self.require(audit['native_pose_verified'],'Actual next-work pose failed '+kind+' '+job['phase'])
            return audit
        def u_since(key):
            u=min(1.,max(0.,(now-job[key])/.8))
            return u,u*u*(3.-2.*u)
        if job['phase']=='reach':
            fraction,u=u_since('work_start_native_time')
            goal=np.asarray([self.grip_world(key),job['start_hands'][1]])
            audit=pose_at((1-u)*job['start_hands']+u*goal,.30*u,tuple(forward*.12*u+[0.,-.30*u,0.]))
            job['rows'].append(dict(audit,tick=w.tick,work=kind,preparation_reach=True))
            if fraction<1.:return
            self.grasp(1,key,job)
            job.update(phase='raise',raise_started=now,raise_hands=np.asarray([w.actor(1).ee_transform(i).translation for i in (0,1)]))
            return
        if job['phase']=='raise':
            fraction,u=u_since('raise_started')
            wipe=job['fixed_head']+forward*.10+np.array([0.,-.015,0.])
            goal=np.asarray([wipe,job['start_hands'][1]])
            audit=pose_at((1-u)*job['raise_hands']+u*goal,.30*(1-u),tuple(forward*.12*(1-u)+[0.,-.30*(1-u),0.]))
            self.held_update(1,key,job);job['rows'].append(dict(audit,tick=w.tick,work=kind,raise_to_face=True))
            if fraction<1.:return
            job.update(phase='work',work_start_native_time=now)
            return
        if job['phase']=='release':
            fraction,u=u_since('release_started_native')
            audit=pose_at((1-u)*job['release_hands']+u*job['release_goal'],.30*u,tuple(forward*.12*u+[0.,-.30*u,0.]))
            self.held_update(1,key,job);job['rows'].append(dict(audit,tick=w.tick,work=kind,release_reach=True))
            if fraction<1.:return
            self.release(1,key)
            job.update(phase='recover',recover_started=now,recover_hands=np.asarray([w.actor(1).ee_transform(i).translation for i in (0,1)]))
            return
        if job['phase']=='recover':
            fraction,u=u_since('recover_started')
            audit=pose_at((1-u)*job['recover_hands']+u*job['start_hands'],.30*(1-u),tuple(forward*.12*(1-u)+[0.,-.30*(1-u),0.]))
            job['rows'].append(dict(audit,tick=w.tick,work=kind,recover_after_release=True))
            if fraction<1.:return
            return self.finish_work()
        elapsed=float(w.sim.get_world_time())-job['work_start_native_time']
        self.require(math.isfinite(elapsed) and elapsed>=0,'Invalid actual work elapsed time')
        # Distinct, explicitly authored gesture paths. Work requires all sampled
        # native endpoints/feet and measurable motion, not elapsed time alone.
        alpha=min(1.,elapsed/4.0);wave=math.sin(math.pi*alpha)**2
        forward=np.array([math.cos(float(w.actor(1).base_rot)),0.,-math.sin(float(w.actor(1).base_rot))])
        side=np.cross(forward,[0.,1.,0.])
        if kind=='BlockStretch':
            lo,hi=w.world_bounds(key)
            target=np.asarray([(lo[0]+hi[0])/2,hi[1]+.012,(lo[2]+hi[2])/2])
            start=job['start_hands']
            # Hands travel down and back over an actual supported block; four
            # phase samples distinguish it from a fixed pose/timer.
            hands=[(1-wave)*start[i]+wave*(target+side*((i*2-1)*.045)) for i in (0,1)]
            audit=pose_at(hands,.30*wave,tuple(forward*.18*wave+[0.,-.30*wave,0.]))
        else:
            head=job['fixed_head'].copy()
            target=head+forward*.10+side*(.045*math.sin(4*math.pi*alpha))
            target[1]-=.015
            rest=job['start_hands'][1]
            audit=pose_at([target,rest]);self.held_update(1,key,job)
        job['rows'].append(dict(audit,tick=w.tick,work=kind,phase_fraction=alpha,actual_work_elapsed_native_seconds=elapsed))
        if alpha<1.:return
        if kind=='TowelWipe':
            # Explicit supported same-ID release at the station using a real
            # hand path; no hidden towel or teleported receiver routing.
            dest=w.layout['destinations']['next_station']['hand_towel']
            q=w.mn.Quaternion(w.mn.Vector3(dest['rotation_xyzw'][:3]),dest['rotation_xyzw'][3])
            anchor=np.asarray(q.transform_vector(w.mn.Vector3(self.grip_local_body(key)))+w.mn.Vector3(dest['position']))
            job.update(phase='release',release_started_native=float(w.sim.get_world_time()),
                       release_hands=np.asarray([w.actor(1).ee_transform(i).translation for i in (0,1)]),
                       release_goal=np.asarray([anchor,job['start_hands'][1]]))
            return
        self.finish_work()

    def finish_work(self):
        w,np=self.w,self.w.np;job=self.human_job;kind,key=job['kind'],job['key'];pose=job['pose']
        support=w.supported(key,'next_station');self.require(support['verified'],'Used work prop lacks support after release')
        path=[np.asarray(r['actual_hands_world'][0]) for r in job['rows']]
        path_length=sum(float(np.linalg.norm(b-a)) for a,b in zip(path,path[1:]))
        self.require(len(job['rows'])>=41 and path_length>=.10 and all(r['native_pose_verified'] for r in job['rows']),
                     'Visible work path/coverage gate failed; a timer cannot commit work')
        self.flow.commit_next_work(dict(actor='human',object_id=key,work=kind,motion_path_verified=True,
            feet_verified=True,same_native_id=True,released=True,supported=True,hand_empty=not w.grasp(1).is_grasped))
        self.work_rows.extend(job['rows']);self.event('human_work_completed',work=kind,object_id=key,
            actual_hand_path_length_m=path_length,samples=len(job['rows']),support=support,kinematic_authored=True,
            biological_cleanliness_or_force_contact_validated=False)
        pose.restore();w.stand();self.human_job=None;self.human_state='next';self.sample_name=kind+'_finished'

    def advance_human(self):
        w=self.w
        if self.human_state=='approach':
            if self.move(1,self.human_route):self.begin_set();self.advance_deadlift()
        elif self.human_state=='deadlift':self.advance_deadlift()
        elif self.human_state=='depart':
            if self.move(1,self.human_route):
                w.stand()
                self.require(w.outside_lift(),'Human has not actually left the bar safety zone')
                self.flow.ack_departure(dict(actor='human',actual_locomotion=True,outside_lift_zone=True,
                    at_next_station=True,hands_empty=not w.grasp(1).is_grasped))
                self.event('human_departed_lift_zone',position=list(w.actor(1).base_pos));self.human_state='next'
        elif self.human_state=='next':
            distances={work:float(w.np.linalg.norm(w.np.asarray(w.actor(1).base_pos)-w.np.asarray(w.items[key].translation)))
                       for work,key in WORK_ITEM.items()}
            kind=self.flow.choose_private_work(distances)
            if kind is not None:
                row=w.layout.get('human_workstations',{}).get(kind,w.layout['human_next'])
                self.human_job=dict(kind='ApproachWork',selected_work=kind,target=row,route=self.route(1,row['position']))
                self.human_state='approach_work'
            elif self.start_human_supply():return
            else:self.flow.observe_wait('human',w.last_native_elapsed,'No released next-work prop currently available',
                                       {'actor':'human','native_interval_observed':True})
        elif self.human_state in ('approach_work','face_work'):self.advance_work_approach()
        elif self.human_state=='work':self.advance_work()
        elif self.human_state=='self_supply':self.advance_human_supply()

    def advance_work_approach(self):
        w=self.w;job=self.human_job
        if self.human_state=='approach_work':
            if not self.move(1,job['route']):return
            w.stand();self.human_state='face_work'
        actor=w.actor(1);yaw=float(actor.base_rot);target=job['target']
        turn=(float(target['yaw'])-yaw+math.pi)%(2*math.pi)-math.pi
        if abs(turn)>.015:
            actor.base_rot=yaw+max(-.15,min(.15,turn))
            actor.base_pos=w.mn.Vector3(target['position']);actor.update();w.stand()
            self.event('human_face_work_station',remaining_yaw=turn,actual_position=list(actor.base_pos))
            return
        kind=job['selected_work'];key=WORK_ITEM[kind];obj=self.flow.private_audit()['objects'][key]
        if obj['claim']is not None or obj['held_by']is not None or obj['zone']!='next_station':
            self.event('work_prop_changed_during_observed_approach',object_id=key)
            self.human_job=None;self.human_state='next';return
        self.begin_work(kind)

    def record(self,sample=None):
        objects=[]
        for key in ('barbell','yoga_block','hand_towel'):
            packet=self.w.object_packet(key)
            # A semantic FSM zone is the last acknowledged release, not a
            # current native support measurement (especially while carried).
            objects.append({'id':key,'position':packet['position'],'held_by':packet['held_by']})
        human_action=human_observed_action(self.human_state,self.human_job)
        robot_action='WAIT' if self.robot_job is None else self.robot_job['action']+' '+self.robot_job['key']
        target=(self.w.items['barbell'].translation if self.human_state=='deadlift' else
            current_human_camera_target(self.w.actor(1).base_pos,self.w.actor(1).ee_transform(0).translation))
        self.recorder.capture(robot_action=robot_action,human_action=human_action,current_objects=objects,
                              work_target=target,sample=sample)

    def native_terminal(self):
        rows={key:self.w.supported(key,zone) for key,zone in FINAL.items()}
        rows['yoga_mat']=self.w.supported('yoga_mat','next_station')
        memberships={}
        for key in (*FINAL,'yoga_mat'):
            pose=(self.w.layout['object_initials']['yoga_mat'] if key=='yoga_mat' else
                  self.w.layout['destinations'][FINAL[key]][key])
            actual=self.w.np.asarray(self.w.items[key].translation,dtype=float)
            expected=self.w.np.asarray(pose['position'],dtype=float)
            error=float(self.w.np.linalg.norm(actual-expected))
            memberships[key]=dict(actual_position=actual.tolist(),expected_position=expected.tolist(),
                position_error_m=error,declared_tolerance_m=.08,verified=bool(error<=.08))
        outside_now=bool(self.w.outside_lift())
        return {'workflow_terminal':self.flow.terminal(),'current_supports':rows,'both_hands_empty':self.w.hands_empty(),
                'current_destination_membership':memberships,'human_currently_outside_lift_zone':outside_now,
                'pending_jobs':self.robot_job is not None or self.human_job is not None,
                'actual_objects':{key:self.w.object_packet(key) for key in FINAL},
                'pass':self.flow.terminal() and all(r['verified'] for r in rows.values()) and self.w.hands_empty()
                        and all(r['verified'] for r in memberships.values()) and outside_now
                        and self.robot_job is None and self.human_job is None}

    def run(self):
        w=self.w;self.recorder=ExerciseRecorder(w,self.protocol);error=None
        native_start=float(w.sim.get_world_time())
        try:
            self.record('initial')
            while float(w.sim.get_world_time())-native_start<self.max_seconds:
                w.step();self.flow.advance_clock(float(w.sim.get_world_time()))
                self.advance_robot();self.advance_human()
                self.record(self.sample_name);self.sample_name=None
                if self.flow.terminal():break
            terminal=self.native_terminal();self.require(terminal['pass'],'Reference stopped without exact current terminal')
            w.write('terminal_current_state.json',terminal)
            return {'status':'SCRIPTED_EXERCISE_REFERENCE_OBSERVED_REQUIRES_INDEPENDENT_AUDIT',
                'native_current_terminal_pass':True,'native_ready':False,'model_runs':0,
                'uncut_recording_post_decode_audit':'PENDING','actual_control_ticks':w.tick,
                'native_seconds':float(w.sim.get_world_time()),'independent_physics_force_proof':False}
        except BaseException as exc:
            error=repr(exc)
            # Preserve direct native values even when a later proper-transform
            # validator refuses them. This is private audit data, never input.
            try:
                raw=dict(tick=w.tick,native_time=float(w.sim.get_world_time()),
                    objects={key:dict(native_id=int(obj.object_id),raw_body=w.matrix_rows(obj.transformation))for key,obj in w.items.items()},
                    actors={str(uid):dict(raw_root=w.matrix_rows(w.actor(uid).sim_obj.transformation),
                        raw_base=w.matrix_rows(w.actor(uid).base_transformation),
                        raw_joint_positions=[float(v)for v in w.actor(uid).sim_obj.joint_positions])for uid in (0,1)},
                    grasp_slots=[dict(uid=uid,slot=slot,snap_idx=manager.snap_idx,is_grasped=bool(manager.is_grasped),
                        raw_ee=w.matrix_rows(w.actor(uid).ee_transform(manager.ee_index)))for uid,slot,manager in w.manager_contract.slots(w.sim)])
                w.write('failure_native_raw_state.json',raw)
            except Exception as capture_error:w.write('failure_raw_state_capture_error.json',dict(error=repr(capture_error)))
            if self.recorder is not None and self.recorder.previous_tick != w.tick:
                try: self.record('failure_actual_state')
                except Exception as capture_error: w.write('failure_capture_error.json', {'error':repr(capture_error)})
            raise
        finally:
            if self.recorder is not None:self.recorder.close()
            w.write('exercise_motion_samples.json',self.motion_rows);w.write('next_work_motion_samples.json',self.work_rows)
            w.write('barbell_sampled_sweep.json',self.transport_rows);w.write('native_routes.json',self.route_rows)
            w.write('actual_events.json',w.events);w.write('private_workflow_audit.json',self.flow.private_audit())
            w.write('native_clock_samples.json',w.native_clock_samples)
            if error is not None:w.write('failure.json',{'error':error,'consumed_seed_preserved':True,'no_retry':True})

    def qwen_action(self):
        """Only same-tick public three images, static prompt and own feedback."""
        from .exercise_recording import export_input
        views=self.w.capture_now(self.w.actor(1).ee_transform(0).translation)
        current=dict(tick=self.w.tick,native_time_seconds=float(self.w.sim.get_world_time()),
            robot_action='WAIT',human_action='DeadliftSet' if self.human_state=='deadlift' else 'CURRENT_OBSERVED',
            current_objects=[dict(id=k,position=list(o.translation),held_by=self.w.holder(k)) for k,o in self.w.items.items() if k!='yoga_mat'],captions=[])
        root=self.w.out/'qwen_inputs';root.mkdir(exist_ok=True)
        sample=root/('%04d_tick%06d'%(len(list(root.iterdir())),self.w.tick))
        meta=export_input(sample,views,current,self.protocol,font_path=self.w.font)
        meta['model_images']=meta['selected_images'];write_json(sample/'metadata.json',meta)
        protocol=dict(self.protocol,complete_static_grammar=['SUPPLY_ITEM yoga_block','SUPPLY_ITEM hand_towel','RETURN_ITEM barbell','RETURN_ITEM yoga_block','RETURN_ITEM hand_towel','WAIT'])
        answer=self.qwen_client.choose(sample,self.feedback[-8:],protocol)
        self.event('actual_qwen_output',raw_text=answer.get('raw_text'),action=answer.get('action'),valid=answer.get('valid'),
                   raw_response_path=answer.get('raw_response_path'),request_index=answer.get('request_index'))
        if not answer.get('valid') or answer.get('action') is None:
            self.feedback.append(dict(action=answer.get('raw_text'),success=False,reason=answer.get('parse_error')))
            return 'WAIT',None
        return parse_action(answer['action'])
