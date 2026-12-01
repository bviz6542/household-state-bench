"""Bounded task-owned kinematic reach/attachment, never generic or dynamic IK.

The installed Pro API is pinned separately: Manipulator generic IK explicitly
raises NotImplementedError. This module measures native FK via arm_joint_pos,
arm_joint_limits and ee_transform, and uses actual human reach/FK primitives.
No native imports, environment, model or source/path search at import time.
"""
import math

GRASP_LIMIT_M=.08
RELEASE_LIMIT_M=.08
MAX_EE_STEP_M=.08
MAX_OBJECT_STEP_M=.20
FK_FIT_M=.008


def distance_gate(actual,target,limit):
    if len(actual)!=3 or len(target)!=3 or not 0<limit<=.08:
        raise ValueError('Declared three-coordinate distance gate required')
    if any(isinstance(v,bool)for v in list(actual)+list(target))or not all(math.isfinite(float(v))for v in list(actual)+list(target)):
        raise ValueError('Nonfinite native point')
    distance=math.sqrt(sum((float(a)-float(b))**2 for a,b in zip(actual,target)))
    if distance>limit:raise RuntimeError('Actual EE/held-object distance exceeds declared gate')
    return distance


def nlerp_quaternion(a,b,alpha):
    if len(a)!=4 or len(b)!=4 or not 0<=alpha<=1:raise ValueError('Bounded xyzw interpolation required')
    if sum(x*y for x,y in zip(a,b))<0:b=[-v for v in b]
    q=[(1-alpha)*x+alpha*y for x,y in zip(a,b)];norm=math.sqrt(sum(v*v for v in q))
    if norm<1e-9 or not math.isfinite(norm):raise ValueError('Degenerate native quaternion')
    return [v/norm for v in q]


def grip_world(w,key):
    return w.np.asarray(w.items[key].transformation.transform_point(w.mn.Vector3(w.grip_anchors[key])),dtype=float)


def bounded_FK_jacobian(apply,joints,lower,upper,epsilon=.006):
    """Measure both feasible directions; an upper bound is not a zero column.

    This is one derivative at the same pose, not another IK initialization,
    target, base position or random search. Fixed joints remain zero columns.
    """
    import numpy as np
    columns=[]
    for j in range(len(joints)):
        plus=joints.copy();minus=joints.copy()
        plus[j]=np.clip(plus[j]+epsilon,lower[j],upper[j])
        minus[j]=np.clip(minus[j]-epsilon,lower[j],upper[j])
        width=float(plus[j]-minus[j])
        columns.append((apply(plus)-apply(minus))/width if width>1e-9 else np.zeros(3))
    return np.stack(columns,axis=1)


def constrained_FK_update(jac,error,joints,lower,upper):
    """Re-solve on free columns when a bound forbids an outward update."""
    import numpy as np
    free=np.ones(len(joints),dtype=bool);update=np.zeros(len(joints))
    for _ in range(len(joints)+1):
        update[:]=0
        if not free.any():return update
        J=jac[:,free];update[free]=J.T@np.linalg.solve(J@J.T+np.eye(3)*.025**2,error)
        if not np.isfinite(update).all():raise RuntimeError('Nonfinite constrained FK update')
        blocked=free&(((joints<=lower+1e-7)&(update<0))|((joints>=upper-1e-7)&(update>0)))
        if not blocked.any():return update
        free[blocked]=False
    raise RuntimeError('Constrained FK active set did not terminate')


def robot_plan(w,target):
    np=w.np;a=w.actor(0);original=np.asarray(a.arm_joint_pos,dtype=float).copy()
    target=np.asarray(target,dtype=float)
    if target.shape!=(3,)or not np.isfinite(target).all()or not np.isfinite(original).all():raise ValueError('Finite actual FK inputs required')
    lower,upper=[np.asarray(x,dtype=float)for x in a.arm_joint_limits]
    if not(1<=len(original)<=10)or lower.shape!=original.shape or upper.shape!=original.shape:
        raise RuntimeError('Unexpected actual native scalar arm topology')
    if np.isnan(lower).any()or np.isnan(upper).any()or np.any(lower>upper):raise RuntimeError('Invalid native joint limits')
    if getattr(a,'_fix_joint_values',None)is not None:raise RuntimeError('Another fixed-arm controller is active')
    def apply(values):a.arm_joint_pos=values.tolist();a.update();return np.asarray(a.ee_transform(0).translation,dtype=float)
    sdk=np.asarray(a.params.arm_init_params,dtype=float)
    canonical=np.asarray([(lo+hi)/2 if math.isfinite(lo)and math.isfinite(hi)else initial
                          for lo,hi,initial in zip(lower,upper,sdk)],dtype=float)
    if canonical.shape!=original.shape or not np.isfinite(canonical).all()or np.any(canonical<lower)or np.any(canonical>upper):
        raise RuntimeError('Single joint-midrange initialization must fit actual native joint limits')
    joints=canonical.copy();history=[];final=None;endpoint=None
    try:
        for _ in range(70):
            actual=apply(joints);error=np.asarray(target)-actual;history.append(float(np.linalg.norm(error)))
            if history[-1]<=FK_FIT_M:break
            jac=bounded_FK_jacobian(apply,joints,lower,upper)
            update=constrained_FK_update(jac,error,joints,lower,upper)
            norm=float(np.linalg.norm(update))
            if norm>.18:update*=.18/norm
            improved=False
            for fraction in (1.,.5,.25,.1):
                trial=np.clip(joints+update*fraction,lower,upper)
                if np.linalg.norm(np.asarray(target)-apply(trial))<history[-1]-1e-7:
                    joints=trial;improved=True;break
            if not improved:break
        endpoint=apply(joints);final=float(np.linalg.norm(np.asarray(target)-endpoint))
        if not math.isfinite(final)or final>FK_FIT_M:raise RuntimeError('Native robot FK cannot reach fixed anchor; no base/anchor search')
        return dict(kind='robot',start=original,end=joints.copy(),history=history,endpoint_error_m=final)
    finally:
        apply(original)
        w.event('native_robot_FK_plan_diagnostic',target=list(target),errors_m=history,
                final_error_m=final,scene_clock_advanced=False,planning_only=True,
                original_joint_positions=original.tolist(),final_planned_joint_positions=joints.tolist(),
                canonical_joint_positions=canonical.tolist(),solver_initialization_source='One actual joint-limit midpoint vector; SDK default only for unbounded joints, no multistart',
                final_planned_ee_world=None if endpoint is None else endpoint.tolist(),
                lower_joint_limits=lower.tolist(),upper_joint_limits=upper.tolist(),
                derivative='Bound-aware finite differences and constrained free-column DLS; same fixed base and target')


def robot_reach_path(w,plan):
    """Validate one scalar-joint segment while paused; never choose a new pose.

    A fixed 192-subdivision FK measurement sizes the executed segment once.
    A second measurement checks that exact segment, including its reverse.
    Both measurements restore the actual incoming pose and advance no clock.
    """
    np=w.np;a=w.actor(0);original=np.asarray(a.arm_joint_pos,dtype=float).copy()
    start,end=plan['start'],plan['end'];delta=end-start;M=192
    def sample(n):
        points=[]
        for i in range(n+1):
            a.arm_joint_pos=(start+delta*(i/n)).tolist();a.update()
            points.append(np.asarray(a.ee_transform(0).translation,dtype=float).copy())
        return np.asarray(points)
    try:
        dense=sample(M);max_dense=float(np.linalg.norm(np.diff(dense,axis=0),axis=1).max())
        steps=max(8,int(math.ceil(float(np.linalg.norm(dense[-1]-dense[0]))/.025)),
                  int(math.ceil(2*M*max_dense/MAX_EE_STEP_M)),int(math.ceil(float(np.max(np.abs(delta)))/.12)))
        if steps>192:raise RuntimeError('Single robot reach segment exceeds declared192 interval cap')
        points=sample(steps);max_step=float(np.linalg.norm(np.diff(points,axis=0),axis=1).max())
        if not np.isfinite(points).all()or max_step>MAX_EE_STEP_M or float(np.max(np.abs(delta)))/steps>.120001:
            raise RuntimeError('Single robot reach segment fails paused actual-FK interval bounds')
        plan.update(steps=steps,planned_ee_path=points.tolist(),planned_max_ee_step_m=max_step,
                    path_rule='Single linear scalar-joint segment; fixed192 FK sizing, one validation, no path alternatives')
        return steps
    finally:
        a.arm_joint_pos=original.tolist();a.update()


def human_plan(w,target):
    from .native_family_pose import refine_standing_reach
    np=w.np;a=w.actor(1)
    target=np.asarray(target,dtype=float)
    if target.shape!=(3,)or not np.isfinite(target).all():raise ValueError('Finite human reach target required')
    start=(list(a.sim_obj.joint_positions),w.mn.Matrix4(a.offset_transform),w.mn.Matrix4(a.base_transformation))
    base_before=np.asarray(a.base_pos,dtype=float).copy();inner=None;final=None
    try:
        # Fit current actual arm/spine joints with the root fixed. Unlike work
        # pose authoring this does not invoke a mocap helper that might change
        # the root/offset before a grasp. The actor already faces the target.
        inner=refine_standing_reach(w.env,target,human_uid=1,hand=0,tolerance=FK_FIT_M,strict=True)
        final=float(np.linalg.norm(np.asarray(a.ee_transform(0).translation)-target))
        if np.linalg.norm(np.asarray(a.base_pos)-base_before)>.02:raise RuntimeError('Human reach moved the declared base')
        end=(list(a.sim_obj.joint_positions),w.mn.Matrix4(a.offset_transform),w.mn.Matrix4(a.base_transformation))
        groups=[]
        for link in a.sim_obj.get_link_ids():
            if int(a.sim_obj.get_link_num_joint_pos(link))==4:groups.append(int(a.sim_obj.get_link_joint_pos_offset(link)))
        return dict(kind='human',start=start,end=end,quaternion_offsets=groups,endpoint_error_m=final,
                    history=inner.audit()['fitting'])
    finally:
        if inner:inner.restore()
        a.set_joint_transform(*start);a.update()
        w.event('native_human_FK_plan_diagnostic',target=list(target),final_error_m=final,
                scene_clock_advanced=False,planning_only=True)


def plan_reach(w,uid,target,*,item=None,phase='reach'):
    start_clock=float(w.sim.get_world_time());before={k:w.mn.Matrix4(o.transformation)for k,o in w.items.items()}
    plan=robot_plan(w,target)if uid==0 else human_plan(w,target)
    if uid==0:robot_reach_path(w,plan)
    if abs(float(w.sim.get_world_time())-start_clock)>1e-8:raise RuntimeError('FK planning advanced native clock')
    if any(w.np.max(w.np.abs(w.np.asarray(o.transformation)-w.np.asarray(before[k])))>1e-6 for k,o in w.items.items()):
        raise RuntimeError('FK planning moved an object; never correct an outcome silently')
    distance=float(w.np.linalg.norm(w.np.asarray(w.actor(uid).ee_transform(0).translation)-target))
    plan.update(target=w.np.asarray(target),steps=plan.get('steps',max(8,min(48,int(math.ceil(distance/.025))))),index=0,
                previous_ee=w.np.asarray(w.actor(uid).ee_transform(0).translation).copy(),item=item,phase=phase)
    w.event('native_reach_planned',actor='human'if uid else 'robot',item=item,phase=phase,target=list(target),
            endpoint_error_m=plan['endpoint_error_m'],interpolation_steps=plan['steps'],source='bounded actual native FK')
    return plan


def blend_matrix(w,a,b,alpha):
    qa=w.mn.Quaternion.from_matrix(a.rotation());qb=w.mn.Quaternion.from_matrix(b.rotation())
    q=nlerp_quaternion(list(qa.vector)+[qa.scalar],list(qb.vector)+[qb.scalar],alpha)
    rotation=w.mn.Quaternion(w.mn.Vector3(q[:3]),float(q[3]))
    return w.mn.Matrix4.from_(rotation.to_matrix(),a.translation*(1-alpha)+b.translation*alpha)


def apply_reach(w,uid,plan,reverse=False):
    plan['index']+=1;alpha=min(1.,plan['index']/plan['steps']);fraction=1-alpha if reverse else alpha
    a=w.actor(uid)
    if uid==0:
        a.arm_joint_pos=((1-fraction)*plan['start']+fraction*plan['end']).tolist();a.update()
    else:
        first,last=plan['start'],plan['end']
        values=[(1-fraction)*x+fraction*y for x,y in zip(first[0],last[0])]
        for offset in plan['quaternion_offsets']:
            values[offset:offset+4]=nlerp_quaternion(first[0][offset:offset+4],last[0][offset:offset+4],fraction)
        a.set_joint_transform(values,blend_matrix(w,first[1],last[1],fraction),blend_matrix(w,first[2],last[2],fraction));a.update()
    actual=w.np.asarray(a.ee_transform(0).translation,dtype=float)
    delta=float(w.np.linalg.norm(actual-plan['previous_ee']))
    w.event('native_reach_sample',actor='human'if uid else 'robot',actual_ee=actual.tolist(),
            item=plan['item'],phase=plan['phase'],target=plan['target'].tolist(),delta_m=delta,reverse=reverse,alpha=alpha)
    if not math.isfinite(delta)or delta>MAX_EE_STEP_M:raise RuntimeError('Native EE interpolation step too large')
    plan['previous_ee']=actual.copy()
    return alpha>=1.


def held_update(w,uid,key,job):
    gm=w.grasp(uid);obj=w.items[key]
    if not gm.is_grasped or int(gm.snap_idx)!=int(obj.object_id):raise RuntimeError('Lost same-ID held object')
    if uid==1 and job.get('carry_arm'):
        joints=list(w.actor(1).sim_obj.joint_positions)
        for index,value in job['carry_arm'].items():joints[index]=value
        w.actor(1).set_joint_transform(joints,w.actor(1).offset_transform,w.actor(1).base_transformation);w.actor(1).update()
    delta=w.mn.Quaternion.rotation(w.mn.Rad(float(w.actor(uid).base_rot)-job['grasp_yaw']),w.mn.Vector3.y_axis())
    rotation=delta*job['grasp_rotation'];residual=delta.transform_vector(w.mn.Vector3(job['grip_residual']))
    previous=w.np.asarray(obj.translation).copy()
    obj.rotation=rotation;obj.translation=w.actor(uid).ee_transform(0).translation+residual-rotation.transform_vector(w.mn.Vector3(w.grip_anchors[key]))
    moved=float(w.np.linalg.norm(w.np.asarray(obj.translation)-previous))
    distance=float(w.np.linalg.norm(w.np.asarray(w.actor(uid).ee_transform(0).translation)-grip_world(w,key)))
    w.event('held_same_ID_sample',actor='human'if uid else 'robot',item=key,native_id=int(obj.object_id),
            translation_delta_m=moved,hand_grip_distance_m=distance,position=list(obj.translation),
            rotation_xyzw=list(obj.rotation.vector)+[obj.rotation.scalar])
    if moved>MAX_OBJECT_STEP_M:raise RuntimeError('Retained object moved beyond bounded kinematic interval')
    distance_gate(w.np.asarray(w.actor(uid).ee_transform(0).translation),grip_world(w,key),GRASP_LIMIT_M)


def grasp(w,uid,key,job):
    from .workspace_pose import _arm_slices
    obj=w.items[key];gm=w.grasp(uid);actor='human'if uid else 'robot'
    if gm.is_grasped or w.holder(key)is not None:raise RuntimeError('Native ownership conflict')
    error=distance_gate(w.np.asarray(w.actor(uid).ee_transform(0).translation),grip_world(w,key),GRASP_LIMIT_M)
    original=w.mn.Matrix4(obj.transformation);point=grip_world(w,key).copy()
    gm.snap_to_obj(obj.object_id,force=True);after_force=w.mn.Matrix4(obj.transformation)
    # Calibrating the kinematic attachment retains the measured pre-grasp pose.
    # Record the native force API's intermediate displacement explicitly.
    obj.transformation=original
    if not gm.is_grasped or int(gm.snap_idx)!=int(obj.object_id):raise RuntimeError('Native grasp failed')
    job.update(grasp_yaw=float(w.actor(uid).base_rot),grasp_rotation=w.mn.Quaternion(obj.rotation.vector,obj.rotation.scalar),
               grip_residual=(point-w.np.asarray(w.actor(uid).ee_transform(0).translation)).tolist())
    if uid==1:
        indices,_=_arm_slices(w.actor(1),w.runtime['humanoid_urdf'])
        joints=list(w.actor(1).sim_obj.joint_positions);job['carry_arm']={i:joints[i]for i in indices[0]}
    w.flow.ack_grasp(actor,key,int(obj.object_id),True)
    w.event('grasp_ACK',actor=actor,item=key,native_id=int(obj.object_id),success=True,hand_grip_distance_m=error,
        force_snap_intermediate_delta_m=float(w.np.linalg.norm(w.np.asarray(after_force.translation)-w.np.asarray(original.translation))),
        net_object_pose_change_m=0.,physical_contact_force_validated=False)


def release_target(w,uid,key,job):
    delta=w.mn.Quaternion.rotation(w.mn.Rad(float(w.actor(uid).base_rot)-job['grasp_yaw']),w.mn.Vector3.y_axis())
    q=delta*job['grasp_rotation'];residual=delta.transform_vector(w.mn.Vector3(job['grip_residual']))
    return w.np.asarray(w.mn.Vector3(w.destination_root(key))+q.transform_vector(w.mn.Vector3(w.grip_anchors[key]))-residual,dtype=float)


def support_rays(w,key):
    """Nine fixed current down-rays; no object/height/support search or edits."""
    obj=w.items[key];box=obj.aabb
    points=[w.np.asarray(obj.transformation.transform_point(w.mn.Vector3(x,y,z)))
            for x in(box.min[0],box.max[0])for y in(box.min[1],box.max[1])for z in(box.min[2],box.max[2])]
    lo,hi=w.np.min(points,axis=0),w.np.max(points,axis=0);expected=int(w.desks['new_desk'].object_id);rows=[]
    for fx in(.1,.5,.9):
        for fz in(.1,.5,.9):
            origin=[float(lo[0]+fx*(hi[0]-lo[0])),float(lo[1]+.02),float(lo[2]+fz*(hi[2]-lo[2]))]
            hits=w.sim.cast_ray(w.hs.geo.Ray(w.mn.Vector3(origin),w.mn.Vector3(0,-1,0))).hits
            hits=[h for h in hits if int(h.object_id)!=int(obj.object_id)and float(h.ray_distance)<=.20]
            hit=hits[0]if hits else None;gap=float(lo[1]-hit.point[1])if hit else None
            ok=bool(hit and int(hit.object_id)==expected and -.01<=gap<=.03)
            rows.append(dict(origin=origin,expected_support_id=expected,actual_hit_id=int(hit.object_id)if hit else None,
                             object_bottom_minus_support_y_m=gap,verified=ok))
    return dict(rays=rows,all_nine_verified=all(r['verified']for r in rows),
                force_contact_or_stability_validated=False)


def release(w,uid,key,job):
    obj=w.items[key];gm=w.grasp(uid);actor='human'if uid else 'robot'
    if not gm.is_grasped or int(gm.snap_idx)!=int(obj.object_id):raise RuntimeError('Wrong native release authority')
    grip_error=distance_gate(w.np.asarray(w.actor(uid).ee_transform(0).translation),grip_world(w,key),GRASP_LIMIT_M)
    root_error=distance_gate(w.np.asarray(obj.translation),w.destination_root(key),RELEASE_LIMIT_M)
    before=w.mn.Matrix4(obj.transformation);gm.desnap(force=True)
    if gm.is_grasped or w.holder(key)is not None:raise RuntimeError('Actual native release failed')
    desnap_delta=float(w.np.linalg.norm(w.np.asarray(obj.translation)-w.np.asarray(before.translation)))
    if desnap_delta>.005:raise RuntimeError('Native desnap moved object beyond bounded release')
    # No object pose setter or snap correction is performed after release.
    support=support_rays(w,key)
    w.event('released_support_diagnostic',actor=actor,item=key,native_id=int(obj.object_id),support=support,
            authored_pose_correction_m=0.,root_anchor_error_m=root_error)
    if not support['all_nine_verified']:raise RuntimeError('Released object lacks fixed current nine-ray support')
    w.last_placed[key]=w.np.asarray(obj.translation,dtype=float).copy()
    obs=w.observation();w.flow.ack_release(actor,key,int(obj.object_id),obs)
    w.event('release_ACK',actor=actor,item=key,native_id=int(obj.object_id),success=True,support=obs['supports'][key],
            position=list(obj.translation),rotation_xyzw=list(obj.rotation.vector)+[obj.rotation.scalar],
            hand_grip_distance_m=grip_error,root_anchor_error_m=root_error,desnap_delta_m=desnap_delta,
            authored_pose_correction_m=0.,grasp_manager_empty=True,
            placement_method='Bounded kinematic reach then actual desnap, no dynamic Place or postrelease pose correction')
