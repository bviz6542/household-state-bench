"""R9 held human table placement: face, bend/lower, release, retract.

One native reach-mocap seed and one fixed-objective FK fit. No force/contact,
foot-plant or collision-free path claim; actual native IDs/support gate release.
"""
from copy import deepcopy
import math

from .family_livingroom_motion import interpolate_rigid_transform,slerp_xyzw,smoothstep01,_rigid_matrix,_matrix_quaternion,_quaternion_matrix
from .family_livingroom_config import FACE_SECONDS,HUMAN_PUTDOWN_RETRACT_SECONDS,TRANSPORT_PUTDOWN_SECONDS

PROFILE='R17_DECLARED_HALF_STEP_SINGLE_HELD_6D_AND_HEADING_FK_TABLE_PUTDOWN'
WALK_PROFILE='R12_ABSOLUTE_AUTHORED_HUMAN_WALK_CONTROLS_NOT_MEASUREMENT_NORMALIZATION'
BODY_LEAN_SPEC=dict(root_xz_max_m=.45,root_y_min_m=-.15,root_y_max_m=.05,root_tilt_max_degrees=50.,
    foot_xz_step_max_m=.50,planned_chain_margin_m=.015,native_readback_tolerance=1e-5)
HEADING_SCALE_RADIANS=.2
PLANNING_HEADING_COSINE=.95


def declared_body_reach(model,candidate,target_hand):
    p,e=[tuple(float(v) for v in values) for values in (candidate,target_hand)]
    if any(len(v)!=3 or not all(math.isfinite(x) for x in v) for v in (p,e)):raise ValueError('Finite native stand and hand target required')
    root_y=p[1]-model['base_offset_y'];low=root_y+BODY_LEAN_SPEC['root_y_min_m'];high=root_y+BODY_LEAN_SPEC['root_y_max_m']
    horizontal=max(math.hypot(e[0]-p[0],e[2]-p[2])-BODY_LEAN_SPEC['root_xz_max_m'],0.)
    vertical=max(low-e[1],e[1]-high,0.);distance=math.hypot(horizontal,vertical)
    radius=model['chain_radius_m']+math.sqrt(sum(float(x)**2 for x in model['spine1_origin']))
    return dict(accepted=distance<=radius,candidate=list(p),target_hand=list(e),optimistic_required_m=distance,chain_radius_m=model['chain_radius_m'],
        declared_root_to_EE_radius_m=radius,body_motion_spec=dict(BODY_LEAN_SPEC),rule='Necessary distance to declared root-translation cylinder plus full spine1-offset sphere; not a pose guarantee',planning_margin_m=0.)


def minimal_forward_shift(np,pivot,target,direction,radius):
    p,e,d=[np.asarray(x,dtype=float) for x in (pivot,target,direction)]
    if any(x.shape!=(3,) or not np.isfinite(x).all() for x in (p,e,d)) or not math.isfinite(radius) or radius<=0 or abs(float(d[1]))>1e-8 or np.linalg.norm(d)<1e-8:raise ValueError('Finite planar authored shift inputs required')
    d=d/np.linalg.norm(d);v=e-p;c=float(np.dot(v,v)-radius*radius)
    if c<=0:return 0.
    along=float(np.dot(v,d));discriminant=along*along-c
    if discriminant<0 or along+math.sqrt(discriminant)<0:raise RuntimeError('Single forward shift cannot reach declared chain sphere')
    return max(0.,along-math.sqrt(discriminant))


def body_root_metrics(np,root,reference,tolerance=0.):
    a=np.asarray(_rigid_matrix(np.asarray(root).tolist(),'body root'));b=np.asarray(_rigid_matrix(np.asarray(reference).tolist(),'faced root'))
    delta=a[:3,3]-b[:3,3];xz=float(np.linalg.norm(delta[[0,2]]));tilt=math.acos(max(-1.,min(1.,float(a[1,1])/float(np.linalg.norm(a[:3,1])))))
    ok=xz<=BODY_LEAN_SPEC['root_xz_max_m']+tolerance and BODY_LEAN_SPEC['root_y_min_m']-tolerance<=delta[1]<=BODY_LEAN_SPEC['root_y_max_m']+tolerance and tilt<=math.radians(BODY_LEAN_SPEC['root_tilt_max_degrees'])+tolerance
    return dict(accepted=bool(ok),root_delta_world=delta.tolist(),root_xz_displacement_m=xz,root_tilt_radians=tilt,body_motion_spec=dict(BODY_LEAN_SPEC),measurement_tolerance=tolerance)


def plan_full_body_lean(np,faced_root,sdk_root,yaw_delta,forward,target_EE,wrist_to_EE,model):
    original=np.asarray(_rigid_matrix(np.asarray(faced_root).tolist(),'faced root'));planned=np.asarray(_rigid_matrix(np.asarray(sdk_root).tolist(),'one SDK body root'))
    target_EE=np.asarray(_rigid_matrix(np.asarray(target_EE).tolist(),'fixed target EE'));wrist_to_EE=np.asarray(_rigid_matrix(np.asarray(wrist_to_EE).tolist(),'actual wrist-to-EE'))
    c,s=math.cos(yaw_delta),math.sin(yaw_delta);turn=np.asarray([[c,0,s],[0,1,0],[-s,0,c]])
    planned[:3,:3]=turn@planned[:3,:3] # Keep the SDK translation/pitch/roll; only world yaw is corrected once.
    target_wrist=target_EE@np.linalg.inv(wrist_to_EE);pivot=(planned@np.r_[model['spine1_origin'],1.])[:3]
    wrist_radius=model['wrist_chain_radius_m']-BODY_LEAN_SPEC['planned_chain_margin_m'];distance=minimal_forward_shift(np,pivot,target_wrist[:3,3],forward,wrist_radius)
    direction=np.asarray(forward,dtype=float).copy();direction/=np.linalg.norm(direction);planned[:3,3]+=distance*direction
    pivot=(planned@np.r_[model['spine1_origin'],1.])[:3];metrics=body_root_metrics(np,planned,original)
    ee_distance=float(np.linalg.norm(target_EE[:3,3]-pivot));wrist_distance=float(np.linalg.norm(target_wrist[:3,3]-pivot))
    reach=ee_distance<=model['chain_radius_m']-BODY_LEAN_SPEC['planned_chain_margin_m']+1e-10 and wrist_distance<=wrist_radius+1e-10
    audit=dict(one_yaw_correction_radians=yaw_delta,one_forward_shift_m=distance,target_EE=target_EE.tolist(),actual_wrist_to_EE=wrist_to_EE.tolist(),target_wrist=target_wrist.tolist(),
        planned_spine1_pivot=pivot.tolist(),planned_EE_distance_m=ee_distance,planned_wrist_distance_m=wrist_distance,nominal_EE_radius_m=model['chain_radius_m'],nominal_wrist_radius_m=model['wrist_chain_radius_m'],
        planned_reach_verified=reach,root_metrics=metrics,planned_root=planned.tolist(),candidate_or_seed_retries=0,physical_footplant_or_force_validated=False,accepted=metrics['accepted'] and reach)
    return planned,audit


def foot_centers(feet):
    result={}
    for side in ('left','right'):
        rows=[r for r in feet if side in r['link']]
        low=[min(float(r['min_world'][i]) for r in rows) for i in range(3)];high=[max(float(r['max_world'][i]) for r in rows) for i in range(3)]
        if not all(math.isfinite(x) for x in low+high):raise ValueError('Finite actual foot proxy centers required')
        result[side]=[(a+b)/2 for a,b in zip(low,high)]
    return result


def rotation_log(np,rotation):
    """Principal SO(3) logarithm, finite at identity and at pi, no pose repair."""
    matrix=np.eye(4);r=np.asarray(rotation,dtype=float)
    if r.shape!=(3,3):raise ValueError('Finite proper3x3 rotation required')
    matrix[:3,:3]=r;rows=_rigid_matrix(matrix.tolist(),'rotation log input');q=np.asarray(_matrix_quaternion(rows),dtype=float)
    if q[3]<0:q=-q
    if abs(float(q[3]))<=1e-12 and q[int(np.argmax(np.abs(q[:3])))]<0:q=-q
    size=float(np.linalg.norm(q[:3]))
    if size<1e-12:return 2.*q[:3]
    return q[:3]*(2.*math.atan2(size,max(0.,float(q[3])))/size)


def held_rigid_error(np,actual,target):
    """Fixed acceptance units:8mm translation and2degree rotation, not a lever."""
    a=np.asarray(_rigid_matrix(np.asarray(actual,dtype=float).tolist(),'actual held transform'));b=np.asarray(_rigid_matrix(np.asarray(target,dtype=float).tolist(),'held target'))
    translation=b[:3,3]-a[:3,3];angle=rotation_log(np,b[:3,:3]@a[:3,:3].T)
    residual=np.r_[translation/.008,angle/math.radians(2.)]
    markers=np.asarray([[0.,0.,0.],[.08,0.,0.],[0.,.08,0.]])
    point_error=((b[:3,:3]@markers.T).T+b[:3,3])-((a[:3,:3]@markers.T).T+a[:3,3])
    marker=float(np.max(np.linalg.norm(point_error,axis=1)));trace_angle=math.acos(max(-1.,min(1.,(float(np.trace(a[:3,:3].T@b[:3,:3]))-1.)/2.)))
    return residual,dict(translation_error_m=float(np.linalg.norm(translation)),rotation_error_radians=float(np.linalg.norm(angle)),
        marker_error_m=marker,independent_trace_angle_radians=trace_angle,scaled_error=float(np.linalg.norm(residual)),
        held_endpoint_verified=marker<=.008 and trace_angle<=math.radians(2.))


def signed_heading_measurement(np,forward,toward):
    a,b=[np.asarray(v,dtype=float).copy() for v in (forward,toward)]
    if any(v.shape!=(3,) or not np.isfinite(v).all() for v in (a,b)):raise ValueError('Finite signed current and target heading required')
    a[1]=b[1]=0.;na,nb=float(np.linalg.norm(a)),float(np.linalg.norm(b))
    if min(na,nb)<1e-8:raise ValueError('Degenerate signed current or target heading')
    a/=na;b/=nb
    return dict(angle=math.atan2(float(a[0]*b[2]-a[2]*b[0]),float(np.dot(a,b))),cosine=float(np.dot(a,b)),forward=a.tolist(),toward=b.tolist())


def solve_held_rigid_fk(pose,groups,measure,target,*,iterations=80,heading_measure=None):
    """One bounded spatial6D DLS fit; fixed seed/root/groups and no alternatives.

    Rotation Jacobian uses small candidate-to-current SO(3) displacement, so a
    target near pi cannot flip its finite-difference branch. Existing damping,
    finite-difference epsilon, joint step cap and line fractions are retained.
    """
    from .native_family_pose import _q_increment
    w,np=pose.w,pose.w.np;target=np.asarray(target,dtype=float);_rigid_matrix(target.tolist(),'held target')
    if type(iterations) is not int or not 0<iterations<=80:raise ValueError('Fixed maximum80 rigid FK iterations required')
    joints=np.asarray(pose.joints,dtype=float).copy();history=[];reason='ITERATION_BUDGET';epsilon,damping=.008,.035;invalid_candidates=0
    dimension=7 if heading_measure is not None else 6
    def measured():
        actual=np.asarray(measure(),dtype=float);error,metrics=held_rigid_error(np,actual,target)
        if heading_measure is not None:
            heading=heading_measure()
            if not all(math.isfinite(float(heading[k])) for k in ('angle','cosine')):raise ValueError('Nonfinite current heading')
            error=np.r_[error,-heading['angle']/HEADING_SCALE_RADIANS];metrics.update(heading=heading,planning_heading_verified=heading['cosine']>=PLANNING_HEADING_COSINE)
        metrics['scaled_error']=float(np.linalg.norm(error))
        return actual,error,metrics
    if joints.ndim!=1 or not joints.size or joints.size%4 or not np.isfinite(joints).all() or np.any(np.abs(np.linalg.norm(joints.reshape(-1,4),axis=1)-1.)>1e-5):raise ValueError('Finite actual spherical native FK joint state required')
    starts=[g['start'] for g in groups]
    if not starts or len(set(starts))!=len(starts) or any(type(s) is not int or s<0 or s%4 or s+4>len(joints) for s in starts) or any(g['count']!=4 for g in groups):raise ValueError('Declared unique actual spherical FK groups required')
    variables=[(start,axis) for start in starts for axis in range(3)]
    for index in range(iterations):
        pose.joints=joints.tolist();pose.apply();actual,error,metrics=measured()
        history.append(metrics);w.append_evidence('held_rigid_fk_iterations.jsonl',dict(iteration=index,tick=w.tick,native_time_seconds=float(w.sim.get_world_time()),
            method='SPATIAL_%dD_DLS_ACCEPTANCE_UNITS'%dimension,translation_scale_m=.008,rotation_scale_radians=math.radians(2.),heading_scale_radians=HEADING_SCALE_RADIANS if heading_measure is not None else None,metrics=metrics,
            current_held_EE_attachment_transform=actual.tolist(),target_transform=target.tolist(),root_or_target_candidates=0))
        if metrics['held_endpoint_verified'] and metrics.get('planning_heading_verified',True):reason='HAND_AND_HEADING_ACCEPTED' if heading_measure is not None else 'HELD_ENDPOINT_ACCEPTED';break
        columns=[]
        for start,axis in variables:
            candidate=joints.copy();candidate[start:start+4]=_q_increment(candidate[start:start+4],axis,epsilon)
            pose.joints=candidate.tolist();pose.apply()
            try:
                sample,_,sample_metrics=measured();_rigid_matrix(sample.tolist(),'FK differential sample')
                column=np.r_[(sample[:3,3]-actual[:3,3])/(epsilon*.008),rotation_log(np,sample[:3,:3]@actual[:3,:3].T)/(epsilon*math.radians(2.))]
                if heading_measure is not None:
                    delta=sample_metrics['heading']['angle']-metrics['heading']['angle'];column=np.r_[column,math.atan2(math.sin(delta),math.cos(delta))/(epsilon*HEADING_SCALE_RADIANS)]
                columns.append(column)
            finally:pose.joints=joints.tolist();pose.apply()
        pose.joints=joints.tolist();pose.apply();jac=np.stack(columns,axis=1)
        step=jac.T@np.linalg.solve(jac@jac.T+np.eye(dimension)*damping*damping,error)
        if not np.isfinite(step).all():raise RuntimeError('Nonfinite rigid FK joint step')
        largest=max(float(np.linalg.norm(step[i:i+3])) for i in range(0,len(step),3))
        if largest>.22:step*=.22/largest
        accepted=False
        for fraction in (1.,.5,.25,.1):
            candidate=joints.copy()
            for (start,axis),amount in zip(variables,step*fraction):candidate[start:start+4]=_q_increment(candidate[start:start+4],axis,float(amount))
            pose.joints=candidate.tolist();pose.apply()
            try:_,trial,trial_metrics=measured()
            except (ValueError,RuntimeError):invalid_candidates+=1;continue
            finally:pose.joints=joints.tolist();pose.apply()
            if float(np.linalg.norm(trial))<metrics['scaled_error']-1e-7:joints,accepted=candidate,True;break
        if not accepted:reason='NO_DESCENT_FIXED_LINE_FRACTIONS';break
    pose.joints=joints.tolist();pose.apply();_,_,final=measured()
    return dict(method='SINGLE_SEED_SPATIAL_%dD_DLS_ACCEPTANCE_UNITS'%dimension,joint_names=[g['name'] for g in groups],iterations=len(history),max_iterations=iterations,
        stop_reason=reason,initial_metrics=history[0],final_metrics=final,epsilon_radians=epsilon,damping=damping,max_joint_step_radians=.22,
        fixed_line_fractions=[1.,.5,.25,.1],translation_scale_m=.008,rotation_scale_radians=math.radians(2.),heading_scale_radians=HEADING_SCALE_RADIANS if heading_measure is not None else None,
        planning_heading_cosine=PLANNING_HEADING_COSINE if heading_measure is not None else None,degenerate_line_candidates_rejected=invalid_candidates)


def foot_minima(feet):
    result={}
    for side in ('left','right'):
        values=[float(row['min_world'][1]) for row in feet if side in row['link']]
        if not values or not all(math.isfinite(v) for v in values):raise ValueError('Actual native foot proxy missing/nonfinite')
        result[side]=min(values)
    return result


def face_path_foot_envelope(samples):
    if len(samples)!=9:raise ValueError('Exactly nine fixed FACE path FK samples required')
    minima=[foot_minima(feet) for feet in samples]
    return {side:[min(row[side] for row in minima),max(row[side] for row in minima)] for side in ('left','right')}


def proper_transform_metrics(np,matrix):
    """Measure without repairing an actual transform; original1e-5 bound."""
    a=np.asarray(matrix,dtype=float)
    if a.shape!=(4,4) or not np.isfinite(a).all():return dict(accepted=False,finite=False,gram_max_error=None,determinant=None,bottom_row_error=None)
    gram=float(np.max(np.abs(a[:3,:3].T@a[:3,:3]-np.eye(3))));det=float(np.linalg.det(a[:3,:3]));bottom=float(np.max(np.abs(a[3]-np.asarray([0,0,0,1]))))
    return dict(accepted=gram<=1e-5 and abs(det-1.)<=1e-5 and bottom<=1e-5,finite=True,gram_max_error=gram,determinant=det,bottom_row_error=bottom)


def authored_walk_controls(np,joints,offset,yaw,ground):
    """Canonicalize NEW mocap controls and build B without measured-B cycling.

    Exact pinned SDK: C=Rz(-pi/2)Ry(-pi/2), F=B C^-1 O,
    root setter Ry(yaw-offset_rot), offset_rot=-pi/2, base_offset=(0,-.9,0).
    Only source controls are normalized. No actual native measurement is input.
    """
    q=np.asarray(joints,dtype=float);p=np.asarray(ground,dtype=float);yaw=float(yaw)
    if q.ndim!=1 or not q.size or q.size%4 or not np.isfinite(q).all() or p.shape!=(3,) or not np.isfinite(p).all() or not math.isfinite(yaw):raise ValueError('Finite authored mocap joints/yaw/ground controls required')
    norms=np.linalg.norm(q.reshape(-1,4),axis=1)
    if np.any(np.abs(norms-1.)>1e-5):raise ValueError('New mocap source quaternion must be unit within1e-5 before control canonicalization')
    normalized=(q.reshape(-1,4)/norms[:,None]).reshape(-1)
    raw=_rigid_matrix(offset,'new authored walking offset');out=_quaternion_matrix(_matrix_quaternion(raw))
    for i in range(3):out[i][3]=raw[i][3]
    # For the SDK's exact fixed C, this is Ry(yaw+pi/2)@C.
    c,s=math.cos(yaw),math.sin(yaw);base=np.asarray([[c,-s,0.,p[0]], [0.,0.,1.,p[1]+.9], [-s,-c,0.,p[2]], [0.,0.,0.,1.]])
    return normalized.tolist(),out,base.tolist(),dict(profile=WALK_PROFILE,new_control_only=True,actual_measurement_normalized=False,
        requested_yaw_radians=yaw,requested_ground=p.tolist(),raw_source_q_norm_max_error=float(np.max(np.abs(norms-1.))),
        control_q_max_delta=float(np.max(np.abs(normalized-q))),raw_offset_metrics=proper_transform_metrics(np,raw),
        control_offset_max_delta=float(np.max(np.abs(np.asarray(out)-np.asarray(raw)))),absolute_base_metrics=proper_transform_metrics(np,base))


def root_preserving_joint_seed(np,original,sdk_seed,groups):
    """Use one mocap seed only in the declared FK joints, never its root."""
    a,b=np.asarray(original['joints'],dtype=float),np.asarray(sdk_seed['joints'],dtype=float)
    if a.ndim!=1 or not a.size or a.shape!=b.shape or a.size%4 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Finite equal-length spherical native joint seeds required')
    for q in (a.reshape(-1,4),b.reshape(-1,4)):
        if np.any(np.abs(np.linalg.norm(q,axis=1)-1.)>1e-5):raise ValueError('Native joint seed quaternions must remain unit within1e-5')
    for state in (original,sdk_seed):interpolate_rigid_transform(state['offset'],state['base'],0.,1.)
    allowed=set();names=[]
    for group in groups:
        start,count=group['start'],group['count']
        if type(start) is not int or count!=4 or start<0 or start%4 or start+count>a.size or allowed.intersection(range(start,start+count)):raise ValueError('Unique actual spherical FK joint slices required')
        allowed.update(range(start,start+count));names.append(group['name'])
    if not allowed:raise ValueError('Declared native spine/left-arm seed joints required')
    result=deepcopy(original);joints=a.copy();indices=sorted(allowed);joints[indices]=b[indices];result['joints']=joints.tolist()
    outside=[i for i in range(a.size) if i not in allowed]
    return result,dict(profile=PROFILE,seeded_joint_names=names,seeded_joint_indices=indices,
        nonallowed_joint_error=float(np.max(np.abs(joints[outside]-a[outside]))) if outside else 0.,
        original_offset=deepcopy(original['offset']),original_base=deepcopy(original['base']),
        discarded_sdk_offset=deepcopy(sdk_seed['offset']),discarded_sdk_base=deepcopy(sdk_seed['base']),
        discarded_root_motion_applied=False,sdk_seed_call_count=1,root_or_joint_candidate_search=False)


def endpoint_measurement(np,actual,target,lean,baseline_lean):
    # The same measured native endpoint gates planning AND actual release.
    # Validate before acos/clamping: NaN must never become an angle of zero.
    interpolate_rigid_transform(actual.tolist(),target.tolist(),0.,1.)
    if not all(math.isfinite(float(x)) for x in (lean,baseline_lean)):raise RuntimeError('Nonfinite actual torso lean')
    markers=np.asarray([[0.,0.,0.],[.08,0.,0.],[0.,.08,0.]])
    def points(matrix):return (matrix[:3,:3]@markers.T).T+matrix[:3,3]
    marker_error=float(np.max(np.linalg.norm(points(actual)-points(target),axis=1)))
    cosine=(float(np.trace(actual[:3,:3].T@target[:3,:3]))-1.)/2.
    angle=math.acos(max(-1.,min(1.,cosine)));bend=float(lean-baseline_lean)
    accepted=marker_error<=.008 and angle<=math.radians(2.) and bend>=math.radians(5.)
    return dict(marker_error_m=marker_error,orientation_error_radians=angle,positive_forward_bend_degrees=math.degrees(bend),accepted=accepted)


def native_matrix(mn,rows):
    return mn.Matrix4(*[mn.Vector4(*[rows[r][c] for r in range(4)]) for c in range(4)])


def body_forward_measurement(world,human,names):
    from .native_family_pose import _link_position
    np=world.np
    left,right=(_link_position(human,names[n]) for n in ('left_hip','right_hip'))
    pelvis=(left+right)/2.;neck=_link_position(human,names['neck'])
    up=neck-pelvis;forward=np.cross(left-right,up);forward[1]=0.
    norm=float(np.linalg.norm(forward));up_norm=float(np.linalg.norm(up))
    if not math.isfinite(norm) or norm<1e-8 or up_norm<1e-8:raise RuntimeError('Actual hip/torso frontal proxy unavailable')
    forward/=norm
    return dict(pelvis_world=pelvis.tolist(),neck_world=neck.tolist(),forward_world=forward.tolist(),
        torso_up_world=(up/up_norm).tolist(),definition='Signed (leftHip-rightHip) cross (neck-hipMid); worldXZ projection; no target-directed sign flip')


def facing_delta(forward,target_direction):
    fx,fz=float(forward[0]),float(forward[2]);dx,dz=float(target_direction[0]),float(target_direction[2])
    if not all(math.isfinite(v) for v in (fx,fz,dx,dz)) or math.hypot(fx,fz)<1e-8 or math.hypot(dx,dz)<1e-8:raise ValueError('Finite nonzero planar facing vectors required')
    return math.atan2(fz*dx-fx*dz,fx*dx+fz*dz)


def yaw_about_fixed_base(np,state,delta):
    """World-Y compose B rotation, retain actual B translation, O and joints."""
    c,s=math.cos(delta),math.sin(delta);turn=np.asarray([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
    result=deepcopy(state);base=np.asarray(state['base'],dtype=float).copy();base[:3,:3]=turn@base[:3,:3]
    result['base']=base.tolist();return result


class _JointPose:
    def __init__(self,world,human):
        self.w,self.human=world,human;self.joints=list(human.sim_obj.joint_positions)
        self.offset,self.base=world.mn.Matrix4(human.offset_transform),world.mn.Matrix4(human.base_transformation)
    def apply(self):
        self.human.set_joint_transform(list(self.joints),self.offset,self.base);self.human.update();return self


class HumanHeldTablePutdown:
    def __init__(self,reference,job,target_transform,surface):
        from .native_family_pose import _named_links
        from .native_family_livingroom import native_pose_snapshot
        self.ref,self.w,self.job=reference,reference.w,job;self.human=self.w.actor(1);self.key=job['key'];self.surface=surface
        self.names=_named_links(self.human);self.started=float(self.w.sim.get_world_time());self.stage='FACE_TABLE';self.released=False
        self.anchor=self.w.np.asarray(self.human.base_pos,dtype=float).copy();self.target=self.w.np.asarray(target_transform,dtype=float).copy()
        self.attachment=self.w.np.linalg.inv(self.w.np.asarray(self.human.ee_transform(0)))@self.w.np.asarray(self.w.items[self.key].transformation)
        interpolate_rigid_transform(self.target.tolist(),self.attachment.tolist(),0.,1.)
        self.native_id=int(self.w.items[self.key].object_id);self.start=self._state();self.last_actual=native_pose_snapshot(self.human)
        arrival={key:proper_transform_metrics(self.w.np,value) for key,value in dict(base=self.start['base'],offset=self.start['offset'],root=self.w.np.asarray(self.human.sim_obj.transformation)).items()}
        self._row('ACTUAL_TABLE_ARRIVAL_PROPER_FRAME_GATE',actual_state=self.start,actual_root_transform=self.w.np.asarray(self.human.sim_obj.transformation).tolist(),metrics=arrival)
        if not all(row['accepted'] for row in arrival.values()):raise RuntimeError('Actual human table-arrival transform is not proper; no measured repair')
        self.joint_slices=[]
        for link in self.human.sim_obj.get_link_ids():
            count=int(self.human.sim_obj.get_link_num_joint_pos(link));start=int(self.human.sim_obj.get_link_joint_pos_offset(link))
            if count==4:self.joint_slices.append(start)
            elif count:raise RuntimeError('R9 human motion requires actual spherical joint metadata')
        self._measure_floor_and_start_feet()
        self.face=self._plan_face();self.stage_started=self.started;self.lower_started=None;self.lower_finished=None
        self.follow_held()

    def _state(self):
        from .native_family_livingroom import native_pose_snapshot
        return native_pose_snapshot(self.human)

    def _apply(self,state):
        self.human.set_joint_transform(list(state['joints']),native_matrix(self.w.mn,state['offset']),native_matrix(self.w.mn,state['base']));self.human.update()

    def _row(self,stage,**data):
        self.w.append_evidence('human_table_putdown.jsonl',dict(profile=PROFILE,stage=stage,key=self.key,native_id=self.native_id,tick=self.w.tick,
            native_time_seconds=float(self.w.sim.get_world_time()),kinematic_authored=True,physical_contact_or_footplant_validated=False,**data))

    def _controller_snapshot(self):
        c,w=self.w.walk,self.w
        return dict(obj_transform_offset=w.mn.Matrix4(c.obj_transform_offset),obj_transform_base=w.mn.Matrix4(c.obj_transform_base),
            joint_pose=list(c.joint_pose),prev_orientation=w.mn.Vector3(c.prev_orientation))

    def _restore_planning(self,state,saved,stage):
        from .native_family_livingroom import native_pose_snapshot,compare_native_pose
        self._apply(state)
        for key,value in saved.items():setattr(self.w.walk,key,value)
        expected=state
        actual=native_pose_snapshot(self.human);pose=compare_native_pose(expected,actual);errors={}
        for key,value in saved.items():
            a,b=self.w.np.asarray(value,dtype=float),self.w.np.asarray(getattr(self.w.walk,key),dtype=float)
            errors[key]=float(self.w.np.max(self.w.np.abs(a-b))) if a.size and a.shape==b.shape and self.w.np.isfinite(a).all() and self.w.np.isfinite(b).all() else 0. if not a.size and not b.size else float('inf')
        accepted=pose['static_hold_verified'] and all(math.isfinite(x) and x<=1e-5 for x in errors.values())
        self._row(stage,actual_restored=actual,pose_comparison=pose,controller_restore_errors=errors,accepted=accepted)
        if not accepted:raise RuntimeError('Paused table planning failed actual pose/controller restoration')

    def _measure_floor_and_start_feet(self):
        from .native_family_pose import _feet_geometry,_urdf_visual_boxes
        w=self.w;self.floor_geometry=_urdf_visual_boxes(w.runtime['humanoid_urdf']);self.feet_start=_feet_geometry(self.human,self.names,self.floor_geometry)
        ignore={int(w.items[k].object_id) for k in w.items}|{int(self.human.sim_obj.object_id)}
        links=getattr(self.human.sim_obj,'link_object_ids',None)
        if links is not None:ignore.update(int(x) for x in links)
        ray=w.hs.geo.Ray(w.mn.Vector3(float(self.anchor[0]),float(self.anchor[1])+.5,float(self.anchor[2])),w.mn.Vector3(0,-1,0))
        floor_hits=[h for h in w.sim.cast_ray(ray).hits if int(h.object_id) not in ignore and float(h.normal[1])>.8 and float(h.point[1])<=float(self.anchor[1])+.02]
        if not floor_hits:raise RuntimeError('No measured physical floor under fixed human table-placement anchor')
        self.floor_y=float(floor_hits[0].point[1])
        if not math.isfinite(self.floor_y):raise RuntimeError('Nonfinite physical floor')
        self._row('MEASURED_ARRIVAL_FLOOR_AND_START_FEET',physical_floor_y=self.floor_y,source_floor_upper_y=float(self.anchor[1])+.02,
            actual_floor_hit=dict(native_id=int(floor_hits[0].object_id),point=list(floor_hits[0].point),normal=list(floor_hits[0].normal)),feet_start=self.feet_start)

    def _plan_face_foot_envelope(self,face):
        from .native_family_pose import _feet_geometry
        samples=[];clock=float(self.w.sim.get_world_time())
        for i in range(9):
            state=self._interpolate(self.start,face,i/8.,1.);self._apply(state);self.follow_held()
            feet=_feet_geometry(self.human,self.names,self.floor_geometry)
            try:low=foot_minima(feet)
            except (KeyError,TypeError,ValueError) as error:
                self._row('PAUSED_FACE_FOOT_MEASUREMENT_ERROR',fraction=i/8.,physical_floor_y=self.floor_y,feet_repr=repr(feet),error=repr(error),accepted=False)
                raise RuntimeError('Fixed FACE path foot measurement invalid') from error
            floor_pass={side:value>=self.floor_y-.005 for side,value in low.items()}
            self._row('PAUSED_FIXED_NINE_FACE_FK_SAMPLES',fraction=i/8.,physical_floor_y=self.floor_y,feet=feet,foot_minima=low,
                absolute_floor_predicates=floor_pass,accepted=all(floor_pass.values()),pose_candidates=0,native_time_advanced=False)
            if not all(floor_pass.values()):raise RuntimeError('Fixed FACE path sample fails unchanged absolute floor gate')
            samples.append(feet)
        self.face_path_foot_bounds=face_path_foot_envelope(samples)
        self._row('FIXED_FACE_PATH_FOOT_ENVELOPE',sample_count=9,physical_floor_y=self.floor_y,feet_start=self.feet_start,feet_face=self.feet_face,
            path_min_max_foot_y=self.face_path_foot_bounds,relative_lower_margin_m=.02,relative_upper_margin_m=.04,continuous_footplant_validated=False)
        if float(self.w.sim.get_world_time())!=clock:raise RuntimeError('Paused FACE foot planning advanced native time')

    def _plan_face(self):
        from .native_family_pose import _feet_geometry
        w,np=self.w,self.w.np;controller=w.walk;saved=self._controller_snapshot()
        clock=float(w.sim.get_world_time())
        self._row('PAUSED_FACE_PLAN_BEGIN',actual_start=self.start,ground_anchor=self.anchor.tolist(),target_transform=self.target.tolist())
        try:
            controller.reset(w.mn.Matrix4(self.human.base_transformation));controller.calculate_stop_pose()
            self.human.set_joint_transform(list(controller.joint_pose),controller.obj_transform_offset,controller.obj_transform_base);self.human.update()
            self.human.base_pos=w.mn.Vector3(self.anchor);self.human.update()
            before=body_forward_measurement(w,self.human,self.names);direction=self.target[:3,3]-self.anchor;direction[1]=0.
            delta=facing_delta(before['forward_world'],direction)
            self._apply(yaw_about_fixed_base(np,self._state(),delta))
            final=self._state();actual=body_forward_measurement(w,self.human,self.names)
            self.feet_face=_feet_geometry(self.human,self.names,self.floor_geometry)
            cosine=float(np.dot(np.asarray(actual['forward_world'])[[0,2]],direction[[0,2]])/np.linalg.norm(direction[[0,2]]))
            self._row('PAUSED_ONE_ANALYTIC_FACE_PLAN',before=before,after=actual,yaw_delta_radians=delta,target_transform=self.target.tolist(),face_cosine=cosine)
            if not math.isfinite(cosine) or cosine<.95 or not np.isfinite(self.human.base_pos).all() or np.linalg.norm(np.asarray(self.human.base_pos)-self.anchor)>1e-5:raise RuntimeError('Analytic face plan failed actual frontal/ground-anchor gate')
            self._plan_face_foot_envelope(final)
            return final
        except BaseException as failure:
            self._row('PAUSED_FACE_PLAN_FAILED',error=repr(failure),actual_state=self._state(),fallback=False)
            raise
        finally:
            self._restore_planning(self.start,saved,'PAUSED_FACE_RESTORE_READBACK');self.follow_held()
            if float(w.sim.get_world_time())!=clock:raise RuntimeError('Paused facing plan advanced native time')

    def _interpolate(self,a,b,elapsed,duration):
        u=smoothstep01(elapsed/duration);q=list(a['joints'])
        for start in self.joint_slices:q[start:start+4]=slerp_xyzw(a['joints'][start:start+4],b['joints'][start:start+4],u)
        return dict(joints=q,offset=interpolate_rigid_transform(a['offset'],b['offset'],elapsed,duration),base=interpolate_rigid_transform(a['base'],b['base'],elapsed,duration))

    def _verify_previous(self):
        from .native_family_livingroom import native_pose_snapshot,compare_native_pose
        if not compare_native_pose(self.last_actual,native_pose_snapshot(self.human))['static_hold_verified']:raise RuntimeError('Human changed outside declared table-putdown motion')

    def follow_held(self):
        w=self.w;gm=w.grasp(1)
        if not gm.is_grasped or int(gm.snap_idx)!=self.native_id or int(w.items[self.key].object_id)!=self.native_id:raise RuntimeError('Held putdown actual same-ID ownership lost')
        actual=w.np.asarray(self.human.ee_transform(0))@self.attachment
        if not w.np.isfinite(actual).all():raise RuntimeError('Native held EE/object transform is nonfinite')
        w.items[self.key].transformation=native_matrix(w.mn,actual.tolist())

    def _plan_lower(self):
        from .native_family_pose import _joint_groups,_arm_groups,_feet_geometry,_urdf_visual_boxes,_world_transform
        w,np=self.w,self.w.np;controller=w.walk;clock=float(w.sim.get_world_time());before=self._state()
        saved=self._controller_snapshot()
        pose=_JointPose(w,self.human);target_EE=self.target@np.linalg.inv(self.attachment);original_root=np.asarray(self.human.sim_obj.transformation).copy()
        face_body=body_forward_measurement(w,self.human,self.names);toward=self.target[:3,3]-self.anchor;toward[1]=0.;toward/=np.linalg.norm(toward)
        self.toward=toward;self.face_lean=math.atan2(float(np.dot(face_body['torso_up_world'],toward)),float(face_body['torso_up_world'][1]))
        try:
            if controller._hand_names[0]!='left_hand' or controller.hand_processed_data.get('left_hand') is None:raise RuntimeError('Native left-hand mocap seed unavailable; no fallback')
            controller.reset(w.mn.Matrix4(self.human.base_transformation));controller.calculate_stop_pose()
            controller.calculate_reach_pose(w.mn.Vector3(target_EE[:3,3]),index_hand=0)
            sdk_seed=dict(joints=[float(v) for v in controller.joint_pose],offset=np.asarray(controller.obj_transform_offset).tolist(),base=np.asarray(controller.obj_transform_base).tolist())
            groups=_joint_groups(self.human,[self.names[n] for n in ('spine1','spine2','spine3')])+_arm_groups(self.human,self.names,'left')
            q=np.asarray(sdk_seed['joints'],dtype=float)
            if q.shape!=np.asarray(before['joints']).shape or not np.isfinite(q).all() or np.any(np.abs(np.linalg.norm(q.reshape(-1,4),axis=1)-1.)>1e-5):raise RuntimeError('One full native SDK joint seed is invalid')
            _rigid_matrix(sdk_seed['offset'],'one SDK full-body offset')
            self._apply(dict(before,joints=sdk_seed['joints'],offset=sdk_seed['offset']));self.follow_held()
            sdk_root=np.asarray(self.human.sim_obj.transformation).copy();sdk_body=body_forward_measurement(w,self.human,self.names)
            wrist_node=self.human.sim_obj.get_link_scene_node(self.names['left_wrist']);ee_node=self.human.sim_obj.get_link_scene_node(self.names['left_index1'])
            wrist=np.asarray(_world_transform(wrist_node)).copy();ee_world=np.asarray(_world_transform(ee_node)).copy();ee_api=np.asarray(self.human.ee_transform(0))
            wrist_to_EE=np.linalg.inv(wrist)@ee_world;relative_api=np.linalg.inv(np.asarray(wrist_node.transformation))@ee_api
            frame_errors=dict(EE_api_vs_world=float(np.max(np.abs(ee_api-ee_world))),relative_api_vs_world=float(np.max(np.abs(relative_api-wrist_to_EE))))
            self._row('ACTUAL_WRIST_EE_FRAME_BINDING',wrist19_api=np.asarray(wrist_node.transformation).tolist(),wrist19_world=wrist.tolist(),EE20_api=ee_api.tolist(),EE20_world=ee_world.tolist(),
                actual_wrist_to_EE=wrist_to_EE.tolist(),errors=frame_errors,accepted=all(math.isfinite(v) and v<=1e-5 for v in frame_errors.values()))
            if not all(math.isfinite(v) and v<=1e-5 for v in frame_errors.values()):raise RuntimeError('Native wrist/EE coordinate-frame mismatch; no assumed conversion')
            yaw_delta=facing_delta(sdk_body['forward_world'],toward)
            model=self.ref.human_table_reach_model()
            self._row('ONE_FULL_SDK_BODY_SEED_BEFORE_ACCEPTANCE',original=before,faced_root=original_root.tolist(),sdk_controller_output=sdk_seed,
                actual_sdk_root=sdk_root.tolist(),actual_sdk_body=sdk_body,actual_wrist_transform=wrist.tolist(),actual_wrist_to_EE=wrist_to_EE.tolist(),target_EE=target_EE.tolist(),body_motion_spec=dict(BODY_LEAN_SPEC))
            planned_root,body_plan=plan_full_body_lean(np,original_root,sdk_root,yaw_delta,toward,target_EE,wrist_to_EE,model)
            self._row('ONE_ANALYTIC_FULL_BODY_LEAN_PLAN',plan=body_plan)
            if not body_plan['accepted']:raise RuntimeError('One authored body plan exceeds declared root or wrist/EE bounds')
            offset=np.asarray(self.human.offset_transform_base)@np.linalg.inv(np.asarray(before['base']))@planned_root
            self._apply(dict(before,joints=sdk_seed['joints'],offset=offset.tolist()));pose=_JointPose(w,self.human);self.follow_held();seed=self._state()
            self.full_body_motion=True;self.body_reference_root=original_root;self.body_reference_feet=foot_centers(self.feet_face)
            metrics=body_root_metrics(np,np.asarray(self.human.sim_obj.transformation),original_root,BODY_LEAN_SPEC['native_readback_tolerance'])
            self._row('APPLIED_DECLARED_FULL_BODY_SEED',actual_seed=seed,actual_root=np.asarray(self.human.sim_obj.transformation).tolist(),root_metrics=metrics,body_plan=body_plan)
            if not metrics['accepted'] or np.max(np.abs(np.asarray(seed['base'])-np.asarray(before['base'])))>1e-5:raise RuntimeError('Declared body seed violated fixed base anchor or root bounds')
            # One actual held spatial6D target; root/feet/facing/bend remain
            # unchanged independent gates, including the original3markers.
            fit=solve_held_rigid_fk(pose,groups,lambda:np.asarray(self.human.ee_transform(0))@self.attachment,self.target,iterations=80,
                heading_measure=lambda:signed_heading_measurement(np,body_forward_measurement(w,self.human,self.names)['forward_world'],toward))
            self.follow_held();end=self._state();actual=np.asarray(w.items[self.key].transformation)
            body=body_forward_measurement(w,self.human,self.names);lean=math.atan2(float(np.dot(body['torso_up_world'],toward)),float(body['torso_up_world'][1]));bend=lean-self.face_lean
            endpoint=endpoint_measurement(np,actual,self.target,lean,self.face_lean)
            self._row('PAUSED_ONE_NATIVE_SEED_ONE_HELD_OBJECT_FK',native_seed_calls=1,seed=seed,original=before,endpoint=end,fit=fit,
                actual_object_transform=actual.tolist(),target_transform=self.target.tolist(),endpoint_metrics=endpoint,
                face_torso_lean_radians=self.face_lean,endpoint_torso_lean_radians=lean,body=body,physical_floor_y=self.floor_y)
            if not endpoint['accepted'] or not fit['final_metrics']['planning_heading_verified'] or np.max(np.abs(np.asarray(end['base'])-np.asarray(before['base'])))>1e-4:raise RuntimeError('Held table endpoint pose/base/heading/positive5degreebend gate failed')
            self.bend=end;self.feet_bend=_feet_geometry(self.human,self.names,self.floor_geometry)
            foot_samples=[]
            for i in range(9):
                state=self._interpolate(self.face,self.bend,i/8.,1.);self._apply(state);self.follow_held();feet=_feet_geometry(self.human,self.names,self.floor_geometry)
                minima=foot_minima(feet);floor_pass=all(y>=self.floor_y-.005 for y in minima.values())
                body=body_forward_measurement(w,self.human,self.names);heading=signed_heading_measurement(np,body['forward_world'],toward)
                self._row('PAUSED_FIXED_NINE_BEND_PATH_SAMPLES',fraction=i/8.,feet=feet,body=body,heading=heading,
                    actual_object_transform=np.asarray(w.items[self.key].transformation).tolist(),absolute_floor_verified=floor_pass,authored_weight_shift=True,physical_footplant_validated=False)
                if not floor_pass:raise RuntimeError('Declared full-body path sample failed unchanged floor gate')
                if heading['cosine']<.85:raise RuntimeError('Declared full-body path sample failed unchanged current facing gate')
                self._verify_body_and_step(feet);foot_samples.append(feet)
            self.lean_path_foot_bounds=face_path_foot_envelope(foot_samples)
            self._row('DECLARED_WEIGHT_SHIFT_FOOT_PATH_ENVELOPE',path_foot_y_bounds=self.lean_path_foot_bounds,reverse_retract_uses_same_path=True,body_motion_spec=dict(BODY_LEAN_SPEC))
        except BaseException as failure:
            self._row('PAUSED_HELD_BEND_PLAN_FAILED',error=repr(failure),actual_state=self._state(),actual_object_transform=np.asarray(w.items[self.key].transformation).tolist(),fallback=False)
            try:self.ref.capture('body_plan_failure_tick_%06d'%w.tick,record=False)
            except BaseException as capture_error:self._row('BODY_PLAN_FAILURE_CAPTURE_ERROR',error=repr(capture_error),primary_error=repr(failure))
            raise
        finally:
            self._restore_planning(before,saved,'PAUSED_HELD_BEND_RESTORE_READBACK');self.follow_held()
            if float(w.sim.get_world_time())!=clock:raise RuntimeError('Paused held placement planning advanced native time')

    def _verify_body_and_step(self,feet):
        np=self.w.np;metrics=body_root_metrics(np,np.asarray(self.human.sim_obj.transformation),self.body_reference_root,BODY_LEAN_SPEC['native_readback_tolerance'])
        current=foot_centers(feet);distance={side:float(np.linalg.norm((np.asarray(current[side])-np.asarray(self.body_reference_feet[side]))[[0,2]])) for side in current}
        steps=all(d<=BODY_LEAN_SPEC['foot_xz_step_max_m']+BODY_LEAN_SPEC['native_readback_tolerance'] for d in distance.values())
        self._row('ACTUAL_DECLARED_WEIGHT_SHIFT_BOUNDS',root_metrics=metrics,foot_reference_centers=self.body_reference_feet,foot_current_centers=current,
            foot_xz_displacement_m=distance,foot_step_verified=steps,physical_footplant_or_force_validated=False)
        if not metrics['accepted'] or not steps:raise RuntimeError('Declared full-body root or small foot-step bound failed')

    def _verify_feet(self,feet,face=False):
        try:
            current=foot_minima(feet)
            if face:
                if not hasattr(self,'face_path_foot_bounds'):raise ValueError('Fixed FACE path envelope has not been measured')
                bounds=self.face_path_foot_bounds
            elif getattr(self,'full_body_motion',False):
                if not hasattr(self,'lean_path_foot_bounds'):raise ValueError('Full-body fixed path envelope has not been measured')
                bounds=self.lean_path_foot_bounds
            else:
                a,b=foot_minima(self.feet_face),foot_minima(self.feet_bend)
                bounds={side:[min(a[side],b[side]),max(a[side],b[side])] for side in current}
            predicates={side:dict(absolute_floor=value>=self.floor_y-.005,relative_lower=value>=bounds[side][0]-.02,
                relative_upper=value<=bounds[side][1]+.04) for side,value in current.items()}
            accepted=all(all(row.values()) for row in predicates.values())
            self._row('FOOT_ENVELOPE_BRANCHES',scope='FIXED_FACE_PATH' if face else 'FULLBODY_FIXED_PATH' if getattr(self,'full_body_motion',False) else 'UNCHANGED_BEND_RETRACT_ENDPOINTS',physical_floor_y=self.floor_y,
                feet=feet,foot_minima=current,reference_y_bounds=bounds,absolute_floor_margin_m=.005,relative_lower_margin_m=.02,relative_upper_margin_m=.04,
                predicates=predicates,accepted=accepted)
        except (KeyError,TypeError,ValueError) as error:
            self._row('FOOT_ENVELOPE_MEASUREMENT_ERROR',error=repr(error),feet_repr=repr(feet),accepted=False)
            raise RuntimeError('Actual native foot envelope measurement invalid') from error
        if not accepted:raise RuntimeError('Authored held bend/retract native foot envelope failed')

    def advance(self):
        from .native_family_livingroom import native_pose_snapshot
        from .native_family_pose import _feet_geometry
        w,np=self.w,self.w.np;now=float(w.sim.get_world_time());elapsed=now-self.stage_started;self._verify_previous()
        if not math.isfinite(elapsed) or elapsed<0:raise RuntimeError('Actual table-placement phase clock moved backwards or nonfinite')
        if self.stage=='FACE_TABLE':state=self._interpolate(self.start,self.face,elapsed,FACE_SECONDS)
        elif self.stage=='HELD_BEND_LOWER':state=self._interpolate(self.face,self.bend,elapsed,TRANSPORT_PUTDOWN_SECONDS)
        elif self.stage=='EMPTY_RETRACT':state=self._interpolate(self.bend,self.face,elapsed,HUMAN_PUTDOWN_RETRACT_SECONDS)
        else:raise RuntimeError('Unexpected human table-putdown stage')
        self._apply(state)
        if not self.released:self.follow_held()
        else:
            current=np.asarray(w.items[self.key].transformation,dtype=float)
            interpolate_rigid_transform(current.tolist(),self.released_transform.tolist(),0.,1.)
            if int(w.items[self.key].object_id)!=self.native_id or w.grasp(1).is_grasped or np.max(np.abs(current-self.released_transform))>1e-5:raise RuntimeError('Released object moved or changed ID during empty retraction')
        self.last_actual=native_pose_snapshot(self.human);body=body_forward_measurement(w,self.human,self.names)
        feet=_feet_geometry(self.human,self.names,self.floor_geometry)
        anchor_error=float(np.linalg.norm(np.asarray(self.human.base_pos)-self.anchor))
        toward=self.target[:3,3]-self.anchor;toward[1]=0.;toward/=np.linalg.norm(toward)
        cosine=float(np.dot(body['forward_world'],toward));lean=math.atan2(float(np.dot(body['torso_up_world'],toward)),float(body['torso_up_world'][1]))
        self._row(self.stage,elapsed_seconds=elapsed,actual_human=self.last_actual,body=body,actual_object_transform=np.asarray(w.items[self.key].transformation).tolist(),
            actual_held_native_id=int(w.grasp(1).snap_idx) if w.grasp(1).is_grasped else None,ground_anchor_error_m=anchor_error,feet=feet,
            body_forward_to_table_cosine=cosine,torso_forward_lean_radians=lean)
        if not math.isfinite(anchor_error) or anchor_error>1e-4:raise RuntimeError('Human table-putdown moved fixed ground anchor')
        self._verify_feet(feet,face=self.stage=='FACE_TABLE')
        if self.stage!='FACE_TABLE':
            if getattr(self,'full_body_motion',False):self._verify_body_and_step(feet)
            if not math.isfinite(cosine) or cosine<.85:raise RuntimeError('Human turned away from table before release/retraction completed')
        if self.stage=='FACE_TABLE' and elapsed+1e-9>=FACE_SECONDS:
            self._plan_lower();self.last_actual=native_pose_snapshot(self.human);self.stage='HELD_BEND_LOWER';self.stage_started=now;self.lower_started=now
        elif self.stage=='HELD_BEND_LOWER' and elapsed+1e-9>=TRANSPORT_PUTDOWN_SECONDS:
            endpoint=endpoint_measurement(np,np.asarray(w.items[self.key].transformation),self.target,lean,self.face_lean)
            self._row('ACTUAL_PRE_RELEASE_ENDPOINT_GATE',endpoint_metrics=endpoint,actual_object_transform=np.asarray(w.items[self.key].transformation).tolist(),target_transform=self.target.tolist())
            if not endpoint['accepted']:raise RuntimeError('Actual held release endpoint pose/positive5degreebend gate failed')
            self.lower_finished=now;return 'RELEASE_AND_CHECK_SUPPORT'
        elif self.stage=='EMPTY_RETRACT' and elapsed+1e-9>=HUMAN_PUTDOWN_RETRACT_SECONDS:return 'DONE'
        return 'PENDING'

    def begin_empty_retract(self):
        if self.w.grasp(1).is_grasped:raise RuntimeError('Actual native release required before empty retract')
        self.released=True;self.released_transform=self.w.np.asarray(self.w.items[self.key].transformation).copy()
        self.stage='EMPTY_RETRACT';self.stage_started=float(self.w.sim.get_world_time())
