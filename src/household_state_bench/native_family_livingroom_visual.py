"""R7 authored gaze/rim/air pose and one fixed left-arm lowering path.

Native imports remain lazy. Facial forward is an authored URDF-derived proxy,
not optical gaze. Rim/packing are visual proxies, not cloth/contact physics.
"""
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from .family_livingroom_config import PACK_VISIBLE_HOLD_SECONDS,PACK_LOWER_SECONDS
from .native_family_pose import SeatedPose

PROFILE='R8_ONE_COMMON_SPINE_BILATERAL_FIT_THEN_GAZE_AIR_LOWER'
FACE_COSINE_MIN=.94
AIR_GAP_MIN_M=.03
AIR_CLEARANCE_M=.12
MOTION_TOLERANCE=1e-5


def apply_left_mild_curl(pose):
    """Actuate one authored finger profile; preserve the rest of native pose."""
    from .family_livingroom_hand import with_left_slight_curl,audit_left_slight_curl,LEFT_FINGER_NAMES
    from .native_family_livingroom import native_pose_snapshot,compare_native_pose
    w,np=pose.world,pose.world.np;clock=float(w.sim.get_world_time())
    before=native_pose_snapshot(pose.human)
    ee_before=[np.asarray(pose.human.ee_transform(i).translation,dtype=float).copy() for i in (0,1)]
    pose.joints=with_left_slight_curl(pose.joints,before['joint_groups']);pose.apply()
    after=native_pose_snapshot(pose.human)
    curl=audit_left_slight_curl(after['joints'],after['joint_groups'],before['joints'])
    masked=deepcopy(after)
    for group in after['joint_groups']:
        if group['name'] in LEFT_FINGER_NAMES:
            start,count=group['start'],group['count'];masked['joints'][start:start+count]=before['joints'][start:start+count]
    outside=compare_native_pose(before,masked)
    ee_after=[np.asarray(pose.human.ee_transform(i).translation,dtype=float) for i in (0,1)]
    ee_valid=all(v.shape==(3,) and np.isfinite(v).all() for v in ee_before+ee_after)
    ee_error=[float(np.linalg.norm(ee_after[i]-ee_before[i])) if ee_valid else None for i in (0,1)]
    accepted=bool(curl['accepted'] and outside['static_hold_verified'] and ee_valid
        and all(e is not None and math.isfinite(e) and e<=MOTION_TOLERANCE for e in ee_error) and float(w.sim.get_world_time())==clock)
    row=dict(stage='LEFT15_SLIGHT_CURL_ACTUAL_READBACK',bag=pose.bag,tick=w.tick,native_time_seconds=clock,
        curl_audit=curl,outside_finger_pose_comparison=outside,EE_origins_valid=ee_valid,EE_origin_errors_m=ee_error,
        actual_before=before,actual_after=after,accepted=accepted,physical_grasp_contact_validated=False)
    w.append_evidence('visual_pose_construction.jsonl',row)
    if not accepted:raise RuntimeError('Left mild finger curl changed nonfinger pose or EE origins')
    pose.left_curl_required=True
    return row


def smooth_fraction(alpha):
    x=float(alpha)
    if not math.isfinite(x) or not 0.<=x<=1.:raise ValueError('Finite unit motion fraction required')
    return x*x*(3.-2.*x)


def slerp(a,b,alpha):
    import numpy as np
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if a.shape!=(4,) or b.shape!=(4,) or not np.isfinite(np.r_[a,b]).all() or min(np.linalg.norm(a),np.linalg.norm(b))<1e-9:raise ValueError('Finite nonzero quaternion endpoints required')
    a,b=a/np.linalg.norm(a),b/np.linalg.norm(b);dot=float(a@b)
    if dot<0:b=-b;dot=-dot
    if dot>.9995:q=a+alpha*(b-a)
    else:
        theta=math.acos(max(-1.,min(1.,dot)));q=(math.sin((1-alpha)*theta)*a+math.sin(alpha*theta)*b)/math.sin(theta)
    return q/np.linalg.norm(q)


def visual_targets(lo,hi,item_heights):
    import numpy as np
    lo,hi=np.asarray(lo,dtype=float),np.asarray(hi,dtype=float);heights=np.asarray(item_heights,dtype=float)
    if lo.shape!=(3,) or hi.shape!=(3,) or not np.isfinite(np.r_[lo,hi,heights]).all() or np.any(hi<=lo) or not len(heights) or np.any(heights<=0):raise ValueError('Finite positive visual bag/item bounds required')
    z=float((lo[2]+hi[2])/2);x=float(hi[0]-.025)
    return dict(air=[x,float(hi[1]+max(heights)+AIR_CLEARANCE_M),z],lower=[x,float(hi[1]+.02),z],
        rim=[x,float(hi[1]+.015),float(max(lo[2]+.02,z-.08))],gaze=[float((lo[0]+hi[0])/2),float(hi[1]),z],
        bag_visual_min=lo.tolist(),bag_visual_max=hi.tolist(),maximum_assigned_item_visual_height_m=float(max(heights)),
        semantics='Closed-bag visual interaction proxies; no physical rim/interior/contact proof')


def facial_axis_from_urdf(path):
    """Actual eye offsets projected into declared head-local XZ facial plane."""
    root=ET.parse(path).getroot();positions=[]
    for name in ('left_eye_smplhf','right_eye_smplhf'):
        joints=[j for j in root.findall('joint') if j.find('child') is not None and j.find('child').get('link')==name]
        if len(joints)!=1 or joints[0].find('parent').get('link')!='head':raise ValueError('Exact head-parented eye landmarks required')
        origin=joints[0].find('origin');rpy=origin.get('rpy','0 0 0').split()
        if any(float(v)!=0. for v in rpy):raise ValueError('Eye frame rotations differ from declared URDF profile')
        positions.append([float(v) for v in origin.get('xyz').split()])
    mid=[sum(p[i] for p in positions)/2 for i in range(3)];norm=math.hypot(mid[0],mid[2])
    if not all(math.isfinite(v) for v in mid) or norm<1e-8:raise ValueError('Finite nonzero eye-mid XZ projection required')
    return dict(local_face_forward=[mid[0]/norm,0.,mid[2]/norm],local_eye_mid=mid,
        definition='URDF eye-mid XZ projection; head-local +Y declared up; signed, no target-directed sign flip',
        urdf_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),eyeball_optics_validated=False)


def refine_seated_bilateral(pose):
    """One uniform 6D solve: common torso and both arms, fixed seat/root/legs.

    This is applied to every newly constructed bag AIR pose before head gaze.
    No target adjustment, alternate seed, additional attempts or relaxed gate.
    """
    from .native_family_pose import _joint_groups,_arm_groups,_solve_fk
    from .native_family_livingroom import native_pose_snapshot,compare_native_pose
    w,np=pose.world,pose.world.np;clock=float(w.sim.get_world_time())
    required=('spine1','spine2','spine3')
    if any(name not in pose.names for name in required):raise RuntimeError('Actual three native common-spine joints required')
    groups=_joint_groups(pose.human,[pose.names[name] for name in required])+_arm_groups(pose.human,pose.names,'left')+_arm_groups(pose.human,pose.names,'right')
    before=native_pose_snapshot(pose.human);before_root=np.asarray(pose.human.sim_obj.transformation,dtype=float).copy();before_audit=SeatedPose.audit(pose)
    target=np.concatenate([np.asarray(t,dtype=float) for t in pose.hand_targets])
    measure=lambda:np.concatenate([np.asarray(pose.human.ee_transform(i).translation,dtype=float) for i in (0,1)])
    w.append_evidence('visual_pose_construction.jsonl',dict(stage='ONE_COMMON_SPINE_BILATERAL_6D_BEGIN',profile=PROFILE,bag=pose.bag,tick=w.tick,
        actual_before=before,before_audit=before_audit,allowed_native_joint_groups=groups,target_hand_world=[list(t) for t in pose.hand_targets],iteration_cap=65,bounded_call_count=1))
    try:fit=_solve_fk(pose,groups,measure,target,iterations=65,tolerance=.012)
    except BaseException as failure:
        row=dict(stage='COMMON_SPINE_BILATERAL_SOLVER_ERROR',bag=pose.bag,tick=w.tick,error=repr(failure),bounded_call_count=1,retry=False)
        try:row.update(actual_after=native_pose_snapshot(pose.human),actual_after_audit=SeatedPose.audit(pose))
        except BaseException as read_error:row['failure_measurement_error']=repr(read_error)
        w.append_evidence('visual_pose_construction.jsonl',row)
        raise
    after=native_pose_snapshot(pose.human);masked=deepcopy(after)
    for group in groups:
        start,count=group['start'],group['count'];masked['joints'][start:start+count]=before['joints'][start:start+count]
    outside=compare_native_pose(before,masked);after_audit=SeatedPose.audit(pose)
    def error(a,b):
        a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
        if a.shape!=b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():return None
        return float(np.max(np.abs(a-b)))
    def feet(audit):
        return [r['min_world']+r['max_world'] for r in sorted(audit['foot_visual_world_bounds'],key=lambda r:r['link'])]
    root_error=error(before_root,np.asarray(pose.human.sim_obj.transformation));pelvis_error=error(before_audit['pelvis_world'],after_audit['pelvis_world'])
    foot_error=error(feet(before_audit),feet(after_audit))
    gates=dict(native_readback_valid=compare_native_pose(after,after)['static_hold_verified'],outside_allowed_joints_unchanged=outside['static_hold_verified'],root_unchanged=root_error is not None and root_error<=MOTION_TOLERANCE,
        pelvis_unchanged=pelvis_error is not None and pelvis_error<=MOTION_TOLERANCE,foot_geometry_unchanged=foot_error is not None and foot_error<=MOTION_TOLERANCE,
        seated_hand_lowerbody_feet_fit=bool(after_audit['packing_work_pose_fit']),native_time_unchanged=float(w.sim.get_world_time())==clock)
    row=dict(stage='ONE_COMMON_SPINE_BILATERAL_6D_AIR_REFINEMENT',profile=PROFILE,bag=pose.bag,tick=w.tick,native_time_seconds=clock,
        target_hand_world=[list(t) for t in pose.hand_targets],allowed_native_joint_groups=groups,bounded_call_count=1,iteration_cap=65,fit=fit,
        actual_before=before,actual_after=after,outside_allowed_joint_comparison=outside,before_audit=before_audit,after_audit=after_audit,
        root_error=root_error,pelvis_error=pelvis_error,foot_geometry_error=foot_error,subpredicates=gates,accepted=all(gates.values()),
        target_or_seat_changed=False,fallback_or_seed_search=False)
    w.append_evidence('visual_pose_construction.jsonl',row)
    if not all(gates.values()):raise RuntimeError('One common-spine bilateral fit failed unchanged seat/leg/root/hand gates')
    pose.fitting.append(dict(fit,stage='common_spine_bilateral_air_fit',iteration_cap=65,allowed_joint_names=[g['name'] for g in groups]))
    return row


class VisualSeatedPose(SeatedPose):
    def apply(self):
        # The seated root/offset are already native accepted values. Changing
        # joint positions alone avoids re-applying and re-factorizing that root
        # during head/arm FK or playback. No root/offset correction is allowed.
        np=self.world.np
        for name,current in [('root',self.human.sim_obj.transformation),('offset',self.human.offset_transform),('base',self.human.base_transformation)]:
            value=np.asarray(current)
            if not np.isfinite(value).all() or float(np.max(np.abs(value-self.fixed_transforms[name])))>MOTION_TOLERANCE:raise RuntimeError('R7 fixed native '+name+' changed before joint-only apply')
        self.human.sim_obj.joint_positions=list(self.joints);self.human.update()
        for name,current in [('root',self.human.sim_obj.transformation),('offset',self.human.offset_transform),('base',self.human.base_transformation)]:
            value=np.asarray(current)
            if not np.isfinite(value).all() or float(np.max(np.abs(value-self.fixed_transforms[name])))>MOTION_TOLERANCE:raise RuntimeError('R7 joint-only apply changed native '+name)
        return self

    def gaze_audit(self):
        from .native_family_pose import _link_position,_world_transform
        w,np=self.world,self.world.np
        head=_link_position(self.human,self.names['head']);eyes=[_link_position(self.human,self.names[n]) for n in ('left_eye_smplhf','right_eye_smplhf')]
        eye=np.mean(eyes,axis=0);matrix=_world_transform(self.human.sim_obj.get_link_scene_node(self.names['head']))
        forward=np.asarray(matrix.transform_vector(w.mn.Vector3(self.face_axis['local_face_forward'])),dtype=float);forward/=np.linalg.norm(forward)
        desired=np.asarray(self.targets['gaze'])-eye;desired/=np.linalg.norm(desired)
        legacy=eye-head;legacy/=np.linalg.norm(legacy)
        cosine=float(forward@desired)
        return dict(face_forward_definition=self.face_axis,head_world=head.tolist(),eye_mid_world=eye.tolist(),face_forward_world=forward.tolist(),
            bag_attention_target_world=self.targets['gaze'],face_forward_to_bag_cosine=cosine,legacy_head_to_eye_world=legacy.tolist(),
            legacy_head_to_eye_to_bag_cosine=float(legacy@desired),legacy_is_gaze_authority=False,
            gaze_at_bag_verified=math.isfinite(cosine) and cosine>=FACE_COSINE_MIN,rendered_face_or_optical_gaze_validated=False)

    def audit(self):
        row=super().audit();gaze=self.gaze_audit()
        row.update(profile=PROFILE,gaze=gaze,right_hand_rim_target_world=self.targets['rim'],left_hand_target_world=self.hand_targets[0].tolist(),
            authored_rim_proxy_not_contact=True,motion_alpha=self.alpha)
        row['support_hand_at_bag_verified']=row['hand_target_errors_m'][1]<=.08
        if getattr(self,'left_curl_required',False):
            from .family_livingroom_hand import audit_left_slight_curl
            from .native_family_livingroom import native_pose_snapshot
            current=native_pose_snapshot(self.human)
            row['left_hand_curl']=audit_left_slight_curl(current['joints'],current['joint_groups'],self.joints)
        else:row['left_hand_curl']=dict(required=False,accepted=True,visual_grip_validated=False)
        row['packing_work_pose_fit']=bool(row['packing_work_pose_fit'] and gaze['gaze_at_bag_verified'] and row['support_hand_at_bag_verified'] and row['left_hand_curl']['accepted'])
        return row

    def expected_native_snapshot(self):
        row=deepcopy(self.air_native);row['joints']=list(self.joints);return row

    def _verify_current(self):
        from .native_family_livingroom import compare_native_pose,native_pose_snapshot
        result=compare_native_pose(self.expected_native_snapshot(),native_pose_snapshot(self.human))
        if not result['static_hold_verified']:raise RuntimeError('Unexpected native pose drift before declared R7 motion; no correction')
        return result

    def body_and_support_static(self):
        from .native_family_livingroom import compare_native_pose,native_pose_snapshot
        current=native_pose_snapshot(self.human)
        for group in self.left_groups:
            start=group['start'];current['joints'][start:start+4]=self.air_native['joints'][start:start+4]
        return compare_native_pose(self.air_native,current)['static_hold_verified']

    def apply_alpha(self,alpha):
        self._verify_current();u=smooth_fraction(alpha)
        self.joints=list(self.air_joints)
        for group in self.left_groups:
            start=group['start'];self.joints[start:start+4]=slerp(self.air_joints[start:start+4],self.lower_joints[start:start+4],u).tolist()
        np=self.world.np;self.hand_targets=[np.asarray(self.targets['air'])*(1-u)+np.asarray(self.targets['lower'])*u,np.asarray(self.targets['rim'])]
        self.alpha=float(alpha);self.apply()
        self._verify_current()

    def reset_air_empty_hand(self):
        if self.world.grasp(1).is_grasped:raise RuntimeError('Empty human hand required before declared air-pose reset')
        self.apply_alpha(0.)

    def prepare_lowering(self,item):
        """One left-arm-only fit from cached AIR for this actual item height."""
        from .native_family_pose import _solve_fk
        w,np=self.world,self.world.np;clock=float(w.sim.get_world_time())
        self._verify_current()
        if self.alpha!=0. or w.grasp(1).is_grasped:raise RuntimeError('Prepare one item path only in verified empty-hand AIR pose')
        lo,hi=w.rotated_bounds(w.items[item]);height=float(hi[1]-lo[1])
        self.targets['lower']=[self.targets['air'][0],self.targets['bag_visual_max'][1]+height+.01,self.targets['air'][2]]
        self.hand_targets[0]=np.asarray(self.targets['lower'])
        fit=_solve_fk(self,self.left_groups,lambda:np.asarray(self.human.ee_transform(0).translation),self.targets['lower'],iterations=65,tolerance=.012)
        self.lower_joints=list(self.joints);self.alpha=1.;audit=self.audit()
        w.append_evidence('visual_pose_construction.jsonl',dict(stage='ITEM_LEFT_ARM_LOWER_ENDPOINT',bag=self.bag,item=item,tick=w.tick,fit=fit,
            actual_item_visual_height_m=height,lower_hand_target=self.targets['lower'],item_bottom_target_y=self.targets['bag_visual_max'][1]+.01,audit=audit))
        if not audit['packing_work_pose_fit'] or not self.body_and_support_static():raise RuntimeError('Item lower endpoint failed fixed-body seated gates')
        previous_y=None
        for i in range(8,-1,-1):
            alpha=i/8.;self.apply_alpha(alpha);audit=self.audit();y=float(self.human.ee_transform(0).translation[1])
            monotonic=previous_y is None or y>=previous_y-.003
            w.append_evidence('visual_pose_construction.jsonl',dict(stage='PAUSED_NINE_ITEM_PATH_SAMPLES_REVERSE_TO_AIR',bag=self.bag,item=item,alpha=alpha,
                audit=audit,body_and_support_static=self.body_and_support_static(),monotonic_reverse_y=monotonic))
            if not audit['packing_work_pose_fit'] or not self.body_and_support_static() or not monotonic:raise RuntimeError('Fixed item lowering path failed; no alternative path/search')
            previous_y=y
        if float(w.sim.get_world_time())!=clock:raise RuntimeError('Paused item path planning advanced native time')

    def visual_evidence(self,item):
        w,np=self.world,self.world.np;audit=self.audit();lo,hi=w.rotated_bounds(w.items[item]);position=np.asarray(w.items[item].translation)
        minimum,maximum=lo+position,hi+position;baglo,baghi=w.rotated_bounds(w.items[self.bag]);baghi=baghi+np.asarray(w.items[self.bag].translation)
        gap=float(minimum[1]-baghi[1]);native=self._verify_current();body=self.body_and_support_static()
        return dict(profile=PROFILE,alpha=self.alpha,gaze_at_bag_verified=audit['gaze']['gaze_at_bag_verified'],support_hand_at_bag_verified=audit['support_hand_at_bag_verified'],
            item_air_pose_verified=math.isfinite(gap) and gap>=AIR_GAP_MIN_M,item_visual_min_world=minimum.tolist(),item_visual_max_world=maximum.tolist(),
            bag_visual_top_y=float(baghi[1]),item_bag_vertical_gap_m=gap,body_and_support_static_verified=body,
            controlled_lowering_verified=native['static_hold_verified'] and body and audit['packing_work_pose_fit'],lowering_completed_verified=self.alpha>=1.-1e-9,
            gaze=audit['gaze'],pose_audit=audit,physical_contact_validated=False)


def create_visual_pose(world,bag,targets):
    """One fixed-body air pose, head aim and one planned left-arm endpoint/path."""
    from .native_family_pose import set_seated_pose,_joint_groups,_solve_fk,_arm_groups
    from .native_family_livingroom import native_pose_snapshot,compare_native_pose
    w,np=world,world.np;clock=float(w.sim.get_world_time());target=np.asarray(targets['air'])
    yaw=math.atan2(-float(target[2]-w.seat_world[2]),float(target[0]-w.seat_world[0]))
    base=set_seated_pose(w.env,1,w.seat_world,target,hand_targets=[target,np.asarray(targets['rim'])],facing_yaw=yaw,floor_y=w.floor_y,urdf_path=w.runtime['humanoid_urdf'])
    pose=VisualSeatedPose();pose.__dict__.update(base.__dict__);pose.joints=list(base.joints)
    pose.world,pose.bag,pose.targets,pose.alpha=w,bag,deepcopy(targets),0.
    pose.fixed_transforms={name:np.asarray(value,dtype=float).copy() for name,value in [('root',pose.human.sim_obj.transformation),('offset',pose.human.offset_transform),('base',pose.human.base_transformation)]}
    pose.face_axis=facial_axis_from_urdf(w.runtime['humanoid_urdf'])
    required=('neck','head','left_eye_smplhf','right_eye_smplhf')
    if any(n not in pose.names for n in required):raise RuntimeError('Actual native neck/head/eye FK landmarks unavailable')
    refine_seated_bilateral(pose)
    apply_left_mild_curl(pose)
    # Aim only neck/head. The same authored facial-forward proxy is actuated and
    # measured; the 27-degree-up head->eye vector remains diagnostic only.
    head_groups=_joint_groups(pose.human,[pose.names['neck'],pose.names['head']])
    pre_gaze=native_pose_snapshot(pose.human)
    initial=pose.gaze_audit();eye=np.asarray(initial['eye_mid_world']);desired=np.asarray(targets['gaze'])-eye;desired/=np.linalg.norm(desired)
    head_fit=_solve_fk(pose,head_groups,lambda:np.asarray(pose.gaze_audit()['face_forward_world']),desired,iterations=40,tolerance=.02)
    pose.left_groups=_arm_groups(pose.human,pose.names,'left');pose.air_joints=list(pose.joints);pose.air_native=native_pose_snapshot(pose.human)
    pose.lower_joints=list(pose.joints)
    masked=deepcopy(pose.air_native)
    for group in head_groups:
        start=group['start'];masked['joints'][start:start+4]=pre_gaze['joints'][start:start+4]
    non_head=compare_native_pose(pre_gaze,masked)
    air_audit=pose.audit();w.append_evidence('visual_pose_construction.jsonl',dict(stage='AIR_AND_RIM_GAZE_FIT',bag=bag,tick=w.tick,targets=targets,head_fit=head_fit,
        pre_gaze_native=pre_gaze,post_gaze_native=pose.air_native,non_head_joint_and_root_comparison=non_head,audit=air_audit))
    if not air_audit['packing_work_pose_fit'] or not non_head['static_hold_verified']:raise RuntimeError('R7 air/rim/gaze pose failed declared hand/seat/feet/gaze/non-head gates')
    if float(w.sim.get_world_time())!=clock:raise RuntimeError('Paused R7 pose construction advanced native time')
    return pose
