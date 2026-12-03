"""SDK-seeded anatomical palm/edge reach and full hand-frame attachment."""
import math
from copy import deepcopy


def object_matrix(w, point, yaw):
    q=w.mn.Quaternion.rotation(w.mn.Rad(yaw),w.mn.Vector3.y_axis())
    return w.mn.Matrix4.from_(q.to_matrix(),w.mn.Vector3(point))


def carry_object_matrix(w, key):
    from .workspace_facing_v9 import logical_heading
    from .workspace_seated_state_v4 import native_state
    heading=logical_heading(native_state(w));np=w.np
    forward=np.asarray([math.cos(heading),0.,-math.sin(heading)])
    if key!='laptop':
        # A small case need not be flipped 180 degrees while being lifted.
        # Preserve its real pickup rotation; later body turning transports it.
        m=w.mn.Matrix4(w.items[key].transformation)
        m.translation=w.mn.Vector3(np.asarray(w.actor(1).base_pos)+forward*.30+[0.,.95,0.])
        return m
    # The keyboard/front faces its carrier; the display hinge is farther away.
    front=-forward;yaw=math.atan2(float(front[0]),float(front[2]))
    point=np.asarray(w.actor(1).base_pos)+forward*.38+[0.,.95,0.]
    return object_matrix(w,point,yaw)


def palm_spec(w, pose, hand, grip, distal, normal):
    from .dinner_arm_pose_v9 import natural_palm_frame
    np=w.np;human=w.actor(1);side='left'if hand==0 else'right'
    frame=natural_palm_frame(human,side,urdf_path=w.runtime['humanoid_urdf'])
    E=human.ee_transform(hand);inv=E.inverted()
    local=np.asarray(inv.transform_point(w.mn.Vector3(frame['grip_world'])))
    local_d=np.asarray(inv.transform_vector(w.mn.Vector3(frame['distal_world'])))
    local_n=np.asarray(inv.transform_vector(w.mn.Vector3(frame['palmar_normal_world'])))
    d=np.asarray(distal,dtype=float);d/=np.linalg.norm(d)
    n=np.asarray(normal,dtype=float);n-=d*float(n@d);n/=np.linalg.norm(n)
    a=np.cross(n,d);local_a=np.cross(local_n,local_d)
    rotation=np.column_stack((d,a,n))@np.linalg.inv(np.column_stack((local_d,local_a,local_n)))
    target=np.asarray(grip)-rotation@local
    specs=[dict(local_point=local.tolist(),target_world=list(grip),weight=3.,tolerance_m=.025),
           dict(local_point=(local+.06*local_d).tolist(),target_world=(np.asarray(grip)+.06*d).tolist(),weight=2.,tolerance_m=.025),
           dict(local_point=(local+.06*local_n).tolist(),target_world=(np.asarray(grip)+.06*n).tolist(),weight=2.,tolerance_m=.025)]
    return target, specs


def plan_palm_reach(w, job, desired_object, phase, *, support_other=False):
    from .dinner_work_motion_v9 import _prepare,_raw_seed
    from .dinner_arm_pose_v9 import refine_natural_arms
    from .workspace_human_reach_v14 import validate_path
    from .workspace_seated_transport_v4 import retime_reach
    from .workspace_seated_state_v4 import PlanningSnapshot,sensor_nodes
    from .workspace_transitions import PlanningClock
    np=w.np;a=w.actor(1);key=job['key'];hand=w.HUMAN_CARRY_HAND;other=1-hand;clock=PlanningClock(w._plan_event)
    pins=sensor_nodes(w);saved=PlanningSnapshot(w);saved._sensor_node_keepalive=pins
    original=(list(a.sim_obj.joint_positions),w.mn.Matrix4(a.offset_transform),w.mn.Matrix4(a.base_transformation))
    original_ee=np.asarray(a.ee_transform(hand).translation).copy()
    anchor=w.human_grips[key]
    grip=np.asarray(desired_object.transform_point(w.mn.Vector3(anchor)))
    front=np.asarray(desired_object.transform_vector(w.mn.Vector3(0.,0.,1.)))
    up=np.asarray(desired_object.transform_vector(w.mn.Vector3(0.,1.,0.)))
    pose=None;plan=None;receipt=None
    try:
        # Original SDK body/arm samples precede the constrained refinement.
        pose=_prepare(w.env,grip.tolist(),1,face_target=False)
        pose.base=w.mn.Matrix4(original[2]);pose.apply()
        body_seed='original_SDK_bilateral_body_blend'
        if key!='laptop'and phase!='carry':
            # This is a single-hand case pickup. A bilateral-average torso
            # left the right elbow fully extended and the palm 2cm high in J.
            # Retain the SDK's original RIGHT-hand reach body instead; do not
            # move the admitted ground point or loosen the arm/fit guards.
            c=pose.controller;c.reset(pose.base);c.calculate_stop_pose()
            c.calculate_reach_pose(w.mn.Vector3(grip),index_hand=hand)
            pose.joints=list(c.joint_pose);pose.offset=w.mn.Matrix4(c.obj_transform_offset)
            pose._v9_body_seed=list(pose.joints);pose.apply()
            body_seed='original_SDK_active_right_hand_body'
        if phase=='carry':
            upright=job['upright_native']
            pose.offset=w.mn.Matrix4(np.asarray(upright['O']))
            pose.base=w.mn.Matrix4(np.asarray(upright['B']))
            pose._v9_body_seed=list(upright['q'])
            pose.joints=list(upright['q']);pose.apply()
        targets=[list(a.ee_transform(i).translation)for i in(0,1)];targets[hand]=grip.tolist()
        if support_other and key=='laptop':
            targets[other]=list(desired_object.transform_point(w.mn.Vector3(-anchor[0],anchor[1],anchor[2])))
        sdk_seed=_raw_seed(pose,targets)
        pinch_receipt=None
        if key!='laptop':
            from .workspace_keyboard_grip_v6 import authored_fingers,finger_values,open_fingers
            if phase=='withdraw':open_fingers(w,pose)
            elif job.get('finger_pose'):
                for index,value in job['finger_pose'].items():pose.joints[int(index)]=value
                pose.apply()
            else:pinch_receipt=authored_fingers(w,pose,key)
            sdk_seed=list(pose.joints)
        attachments={};ee_targets=[]
        for h in(0,1):
            if h==hand or support_other and key=='laptop':
                if key!='laptop':
                    if phase=='withdraw':
                        target=original_ee+np.asarray(desired_object.translation)-np.asarray(w.items[key].translation)
                        spec=[]
                    else:
                        from .workspace_keyboard_grip_v6 import attachment_specs
                        target,spec=attachment_specs(w,pose,desired_object,key)
                elif key=='laptop':
                    right=np.asarray(desired_object.transform_vector(w.mn.Vector3(1.,0.,0.)))
                    normal=-right if h==hand else right
                else:normal=-up
                if key=='laptop':target,spec=palm_spec(w,pose,h,targets[h],-front,normal)
                if h==hand and job.get('held') and 'hand_to_object'in job:
                    # Preserve the ACTUAL grasp calibration when lifting and
                    # lowering. Palm approximation alone cannot guarantee a
                    # level laptop or the same object pose at release.
                    H=job['hand_to_object'];target=np.asarray((desired_object@H.inverted()).translation)
                    spec=[dict(local_point=list(H.transform_point(w.mn.Vector3(p))),
                        target_world=list(desired_object.transform_point(w.mn.Vector3(p))),
                        weight=3.,tolerance_m=.008)for p in((0.,0.,0.),(.16,0.,0.),(0.,0.,.16))]
                    if key!='laptop'and phase=='carry':
                        # Mouse/keyboard cases may tilt naturally in transit.
                        # The task requires their final placement orientation,
                        # not a flat carried case. Fit its origin at the same
                        # 8mm tolerance; actual whole EE attachment stays intact.
                        target=np.asarray(desired_object.translation)-np.asarray(a.ee_transform(hand).rotation())@np.asarray(H.translation)
                        spec=spec[:1]
                if spec:attachments[h]=spec
                ee_targets.append(target.tolist())
            else:ee_targets.append(list(a.ee_transform(h).translation))
        receipt=refine_natural_arms(pose,ee_targets,seed_joints=sdk_seed,
            finger_modes={hand:'preserve'if key!='laptop'else'open',
                other:'open'if support_other else'preserve'},
            urdf_path=w.runtime['humanoid_urdf'],iterations=80,tolerance=.025,
            attachment_targets=attachments,strict=False)
        receipt['SDK_body_seed']=body_seed
        receipt['small_case_carry_orientation_free']=key!='laptop'and phase=='carry'
        if key!='laptop':receipt['authored_finger_pinch']=pinch_receipt or dict(reused_from_actual_grasp=bool(job.get('finger_pose')),opening_after_release=phase=='withdraw')
        w.write('human_anatomical_'+key+'_'+phase+'_latest.json',receipt)
        if not receipt.get('natural_arm_pose_valid'):
            try:
                views=w.capture_now()
                views['frames']['human'].save(w.out/'snapshots'/('failed_anatomical_'+key+'_'+phase+'_human.png'))
                w.render('failed_anatomical_'+key+'_'+phase,record=False)
            except Exception as capture_error:
                w.event('failed_pose_capture_error',error=repr(capture_error),primary='anatomical pose rejected')
            raise RuntimeError('Declared anatomical palm reach failed: '+key+'/'+phase)
        end=(list(a.sim_obj.joint_positions),w.mn.Matrix4(a.offset_transform),w.mn.Matrix4(a.base_transformation))
        offsets=[int(a.sim_obj.get_link_joint_pos_offset(i))for i in a.sim_obj.get_link_ids()if int(a.sim_obj.get_link_num_joint_pos(i))==4]
        plan=dict(kind='human',start=original,end=end,quaternion_offsets=offsets,
            endpoint_error_m=max(receipt['attachment_target_errors_m'],default=receipt['sides'][hand]['hand_target_error_m']),
            target=np.asarray(ee_targets[hand])if key!='laptop'else grip,index=0,item=key,phase=phase,
            previous_ee=np.asarray(original[2].translation).copy(),anatomical_receipt=receipt,active_hand=hand)
        if key!='laptop':plan['finger_seed']=finger_values(pose)
    finally:
        saved.restore(clock)
    plan['previous_ee']=np.asarray(a.ee_transform(hand).translation).copy()
    validate_path(w,plan);retime_reach(w,1,plan)
    w.event('anatomical_palm_path_planned',item=key,phase=phase,steps=plan['steps'],
        natural_arm_pose_valid=True,palm_errors_m=receipt['attachment_target_errors_m'],
        SDK_seed=True,object_pose_repair=False)
    return plan


def update_attached(w,key,job):
    np=w.np;a=w.actor(1);obj=w.items[key];gm=w.grasp(1)
    if not gm.is_grasped or int(gm.snap_idx)!=int(obj.object_id):raise RuntimeError('Lost actual same-ID human grasp')
    if job.get('carry_arm'):
        q=list(a.sim_obj.joint_positions)
        for i,v in job['carry_arm'].items():q[int(i)]=v
        a.set_joint_transform(q,a.offset_transform,a.base_transformation);a.update()
    previous=w.mn.Matrix4(obj.transformation)
    if gm.ee_index!=w.HUMAN_CARRY_HAND:raise RuntimeError('Native hand binding changed')
    target=a.ee_transform(w.HUMAN_CARRY_HAND)@job['hand_to_object']
    distance=float(np.linalg.norm(np.asarray(target.translation)-np.asarray(previous.translation)))
    relative=np.asarray(previous.rotation()).T@np.asarray(target.rotation())
    angle=math.acos(float(np.clip((np.trace(relative)-1.)/2.,-1.,1.)))
    if distance>.20 or angle>.16:raise RuntimeError('Actual attached object interval exceeds unchanged translation/bounded rotation')
    obj.transformation=target
    w.event('human_hand_frame_same_ID',item=key,native_id=int(obj.object_id),translation_delta_m=distance,
        rotation_delta_rad=angle,full_actual_EE_frame=True,object_pose_repair=False)


def grasp_edge(w,key,job):
    from .dinner_arm_pose_v9 import natural_palm_frame
    obj=w.items[key];a=w.actor(1);gm=w.grasp(1);np=w.np
    grip=obj.transformation.transform_point(w.mn.Vector3(w.human_grips[key]))
    hand=w.HUMAN_CARRY_HAND
    palm=natural_palm_frame(a,'right'if hand==1 else'left',urdf_path=w.runtime['humanoid_urdf'])['grip_world']
    error=float(np.linalg.norm(np.asarray(grip)-palm));limit=.035;finger_pose=None
    if key!='laptop':
        from .workspace_keyboard_grip_v6 import tip,targets_local,finger_values
        from types import SimpleNamespace
        proxy=SimpleNamespace(human=a,joints=list(a.sim_obj.joint_positions))
        errors=[float(np.linalg.norm(tip(w,proxy,name)-np.asarray(obj.transformation.transform_point(w.mn.Vector3(p)))))
            for name,p in zip(('right_index3','right_thumb3'),targets_local(w,key))]
        error=max(errors);limit=.008;finger_pose=finger_values(proxy)
    if error>limit or gm.is_grasped:raise RuntimeError('Actual palm/edge same-ID grasp precondition failed')
    old=w.mn.Matrix4(obj.transformation);gm.snap_to_obj(obj.object_id,force=True)
    forced=w.mn.Matrix4(obj.transformation);obj.transformation=old
    if not gm.is_grasped or int(gm.snap_idx)!=int(obj.object_id):raise RuntimeError('Native human grasp did not bind')
    job['hand_to_object']=a.ee_transform(hand).inverted()@old;job['held']=True
    if finger_pose is not None:job['finger_pose']=finger_pose
    w.flow.ack_grasp('human',key,int(obj.object_id),True)
    w.event('grasp_ACK',actor='human',item=key,native_id=int(obj.object_id),grasp_proxy_error_m=error,
        proxy_kind='URDF_index_thumb_box_ends'if key!='laptop'else'MCP_palm_landmark',
        palm_edge_error_m=error if key=='laptop'else None,
        force_snap_intermediate_delta_m=float(np.linalg.norm(np.asarray(forced.translation)-np.asarray(old.translation))),
        net_object_pose_change_m=0.,physical_finger_contact_validated=False)
