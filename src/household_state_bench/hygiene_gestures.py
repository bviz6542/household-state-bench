"""Bounded task-owned, native-FK gesture paths; no medical/contact claim."""
import math


def validate_motion_rows(rows,tolerance):
    """Recompute motion from recorded native points; a timer/flag cannot pass."""
    def flat(value):
        result=[]
        for v in value:
            result.extend(flat(v) if isinstance(v,(list,tuple)) else [float(v)])
        if not all(math.isfinite(x) for x in result):raise ValueError('Nonfinite actual motion sample')
        return result
    if len(rows)<3:raise ValueError('At least three actual native motion samples required')
    points=[flat(r['hands_world']) for r in rows]
    length=sum(math.sqrt(sum((a-b)**2 for a,b in zip(p,q))) for p,q in zip(points,points[1:]))
    if length<=.005:raise ValueError('Measured native hands are static; no work completion')
    errors=[]
    for row in rows:
        a,t=flat(row['actual']),flat(row['target'])
        if len(a)!=len(t) or len(a)%3:raise ValueError('Actual/target shape mismatch')
        errors.extend(math.sqrt(sum((a[i+j]-t[i+j])**2 for j in range(3))) for i in range(0,len(a),3))
    maximum=max(errors)
    if maximum>tolerance:raise ValueError('Actual native motion exceeds declared tolerance')
    return dict(hand_path_length_m=length,max_target_error_m=maximum,nonstatic_gate_pass=True)


def audit_pose_restore(pose,before):
    np=pose.world.np;after=None;differences={};error=None;restored=False
    try:
        pose.restore();after=pose.snapshot()
        for key in before:
            a,b=np.asarray(before[key]),np.asarray(after[key])
            if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise RuntimeError('Nonfinite/mismatched restore array: '+key)
            differences[key]=float(np.max(np.abs(a-b)))
        restored=bool(differences) and all(value<=1e-5 for value in differences.values())
    except BaseException as failure:error=repr(failure)
    return dict(before=before,after=after,max_abs_difference=differences,restore_verified=restored,error=error)


class GesturePose:
    def __init__(self, world):
        self.world=world;self.human=world.actor(1)
        self.original=(list(self.human.sim_obj.joint_positions),world.mn.Matrix4(self.human.offset_transform),
                       world.mn.Matrix4(self.human.base_transformation))
        self.joints,self.offset,self.base=self.original;self.joints=list(self.joints)
    def apply(self):
        self.human.set_joint_transform(list(self.joints),self.offset,self.base);self.human.update()
    def restore(self):
        self.human.set_joint_transform(*self.original);self.human.update()

    def snapshot(self):
        np=self.world.np
        return dict(joints=np.asarray(self.human.sim_obj.joint_positions).tolist(),
                    offset=np.asarray(self.human.offset_transform).tolist(),base=np.asarray(self.human.base_transformation).tolist(),
                    articulated_transform=np.asarray(self.human.sim_obj.transformation).tolist())


def component_gesture(world, phase, *, samples=16, tolerance=.025):
    """Exercise one measured work path, initially staged tools, no workflow commit.

    Held tools retain an explicit EE-local rigid attachment calibrated at actual
    same-ID acquisition. This is kinematic force-grasp, not oral/skin contact.
    """
    from .native_family_pose import (_named_links,_arm_groups,_solve_fk,_feet_geometry,_urdf_visual_boxes)
    np,mn=world.np,world.mn;human=world.actor(1);pose=GesturePose(world)
    names=_named_links(human);groups=_arm_groups(human,names,'left')
    tool={'toothpaste_dispense':'toothpaste','brush_strokes':'toothbrush','rinse':'rinse_cup',
          'cleanser_dispense':'face_cleanser','towel_dry':'face_towel','moisturizer_dispense':'moisturizer'}.get(phase)
    bilateral=phase in ('face_rub','lotion_rub')
    if bilateral:groups+=_arm_groups(human,names,'right')
    held=phase in ('toothpaste_dispense','brush_strokes','rinse','towel_dry')
    if phase not in ('toothpaste_dispense','brush_strokes','rinse','cleanser_dispense','face_rub','towel_dry','moisturizer_dispense','lotion_rub'):
        raise ValueError('Unknown hygiene gesture')
    gm=world.grasp(1);obj=world.items.get(tool);attachment=None
    urdf=_urdf_visual_boxes(world.runtime['humanoid_urdf'])
    rows=[];previous=None;length=0.;original_transform=None;original_pose=pose.snapshot()
    def hand(index=0):return np.asarray(human.ee_transform(index).translation,dtype=float)
    def solve(target, measure):
        fit=_solve_fk(pose,groups,measure,target,iterations=70,tolerance=min(.003,tolerance/4))
        actual=np.asarray(measure(),dtype=float)
        if np.max(np.linalg.norm((actual-np.asarray(target)).reshape(-1,3),axis=1))>tolerance:
            world.events.append(dict(kind='gesture_fit_failure',phase=phase,fit=fit,target=np.asarray(target).tolist(),actual=actual.tolist()))
            raise RuntimeError('Hygiene actual native hand/tool fit failed: '+phase)
        return actual
    def sync_tool():
        if not held or attachment is None:return
        if not gm.is_grasped or int(gm.snap_idx)!=int(obj.object_id):raise RuntimeError('Gesture lost same-ID grasp')
        obj.transformation=human.ee_transform(0)@attachment
    def tip():
        sync_tool()
        return np.asarray(obj.transformation.transform_point(mn.Vector3(world.rows[tool]['tip_local_m'])),dtype=float)
    try:
        if held:
            if gm.is_grasped:raise RuntimeError('Human grasp manager occupied')
            original_transform=mn.Matrix4(obj.transformation)
            grip=world.rows[tool]['grip_local_m']
            target=np.asarray(obj.transformation.transform_point(mn.Vector3(grip)),dtype=float)
            solve(target,hand)
            gm.snap_to_obj(obj.object_id,force=True)
            if not gm.is_grasped or int(gm.snap_idx)!=int(obj.object_id):raise RuntimeError('Native same-ID grasp missing')
            # Restore actual acquired pose after force-grasp's automatic attachment;
            # this transform is an explicit kinematic attachment, never hidden transport.
            obj.transformation=original_transform
            attachment=human.ee_transform(0).inverted()@obj.transformation
            world.events.append(dict(kind='component_native_grasp_ack',phase=phase,item=tool,native_id=int(obj.object_id),
                acquisition_hand_error_m=float(np.linalg.norm(hand()-target)),force_grasp=True,physical_contact_validated=False))
        yaw=float(human.base_rot);forward=np.asarray([math.cos(yaw),0,-math.sin(yaw)]);right=np.cross(forward,[0,1,0])
        head=world.head_point();mouth=head+forward*.10+np.asarray([0,-.065,0])
        for i in range(samples):
            u=i/(samples-1);wave=math.sin(2*math.pi*3*u)
            if phase=='brush_strokes':target=mouth+right*.018*wave;measure=tip
            elif phase=='rinse':target=mouth+forward*.035+np.asarray([0,-.03+.02*wave,0]);measure=tip
            elif phase=='toothpaste_dispense':
                brush=world.items['toothbrush'];point=brush.transformation.transform_point(mn.Vector3(world.rows['toothbrush']['tip_local_m']))
                target=np.asarray(point)+np.asarray([0,.02+.008*wave,0]);measure=tip
            elif phase in ('cleanser_dispense','moisturizer_dispense'):
                point=obj.transformation.transform_point(mn.Vector3(world.rows[tool]['tip_local_m']))
                target=np.asarray(point)+np.asarray([0,.015+.01*wave,0]);measure=hand
            elif phase=='towel_dry':target=head+forward*.12+right*.045*wave+np.asarray([0,-.045+.025*math.sin(2*math.pi*u),0]);measure=tip
            else:
                center=head+forward*.10+np.asarray([0,-.025,0])
                target=np.concatenate([center-right*.06+np.asarray([0,.025*wave,0]),center+right*.06+np.asarray([0,-.025*wave,0])])
                measure=lambda:np.concatenate([hand(0),hand(1)])
            actual=solve(target,measure);sync_tool()
            actual_hands=np.concatenate([hand(0),hand(1)])
            if previous is not None:length+=float(np.linalg.norm(actual_hands-previous))
            previous=actual_hands.copy()
            feet=_feet_geometry(human,names,urdf)
            if not feet or min(x['min_world'][1] for x in feet)<world.floor_y-.005:
                raise RuntimeError('Hygiene foot skeleton visual penetrates floor or unavailable')
            world.step();sync_tool()
            rows.append(dict(tick=world.tick,native_time_seconds=float(world.sim.get_world_time()),
                target=np.asarray(target).tolist(),actual=np.asarray(measure()).tolist(),hands_world=[hand(0).tolist(),hand(1).tolist()],
                feet=feet,native_id=int(obj.object_id) if tool else None,same_id_held=bool(held and gm.is_grasped),
                root_transform=np.asarray(human.base_transformation).tolist()))
            world.capture_frame(phase=phase)
        if held:
            # Move same held object back by actual IK path before release. No pose teleport.
            original_tip=original_transform.transform_point(mn.Vector3(world.rows[tool]['tip_local_m']))
            start=tip().copy()
            for u in (.25,.5,.75,1.):
                solve(start*(1-u)+np.asarray(original_tip)*u,tip);sync_tool();world.step();sync_tool();world.capture_frame(phase='return_component_tool')
            gm.desnap(force=True)
            if gm.is_grasped:raise RuntimeError('Component release failed')
            world.events.append(dict(kind='component_native_release_ack',item=tool,native_id=int(obj.object_id),
                 support_verified=world.supported(tool,world.initial_supports[tool])))
            if not world.supported(tool,world.initial_supports[tool]):raise RuntimeError('Component tool not on declared actual support after release')
        metrics=validate_motion_rows(rows,tolerance)
        result=dict(phase=phase,samples=len(rows),declared_tolerance_m=tolerance,**metrics,
                    trajectory_complete=True,work_pose_valid=True,rows=rows,
                    gesture_component_only=True,workflow_committed=False,
                    contact_fluid_medical_cleanliness_validated=False)
        world.write('gesture_'+phase+'.json',result)
        return result
    except BaseException:
        world.write('gesture_'+phase+'_partial.json',dict(phase=phase,rows=rows,trajectory_complete=False))
        raise
    finally:
        # Restoring the input pose is cleanup, never a completed work/transport event.
        restoration=audit_pose_restore(pose,original_pose)
        world.write('gesture_'+phase+'_restore.json',restoration)
        if not restoration['restore_verified']:raise RuntimeError('Gesture input-pose restore numeric audit failed')
