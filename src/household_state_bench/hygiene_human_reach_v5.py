"""One native authored reach seed, then the original bounded same-target FK.

Low-source transport needs a body posture, not a relaxed hand tolerance. Native
root-offset and all spherical joints enter/leave over the existing eight actual
control intervals. Skin/force/contact/foot planting are not validated.
"""
import math
from copy import deepcopy

from .hygiene_reference import CONTROLS,standing_visual_feet_valid
from .native_mesh_frames import native_rows

HUMAN_REACH_PROFILE='hygiene_native_transport_spine_care_v18'


def transport_fit_groups(human,names,bilateral=False):
    """The torso may bend for transport; pelvis/legs stay at the native seed.

    The pinned humanoid's spine chain is above its pelvis and outside both foot
    branches. Low basket placement must not be limited to a straight torso and
    arm length. Standing care deliberately retains its separate arm-only fit.
    """
    from .native_family_pose import _arm_groups,_joint_groups
    required=('spine1','spine2','spine3')
    if any(name not in names for name in required):raise ValueError('Exact native three-spine chain required')
    groups=_joint_groups(human,[names[name] for name in required])+_arm_groups(human,names,'left')
    if bilateral:groups+=_arm_groups(human,names,'right')
    return groups


def side_proxy_minima(feet):
    result={}
    for side in ('left','right'):
        rows=[r for r in feet if side in r['link']]
        if not rows:raise ValueError('Both actual native foot-proxy sides required')
        for row in rows:
            low,high=row['min_world'],row['max_world']
            if len(low)!=3 or len(high)!=3 or not all(math.isfinite(float(v)) for v in low+high) or any(a>b for a,b in zip(low,high)):
                raise ValueError('Finite ordered native foot-proxy bounds required')
        result[side]=min(float(r['min_world'][1]) for r in rows)
    return result


def transition_proxy_envelope(start_feet,end_feet,floor):
    floor=float(floor)
    if not math.isfinite(floor):raise ValueError('Actual finite ground-reference height required')
    first,last=side_proxy_minima(start_feet),side_proxy_minima(end_feet)
    lower=floor-.005
    if any(value<lower for value in list(first.values())+list(last.values())):raise RuntimeError('Authored transition endpoint proxy penetrates original lower bound')
    return dict(lower_y=lower,upper_y={s:max(first[s],last[s],floor+.04) for s in first},
        start_min_y=first,end_min_y=last,ground_reference_y=floor,
        original_start_static_standing_gate=standing_visual_feet_valid(start_feet,floor),
        original_end_static_standing_gate=standing_visual_feet_valid(end_feet,floor),
        upper_numeric_readback_tolerance_m=1e-5,physical_footplant_validated=False,
        scope='Transition endpoint proxy envelope, not a static standing or skin-contact assertion')


def require_transition_proxy(feet,envelope):
    current=side_proxy_minima(feet)
    for side,value in current.items():
        if value<envelope['lower_y'] or value>envelope['upper_y'][side]+envelope['upper_numeric_readback_tolerance_m']:
            raise RuntimeError('Actual transition foot proxy outside fixed start/end envelope')
    return current


def seed_hand_target(actual_hand,actual_measure,target,bilateral=False):
    """Convert the same transfer objective into its one EE seed position.

    A held rigid object's three-point placement objective determines one rigid
    transform, not a new target. A tip objective translates the current EE by
    the tip displacement. Bilateral work seeds left hand, then fits both hands.
    """
    import numpy as np
    hand=np.asarray(actual_hand,dtype=float);a=np.asarray(actual_measure,dtype=float).reshape(-1,3);b=np.asarray(target,dtype=float).reshape(-1,3)
    if hand.shape!=(3,) or a.shape!=b.shape or not np.isfinite(np.r_[hand,a.reshape(-1),b.reshape(-1)]).all():raise ValueError('Finite same-shaped native transfer objective required')
    if bilateral:return b[0].copy()
    if len(a)==1:return hand+(b[0]-a[0])
    if len(a)!=3:raise ValueError('Only one-point or original rigid three-point transfer objective supported')
    if np.linalg.matrix_rank(a-a.mean(axis=0),tol=1e-8)<2:raise ValueError('Original noncollinear rigid placement markers required')
    ca,cb=a.mean(axis=0),b.mean(axis=0);U,unused,Vt=np.linalg.svd((a-ca).T@(b-cb));R=Vt.T@U.T
    if np.linalg.det(R)<0:Vt[-1]*=-1;R=Vt.T@U.T
    if np.max(np.linalg.norm(((R@(a-ca).T).T+cb)-b,axis=1))>1e-5:raise ValueError('Placement objective is not one unchanged rigid tool')
    return R@(hand-ca)+cb


class HygieneHumanReachV5:
    def _human_pose_measurement(self,target):
        from .native_family_pose import _named_links,_link_position,_feet_geometry,_urdf_visual_boxes
        w=self.w;human=w.actor(1);names=_named_links(human)
        return dict(tick=w.tick,native_time_seconds=float(w.sim.get_world_time()),target=w.np.asarray(target).tolist(),
            hands_world=[list(human.ee_transform(i).translation) for i in (0,1)],
            ee_link_metadata=[dict(index=i,link=int(link),name=human.sim_obj.get_link_name(int(link))) for i,link in enumerate(human.params.ee_links)],
            shoulder_world={k:_link_position(human,v).tolist() for k,v in names.items() if 'shoulder' in k or 'collar' in k},
            root=native_rows(human.sim_obj.transformation),base=native_rows(human.base_transformation),offset=native_rows(human.offset_transform),
            actual_grasp_ids={str(uid):int(w.grasp(uid).snap_idx) if w.grasp(uid).is_grasped else None for uid in (0,1)},
            owned_tool_poses={item:dict(native_id=int(w.items[item].object_id),body=native_rows(w.items[item].transformation)) for item,unused in self.attachments.values()},
            feet=_feet_geometry(human,names,_urdf_visual_boxes(w.runtime['humanoid_urdf'])),physical_foot_contact=False)

    def _reach_record(self,row):
        if not hasattr(self,'human_reach_records'):self.human_reach_records=[]
        saved=deepcopy(row);self.human_reach_records.append(saved)
        self.w.write('human_reach_pose_records.json',self.human_reach_records)
        return saved

    def human_fit(self,target,measure=None,bilateral=False):
        from .hygiene_gestures import GesturePose
        from .native_family_pose import _named_links,_solve_fk
        w,np=self.w,self.w.np;human=w.actor(1);pose=GesturePose(w);clock=float(w.sim.get_world_time())
        measure=measure or (lambda:np.asarray(human.ee_transform(0).translation,dtype=float))
        groups=transport_fit_groups(human,_named_links(human),bilateral)
        # These are the exact fields changed/rebound by the pinned reset,
        # calculate_stop_pose and calculate_reach_pose source; restore aliases.
        saved={k:getattr(self.walk,k) for k in ('obj_transform_offset','obj_transform_base','joint_pose','prev_orientation')}
        record=dict(profile=HUMAN_REACH_PROFILE,stage='ORIGINAL',original=self._human_pose_measurement(target),seed_calls=0)
        self._reach_record(record)
        try:
            if self.walk._hand_names[0]!='left_hand' or self.walk.hand_processed_data.get('left_hand') is None:raise RuntimeError('Pinned native left-hand reach motion required; no manual fallback')
            seed=seed_hand_target(human.ee_transform(0).translation,measure(),target,bilateral)
            record['seed_EE_target_world']=seed.tolist()
            self.walk.reset(w.mn.Matrix4(pose.base));self.walk.calculate_stop_pose()
            self.walk.calculate_reach_pose(w.mn.Vector3(seed),index_hand=0)
            record['seed_calls']=1
            pose.joints=list(self.walk.joint_pose);pose.offset=w.mn.Matrix4(self.walk.obj_transform_offset);pose.base=w.mn.Matrix4(self.walk.obj_transform_base);pose.apply();self.sync_held()
            record.update(stage='NATIVE_MOCAP_SEED',seed=self._human_pose_measurement(target));self._reach_record(dict(record))
            fit=_solve_fk(pose,groups,measure,target,iterations=CONTROLS['ik_iterations'],tolerance=.012)
            actual=np.asarray(measure(),dtype=float);error=float(np.max(np.linalg.norm((actual-np.asarray(target)).reshape(-1,3),axis=1)))
            record.update(stage='REFINED',fit=fit,error_m=error,refined=self._human_pose_measurement(target));self._reach_record(dict(record))
            self.pose_records.append(dict(tick=w.tick,fit=fit,error_m=error,profile=HUMAN_REACH_PROFILE))
            if not math.isfinite(error) or error>CONTROLS['fit_tolerance_m']:raise RuntimeError('Native mocap-seeded same-target human FK fit failed')
            if float(w.sim.get_world_time())!=clock:raise RuntimeError('Hypothetical native reach fitting advanced time')
            return pose
        except BaseException as error:
            record.update(stage='FAILED_BEFORE_RESTORE',error=repr(error))
            try:record['failed_actual']=self._human_pose_measurement(target)
            except BaseException as read_error:record['failure_measurement_error']=repr(read_error)
            try:self._reach_record(dict(record))
            except BaseException as log_error:w.events.append(dict(kind='human_reach_failure_logging_error',error=repr(log_error),primary_error=repr(error)))
            pose.restore();self.sync_held()
            raise
        finally:
            for key,value in saved.items():setattr(self.walk,key,value)
            if any(getattr(self.walk,key) is not value for key,value in saved.items()):raise RuntimeError('Authored reach controller alias restore failed')

    def _body_transition(self,pose,end_joints,end_offset,end_base,label):
        from .workspace_transitions import rigid,rotation_quaternion,rotation_matrix,slerp
        from .native_family_pose import _named_links,_feet_geometry,_urdf_visual_boxes
        w,np=self.w,self.w.np;human=w.actor(1)
        start=np.asarray(pose.original[0],dtype=float);end=np.asarray(end_joints,dtype=float)
        O0,O1=rigid(native_rows(pose.original[1])),rigid(native_rows(end_offset));B0,B1=rigid(native_rows(pose.original[2])),rigid(native_rows(end_base))
        if np.max(np.abs(B0-B1))>1e-5:raise RuntimeError('Authored reach may not move its fixed base/ground anchor')
        groups=[]
        for link in human.sim_obj.get_link_ids():
            count=int(human.sim_obj.get_link_num_joint_pos(link));offset=int(human.sim_obj.get_link_joint_pos_offset(link))
            if count==4:groups.append(offset)
            elif count and not np.array_equal(start[offset:offset+count],end[offset:offset+count]):raise RuntimeError('Unsupported nonspherical authored motion joint')
        names=_named_links(human);urdf=_urdf_visual_boxes(w.runtime['humanoid_urdf']);floor=w.floor_at(human.base_pos)
        first_feet=_feet_geometry(human,names,urdf);clock=float(w.sim.get_world_time())
        endpoint_record=dict(stage='HYPOTHETICAL_TRANSITION_ENDPOINT_PROXIES',label=label,start_feet=first_feet,measured_floor_y=floor)
        try:
            # One measurement of the already declared endpoint, never a new
            # pose candidate/height correction or an additional FK solve.
            pose.joints=end.tolist();pose.offset=w.mn.Matrix4(end_offset);pose.base=w.mn.Matrix4(end_base);pose.apply();self.sync_held()
            last_feet=_feet_geometry(human,names,urdf);endpoint_record['end_feet']=last_feet
            self._reach_record(endpoint_record)
            envelope=transition_proxy_envelope(first_feet,last_feet,floor)
            if float(w.sim.get_world_time())!=clock:raise RuntimeError('Paused endpoint proxy measurement advanced time')
        except BaseException as failure:
            endpoint_record['error_before_restore']=repr(failure)
            self._reach_record(endpoint_record)
            raise
        finally:pose.restore();self.sync_held()
        self._reach_record(dict(stage='FIXED_TRANSITION_PROXY_ENVELOPE',label=label,envelope=envelope))
        qa,qb=rotation_quaternion(O0),rotation_quaternion(O1)
        qa,qb=qa/np.linalg.norm(qa),qb/np.linalg.norm(qb)
        for frame in range(1,CONTROLS['reach_ticks']+1):
            u=frame/CONTROLS['reach_ticks'];values=start.copy()
            for offset in groups:values[offset:offset+4]=slerp(start[offset:offset+4],end[offset:offset+4],u)
            q=slerp(qa,qb,u);q=q/np.linalg.norm(q)
            O=np.eye(4);O[:3,:3]=rotation_matrix(q);O[:3,3]=O0[:3,3]*(1-u)+O1[:3,3]*u
            pose.joints=values.tolist();pose.offset=w.mn.Matrix4([[O[r,c] for r in range(4)] for c in range(4)]);pose.base=w.mn.Matrix4(end_base);pose.apply();self.sync_held()
            before=self._human_pose_measurement([]);feet=_feet_geometry(human,names,urdf)
            row=dict(stage=label,frame=frame,frames=CONTROLS['reach_ticks'],before=before,measured_floor_y=floor,feet=feet,transition_proxy_envelope=envelope)
            row=self._reach_record(row)
            require_transition_proxy(feet,envelope)
            yield
            self.sync_held();row['after_actual_interval']=self._human_pose_measurement([]);self.w.write('human_reach_pose_records.json',self.human_reach_records)
            require_transition_proxy(_feet_geometry(human,names,urdf),envelope)

    def reach(self,uid,target,measure=None,bilateral=False):
        if uid!=1:
            yield from super().reach(uid,target,measure,bilateral);return
        w,np=self.w,self.w.np;pose=self.human_fit(target,measure,bilateral)
        end=(list(pose.joints),w.mn.Matrix4(pose.offset),w.mn.Matrix4(pose.base));pose.restore();self.sync_held()
        yield from self._body_transition(pose,*end,'ENTER_NATIVE_REACH')
        actual=np.asarray(measure() if measure else w.actor(1).ee_transform(0).translation,dtype=float)
        error=float(np.max(np.linalg.norm((actual-np.asarray(target)).reshape(-1,3),axis=1)))
        self._reach_record(dict(stage='ACTUAL_REACH_ENDPOINT',target=np.asarray(target).tolist(),actual=actual.tolist(),error_m=error))
        if not math.isfinite(error) or error>CONTROLS['fit_tolerance_m']:raise RuntimeError('Actual authored human reach failed original same-target fit gate')
        self._human_authored_posture_active=True

    def return_to_standing(self):
        from .hygiene_gestures import GesturePose
        if not getattr(self,'_human_authored_posture_active',False):return
        w=self.w;pose=GesturePose(w)
        saved={k:getattr(self.walk,k) for k in ('obj_transform_offset','obj_transform_base','joint_pose','prev_orientation')}
        try:
            self.walk.reset(w.mn.Matrix4(pose.base));self.walk.calculate_stop_pose()
            end=(list(self.walk.joint_pose),w.mn.Matrix4(self.walk.obj_transform_offset),w.mn.Matrix4(self.walk.obj_transform_base))
        finally:
            for key,value in saved.items():setattr(self.walk,key,value)
        yield from self._body_transition(pose,*end,'EXIT_NATIVE_REACH_TO_STANDING')
        self._human_authored_posture_active=False
