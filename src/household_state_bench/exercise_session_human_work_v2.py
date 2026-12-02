"""Current native human exercise work, driven one external control tick at a time.

Import is CPU-only. This mixin never steps a simulator, changes a source task,
relocates a released prop, resets a held pose, or supplies private scheduling to
the model. Every acknowledgement follows current FK/ownership/support reads.
"""
import math

from .exercise_motion import quaternion_slerp_xyzw, transform_points, rigid_inverse
from .exercise_reference_v2 import due_deadlift_source_index, native_phase_fraction, human_held_pose_command
from .exercise_session_motion_v2 import WORK_DURATIONS, sample_authored_work, work_frame
from .exercise_session_workflow_v2 import EXERCISES, EQUIPMENT, RECOVERY_ITEM, STAGING
from .exercise_workflow_v2 import ExerciseWorkflowV2


def json_ready(value):
    if hasattr(value,'tolist'):return json_ready(value.tolist())
    if isinstance(value,dict):return {k:json_ready(v)for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [json_ready(v)for v in value]
    return value


def qualified_unit_metrics(packets,kind,start,end,native_id):
    """Require measured excursion/return and coverage, beyond target flags."""
    import numpy as np
    if not packets:raise ValueError('No qualified native unit samples')
    times=np.asarray([p['qualified_elapsed_seconds']for p in packets],dtype=float)
    if not np.isfinite(times).all()or times[0]>start+.15 or times[-1]<end-1e-8 or np.any(np.diff(times)<-1e-8)or max(np.diff(times),default=0.)>.16:
        raise ValueError('Qualified unit path has missing or reordered control samples')
    if len(packets)<math.ceil((end-start)/.16):raise ValueError('Too few actual unit samples')
    for packet in packets:
        row=packet['audit']
        if not(row.get('native_pose_verified')is True and row.get('feet_verified')is True and
            row.get('transverse_pose_verified')is True and row.get('head_facing',{}).get('verified')is True):
            raise ValueError('Rejected actual unit pose')
        if kind!='YogaSequence'and(packet.get('actual_manager_snap_idx')!=native_id or packet.get('actual_holder')!='human'):
            raise ValueError('Unit sample lacks exact actual native ownership')
    hands=np.asarray([p['actual_hands_world']for p in packets]);pelvis=np.asarray([p['actual_pelvis_world']for p in packets])
    if hands.shape!=(len(packets),2,3)or pelvis.shape!=(len(packets),3)or not np.isfinite(np.r_[hands.reshape(-1),pelvis.reshape(-1)]).all():
        raise ValueError('Actual unit hand/pelvis measurements unavailable')
    path=float(np.linalg.norm(np.diff(hands[:,0,:],axis=0),axis=1).sum())
    excursion=float(max(np.linalg.norm(hands[:,0,:]-hands[0,0,:],axis=1)))
    returns=float(np.linalg.norm(hands[-1,0,:]-hands[0,0,:]))
    vertical=float(np.ptp(pelvis[:,1]))
    phases={p['authored_sample']['phase']for p in packets}
    if kind=='ArmCurl'and not(path>=.35 and excursion>=.18 and returns<=.14 and {'curl_raise','curl_lower'}<=phases):
        raise ValueError('Measured curl does not show a complete raise/lower/return')
    if kind=='GobletSquat'and not(vertical>=.10 and np.linalg.norm(pelvis[-1]-pelvis[0])<=.10 and {'squat_lower','squat_rise'}<=phases):
        raise ValueError('Measured squat does not show lower/rise/return')
    if kind=='YogaSequence'and not(path>=.10 and excursion>=.08):
        raise ValueError('Measured yoga segment does not show its authored movement')
    return dict(qualified_start=float(times[0]),qualified_end=float(times[-1]),actual_samples=len(packets),
        maximum_qualified_sample_gap_s=float(max(np.diff(times),default=0.)),left_hand_path_length_m=path,
        left_hand_excursion_m=excursion,left_hand_return_error_m=returns,actual_pelvis_vertical_excursion_m=vertical,
        source_phases=sorted(phases),native_ownership_checked=kind!='YogaSequence',
        force_or_biomechanics_validated=False)


def smooth_fraction(now, started, duration=.8):
    alpha=native_phase_fraction(float(now)-float(started),duration)
    return alpha,alpha*alpha*(3.-2.*alpha)


def matrix_quaternion_xyzw(rotation):
    """Convert a declared proper command rotation, never repair a readback."""
    import numpy as np
    r=np.asarray(rotation,dtype=float)
    if r.shape!=(3,3)or not np.isfinite(r).all()or not np.allclose(r.T@r,np.eye(3),atol=1e-7)or abs(np.linalg.det(r)-1.)>1e-7:
        raise ValueError('Explicit proper commanded rotation required')
    trace=float(np.trace(r))
    if trace>0:
        s=math.sqrt(trace+1.)*2.;q=[(r[2,1]-r[1,2])/s,(r[0,2]-r[2,0])/s,(r[1,0]-r[0,1])/s,.25*s]
    else:
        i=int(np.argmax(np.diag(r)));j=(i+1)%3;k=(i+2)%3
        s=math.sqrt(1.+r[i,i]-r[j,j]-r[k,k])*2.;q=[0.,0.,0.,0.]
        q[i]=.25*s;q[j]=(r[j,i]+r[i,j])/s;q[k]=(r[k,i]+r[i,k])/s;q[3]=(r[k,j]-r[j,k])/s
    return [float(v)for v in q]


def tool_body_rotation(key,forward,tool_axis,body_from_mesh):
    """Declared source axes mapped through the preserved actual source/body map."""
    import numpy as np
    frame=work_frame(forward);right,up=frame['right'],frame['up']
    if key=='kettlebell':
        # Baked source is upside-down in its identity scene; the explicit
        # upright source pose has -Y up. Its handle X lies across both hands.
        x,y=right,-up
    elif key=='dumbbell':x,y=right,up
    else:
        y=np.asarray(tool_axis,dtype=float)
        if y.shape!=(3,)or not np.isfinite(y).all()or abs(float(np.linalg.norm(y))-1.)>1e-7:
            raise ValueError('Unit declared tool axis required')
        x=right-y*float(np.dot(right,y));x=x/np.linalg.norm(x)
    source=np.column_stack((x,y,np.cross(x,y)))
    mapping=np.asarray(body_from_mesh,dtype=float)
    if mapping.shape!=(4,4)or not np.isfinite(mapping).all()or not np.allclose(mapping[3],[0.,0.,0.,1.],atol=1e-7,rtol=0.)or not np.allclose(mapping[:3,:3].T@mapping[:3,:3],np.eye(3),atol=1e-7,rtol=0.)or abs(float(np.linalg.det(mapping[:3,:3]))-1.)>1e-7:
        raise ValueError('Measured rigid body-from-source map required')
    command=source@mapping[:3,:3].T
    return matrix_quaternion_xyzw(command)


class HumanWorkMixin:
    """Requires the task-owned runtime/World and NativeSessionFlowBridge APIs."""
    def begin_human_work(self,kind):
        self.require(self.human_job is None and kind in EXERCISES+tuple(RECOVERY_ITEM),
            'One known human work job at a time')
        target=self.w.layout['human_workstations'][kind]if kind!='Rest'else dict(
            position=[float(v)for v in self.w.actor(1).base_pos],yaw=float(self.w.actor(1).base_rot))
        route=self.route(1,target['position'])if kind!='Rest'else []
        self._work_sequence=getattr(self,'_work_sequence',0)+1
        self.human_job=dict(kind='session_work',work_kind=kind,phase='approach_work',
            key=EQUIPMENT.get(kind,RECOVERY_ITEM.get(kind)),target=target,route=route,
            serial=self._work_sequence,rows=[],unit_rows=[],units=0,pause_done=False,
            work_elapsed=0.,work_started=None,held_previous=None)
        self.human_state='session_work'
        self.event('human_current_work_approach',work=kind,private_reference_choice=True,
            future_schedule_in_public_input=False)
        return True

    def _work_evidence(self,job,**fields):
        row=dict(actor='human',object_id=job['key'],same_native_id=True,
            native_id=None if job['key']is None else int(self.w.items[job['key']].object_id))
        row.update(fields)
        return row

    def _fit_work_pose(self,job,hands,*,drop=0.,pitch=0.,head=(0.,0.,0.),elbows=None,qualified=False,sample=None):
        w=self.w
        row=job['pose'].fit_targets(hands,pelvis_drop=drop,torso_pitch=pitch,head_offset=head,
            elbow_targets=elbows,strict=False,label='session_'+job['work_kind']+'_'+job['phase'])
        packet=dict(tick=w.tick,native_seconds=self._clock(),work=job['work_kind'],phase=job['phase'],
            qualified_work_sample=qualified,actual_hands_world=self._hands().tolist(),audit=row,
            actual_native_joint_positions=[float(x)for x in w.actor(1).sim_obj.joint_positions])
        if sample is not None:
            packet['authored_sample']=json_ready(sample)
            packet['qualified_elapsed_seconds']=float(sample['elapsed'])
            packet['actual_pelvis_world']=row['actual_body_links_world']['pelvis']
            manager=w.grasp(1)
            packet['actual_manager_snap_idx']=int(manager.snap_idx)if manager.is_grasped else None
            packet['actual_holder']=w.holder(job['key'])if job['key']is not None else None
        self.work_rows.append(packet);job['rows'].append(packet)
        self._write_row('session_human_work_fit.jsonl',packet)
        self.require(row.get('native_pose_verified')is True and row.get('feet_verified')is True and
            row.get('transverse_pose_verified')is True and row.get('head_facing',{}).get('verified')is True,
            'Human current strict body/hand/feet/shoulder/head work fit failed')
        job['last_fit']=row;job['last_packet']=packet
        return row

    def _work_setup(self,job):
        w,kind,key=self.w,job['work_kind'],job['key']
        self.require(not w.grasp(1).is_grasped,'No stand/reset while holding a work object')
        if key is not None:
            state=self.flow.private_audit()['objects'][key]
            if state['zone']!=STAGING[key]or state['claim']is not None or state['held_by']is not None or state['use_lease']is not None:
                self.event('human_work_item_changed_during_actual_approach',object_id=key,work=kind)
                self.human_job=None;self.human_state='next';return
        w.stand();pose=self.session_pose(None if kind=='Rest'else kind)
        from .exercise_session_motion_v5 import PROFILE
        self.require(pose.profile==PROFILE,'Explicit fixed-spine-root V5 human motion required')
        job.update(pose=pose,start_hands=self._hands(),phase='initial_pose',phase_started=self._clock())
        w.write('session_work_%03d_initial_native_metadata.json'%job['serial'],pose.native_metadata)
        self._fit_work_pose(job,job['start_hands'])
        evidence=self._work_evidence(job,work_pose_verified=True,feet_verified=True)
        if key is not None:
            support=w.supported(key,STAGING[key]);self.require(support.get('verified')is True,'Work prop lacks current native support')
            if kind in ('DeadliftSet','YogaSequence'):
                # The source-specific driver/mat stance is qualified below;
                # do not pretend the generic .24/30 reach is its mechanism.
                self.require(w.frames[key]['operational_mapping_verified'],
                    'Source-specific current object mapping is unavailable')
                reach=dict(kind='UNCHANGED_SOURCE_RIG_OR_FIXED_MAT_STANCE',
                    actual_approach_error_m=float(w.np.linalg.norm(w.np.asarray(w.actor(1).base_pos)-w.np.asarray(job['target']['position']))))
                self.require(reach['actual_approach_error_m']<=.08,'Current source-specific work stance differs from declared approach')
            else:reach=self._work_pickup_reach_bound(job)
            evidence.update(supported=True,reachable=True)
            self._write_row('session_work_initial_support.jsonl',dict(tick=w.tick,work=kind,object_id=key,current_support=support,
                current_reach_bound=reach,reach_scope='CURRENT_ANATOMY_GEOMETRIC_BOUND_SUBSEQUENT_STRICT_FK_REQUIRED_NOT_AN_ORACLE'))
        if kind in EXERCISES:self.flow.begin_exercise(kind,evidence)
        else:self.flow.begin_recovery(kind,dict(evidence,recovery=kind))
        if kind=='DeadliftSet':
            verifier=ExerciseWorkflowV2();verifier.advance_clock(self._clock())
            verifier.begin_deadlift(dict(actor='human',object_id='barbell',supported=True,work_pose_verified=True,
                authored_mapping_consistent=w.frames['barbell']['operational_mapping_verified']))
            job.update(legacy_verifier=verifier,phase='deadlift_clock',clock_wait_started=self._clock(),previous_source_index=None)
            self.retarget=pose
        elif kind in ('YogaSequence','Rest'):
            job.update(phase='qualified_work',work_started=None,work_elapsed=0.)
        else:
            job.update(phase='reach_grasp',phase_started=self._clock(),start_hands=self._hands())

    def _semantic_work_contacts(self,job,body=None):
        w,np=self.w,self.w.np;key=job['key']
        centre=self.grip_local_body(key)
        if key=='kettlebell':
            offset=np.asarray(w.frames[key]['body_from_mesh_rows'])[:3,:3]@np.array([.052,0.,0.])
            local=np.asarray([centre-offset,centre+offset])
        else:local=np.asarray([centre])
        matrix=w.matrix_rows(w.items[key].transformation)if body is None else body
        return transform_points(matrix,local),local

    def _work_grasp_targets(self,job):
        targets=job['start_hands'].copy();contacts,_=self._semantic_work_contacts(job)
        if job['key']=='kettlebell':targets[:]=contacts
        else:targets[0]=contacts[0]
        return targets

    def _work_pickup_reach_bound(self,job):
        """Actual current bone lengths under the one declared torso command."""
        from .exercise_session_motion_v5 import work_body_targets,relative_chest_anatomy_targets
        np=self.w.np;pose=job['pose'];a=pose.anatomy;frame=work_frame(pose.work_forward)
        body=work_body_targets(a,pose.work_forward,pelvis_drop=.24,torso_pitch=math.radians(30))
        shoulders,_=relative_chest_anatomy_targets(a,body,pose.work_forward)
        targets=self._work_grasp_targets(job);rows=[]
        for i,side in enumerate(('left','right')):
            upper=float(np.linalg.norm(a[side+'_elbow']-a[side+'_shoulder']))
            lower=float(np.linalg.norm(a[side+'_wrist']-a[side+'_elbow'])+np.linalg.norm(pose.initial_hands[i]-a[side+'_wrist']))
            distance=float(np.linalg.norm(targets[i]-shoulders[side+'_shoulder']))
            self.require(abs(upper-lower)-1e-6<=distance<=upper+lower+1e-6,
                'Current actual anatomy cannot reach the declared work grip with the frozen torso profile')
            rows.append(dict(side=side,actual_upper_m=upper,actual_forearm_plus_EE_m=lower,target_distance_m=distance))
        return dict(kind='CURRENT_TWO_LINK_GEOMETRIC_BOUND_NOT_NATIVE_FK',pelvis_drop_m=.24,pitch_degrees=30.,arms=rows)

    def _anchor_work_manager_current_body(self,job):
        """Bind the already-acquired actual body without changing its pose."""
        w,np=self.w,self.w.np;key=job['key'];obj=w.items[key];manager=w.grasp(1)
        before=w.matrix_rows(obj.transformation)
        self.require(manager.is_grasped and int(manager.snap_idx)==int(obj.object_id),'No exact acquired body to bind')
        manager._keep_T=w.actor(1).ee_transform(0).inverted()@obj.transformation
        manager.update_object_to_grasp()
        after=w.matrix_rows(obj.transformation)
        self.require(float(np.max(np.abs(np.asarray(after)-np.asarray(before))))<=1e-5,
            'Manager offset binding moved the acquired body')
        job['held_previous']=dict(tick=w.tick,body=after)
        self._write_row('session_work_grasp_manager_binding.jsonl',dict(tick=w.tick,object_id=key,
            native_id=int(obj.object_id),before_body=before,after_body=after,no_body_reposition=True))

    def _sample_work(self,job,elapsed):
        return sample_authored_work(job['work_kind'],elapsed,job['pose'].anatomy,job['pose'].initial_hands,
            forward=job['pose'].work_forward,duration=WORK_DURATIONS[job['work_kind']])

    def _work_object_command(self,job,rotation,*,sample=None):
        w,np=self.w,self.w.np;key=job['key'];obj=w.items[key];manager=w.grasp(1)
        self.require(manager.is_grasped and int(manager.snap_idx)==int(obj.object_id)and w.holder(key)=='human',
            'Current work lost the same native held object')
        actual_hands=self._hands();contact=actual_hands.mean(0)if key=='kettlebell'else actual_hands[0]
        command=human_held_pose_command(rotation,contact,self.grip_local_body(key))
        before=w.matrix_rows(obj.transformation);obj.transformation=w.native_matrix(command)
        manager._keep_T=w.actor(1).ee_transform(0).inverted()@obj.transformation;manager.update_object_to_grasp()
        actual=w.matrix_rows(obj.transformation);error=float(np.max(np.abs(np.asarray(actual)-np.asarray(command))))
        self.require(error<=1e-5,'Work body rigid command/readback differs')
        contacts,_=self._semantic_work_contacts(job)
        contact_errors=np.linalg.norm(contacts-(actual_hands if key=='kettlebell'else actual_hands[:1]),axis=1)
        self.require(float(max(contact_errors))<=.065,'Current work hand lost its declared same-body grip')
        previous=job.get('held_previous');step=0. if previous is None else float(np.linalg.norm(np.asarray(actual)[:3,3]-np.asarray(previous['body'])[:3,3]))
        if previous is not None and w.tick<=previous['tick']:self.require(step<=1e-5,'Held work changed twice without an actual interval')
        packet=dict(tick=w.tick,native_seconds=self._clock(),work=job['work_kind'],phase=job['phase'],
            object_id=key,native_id=int(obj.object_id),same_manager_snap_idx=int(manager.snap_idx),
            previous_body=before,command_body=command,actual_body=actual,command_readback_error=error,
            actual_hand_contact_error_m=contact_errors.tolist(),object_step_m=step,
            pose_restore_or_released_reposition=False,force_contact_validated=False)
        if sample is not None:
            packet.update(actual_hands_world=actual_hands.tolist(),
                actual_head_world=job['last_fit']['actual_body_links_world']['head'],
                qualified_elapsed_seconds=float(sample['elapsed']))
        if sample is not None and key=='water_bottle':
            mouth=w.session_candidate['objects'][key]['mouth_mesh_m']
            mouth_body=transform_points(w.frames[key]['body_from_mesh_rows'],np.asarray(mouth))
            rim=transform_points(actual,mouth_body)
            from .native_family_pose import _link_position
            head=np.asarray(_link_position(w.actor(1),job['pose'].names['head']))
            expected=head+job['pose'].work_forward*.105-np.array([0.,.085,0.])
            axis_body=np.asarray(w.frames[key]['body_from_mesh_rows'])[:3,:3]@np.array([0.,1.,0.])
            actual_axis=np.asarray(actual)[:3,:3]@axis_body
            packet.update(actual_rim_world=rim.tolist(),actual_head_world=head.tolist(),
                head_relative_mouth_authoring_anchor_world=expected.tolist(),rim_to_head_authoring_anchor_m=float(np.linalg.norm(rim-expected)),
                actual_bottle_axis_world=actual_axis.tolist(),intended_tool_axis_world=sample['tool_axis_world'].tolist(),
                tilt_axis_error_m=float(np.linalg.norm(actual_axis-sample['tool_axis_world'])),
                mouth_landmark_semantically_measured=False,liquid_or_swallow_simulated=False)
            job.setdefault('tip_rows',[]).append(packet)
        if sample is not None and key=='hand_towel':job.setdefault('wipe_rows',[]).append(packet)
        self._write_row('session_work_held_continuity.jsonl',packet)
        job['held_previous']=dict(tick=w.tick,body=actual)
        return packet

    def _desired_work_rotation(self,job,sample):
        return tool_body_rotation(job['key'],job['pose'].work_forward,sample['tool_axis_world'],
            self.w.frames[job['key']]['body_from_mesh_rows'])

    def _begin_work_raise(self,job):
        w=self.w;sample=self._sample_work(job,job['work_elapsed'])
        job.update(phase='raise_work',phase_started=self._clock(),grasp_hands=self._hands(),
            source_rotation=list(w.items[job['key']].rotation.vector)+[float(w.items[job['key']].rotation.scalar)],
            raise_sample=sample)

    def _start_work_lower(self,job,temporary):
        w=self.w;target=w.layout['destinations'][STAGING[job['key']]][job['key']]
        q=target['rotation_xyzw'];body=human_held_pose_command(q,[0.,0.,0.],[0.,0.,0.])
        for i in range(3):body[i][3]=target['position'][i]
        contacts,_=self._semantic_work_contacts(job,body)
        goal=self._hands().copy()
        if job['key']=='kettlebell':goal[:]=contacts
        else:goal[0]=contacts[0]
        job.update(phase='lower_work',phase_started=self._clock(),release_start=self._hands(),release_goal=goal,
            release_rotation=list(w.items[job['key']].rotation.vector)+[float(w.items[job['key']].rotation.scalar)],
            release_target_q=q,temporary_release=temporary)

    def _work_release_ack(self,job,final):
        w,key=self.w,job['key'];native=int(w.items[key].object_id)
        self.release(1,key)
        self.require(not w.grasp(1).is_grasped and w.holder(key)is None,'Work release retains a native holder')
        support=w.supported(key,STAGING[key]);membership=self.flow._position_membership(key,STAGING[key])
        self.require(support.get('verified')is True and membership['at_declared_target']is True,'Current work release lacks support/8cm target membership')
        evidence=self._work_evidence(job,zone=STAGING[key],released=True,supported=True,hand_empty=True,at_declared_target=True)
        self.flow.ack_work_release(key,evidence,final=final)
        job['last_release_evidence']=dict(evidence,current_support=support,current_membership=membership)
        self._write_row('session_work_release_current.jsonl',dict(tick=w.tick,native_seconds=self._clock(),native_id=native,
            work=job['work_kind'],temporary=not final,current_support=support,current_membership=membership,
            both_grasp_and_holder_empty=True,use_lease_retained=True))

    def _unit_ack(self,job):
        unit=job['units']+1
        boundaries=(0.,WORK_DURATIONS[job['work_kind']]*.36,WORK_DURATIONS[job['work_kind']]*.69,WORK_DURATIONS[job['work_kind']])if job['work_kind']=='YogaSequence'else(0.,4.,8.,12.)
        metrics=qualified_unit_metrics(job['unit_rows'],job['work_kind'],boundaries[unit-1],boundaries[unit],int(self.w.items[job['key']].object_id))
        self._write_row('session_work_qualified_unit_evidence.jsonl',dict(tick=self.w.tick,work=job['work_kind'],unit=unit,metrics=metrics))
        self.flow.record_repetition(unit,self._work_evidence(job,exercise=job['work_kind'],set_index=1,repetition=unit,
            complete_cycle_verified=True,motion_path_verified=True,feet_verified=True,torso_facing_verified=True,
            required_ownership_path_verified=True))
        job['units']=unit;job['unit_rows']=[job['unit_rows'][-1]]

    def _finish_human_work(self,job):
        w,key,kind=self.w,job['key'],job['work_kind']
        self.require(not w.grasp(1).is_grasped,'Whole work cannot finish while held')
        self.require(job['rows']and all(r['audit']['native_pose_verified']for r in job['rows']),'Work contains a rejected native fit')
        common=self._work_evidence(job,work_pose_verified=True,feet_verified=True,motion_path_verified=True,
            torso_facing_verified=True,hand_empty=True,native_interval_observed=True)
        if kind in EXERCISES:
            self.require(job['units']==3,'Three actual units required before commit')
            support=w.supported(key,STAGING[key]);self.require(support['verified'],'Final exercise current support lost')
            self.flow.commit_exercise(dict(common,exercise=kind,all_samples_verified=True,released=True,supported=True))
        else:
            common['recovery']=kind
            if key is not None:
                support=w.supported(key,STAGING[key]);self.require(support['verified'],'Final recovery support lost')
                common.update(released=True,supported=True)
                if kind=='DrinkWater':
                    rows=job.get('tip_rows',[])
                    self.require(rows and all(r['tilt_axis_error_m']<=1e-5 for r in rows)and
                        all(r['rim_to_head_authoring_anchor_m']<=.10 for r in rows),
                        'Actual rim/head-authoring-anchor path was not verified')
                    tilts=[math.degrees(math.acos(max(-1.,min(1.,float(r['actual_bottle_axis_world'][1])))))for r in rows]
                    self.require(max(tilts)>=40. and tilts[0]<=10. and tilts[-1]<=10.,'Actual bottle did not tilt and return')
                    self._write_row('session_drink_path_qualification.jsonl',dict(tick=w.tick,minimum_tilt_degrees=min(tilts),maximum_tilt_degrees=max(tilts),
                        geometric_rim_and_axis_scope_only=True,pixel_visibility_verified=False,measured_anatomical_mouth=False))
                    common['visible_tip_verified']=True
                else:
                    rows=job.get('wipe_rows',[]);self.require(len(rows)>2,'Actual face-wipe path not recorded')
                    np=w.np;hands=np.asarray([r['actual_hands_world'][0]for r in rows]);heads=np.asarray([r['actual_head_world']for r in rows])
                    frame=work_frame(job['pose'].work_forward);anchors=heads+frame['forward']*.10-np.asarray([0.,.015,0.])
                    offsets=hands-anchors;side=offsets@frame['right'];path=float(np.linalg.norm(np.diff(hands,axis=0),axis=1).sum())
                    self.require(float(np.max(np.linalg.norm(offsets,axis=1)))<=.12 and float(np.ptp(side))>=.04 and path>=.12,
                        'Actual wipe must move laterally near the actual-head authoring region')
                    self._write_row('session_wipe_path_qualification.jsonl',dict(tick=w.tick,actual_lateral_excursion_m=float(np.ptp(side)),
                        actual_hand_path_length_m=path,maximum_head_region_distance_m=float(np.max(np.linalg.norm(offsets,axis=1))),
                        semantic_forehead_or_cloth_contact_measured=False))
                    common['face_wipe_path_verified']=True
            self.flow.commit_recovery(common)
        self.event('human_whole_work_completed',work=kind,object_id=key,
            actual_rows=len(job['rows']),final_native_support_checked=True)
        self.human_job=None;self.human_state='next';self.retarget=None

    def _advance_session_deadlift(self,job):
        w=self.w;now=self._clock()
        if job['phase']=='deadlift_clock':
            phase=now% .2
            self.require(now-job['clock_wait_started']<=2.,'Native deadlift clock never reached the declared .096 phase')
            if abs(phase-.096)>1e-5:return False
            expected=w.np.asarray(w.layout['scene_transform_rows'])@self.timeline.bar[0]@rigid_inverse(w.frames['barbell']['body_from_mesh_rows'])
            actual=w.np.asarray(w.matrix_rows(w.items['barbell'].transformation))
            self.require(float(w.np.max(w.np.abs(actual-expected)))<=.01,'Current staged bar differs from unchanged source0 body')
            job.update(phase='deadlift_work',work_started=now)
        elapsed=now-job['work_started'];index=due_deadlift_source_index(elapsed,job['previous_source_index'])
        if index is None:return False
        sample=self.apply_bar(index);row=job['pose'].fit(index,strict=False)
        packet=dict(row,tick=w.tick,native_seconds=now,elapsed_native_seconds=elapsed,
            source_timing_lag_seconds=elapsed-sample['source_seconds'])
        self.motion_rows.append(packet);self._write_row('session_deadlift_actual_pose.jsonl',packet)
        self.require(row.get('native_pose_verified')is True,'Actual unchanged source deadlift fit failed')
        job['last_fit']=row;legacy=job['legacy_verifier'];legacy.advance_clock(now)
        if sample['held']and not w.grasp(1).is_grasped:
            self.grasp(1,'barbell',job,bilateral=True)
            self._anchor_work_manager_current_body(job)
            legacy.ack_grasp('human','barbell',dict(actor='human',object_id='barbell',same_native_id=True,grasp_verified=True,hand_fit_verified=True))
        release=False
        if sample['held']:
            manager=w.grasp(1);self.require(manager.is_grasped and int(manager.snap_idx)==int(w.items['barbell'].object_id),'Deadlift held phase lost same native ID')
            manager._keep_T=w.actor(1).ee_transform(0).inverted()@w.items['barbell'].transformation;manager.update_object_to_grasp()
        elif w.grasp(1).is_grasped:
            self.require(sample['phase']=='release','A source floor pause is not a release')
            self._work_release_ack(job,True);release=True
        evidence=dict(row,actor='human',object_id='barbell',source_index=index,same_native_id=True,
            authored_mapping_consistent=w.frames['barbell']['operational_mapping_verified'])
        if release:evidence.update(released=True,supported=True,hand_empty=True)
        legacy.record_deadlift_sample(index,sample['source_seconds'],sample['phase'],sample['repetition'],sample['held'],evidence)
        job['previous_source_index']=index
        if index in (195,309,423):
            self.flow.record_repetition(job['units']+1,self._work_evidence(job,exercise='DeadliftSet',set_index=1,repetition=job['units']+1,
                complete_cycle_verified=True,motion_path_verified=True,feet_verified=True,torso_facing_verified=True,required_ownership_path_verified=True))
            job['units']+=1
        if index==504:
            support=w.supported('barbell',STAGING['barbell']);self.require(support['verified']and not w.grasp(1).is_grasped,'Final original deadlift native release lost')
            legacy.commit_deadlift(dict(actor='human',object_id='barbell',same_native_id=True,released=True,
                supported=True,hand_empty=True,all_samples_verified=True))
            w.write('session_deadlift_original_phase_verifier.json',legacy.private_audit())
            self.require(len([r for r in self.motion_rows if r.get('elapsed_native_seconds')is not None])==169,
                'Original source169 samples not all retained')
            self.flow.commit_exercise(self._work_evidence(job,exercise='DeadliftSet',same_native_id=True,
                released=True,supported=True,hand_empty=True,all_samples_verified=True,motion_path_verified=True,
                feet_verified=True,torso_facing_verified=True))
            self.event('human_whole_work_completed',work='DeadliftSet',source_samples=169,source_seconds=16.8,
                native_clock_settle_included_separately=True)
            self.human_job=None;self.human_state='next';self.retarget=None;return True
        return False

    def advance_human_work(self):
        w,np=self.w,self.w.np;job=self.human_job
        self.require(job is not None and job.get('kind')=='session_work','A current human work job is required')
        kind,key,phase=job['work_kind'],job['key'],job['phase'];now=self._clock()
        if phase=='approach_work':
            if self.move(1,job['route']):job['phase']='face_work'
            return False
        if phase=='face_work':
            actor=w.actor(1);yaw=float(actor.base_rot);turn=(float(job['target']['yaw'])-yaw+math.pi)%(2*math.pi)-math.pi
            if abs(turn)>.015:
                ground=[float(v)for v in actor.base_pos]
                w.command_human_heading(yaw+max(-.15,min(.15,turn)),ground,'session_work_face')
                self.require(not w.grasp(1).is_grasped,'Facing setup cannot reset a held pose');w.stand();return False
            self._work_setup(job);return False
        if phase in ('deadlift_clock','deadlift_work'):return self._advance_session_deadlift(job)
        if phase=='reach_grasp':
            alpha,u=smooth_fraction(now,job['phase_started']);goal=self._work_grasp_targets(job)
            self._fit_work_pose(job,(1-u)*job['start_hands']+u*goal,drop=.24*u,pitch=math.radians(30)*u)
            if alpha==1.:
                self.grasp(1,key,job);self._anchor_work_manager_current_body(job);self._begin_work_raise(job)
            return False
        if phase=='raise_work':
            alpha,u=smooth_fraction(now,job['phase_started']);sample=job['raise_sample']
            self._fit_work_pose(job,(1-u)*job['grasp_hands']+u*sample['hands_world'],drop=.24*(1-u),pitch=math.radians(30)*(1-u))
            q=quaternion_slerp_xyzw(job['source_rotation'],self._desired_work_rotation(job,sample),u)
            self._work_object_command(job,q)
            if alpha==1.:
                if job.get('resuming'):
                    self.flow.resume_exercise(dict(actor='human',native_interval_observed=True,work_pose_verified=True));job['resuming']=False
                job.update(phase='qualified_work',work_started=None)
            return False
        if phase=='qualified_work':
            if job['work_started']is None:job['work_started']=now
            duration=WORK_DURATIONS[kind];elapsed=min(duration,job['work_elapsed']+now-job['work_started'])
            # Freeze the first curl cycle at its exact qualified boundary;
            # every actual pause/lower/regrasp interval remains in native time.
            if kind=='ArmCurl'and not job['pause_done']:elapsed=min(4.,elapsed)
            sample=self._sample_work(job,elapsed)
            row=self._fit_work_pose(job,sample['hands_world'],drop=sample['pelvis_drop'],pitch=sample['torso_pitch'],
                head=sample['head_offset_world'],elbows=sample['elbows_world'],qualified=True,sample=sample)
            if key is not None and key!='yoga_mat':
                self._work_object_command(job,self._desired_work_rotation(job,sample),sample=sample)
            if kind in EXERCISES:
                job['unit_rows'].append(job['last_packet'])
                boundaries=(duration*.36,duration*.69,duration)if kind=='YogaSequence'else(4.,8.,12.)
                if job['units']<3 and elapsed+1e-9>=boundaries[job['units']]:self._unit_ack(job)
            if kind=='ArmCurl'and not job['pause_done']and elapsed>=4.:
                job['work_elapsed']=4.;self._start_work_lower(job,True);return False
            if elapsed>=duration:
                job['work_elapsed']=duration
                if key is not None and key!='yoga_mat':self._start_work_lower(job,False)
                else:self._finish_human_work(job);return True
            return False
        if phase=='lower_work':
            alpha,u=smooth_fraction(now,job['phase_started'])
            self._fit_work_pose(job,(1-u)*job['release_start']+u*job['release_goal'],drop=.24*u,pitch=math.radians(30)*u)
            q=quaternion_slerp_xyzw(job['release_rotation'],job['release_target_q'],u)
            self._work_object_command(job,q)
            if alpha==1.:
                self._work_release_ack(job,not job['temporary_release'])
                if job['temporary_release']:
                    self.flow.pause_exercise('Observed first curl cycle complete; same item temporarily supported and unheld',dict(actor='human',work_pose_verified=True))
                job.update(phase='recover_empty',phase_started=now,released_hands=self._hands())
            return False
        if phase=='recover_empty':
            self.require(not w.grasp(1).is_grasped,'Empty recovery cannot restore a held object')
            alpha,u=smooth_fraction(now,job['phase_started'])
            self._fit_work_pose(job,(1-u)*job['released_hands']+u*job['pose'].initial_hands,drop=.24*(1-u),pitch=math.radians(30)*(1-u))
            if alpha==1.:
                if job['temporary_release']:job.update(phase='supported_pause',phase_started=now)
                else:self._finish_human_work(job);return True
            return False
        if phase=='supported_pause':
            self.require(not w.grasp(1).is_grasped and w.holder(key)is None,'Pause must be actually unheld')
            self.require(w.supported(key,STAGING[key])['verified'],'Temporary released work object lost support')
            state=self.flow.private_audit()['objects'][key]
            self.require(state['use_lease']is not None and state['held_by']is None,'Pause lost the use lease')
            self._fit_work_pose(job,job['pose'].initial_hands)
            if now-job['phase_started']>=2.-1e-9:
                job.update(phase='reach_grasp',phase_started=now,start_hands=self._hands(),pause_done=True,resuming=True,held_previous=None)
            return False
        raise RuntimeError('Unknown current human work phase: '+str(phase))

    def observed_human_work_action(self):
        job=self.human_job
        if job is None:return 'WAIT'
        phase=job['phase']
        if phase=='approach_work':return 'WALK'
        if phase=='face_work':return 'TURN'
        if phase=='supported_pause':return 'Rest'
        return job['work_kind']+'/'+phase

    def human_work_camera_target(self):
        from .native_family_pose import _link_position
        w,np=self.w,self.w.np;pose=(self.human_job or {}).get('pose')
        if pose is None:return self._hands().mean(0).tolist()
        actual_head=np.asarray(_link_position(w.actor(1),pose.names['head']))
        actual_hands=self._hands().mean(0)
        return ((actual_head+actual_hands)/2).tolist()
