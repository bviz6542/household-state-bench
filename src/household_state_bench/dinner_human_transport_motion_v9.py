"""Timed native reach-mocap pickup/place, with caller-owned grasp and clock.

Reuses Habitat calculate_reach_pose through the preserved work-pose adapter,
then the existing standing-reach refinement. No new IK solver is introduced.
The caller owns navigation, native GM snap/desnap, held-object updates, support
checks and workflow ACKs. A timer alone cannot authorize grasp or release.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math
from types import SimpleNamespace

from .dinner_cooking_motion import _legacy, _v3, _add, _sub, _norm, interpolate_joints
from .dinner_locomotion_v7 import _matrix_snapshot, _matrix_from_snapshot, _world

HANDOFF_DISTANCE_M=.08
ENDPOINT_FIT_M=.025
MAX_NATIVE_SAMPLE_DT=.25
MAX_HAND_STEP_M=.12
FORECAST_HAND_STEP_M=.10
FORECAST_SAMPLE_DT=.1
DURATION_CANDIDATES=(1.2,1.6,2.,2.4,3.,4.,5.,6.)
EXISTING_ROOT_GUARD_M=.002


def smooth_fraction(value):
    if not math.isfinite(value):raise ValueError('Finite animation fraction required')
    x=max(0.,min(1.,float(value)));return x*x*(3.-2.*x)


def transport_phase(kind,elapsed,ack_elapsed=None,*,duration_seconds=2.):
    if kind not in('pickup','place')or not math.isfinite(elapsed)or elapsed<0 or not .8<=duration_seconds<=6.:
        raise ValueError('Known transport, monotone time and bounded duration required')
    half=duration_seconds*.5
    if ack_elapsed is not None and(not math.isfinite(ack_elapsed)or ack_elapsed<half-1e-7 or ack_elapsed>elapsed+1e-7):
        raise ValueError('Actual handoff must occur after the reach/lower phase')
    if ack_elapsed is None:
        alpha=min(1.,elapsed/half)
        return dict(segment=0,fraction=smooth_fraction(alpha),
            stage=('reach'if kind=='pickup'else'lower')if alpha<1. else('awaiting_grasp'if kind=='pickup'else'awaiting_release'),
            handoff_due=alpha>=1.,complete=False)
    alpha=min(1.,max(0.,elapsed-ack_elapsed)/half)
    return dict(segment=1,fraction=smooth_fraction(alpha),
        stage=('lift'if kind=='pickup'else'retract')if alpha<1. else'complete',
        handoff_due=False,complete=alpha>=1.)


@dataclass(frozen=True)
class NativePoseState:
    joints: tuple
    offset: tuple
    base: tuple


def _root_roundtrip_receipt(actual,authoritative,stage):
    differences=tuple(tuple(float(actual[c][r])-float(authoritative[c][r])for r in range(4))for c in range(4))
    finite=all(math.isfinite(v)for column in differences for v in column)
    maximum=max(abs(v)for column in differences for v in column)if finite else None
    translation=_norm(differences[3][:3])if finite else None
    horizontal=math.hypot(differences[3][0],differences[3][2])if finite else None
    return dict(stage=stage,actual_base_columns=[list(c)for c in actual],
        authoritative_base_columns=[list(c)for c in authoritative],matrix_delta_columns=[list(c)for c in differences],
        maximum_base_matrix_delta=maximum,translation_delta_m=translation,horizontal_translation_delta_m=horizontal,
        existing_root_guard_m=EXISTING_ROOT_GUARD_M,finite=finite,
        within_existing_root_envelope=bool(finite and maximum<=EXISTING_ROOT_GUARD_M and translation<=EXISTING_ROOT_GUARD_M),
        canonicalized_to_authoritative=False,cause='MEASURED_NATIVE_ROUNDTRIP_DELTA_NOT_CLASSIFIED_AS_FLOAT_ERROR')


def _canonical_root_state(state,authoritative,stage):
    receipt=_root_roundtrip_receipt(state.base,authoritative,stage)
    if not receipt['within_existing_root_envelope']:
        error=RuntimeError('Native transport root exceeds existing2mm guard: '+str(receipt))
        error.root_receipt=receipt
        raise error
    receipt['canonicalized_to_authoritative']=True
    return NativePoseState(state.joints,state.offset,authoritative),receipt


def _state(human):
    return NativePoseState(tuple(float(v)for v in human.sim_obj.joint_positions),
        _matrix_snapshot(human.offset_transform),_matrix_snapshot(human.base_transformation))


def _apply_state(human,state):
    import magnum as mn
    human.set_joint_transform(list(state.joints),_matrix_from_snapshot(mn,state.offset),_matrix_from_snapshot(mn,state.base))
    human.update()


def _blend_states(before,after,alpha,spherical_starts):
    import magnum as mn
    from .workspace_transport import blend_matrix
    # Reuse the existing quaternion/rigid-offset interpolation used by native
    # workspace pickup/place, while retaining exactly one authoritative base.
    if before.base!=after.base:raise RuntimeError('Transport keyframes must share one native path root')
    offset=blend_matrix(SimpleNamespace(mn=mn),_matrix_from_snapshot(mn,before.offset),_matrix_from_snapshot(mn,after.offset),alpha)
    return NativePoseState(tuple(interpolate_joints(before.joints,after.joints,alpha,spherical_starts)),
                           _matrix_snapshot(offset),before.base)


def _point(transform,value):
    import magnum as mn
    return _v3(transform.transform_point(mn.Vector3(value)))


def _choose_native_duration(env,human,obj,states,hand,spherical_starts,minimum_duration):
    """Forecast the real FK path at native 0.1s intervals while time is paused.

    Both segments retain their full half-duration after actual native ACK.
    No GM update, object setter or simulator step occurs during this forecast.
    """
    sim=_legacy()._sim(env);before=float(sim.get_world_time());original=_state(human)
    object_before=_matrix_snapshot(obj.transformation);attempts=[]
    try:
        for duration in DURATION_CANDIDATES:
            if duration+1e-9<minimum_duration:continue
            steps=int(round(duration*.5/FORECAST_SAMPLE_DT));previous=None;previous_time=None
            segment_maxima=[];segment_endpoints=[];selected_maximum=0.
            worst=dict(distance_m=0.,hand=None,segment=None,start_time_seconds=None,end_time_seconds=None,
                       from_hand_world=None,to_hand_world=None)
            for segment in(0,1):
                maximum=0.;first_hands=None
                for index in range(steps+1):
                    fraction=smooth_fraction(index/steps)
                    pose=_blend_states(states[segment],states[segment+1],fraction,spherical_starts)
                    _apply_state(human,pose)
                    hands=tuple(_v3(human.ee_transform(h).translation)for h in(0,1))
                    sample_time=segment*duration*.5+index*FORECAST_SAMPLE_DT
                    if first_hands is None:first_hands=hands
                    if previous is not None:
                        deltas=tuple(_norm(_sub(a,b))for a,b in zip(hands,previous))
                        maximum=max(maximum,max(deltas));selected_maximum=max(selected_maximum,deltas[hand])
                        for measured_hand,distance in enumerate(deltas):
                            if distance>worst['distance_m']:
                                worst=dict(distance_m=distance,hand=measured_hand,segment=segment,
                                    start_time_seconds=previous_time,end_time_seconds=sample_time,
                                    from_hand_world=list(previous[measured_hand]),to_hand_world=list(hands[measured_hand]))
                    previous,previous_time=hands,sample_time
                segment_maxima.append(maximum)
                segment_endpoints.append(dict(segment=segment,start_hand_world=[list(p)for p in first_hands],
                    end_hand_world=[list(p)for p in hands]))
            maximum=max(segment_maxima)
            attempts.append(dict(duration_seconds=duration,segment_maximum_hand_step_m=segment_maxima,
                maximum_actual_hand_step_m=maximum,selected_hand_maximum_step_m=selected_maximum,
                fk_samples=2*(steps+1),segment_endpoint_hands=segment_endpoints,worst_step=worst,
                passes=maximum<=FORECAST_HAND_STEP_M))
            if maximum<=FORECAST_HAND_STEP_M:
                return duration,dict(source='paused_actual_native_FK_pose_interpolation_speed_forecast',
                    requested_minimum_duration_seconds=minimum_duration,chosen_duration_seconds=duration,
                    native_sample_dt_seconds=FORECAST_SAMPLE_DT,forecast_step_limit_m=FORECAST_HAND_STEP_M,
                    runtime_step_guard_m=MAX_HAND_STEP_M,both_hands_checked=True,
                    candidates=attempts,physics_steps=0,object_pose_modified=False)
        raise RuntimeError('No bounded pickup/place duration <=6 seconds meets actual native hand speed forecast: '+str(attempts))
    finally:
        _apply_state(human,original)
        if abs(float(sim.get_world_time())-before)>1e-7:raise RuntimeError('Native duration forecast advanced physics')
        if _matrix_snapshot(obj.transformation)!=object_before:raise RuntimeError('Native duration forecast moved the transported object')


def _fit_existing_reach(env,human,target,*,human_uid,hand,base):
    """Bounded existing reach-mocap seed compensation, then unchanged FK gate.

    As in archived _merge_pose, compensate only the SDK's sampling request.
    The physical target, path root and final 25mm tolerance never move.
    """
    import magnum as mn
    from .native_family_pose import refine_standing_reach
    from .dinner_work_motion_v9 import _prepare
    legacy=_legacy();baseline=_state(human);target=_v3(target);requested=target
    before=float(legacy._sim(env).get_world_time());seed=fit=best=None;sampling=[]
    balanced_receipt=dict(stage='BEFORE_BALANCED_SDK_PREPARE',face_target=False,active_hand=hand,
        measured_root_roundtrip=_root_roundtrip_receipt(baseline.base,base,'before_balanced_SDK_prepare'))
    try:
        # Reuse the same balanced bilateral SDK torso/offset seed as work
        # motions. A full single-left reach has a lateral body lean that can
        # make the requested endpoint physically unreachable even after FK.
        # Caller already faces the target; this path must not rotate its root.
        seed=_prepare(env,target,human_uid,face_target=False)
        balanced_raw=_state(human)
        balanced_receipt=dict(source=seed.details['seed_source'],body_blend_weight=.5,
            face_target=False,active_hand=hand,fixed_offset_columns=[list(column)for column in balanced_raw.offset],
            fixed_base_columns=[list(column)for column in base],other_arm_source='balanced_native_SDK_body_sample',
            measured_root_roundtrip=_root_roundtrip_receipt(balanced_raw.base,base,'balanced_SDK_body_seed'))
        balanced,root_receipt=_canonical_root_state(balanced_raw,base,'balanced_SDK_body_seed')
        balanced_receipt['measured_root_roundtrip']=root_receipt
        seed.base=_matrix_from_snapshot(mn,base)
        _apply_state(human,balanced)
        active_indices=tuple(seed._v9_indices[hand]);balanced_receipt['active_arm_joint_indices']=list(active_indices)
        # One initial sample and four corrections, with the same 20cm request
        # bound used by the existing bimanual mocap-merging adapter.
        for iteration in range(5):
            seed.controller.reset(_matrix_from_snapshot(mn,base));seed.controller.calculate_stop_pose()
            seed.controller.calculate_reach_pose(mn.Vector3(requested),index_hand=hand)
            values=list(balanced.joints)
            for index in active_indices:values[index]=float(seed.controller.joint_pose[index])
            candidate=NativePoseState(tuple(values),balanced.offset,base)
            _apply_state(human,candidate)
            sampled_raw=_state(human)
            sample_receipt=dict(iteration=iteration,sdk_requested_world=list(requested),fixed_target_world=list(target),
                request_compensation_m=_norm(_sub(requested,target)),
                measured_root_roundtrip=_root_roundtrip_receipt(sampled_raw.base,base,'SDK_active_arm_sample_'+str(iteration)))
            sampling.append(sample_receipt)
            sampled,root_receipt=_canonical_root_state(sampled_raw,base,'SDK_active_arm_sample_'+str(iteration))
            sample_receipt['measured_root_roundtrip']=root_receipt
            _apply_state(human,sampled);actual=_v3(human.ee_transform(hand).translation)
            error=_sub(target,actual);distance=_norm(error)
            sample_receipt.update(actual_hand_world=list(actual),hand_error_m=distance)
            if best is None or distance<best[0]:best=(distance,sampled,seed.method)
            if distance<=.015:break
            offset=_add(_sub(requested,target),tuple(v*.8 for v in error));length=_norm(offset)
            if length>.20:offset=tuple(v*.20/length for v in offset)
            requested=_add(target,offset)
        _apply_state(human,best[1])
        fit=refine_standing_reach(env,target,human_uid=human_uid,hand=hand,
            tolerance=ENDPOINT_FIT_M,strict=True)
        state,final_root_receipt=_canonical_root_state(_state(human),base,'existing_native_reach_endpoint')
        # Freeze the exact caller base values, rather than allowing accumulated
        # native roundoff or controller Matrix4 aliases to move the path root.
        _apply_state(human,state)
        canonical_hand_error=_norm(_sub(_v3(human.ee_transform(hand).translation),target))
        if canonical_hand_error>ENDPOINT_FIT_M:
            raise RuntimeError('Canonical native reach failed unchanged25mm hand target: '+str(canonical_hand_error))
        if abs(float(legacy._sim(env).get_world_time())-before)>1e-7:
            raise RuntimeError('Native compensated reach planning advanced physics')
        return state,dict(source='Habitat_calculate_reach_pose_hand_motion_data_plus_existing_refine_standing_reach',
                          mocap_method=best[2],hand=hand,target_world=list(target),fitting=fit.audit(),
                          native_mocap_seed_samples=sampling,request_compensation_limit_m=.20,
                          balanced_sdk_body_seed=balanced_receipt,
                          final_root_roundtrip=final_root_receipt,canonical_endpoint_error_m=canonical_hand_error,
                          seed_selection='smallest_actual_hand_error_to_unchanged_target',
                          actual_endpoint_tolerance_m=ENDPOINT_FIT_M)
    except Exception as error:
        try:balanced_receipt['actual_root_at_failure']=_root_roundtrip_receipt(_state(human).base,base,'actual_state_at_reach_failure')
        except Exception as diagnostic_error:balanced_receipt['root_measurement_failure']=repr(diagnostic_error)
        wrapped=RuntimeError('Native compensated reach failed: '+str(error)+'; balanced_sdk_body_seed='+str(balanced_receipt)
                            +'; native_mocap_seed_samples='+str(sampling))
        wrapped.root_receipt=getattr(error,'root_receipt',None);wrapped.balanced_sdk_body_seed=balanced_receipt
        wrapped.native_mocap_seed_samples=sampling
        raise wrapped from error
    finally:
        if fit is not None:fit.restore()
        if seed is not None:seed.restore()
        _apply_state(human,baseline)


def _lift_invariant_links(human,hand):
    """Actual spine/feet and opposite-arm joint origins, not guessed bone IDs."""
    other='right'if hand==0 else'left';result={}
    for link in human.sim_obj.get_link_ids():
        name=human.sim_obj.get_link_name(link).lower()
        body=any(part in name for part in('spine','pelvis','hip','knee','ankle','foot','heel','toe'))
        opposite=other in name and any(part in name for part in('collar','shoulder','elbow','wrist'))
        if body or opposite:result[name]=_v3(_world(human.sim_obj.get_link_scene_node(link)).translation)
    if not result:raise RuntimeError('Native lift body-invariant links unavailable')
    return result


def _fit_active_arm_lift(env,human,target,*,human_uid,hand,handoff):
    """Lift from the exact grasp body with existing arm-only native FK."""
    from .native_family_pose import refine_standing_reach, _arm_groups, _named_links
    sim=_legacy()._sim(env);before=float(sim.get_world_time());fit=None;target=_v3(target)
    _apply_state(human,handoff)
    groups=_arm_groups(human,_named_links(human),'left'if hand==0 else'right')
    active={i for group in groups for i in range(group['start'],group['start']+group['count'])}
    nonactive=tuple(i for i in range(len(handoff.joints))if i not in active)
    anchors_before=_lift_invariant_links(human,hand)
    try:
        fit=refine_standing_reach(env,target,human_uid=human_uid,hand=hand,
            tolerance=ENDPOINT_FIT_M,allow_spine=False,strict=True)
        fitted=_state(human);values=list(handoff.joints)
        for index in active:values[index]=fitted.joints[index]
        after=NativePoseState(tuple(values),handoff.offset,handoff.base)
        _apply_state(human,after)
        actual_raw=_state(human)
        actual,root_receipt=_canonical_root_state(actual_raw,handoff.base,'active_arm_lift_handoff_root')
        _apply_state(human,actual);anchors_after=_lift_invariant_links(human,hand)
        if anchors_before.keys()!=anchors_after.keys():raise RuntimeError('Native lift invariant anatomy changed')
        anchor_deltas={name:_norm(_sub(anchors_after[name],point))for name,point in anchors_before.items()}
        nonactive_error=max([0.]+[abs(actual.joints[i]-handoff.joints[i])for i in nonactive])
        offset_error=max(abs(actual.offset[c][r]-handoff.offset[c][r])for c in range(4)for r in range(4))
        base_error=root_receipt['maximum_base_matrix_delta']
        endpoint=_v3(human.ee_transform(hand).translation);error=_norm(_sub(endpoint,target))
        if error>ENDPOINT_FIT_M:raise RuntimeError('Arm-only native lift failed unchanged25mm target: '+str(error))
        if nonactive_error>1e-6 or offset_error>1e-5 or max(anchor_deltas.values())>.002:
            raise RuntimeError('Arm-only native lift changed handoff spine/feet/opposite arm')
        if abs(float(sim.get_world_time())-before)>1e-7:raise RuntimeError('Arm-only lift planning advanced native physics')
        return after,dict(source='existing_refine_standing_reach_arm_only_from_exact_handoff_body',
            hand=hand,target_world=list(target),actual_hand_world=list(endpoint),endpoint_error_m=error,
            actual_endpoint_tolerance_m=ENDPOINT_FIT_M,allow_spine=False,second_SDK_body_sample=False,
            active_native_joint_groups=groups,nonactive_native_joint_indices=list(nonactive),
            maximum_nonactive_joint_change=nonactive_error,fixed_offset_max_error=offset_error,fixed_base_max_error=base_error,
            measured_root_roundtrip=root_receipt,
            invariant_native_link_positions_before={k:list(v)for k,v in anchors_before.items()},
            invariant_native_link_positions_after={k:list(v)for k,v in anchors_after.items()},
            invariant_native_link_displacements_m=anchor_deltas,
            maximum_spine_feet_opposite_arm_displacement_m=max(anchor_deltas.values()),fitting=fit.audit())
    finally:
        if fit is not None:fit.restore()
        _apply_state(human,handoff)


@dataclass
class HumanTransportMotion:
    env: object=field(repr=False)
    human: object=field(repr=False)
    obj: object=field(repr=False)
    grasp_manager: object=field(repr=False)
    kind: str
    human_uid: int
    hand: int
    start_time: float
    duration_seconds: float
    states: tuple=field(repr=False)
    spherical_starts: tuple
    handoff_target: tuple
    grip_local_body: tuple
    keep_transform: object=field(repr=False)
    source_receipts: tuple=field(repr=False)
    start_base_position: tuple
    duration_forecast: dict=field(default_factory=dict,repr=False)
    _ack_time: object=field(default=None,init=False,repr=False)
    _last_time: object=field(default=None,init=False,repr=False)
    _sample: dict=field(default_factory=dict,init=False,repr=False)
    _last_hand: object=field(default=None,init=False,repr=False)
    _release_object_transform: object=field(default=None,init=False,repr=False)

    def apply(self,native_time_seconds=None):
        sim=_legacy()._sim(self.env);now=float(sim.get_world_time()if native_time_seconds is None else native_time_seconds)
        if(not math.isfinite(now)or now<self.start_time-1e-7 or abs(now-float(sim.get_world_time()))>.01
            or(self._last_time is not None and(now<self._last_time-1e-7 or now-self._last_time>MAX_NATIVE_SAMPLE_DT+1e-7))):
            raise RuntimeError('Human transport requires consecutive actual native clock samples')
        if int(self.grasp_manager.ee_index)!=self.hand:raise RuntimeError('Native transport hand/EE mismatch')
        if self._ack_time is None:
            if self.kind=='pickup'and self.grasp_manager.is_grasped:
                raise RuntimeError('A native pickup occurred before the explicit handoff acknowledgement')
            if self.kind=='place'and(not self.grasp_manager.is_grasped or self.grasp_manager.snap_idx!=self.obj.object_id):
                raise RuntimeError('Place lost same-ID native ownership before release acknowledgement')
        phase=transport_phase(self.kind,max(0.,now-self.start_time),
            None if self._ack_time is None else self._ack_time-self.start_time,duration_seconds=self.duration_seconds)
        if self._ack_time is not None:
            held=bool(self.grasp_manager.is_grasped and self.grasp_manager.snap_idx==self.obj.object_id)
            if self.kind=='pickup'and not held:raise RuntimeError('Native held object was lost after pickup')
            if self.kind=='place'and self.grasp_manager.is_grasped:raise RuntimeError('Native hand became occupied during retract')
        state=_blend_states(self.states[phase['segment']],self.states[phase['segment']+1],phase['fraction'],self.spherical_starts)
        _apply_state(self.human,state)
        hand=_v3(self.human.ee_transform(self.hand).translation)
        delta=0. if self._last_hand is None else _norm(_sub(hand,self._last_hand))
        if delta>MAX_HAND_STEP_M:raise RuntimeError('Native pickup/place hand jumped more than12cm per sample')
        base=_v3(self.human.base_pos)
        if math.hypot(base[0]-self.start_base_position[0],base[2]-self.start_base_position[2])>.002:
            raise RuntimeError('Native pickup/place changed the authoritative path root')
        if abs(float(sim.get_world_time())-now)>1e-7:raise RuntimeError('Human animation advanced native physics')
        self._sample=dict(mode='native_reach_mocap_timed_human_'+self.kind+'_v9',native_time_seconds=now,
            elapsed_native_seconds=now-self.start_time,duration_seconds=self.duration_seconds,**phase,
            actual_hand_world=list(hand),hand_motion_delta_m=delta)
        self._last_time,self._last_hand=now,hand
        return self

    def audit(self):
        result=deepcopy(self._sample)
        if not result:return result
        sim=_legacy()._sim(self.env);gm=self.grasp_manager
        hand=_v3(self.human.ee_transform(self.hand).translation);grip=_point(self.obj.transformation,self.grip_local_body)
        target_error=_norm(_sub(hand,self.handoff_target));grip_error=_norm(_sub(hand,grip))
        grip_target_error=_norm(_sub(grip,self.handoff_target))
        current_base=_matrix_snapshot(self.human.base_transformation)
        root_error=max(abs(current_base[c][r]-self.states[0].base[c][r])for c in range(4)for r in range(4))
        fresh=abs(float(sim.get_world_time())-result['native_time_seconds'])<.01
        held=bool(gm.is_grasped and gm.snap_idx==self.obj.object_id and int(gm.ee_index)==self.hand)
        expected_owner=held if(self.kind=='place')==(self._ack_time is None)else not gm.is_grasped
        handoff_valid=bool(fresh and root_error<.002 and target_error<=HANDOFF_DISTANCE_M
                          and grip_target_error<=HANDOFF_DISTANCE_M and grip_error<=HANDOFF_DISTANCE_M)
        due=result['handoff_due']and self._ack_time is None
        result.update(human_uid=self.human_uid,human_ee_index=self.hand,native_object_id=int(self.obj.object_id),
            actual_grip_world=list(grip),grip_local_body=list(self.grip_local_body),handoff_target_world=list(self.handoff_target),
            hand_target_error_m=target_error,hand_to_actual_grip_m=grip_error,grip_target_error_m=grip_target_error,
            handoff_pose_valid=handoff_valid,ready_to_grasp=bool(self.kind=='pickup'and due and handoff_valid and not gm.is_grasped),
            ready_to_release=bool(self.kind=='place'and due and handoff_valid and held),
            native_grasp_held=held,native_grasp_empty=not gm.is_grasped,native_handoff_acknowledged=self._ack_time is not None,
            native_clock_matches_sample=fresh,fixed_base_max_matrix_error=root_error,
            transport_motion_valid=bool(fresh and root_error<.002 and expected_owner),
            completed=bool(result['complete']and self._ack_time is not None and fresh and root_error<.002 and expected_owner),
            motion_source='existing_Habitat_reach_hand_motion_data_and_existing_native_FK_refinement',
            chosen_duration_seconds=self.duration_seconds,duration_forecast=deepcopy(self.duration_forecast),
            source_receipts=deepcopy(self.source_receipts),object_updated_by_helper=False,
            native_grasp_updated_by_helper=False,physical_contact_validated=False,visual_only=True)
        return result

    def acknowledge_grasp(self):
        """Call after actual snap+keep/held update; never creates a native grasp."""
        if self.kind!='pickup'or self._ack_time is not None:raise RuntimeError('Unexpected or duplicate pickup handoff')
        evidence=self.audit()
        if not evidence.get('handoff_due')or not evidence.get('handoff_pose_valid')or not evidence.get('native_grasp_held'):
            raise RuntimeError('Pickup handoff lacks actual target proximity and same-ID native grasp')
        self._ack_time=float(_legacy()._sim(self.env).get_world_time())
        return self

    def acknowledge_release(self):
        """Call immediately after actual desnap; root still verifies support."""
        if self.kind!='place'or self._ack_time is not None:raise RuntimeError('Unexpected or duplicate release handoff')
        evidence=self.audit()
        if not evidence.get('handoff_due')or not evidence.get('handoff_pose_valid')or not evidence.get('native_grasp_empty'):
            raise RuntimeError('Release handoff lacks target proximity and actual native empty hand')
        self._ack_time=float(_legacy()._sim(self.env).get_world_time())
        self._release_object_transform=_matrix_snapshot(self.obj.transformation)
        return self

    def restore(self):
        """Abort/cleanup only. Successful pickup keeps final lifted carry arms."""
        _apply_state(self.human,self.states[0])


def _make_motion(env,obj,now,gm,*,kind,target,human_uid,hand,duration_seconds,lift_m):
    import magnum as mn
    legacy=_legacy();sim=legacy._sim(env);human=legacy._human(sim,human_uid);obj=legacy._object(env,obj)
    now=float(now);transport_phase(kind,0.,duration_seconds=duration_seconds)
    if not math.isfinite(now)or now<0 or abs(float(sim.get_world_time())-now)>.01:raise ValueError('Actual current native clock required')
    if hand not in(0,1)or int(gm.ee_index)!=hand:raise ValueError('Selected actual human EE required')
    if kind=='pickup'and gm.is_grasped:raise RuntimeError('Pickup animation requires an empty hand')
    if kind=='place'and(not gm.is_grasped or gm.snap_idx!=obj.object_id):raise RuntimeError('Place animation requires actual same-ID ownership')
    if not math.isfinite(lift_m)or not .05<=lift_m<=.16:raise ValueError('Small bounded native lift required')
    original=_state(human);object_before=_matrix_snapshot(obj.transformation);base_position=_v3(human.base_pos)
    original_keep=human.ee_transform(hand).inverted()@obj.transformation
    target=_v3(target);receipts=[]
    grip=_v3(obj.translation)if kind=='pickup'else _v3(human.ee_transform(hand).translation)
    grip_local=_point(obj.transformation.inverted(),grip)
    if kind=='pickup':grip_local=_point(obj.transformation.inverted(),target)
    try:
        handoff,receipt=_fit_existing_reach(env,human,target,human_uid=human_uid,hand=hand,base=original.base);receipts.append(receipt)
        _apply_state(human,handoff)
        keep=human.ee_transform(hand).inverted()@obj.transformation if kind=='pickup'else original_keep
        if kind=='pickup':
            after,receipt=_fit_active_arm_lift(env,human,_add(target,(0.,lift_m,0.)),
                human_uid=human_uid,hand=hand,handoff=handoff);receipts.append(receipt)
        else:
            controller=legacy._controller(env,human_uid)if hasattr(legacy,'_controller')else handoff
            if controller is handoff:
                # dinner_visuals_v2 imports this controller through its legacy
                # reach adapter rather than reexporting its private symbol.
                from .workspace_pose import controller as get_controller
                controller=get_controller(env,human_uid)
            controller.reset(_matrix_from_snapshot(mn,original.base));controller.calculate_stop_pose()
            after=NativePoseState(tuple(float(v)for v in controller.joint_pose),
                _matrix_snapshot(controller.obj_transform_offset),original.base)
        if _matrix_snapshot(obj.transformation)!=object_before:raise RuntimeError('Reach planning moved the transported object')
        if abs(float(sim.get_world_time())-now)>1e-7:raise RuntimeError('Reach planning advanced native physics')
        starts=tuple(int(human.sim_obj.get_link_joint_pos_offset(link))for link in human.sim_obj.get_link_ids()
                     if int(human.sim_obj.get_link_num_joint_pos(link))==4)
        states=(original,handoff,after)
        chosen_duration,forecast=_choose_native_duration(env,human,obj,states,hand,starts,duration_seconds)
        return HumanTransportMotion(env,human,obj,gm,kind,human_uid,hand,now,chosen_duration,
            states,starts,target,grip_local,keep,tuple(receipts),base_position,duration_forecast=forecast)
    finally:
        _apply_state(human,original)


def set_human_pickup_motion(env,obj,native_time_seconds,grasp_manager,*,grip_world=None,
                            human_uid=1,hand=0,duration_seconds=2.,lift_m=.10):
    """Adaptive 1.2..6s reach/grasp/lift; argument is a minimum duration."""
    item=_legacy()._object(env,obj)
    target=_v3(item.translation)if grip_world is None else _v3(grip_world)
    return _make_motion(env,item,native_time_seconds,grasp_manager,kind='pickup',target=target,
        human_uid=human_uid,hand=hand,duration_seconds=duration_seconds,lift_m=lift_m)


def set_human_place_motion(env,obj,target_grip_world,native_time_seconds,grasp_manager,*,
                           human_uid=1,hand=0,duration_seconds=2.):
    """Caller supplies the destination wrist/grip point; verify support outside."""
    return _make_motion(env,obj,native_time_seconds,grasp_manager,kind='place',target=_v3(target_grip_world),
        human_uid=human_uid,hand=hand,duration_seconds=duration_seconds,lift_m=.10)
