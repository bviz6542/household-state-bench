"""Bounded operator-only natural-arm portion stance calibration.

The calling setup-only CLI owns its GPU0 kernel lock and Env lifetime. This
module never launches a process, chooses a human policy, credits a task, or
modifies a full-run actor root. Candidate initial placement is explicit staged
authoring; a saved full-reference plan requires actual navmesh walking.
"""
from copy import deepcopy
from dataclasses import asdict,is_dataclass
import json
import math
from pathlib import Path
import time
import traceback


EXPECTED_KEYFRAMES=73
EXPECTED_BOWLS=('soup_bowl_1','soup_bowl_2')
DT=.1
TIMED_STEPS=161
QUALIFIED_SAMPLES=160
QUALIFIED_SECONDS=16.


def _need(condition,message):
    if not condition:raise ValueError(message)


def _finite(value):
    return type(value)in(int,float)and math.isfinite(value)


def _point(value):
    result=tuple(float(v)for v in value)
    _need(len(result)==3 and all(math.isfinite(v)for v in result),'Finite native three-vector required')
    return result


def qualify_natural_keyframes(receipts):
    """Reject the whole authored plan before any timed simulation step."""
    _need(isinstance(receipts,(tuple,list))and len(receipts)==EXPECTED_KEYFRAMES,'Exactly73 native IK receipts required')
    maximum_hand=maximum_attachment=0.
    for index,row in enumerate(receipts):
        _need(isinstance(row,dict),'Native IK receipt must be a dictionary')
        for flag in('natural_arm_pose_valid','hand_target_fit','attachment_target_fit'):
            _need(row.get(flag)is True,'Native keyframe '+str(index)+' failed '+flag)
        _need(row.get('attachment_targets_provided')is True,'Native keyframe has no explicit attachment targets')
        sides=row.get('sides');attachments=row.get('attachment_targets')
        _need(isinstance(sides,list)and len(sides)==2,'Two actual native hand receipts required')
        hand_limit=row.get('hand_target_tolerance_m',.055)
        _need(_finite(hand_limit)and 0<hand_limit<=.055,'Native hand tolerance exceeds unchanged55mm bound')
        for side in sides:
            error=side.get('hand_target_error_m')
            _need(_finite(error)and 0<=error<=hand_limit,'Native keyframe hand error exceeds its declared bound')
            maximum_hand=max(maximum_hand,error)
        _need(isinstance(attachments,list)and attachments,'Actual attachment landmark receipts required')
        for attachment in attachments:
            error,limit=attachment.get('error_m'),attachment.get('tolerance_m')
            _need(attachment.get('fit')is True and _finite(error)and _finite(limit)
                  and 0<limit<=.08 and 0<=error<=limit,'Native attachment landmark exceeds its original bound')
            maximum_attachment=max(maximum_attachment,error)
    return dict(keyframes=EXPECTED_KEYFRAMES,all_natural_hand_attachment_valid=True,
        maximum_native_hand_error_m=maximum_hand,maximum_native_attachment_error_m=maximum_attachment,
        thresholds_relaxed=False)


def qualify_natural_portion_trial(samples):
    """Last161 actual timestamps span16s; final160 have strict work validity."""
    _need(isinstance(samples,list)and len(samples)>=161,'At least161 actual native samples required')
    window=samples[-161:];times=[row.get('native_time_seconds')for row in window]
    _need(all(_finite(t)for t in times),'Finite actual native timestamps required')
    _need(all(b>a for a,b in zip(times,times[1:])),'Actual native timestamps must strictly increase')
    elapsed=times[-1]-times[0]
    _need(abs(elapsed-QUALIFIED_SECONDS)<=1e-6,'Last161 samples must span16 actual native seconds')
    for index,row in enumerate(window[1:],1):
        audit=row.get('audit',{})
        for flag in('portion_motion_valid','natural_arm_pose_valid','native_clock_matches_sample'):
            _need(audit.get(flag)is True,'Portion sample '+str(index)+' failed '+flag)
        observed=audit.get('native_time_seconds')
        _need(_finite(observed)and abs(observed-row['native_time_seconds'])<=1e-6,'Audit/native sample clocks differ')
    final=window[-1]['audit']
    for key in('scoop_count','pour_count'):
        _need(type(final.get(key))is int and final[key]==2,'Final actual '+key+' must equal2')
    return dict(qualified_final_16_seconds=True,qualified_samples=QUALIFIED_SAMPLES,
        actual_window_samples=161,actual_window_start=times[0],actual_window_end=times[-1],
        actual_window_elapsed_seconds=elapsed,final_scoops=2,final_pours=2,
        natural_arm_samples_all_valid=True,thresholds_relaxed=False,visual_review_required=True)


def _plain(value):
    """Keep failed numerical evidence explicit rather than dumping invalid JSON."""
    if is_dataclass(value)and not isinstance(value,type):return _plain(asdict(value))
    if isinstance(value,dict):return {str(k):_plain(v)for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_plain(v)for v in value]
    if isinstance(value,float)and not math.isfinite(value):return dict(nonfinite_float=repr(value))
    if value is None or isinstance(value,(str,int,float,bool)):return value
    if hasattr(value,'tolist'):return _plain(value.tolist())
    if hasattr(value,'item'):return _plain(value.item())
    if isinstance(value,Path):return str(value)
    raise TypeError('Unsupported native calibration evidence type: '+type(value).__name__)


def _write(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(_plain(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def _pose_packet(human):
    from .dinner_human_transport_motion_v9 import _state
    state=_state(human)
    return dict(joints=list(state.joints),offset_columns=state.offset,base_columns=state.base,
        actual_base_position=list(_point(human.base_pos)),actual_base_yaw=float(human.base_rot))


def _plan_packet(work):
    return dict(keyframe_joints=[list(frame)for frame in work.keyframes],key_phases=list(work.key_phases),
        spherical_starts=list(work.spherical_starts),targets=deepcopy(work.targets),
        ik_receipts=deepcopy(work.ik_receipts),fixed_base=work.fixed_base,fixed_offset=work.fixed_offset,
        actual_drawable_bindings=deepcopy(work.frame_receipts),
        anatomical_references=deepcopy(getattr(work,'_v9_references',[])),
        neutral_workspace_reference=deepcopy(getattr(work,'neutral_workspace_reference',None)),
        portion_world_tilt_authoring=deepcopy(getattr(work,'portion_world_tilt_authoring',None)),
        native_pose_details=deepcopy(work.pose.details),cycle_seconds=work.cycle_seconds,cycles=work.cycles,
        original_guards_preserved=True)


class CalibrationBudgetExceeded(RuntimeError):
    pass


def calibrate_natural_portion(env,out,*,objects,pot_food,ladle,gm,select_tool_hand,
                              restore_transport_hand,candidate_provider,soup_bowls,
                              max_native_seconds=600.,max_wall_seconds=1200.,capture=None):
    """Setup-only calibration; failures persist evidence then raise, never retry.

    Each public candidate is considered at most once. A returned plan certifies
    only the timed work geometry; pickup/return animation and RGB quality remain
    separate checks. ``capture`` may optionally save the current staged RGB and
    accepts ``(bowl_name, candidate_index, sample_record)`` without advancing time.
    """
    import magnum as mn
    import habitat_sim
    from .dinner_human_transport_motion_v9 import _state,_apply_state
    from .dinner_locomotion_v7 import _matrix_snapshot
    from .dinner_work_motion_v9 import set_natural_portion_pose
    _need(_finite(max_native_seconds)and 0<max_native_seconds<=600.,'Native calibration budget must be <=600 seconds')
    _need(_finite(max_wall_seconds)and 0<max_wall_seconds<=1200.,'Wall calibration budget must be <=1200 seconds')
    _need(callable(candidate_provider)and callable(select_tool_hand)and callable(restore_transport_hand),'Explicit operator callbacks required')
    _need(isinstance(soup_bowls,(list,tuple))and len(soup_bowls)==2 and set(soup_bowls)==set(EXPECTED_BOWLS),'Two exact authored serving bowls required')
    _need(not gm.is_grasped,'Start calibration with an empty native human hand')
    sim=env.sim if hasattr(env,'sim')else env;human=sim.agents_mgr[1].articulated_agent
    out=Path(out);evidence=out/'natural_portion_calibration'
    _need(not evidence.exists()and not(out/'portion_stance_calibration.json').exists(),'Fresh calibration evidence and plan paths required')
    evidence.mkdir(parents=True,exist_ok=False)
    pot=objects['meal_pot'];original=_state(human);ladle_rest=mn.Matrix4(ladle.transformation)
    native_start=float(sim.get_world_time());wall_start=time.monotonic();physics_steps=0;attempts=[];chosen={};probes={};final_cleaned=False
    original_root=_point(human.base_pos)
    geometry=dict(pot_world_position=list(_point(pot.translation)),
        bowl_world_positions={key:list(_point(objects[key].translation))for key in soup_bowls},
        native_ids={key:int(objects[key].object_id)for key in('meal_pot',*soup_bowls)},ladle_native_id=int(ladle.object_id))
    _need(len(set(geometry['native_ids'].values())|{geometry['ladle_native_id']})==4,'Pot, two bowls and ladle require distinct actual native IDs')
    summary=dict(status='RUNNING_OPERATOR_ONLY_NATURAL_PORTION_CALIBRATION',model_requests=0,training_steps=0,task_trials=0,
        human_motion_profile='natural_v9',max_candidates_per_bowl=12,max_native_seconds=max_native_seconds,
        max_wall_seconds=max_wall_seconds,operator_initial_repositioning=True,full_reference_must_walk=True,
        initial_human_pose=_pose_packet(human),geometry=geometry,visual_review_required=True,
        tool_pickup_return_animations_validated=False,attempts=attempts)

    def budget():
        native=float(sim.get_world_time())-native_start;wall=time.monotonic()-wall_start
        if native>max_native_seconds+1e-6 or wall>max_wall_seconds:
            raise CalibrationBudgetExceeded('Bounded calibration budget exceeded: native='+str(native)+' wall='+str(wall))

    def save_summary():
        summary.update(native_elapsed_seconds=float(sim.get_world_time())-native_start,
            wall_elapsed_seconds=time.monotonic()-wall_start,physics_steps=physics_steps,chosen_stances=chosen)
        _write(out/'portion_natural_calibration_result.json',summary)

    def clean(work):
        errors=[]
        if gm.is_grasped:
            if gm.snap_idx==ladle.object_id:
                try:gm.desnap(force=True)
                except Exception as error:errors.append('owned_desnap: '+repr(error))
            else:errors.append('unexpected_foreign_native_grasp_left_untouched: '+str(gm.snap_idx))
        if work is not None:
            try:work.restore()
            except Exception as error:errors.append('pose_restore: '+repr(error))
        try:
            _apply_state(human,original);ladle.transformation=mn.Matrix4(ladle_rest);restore_transport_hand()
        except Exception as error:errors.append('operator_restore: '+repr(error))
        if gm.is_grasped:errors.append('native_grasp_still_occupied')
        actual=_state(human)
        pose_error=max([abs(a-b)for a,b in zip(actual.joints,original.joints)]+
            [abs(actual.base[c][r]-original.base[c][r])for c in range(4)for r in range(4)]+
            [abs(actual.offset[c][r]-original.offset[c][r])for c in range(4)for r in range(4)])
        if pose_error>1e-5:errors.append('original_native_pose_not_restored: '+str(pose_error))
        return dict(owned_hand_empty=not gm.is_grasped,actual_original_pose_max_error=pose_error,
            transport_hand_restore_called=True,errors=errors)

    try:
        # Explicit operator visual setup only: this never changes workflow
        # washed/added/cooked state or fills either serving bowl.
        pot_food.set_filled(True,hot=False);pot_food.update(0)
        summary['operator_filled_pot_visual_only_not_task_credit']=True
        _write(evidence/'initial_geometry.json',dict(geometry,actual_original_human_root=list(original_root),pot_visual=pot_food.audit()))
        save_summary()
        for name in soup_bowls:
            budget();candidates=candidate_provider(name)
            _need(isinstance(candidates,(tuple,list))and 1<=len(candidates)<=12,'Provide one to12 bounded public native stance points')
            seen=set();accepted=False
            for index,value in enumerate(candidates):
                budget();work=None;fatal=None
                attempt=dict(bowl=name,candidate_index=index,requested_stance=list(_point(value)),accepted=False,
                    native_time_before=float(sim.get_world_time()),wall_seconds_before=time.monotonic()-wall_start,
                    operator_initial_repositioning=True,task_trials=0,model_requests=0)
                attempts.append(attempt);folder=evidence/name/('candidate_%02d'%index);folder.mkdir(parents=True,exist_ok=False)
                samples=[]
                try:
                    _apply_state(human,original)
                    stance=_point(sim.pathfinder.snap_point(mn.Vector3(value)))
                    _need(math.dist(stance,_point(value))<=.01,'Provided public candidate is not this actual navmesh point')
                    key=tuple(round(v,4)for v in stance)
                    _need(key not in seen,'Duplicate actual native candidate point')
                    seen.add(key)
                    start=sim.pathfinder.snap_point(mn.Vector3(original_root));_point(start)
                    path=habitat_sim.ShortestPath();path.requested_start=start;path.requested_end=mn.Vector3(stance)
                    _need(sim.pathfinder.find_path(path),'No actual navmesh path from original human base')
                    _need(_finite(float(path.geodesic_distance))and float(path.geodesic_distance)>=0
                          and len(path.points)>=1,'Actual native route has invalid distance/points')
                    attempt.update(stance=list(stance),actual_navmesh_route=dict(start=list(_point(start)),
                        end=list(stance),geodesic_distance=float(path.geodesic_distance),points=[list(_point(p))for p in path.points]))
                    center=tuple((a+b)*.5 for a,b in zip(_point(pot.translation),_point(objects[name].translation)))
                    human.base_pos=mn.Vector3(stance);human.base_rot=math.atan2(-(center[2]-stance[2]),center[0]-stance[0]);human.update()
                    select_tool_hand();_need(int(gm.ee_index)==1 and not gm.is_grasped,'Select empty anatomical right EE1 before native portion fitting')
                    attempt['actual_setup_pose']=_pose_packet(human);_write(folder/'attempt.json',attempt)
                    planned_at=float(sim.get_world_time());work=set_natural_portion_pose(env,pot,ladle,objects[name],planned_at,gm,
                        soup_object=pot_food.props[0][0],cycle_seconds=8.,cycles=2)
                    _write(folder/'native_keyframe_plan.json',_plan_packet(work));budget()
                    _need(abs(float(sim.get_world_time())-planned_at)<=1e-7,'Paused natural factory advanced native time')
                    attempt['keyframe_qualification']=qualify_natural_keyframes(work.ik_receipts)
                    gm.snap_to_obj(ladle.object_id,force=True,keep_T=work.keep_transform)
                    work.apply(float(sim.get_world_time()))
                    samples.append(dict(native_time_seconds=float(sim.get_world_time()),audit=work.audit()))
                    for step in range(TIMED_STEPS):
                        budget()
                        if float(sim.get_world_time())-native_start+DT>max_native_seconds+1e-6:
                            raise CalibrationBudgetExceeded('Insufficient remaining native budget for another0.1s sample')
                        sim.step_physics(DT);physics_steps+=1;pot_food.update(physics_steps)
                        work.apply(float(sim.get_world_time()));record=dict(native_time_seconds=float(sim.get_world_time()),audit=work.audit())
                        samples.append(record)
                        if capture is not None:
                            captured_at=float(sim.get_world_time());capture(name,index,deepcopy(record))
                            _need(abs(float(sim.get_world_time())-captured_at)<=1e-7,'Optional capture advanced native time')
                    budget();qualification=qualify_natural_portion_trial(samples)
                    layout_drift=max([math.dist(_point(pot.translation),geometry['pot_world_position'])]+
                        [math.dist(_point(objects[key].translation),geometry['bowl_world_positions'][key])for key in soup_bowls])
                    _need(layout_drift<=1e-4,'Actual pot/bowl layout changed during timed calibration')
                    attempt.update(accepted=True,status='QUALIFIED_TIMED_WORK_REQUIRES_VISUAL_REVIEW',qualification=qualification,
                        final_audit=deepcopy(samples[-1]['audit']),maximum_layout_position_drift_m=layout_drift)
                    chosen[name]=list(stance);probes[name]=dict(candidate_index=index,evidence_directory=str(folder),qualification=qualification)
                    accepted=True
                except Exception as error:
                    attempt.update(status='REJECTED_CANDIDATE',error=repr(error),traceback=traceback.format_exc(),
                        actual_reachability_precheck=deepcopy(getattr(error,'reachability_receipt',None)),
                        actual_pose_after_factory_or_trial_failure=_pose_packet(human),
                        failure_pose_scope='ACTUAL_POST_EXCEPTION_STATE_FACTORY_MAY_HAVE_RESTORED_ITS_INTERNAL_POSE',
                        actual_native_ladle_transform=_matrix_snapshot(ladle.transformation))
                    if isinstance(error,CalibrationBudgetExceeded):fatal=error
                finally:
                    try:_write(folder/'actual_samples.json',samples)
                    finally:cleanup=clean(work)
                    attempt.update(cleanup=cleanup,native_time_after=float(sim.get_world_time()),wall_seconds_after=time.monotonic()-wall_start)
                    _write(folder/'attempt.json',attempt);save_summary()
                    if cleanup['errors']:raise RuntimeError('Native calibration cleanup failed: '+str(cleanup['errors']))
                if fatal is not None:raise fatal
                budget()
                if accepted:break
            if not accepted:raise RuntimeError('No bounded public stance qualified natural portion for '+name+'; failed attempts preserved')
        _need(set(chosen)==set(soup_bowls),'Both bowls must qualify before publishing any stance plan')
        final_cleanup=clean(None);summary['final_cleanup']=final_cleanup
        if final_cleanup['errors']:raise RuntimeError('Final natural calibration cleanup failed: '+str(final_cleanup['errors']))
        final_cleaned=True
        plan=dict(schema='dinner_v8_native_portion_stance_calibration_v1',human_motion_profile='natural_v9',
            stances=chosen,pot_world_position=geometry['pot_world_position'],bowl_world_positions=geometry['bowl_world_positions'],
            source='bounded public native navmesh plus73 anatomical keyframes and actual16s two-cycle portion probe',
            full_reference_must_walk=True,operator_initial_repositioning=True,model_requests=0,training_steps=0,task_trials=0,
            cycle_seconds=8.,cycles=2,qualified_seconds_per_bowl=16.,scoops_per_bowl=2,pours_per_bowl=2,
            visual_review_required=True,visual_review_passed=False,tool_pickup_return_animations_validated=False,
            calibration_evidence=str(evidence),qualified_probes=probes)
        _write(out/'portion_stance_calibration.json',plan)
        summary.update(status='NATURAL_PORTION_STANCES_QUALIFIED_REQUIRES_VISUAL_REVIEW',calibration_success=True,
            qualified_probes=probes,plan=str(out/'portion_stance_calibration.json'))
        save_summary()
        return dict(status=summary['status'],human_motion_profile='natural_v9',calibration_success=True,
            model_requests=0,training_steps=0,task_trials=0,physics_steps=physics_steps,
            native_seconds=float(sim.get_world_time())-native_start,visual_review_passed=False,
            full_reference_must_walk=True,plan=str(out/'portion_stance_calibration.json'))
    except Exception as error:
        summary.update(status='NATURAL_PORTION_CALIBRATION_FAILED_NO_PLAN',calibration_success=False,
            error=repr(error),traceback=traceback.format_exc())
        save_summary();raise
    finally:
        if not final_cleaned:
            cleanup=clean(None);summary['final_cleanup']=cleanup;save_summary()
            if cleanup['errors']:raise RuntimeError('Final natural calibration cleanup failed: '+str(cleanup['errors']))
