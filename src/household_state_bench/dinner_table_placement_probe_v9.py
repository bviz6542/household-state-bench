"""Bounded operator-staged native dining placement QA, never a task/model run.

Only fixture layout and actor approach setup are teleported. Pickup, upright
recovery, lower, native release and retract use the existing timed motions.
No released object is corrected to its target position.
"""
from copy import deepcopy
import json
import math
from pathlib import Path


SETTINGS=('plate_1','plate_2','spoon_1','spoon_2','napkin_1','napkin_2','bread_side')
BOWLS=('soup_bowl_1','soup_bowl_2')


def run_table_placement_probe(env,out,*,objects,stations,place,actual,destination_route,
                              transport_destination_position,native_support,frame,max_native_seconds=80.,
                              table_release_check=None):
    import numpy as np
    import magnum as mn
    import habitat_sim
    import imageio
    from PIL import Image,ImageDraw
    from .dinner_human_transport_motion_v9 import (
        _state,_apply_state,set_human_pickup_motion,set_human_place_motion)
    from .dinner_carry_recovery_v9 import set_upright_carry_recovery
    from .dinner_locomotion_v7 import (
        _matrix_snapshot,_matrix_from_snapshot,lower_body_slices,merge_lower_body,wrapped_angle)
    from .dinner_motion_showcase_v9 import _anchor_showcase_setup
    from .workspace_pose import controller

    requested=float(max_native_seconds)
    if not math.isfinite(requested)or requested<=0:raise ValueError('Positive finite native QA bound required')
    bound=min(80.,requested);sim=env.sim;out=Path(out);out.mkdir(parents=True,exist_ok=True)
    human=sim.agents_mgr[1].articulated_agent;gm=sim.agents_mgr[1].grasp_mgr
    started=float(sim.get_world_time());lower=lower_body_slices(human.sim_obj)
    sdk=controller(env,1);ids={name:int(objects[name].object_id)for name in(*SETTINGS,*BOWLS)}
    report=dict(schema='dinner_v9_native_table_placement_probe_v1',status='DINING_PLACEMENT_ENGINEERING_RUNNING',
        mode='OPERATOR_STAGED_NATIVE_PRIMITIVE_QA_NOT_TASK_OR_MODEL',task_trials=0,model_requests=0,training_steps=0,
        workflow_work_credit=0,explicit_fixture_placement=True,explicit_actor_approach_repositioning=True,
        walking_validated=False,full_task_success=False,native_ready=False,native_start_time_seconds=started,
        maximum_native_seconds=bound,requested_maximum_native_seconds=requested,initial_native_ids=ids,
        settings_fixture_ids=list(SETTINGS),bowl_ids=list(BOWLS),placements={},records=[],frames=0,
        table_release_check_provided=table_release_check is not None,object_position_correction_after_release=False)
    writer=None;active_case=None

    def save():
        (out/'dining_placement_qa.json').write_text(json.dumps(report,indent=2,default=str))

    def snapshot(name):
        pose=_state(human);obj=objects[name]
        return dict(native_time_seconds=float(sim.get_world_time()),human_base_position=list(human.base_pos),
            human_base_yaw=float(human.base_rot),human_base_columns=[list(v)for v in pose.base],
            human_offset_columns=[list(v)for v in pose.offset],human_native_joint_positions=list(pose.joints),
            actual_hand_world=[list(human.ee_transform(h).translation)for h in(0,1)],native_object_id=int(obj.object_id),
            actual_object_columns=[list(v)for v in _matrix_snapshot(obj.transformation)],
            native_gm_is_grasped=bool(gm.is_grasped),native_gm_snap_idx=gm.snap_idx,native_gm_ee_index=int(gm.ee_index))

    def capture(name,phase,audit=None,selected=False):
        nonlocal writer
        now=float(sim.get_world_time())
        if now-started>bound+1e-6:raise RuntimeError('Dining placement QA exceeded bounded native time')
        image=frame()
        image=image.copy()if isinstance(image,Image.Image)else Image.fromarray(np.asarray(image)).convert('RGB')
        ImageDraw.Draw(image).rectangle((0,0,image.width,68),fill=(15,25,32))
        ImageDraw.Draw(image).text((15,12),'DINING PLACEMENT QA | OPERATOR STAGED | NO TASK / MODEL',fill='white')
        ImageDraw.Draw(image).text((15,37),'%s | %s | native %.1fs'%(name,phase,now),fill=(100,220,220))
        if writer is None:writer=imageio.get_writer(str(out/'dining_placement_qa.mp4'),fps=10,codec='libx264',quality=8,macro_block_size=1)
        writer.append_data(np.asarray(image.convert('RGB')));index=report['frames'];report['frames']+=1
        report['records'].append(dict(frame=index,object_id=name,phase=phase,native_time_seconds=now,
            audit=deepcopy(audit),actual=snapshot(name)))
        if selected or index%10==0:image.save(out/('%s_%s_%05d.png'%(name,phase,index)))

    def step():
        if float(sim.get_world_time())-started+.1>bound+1e-6:raise RuntimeError('Dining placement QA native bound reached')
        sim.step_physics(.1)

    def update_hold(obj,keep):
        if not gm.is_grasped or gm.snap_idx!=obj.object_id or int(gm.ee_index)!=0:
            raise RuntimeError('Dining QA lost the same native held bowl')
        if getattr(gm,'_kinematic_mode',False)is True:
            if not hasattr(gm,'_keep_T'):raise RuntimeError('Unsupported native kinematic grasp layout')
            gm._keep_T=mn.Matrix4(keep)
        gm.update_object_to_grasp()

    def actor_setup(point,target,carrying):
        before=float(sim.get_world_time());receipt=None;stopped=False
        for _ in range(3):
            receipt=_anchor_showcase_setup(human,sim.pathfinder,point,target,mn.Vector3)
            if not receipt['actual_navmesh_setup_valid']:raise RuntimeError('Dining QA requires actual navmesh actor setup: '+str(receipt))
            base=_state(human).base;sdk.reset(_matrix_from_snapshot(mn,base));sdk.calculate_stop_pose()
            values=merge_lower_body(list(human.sim_obj.joint_positions),list(sdk.joint_pose),lower)if carrying else list(sdk.joint_pose)
            human.set_joint_transform(values,sdk.obj_transform_offset,_matrix_from_snapshot(mn,base));human.update()
            actual_point=np.asarray(human.base_pos,dtype=float)
            if np.linalg.norm(actual_point-np.asarray(point))>.002:raise RuntimeError('Dining QA stopped actor left authoritative navmesh point')
            desired=math.atan2(-float(target[2]-point[2]),float(target[0]-point[0]))
            if abs(wrapped_angle(desired-float(human.base_rot)))<=.025:stopped=True;break
        if not stopped:raise RuntimeError('Dining QA actual stopped carrying heading failed')
        if abs(float(sim.get_world_time())-before)>1e-7:raise RuntimeError('Dining QA actor setup advanced native time')
        return dict(navmesh=receipt,actual_stopped_heading_verified=True,operator_repositioning=True,walking_proof=False)

    def source_plan(name):
        obj=objects[name];target=np.asarray(obj.translation,dtype=float);original=_state(human)
        original_object=_matrix_snapshot(obj.transformation);clock=float(sim.get_world_time());choices={};attempts=[]
        start=sim.pathfinder.snap_point(human.base_pos)
        for radius in(.30,.40,.55,.75,.95,1.15):
            for angle in np.linspace(0.,2*math.pi,16,endpoint=False):
                wanted=target+np.asarray([radius*math.cos(angle),0.,radius*math.sin(angle)]);wanted[1]=.18
                point=np.asarray(sim.pathfinder.snap_point(mn.Vector3(wanted)),dtype=float)
                if not np.isfinite(point).all():continue
                path=habitat_sim.ShortestPath();path.requested_start=start;path.requested_end=mn.Vector3(point)
                if sim.pathfinder.find_path(path):
                    score=(abs(float(np.linalg.norm((point-target)[[0,2]]))-.40),float(path.geodesic_distance))
                    choices[tuple(round(float(v),3)for v in point)]=(score,point)
        for _,point in sorted(choices.values(),key=lambda row:row[0])[:12]:
            _apply_state(human,original)
            try:
                setup=actor_setup(point,target,False)
                motion=set_human_pickup_motion(env,obj,clock,gm,human_uid=1,hand=0)
                attempts.append(dict(stance=point.tolist(),fit=True,setup=setup,duration_seconds=motion.duration_seconds))
                if abs(float(sim.get_world_time())-clock)>1e-7 or _matrix_snapshot(obj.transformation)!=original_object:
                    raise RuntimeError('Dining source planning changed native object/time')
                return motion,attempts
            except RuntimeError as error:attempts.append(dict(stance=point.tolist(),fit=False,error=str(error)))
        _apply_state(human,original)
        error=RuntimeError('No bounded actual source stance passed unchanged pickup geometry: '+str(attempts))
        error.source_attempts=attempts;raise error

    def animate(name,phase,motion,during):
        motion.apply(float(sim.get_world_time()));during(motion)
        capture(name,phase,motion.audit(),True)
        for _ in range(90):
            step();motion.apply(float(sim.get_world_time()));during(motion)
            audit=motion.audit();capture(name,phase,audit)
            if audit.get('completed'):
                capture(name,phase+'_complete',audit,True);return audit
        raise RuntimeError('Bounded dining '+phase+' did not complete actual motion evidence')

    try:
        if gm.is_grasped:raise RuntimeError('Dining fixture QA requires initially empty human hand')
        if int(gm.ee_index)!=0:raise RuntimeError('Dining fixture QA requires actual transport EE0')
        for name in SETTINGS:place(objects[name],'dining_table',name);actual[name]='dining_table'
        for name in BOWLS:place(objects[name],'serving_counter',name);actual[name]='serving_counter'
        report['fixture_settings']={name:snapshot(name)for name in SETTINGS};save()
        for name in BOWLS:
            active_case=name;obj=objects[name];row=dict(object_id=name,initial_native_id=ids[name],status='RUNNING',
                same_native_id=False,native_dining_support=False,grasp_released=False,place_complete=False)
            report['placements'][name]=row;motion,attempts=source_plan(name);row['source_approach_attempts']=attempts
            keep=None
            def pickup_update(active):
                nonlocal keep
                audit=active.audit()
                if audit.get('ready_to_grasp'):
                    keep=mn.Matrix4(active.keep_transform)
                    gm.snap_to_obj(obj.object_id,force=True,keep_T=keep);update_hold(obj,keep);active.acknowledge_grasp()
                if gm.is_grasped:update_hold(obj,keep)
            row['pickup_final']=animate(name,'pickup',motion,pickup_update)
            recovery=set_upright_carry_recovery(env,obj,float(sim.get_world_time()),gm,human_uid=1,hand=0)
            row['upright_carry_final']=animate(name,'upright_carry',recovery,lambda active:update_hold(obj,keep))
            event=dict(transport_id='table_probe_'+name,actor='human',source='serving_counter',destination='dining_table',object_id=name)
            path=destination_route(1,event)
            selected=np.asarray(transport_destination_position(1,event),dtype=float).copy()
            if selected.shape!=(3,)or not np.isfinite(selected).all():raise RuntimeError('Dining allocator returned invalid frozen position')
            endpoint=np.asarray(path[-1]if path else human.base_pos,dtype=float)
            row.update(event=event,frozen_selected_position=selected.tolist(),selected_route_points=[list(p)for p in path],
                destination_operator_setup=actor_setup(endpoint,selected,True))
            update_hold(obj,keep)
            local_grip=obj.transformation.inverted().transform_point(human.ee_transform(0).translation)
            desired=mn.Matrix4.from_(obj.rotation.to_matrix(),mn.Vector3(selected));grip_target=desired.transform_point(local_grip)
            motion=set_human_place_motion(env,obj,list(grip_target),float(sim.get_world_time()),gm,human_uid=1,hand=0)
            row['actual_place_hand_target']=list(grip_target)
            def place_update(active):
                if gm.is_grasped:update_hold(obj,keep)
                audit=active.audit()
                if audit.get('ready_to_release'):
                    residual=float(np.linalg.norm(np.asarray(obj.translation)-selected))
                    if residual>.08:raise RuntimeError('Dining lower missed frozen actual object target by morethan8cm')
                    gm.desnap(force=True)
                    if gm.is_grasped:raise RuntimeError('Dining actual desnap did not empty native hand')
                    supported=bool(native_support(name,'dining_table'))
                    row.update(actual_release=snapshot(name),selected_position_residual_m=residual,
                        native_dining_support=supported,grasp_released=not gm.is_grasped)
                    if not supported:raise RuntimeError('Native released bowl lacks actual dining support')
                    if table_release_check is not None:
                        row['table_release_check']=table_release_check(name,event);row['table_release_check_verified']=True
                    else:row['table_release_check_verified']=False
                    active.acknowledge_release();actual[name]='dining_table'
            row['place_final']=animate(name,'place',motion,place_update)
            row.update(same_native_id=int(obj.object_id)==ids[name],place_complete=row['place_final'].get('completed')is True,
                native_dining_support=bool(native_support(name,'dining_table')),grasp_released=not gm.is_grasped,
                status='VERIFIED_ACTUAL_NATIVE_PLACEMENT',final_actual=snapshot(name))
            if not all(row[k]is True for k in('same_native_id','place_complete','native_dining_support','grasp_released','table_release_check_verified')):
                raise RuntimeError('Dining placement final evidence incomplete')
            save()
        report['all_placements_verified']=set(report['placements'])==set(BOWLS)and all(
            all(row.get(key)is True for key in('same_native_id','place_complete','native_dining_support','grasp_released','table_release_check_verified'))
            for row in report['placements'].values())
        report['status']='DINING_PLACEMENT_ENGINEERING_PASS'if report['all_placements_verified']else'DINING_PLACEMENT_ENGINEERING_FAIL'
    except Exception as error:
        report.update(status='DINING_PLACEMENT_ENGINEERING_FAIL',all_placements_verified=False,failure=repr(error),failed_object_id=active_case)
        if hasattr(error,'source_attempts'):report['failed_source_approach_attempts']=error.source_attempts
        if active_case is not None:
            report['placements'][active_case].update(status='FAILED',failure=repr(error),actual_at_failure=snapshot(active_case))
            try:capture(active_case,'FAILED',dict(error=repr(error)),True)
            except Exception as capture_error:report['failure_capture_error']=repr(capture_error)
    finally:
        try:
            if gm.is_grasped:gm.desnap(force=True)
            report['human_hand_empty_after_cleanup']=not gm.is_grasped
        except Exception as error:
            report.update(cleanup_error=repr(error),status='DINING_PLACEMENT_ENGINEERING_FAIL',all_placements_verified=False)
        if writer is not None:
            try:writer.close()
            except Exception as error:
                report.update(video_close_error=repr(error),status='DINING_PLACEMENT_ENGINEERING_FAIL',all_placements_verified=False)
        report.update(native_end_time_seconds=float(sim.get_world_time()),native_elapsed_seconds=float(sim.get_world_time())-started,
            environment_close_owned_by_caller=True)
        save()
    return report
