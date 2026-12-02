"""Bounded native RGB authoring check; explicit staged setup, never a task run.

The camera and initial actor placements are operator tools. No image from this
probe is sent to a model and no workflow work/success credit is produced.
"""
import json
import math
from pathlib import Path
from copy import deepcopy


WASH_MATERIAL_IDS=('tomato_a','tomato_b','potato','carrot','onion')
WASH_APPROACH_OFFSETS=(0.,.05,.10)


def wash_material_config(material_id,width,sink_position,*,front_offset_world_x_m=0.):
    """Match the full native wash geometry; do not use the old .12m default."""
    target=[float(v)for v in sink_position];width=float(width);offset=float(front_offset_world_x_m)
    if material_id not in WASH_MATERIAL_IDS or len(target)!=3 or not all(math.isfinite(v)for v in target+[width,offset])or width<=0 or offset not in WASH_APPROACH_OFFSETS:
        raise ValueError('Known wash material, actual width and sink position required')
    target[0]+=offset;target[1]-=.02
    return dict(material_id=material_id,actual_world_aabb_width_m=width,target_world=target,
                front_offset_world_x_m=offset,
                hand_separation_m=min(.15,max(.075,width*.95)),
                source='same_native_full_wash_size_formula_and_sink_target')


def navmesh_setup_receipt(planned,actual,actual_resnapped):
    points=[tuple(float(v)for v in p)for p in(planned,actual,actual_resnapped)]
    if any(len(p)!=3 for p in points):raise ValueError('Three actual world vectors required')
    finite=all(math.isfinite(v)for p in points for v in p)
    distance=lambda a,b:math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))
    anchor_error=distance(points[0],points[1])if finite else None
    navmesh_error=distance(points[1],points[2])if finite else None
    return dict(planned_snapped_world=list(points[0]),actual_base_world=list(points[1]),
        actual_base_resnapped_world=list(points[2]),planned_to_actual_distance_m=anchor_error,
        actual_to_resnapped_distance_m=navmesh_error,finite=finite,existing_root_tolerance_m=.002,
        actual_navmesh_setup_valid=bool(finite and anchor_error<=.002 and navmesh_error<=.002))


def _anchor_showcase_setup(human,pathfinder,snapped,target,vector3):
    """Apply yaw before native ground anchoring; expose the measured SDK drift."""
    point=tuple(float(v)for v in snapped);target=tuple(float(v)for v in target)
    before=list(human.base_pos)
    desired=math.atan2(-(target[2]-point[2]),target[0]-point[0])
    human.base_rot=desired;after_yaw=list(human.base_pos)
    human.base_pos=vector3(point);human.update()
    actual=tuple(float(v)for v in human.base_pos)
    receipt=navmesh_setup_receipt(point,actual,pathfinder.snap_point(vector3(actual)))
    receipt.update(base_before_yaw_world=before,base_after_yaw_before_anchor_world=after_yaw,
        commanded_yaw=desired,actual_base_yaw=float(human.base_rot),yaw_then_ground_anchor=True)
    return receipt


def wash_approach_calibration_proposal(fixtures):
    """Choose only fully observed5x11 valid work at an actually anchored stance."""
    conditions=[]
    for offset in WASH_APPROACH_OFFSETS:
        rows=[row for row in fixtures if row.get('condition_front_offset_world_x_m')==offset]
        unique=all(sum(row.get('material_id')==material for row in rows)==1 for material in WASH_MATERIAL_IDS)
        def qualified(row):
            return bool(row.get('status')=='RENDERED_REQUIRES_VISUAL_REVIEW'
                and row.get('work_phase_sample_count')==11 and row.get('valid_work_sample_count')==11
                and row.get('all_work_samples_valid')is True
                and(row.get('work_phase_native_span_seconds')or-1.)>=1.-1e-6
                and row.get('setup_navmesh',{}).get('actual_navmesh_setup_valid')is True
                and row.get('actual_gm_empty_after_cleanup')is True
                and row.get('actual_pose_restore_max_error',float('inf'))<=.002
                and row.get('actual_food_restore_max_error',float('inf'))<=1e-6)
        valid=[row for row in rows if qualified(row)]
        conditions.append(dict(front_offset_world_x_m=offset,fixture_count=len(rows),material_ids=[row.get('material_id')for row in rows],
            rendered_fixture_count=sum(row.get('status')=='RENDERED_REQUIRES_VISUAL_REVIEW'for row in rows),
            qualified_fixture_count=len(valid),all_five_materials_qualified=bool(len(rows)==5 and unique and len(valid)==5)))
    eligible=[row['front_offset_world_x_m']for row in conditions if row['all_five_materials_qualified']]
    selected=min(eligible)if eligible else None
    selected_rows=[row for row in fixtures if row.get('condition_front_offset_world_x_m')==selected]if selected is not None else[]
    return dict(schema='dinner_v9_wash_approach_calibration_v1',proposal_only=True,
        status='CALIBRATION_PROPOSAL_REQUIRES_NATIVE_WALK_AND_VISUAL_REVIEW'if selected is not None else'NO_QUALIFIED_CALIBRATION_CONDITION',
        conditions=conditions,chosen_front_offset_world_x_m=selected,
        selected_material_stances={row['material_id']:deepcopy(row['actual_before_factory'])for row in selected_rows},
        selected_material_targets={row['material_id']:deepcopy(row['geometry'])for row in selected_rows},
        expected_material_ids=list(WASH_MATERIAL_IDS),required_valid_work_samples_per_material=11,
        full_reference_must_walk=True,operator_initial_placement_only=True,native_ready=False,
        full_task_success=False,task_trials=0,model_requests=0,workflow_work_credit=0)


def wash_material_sample_summary(audits):
    """Separate captured work samples from validity, including invalid anatomy."""
    work=[a for a in audits if a.get('work_active')is True or a.get('phase')=='work']
    times=[float(a['native_time_seconds'])for a in work if a.get('native_time_seconds')is not None]
    return dict(sample_count=len(audits),work_phase_sample_count=len(work),
        work_phase_native_span_seconds=None if len(times)!=len(work)or not times else times[-1]-times[0],
        valid_work_sample_count=sum(a.get('work_motion_valid')is True for a in work),
        natural_arm_valid_work_sample_count=sum(a.get('natural_arm_pose_valid')is True for a in work),
        rim_clear_work_sample_count=sum(a.get('elbows_and_wrists_above_counter_rim')is True for a in work),
        attachment_fit_work_sample_count=sum(a.get('natural_arms',{}).get('attachment_target_fit')is True for a in work),
        any_valid_work=any(a.get('work_motion_valid')is True for a in work),
        all_work_samples_valid=bool(work)and all(a.get('work_motion_valid')is True for a in work))


def _sample_wash_material(sim,motion,capture,update_food,*,maximum_steps=18,work_samples=11):
    """Bounded .6s entry plus about1s work; invalid work is still recorded."""
    if type(maximum_steps)is not int or type(work_samples)is not int or not 1<=work_samples<=maximum_steps<=18:
        raise ValueError('Bounded wash diagnostic sample count required')
    audits=[deepcopy(motion.audit())];capture(audits[-1]);count=0
    for _ in range(maximum_steps):
        sim.step_physics(.1);motion.apply(float(sim.get_world_time()));update_food()
        audit=deepcopy(motion.audit());audits.append(audit);capture(audit)
        if audit.get('work_active')is True or audit.get('phase')=='work':count+=1
        if count>=work_samples:break
    return audits


def run_motion_showcase(env,out,*,objects,stations,cutting,pot_food,ladle,
                        select_tool_hand,restore_transport_hand,place,portion_stance,max_native_seconds=120.,selected_stage='all',
                        portion_motion_profile='match_human'):
    requested_stages=motion_stages(selected_stage)
    import numpy as np
    import magnum as mn
    import imageio
    from PIL import Image,ImageDraw
    from habitat.sims.habitat_simulator.debug_visualizer import DebugVisualizer
    from .family_visualization import _render
    from .dinner_work_motion_v9 import (set_supported_wash_pose,set_natural_chop_pose,
                                      set_natural_stir_pose,set_natural_portion_pose)
    from .dinner_human_transport_motion_v9 import set_human_pickup_motion,set_human_place_motion
    sim=env.sim;out=Path(out);human=sim.agents_mgr[1].articulated_agent;gm=sim.agents_mgr[1].grasp_mgr
    initial_native_time=float(sim.get_world_time())
    visualizers=[DebugVisualizer(sim,resolution=(720,960))for _ in range(2)]
    writer=imageio.get_writer(str(out/'human_motion_showcase.mp4'),fps=10,codec='libx264',quality=8,macro_block_size=1)
    records=[];stages=[];frames=0;cameras=[];active=None;setup_records=[]
    def save():
        report=dict(
            mode='OPERATOR_STAGED_MOTION_AUTHORING_NOT_TASK_OR_MODEL',model_requests=0,training_steps=0,
            explicit_setup_repositioning=True,requested_stages=list(requested_stages),portion_motion_profile=portion_motion_profile,
            frames=frames,stages=stages,records=records,setup_navmesh_checks=setup_records)
        if any(kind in requested_stages for kind in('wash_materials','wash_approach_calibration')):
            report.update(wash_material_fixture_ids=list(WASH_MATERIAL_IDS),declared_material_fixture_count=15 if 'wash_approach_calibration'in requested_stages else 5,
                wash_materials_diagnostic_only=True,task_trials=0,workflow_work_credit=0)
        (out/'human_motion_showcase.json').write_text(json.dumps(report,indent=2))
    def setup(target,stance=None,work_kind=None):
        nonlocal cameras
        if gm.is_grasped:gm.desnap(force=True)
        restore_transport_hand()
        p=np.asarray(target,dtype=float)
        desired=p+np.asarray([.40,0.,-.03])if stance is None else np.asarray(stance,dtype=float)
        desired[1]=.18
        snapped=sim.pathfinder.snap_point(mn.Vector3(desired))
        if not np.isfinite(np.asarray(snapped)).all():raise RuntimeError('Showcase requires real navmesh setup')
        # SDK yaw can displace the derived ground root when a mocap offset is
        # present. Reanchor AFTER yaw, just as the actual walking code does.
        setup_audit=_anchor_showcase_setup(human,sim.pathfinder,snapped,p,mn.Vector3)
        setup_audit.update(target_world=p.tolist(),requested_stance_world=desired.tolist(),
            native_time_seconds=float(sim.get_world_time()),actual_base_yaw=float(human.base_rot))
        setup_records.append(setup_audit)
        center=p+np.asarray([0.,.22,0.]);room=np.asarray(snapped)-p;room[1]=0.;room/=np.linalg.norm(room)
        side=np.asarray([-room[2],0.,room[0]])
        # High oblique / along-counter views expose palms instead of filming
        # from directly behind the actor. These remain operator-only cameras.
        cameras=[dict(eye=(p+room*distance+side*l+np.asarray([0.,height,0.])).tolist(),target=(p+np.asarray([0.,.10,0.])).tolist())
                 for distance,l,height in((.30,.85,1.15),(.05,-.80,.65))]
        if work_kind=='chop':
            cameras[1]=dict(eye=(p+room*.20+side*.15+np.asarray([0.,.85,0.])).tolist(),
                            target=(p+np.asarray([0.,.04,0.])).tolist())
        if not setup_audit['actual_navmesh_setup_valid']:
            error=RuntimeError('Showcase yaw/reanchor must preserve an actual navmesh stance within2mm: '+str(setup_audit))
            error.setup_receipt=setup_audit;raise error
        return setup_audit
    def capture(stage,audit=None):
        nonlocal frames
        if float(sim.get_world_time())-initial_native_time>max_native_seconds+.001:raise RuntimeError('Motion engineering native-time bound exceeded')
        images=[];metadata=[]
        for visualizer,camera in zip(visualizers,cameras):
            rgb,cam=_render(visualizer,camera,mn.Vector3);images.append(rgb);metadata.append(cam)
        canvas=Image.new('RGB',(1920,770),(20,24,30));canvas.paste(images[0],(0,50));canvas.paste(images[1],(960,50))
        ImageDraw.Draw(canvas).text((20,16),'OPERATOR MOTION QA | '+stage+' | native %.1fs'%float(sim.get_world_time()),fill='white')
        writer.append_data(np.asarray(canvas));frames+=1
        records.append(dict(stage=stage,frame=frames-1,native_time_seconds=float(sim.get_world_time()),audit=audit,cameras=metadata))
        if frames%10==1 or (audit and audit.get('handoff_due')):
            canvas.save(out/('%s_%05d.png'%(stage,frames)))
    def hold(stage,motion,seconds,timed=True):
        for _ in range(round(seconds*10)):
            sim.step_physics(.1)
            motion.apply(float(sim.get_world_time()))if timed else motion.apply()
            pot_food.update(frames);capture(stage,motion.audit())
    def snap(obj,keep):
        gm.snap_to_obj(obj.object_id,force=True,keep_T=keep)
        if getattr(gm,'_kinematic_mode',False)is True:gm._keep_T=keep
        gm.update_object_to_grasp()
    def tool_work(stage,tool,factory,seconds):
        nonlocal active
        from .dinner_tool_transition_v9 import set_tool_work_transition
        rest=mn.Matrix4(tool.transformation)
        active=set_tool_work_transition(env,tool,factory,float(sim.get_world_time()),gm,rest)
        (out/(stage+'_native_pose_fits.json')).write_text(json.dumps(dict(
            scope='actual_paused_native_FK_planning_not_task_progress',
            keyframe_count=len(active.work.keyframes),receipts=active.work.ik_receipts),indent=2,default=str))
        for _ in range(120):
            sim.step_physics(.1);active.apply(float(sim.get_world_time()));capture(stage+'_pickup',active.audit())
            if active.work_active:break
        if not active.work_active:raise RuntimeError('Tool pickup/work entry exceeded bounded native time')
        hold(stage,active,seconds)
        measured=active.audit();active.begin_return(float(sim.get_world_time()))
        for _ in range(90):
            sim.step_physics(.1);active.apply(float(sim.get_world_time()));capture(stage+'_return',active.audit())
            if active.return_complete:break
        if not active.return_complete:raise RuntimeError('Tool return did not finish actual native release')
        return measured
    def pickup_stances(target):
        p=np.asarray(target,dtype=float);choices={}
        for radius in(.3,.4,.55,.7):
            for angle in np.linspace(0.,2*math.pi,8,endpoint=False):
                wanted=p+np.asarray([radius*math.cos(angle),0.,radius*math.sin(angle)]);wanted[1]=.18
                point=np.asarray(sim.pathfinder.snap_point(mn.Vector3(wanted)),dtype=float)
                if np.isfinite(point).all():
                    key=tuple(round(float(v),3)for v in point)
                    choices[key]=point
        return sorted(choices.values(),key=lambda v:abs(np.linalg.norm((v-p)[[0,2]])-.4))[:12]
    food=objects['tomato_a'];knife=cutting.knife
    tool_rests=[(obj,mn.Matrix4(obj.transformation))for obj in(knife,ladle)]
    try:
        for kind in requested_stages:
            row=dict(stage=kind,start_frame=frames);stages.append(row);active=None
            work_final=None
            try:
                if kind=='pickup_place':
                    place(food,'input_counter','tomato_a');destination=mn.Matrix4(food.transformation)
                    destination.translation+=mn.Vector3(0.,0.,.08)
                    row['authoring_reach_fit_attempts']=[]
                    for stance in pickup_stances(food.translation):
                        setup(food.translation,stance)
                        try:
                            active=set_human_pickup_motion(env,food,float(sim.get_world_time()),gm)
                            row['authoring_reach_fit_attempts'].append(dict(stance=stance.tolist(),fit=True));break
                        except RuntimeError as error:
                            row['authoring_reach_fit_attempts'].append(dict(stance=stance.tolist(),fit=False,error=str(error)))
                    if active is None:raise RuntimeError('No bounded real-navmesh pickup stance fitted the unchanged object')
                    for _ in range(90):
                        sim.step_physics(.1);active.apply(float(sim.get_world_time()))
                        a=active.audit()
                        if a['ready_to_grasp']:snap(food,active.keep_transform);active.acknowledge_grasp()
                        if gm.is_grasped:gm.update_object_to_grasp()
                        capture('pickup',active.audit())
                        if active.audit()['completed']:break
                    if not active.audit()['completed']:raise RuntimeError('Pickup did not complete real proximity/grasp gate')
                    grip=(destination@gm._keep_T.inverted()).translation
                    active=set_human_place_motion(env,food,grip,float(sim.get_world_time()),gm)
                    for _ in range(90):
                        sim.step_physics(.1);active.apply(float(sim.get_world_time()));gm.update_object_to_grasp()
                        a=active.audit()
                        if a['ready_to_release']:gm.desnap(force=True);active.acknowledge_release()
                        capture('place',active.audit())
                        if active.audit()['completed']:break
                    if not active.audit()['completed']:raise RuntimeError('Place did not complete real release gate')
                elif kind=='wash':
                    target=np.asarray(stations['sink']).copy();target[1]-=.02
                    setup(target);food.translation=mn.Vector3(target);gm.snap_to_obj(food.object_id,force=True)
                    active=set_supported_wash_pose(env,food,target,grasp_manager=gm,basin_counter_y=float(stations['sink'][1]))
                    hold(kind,active,3.,False)
                    work_final=active.audit()
                    dest=mn.Matrix4(food.transformation);p=np.asarray(stations['sink']).copy();p[0]+=.20;p[2]-=.10
                    p[1]+=-float(food.collision_shape_aabb.min[1])+.006;dest.translation=mn.Vector3(p)
                    active.begin_return(float(sim.get_world_time()),dest)
                    for _ in range(90):
                        sim.step_physics(.1);active.apply(float(sim.get_world_time()));capture('wash_return',active.audit())
                        if active.return_complete:break
                    if not active.return_complete:raise RuntimeError('Wash return did not finish actual native release')
                elif kind in('wash_materials','wash_approach_calibration'):
                    from .dinner_human_transport_motion_v9 import _state,_apply_state
                    fixture_pose=_state(human);row['fixtures']=[]
                    condition_offsets=WASH_APPROACH_OFFSETS if kind=='wash_approach_calibration'else(0.,)
                    for condition_offset,material_id in((offset,material)for offset in condition_offsets for material in WASH_MATERIAL_IDS):
                        food=objects[material_id];original_food=mn.Matrix4(food.transformation)
                        fixture=dict(material_id=material_id,condition_front_offset_world_x_m=condition_offset,
                            start_frame=frames,start_native_time_seconds=float(sim.get_world_time()))
                        row['fixtures'].append(fixture);active=None
                        label=('wash_approach_%03d_'%round(condition_offset*1000)if kind=='wash_approach_calibration'else'wash_materials_')+material_id
                        def snapshot():
                            state=_state(human)
                            return dict(human_base_position=list(human.base_pos),human_base_yaw=float(human.base_rot),
                                human_base_columns=[list(c)for c in state.base],human_offset_columns=[list(c)for c in state.offset],
                                human_native_joint_positions=list(state.joints),
                                actual_hand_world=[list(human.ee_transform(h).translation)for h in(0,1)],
                                food_native_id=int(food.object_id),food_transform_columns=[list(food.transformation[c])for c in range(4)],
                                food_world_aabb_size=list(food.aabb.size()),food_collision_aabb_size=list(food.collision_shape_aabb.size()),
                                native_gm_is_grasped=bool(gm.is_grasped),native_gm_snap_idx=gm.snap_idx,native_gm_ee_index=int(gm.ee_index))
                        try:
                            target=np.asarray(stations['sink'],dtype=float).copy();target[0]+=condition_offset;target[1]-=.02
                            fixture['setup_navmesh']=setup(target);food.translation=mn.Vector3(target);gm.snap_to_obj(food.object_id,force=True)
                            width=max(float(food.aabb.size()[0]),float(food.aabb.size()[2]))
                            config=wash_material_config(material_id,width,stations['sink'],front_offset_world_x_m=condition_offset);fixture['geometry']=config
                            fixture['actual_before_factory']=snapshot()
                            active=set_supported_wash_pose(env,food,target,grasp_manager=gm,
                                basin_counter_y=float(stations['sink'][1]),hand_separation=config['hand_separation_m'])
                            fixture['factory_receipt']=deepcopy(active.receipt)
                            audits=_sample_wash_material(sim,active,lambda audit:capture(label,audit),lambda:pot_food.update(frames))
                            fixture.update(status='RENDERED_REQUIRES_VISUAL_REVIEW',final_audit=deepcopy(audits[-1]),
                                actual_after_sampling=snapshot(),**wash_material_sample_summary(audits),
                                wash_return_attempted=False,validity_is_independent_of_rendered_status=True)
                        except Exception as error:
                            fixture.update(status='FAILED_AUTHORING',error=repr(error),actual_at_failure=snapshot(),wash_return_attempted=False)
                            if hasattr(error,'setup_receipt'):fixture['setup_navmesh']=deepcopy(error.setup_receipt)
                            if active is not None:
                                try:fixture['failure_audit']=deepcopy(active.audit())
                                except Exception as audit_error:fixture['failure_audit_error']=repr(audit_error)
                            capture(label+'_FAILED',dict(fixture=deepcopy(fixture)))
                        finally:
                            if gm.is_grasped:gm.desnap(force=True)
                            if active is not None:active.restore()
                            _apply_state(human,fixture_pose);food.transformation=mn.Matrix4(original_food);restore_transport_hand()
                            state=_state(human)
                            fixture.update(end_frame=frames,end_native_time_seconds=float(sim.get_world_time()),
                                explicit_fixture_cleanup=True,actual_gm_empty_after_cleanup=not gm.is_grasped,
                                actual_pose_restore_max_error=max(
                                    max(abs(state.base[c][r]-fixture_pose.base[c][r])for c in range(4)for r in range(4)),
                                    max(abs(state.offset[c][r]-fixture_pose.offset[c][r])for c in range(4)for r in range(4)),
                                    max(abs(a-b)for a,b in zip(state.joints,fixture_pose.joints))),
                                actual_food_restore_max_error=max(abs(food.transformation[c][r]-original_food[c][r])for c in range(4)for r in range(4)))
                            active=None;save()
                    work_final=dict(diagnostic_only=True,material_fixture_ids=list(WASH_MATERIAL_IDS),material_fixture_count=len(row['fixtures']),
                        expected_material_fixture_count=len(condition_offsets)*len(WASH_MATERIAL_IDS),condition_front_offsets_world_x_m=list(condition_offsets),
                        rendered_fixture_count=sum(x['status']=='RENDERED_REQUIRES_VISUAL_REVIEW'for x in row['fixtures']),
                        any_valid_work_fixture_count=sum(x.get('any_valid_work')is True for x in row['fixtures']),
                        material_validity={x['material_id']:x.get('any_valid_work',False)for x in row['fixtures']},
                        model_requests=0,task_trials=0,workflow_work_credit=0,wash_return_attempted=False)
                    if kind=='wash_approach_calibration':
                        proposal=wash_approach_calibration_proposal(row['fixtures'])
                        work_final['calibration_proposal']=proposal;row['conditions']=proposal['conditions']
                        (out/'wash_approach_calibration.json').write_text(json.dumps(proposal,indent=2))
                elif kind=='chop':
                    place(food,'chopping_board','tomato_a');setup(food.translation,work_kind='chop');select_tool_hand()
                    work_final=tool_work(kind,knife,lambda:set_natural_chop_pose(env,food,cutting,native_time_seconds=float(sim.get_world_time()),grasp_manager=gm,food_position=food.translation),4.2)
                elif kind=='stir':
                    setup(stations['pot']);select_tool_hand();pot_food.set_filled(True,hot=False)
                    work_final=tool_work(kind,ladle,lambda:set_natural_stir_pose(env,objects['meal_pot'],ladle,float(sim.get_world_time()),gm,soup_object=pot_food.props[0][0],soup_radius=pot_food.radius),6.4)
                else:
                    pot_food.set_filled(True,hot=False);pot_food.update(frames)
                    bowl=objects['soup_bowl_1'];setup(stations['pot'],portion_stance('soup_bowl_1'));select_tool_hand()
                    midpoint=(np.asarray(objects['meal_pot'].translation)+np.asarray(bowl.translation))*.5
                    delta=midpoint-np.asarray(human.base_pos);human.base_rot=math.atan2(-float(delta[2]),float(delta[0]));human.update()
                    if portion_motion_profile=='legacy':
                        from .dinner_portion_motion_v8 import set_ladle_portion_pose,plan_legacy_portion_facing
                        facing=plan_legacy_portion_facing(env,objects['meal_pot'],bowl,soup_object=pot_food.props[0][0])
                        (out/'portion_facing_plan.json').write_text(json.dumps(facing,indent=2))
                        delta=np.asarray(facing['reach_facing_target_world'])-np.asarray(human.base_pos)
                        human.base_rot=math.atan2(-float(delta[2]),float(delta[0]));human.update()
                        factory=lambda:set_ladle_portion_pose(env,objects['meal_pot'],ladle,bowl,float(sim.get_world_time()),gm,
                            soup_object=pot_food.props[0][0],cycle_seconds=6.,cycles=2)
                        duration=12.1
                    else:
                        factory=lambda:set_natural_portion_pose(env,objects['meal_pot'],ladle,bowl,float(sim.get_world_time()),gm,
                            soup_object=pot_food.props[0][0],cycle_seconds=8.,cycles=2)
                        duration=16.1
                    work_final=tool_work(kind,ladle,factory,duration)
                rendered=kind not in('wash_materials','wash_approach_calibration')or work_final['rendered_fixture_count']==work_final['expected_material_fixture_count']
                row.update(status='RENDERED_REQUIRES_VISUAL_REVIEW'if rendered else'FAILED_AUTHORING',final=work_final if work_final is not None else None if active is None else active.audit(),
                    transition_final=None if active is None else active.audit())
            except Exception as error:
                row.update(status='FAILED_AUTHORING',error=repr(error));capture(kind+'_FAILED',None)
            finally:
                if gm.is_grasped:gm.desnap(force=True)
                if active is not None:active.restore()
                for obj,transform in tool_rests:obj.transformation=mn.Matrix4(transform)
                restore_transport_hand();save()
    finally:
        writer.close()
        for visualizer in visualizers:visualizer.remove_dbv_agent()
        save()
    result=dict(status='MOTION_ENGINEERING_RENDERED',human_motion_profile='natural_v9',task_trials=0,model_requests=0,frames=frames,
                requested_stages=list(requested_stages),
                all_stages_rendered=len(requested_stages)==5 and all(r['status']=='RENDERED_REQUIRES_VISUAL_REVIEW'for r in stages),
                all_requested_stages_rendered=all(r['status']=='RENDERED_REQUIRES_VISUAL_REVIEW'for r in stages))
    if any(kind in requested_stages for kind in('wash_materials','wash_approach_calibration')):
        fixtures=[fixture for stage in stages for fixture in stage.get('fixtures',[])]
        expected=15 if 'wash_approach_calibration'in requested_stages else 5
        result.update(wash_material_fixture_ids=list(WASH_MATERIAL_IDS),material_fixture_count=len(fixtures),
            expected_material_fixture_count=expected,
            all_material_fixtures_rendered=len(fixtures)==expected and all(x['status']=='RENDERED_REQUIRES_VISUAL_REVIEW'for x in fixtures),
            any_valid_work_fixture_count=sum(x.get('any_valid_work')is True for x in fixtures),
            all_materials_any_valid_work=len(fixtures)==expected and all(x.get('any_valid_work')is True for x in fixtures),
            wash_return_attempted=False,workflow_work_credit=0)
        if 'wash_approach_calibration'in requested_stages:
            result['wash_approach_calibration_proposal']=wash_approach_calibration_proposal(fixtures)
    return result


def motion_stages(selected_stage):
    stages=('pickup_place','wash','chop','stir','portion')
    if selected_stage=='all':return stages
    if selected_stage=='preparation':return stages[:-1]
    if selected_stage=='wash_materials':return ('wash_materials',)
    if selected_stage=='wash_approach_calibration':return ('wash_approach_calibration',)
    if selected_stage not in stages:raise ValueError('Unknown operator-only motion stage')
    return (selected_stage,)
