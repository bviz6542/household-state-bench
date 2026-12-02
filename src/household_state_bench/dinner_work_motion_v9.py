"""Natural-seed work adapters over preserved native tool/immersion/time guards.

The caller owns navigation, actual wrist remapping, GM lifetime and native time.
No workflow goal, object ID, food processing or visual-fill ACK is changed here.
New target geometry and bounded anatomical IK require native video inspection;
these helpers are authored kinematics, not force/contact or fluid simulation.
"""
from copy import deepcopy
import math

from .dinner_cooking_motion import (
    _legacy, _v3, _add, _sub, _mul, _norm, _unit, _cross, _matvec,
    _native_transform, alignment_rotation, knife_rotation, BOWL_CENTER_LOCAL,
)
from .dinner_cooking_motion_v6 import (
    GrippedChopPose, KNIFE_GRIP_LOCAL, KNIFE_EDGE_LOCAL, PALM_GRIP_WRIST_LOCAL,
    KNIFE_IN_WRIST_ROTATION, _matmul, _transpose, _rotation_of, knife_keep_translation,
)
from .dinner_stir_motion_v6 import LADLE_IN_WRIST_ROTATION, _point
from .dinner_stir_motion_v7 import (
    ImmersedLadleStirPose, bind_native_drawable_frame, soup_upper_triangles,
    immersed_bowl_target, SOUP_HALF_HEIGHT_M,
)
from .dinner_portion_motion_v8 import (
    LadlePortionPose, portion_clock, portion_key_targets, _native_bowl_opening,
    _segment, _axis_rotation,
)
from .dinner_locomotion_v7 import _matrix_snapshot

CHOP_PITCH_RADIANS = math.radians(40.)
CHOP_STROKE_M = .070
CHOP_PERIOD_SECONDS = 1.4


def natural_chop_geometry(food_position, actor_right, phase, *, palm_grip=PALM_GRIP_WRIST_LOCAL,
                          tool_in_wrist_rotation=KNIFE_IN_WRIST_ROTATION):
    """Raise the grip by blade pitch; the real edge still approaches the food."""
    food, right = _v3(food_position), _unit(actor_right)
    if not math.isfinite(phase):raise ValueError('Finite chop phase required')
    forward = _unit(_cross((0., 1., 0.), right))
    rotation = knife_rotation(_add(_mul(right, -math.cos(CHOP_PITCH_RADIANS)),
                                   (0., -math.sin(CHOP_PITCH_RADIANS), 0.)))
    lift = CHOP_STROKE_M*(.5-.5*math.cos(2*math.pi*(phase % 1.)))
    edge = _add(food, (0., .006+lift, 0.))
    grip = _sub(edge, _matvec(rotation, _sub(KNIFE_EDGE_LOCAL, KNIFE_GRIP_LOCAL)))
    wrist_rotation = _matmul(rotation, _transpose(tool_in_wrist_rotation))
    wrist = _sub(grip, _matvec(wrist_rotation, palm_grip))
    left = _add(_add(_add(food, _mul(right, -.080)), _mul(forward, -.060)), (0., .025, 0.))
    return dict(left=left, right=wrist, wrist_rotation=wrist_rotation, edge=edge, grip=grip,
                knife_rotation=rotation, lift=lift, blade_pitch_radians=CHOP_PITCH_RADIANS,
                attachments=[dict(local_point=_add(palm_grip,_matvec(tool_in_wrist_rotation,_sub(KNIFE_EDGE_LOCAL,KNIFE_GRIP_LOCAL))),
                                  target_world=edge,weight=1.5,tolerance_m=.012)])


def _absolute_ladle_rotation(rotation, axis, world_tilt_radians):
    """Smallest signed rotation about the authored axis with this world tilt."""
    angle=float(world_tilt_radians)
    if not math.isfinite(angle) or not 0 <= angle <= math.pi:
        raise ValueError('Finite absolute ladle world tilt in zero-to-pi required')
    up=_matvec(rotation,(0.,1.,0.));axis=_unit(axis)
    base=math.acos(max(-1.,min(1.,up[1])))
    if abs(angle-base)<1e-10:return rotation,0.,base
    projection=sum(a*b for a,b in zip(axis,up));constant=axis[1]*projection
    cosine=up[1]-constant;sine=_cross(axis,up)[1];radius=math.hypot(cosine,sine)
    wanted=math.cos(angle)-constant
    if radius<1e-12 or abs(wanted)>radius+1e-10:
        raise ValueError('Absolute world tilt is unreachable about the authored ladle axis')
    phase=math.atan2(sine,cosine);arc=math.acos(max(-1.,min(1.,wanted/radius)))
    candidates=[]
    for solution in (phase-arc,phase+arc):
        signed=(solution+math.pi)%(2*math.pi)-math.pi
        if abs(signed)<=math.radians(80)+1e-10:candidates.append(signed)
    if not candidates:raise ValueError('Absolute world tilt needs more than the unchanged80-degree relative envelope')
    relative=min(candidates,key=lambda value:(abs(value),value<0))
    return _matmul(_axis_rotation(axis,relative),rotation),relative,base


def portion_world_tilt_radians(neutral_world_radians, archived_relative_radians):
    """Keep the neutral cup unchanged; map the old0..70 path to world65 peak."""
    neutral=float(neutral_world_radians);relative=float(archived_relative_radians)
    peak=math.radians(65.);old_peak=math.radians(70.)
    if not math.isfinite(neutral) or not 0<=neutral<=peak+1e-10:
        raise ValueError('Natural portion neutral cup already exceeds the authored65-degree world peak')
    if not math.isfinite(relative) or not 0<=relative<=old_peak+1e-10:
        raise ValueError('Archived portion phase tilt must remain within zero-to70 degrees')
    return neutral+max(0.,peak-neutral)*min(1.,relative/old_peak)


def natural_ladle_geometry(bowl_world, actor_right, seed_wrist_rotation, *, tilt_radians=0., palm_grip=PALM_GRIP_WRIST_LOCAL,constrain_up=False,world_tilt_radians=None):
    """Use the seed's handle twist, moving the grip toward the person's front."""
    bowl, right = _v3(bowl_world), _unit(actor_right)
    if not math.isfinite(tilt_radians) or not 0 <= tilt_radians <= math.radians(80):
        raise ValueError('Bounded zero-to-80-degree pour tilt required')
    forward = _unit(_cross((0., 1., 0.), right))
    horizontal = _add(_mul(right, .060), _mul(forward, -.100))
    length = _norm(BOWL_CENTER_LOCAL)
    grip = _add(_add(bowl, horizontal), (0., math.sqrt(length*length-_norm(horizontal)**2), 0.))
    seed_tool = _matmul(seed_wrist_rotation, LADLE_IN_WRIST_ROTATION)
    rotation = _matmul(alignment_rotation(_matvec(seed_tool, BOWL_CENTER_LOCAL), _sub(bowl, grip)), seed_tool)
    absolute_receipt=None
    if world_tilt_radians is not None:
        if tilt_radians:raise ValueError('Choose relative or absolute ladle tilt, not both')
        rotation,resolved,neutral=_absolute_ladle_rotation(rotation,right,world_tilt_radians)
        actual=math.acos(max(-1.,min(1.,_matvec(rotation,(0.,1.,0.))[1])))
        absolute_receipt=dict(neutral_world_tilt_radians=neutral,requested_world_tilt_radians=float(world_tilt_radians),
            computed_target_world_tilt_radians=actual,resolved_relative_tilt_radians=resolved,
            native_execution_measured=False)
    elif tilt_radians:rotation = _matmul(_axis_rotation(right, tilt_radians), rotation)
    grip = _sub(bowl, _matvec(rotation, BOWL_CENTER_LOCAL))
    wrist_rotation = _matmul(rotation, _transpose(LADLE_IN_WRIST_ROTATION))
    attachments=[dict(local_point=_add(palm_grip,_matvec(LADLE_IN_WRIST_ROTATION,BOWL_CENTER_LOCAL)),target_world=bowl,weight=1.5,tolerance_m=.008)]
    if constrain_up:
        marker=_add(BOWL_CENTER_LOCAL,(0.,.05,0.))
        attachments.append(dict(local_point=_add(palm_grip,_matvec(LADLE_IN_WRIST_ROTATION,marker)),
                                target_world=_add(bowl,_matvec(rotation,(0.,.05,0.))),weight=1.0,tolerance_m=.012))
    result=dict(bowl=bowl, right=_sub(grip, _matvec(wrist_rotation, palm_grip)), grip=grip,
                wrist_rotation=wrist_rotation, ladle_rotation=rotation, tilt_radians=tilt_radians,attachments=attachments)
    if absolute_receipt is not None:result['absolute_world_tilt']=absolute_receipt
    return result


def portion_reachability_precheck(human, geometries):
    """Read actual native bones/active EEs; reject only a necessary bound fail."""
    from .dinner_arm_pose_v9 import _names,_position
    names=_names(human);rows=[];failures=[]
    for hand,side in enumerate(('left','right')):
        shoulder,elbow,wrist=(_position(human,names[side+'_'+part])for part in ('shoulder','elbow','wrist'))
        upper=_norm(_sub(elbow,shoulder));lower=_norm(_sub(wrist,elbow))
        active=_v3(human.ee_transform(hand).translation);offset=_norm(_sub(active,wrist))
        # This is the existing IK hand tolerance, plus1mm numerical allowance.
        # A target just outside bone reach may still be within that tolerance.
        limit=upper+lower+offset+.055+.001;targets=[]
        for index,geometry in enumerate(geometries):
            target=_v3(geometry[side]);distance=_norm(_sub(target,shoulder));margin=limit-distance
            targets.append(dict(index=index,target_world=list(target),distance_m=distance,margin_m=margin,passes=margin>=0.))
        worst=min(targets,key=lambda item:item['margin_m'])
        row=dict(side=side,shoulder_world=list(shoulder),elbow_world=list(elbow),wrist_world=list(wrist),
            upper_arm_length_m=upper,forearm_length_m=lower,actual_wrist_to_active_EE_m=offset,
            active_EE_link_id=int(human.params.ee_links[hand]),active_EE_link_name=human.sim_obj.get_link_name(human.params.ee_links[hand]),
            existing_hand_tolerance_m=.055,numerical_allowance_m=.001,necessary_reach_limit_m=limit,
            worst=worst,targets=targets)
        rows.append(row)
        if worst['margin_m']<0:failures.append(dict(side=side,**worst,necessary_reach_limit_m=limit))
    receipt=dict(method='actual_named_native_bones_plus_actual_active_EE_offset_and_existing_hand_tolerance',
        keyframe_count=len(geometries),all_targets_pass=not failures,sides=rows,
        necessary_condition_only=True,anatomy_tool_or_contact_pass_not_implied=True,physics_steps=0)
    if failures:
        import json
        error=RuntimeError('Natural portion reachability precheck failed: '+json.dumps(failures,separators=(',',':')))
        error.reachability_receipt=receipt
        raise error
    return receipt


def supported_wash_targets(food_position, actor_right, *, food_half_height=.035, hand_separation=.12):
    food, right = _v3(food_position), _unit(actor_right)
    if not .008 <= food_half_height <= .10 or not .065 <= hand_separation <= .20:
        raise ValueError('Finite supported food dimensions/separation required')
    # Palm contacts beside the material, rather than two open hands below it.
    center = _add(food, (0., -.004, 0.));half=hand_separation/2+.008
    return (_add(center, _mul(right, -half)), _add(center, _mul(right, half)))


def _prepare(env, center, uid, *, face_target=True):
    """Retain SDK reach seeds; never call the archived unconstrained FK refine."""
    legacy = _legacy(); sim = legacy._sim(env)
    pose = legacy.set_human_work_pose(env, center, human_uid=uid, face_target=face_target, allow_manual_fallback=False)
    agent_name = sim.habitat_config.agents_order[uid]
    urdf = sim.habitat_config.agents[agent_name].articulated_agent_urdf
    indices, chain = legacy._arm_slices(pose.human, urdf)
    # A full LEFT reach includes a lateral torso/root-offset lean. Combining
    # only the right-arm joints with that body can put its target beyond the
    # actual upper-arm+forearm length. Balance both original SDK body samples
    # before freezing the shared body; do not stretch bones or move the base.
    import magnum as mn
    from types import SimpleNamespace
    from .workspace_transport import blend_matrix
    from .dinner_cooking_motion import interpolate_joints
    samples=[]
    for hand in (0,1):
        pose.controller.reset(pose.base);pose.controller.calculate_stop_pose()
        pose.controller.calculate_reach_pose(mn.Vector3(center),index_hand=hand)
        samples.append((list(pose.controller.joint_pose),mn.Matrix4(pose.controller.obj_transform_offset)))
    starts=tuple(int(pose.human.sim_obj.get_link_joint_pos_offset(link))for link in pose.human.sim_obj.get_link_ids()
                 if int(pose.human.sim_obj.get_link_num_joint_pos(link))==4)
    pose.joints=interpolate_joints(samples[0][0],samples[1][0],.5,starts)
    pose.offset=blend_matrix(SimpleNamespace(mn=mn),samples[0][1],samples[1][1],.5)
    pose.apply()
    pose._v9_body_seed = list(pose.joints); pose._v9_indices = indices; pose._v9_urdf = urdf
    pose._v9_sim = sim
    pose.details = dict(chain_info=chain, seed_source='SDK_bilateral_body_blend_then_independent_arm_samples_fixed_base_no_unconstrained_refine')
    return pose


def _raw_seed(pose, targets):
    """Correct SDK reach requests for the fixed shared root, with a 20cm cap.

    Each candidate remains an original SDK reach sample assembled by exclusive
    arm chains. No FK solver changes its joints here. Four compensation rounds
    address the two independently sampled controller roots before one best seed
    is frozen for the entire work sequence.
    """
    import magnum as mn
    if len(targets) != 2:raise ValueError('Exactly two native SDK hand targets required')
    desired = [_v3(target) for target in targets]; requested = list(desired)
    controller = pose.controller; history = []; best = None
    before = float(pose._v9_sim.get_world_time())
    for iteration in range(5):
        merged = list(pose._v9_body_seed)
        for hand in (0, 1):
            controller.reset(pose.base); controller.calculate_stop_pose()
            controller.calculate_reach_pose(mn.Vector3(requested[hand]), index_hand=hand)
            sample = list(controller.joint_pose)
            for index in pose._v9_indices[hand]:merged[index] = sample[index]
        pose.joints = list(merged); pose.apply()
        actual = [_v3(point) for point in _legacy()._measure_hands(pose.human)]
        errors = [_sub(desired[hand], actual[hand]) for hand in (0, 1)]
        distances = [_norm(error) for error in errors]; score = max(distances)
        history.append(dict(iteration=iteration,requested_hand_world=[list(p)for p in requested],
            actual_hand_world=[list(p)for p in actual],hand_target_distances_m=distances))
        if best is None or score < best[0]:best = (score,list(merged),iteration)
        if score <= .015:break
        for hand in (0, 1):
            candidate = _add(requested[hand], _mul(errors[hand], .8))
            compensation = _sub(candidate, desired[hand]); length = _norm(compensation)
            requested[hand] = _add(desired[hand], _mul(compensation,.20/length)) if length > .20 else candidate
    pose.joints = list(best[1]); pose.apply()
    pose.details['SDK_shared_root_seed_correction'] = dict(
        method='original_SDK_reach_request_compensation_no_unconstrained_FK',
        correction_rounds=4,maximum_request_compensation_m=.20,chosen_iteration=best[2],
        best_maximum_hand_error_m=best[0],shared_root_and_offset_fixed=True,history=history)
    if float(pose._v9_sim.get_world_time()) != before:raise RuntimeError('SDK seed correction advanced native time')
    return list(best[1])


def _frames(pose, geometries, *, fingers, frozen_seed=None):
    from .dinner_arm_pose_v9 import refine_natural_arms
    before = float(pose._v9_sim.get_world_time())
    frames, receipts, references = [], [], []
    first = geometries[0]
    seed = _raw_seed(pose,[first['left'],first['right']])if frozen_seed is None else list(frozen_seed)
    if hasattr(pose,'_v9_arm_reference'):delattr(pose,'_v9_arm_reference')
    for geometry in geometries:
        targets = [geometry['left'], geometry['right']]
        receipt = refine_natural_arms(pose, targets, wrist_rotations={1:geometry['wrist_rotation']},
            seed_joints=seed, finger_modes=fingers, urdf_path=pose._v9_urdf,
            attachment_targets={1:geometry.get('attachments',[])},initial_joints=list(pose.joints))
        frames.append(tuple(float(v) for v in pose.joints)); receipts.append(receipt)
        references.append(deepcopy(pose._v9_arm_reference))
    starts = tuple(int(pose.human.sim_obj.get_link_joint_pos_offset(link)) for link in pose.human.sim_obj.get_link_ids()
                   if int(pose.human.sim_obj.get_link_num_joint_pos(link)) == 4)
    pose.joints = list(frames[0]); pose._v9_arm_reference = deepcopy(references[0]); pose.apply()
    if float(pose._v9_sim.get_world_time()) != before:raise RuntimeError('Natural work IK advanced native time')
    return tuple(frames), starts, tuple(receipts), references


def _install(pose, references, receipts, *, seed_rotation=None):
    pose._v9_references = references; pose._v9_arm_receipts = receipts
    pose._v9_seed_rotation = seed_rotation
    return pose


def _select_reference(work, index, alpha=0.):
    chosen = (index+(1 if alpha > .5 else 0)) % len(work._v9_references)
    work.pose._v9_arm_reference = deepcopy(work._v9_references[chosen])


def _anatomy(work, result):
    from .dinner_arm_pose_v9 import audit_natural_arms
    if not result:return result
    receipt = audit_natural_arms(work.pose, hand_targets=result.get('target_hand_world'),
                                attachment_targets={1:result.get('target_attachment_points',[])})
    result['natural_arms'] = receipt
    result['natural_arm_pose_valid'] = receipt.get('natural_arm_pose_valid') is True
    result['work_motion_version'] = 'v9_natural_seed_anatomical_constraints'
    for flag in ('chop_motion_valid', 'stir_motion_valid', 'portion_motion_valid', 'geometry_and_grasp_valid'):
        if flag in result:result[flag] = bool(result[flag] and result['natural_arm_pose_valid'])
    return result


class NaturalChopPose(GrippedChopPose):
    def apply(self, native_time_seconds=None):
        now = float(_legacy()._sim(self.env).get_world_time() if native_time_seconds is None else native_time_seconds)
        phase = ((now-self.start_time)/self.period) % 1.; index = int(phase*len(self.keyframes))
        _select_reference(self, index, phase*len(self.keyframes)-index)
        super().apply(now)
        geometry = natural_chop_geometry(self.food_position, self.actor_right, phase, palm_grip=self.palm_grip_local,
            tool_in_wrist_rotation=self._natural_tool_rotation)
        self._sample.update(target_hand_world=[list(geometry['left']),list(geometry['right'])],
                            blade_edge_target_world=list(geometry['edge']),target_attachment_points=geometry['attachments'], mode='natural_raised_gripped_chop_v9')
        return self

    def audit(self):
        result=_anatomy(self,super().audit())
        if result:result['tool_calibration']=deepcopy(self._tool_calibration)
        return result


class NaturalStirPose(ImmersedLadleStirPose):
    def apply(self, native_time_seconds=None):
        now = float(_legacy()._sim(self.env).get_world_time() if native_time_seconds is None else native_time_seconds)
        phase = ((now-self.start_time)/self.period) % 1.; index = int(phase*len(self.keyframes))
        _select_reference(self, index, phase*len(self.keyframes)-index)
        super().apply(now)
        geometry = natural_ladle_geometry(self._bowl_target(phase), self.actor_right, self._v9_seed_rotation, palm_grip=self.palm_grip_local)
        self._sample.update(target_hand_world=[list(self.left_target),list(geometry['right'])],
                            target_attachment_points=geometry['attachments'],mode='natural_forward_immersed_stir_v9')
        return self

    def audit(self):return _anatomy(self, super().audit())


class NaturalPortionPose(LadlePortionPose):
    def apply(self, native_time_seconds=None):
        now = float(_legacy()._sim(self.env).get_world_time() if native_time_seconds is None else native_time_seconds)
        clock = portion_clock(now-self.start_time, cycle_seconds=self.cycle_seconds, cycles=self.cycles)
        index, alpha = _segment(clock['phase'],self.key_phases); _select_reference(self, index, alpha)
        return super().apply(now)  # Preserves actual crossings, dip/pour and clock guards.

    def audit(self):
        result=super().audit()
        if result:
            index,alpha=_segment(result['phase'],self.key_phases)
            points=[]
            for left,right in zip(self.targets[index].get('attachments',[]),self.targets[index+1].get('attachments',[])):
                points.append(dict(left,target_world=tuple(a*(1-alpha)+b*alpha for a,b in zip(left['target_world'],right['target_world']))))
            result['target_attachment_points']=points
        return _anatomy(self,result)


def _tool_required(human, gm):
    if gm.is_grasped or int(gm.ee_index) != 1 or human.sim_obj.get_link_name(human.params.ee_links[1]).lower() != 'right_wrist':
        raise RuntimeError('Caller must select empty actual anatomical right-wrist GM before work preparation')


def _clock_required(sim, value):
    now = float(value)
    if not math.isfinite(now) or now < 0 or abs(float(sim.get_world_time())-now) > .01:
        raise ValueError('Actual current nonnegative native time required')
    return now


def set_natural_chop_pose(env, targetobj, station, *, native_time_seconds, grasp_manager,
                          human_uid=1, food_position=None, keyframes=8, period_seconds=CHOP_PERIOD_SECONDS,
                          palm_grip_local=None):
    legacy = _legacy(); sim = legacy._sim(env); human = legacy._human(sim, human_uid)
    now = _clock_required(sim,native_time_seconds)
    if type(keyframes)is not int or not 4 <= keyframes <= 32 or not math.isfinite(period_seconds) or period_seconds < .8:
        raise ValueError('Bounded chop keyframes and period required')
    _tool_required(human, grasp_manager)
    food = legacy._object(env, targetobj); knife = legacy._object(env, station.knife)
    position = _v3(food.translation if food_position is None else food_position)
    pose = _prepare(env, position, human_uid,face_target=False)
    try:
        if palm_grip_local is None:
            from .dinner_arm_pose_v9 import natural_palm_frame
            palm_grip_local = _v3(natural_palm_frame(human,'right',urdf_path=pose._v9_urdf,grip_mode='tool_cylinder')['grip_wrist_local'])
        right = _v3(legacy._right_axis(human)); geometries = [natural_chop_geometry(position,right,i/keyframes,palm_grip=palm_grip_local) for i in range(keyframes)]
        from .dinner_arm_pose_v9 import refine_natural_arms
        first=geometries[0]
        sdk_seed=_raw_seed(pose,[first['left'],first['right']])
        if hasattr(pose,'_v9_arm_reference'):delattr(pose,'_v9_arm_reference')
        # Calibrate against a POSITION-ONLY natural hand, not a hand already
        # strained toward the old universal tool orientation. Retain this same
        # original SDK seed for every final frame and every anatomical limit.
        wrist_target=first['right'];calibration=[]
        for calibration_index in range(5):
            fit=refine_natural_arms(pose,[first['left'],wrist_target],seed_joints=sdk_seed,
                finger_modes={0:'food_grip',1:'tool_cylinder'},urdf_path=pose._v9_urdf)
            actual_rotation=_rotation_of(human.ee_transform(1))
            next_target=_sub(first['grip'],_matvec(actual_rotation,palm_grip_local))
            delta=_norm(_sub(next_target,wrist_target))
            calibration.append(dict(index=calibration_index,wrist_target=list(wrist_target),
                next_wrist_target=list(next_target),delta_m=delta,position_fit_valid=fit['natural_arm_pose_valid'],
                measured_hand_errors_m=[row.get('hand_target_error_m')for row in fit.get('sides',[])]))
            wrist_target=next_target
            if delta<.002:break
        # Bind the actual native palm to the desired blade, rather than bending
        # an otherwise natural wrist to an arbitrary universal tool rotation.
        tool_rotation=_matmul(_transpose(_rotation_of(human.ee_transform(1))),geometries[0]['knife_rotation'])
        geometries=[natural_chop_geometry(position,right,i/keyframes,palm_grip=palm_grip_local,
                    tool_in_wrist_rotation=tool_rotation)for i in range(keyframes)]
        frames,starts,receipts,references=_frames(pose,geometries,fingers={0:'food_grip',1:'tool_cylinder'},frozen_seed=sdk_seed)
        keep = _native_transform(tool_rotation,_sub(palm_grip_local,_matvec(tool_rotation,KNIFE_GRIP_LOCAL)))
        work = NaturalChopPose(env,pose,food,knife,grasp_manager,frames,starts,position,right,now,keep,
                               finger_channels=tuple(receipts[0].get('finger_channels',())),ik_receipts=receipts,period=period_seconds,palm_grip_local=palm_grip_local)
        work._natural_tool_rotation=tool_rotation
        work._tool_calibration=dict(iterations=calibration,position_fixed_point_converged=delta<.002,
            original_sdk_seed_unchanged=True,physical_endpoint_still_requires_actual_audit=True)
        return _install(work,references,receipts)
    except BaseException:pose.restore();raise


def set_natural_stir_pose(env, pot, ladle, native_time_seconds, grasp_manager, *, soup_object,
                          human_uid=1, soup_radius=.125, soup_half_height=SOUP_HALF_HEIGHT_M,
                          keyframes=8, period_seconds=3.2, immersion_depth=.045,pot_radius=.15,pot_height=.24,
                          palm_grip_local=None):
    legacy = _legacy(); sim = legacy._sim(env); now = _clock_required(sim,native_time_seconds)
    human = legacy._human(sim,human_uid); _tool_required(human,grasp_manager)
    if type(keyframes)is not int or not 4 <= keyframes <= 32 or not math.isfinite(period_seconds) or period_seconds < 1.5:
        raise ValueError('Bounded stir keyframes and period required')
    pot,ladle,soup = (legacy._object(env,o) for o in (pot,ladle,soup_object))
    ladle_frame, lr = bind_native_drawable_frame(ladle); soup_frame,sr = bind_native_drawable_frame(soup)
    triangles = soup_upper_triangles(soup_radius,soup_half_height); soup_world = soup.transformation@soup_frame
    center = _point(soup_world,(0.,0.,0.)); pose = _prepare(env,center,human_uid,face_target=False)
    try:
        if palm_grip_local is None:
            from .dinner_arm_pose_v9 import natural_palm_frame
            palm_grip_local = _v3(natural_palm_frame(human,'right',urdf_path=pose._v9_urdf,grip_mode='tool_cylinder')['grip_wrist_local'])
        right = _v3(legacy._right_axis(human)); forward = _unit(_cross((0.,1.,0.),right))
        left = _add(_add(_add(center,_mul(right,-.17)),_mul(forward,-.07)),(0.,.035,0.))
        initial_bowl = _point(soup_world,immersed_bowl_target(0.,triangles,depth=immersion_depth))
        initial = natural_ladle_geometry(initial_bowl,right,_rotation_of(human.ee_transform(1)),palm_grip=palm_grip_local)
        _raw_seed(pose,[left,initial['right']]); seed_rotation = _rotation_of(human.ee_transform(1))
        geometries = [dict(natural_ladle_geometry(_point(soup_world,immersed_bowl_target(i/keyframes,triangles,depth=immersion_depth)),right,seed_rotation,palm_grip=palm_grip_local),left=left) for i in range(keyframes)]
        frames,starts,receipts,references = _frames(pose,geometries,fingers={0:'support',1:'tool_cylinder'})
        keep = _native_transform(LADLE_IN_WRIST_ROTATION,palm_grip_local)@ladle_frame.inverted()
        work = NaturalStirPose(env,pose,pot,ladle,soup,grasp_manager,frames,starts,left,right,now,keep,
            ladle_frame,soup_frame,triangles,dict(ladle=lr,soup=sr),finger_channels=tuple(receipts[0].get('finger_channels',())),
            ik_receipts=receipts,period=period_seconds,immersion_depth=immersion_depth,pot_radius=pot_radius,pot_height=pot_height,palm_grip_local=palm_grip_local)
        return _install(work,references,receipts,seed_rotation=seed_rotation)
    except BaseException:pose.restore();raise


def _portion_geometry_template(env,pot,ladle,bowl,native_time_seconds,grasp_manager,*,soup_object,human_uid,cycle_seconds,cycles):
    """Read V8's Cartesian/layout data without its legacy IK or hidden facing."""
    from .dinner_portion_motion_v8 import portion_grip_geometry
    legacy=_legacy();sim=legacy._sim(env);human=legacy._human(sim,human_uid)
    now=_clock_required(sim,native_time_seconds);portion_clock(0.,cycle_seconds=cycle_seconds,cycles=cycles)
    if isinstance(bowl,(tuple,list)):raise ValueError('One actual serving bowl per portion work is required')
    _tool_required(human,grasp_manager)
    root_before=_matrix_snapshot(human.base_transformation)
    position_before=_v3(human.base_pos)
    pot,ladle,bowl,soup=(legacy._object(env,obj)for obj in(pot,ladle,bowl,soup_object))
    native_ids=[int(obj.object_id)for obj in(pot,ladle,bowl,soup)]
    transforms_before=[_matrix_snapshot(obj.transformation)for obj in(pot,ladle,bowl,soup)]
    ladle_frame,lr=bind_native_drawable_frame(ladle);soup_frame,sr=bind_native_drawable_frame(soup)
    bowl_frame,br=bind_native_drawable_frame(bowl)
    opening,opening_receipt=_native_bowl_opening(bowl,bowl_frame)
    triangles=soup_upper_triangles();soup_world=soup.transformation@soup_frame
    dip=_point(soup_world,immersed_bowl_target(0.,triangles));targets=portion_key_targets(dip,opening)
    center=_mul(_add(dip,opening),.5)
    right=_v3(legacy._right_axis(human))  # Caller already faced the public work area.
    left=_add(_add(center,_mul(right,-.18)),(0.,.055,0.))
    initial=portion_grip_geometry(dip,right);reach_center=_mul(_add(left,initial['right']),.5)
    if (_matrix_snapshot(human.base_transformation)!=root_before or _v3(human.base_pos)!=position_before
            or float(sim.get_world_time())!=now or grasp_manager.is_grasped
            or native_ids!=[int(obj.object_id)for obj in(pot,ladle,bowl,soup)]
            or transforms_before!=[_matrix_snapshot(obj.transformation)for obj in(pot,ladle,bowl,soup)]):
        raise RuntimeError('Geometry-only portion template mutated native root, objects, clock or grasp')
    return dict(pot=pot,ladle=ladle,bowl=bowl,soup=soup,start_time=now,targets=targets,
        left_target=left,actor_right=right,reach_center=reach_center,initial_right_target=initial['right'],
        ladle_frame=ladle_frame,soup_frame=soup_frame,bowl_frame=bowl_frame,triangles=triangles,opening_world=opening,
        frame_receipts=dict(ladle=lr,soup=sr,bowl=br,opening=opening_receipt,
            preparation=dict(source='geometry_only_native_bindings_and_archived_Cartesian_knots_no_legacy_IK',
                initial_human_base_position=list(position_before),reach_facing_target_world=list(reach_center),
                left_target_world=list(left),initial_right_wrist_target_world=list(initial['right']),
                actor_right_source='actual_current_caller_faced_native_root',hidden_facing_applied=False,
                root_position_owned_by_caller=True,root_and_object_and_clock_mutated=False,physics_steps=0)))


def set_natural_portion_pose(env,pot,ladle,bowl,native_time_seconds,grasp_manager,*,soup_object,human_uid=1,cycle_seconds=8.,cycles=2):
    """Use V8's Cartesian path and crossing guards, without its legacy IK."""
    from .dinner_arm_pose_v9 import natural_palm_frame
    data=_portion_geometry_template(env,pot,ladle,bowl,native_time_seconds,grasp_manager,soup_object=soup_object,
        human_uid=human_uid,cycle_seconds=cycle_seconds,cycles=cycles)
    left_target,actor_right=data['left_target'],data['actor_right']
    pose=_prepare(env,data['reach_center'],human_uid,face_target=False)
    try:
        _raw_seed(pose,[left_target,data['initial_right_target']]); seed_rotation = _rotation_of(pose.human.ee_transform(1))
        palm=_v3(natural_palm_frame(pose.human,'right',urdf_path=pose._v9_urdf,grip_mode='tool_cylinder')['grip_wrist_local'])
        dense=[]
        for left,right_target in zip(data['targets'],data['targets'][1:]):
            dense.extend((left,dict(phase=(left['phase']+right_target['phase'])/2,
                bowl_world=tuple((a+b)/2 for a,b in zip(left['bowl_world'],right_target['bowl_world'])),
                tilt_radians=(left['tilt_radians']+right_target['tilt_radians'])/2)))
        dense.append(data['targets'][-1])
        def portion_geometries(rotation,palm_local):
            neutral=natural_ladle_geometry(dense[0]['bowl_world'],actor_right,rotation,palm_grip=palm_local)
            base_angle=math.acos(max(-1.,min(1.,_matvec(neutral['ladle_rotation'],(0.,1.,0.))[1])))
            return [dict(natural_ladle_geometry(t['bowl_world'],actor_right,rotation,
                world_tilt_radians=portion_world_tilt_radians(base_angle,t['tilt_radians']),
                palm_grip=palm_local,constrain_up=True),left=left_target)for t in dense]
        geometries=portion_geometries(seed_rotation,palm)
        def workspace_bounds(values):
            lower=tuple(min(g['right'][axis]for g in values)for axis in range(3))
            upper=tuple(max(g['right'][axis]for g in values)for axis in range(3))
            return lower,upper,tuple((a+b)/2 for a,b in zip(lower,upper))

        provisional_bounds=workspace_bounds(geometries)
        neutral_right=provisional_bounds[2]; samples=[]
        # Freeze a *real original SDK sample at the middle of the authored
        # workspace*, rather than at its first extreme pot-dip target. Reset
        # the provisional human before every balanced-body SDK preparation.
        for calibration_index in range(2):
            pose.restore()
            body_center=tuple((a+b)/2 for a,b in zip(left_target,neutral_right))
            pose=_prepare(env,body_center,human_uid,face_target=False)
            neutral_sdk_seed=_raw_seed(pose,[left_target,neutral_right])
            seed_rotation=_rotation_of(pose.human.ee_transform(1))
            palm=_v3(natural_palm_frame(pose.human,'right',urdf_path=pose._v9_urdf,grip_mode='tool_cylinder')['grip_wrist_local'])
            geometries=portion_geometries(seed_rotation,palm)
            bounds=workspace_bounds(geometries); center_delta=_norm(_sub(bounds[2],neutral_right))
            samples.append(dict(index=calibration_index,body_center_world=list(body_center),
                requested_neutral_hand_world=[list(left_target),list(neutral_right)],
                actual_neutral_hand_world=[list(p)for p in _legacy()._measure_hands(pose.human)],
                recomputed_right_wrist_bounds_world=[list(bounds[0]),list(bounds[1])],
                recomputed_center_delta_m=center_delta,SDK_seed_correction=deepcopy(pose.details['SDK_shared_root_seed_correction'])))
            if center_delta<=.005 or calibration_index==1:break
            neutral_right=bounds[2]
        neutral_reference=dict(
            method='whole_authored_workspace_midpoint_original_bilateral_SDK_reach',
            seed_source='original_SDK_reach_request_compensation_no_unconstrained_FK',
            provisional_right_wrist_bounds_world=[list(provisional_bounds[0]),list(provisional_bounds[1])],
            final_right_wrist_bounds_world=[list(bounds[0]),list(bounds[1])],
            reference_right_wrist_world=list(neutral_right),left_support_world=list(left_target),
            final_workspace_center_world=list(bounds[2]),reference_to_final_center_m=center_delta,
            original_SDK_seed_joints=list(neutral_sdk_seed),actual_palm_grip_wrist_local=list(palm),
            actual_seed_wrist_rotation=[list(row)for row in seed_rotation],SDK_samples=samples,
            fixed_body_center_world=list(body_center),fixed_base_columns=[list(c)for c in _matrix_snapshot(pose.base)],
            fixed_offset_columns=[list(c)for c in _matrix_snapshot(pose.offset)],
            reference_frozen_before_anatomical_optimization=True,anatomical_limits_unchanged=True,
            public_authored_skill_path_only=True,human_future_policy_used=False)
        tilt_authoring=dict(method='neutral_world_angle_plus_phase_fraction_of_remaining_angle_to65_degrees',
            authored_world_peak_degrees=65.,archived_relative_peak_degrees=70.,
            neutral_world_angle_degrees=math.degrees(geometries[0]['absolute_world_tilt']['neutral_world_tilt_radians']),
            targets=[dict(index=i,phase=t['phase'],archived_relative_degrees=math.degrees(t['tilt_radians']),
                requested_world_degrees=math.degrees(g['absolute_world_tilt']['requested_world_tilt_radians']),
                computed_target_world_degrees=math.degrees(g['absolute_world_tilt']['computed_target_world_tilt_radians']),
                resolved_relative_degrees=math.degrees(g['absolute_world_tilt']['resolved_relative_tilt_radians']))for i,(t,g)in enumerate(zip(dense,geometries))],
            actual_native_execution_measured=False,existing_physical_pour_guard_degrees=[40.,100.])
        reachability=portion_reachability_precheck(pose.human,geometries)
        pose.details['neutral_workspace_reference']=deepcopy(neutral_reference)
        pose.details['portion_world_tilt_authoring']=deepcopy(tilt_authoring)
        pose.details['portion_reachability_precheck']=deepcopy(reachability)
        frames,starts,receipts,references = _frames(pose,geometries,fingers={0:'support',1:'tool_cylinder'},frozen_seed=neutral_sdk_seed)
        receipts=(dict(receipts[0],neutral_workspace_reference=deepcopy(neutral_reference),
            portion_world_tilt_authoring=deepcopy(tilt_authoring),portion_reachability_precheck=deepcopy(reachability)),)+receipts[1:]
        if _norm(_sub(geometries[0]['right'],geometries[-1]['right']))<1e-8:
            # Identical Cartesian start/end of the two-cycle skill must also
            # share an identical native pose, avoiding a redundant-IK branch
            # change at the cycle boundary. The original SDK limits stay fixed.
            frames=frames[:-1]+frames[:1]
            receipts=receipts[:-1]+(dict(receipts[0],closed_cycle_reuses_first_native_pose=True),)
            references[-1]=deepcopy(references[0])
        arguments=dict(env=env,pose=pose,pot=data['pot'],ladle=data['ladle'],bowl=data['bowl'],soup=data['soup'],
            grasp_manager=grasp_manager,start_time=data['start_time'],left_target=left_target,actor_right=actor_right,
            ladle_frame=data['ladle_frame'],soup_frame=data['soup_frame'],bowl_frame=data['bowl_frame'],
            triangles=data['triangles'],opening_world=data['opening_world'],cycle_seconds=cycle_seconds,cycles=cycles,
            keyframes=frames,spherical_starts=starts,ik_receipts=receipts,
            finger_channels=tuple(receipts[0].get('finger_channels',())),targets=tuple(dict(t,right=g['right'],attachments=g['attachments'])for t,g in zip(dense,geometries)),
            key_phases=tuple(t['phase']for t in dense))
        arguments.update(palm_grip_local=palm,keep_transform=_native_transform(LADLE_IN_WRIST_ROTATION,palm)@data['ladle_frame'].inverted(),
                         fixed_base=_matrix_snapshot(pose.base),fixed_offset=_matrix_snapshot(pose.offset),
                         frame_receipts=dict(data['frame_receipts'],neutral_workspace_reference=deepcopy(neutral_reference),
                             portion_world_tilt_authoring=deepcopy(tilt_authoring),portion_reachability_precheck=deepcopy(reachability)))
        if abs(float(pose._v9_sim.get_world_time())-data['start_time'])>1e-7:
            raise RuntimeError('Natural portion preparation advanced or mismatched native time')
        work=_install(NaturalPortionPose(**arguments),references,receipts,seed_rotation=seed_rotation)
        work.neutral_workspace_reference=deepcopy(neutral_reference)
        work.portion_world_tilt_authoring=deepcopy(tilt_authoring)
        work.portion_reachability_precheck=deepcopy(reachability)
        return work
    except BaseException:pose.restore();raise


class SupportedWashPose:
    def __init__(self,pose,food,gm,targets,food_transform,basin_y,receipt,*,env,original_state,original_food,contact_specs):
        import magnum as mn
        from .dinner_human_transport_motion_v9 import _state,_apply_state,NativePoseState
        from .dinner_tool_transition_v9 import _root_equal
        from .dinner_locomotion_v7 import _matrix_from_snapshot
        self.pose,self.food,self.gm,self.targets = pose,food,gm,targets
        self.contact_specs=contact_specs
        self.env=env;self.phase='entry';self.start_time=float(_legacy()._sim(env).get_world_time())
        self._sample_time=self.start_time;self.last_valid_work_audit=None;self.release_audit=None
        self.entry_state=original_state;planned=_state(pose.human)
        if not _root_equal(planned.base,original_state.base):raise RuntimeError('Wash preparation changed the actual navigation root')
        self.work_state=NativePoseState(planned.joints,planned.offset,original_state.base)
        pose.base=_matrix_from_snapshot(mn,original_state.base)
        self.starts=tuple(int(pose.human.sim_obj.get_link_joint_pos_offset(link))for link in pose.human.sim_obj.get_link_ids()
                          if int(pose.human.sim_obj.get_link_num_joint_pos(link))==4)
        self.food_transform,self.basin_y,self.receipt = food_transform,float(basin_y),receipt
        self.keep = pose.human.ee_transform(int(gm.ee_index)).inverted()@food_transform
        _apply_state(pose.human,original_state)
        self.entry_keep=pose.human.ee_transform(int(gm.ee_index)).inverted()@original_food
        if getattr(gm,'_kinematic_mode',False)is True:gm._keep_T=mn.Matrix4(self.entry_keep)
        gm.update_object_to_grasp()

    @property
    def work_active(self):return self.phase=='work'

    @property
    def return_complete(self):return self.phase=='complete'

    def _held_keep(self,keep):
        if not self.gm.is_grasped or self.gm.snap_idx!=self.food.object_id:raise RuntimeError('Wash lost same-ID native food')
        if getattr(self.gm,'_kinematic_mode',False)is not True:raise RuntimeError('Authored wash blend requires verified kinematic native GM')
        self.gm._keep_T=keep;self.gm.update_object_to_grasp()

    def apply(self,native_time_seconds=None):
        from .dinner_human_transport_motion_v9 import _apply_state,_blend_states,smooth_fraction
        from .dinner_tool_transition_v9 import _blend_keep,_matrix_error
        sim=_legacy()._sim(self.env);now=float(sim.get_world_time()if native_time_seconds is None else native_time_seconds)
        if abs(now-float(sim.get_world_time()))>.01 or now<self._sample_time-1e-7 or now-self._sample_time>.25+1e-7:
            raise RuntimeError('Wash transition requires consecutive current native samples')
        if self.phase=='entry':
            alpha=smooth_fraction((now-self.start_time)/.6)
            _apply_state(self.pose.human,_blend_states(self.entry_state,self.work_state,alpha,self.starts))
            self._held_keep(_blend_keep(self.entry_keep,self.keep,alpha))
            if alpha>=1.:self.phase='work'
        elif self.phase=='work':
            self.pose.apply();self._held_keep(self.keep)
        elif self.phase=='return':
            self.return_motion.apply(now)
            if self.return_motion._ack_time is None:
                self._held_keep(_blend_keep(self.return_keep,self.return_end_keep,self.return_motion.audit()['fraction']))
                if self.return_motion.audit()['ready_to_release']:
                    if _matrix_error(self.food.transformation,self.return_target)>.005:raise RuntimeError('Food return did not reach actual counter pose')
                    self.gm.desnap(force=True);self.return_motion.acknowledge_release()
                    self.release_audit=self.return_motion.audit()
                    self.release_audit['actual_rest_matrix_error']=_matrix_error(self.food.transformation,self.return_target)
            if self.return_motion.audit()['completed']:self.phase='complete'
        self._sample_time=now
        if self.work_active:
            audit=self.audit()
            if audit['work_motion_valid']:self.last_valid_work_audit=deepcopy(audit)
        return self

    def restore(self):
        if self.return_complete:
            from .dinner_human_transport_motion_v9 import _apply_state
            _apply_state(self.pose.human,self.return_motion.states[-1])
        else:self.pose.restore()

    def begin_return(self,now,target_transform):
        import magnum as mn
        from .dinner_human_transport_motion_v9 import set_human_place_motion,_state,_apply_state
        if not self.work_active or not self.last_valid_work_audit:raise RuntimeError('Wash return requires actual valid completed work')
        if abs(float(_legacy()._sim(self.env).get_world_time())-float(now))>.01:raise RuntimeError('Actual wash-return clock required')
        self.return_target=mn.Matrix4(target_transform);self.return_keep=mn.Matrix4(self.gm._keep_T)
        target=(self.return_target@self.return_keep.inverted()).translation
        self.return_motion=set_human_place_motion(self.env,self.food,target,now,self.gm,human_uid=self.pose.uid,hand=int(self.gm.ee_index))
        before=_state(self.pose.human)
        try:
            _apply_state(self.pose.human,self.return_motion.states[1])
            self.return_end_keep=self.pose.human.ee_transform(int(self.gm.ee_index)).inverted()@self.return_target
            self.return_motion.grip_local_body=_v3(self.return_target.inverted().transform_point(self.pose.human.ee_transform(int(self.gm.ee_index)).translation))
        finally:_apply_state(self.pose.human,before)
        self.phase='return';return self

    def audit(self):
        from .dinner_arm_pose_v9 import audit_natural_arms,natural_palm_frame
        actual = [_v3(p)for p in _legacy()._measure_hands(self.pose.human)]; food = _v3(self.food.translation)
        arms = audit_natural_arms(self.pose,hand_targets=self.targets,attachment_targets=self.contact_specs)
        errors = [_norm(_sub(p,t))for p,t in zip(actual,self.targets)]
        held = bool(self.gm.is_grasped and self.gm.snap_idx==self.food.object_id)
        palms=[row['actual_world']for row in arms['attachment_targets']if row['index']==0]
        in_basin=len(palms)==2 and all(p[1]<self.basin_y for p in palms)
        # A valid centerline/anatomy envelope alone does not stop the sleeve
        # entering the counter. Keep actual wrists/cuffs AND elbows above the
        # rim while measured palm contacts remain inside the shallow basin.
        named={row['side']:row for row in arms.get('sides',[])if row.get('side')in('left','right')}
        rim_rows=[]
        for side in ('left','right'):
            row=named.get(side,{})
            for part in ('elbow','wrist'):
                point=row.get(part+'_world')
                clearance=None if point is None else float(point[1])-self.basin_y
                rim_rows.append(dict(side=side,part=part,actual_world=point,clearance_m=clearance,
                    clear=bool(clearance is not None and math.isfinite(clearance)and clearance>=.01)))
        rim_clear=all(row['clear']for row in rim_rows)
        minimum=min((row['clearance_m']for row in rim_rows if row['clearance_m']is not None),default=None)
        palm_frames={side:natural_palm_frame(self.pose.human,side,grip_fraction=.8,
            urdf_path=getattr(self.pose,'_v9_urdf',None))for side in('left','right')}
        valid = arms.get('natural_arm_pose_valid')is True and held and max(errors)<.08 and in_basin and rim_clear
        valid=valid and self.work_active
        return dict(mode='natural_bimanual_side_grip_wash_v9',human_uid=self.pose.uid,
            actual_hand_world=[list(p)for p in actual],target_hand_world=[list(p)for p in self.targets],
            hand_target_distances_m=errors,food_world=list(food),
            food_native_id=int(self.food.object_id),human_holds_food=held,work_motion_valid=valid,
            hands_below_food=[p[1]<food[1]for p in actual],hands_below_counter_surface=[p[1]<self.basin_y for p in actual],
            actual_palm_contact_world=palms,both_palm_contacts_inside_basin=in_basin,
            counter_rim_y=self.basin_y,required_elbow_wrist_rim_clearance_m=.01,
            actual_elbow_wrist_rim_clearance=rim_rows,minimum_elbow_wrist_rim_clearance_m=minimum,
            elbows_and_wrists_above_counter_rim=rim_clear,
            actual_mcp_world={side:frame['mcp_world']for side,frame in palm_frames.items()},
            actual_measured_palm_world={side:frame['grip_world']for side,frame in palm_frames.items()},
            palm_contact_rim_clearance_m=[float(point[1])-self.basin_y for point in palms],
            rim_guard_scope='Named elbow/wrist center height and measured palm points; not full capsule collision or skin visibility',
            natural_arms=arms,natural_arm_pose_valid=arms.get('natural_arm_pose_valid')is True and self.work_active,
            native_time_seconds=self._sample_time,native_clock_matches_sample=abs(float(_legacy()._sim(self.env).get_world_time())-self._sample_time)<.01,
            phase=self.phase,work_active=self.work_active,return_complete=self.return_complete,
            last_valid_work_audit=deepcopy(self.last_valid_work_audit)if not self.work_active else None,
            release_audit=deepcopy(self.release_audit),keep_frame_blends_are_authored_kinematic_regrips=True,
            static_pose=self.work_active,visual_only=True,physical_contact_simulated=False,water_or_immersion_simulated=False)


def set_supported_wash_pose(env,targetobj,sink_target,*,grasp_manager=None,human_uid=1,hand_separation=.12,basin_counter_y=.9):
    import magnum as mn
    legacy = _legacy(); sim = legacy._sim(env); food = legacy._object(env,targetobj)
    gm = grasp_manager if grasp_manager is not None else sim.agents_mgr[human_uid].grasp_mgr
    from .dinner_human_transport_motion_v9 import _state
    original_state=_state(legacy._human(sim,human_uid));original_food=mn.Matrix4(food.transformation)
    pose = _prepare(env,sink_target,human_uid,face_target=False)
    try:
        right = _v3(legacy._right_axis(pose.human)); half = float(food.collision_shape_aabb.size()[1])*.5
        contacts = supported_wash_targets(sink_target,right,food_half_height=half,hand_separation=hand_separation)
        from .dinner_arm_pose_v9 import refine_natural_arms,natural_palm_frame
        def palm_setup():
            targets=[];specs={}
            for hand,side in enumerate(('left','right')):
                frame=natural_palm_frame(pose.human,side,urdf_path=pose._v9_urdf,grip_fraction=.8)
                ee=pose.human.ee_transform(hand);inverse=ee.inverted()
                local=_v3(inverse.transform_point(mn.Vector3(frame['grip_world'])))
                marker_world=_add(frame['grip_world'],_mul(frame['palmar_normal_world'],.04))
                marker_local=_v3(inverse.transform_point(mn.Vector3(marker_world)))
                inward=_mul(right,1. if hand==0 else-1.)
                targets.append(_sub(contacts[hand],_v3(ee.transform_vector(mn.Vector3(local)))))
                specs[hand]=[dict(local_point=local,target_world=contacts[hand],weight=2.,tolerance_m=.012),
                    dict(local_point=marker_local,target_world=_add(contacts[hand],_mul(inward,.04)),weight=1.5,tolerance_m=.014)]
            return targets,specs
        targets,specs=palm_setup();seed = _raw_seed(pose,targets);targets,specs=palm_setup()
        receipt = refine_natural_arms(pose,targets,seed_joints=seed,finger_modes={0:'food_grip',1:'food_grip'},urdf_path=pose._v9_urdf,
            attachment_targets=specs)
        transform = mn.Matrix4(food.transformation); transform.translation = mn.Vector3(sink_target)
        return SupportedWashPose(pose,food,gm,targets,transform,basin_counter_y,receipt,
                                 env=env,original_state=original_state,original_food=original_food,contact_specs=specs).apply()
    except BaseException:pose.restore();raise
