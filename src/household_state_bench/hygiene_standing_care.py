"""Authored care: fixed feet/base, torso assist only for supported pumps.

This controls a visual skeleton, not skin contact, support forces or balance.
Transport keeps the existing full-body native reach. No object pose is edited.
"""
import math


def care_fit_groups(human,names,phase,bilateral=False):
    from .native_family_pose import _arm_groups
    if phase in ('cleanser_dispense','moisturizer_dispense'):
        from .hygiene_human_reach_v5 import transport_fit_groups
        return transport_fit_groups(human,names,bilateral)
    groups=_arm_groups(human,names,'left')
    if bilateral:groups+=_arm_groups(human,names,'right')
    return groups


def floor_anchored_offset(base,convention,offset,delta):
    import numpy as np
    from .workspace_transitions import rigid
    if not math.isfinite(delta) or abs(delta)>.12:
        raise ValueError('Standing visual floor correction exceeds declared12cm control cap')
    B,C,O=rigid(base),rigid(convention),rigid(offset)
    K=B@np.linalg.inv(C);D=np.eye(4);D[1,3]=delta
    return np.linalg.inv(K)@D@K@O


def prepare_standing_care(driver):
    from .hygiene_gestures import GesturePose
    from .hygiene_human_reach_v5 import side_proxy_minima
    from .native_family_pose import _named_links,_feet_geometry,_urdf_visual_boxes
    from .hygiene_reference import standing_visual_feet_valid
    from .native_mesh_frames import native_rows
    yield from driver.return_to_standing()
    w,np=driver.w,driver.w.np;human=w.actor(1);pose=GesturePose(w)
    names=_named_links(human);urdf=_urdf_visual_boxes(w.runtime['humanoid_urdf'])
    floor=w.floor_at(human.base_pos);feet=_feet_geometry(human,names,urdf)
    delta=floor+.003-min(side_proxy_minima(feet).values())
    O=floor_anchored_offset(native_rows(pose.base),native_rows(human.offset_transform_base),native_rows(pose.offset),delta)
    end=w.mn.Matrix4([[O[r,c] for r in range(4)] for c in range(4)])
    base_before=np.asarray(human.base_pos,dtype=float)
    driver._reach_record(dict(stage='DECLARED_STANDING_CARE_FLOOR_CONTROL',floor_y=floor,
        before_feet=feet,world_vertical_delta_m=delta,clearance_m=.003,
        maximum_vertical_delta_m=.12,base_and_target_unchanged=True,physical_foot_contact=False))
    driver.actions[1]='ASSUME standing care posture'
    yield from driver._body_transition(pose,list(pose.joints),end,pose.base,'ENTER_STANDING_CARE')
    actual=_feet_geometry(human,names,urdf)
    if not standing_visual_feet_valid(actual,floor) or np.max(np.abs(np.asarray(human.base_pos)-base_before))>1e-5:
        raise RuntimeError('Actual standing care foot/base gate failed')
    driver._human_authored_posture_active=True


def fit_care_arms(driver,target,measure=None,bilateral=False):
    from .hygiene_gestures import GesturePose
    from .native_family_pose import _named_links,_arm_groups,_solve_fk
    from .hygiene_reference import CONTROLS
    w,np=driver.w,driver.w.np;human=w.actor(1);pose=GesturePose(w)
    clock=float(w.sim.get_world_time());before=driver._human_pose_measurement(target)
    measure=measure or (lambda:np.asarray(human.ee_transform(0).translation,dtype=float))
    phase=getattr(driver,'_care_phase',None)
    names=_named_links(human);groups=care_fit_groups(human,names,phase,bilateral)
    spine_assist=phase in ('cleanser_dispense','moisturizer_dispense')
    try:
        fit=_solve_fk(pose,groups,measure,target,iterations=CONTROLS['ik_iterations'],tolerance=.003)
        driver.sync_held();actual=np.asarray(measure(),dtype=float)
        error=float(np.max(np.linalg.norm((actual-np.asarray(target)).reshape(-1,3),axis=1)))
        driver._reach_record(dict(stage='SUPPORTED_PUMP_TORSO_ARM_FK' if spine_assist else 'STANDING_CARE_ARM_ONLY_FK',phase=phase,original=before,
            refined=driver._human_pose_measurement(target),fit=fit,error_m=error,
            native_mocap_seed_calls=0,leg_and_root_controls_unchanged=True,
            leg_spine_root_controls_unchanged=not spine_assist,spine_assist=spine_assist))
        if not math.isfinite(error) or error>CONTROLS['fit_tolerance_m']:
            raise RuntimeError('Standing care same-target FK failed')
        if float(w.sim.get_world_time())!=clock:raise RuntimeError('Hypothetical care FK advanced time')
        return pose
    except BaseException:
        pose.restore();driver.sync_held();raise
