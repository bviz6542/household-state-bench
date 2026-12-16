"""Versioned robot towel placement with free orientation and unchanged support gates.

No object pose is assigned here. The native grasp attachment carries the tool;
a bounded arm fit places its measured bounding-box bottom center at the same
receiver anchor. The existing same-ID release, containment and bottom-support
checks still decide whether transport completed.
"""
PROFILE='hygiene_v3_robot_towel_bottom_center_v1'
FIT_TOLERANCE_M=.005

def bounds_bottom_center(low,high):
    import numpy as np
    low,high=np.asarray(low,dtype=float),np.asarray(high,dtype=float)
    if low.shape!=(3,) or high.shape!=(3,) or not np.isfinite([low,high]).all() or np.any(low>high):
        raise ValueError('Finite ordered native world bounds required')
    return np.asarray([(low[0]+high[0])/2,low[1],(low[2]+high[2])/2])

def place_towel_bottom_center(driver,item,target):
    from .hygiene_reference import CONTROLS
    from .hygiene_robot_ik import bounded_fk_fit,BoundedFKError
    w,np=driver.w,driver.w.np
    if (item,target)!=('face_towel','used_towel_receiver') or w.plan.get('robot_towel_release_profile')!=PROFILE:
        raise ValueError('Explicit towel-to-receiver motor profile required')
    actor=w.actor(0);obj=w.items[item]
    if (driver.flow.hands['robot']!=item or not w.grasp(0).is_grasped
            or int(w.grasp(0).snap_idx)!=int(obj.object_id)):
        raise RuntimeError('Actual same-ID carried towel required')
    goal=np.asarray(w.region_target(item,target),dtype=float).copy()
    def measure():
        driver.sync_held();return bounds_bottom_center(*w.world_bounds(obj))
    start=np.asarray(actor.arm_joint_pos,dtype=float).copy();low,high=driver.robot_arm_limits(start)
    clock=float(w.sim.get_world_time());record=dict(tick=w.tick,release_profile=PROFILE,
        objective='actual held-object AABB bottom center; orientation free',unchanged_receiver_anchor=goal.tolist())
    if not hasattr(driver,'robot_ik_records'):driver.robot_ik_records=[]
    try:
        fitted=bounded_fk_fit(start,low,high,driver.command_robot_arm,measure,goal,
                             iterations=CONTROLS['ik_iterations'],tolerance=FIT_TOLERANCE_M)
    except BoundedFKError as failure:
        driver.robot_ik_records.append(dict(record,**failure.report));w.write('robot_ik_fits.json',driver.robot_ik_records);raise
    if float(w.sim.get_world_time())!=clock:raise RuntimeError('Paused placement fit advanced native time')
    driver.robot_ik_records.append(dict(record,**fitted));w.write('robot_ik_fits.json',driver.robot_ik_records)
    end=np.asarray(actor.arm_joint_pos,dtype=float).copy();driver.command_robot_arm(start);driver.sync_held()
    driver.actions[0]='PLACE '+item+' inside '+target
    for frame in range(1,CONTROLS['reach_ticks']+1):
        u=frame/CONTROLS['reach_ticks'];driver.command_robot_arm(start*(1-u)+end*u);driver.sync_held();yield
    actual=measure();error=float(np.linalg.norm(actual-goal))
    if not np.isfinite(error) or error>FIT_TOLERANCE_M:raise RuntimeError('Actual interpolated towel bottom missed receiver anchor')
    # Native release retains the measured pose; it may still fail containment or
    # support. Never correct a released object or credit an unsuccessful move.
    driver.release(0,item,target,'RETURN_ITEM')
    driver.event('native_transport_ack',actor='robot',item=item,target=target,native_id=int(obj.object_id),
                 release_profile=PROFILE,orientation_fixed=False,post_release_pose_correction=False)
    yield
