"""Same FK endpoints, explicit natural timing and real postrelease withdrawal."""
import math


def retime_reach(w,uid,plan):
    if plan.get('natural_timing_v4'):return
    from .workspace_human_reach_v14 import set_fraction
    from .workspace_transition_state import native_state
    from .workspace_transitions import check_interval
    from .workspace_transport import MAX_EE_STEP_M
    np=w.np;a=w.actor(uid);n=max(plan['steps'],int(math.ceil(.6/w.dt)))
    assert plan['index']==0 and n<=384
    clock=float(w.sim.get_world_time())
    original=list(a.arm_joint_pos)if uid==0 else(list(a.sim_obj.joint_positions),w.mn.Matrix4(a.offset_transform),w.mn.Matrix4(a.base_transformation))
    rows=[];points=[]
    try:
        for i in range(n+1):
            if uid==0:a.arm_joint_pos=((1-i/n)*plan['start']+(i/n)*plan['end']).tolist();a.update()
            else:set_fraction(w,plan,i/n)
            points.append(np.asarray(a.ee_transform(plan.get('active_hand',0) if uid==1 else 0).translation).tolist())
            if uid==1:rows.append(native_state(w))
        max_step=float(max(np.linalg.norm(np.diff(np.asarray(points),axis=0),axis=1)))
        assert max_step<=MAX_EE_STEP_M
        if uid==1:
            measures=[check_interval(x,y,x['groups'])for x,y in zip(rows,rows[1:])]
    finally:
        if uid==0:a.arm_joint_pos=original;a.update()
        else:a.set_joint_transform(*original);a.update()
    assert float(w.sim.get_world_time())==clock
    plan.update(steps=n,natural_timing_v4=True,planned_ee_path=points,planned_max_ee_step_m=max_step)
    if uid==1:
        plan['planned_human_states']=rows
        plan['planned_human_maxima']={k:max(r[k]for r in measures)for k in measures[0]}
    w.event('reach_same_curve_retimed',actor='human'if uid else'robot',item=plan['item'],phase=plan['phase'],steps=n,requested_seconds=n*w.dt,minimum_seconds=.6,endpoint_search=False)


def withdraw_after_release(w,uid,job):
    from .workspace_transport import plan_reach,apply_reach
    from .workspace_release_after_retract_v5 import advance_release_retract
    key=job['key']
    if job.get('support_due_after_interval'):return False
    if job['phase']=='reach_release':
        advance_release_retract(w,uid,key,job)
        if job['phase']=='retract':
            # Returning to the carry pose can leave the fingers under the
            # placed keyboard. Withdraw toward the body AND above the table.
            point=w.np.asarray(w.actor(uid).ee_transform(0).translation).copy()
            delta=w.np.asarray(w.actor(uid).base_pos)-point;delta[1]=0.
            length=float(w.np.linalg.norm(delta))
            if length<1e-6:raise RuntimeError('No finite postrelease withdrawal direction')
            target=point+delta/length*.18+w.np.asarray([0.,.18,0.])
            job['reach']=plan_reach(w,uid,target,item=key,phase='withdraw')
            retime_reach(w,uid,job['reach']);job['forward_withdrawal']=True
            job['pending_release']['retract_steps']=job['reach']['steps']
            w.event('postrelease_withdrawal_planned',actor='human'if uid else'robot',item=key,target=target.tolist(),object_already_released=True,object_pose_correction=False)
        return False
    if not job.get('forward_withdrawal'):raise RuntimeError('Explicit withdrawal missing')
    if apply_reach(w,uid,job['reach']):
        job['support_due_after_interval']=True
        job['pending_release']['last_retract_command_tick']=w.tick
        job['pending_release']['last_retract_command_native_time']=float(w.sim.get_world_time())
    return False
