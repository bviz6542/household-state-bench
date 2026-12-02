"""One bounded, measured bridge per mocap command; no physics or retry here."""
from copy import deepcopy
import math
from .workspace_transitions import (LIMITS,TOL,deltas,rotation_quaternion,
    rotation_matrix,slerp,interpolate_joints,check_interval,rigid)
from .workspace_transition_state import native_state


def interval_count(values):
    ratios=[float(values[k])/LIMITS[k] for k in LIMITS]
    if not all(math.isfinite(x) and x>=0 for x in ratios):
        raise ValueError('Finite nonnegative measured gait deltas required')
    n=max(2,math.ceil(2*max(ratios)))
    if n>64:raise RuntimeError('Gait endpoint exceeds declared64-interval bridge cap')
    return n


def interpolate_rigid(a,b,t):
    import numpy as np
    a,b=rigid(a),rigid(b);out=np.eye(4)
    qa,qb=rotation_quaternion(a),rotation_quaternion(b)
    qa,qb=qa/np.linalg.norm(qa),qb/np.linalg.norm(qb)
    q=slerp(qa,qb,t);q=q/np.linalg.norm(q)
    # Normalize authored CONTROL quaternions, never a measured native matrix.
    out[:3,:3]=rotation_matrix(q)
    out[:3,3]=(1-t)*a[:3,3]+t*b[:3,3]
    return out


def control_joints(values,groups):
    import numpy as np
    result=list(values)
    for group in groups:
        if group['count']==4:
            offset=group['offset'];q=np.asarray(result[offset:offset+4],dtype=float)
            norm=float(np.linalg.norm(q))
            if not math.isfinite(norm) or norm<1e-9:raise ValueError('Finite control quaternion required')
            result[offset:offset+4]=(q/norm).tolist()
    return result


def advance_human_route(w,points):
    """Retain real mocap, remove double base translation and sudden onset.

    Plan one path length from endpoint metrics, then check each actual FK
    sample once. A failing path is retained and rejected, never lengthened.
    Every executed sample consumes an ordinary native interval/video frame.
    """
    np=w.np;a=w.actor(1)
    path=getattr(w,'_gait_path',None)
    if path is None:
        if not points:return True
        pos=np.asarray(a.base_pos,dtype=float);target=np.asarray(points[0],dtype=float)
        delta=target-pos;distance=float(np.linalg.norm(delta));yaw=float(a.base_rot)
        if distance<=1e-6:
            points.pop(0)
            return not points
        clock=float(w.sim.get_world_time());start=native_state(w)
        saved_objects={k:np.asarray(v.transformation).copy() for k,v in w.items.items()}
        w._operator_heartbeat('PLANNING')
        turn=0.
        if np.linalg.norm(delta[[0,2]])>.001:
            desired=math.atan2(-float(delta[2]),float(delta[0]))
            turn=(desired-yaw+math.pi)%(2*math.pi)-math.pi
            a.base_rot=yaw+max(-.15,min(.15,turn));a.update()
        endpoint=False
        if abs(turn)<=.17:
            travel=min(distance,1.1*w.dt)
            wanted=target if distance<=travel+1e-9 else pos+delta*(travel/distance)
            # The SDK mutates the Matrix passed to reset, including translation.
            # Use the unadvanced base; do not move actor.base_pos and then add
            # the same displacement a second time.
            base=w.mn.Matrix4(a.base_transformation);w.walk.reset(base)
            w.walk.translate_and_rotate_with_gait(travel,0.)
            w.walk.obj_transform_base.translation=w.mn.Vector3(wanted)-a.params.base_offset
            a.set_joint_transform(list(w.walk.joint_pose),w.walk.obj_transform_offset,w.walk.obj_transform_base);a.update()
            if float(np.linalg.norm(np.asarray(a.base_pos)-wanted))>1e-5:
                raise RuntimeError('Authored gait endpoint differs from current navmesh route')
            endpoint=distance<=travel+1e-9
        goal=native_state(w);N=interval_count(deltas(start,goal,start['groups']))
        w.event('gait_bridge_candidate',intervals=N,actual_start=start,actual_goal=goal,
                measured_endpoint_metrics=deltas(start,goal,start['groups']),
                fixed_sizing_rule='ceil(2*max(endpoint_delta/unchanged_limit)), min2 cap64; one path only')
        if np.max(np.abs(np.asarray(start['C'])-goal['C']))>TOL:raise RuntimeError('Gait changed actor fixed frame')
        states=[];previous=start;primary_error=None
        try:
            for i in range(N+1):
                alpha=i/N;F=interpolate_rigid(start['F'],goal['F'],alpha);B=interpolate_rigid(start['B'],goal['B'],alpha)
                O=np.asarray(start['C'])@np.linalg.inv(B)@F
                state=dict(F=F.tolist(),B=B.tolist(),O=rigid(O).tolist(),C=deepcopy(start['C']),
                    q=interpolate_joints(start['q'],goal['q'],start['groups'],alpha))
                state['q']=control_joints(state['q'],start['groups'])
                actual=w._apply_state(state)
                if i:check_interval(previous,actual,start['groups'])
                previous=actual;states.append(state)
        except BaseException as error:
            primary_error=error
            w.event('gait_planning_rejected',error=repr(error),tick_before_actual_step=w.tick)
            raise
        finally:
            w._operator_heartbeat('RESTORING')
            try:
                w._apply_state(start)
            except BaseException as restore_error:
                w.event('gait_restore_error',error=repr(restore_error),primary_error=repr(primary_error))
                if primary_error is None:raise
            finally:w._operator_heartbeat('IDLE')
        if float(w.sim.get_world_time())!=clock:raise RuntimeError('Paused gait planning advanced native time')
        for key,obj in w.items.items():
            if float(np.max(np.abs(np.asarray(obj.transformation)-saved_objects[key])))>TOL:
                raise RuntimeError('Paused gait planning moved a task object')
        path=dict(points_identity=id(points),states=states,index=0,endpoint=endpoint,N=N)
        w._gait_path=path
        w.event('gait_bridge_planned',intervals=N,endpoint_metrics=deltas(start,goal,start['groups']),
                double_translation_removed=True,paused_native_seconds=0.,fallback=False,
                controller_mocap_frame=int(w.walk.walk_mocap_frame),root_start=start['F'],root_goal=goal['F'])
    if path['points_identity']!=id(points):raise RuntimeError('Active gait path belongs to another route')
    path['index']+=1;w._apply_state(path['states'][path['index']])
    if path['index']==path['N']:
        if path['endpoint']:points.pop(0)
        w._gait_path=None
        # A real interval barrier separates final gait from face/reach/planning.
        # Returning True here would issue two motions in one native interval.
        return False
    return False
