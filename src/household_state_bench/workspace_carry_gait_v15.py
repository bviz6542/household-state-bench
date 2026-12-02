"""Human held transport: plan the same arm constraint that execution retains."""
from copy import deepcopy
import math
from .workspace_transitions import LIMITS,TOL,deltas,rigid,interpolate_joints,check_interval
from .workspace_transition_state import native_state
from .workspace_gait_v8 import interpolate_rigid,control_joints,advance_human_route as original_route


def verify_readback(w,actual,expected):
    np=w.np
    for key in ('F','B','O','C','q'):
        if np.max(np.abs(np.asarray(actual[key])-expected[key]))>TOL:
            raise RuntimeError('Carry gait actual planned state mismatch: '+key)
    for key in ('hands','feet'):
        if set(actual[key])!=set(expected[key]) or any(np.max(np.abs(np.asarray(actual[key][k])-expected[key][k]))>TOL for k in actual[key]):
            raise RuntimeError('Carry gait actual FK mismatch: '+key)


def single_carry_path(w,start,goal,carry):
    """Size one fixed curve once using paused FK; never change its endpoints."""
    np=w.np
    def sample(n):
        controls=[];measured=[]
        for i in range(n+1):
            alpha=i/n;F=interpolate_rigid(start['F'],goal['F'],alpha);B=interpolate_rigid(start['B'],goal['B'],alpha)
            O=np.asarray(start['C'])@np.linalg.inv(B)@F
            q=control_joints(interpolate_joints(start['q'],goal['q'],start['groups'],alpha),start['groups'])
            for k,v in carry.items():q[k]=v
            state=dict(F=F.tolist(),B=B.tolist(),O=rigid(O).tolist(),C=deepcopy(start['C']),q=q)
            actual=w._apply_state(state);controls.append(state);measured.append(actual)
        return controls,measured
    M=192
    _,dense=sample(M)
    differences=[deltas(a,b,start['groups'])for a,b in zip(dense,dense[1:])]
    peak={k:max(row[k]for row in differences)for k in LIMITS}
    N=max(2,math.ceil(2*M*max(peak[k]/LIMITS[k]for k in LIMITS)))
    if N>384:raise RuntimeError('Single carry gait curve exceeds384interval cap')
    controls,measured=sample(N)
    for a,b in zip(measured,measured[1:]):check_interval(a,b,start['groups'])
    w.event('carry_gait_path_validated',intervals=N,dense_subdivisions=M,dense_peak=peak,actual_start=start,actual_goal=goal,carry_arm=carry,planned_native=measured,no_path_retry=True)
    return N,controls,measured


def advance_human_route(w,points):
    if not w.jobs.get(1,{}).get('carry_arm'):
        return original_route(w,points)
    return _advance_carry_route(w,points)


def _advance_carry_route(w,points):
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
        goal=native_state(w)
        carry={int(k):float(v) for k,v in w.jobs[1]['carry_arm'].items()}
        pinned=list(goal['q'])
        for k,v in carry.items():pinned[k]=v
        goal=w._apply_state(dict(goal,q=pinned))
        N=2
        w.event('gait_bridge_candidate',intervals=None,actual_start=start,actual_goal=goal,carry_arm=carry,
                measured_endpoint_metrics=deltas(start,goal,start['groups']),
                fixed_sizing_rule='Single held-arm-constrained curve; fixed192 FK sizing, one validation, cap384; no retry')
        if np.max(np.abs(np.asarray(start['C'])-goal['C']))>TOL:raise RuntimeError('Gait changed actor fixed frame')
        primary_error=None
        try:
            N,states,measured=single_carry_path(w,start,goal,carry)
        except BaseException as error:
            primary_error=error
            w.event('gait_planning_rejected',error=repr(error),tick_before_actual_step=w.tick)
            raise
        finally:
            w._operator_heartbeat('RESTORING')
            try:w._apply_state(start)
            except BaseException as restore_error:
                w.event('gait_restore_error',error=repr(restore_error),primary_error=repr(primary_error))
                if primary_error is None:raise
            finally:w._operator_heartbeat('IDLE')
        if float(w.sim.get_world_time())!=clock:raise RuntimeError('Paused gait planning advanced native time')
        for key,obj in w.items.items():
            if float(np.max(np.abs(np.asarray(obj.transformation)-saved_objects[key])))>TOL:
                raise RuntimeError('Paused gait planning moved a task object')
        path=dict(points_identity=id(points),states=states,measured=measured,index=0,endpoint=endpoint,N=N)
        w._gait_path=path
        w.event('gait_bridge_planned',intervals=N,endpoint_metrics=deltas(start,goal,start['groups']),
                double_translation_removed=True,paused_native_seconds=0.,fallback=False,
                controller_mocap_frame=int(w.walk.walk_mocap_frame),root_start=start['F'],root_goal=goal['F'])
    if path['points_identity']!=id(points):raise RuntimeError('Active gait path belongs to another route')
    path['index']+=1;actual=w._apply_state(path['states'][path['index']])
    verify_readback(w,actual,path['measured'][path['index']])
    if path['index']==path['N']:
        if path['endpoint']:points.pop(0)
        w._gait_path=None
        # A real interval barrier separates final gait from face/reach/planning.
        # Returning True here would issue two motions in one native interval.
        return False
    return False
