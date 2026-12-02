"""One bounded actual-FK human transport segment; no endpoint/pose search."""
import math


def set_fraction(w,plan,fraction):
    from .workspace_transport import nlerp_quaternion,blend_matrix
    a=w.actor(1);first,last=plan['start'],plan['end']
    values=[(1-fraction)*x+fraction*y for x,y in zip(first[0],last[0])]
    for offset in plan['quaternion_offsets']:
        values[offset:offset+4]=nlerp_quaternion(first[0][offset:offset+4],last[0][offset:offset+4],fraction)
    a.set_joint_transform(values,blend_matrix(w,first[1],last[1],fraction),blend_matrix(w,first[2],last[2],fraction));a.update()


def interval_count(max_dense_ratio,subdivisions=192):
    if not math.isfinite(max_dense_ratio)or max_dense_ratio<0:raise ValueError('Finite measured FK rate required')
    count=max(8,int(math.ceil(2*subdivisions*max_dense_ratio)))
    if count>384:raise RuntimeError('Single human reach path exceeds declared384 interval cap')
    return count


def validate_path(w,plan):
    from .workspace_transition_state import native_state
    from .workspace_transitions import deltas,check_interval,LIMITS
    a=w.actor(1);original=(list(a.sim_obj.joint_positions),w.mn.Matrix4(a.offset_transform),w.mn.Matrix4(a.base_transformation))
    def sample(n):
        rows=[]
        for i in range(n+1):set_fraction(w,plan,i/n);rows.append(native_state(w))
        return rows
    try:
        dense=sample(192);groups=dense[0]['groups']
        rates=[deltas(x,y,groups)for x,y in zip(dense,dense[1:])]
        N=interval_count(max(d[k]/LIMITS[k]for d in rates for k in LIMITS))
        rows=sample(N);measures=[check_interval(x,y,groups)for x,y in zip(rows,rows[1:])]
        plan.update(steps=N,planned_human_states=rows,
                    planned_human_maxima={k:max(d[k]for d in measures)for k in LIMITS},
                    path_rule='Same original nlerp joint/frame segment; fixed192 FK sizing then one validation, no alternative path or failed-step retry')
        w.event('paused_human_reach_path_validated',interpolation_steps=N,maxima=plan['planned_human_maxima'],planning_only=True,scene_clock_advanced=False)
    finally:a.set_joint_transform(*original);a.update()


def check_readback(w,plan,index):
    from .workspace_transition_state import native_state
    from .workspace_transitions import TOL
    actual=native_state(w);expected=plan['planned_human_states'][index]
    for key in ('F','q'):
        if w.np.max(w.np.abs(w.np.asarray(actual[key])-w.np.asarray(expected[key])))>TOL:
            raise RuntimeError('Human reach readback differs from one validated path: '+key)
    for key in ('hands','feet'):
        if set(actual[key])!=set(expected[key])or any(w.np.max(w.np.abs(w.np.asarray(actual[key][i])-expected[key][i]))>TOL for i in actual[key]):
            raise RuntimeError('Human reach FK differs from one validated path: '+key)
