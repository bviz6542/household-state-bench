"""Bounded paused FK fitting; numerical starts never move the episode clock."""
import numpy as np


class BoundedFKError(RuntimeError):
    def __init__(self,report):
        self.report=report
        super().__init__('Declared native FK starts exhausted; original arm restored')


def bounded_fk_fit(start,low,high,command,measure,target,*,iterations=70,tolerance=.025,seed_hint=None):
    from .hygiene_reference import finite_difference_probe
    start,low,high,target=[np.asarray(x,dtype=float).copy() for x in (start,low,high,target)]
    target=target.reshape(-1)
    if start.ndim!=1 or low.shape!=start.shape or high.shape!=start.shape or target.size%3 or not target.size:
        raise ValueError('Finite native scalar limits and three-coordinate objectives required')
    if not np.isfinite(np.r_[start,low,high,target]).all() or np.any(low>high) or np.any(start<low) or np.any(start>high):
        raise ValueError('Actual starts must already be inside finite ordered limits')
    if type(iterations)!=int or iterations<1 or not np.isfinite(tolerance) or tolerance<=0:raise ValueError('Positive fixed fit budget/tolerance required')
    # The installed continuous arm joint uses +/-1e6 sentinel limits. Those
    # remain actual command limits, but are unsuitable numerical seed angles.
    # Local seed spans are at most one turn; actual evidence is never wrapped.
    seed_low=np.maximum(low,start-np.pi);seed_high=np.minimum(high,start+np.pi)
    alternate=np.where(np.arange(len(start))%2,.75,.25)
    seeds=[start,(seed_low+seed_high)/2,seed_low+(seed_high-seed_low)*alternate,seed_low+(seed_high-seed_low)*(1-alternate)]
    hint=None
    if seed_hint is not None:
        hint=np.asarray(seed_hint,dtype=float).copy()
        if hint.shape!=start.shape or not np.isfinite(hint).all() or np.any(hint<low) or np.any(hint>high):
            raise ValueError('Declared native seed hint must match actual shape and limits')
        # Four starts and the existing per-start iteration cap stay fixed.
        seeds=[hint,seeds[0],seeds[1],seeds[2]]
    report=dict(method='bounded_native_FK_four_fixed_starts_optional_declared_hint_v1',target=target.tolist(),
        actual_start=start.tolist(),lower_limits=low.tolist(),upper_limits=high.tolist(),
        iterations_per_start=iterations,maximum_starts=4,tolerance_m=tolerance,trials=[])
    report.update(seed_lower=seed_low.tolist(),seed_upper=seed_high.tolist(),actual_joint_evidence_wrapped=False)
    report['declared_seed_hint']=None if hint is None else hint.tolist()
    try:
        for index,seed in enumerate(seeds):
            if any(np.array_equal(seed,earlier) for earlier in seeds[:index]):continue
            q=seed.copy();row=dict(index=index,seed=q.tolist(),history=[]);report['trials'].append(row)
            for unused in range(iterations+1):
                command(q);actual=np.asarray(measure(),dtype=float).reshape(-1)
                if actual.shape!=target.shape or not np.isfinite(actual).all():raise ValueError('Finite same-shaped native FK required')
                error=target-actual;distance=float(np.linalg.norm(error));maximum=float(np.max(np.linalg.norm(error.reshape(-1,3),axis=1)))
                row['history'].append(dict(l2_m=distance,maximum_point_error_m=maximum))
                if maximum<=tolerance:
                    report.update(success=True,selected_start=index,actual=actual.tolist(),solution=q.tolist(),maximum_point_error_m=maximum)
                    return report
                if unused==iterations:break
                columns=[]
                for j in range(len(q)):
                    probe=finite_difference_probe(q[j],low[j],high[j])
                    if probe is None:columns.append(np.zeros_like(actual));continue
                    candidate=q.copy();candidate[j],delta=probe;command(candidate)
                    sample=np.asarray(measure(),dtype=float).reshape(-1)
                    if not np.isfinite(sample).all():raise ValueError('Nonfinite native FK probe')
                    columns.append((sample-actual)/delta)
                command(q);jac=np.stack(columns,axis=1)
                step=jac.T@np.linalg.solve(jac@jac.T+np.eye(len(target))*.035**2,error)
                step=np.clip(step,-.12,.12);accepted=False
                for fraction in (1.,.5,.25,.1,.03):
                    candidate=np.clip(q+step*fraction,low,high);command(candidate)
                    value=np.asarray(measure(),dtype=float).reshape(-1)
                    if not np.isfinite(value).all():raise ValueError('Nonfinite native FK candidate')
                    if np.linalg.norm(target-value)<distance-1e-9:q=candidate;accepted=True;break
                if not accepted:break
            row['final_joints']=q.tolist()
        report['success']=False
        raise BoundedFKError(report)
    except BaseException:
        command(start);measure()  # Restore the attached tool as well as the arm.
        raise
