"""Precise held-towel basket solver with current seed AND bound-aware steps.

This is an explicit NEW motor solver law, not an initializer-only correction:
violating axes are fixed at original step limits, then free axes re-solve the
remaining residual. The add-only active set makes no global QP/KKT claim.
Original80outer/.006FD/.025damping/.18truststep/three backtracks and precise
0.2mm/0.0002Frobenius gates are retained. Canonical goal, K, fixture/rim/support,
release and V11 bar C2 remain unchanged. No fallback, multistart or retry.
"""
import json

from .exercise_session_human_bar_symmetry_v11 import (
    ExerciseSessionRuntimeV11,ExerciseSessionQwenV11,ExerciseSessionCoverageReferenceV11)
from .exercise_session_runtime_v2 import BASKET_PHASES


PROFILE='PRECISE_HELD_TOWEL_BASKET_BOUND_FEASIBLE_RESIDUAL_DLS_V12'



def bounded_residual_dls_step_v12(jac,error,lower_step,upper_step,np):
    """Add-only active-set regularized LS; feasible, not a global QP claim.

    Violating axes are fixed to their original step bounds and their residual
    contribution is removed before re-solving the remaining free axes. Axes
    never release within this bounded step. At most n axes are fixed, with
    one final feasible solve; this is not a full KKT active-set optimizer.
    """
    if jac.ndim!=2:raise ValueError('Finite matrix DLS Jacobian required')
    n=jac.shape[1]
    if error.shape!=(jac.shape[0],) or lower_step.shape!=(n,) or upper_step.shape!=(n,) or not(        np.isfinite(jac).all()and np.isfinite(error).all()and np.isfinite(lower_step).all()and        np.isfinite(upper_step).all()and np.all(lower_step<=0)and np.all(upper_step>=0)):
        raise ValueError('Finite current-feasible bounded DLS system required')
    step=np.zeros(n);fixed=np.zeros(n,dtype=bool);records=[]
    for iteration in range(n+1):
        free=~fixed;residual=error-jac[:,fixed]@step[fixed]
        if free.any():
            columns=jac[:,free]
            step[free]=columns.T@np.linalg.solve(columns@columns.T+np.eye(jac.shape[0])*.025**2,residual)
        violated=(~fixed)&((step<lower_step)|(step>upper_step));indices=np.flatnonzero(violated)
        records.append(dict(iteration=iteration,fixed_axes=np.flatnonzero(fixed).tolist(),new_violating_axes=indices.tolist()))
        if not len(indices):
            if not(np.isfinite(step).all()and np.all(step>=lower_step-1e-12)and np.all(step<=upper_step+1e-12)):
                raise ValueError('Bounded DLS produced an infeasible step')
            return step,records
        step[indices]=np.minimum(np.maximum(step[indices],lower_step[indices]),upper_step[indices]);fixed[indices]=True
    raise ValueError('Bounded DLS exceeded its finite joint-count cap')

class _CurrentBasketContinuation:
    def robot_arm_target(self,target,orientation=None,*,precise=False):
        job=self.robot_job
        if not precise or orientation is None or job is None or not (
            job.get('key')=='hand_towel' and job.get('action')=='RETURN_ITEM' and
            job.get('target')=='used_towel_home' and job.get('phase') in BASKET_PHASES):
            return super().robot_arm_target(target,orientation,precise=precise)
        w,np=self.w,self.w.np;key=job.get('key');manager=w.grasp(0)
        self.require(key in w.items,'Current basket continuation requires its original native object')
        self.require(manager.is_grasped and int(manager.snap_idx)==int(w.items[key].object_id),
            'Current basket continuation requires the exact native held object ID')
        attachment=job.get('attachment')
        self.require(attachment is not None and attachment.manager is manager and
            int(attachment.object_id)==int(w.items[key].object_id),
            'Current basket continuation requires the matching original native attachment manager')
        attachment.check_held()
        original_K=np.asarray(attachment.K,dtype=float).copy()
        self.require(original_K.shape==(4,4)and np.isfinite(original_K).all(),
            'Current basket continuation requires the original finite attachment K')
        a=w.actor(0);original=np.asarray(a.arm_joint_pos,dtype=float).copy()
        self.require(1<=len(original)<=10 and np.isfinite(original).all(),'Actual finite current native arm required')
        lower,upper=(np.asarray(x,dtype=float)for x in a.arm_joint_limits)
        self.require(lower.shape==original.shape and upper.shape==original.shape and
            np.isfinite(lower).all()and np.isfinite(upper).all()and np.all(lower<=upper)and
            np.all(original>=lower)and np.all(original<=upper),
            'Actual current native arm is outside scalar limits; no seed correction')
        joints=original.copy();solver_seed=joints.copy()
        def position_measure(values):
            self.set_robot_arm(values)
            return np.asarray(a.ee_transform(0).translation,dtype=float)
        orientation=np.asarray(orientation,dtype=float)
        desired=np.r_[np.asarray(target),orientation.reshape(-1)*.25]
        def measure(values):
            position=position_measure(values)
            return np.r_[position,np.asarray(a.ee_transform(0).rotation()).reshape(-1)*.25]
        history=[];active_set_steps=[]
        try:
            for _ in range(80):
                actual=measure(joints);error=desired-actual;history.append(float(np.linalg.norm(error)))
                pe=float(np.linalg.norm(np.asarray(a.ee_transform(0).translation)-target))
                re=float(np.linalg.norm(np.asarray(a.ee_transform(0).rotation())-orientation))
                if pe<=.00002 and re<=.00002:break
                columns=[]
                for index in range(len(joints)):
                    trial=joints.copy()
                    delta=.006 if joints[index]+.006<=upper[index]else-.006
                    trial[index]=np.clip(joints[index]+delta,lower[index],upper[index])
                    applied=trial[index]-joints[index]
                    columns.append((measure(trial)-actual)/applied if abs(applied)>1e-10 else np.zeros(len(desired)))
                jac=np.stack(columns,axis=1)
                step,active=bounded_residual_dls_step_v12(jac,error,lower-joints,upper-joints,np)
                active_set_steps.append(active)
                norm=float(np.linalg.norm(step))
                if norm>.18:step*=.18/norm
                accepted=False
                for fraction in (1.,.5,.25):
                    trial=joints+step*fraction
                    self.require(np.all(trial>=lower-1e-12)and np.all(trial<=upper+1e-12),
                        'Bound-feasible basket trial left original scalar limits')
                    # The step was solved within bounds. Remove round-off only.
                    trial=np.minimum(np.maximum(trial,lower),upper)
                    if np.linalg.norm(desired-measure(trial))<history[-1]-1e-10:
                        joints=trial;accepted=True;break
                if not accepted:break
            measure(joints)
            final_error=float(np.linalg.norm(np.asarray(a.ee_transform(0).translation)-target))
            rotation_error=float(np.linalg.norm(np.asarray(a.ee_transform(0).rotation())-orientation))
            with(w.out/'robot_target_measurements.jsonl').open('a')as stream:
                stream.write(json.dumps(dict(tick=w.tick,target=np.asarray(target).tolist(),
                    actual_ee=[float(v)for v in a.ee_transform(0).translation],
                    base_position=[float(v)for v in a.base_pos],base_yaw=float(a.base_rot),
                    final_error_m=final_error,rotation_matrix_error=rotation_error,
                    target_rotation=orientation.tolist(),actual_rotation=np.asarray(a.ee_transform(0).rotation()).tolist(),
                    precision_profile='BAR_CARTESIAN_0P2MM_0P0002FROB',original_joints=original.tolist(),
                    solver_seed=solver_seed.tolist(),solver_initialization='ONE_ACTUAL_CURRENT_NATIVE_POSE_CONTINUATION_NO_MULTISTART',
                    end_joints=joints.tolist(),actual_end_joint_readback=[float(v)for v in a.arm_joint_pos],
                    history=history,lower=lower.tolist(),upper=upper.tolist(),profile=PROFILE,
                    active_set_steps=active_set_steps,
                    solver_step_law='BOUND_FEASIBLE_ADD_ONLY_RESIDUAL_REDISTRIBUTED_DLS_NOT_GLOBAL_QP',
                    held_native_object_id=int(w.items[key].object_id),canonical_target_and_precise_gates_unchanged=True,basket_phase=job['phase']))+'\n')
            self.require(final_error<=.0002 and rotation_error<=.0002,
                'Robot hand cannot reach original precise basket pose from current native arm')
            return dict(start=original,end=joints.copy(),history=history,active_set_steps=active_set_steps,final_error_m=final_error,
                actual_lower_limits=lower.copy(),actual_upper_limits=upper.copy())
        finally:
            measure(original)
            self.require(np.array_equal(np.asarray(attachment.K),original_K),'Original basket attachment K changed')
            attachment.check_held()


class ExerciseSessionRuntimeV12(_CurrentBasketContinuation,ExerciseSessionRuntimeV11):
    pass


class ExerciseSessionQwenV12(_CurrentBasketContinuation,ExerciseSessionQwenV11):
    pass


class ExerciseSessionCoverageReferenceV12(_CurrentBasketContinuation,ExerciseSessionCoverageReferenceV11):
    pass
