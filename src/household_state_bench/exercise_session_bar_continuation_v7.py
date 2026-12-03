"""Single-current-pose continuation for the canonical precise bar release.

Only the initial joint vector differs from the retained scalar native FK fit.
The goal,80-iteration damped least-squares procedure, finite limits,0.2mm/
0.0002Frobenius gates and final restoration remain unchanged. No multistart,
symmetry substitution, alternative goal, new native environment or model call.
"""
import json

from .exercise_session_bar_lane_v6 import ExerciseSessionRuntimeV6, ExerciseSessionQwenV6


PROFILE='PRECISE_CANONICAL_BAR_CURRENT_POSE_CONTINUATION_V7'


class _PreciseBarContinuation:
    def robot_arm_target(self,target,orientation=None,*,precise=False):
        job=self.robot_job
        if not precise or orientation is None or job is None or job.get('key')!='barbell' or \
                job.get('phase')not in ('bar_align_above','bar_lower_vertical'):
            return super().robot_arm_target(target,orientation,precise=precise)
        self._lane_same_grasp(job)
        w,np=self.w,self.w.np;a=w.actor(0)
        original=np.asarray(a.arm_joint_pos,dtype=float).copy()
        self.require(1<=len(original)<=10 and np.isfinite(original).all(),'Actual finite current native arm required')
        lower,upper=(np.asarray(x,dtype=float)for x in a.arm_joint_limits)
        self.require(lower.shape==original.shape and upper.shape==original.shape and
            np.isfinite(lower).all()and np.isfinite(upper).all()and np.all(lower<=upper)and
            np.all(original>=lower)and np.all(original<=upper),
            'Actual current native arm is outside its scalar limits; no seed correction')
        # The previous actual interval is the only seed. In particular, do not
        # reset a continuous precise path to the neutral finite-limit midpoint.
        joints=original.copy();solver_seed=joints.copy()
        def position_measure(values):
            self.set_robot_arm(values)
            return np.asarray(a.ee_transform(0).translation,dtype=float)
        orientation=np.asarray(orientation,dtype=float)
        desired=np.r_[np.asarray(target),orientation.reshape(-1)*.25]
        def measure(values):
            position=position_measure(values)
            return np.r_[position,np.asarray(a.ee_transform(0).rotation()).reshape(-1)*.25]
        history=[]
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
                step=jac.T@np.linalg.solve(jac@jac.T+np.eye(len(desired))*.025**2,error)
                norm=float(np.linalg.norm(step))
                if norm>.18:step*=.18/norm
                accepted=False
                for fraction in (1.,.5,.25):
                    trial=np.clip(joints+step*fraction,lower,upper)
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
                    target_pose_and_thresholds_unchanged=True))+'\n')
            self.require(final_error<=.0002 and rotation_error<=.0002,
                'Robot hand cannot reach exact original bar release pose from current native continuation')
            return dict(start=original,end=joints.copy(),history=history,final_error_m=final_error,
                actual_lower_limits=lower.copy(),actual_upper_limits=upper.copy())
        finally:measure(original)


class ExerciseSessionRuntimeV7(_PreciseBarContinuation,ExerciseSessionRuntimeV6):
    pass


class ExerciseSessionQwenV7(_PreciseBarContinuation,ExerciseSessionQwenV6):
    pass
