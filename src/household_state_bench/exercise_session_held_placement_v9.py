"""Continue regular, oriented held placement from the actual current arm.

Only one initial joint vector differs from the retained regular80-DLS solver.
Canonical goals, .075m/.014Frobenius acceptance, controller/attachment updates,
release and support gates remain unchanged. No fallback or output repair.
Precise bar release continues through the unchanged V7 implementation.
"""
import json

from .exercise_session_bar_continuation_v7 import ExerciseSessionRuntimeV7, ExerciseSessionQwenV7


PROFILE='REGULAR_ORIENTED_HELD_PLACEMENT_CURRENT_POSE_V9'


class _CurrentHeldPlacement:
    def robot_arm_target(self,target,orientation=None,*,precise=False):
        job=self.robot_job
        if precise or orientation is None or job is None or job.get('phase')!='align_release':
            return super().robot_arm_target(target,orientation,precise=precise)
        w,np=self.w,self.w.np;key=job.get('key');manager=w.grasp(0)
        self.require(key in w.items,'Current placement requires its original native object')
        self.require(manager.is_grasped and int(manager.snap_idx)==int(w.items[key].object_id),
            'Current placement requires the exact native held object ID')
        attachment=job.get('attachment')
        self.require(attachment is not None and attachment.manager is manager and
            int(attachment.object_id)==int(w.items[key].object_id),
            'Current placement requires the matching original native attachment manager')
        attachment.check_held()
        original_K=np.asarray(attachment.K,dtype=float).copy()
        self.require(original_K.shape==(4,4)and np.isfinite(original_K).all(),
            'Current placement requires the original finite attachment K')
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
        history=[]
        try:
            for _ in range(80):
                actual=measure(joints);error=desired-actual;history.append(float(np.linalg.norm(error)))
                pe=float(np.linalg.norm(np.asarray(a.ee_transform(0).translation)-target))
                re=float(np.linalg.norm(np.asarray(a.ee_transform(0).rotation())-orientation))
                if pe<=.005 and re<=.007:break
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
                    if np.linalg.norm(desired-measure(trial))<history[-1]-1e-7:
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
                    precision_profile='REGULAR_NATIVE_ARM',original_joints=original.tolist(),
                    solver_seed=solver_seed.tolist(),solver_initialization='ONE_ACTUAL_CURRENT_NATIVE_POSE_CONTINUATION_NO_MULTISTART',
                    end_joints=joints.tolist(),actual_end_joint_readback=[float(v)for v in a.arm_joint_pos],
                    history=history,lower=lower.tolist(),upper=upper.tolist(),profile=PROFILE,
                    held_native_object_id=int(w.items[key].object_id),canonical_target_and_regular_gates_unchanged=True))+'\n')
            self.require(final_error<=.075 and rotation_error<=.014,
                'Robot hand cannot reach original regular held placement pose from current native arm')
            return dict(start=original,end=joints.copy(),history=history,final_error_m=final_error,
                actual_lower_limits=lower.copy(),actual_upper_limits=upper.copy())
        finally:
            measure(original)
            self.require(np.array_equal(np.asarray(attachment.K),original_K),'Original placement attachment K changed')
            attachment.check_held()


class ExerciseSessionRuntimeV9(_CurrentHeldPlacement,ExerciseSessionRuntimeV7):
    pass


class ExerciseSessionQwenV9(_CurrentHeldPlacement,ExerciseSessionQwenV7):
    pass
