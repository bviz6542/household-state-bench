"""Explicit intended rigid heading command; never project a measured pose.

The native partial rotation setter keeps accumulated root scale/shear. The
humanoid's commanded heading is a rigid Y rotation, as the SDK setter itself
specifies. Supply-facing now issues that full rigid command, then uses the
same SDK ground setter to preserve the admitted ground point. Original .15rad
steps, source/destination position, joints, targets and reach/feet gates remain.
"""
import json
import math
import numpy as np

from .exercise_ground_binding_v5 import ExerciseGroundBindingV5
from .exercise_low_source_runtime_v4 import ExerciseLowSourceRuntimeV4
from .exercise_face_source_v3 import source_face_step


def rigid_heading_command(yaw,offset_rot,root_translation):
    values=[float(yaw),float(offset_rot),*[float(v)for v in root_translation]]
    if len(values)!=5 or not all(math.isfinite(v)for v in values):
        raise ValueError('Finite intended SDK heading and current root position required')
    a=values[0]-values[1];c,s=math.cos(a),math.sin(a)
    return [[c,0.,s,values[2]],[0.,1.,0.,values[3]],[-s,0.,c,values[4]],[0.,0.,0.,1.]]


class ExerciseHeadingWorldV6(ExerciseGroundBindingV5):
    def command_supply_heading(self,yaw,ground):
        a=self.actor(1);np=self.np
        before=dict(root=self.matrix_rows(a.sim_obj.transformation),base=self.matrix_rows(a.base_transformation),
            offset=self.matrix_rows(a.offset_transform),ground=list(a.base_pos),actual_yaw=float(a.base_rot))
        command=rigid_heading_command(yaw,float(a.offset_rot),list(a.sim_obj.transformation.translation))
        # An intended unit rigid heading, not normalization of the observed
        # matrix or a post-hoc correction of a rejected pose.
        a.sim_obj.transformation=self.native_matrix(command)
        raw_after_heading=self.matrix_rows(a.sim_obj.transformation)
        after_heading_ground=list(a.base_pos)
        a.base_pos=self.mn.Vector3(ground);a.update()
        after=dict(root=self.matrix_rows(a.sim_obj.transformation),base=self.matrix_rows(a.base_transformation),
            offset=self.matrix_rows(a.offset_transform),ground=list(a.base_pos),actual_yaw=float(a.base_rot))
        error=float(np.max(np.abs(np.asarray(raw_after_heading)-np.asarray(command))))
        ground_error=float(np.max(np.abs(np.asarray(after['ground'])-np.asarray(ground))))
        row=dict(tick=self.tick,native_seconds=float(self.sim.get_world_time()),before=before,
            intended_yaw=yaw,intended_ground=[float(v)for v in ground],intended_full_rigid_root=command,
            raw_after_heading=raw_after_heading,after_heading_ground=after_heading_ground,after=after,
            command_readback_max_error=error,ground_error=ground_error,full_rigid_heading=True,
            projection_of_measured_matrix=False,asset_or_native_anatomy_resized=False,
            uses_original_SDK_heading_formula=True)
        with(self.out/'human_supply_heading_binding.jsonl').open('a')as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        if error>1e-5:raise RuntimeError('Full rigid human heading command/readback exceeds native budget')
        if ground_error>2e-5:raise RuntimeError('Supply-facing changed admitted source position')


class ExerciseHeadingRuntimeV6(ExerciseLowSourceRuntimeV4):
    def _face_supply_target(self,job,target,held):
        w=self.w;actor=w.actor(1);position=[float(v)for v in actor.base_pos]
        face=source_face_step(float(actor.base_rot),position,target)
        if face['done']:return True
        w.command_supply_heading(float(actor.base_rot)+face['applied_step'],position)
        if held:self.held_update(1,job['key'],job)
        else:w.stand()
        self.require(max(abs(float(a)-b)for a,b in zip(actor.base_pos,position))<=2e-5,
                     'Supply-facing changed its fixed admitted position')
        self.event('human_supply_face',object_id=job['key'],phase=job['phase'],held=held,**face)
        return False
