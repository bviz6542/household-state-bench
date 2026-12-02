"""Same world-vertical render offset, without cancelling rotation matrices.

For G=base@inverse(offset_base), G^-1@T(d)@G@O has exactly O's
rotation and translation O.t+solve(G.R,d). Preserve those original raw
rotation entries instead of introducing cancellation roundoff on each stop.
No native ground relocation, pose projection, FK or tolerance change.
"""
import json
import numpy as np

from .exercise_world_v2 import ExerciseWorldV2


def translated_local_offset(rig_base,offset,world_delta):
    g=np.asarray(rig_base,dtype=float);o=np.asarray(offset,dtype=float);d=np.asarray(world_delta,dtype=float)
    if g.shape!=(4,4)or o.shape!=(4,4)or d.shape!=(3,)or not np.isfinite(np.r_[g.ravel(),o.ravel(),d]).all():
        raise ValueError('Finite original base/offset and world shift required')
    out=o.copy();out[:3,3]+=np.linalg.solve(g[:3,:3],d)
    return out


class ExerciseGroundBindingV5(ExerciseWorldV2):
    def apply_human_motion(self,joints,offset,base):
        from .native_family_pose import _named_links,_urdf_visual_boxes,_feet_geometry,_link_position
        actor=self.actor(1);mn=self.mn;np=self.np;base=mn.Matrix4(base)
        def snapshot():
            names=_named_links(actor)
            if not hasattr(self,'_binding_foot_geometry'):
                self._binding_foot_geometry=_urdf_visual_boxes(self.runtime['humanoid_urdf'])
            feet=_feet_geometry(actor,names,self._binding_foot_geometry)
            return dict(base=self.matrix_rows(actor.base_transformation),root=self.matrix_rows(actor.sim_obj.transformation),
                offset=self.matrix_rows(actor.offset_transform),ground=list(actor.base_pos),
                foot_links={k:_link_position(actor,names[k]).tolist()for k in ('left_ankle','right_ankle','left_foot','right_foot')},
                lowest_visual_sole_y=min(float(r['min_world'][1])for r in feet))
        before=snapshot();rig=base@actor.offset_transform_base.inverted()
        shift=mn.Matrix4.translation(mn.Vector3(0.,self.human_render_floor_delta,0.))
        old=rig.inverted()@shift@rig@offset
        # Passive prediction of the original setter/getter math; no extra
        # pose application, environment step or standing sample is performed.
        def getter_inverse(o):
            rot=o.rotation().transposed()
            return mn.Matrix4.from_(rot,-rot*o.translation)
        original_predicted_root=base@actor.offset_transform_base.inverted()@old
        original_predicted_base=original_predicted_root@getter_inverse(old)@actor.offset_transform_base
        corrected=self.native_matrix(translated_local_offset(np.asarray(rig),np.asarray(offset),
            [0.,self.human_render_floor_delta,0.]).tolist())
        intended_root=shift@base@actor.offset_transform_base.inverted()@offset
        actor.set_joint_transform(list(joints),corrected,base);actor.update()
        after=snapshot()
        error=float(np.max(np.abs(np.asarray(actor.base_transformation)-np.asarray(base))))
        root_error=float(np.max(np.abs(np.asarray(actor.sim_obj.transformation)-np.asarray(intended_root))))
        row=dict(tick=getattr(self,'tick',0),call_index=getattr(self,'_ground_binding_calls',0),
            native_seconds=float(self.sim.get_world_time()),before=before,after=after,
            authoritative_base=self.matrix_rows(base),input_offset=self.matrix_rows(offset),
            world_vertical_offset=self.human_render_floor_delta,input_joint_positions=[float(v)for v in joints],
            original_formula_corrected_offset=self.matrix_rows(old),
            corrected_offset=self.matrix_rows(corrected),
            original_formula_passive_predicted_base=self.matrix_rows(original_predicted_base),
            original_formula_passive_base_error=float(np.max(np.abs(np.asarray(original_predicted_base)-np.asarray(base)))),
            actual_base_error=error,actual_render_root_vs_same_world_shift_error=root_error,
            SDK_setter='KinematicHumanoid.set_joint_transform',offset_rotation_preserved=True,
            ground_reanchor_or_teleport=False,threshold_unchanged=1e-5,
            actual_feet_sole_are_measurements_not_a_new_gait_success_gate=True)
        with(self.out/'human_ground_binding.jsonl').open('a')as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        self._ground_binding_calls=row['call_index']+1
        if not np.isfinite(error)or error>1e-5:
            raise RuntimeError('Render-floor convention changed navmesh base')
        if not np.isfinite(root_error)or root_error>1e-5:
            raise RuntimeError('Local render offset differs from its unchanged world-vertical shift')
