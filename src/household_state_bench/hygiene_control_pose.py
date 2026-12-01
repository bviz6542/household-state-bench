"""Normalize newly authored controls, never measured native pose evidence."""
import math


def rigid_control(value):
    import numpy as np
    from .workspace_transitions import rigid, rotation_quaternion, rotation_matrix
    a=rigid(value)
    q=rotation_quaternion(a);q=q/np.linalg.norm(q)
    result=a.copy();result[:3,:3]=rotation_matrix(q)
    return result


def spherical_control(actor,values):
    import numpy as np
    result=list(values)
    for link in actor.sim_obj.get_link_ids():
        n=int(actor.sim_obj.get_link_num_joint_pos(link))
        if n!=4:continue
        i=int(actor.sim_obj.get_link_joint_pos_offset(link))
        q=np.asarray(result[i:i+4],dtype=float);norm=float(np.linalg.norm(q))
        if not math.isfinite(norm) or abs(norm-1)>1e-5:
            raise ValueError('Authored spherical quaternion outside unit control tolerance')
        result[i:i+4]=(q/norm).tolist()
    return result


def native_walk_controls(world,actor,walk):
    from .native_mesh_frames import native_rows
    a=rigid_control(native_rows(walk.obj_transform_offset))
    offset=world.mn.Matrix4([[a[r,c] for r in range(4)] for c in range(4)])
    return spherical_control(actor,walk.joint_pose),offset


def human_navigation_base(world,actor,ground,yaw):
    """Absolute authored heading/ground, in the pinned SDK's base convention.

    Do not feed inverse-offset readback into another base setter. That SDK
    read/modify/write sequence can accumulate scale and mix gait tilt into yaw.
    The current requested path point and heading remain the only controls.
    """
    if len(ground)!=3 or not all(math.isfinite(float(v)) for v in ground) or not math.isfinite(yaw):
        raise ValueError('Finite authored ground point and heading required')
    mn=world.mn
    root=mn.Matrix4.rotation_y(mn.Rad(yaw-float(actor.offset_rot)))
    base=root@actor.offset_transform_base
    base.translation=mn.Vector3(ground)-actor.params.base_offset
    return base
