"""Bounded world-Y facing with current mocap tilt retained; no simulation here."""
import math
from .workspace_gait_v8 import interpolate_rigid, control_joints
from .workspace_transitions import rigid, check_interval
from .workspace_transition_state import native_state


def logical_heading(state):
    import numpy as np
    angle = float(state['offset_rot'])
    forward = rigid(state['F'])[:3, :3] @ np.array([math.cos(angle), 0., -math.sin(angle)])
    if np.linalg.norm(forward[[0, 2]]) < .1:
        raise ValueError('Current human forward axis has no reliable ground projection')
    return math.atan2(-float(forward[2]), float(forward[0]))


def yaw_control(state, delta):
    import numpy as np
    if not math.isfinite(delta) or abs(delta) > .060000001:
        raise ValueError('One declared bounded world-Y turn required')
    B = interpolate_rigid(state['B'], state['B'], 0.)
    O = interpolate_rigid(state['O'], state['O'], 0.)
    R = np.array([[math.cos(delta), 0., math.sin(delta)], [0., 1., 0.],
                  [-math.sin(delta), 0., math.cos(delta)]])
    B[:3, :3] = R @ B[:3, :3]
    C = rigid(state['C'])
    F = B @ np.linalg.inv(C) @ O
    return dict(F=rigid(F).tolist(), B=B.tolist(), O=O.tolist(), C=C.tolist(),
                q=control_joints(state['q'], state['groups']))


def face_human(w, target):
    before = native_state(w)
    direction = w.np.asarray(target)-w.np.asarray(before['base_anchor'])
    desired = math.atan2(-float(direction[2]), float(direction[0]))
    error = (desired-logical_heading(before)+math.pi) % (2*math.pi)-math.pi
    if abs(error) <= .01:
        return True
    delta = max(-.06, min(.06, error))
    control = yaw_control(before, delta)
    after = w._apply_state(control)
    measured = check_interval(before, after, before['groups'])
    if max(abs(x-y) for x,y in zip(before['base_anchor'], after['base_anchor'])) > 1e-5:
        raise RuntimeError('Facing changed declared ground anchor')
    w.event('human_world_Y_facing', heading_error=error, commanded_yaw=delta,
            before=before, after=after, metrics=measured, preserves_mocap_tilt=True)
    # Never turn and start a reach/transition in the same native interval.
    return False
