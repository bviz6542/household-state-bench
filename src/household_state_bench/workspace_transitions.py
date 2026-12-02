"""Workspace-only bounded absolute pose paths and admission transactions.

CPU mathematics and supplied observations are not native evidence.  No SDK is
imported here.  Contact, foot planting, force and anatomical limits that the
installed actor does not expose remain UNVALIDATED.
"""
from copy import deepcopy
import math
import time

VERSION = 'workspace_root_heading_transition_v1'
LIMITS = dict(root_translation=.12, root_rotation=.15, joint_rotation=.20,
              EE=.08, foot=.12)
DT = .1
INTERVAL_UPPER = .20000001
DEADLINE = 180.
TOL = 1e-5


def rigid(value):
    import numpy as np
    a = np.asarray(value, dtype=float)
    if (a.shape != (4, 4) or not np.isfinite(a).all()
            or np.max(np.abs(a[3] - [0, 0, 0, 1])) > TOL
            or np.max(np.abs(a[:3, :3].T @ a[:3, :3] - np.eye(3))) > TOL
            or abs(np.linalg.det(a[:3, :3]) - 1.) > TOL):
        raise ValueError('Finite proper rigid matrix required; no normalization')
    return a.copy()


def unit_quaternion(raw):
    import numpy as np
    q = np.asarray(raw, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(float(np.linalg.norm(q)) - 1) > TOL:
        raise ValueError('Measured normalized xyzw quaternion required')
    return q


def qangle(a, b):
    import numpy as np
    return 2 * math.acos(min(1., abs(float(np.dot(unit_quaternion(a), unit_quaternion(b))))))


def slerp(a, b, alpha):
    import numpy as np
    a, b = unit_quaternion(a), unit_quaternion(b)
    dot = float(np.dot(a, b))
    if dot < 0: b, dot = -b, -dot
    dot = min(1., max(-1., dot))
    if dot > .9995:
        q = a + float(alpha) * (b - a)
        return q / np.linalg.norm(q)
    theta = math.acos(dot)
    return (math.sin((1-alpha)*theta)*a + math.sin(alpha*theta)*b) / math.sin(theta)


def rotation_quaternion(matrix):
    """Actual absolute matrix -> xyzw; not a replay of an endpoint yaw delta."""
    import numpy as np
    m = rigid(matrix)[:3, :3]
    trace = float(np.trace(m))
    if trace > 0:
        s = math.sqrt(trace + 1.) * 2
        q = [(m[2, 1]-m[1, 2])/s, (m[0, 2]-m[2, 0])/s,
             (m[1, 0]-m[0, 1])/s, s/4]
    else:
        i = int(np.argmax(np.diag(m))); j, k = (i+1) % 3, (i+2) % 3
        s = math.sqrt(1 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = [0., 0., 0., 0.]; q[i] = s/4
        q[j], q[k], q[3] = (m[j, i]+m[i, j])/s, (m[k, i]+m[i, k])/s, (m[k, j]-m[j, k])/s
    return unit_quaternion(q)


def rotation_matrix(q):
    import numpy as np
    x, y, z, w = unit_quaternion(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def joint_distance(a, b, groups):
    import numpy as np
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Finite same-size native joints required')
    covered = set(); distances = []
    for row in groups:
        start, count = row['offset'], row['count']
        if type(start) is not int or type(count) is not int or start < 0 or count < 0 or start+count > len(a):
            raise ValueError('Invalid native joint mapping')
        indices = set(range(start, start+count))
        if covered & indices: raise ValueError('Overlapping native joint mapping')
        covered |= indices
        if count == 4:
            distances.append(qangle(a[start:start+4], b[start:start+4]))
        elif count == 1:
            low, high = row.get('limits', (None, None))
            if (type(low) not in (int, float) or type(high) not in (int, float)
                    or not math.isfinite(low) or not math.isfinite(high) or low > high
                    or not low <= a[start] <= high or not low <= b[start] <= high):
                raise ValueError('Changed scalar joints require meaningful native limits')
            distances.append(abs(float(a[start]-b[start])))
        elif count and not np.array_equal(a[start:start+count], b[start:start+count]):
            raise ValueError('Changed unsupported native joint type')
    if covered != set(range(len(a))): raise ValueError('Incomplete actual native joint mapping')
    return max(distances, default=0.)


def interpolate_joints(a, b, groups, alpha):
    import numpy as np
    joint_distance(a, b, groups)
    result = np.asarray(a, dtype=float).copy()
    for row in groups:
        i, n = row['offset'], row['count']
        if n == 4: result[i:i+4] = slerp(a[i:i+4], b[i:i+4], alpha)
        elif n == 1: result[i] = (1-alpha)*a[i] + alpha*b[i]
    return result.tolist()


def deltas(a, b, groups):
    import numpy as np
    first, last = rigid(a['F']), rigid(b['F'])
    result = dict(root_translation=float(np.linalg.norm(first[:3, 3]-last[:3, 3])),
                  root_rotation=qangle(rotation_quaternion(first), rotation_quaternion(last)),
                  joint_rotation=joint_distance(a['q'], b['q'], groups))
    for field, key in (('hands', 'EE'), ('feet', 'foot')):
        if set(a[field]) != set(b[field]) or len(a[field]) < 2: raise ValueError('Stable two-sided native FK mapping required')
        result[key] = max(float(np.linalg.norm(np.asarray(a[field][i])-np.asarray(b[field][i]))) for i in a[field])
        if not math.isfinite(result[key]): raise ValueError('Nonfinite native FK')
    return result


def check_interval(a, b, groups):
    values = deltas(a, b, groups)
    if any(values[k] > LIMITS[k] + TOL for k in LIMITS):
        raise RuntimeError('Fixed transition interval exceeded: ' + repr(values))
    return values


def absolute_path(start, goal, groups):
    """Compute N once; N-1 moving intervals and one real endpoint barrier.

    The returned N+1 states include alpha0.  No adaptive subdivision, extra
    endpoint solver, N growth or alternative path is offered.
    """
    import numpy as np
    values = deltas(start, goal, groups)
    L = max([1] + [math.ceil(values[k]/LIMITS[k]) for k in LIMITS])
    N = max(8, L+1)
    if N > 80: raise RuntimeError('One fixed path exceeds 80 intervals')
    first, last = rigid(start['F']), rigid(goal['F'])
    B, C = rigid(goal['B']), rigid(goal['C'])
    if (np.max(np.abs(rigid(start['C'])-C)) > TOL
            or np.max(np.abs(rigid(start['B'])[:3, 3]-B[:3, 3])) > TOL):
        raise RuntimeError('Fixed base anchor/C changed; no hidden frame translation')
    qa, qb = rotation_quaternion(first), rotation_quaternion(last)
    states = []
    for index in range(N+1):
        alpha = min(index/(N-1), 1.)
        F = np.eye(4); F[:3, :3] = rotation_matrix(slerp(qa, qb, alpha))
        F[:3, 3] = (1-alpha)*first[:3, 3] + alpha*last[:3, 3]
        O = C @ np.linalg.inv(B) @ F
        if np.max(np.abs(B @ np.linalg.inv(C) @ O-F)) > TOL: raise RuntimeError('Paired frame rebase did not preserve F')
        states.append(dict(index=index, alpha=alpha, barrier=index == N,
                           F=F.tolist(), B=B.tolist(), C=C.tolist(), O=rigid(O).tolist(),
                           q=interpolate_joints(start['q'], goal['q'], groups, alpha)))
    return dict(N=N, L=L, planned_states=len(states), endpoint_deltas=values, states=states,
                foot_contact='UNVALIDATED', force='UNVALIDATED', whole_pose='UNVALIDATED')


class PlanningClock:
    def __init__(self, emit, monotonic=time.monotonic):
        self.now, self.emit = monotonic, emit
        self.started = self.now(); self.restore_started = None
        self.timed_out = False

    def check(self, stage, restoration=False):
        now = self.now()
        if restoration:
            if self.restore_started is None: self.restore_started = now
            elapsed, limit = now-self.restore_started, 10.
        else: elapsed, limit = now-self.started, 60.
        self.emit(dict(stage=stage, wall_elapsed_seconds=elapsed, limit_seconds=limit,
                       restoration=restoration, timeout=elapsed > limit))
        if elapsed > limit:
            self.timed_out = True
            raise TimeoutError('Restoration grace exceeded' if restoration else 'Planning wall deadline exceeded')


def require_remaining(now, start, *, intervals=0, work_seconds=0., reserve_exit=False, deadline=DEADLINE):
    values = (now, start, work_seconds, deadline)
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in values) or work_seconds < 0:
        raise ValueError('Measured finite native clock and work duration required')
    if deadline <= 0: raise ValueError('Positive declared native deadline required')
    if type(intervals) is not int or not 0 <= intervals <= 80: raise ValueError('Bounded path interval count required')
    needed = INTERVAL_UPPER*(intervals + (80 if reserve_exit else 0)) + work_seconds
    if reserve_exit: needed += INTERVAL_UPPER
    remaining = deadline-(now-start)
    if now < start or remaining + 1e-9 < needed: raise TimeoutError('Native deadline reserve unavailable; no ACK or snap-to-finish')
    return dict(remaining_seconds=remaining, required_seconds=needed)


class InteractionLeases:
    """Single synchronous native-loop owner; public grammar is unchanged."""
    def __init__(self):
        self.items, self.pending, self.events = {}, [], []

    def check_transport(self, uid, item, native_id, jobs):
        if item in self.items: raise RuntimeError('BUSY: current human interaction lease')
        if any(j.get('key') == item and owner != uid for owner, j in jobs.items()):
            raise RuntimeError('BUSY: same-item live job (including retract)')
        if any(p['item'] == item for p in self.pending): raise RuntimeError('BUSY: admitted pending command')

    def admit_work(self, kind, item, native_id, obs, flow, jobs, job_factory, fixed_arm):
        flow.validate(obs)
        if (1 in jobs or self.items or self.pending or flow.work or fixed_arm is not None
                or item in flow.claims or obs['held_by'][item] is not None
                or any(j.get('key') == item for j in jobs.values())
                or not flow.work_enabled(kind, obs, require_reach=False)):
            self.events.append(dict(event='BUSY_WORK_ADMISSION', item=item, native_id=native_id))
            return False
        if obs['native_ids'][item] != native_id: raise RuntimeError('Native ID changed before lease admission')
        # No native operation, policy callback, render or stepping between checks
        # and installing both ownership records. Failure rolls back admission only.
        job = job_factory()
        lease = dict(owner='human', item=item, native_id=native_id, phase='APPROACH', work_kind=kind)
        self.items[item] = lease
        jobs[1] = job
        self.events.append(dict(event='WORK_ADMITTED', **lease))
        return True

    def check_work(self, job, obs, flow):
        item = job['key']; lease = self.items.get(item)
        if (lease is None or lease['native_id'] != obs['native_ids'][item]
                or item in flow.claims or obs['held_by'][item] is not None):
            raise RuntimeError('Impossible work/transport ownership overlap; no cancellation')

    def release(self, item, jobs, verified_resume):
        if verified_resume is not True or 1 not in jobs or jobs[1].get('key') != item:
            raise RuntimeError('Verified real resume barrier required before release')
        del self.items[item]; del jobs[1]
        self.events.append(dict(event='LEASE_RELEASED_AFTER_RESUME', item=item))

    def human_busy(self, jobs, flow, transition=None):
        return bool(1 in jobs or self.items or self.pending or flow.work or transition)

    def runtime_terminal(self, obs, flow, jobs, transition, pose, motion):
        return bool(flow.complete(obs) and obs['both_hands_free'] and not jobs
                    and not self.pending and not self.items and not flow.work
                    and transition is None and pose is None and motion is None)
