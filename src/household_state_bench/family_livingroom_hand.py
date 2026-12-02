"""Pure R9 left-finger pose copies and joint-value audits; no native actuation.

The pinned URDF's four fingers and thumb2/3 have +X visual long axes;
thumb1 has +Z. The declared small rotations cup them toward local -Y.
That cupping side is authored and still requires native RGB inspection.
No mocap grip, physical contact, force or object-fit authority is claimed.
"""
import math
from numbers import Real


PROFILE = 'LEFT15_AUTHORED_SLIGHT_CURL_V1_NOT_PHYSICAL_GRIP'
URDF_SHA256 = 'beefa71417e13eadf0e93a9689581d7ffec37586d062bb8118fda6f840f8c536'
MAX_AUDIT_TOLERANCE = 1e-5
_SPEC = tuple(
    ('left_'+finger+str(segment), (0., 0., -1.), degrees)
    for finger in ('index', 'middle', 'pinky', 'ring')
    for segment, degrees in ((1, 15.), (2, 20.), (3, 10.))
) + (('left_thumb1', (1., 0., 0.), 10.),
     ('left_thumb2', (0., 0., -1.), 12.),
     ('left_thumb3', (0., 0., -1.), 8.))
LEFT_FINGER_NAMES = tuple(row[0] for row in _SPEC)


def _numbers(values, name):
    try:
        values = list(values)
    except TypeError as error:
        raise ValueError(name+' must be a finite numeric sequence') from error
    if any(isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(float(x)) for x in values):
        raise ValueError(name+' must be a finite numeric sequence')
    return [float(x) for x in values]


def _metadata(joint_groups, size):
    groups, occupied = {}, set()
    for raw in joint_groups:
        if not isinstance(raw, dict):
            raise ValueError('Actual named joint metadata required')
        name, start, count = raw.get('name'), raw.get('start'), raw.get('count')
        if (not isinstance(name, str) or not name or name in groups or type(start) is not int
                or type(count) is not int or count <= 0 or start < 0 or start+count > size):
            raise ValueError('Unique in-range actual joint metadata required')
        indices = set(range(start, start+count))
        if occupied & indices:
            raise ValueError('Overlapping native joint slices')
        occupied.update(indices)
        groups[name] = dict(raw)
    if any(name not in groups or groups[name]['count'] != 4 for name in LEFT_FINGER_NAMES):
        raise ValueError('Exactly the fifteen named left spherical xyzw joints are required')
    return groups


def _unit(q):
    if len(q) != 4 or abs(math.hypot(*q)-1.) > MAX_AUDIT_TOLERANCE:
        raise ValueError('Finite unit native xyzw quaternion required')
    return q


def _q_error(a, b):
    _unit(a)
    _unit(b)
    return min(math.dist(a, b), math.dist(a, [-x for x in b]))


def left_finger_spec():
    """Fresh provenance/spec rows; fixed mild angles, never an accumulated curl."""
    rows = []
    for name, axis, degrees in _SPEC:
        half = math.radians(degrees)/2.
        rows.append(dict(name=name, axis_local=list(axis), curl_degrees=degrees,
                         quaternion_xyzw=[x*math.sin(half) for x in axis]+[math.cos(half)]))
    return rows


def with_left_slight_curl(joints, joint_groups):
    """Return a new joint list overriding only the fifteen named finger slices.

    Full actual native metadata is preferred. Offsets are read by name, not
    assumed from link IDs20..34. All other numeric joint values are copied.
    The caller applies the returned pose and measures root/EE/object invariance.
    """
    out = _numbers(joints, 'joints')
    groups = _metadata(joint_groups, len(out))
    for row in left_finger_spec():
        start = groups[row['name']]['start']
        _unit(out[start:start+4])
        out[start:start+4] = row['quaternion_xyzw']
    return out


def audit_left_slight_curl(actual_joints, joint_groups, reference_joints, tolerance=1e-5):
    """Compare native finger readback and nonfinger joints to a caller reference.

    During an allowed arm motion, pass that interval's expected whole-joint
    reference. This function senses no root, FK, EE, object, contact or clock.
    Quaternion signs are equivalent. Tolerance cannot exceed the original1e-5.
    """
    if (isinstance(tolerance, bool) or not isinstance(tolerance, Real)
            or not math.isfinite(float(tolerance)) or not 0 < tolerance <= MAX_AUDIT_TOLERANCE):
        raise ValueError('Finite positive audit tolerance at most1e-5 required')
    actual, reference = _numbers(actual_joints, 'actual joints'), _numbers(reference_joints, 'reference joints')
    if len(actual) != len(reference):
        raise ValueError('Actual/reference joint lengths differ')
    groups = _metadata(joint_groups, len(actual))
    fingers, excluded = [], set()
    for spec in left_finger_spec():
        group = groups[spec['name']]
        start = group['start']
        q = _unit(actual[start:start+4])
        error = _q_error(q, spec['quaternion_xyzw'])
        # Choose equivalent sign using the fixed authored quaternion, not a
        # target-dependent axis flip. Signed projected curl stays interpretable.
        if sum(x*y for x, y in zip(q, spec['quaternion_xyzw'])) < 0:
            q = [-x for x in q]
        angle = math.degrees(2.*math.atan2(sum(q[i]*spec['axis_local'][i] for i in range(3)), q[3]))
        fingers.append(dict(spec, start=start, count=4, actual_quaternion_xyzw=actual[start:start+4],
                            actual_projected_curl_degrees=angle, quaternion_antipodal_error=error,
                            matches_authored_curl=error <= tolerance))
        excluded.update(range(start, start+4))
    other_errors, covered = [], set(excluded)
    for name, group in groups.items():
        if name in LEFT_FINGER_NAMES:
            continue
        start, count = group['start'], group['count']
        a, ref = actual[start:start+count], reference[start:start+count]
        other_errors.append(_q_error(a, ref) if count == 4 else max(abs(x-y) for x, y in zip(a, ref)))
        covered.update(range(start, start+count))
    other_errors.extend(abs(actual[i]-reference[i]) for i in range(len(actual)) if i not in covered)
    maximum = max(other_errors, default=0.)
    matched = all(row['matches_authored_curl'] for row in fingers)
    return dict(profile=PROFILE, urdf_sha256=URDF_SHA256, fingers=fingers,
                all_finger_curls_match=matched, nonfinger_unchanged=maximum <= tolerance,
                maximum_nonfinger_joint_error=maximum, tolerance=float(tolerance),
                accepted=matched and maximum <= tolerance, root_or_EE_measured=False,
                native_pose_applied_by_helper=False, physical_grasp_contact_validated=False,
                visual_grip_validated=False,
                semantics='Authored mild finger posture only; native RGB and external pose/EE/object audits remain required.')
