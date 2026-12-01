"""Pure time-parametrized rigid motion; no native, grasp or contact authority.

Matrices are row-major homogeneous transforms. The native caller owns frame
conversion, measured elapsed time, interval recording and release/ACK gates.
Only floating-point rotation roundoff is tolerated; scale, shear, reflections
and projective bottom rows are rejected rather than repaired.
"""
from __future__ import annotations

import math
from numbers import Real


_ROTATION_TOLERANCE = 1e-5


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(name + " must be a finite real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(name + " must be a finite real number")
    return value


def _vector(value, size, name):
    try:
        values = list(value)
    except TypeError as error:
        raise ValueError(name + " must be a sequence") from error
    if len(values) != size:
        raise ValueError(name + " has the wrong size")
    return [_finite_number(x, name) for x in values]


def smoothstep01(t):
    """Cubic easing with exact endpoints; finite time fractions clamp to [0, 1]."""
    t = _finite_number(t, "time fraction")
    if t <= 0:
        return 0.0
    if t >= 1:
        return 1.0
    return t*t*(3.0-2.0*t)


def _unit_quaternion(value, name):
    q = _vector(value, 4, name)
    norm = math.hypot(*q)
    if not math.isfinite(norm) or abs(norm-1.0) > _ROTATION_TOLERANCE:
        raise ValueError(name + " must be a unit xyzw quaternion")
    return q, [x/norm for x in q]


def slerp_xyzw(start, end, t):
    """Shortest-orientation SLERP of unit xyzw quaternions, clamped in time.

Original endpoint components are returned exactly at t<=0 and t>=1. For
antipodal endpoints their component signs can therefore differ at the final
endpoint, while the represented orientation remains continuous and constant.
This function is not eased; rigid-transform interpolation applies easing once.
"""
    original_a, a = _unit_quaternion(start, "start quaternion")
    original_b, b = _unit_quaternion(end, "end quaternion")
    t = _finite_number(t, "time fraction")
    if t <= 0:
        return original_a
    if t >= 1:
        return original_b
    dot = sum(x*y for x, y in zip(a, b))
    if dot < 0:
        b, dot = [-x for x in b], -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 1.0-1e-8:
        out = [(1.0-t)*x+t*y for x, y in zip(a, b)]
    else:
        angle = math.acos(dot)
        denominator = math.sin(angle)
        wa, wb = math.sin((1.0-t)*angle)/denominator, math.sin(t*angle)/denominator
        out = [wa*x+wb*y for x, y in zip(a, b)]
    norm = math.hypot(*out)
    return [x/norm for x in out]


def _rigid_matrix(value, name):
    try:
        rows = list(value)
    except TypeError as error:
        raise ValueError(name + " must be a 4x4 row-major transform") from error
    if len(rows) != 4:
        raise ValueError(name + " must be a 4x4 row-major transform")
    m = [_vector(row, 4, name) for row in rows]
    if m[3] != [0.0, 0.0, 0.0, 1.0]:
        raise ValueError(name + " must have an exact homogeneous bottom row")
    for i in range(3):
        for j in range(3):
            dot = sum(m[k][i]*m[k][j] for k in range(3))
            if abs(dot-float(i == j)) > _ROTATION_TOLERANCE:
                raise ValueError(name + " rotation contains scale or shear")
    determinant = (m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])
                   - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])
                   + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]))
    if abs(determinant-1.0) > _ROTATION_TOLERANCE:
        raise ValueError(name + " rotation must be proper, without reflection")
    return m


def _matrix_quaternion(m):
    trace = m[0][0]+m[1][1]+m[2][2]
    if trace > 0:
        s = math.sqrt(trace+1.0)*2.0
        q = [(m[2][1]-m[1][2])/s, (m[0][2]-m[2][0])/s,
             (m[1][0]-m[0][1])/s, s/4.0]
    elif m[0][0] >= m[1][1] and m[0][0] >= m[2][2]:
        s = math.sqrt(1.0+m[0][0]-m[1][1]-m[2][2])*2.0
        q = [s/4.0, (m[0][1]+m[1][0])/s, (m[0][2]+m[2][0])/s,
             (m[2][1]-m[1][2])/s]
    elif m[1][1] >= m[2][2]:
        s = math.sqrt(1.0+m[1][1]-m[0][0]-m[2][2])*2.0
        q = [(m[0][1]+m[1][0])/s, s/4.0, (m[1][2]+m[2][1])/s,
             (m[0][2]-m[2][0])/s]
    else:
        s = math.sqrt(1.0+m[2][2]-m[0][0]-m[1][1])*2.0
        q = [(m[0][2]+m[2][0])/s, (m[1][2]+m[2][1])/s, s/4.0,
             (m[1][0]-m[0][1])/s]
    norm = math.hypot(*q)
    return [x/norm for x in q]


def _quaternion_matrix(q):
    x, y, z, w = q
    return [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 0.0],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), 0.0],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y), 0.0],
            [0.0, 0.0, 0.0, 1.0]]


def interpolate_rigid_transform(start, end, elapsed, duration):
    """Ease translation and shortest rotation over one declared finite interval.

Elapsed time is clamped, never extrapolated. Duration must be positive. Both
endpoint transforms are validated even when elapsed lies outside the interval.
Return fresh row-major lists, preserving exact start/end values at endpoints.
"""
    a, b = _rigid_matrix(start, "start transform"), _rigid_matrix(end, "end transform")
    elapsed = _finite_number(elapsed, "elapsed time")
    duration = _finite_number(duration, "duration")
    if duration <= 0:
        raise ValueError("Duration must be positive")
    if elapsed <= 0:
        return a
    if elapsed >= duration:
        return b
    u = smoothstep01(elapsed/duration)
    q = slerp_xyzw(_matrix_quaternion(a), _matrix_quaternion(b), u)
    out = _quaternion_matrix(q)
    for i in range(3):
        out[i][3] = (1.0-u)*a[i][3]+u*b[i][3]
    return out
