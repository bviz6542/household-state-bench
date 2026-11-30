"""Pure conservative XZ clearance for added static context furniture.

This helper neither finds a navmesh path nor measures native collisions. A
centre path is tested against each world AABB expanded by ``radius`` in X and
Z. This rectangular expansion conservatively covers a circular body footprint;
it can reject paths near corners that a precise rounded footprint could clear.
Touching an expanded boundary is blocked. Height is intentionally ignored.
"""
import math


def _number(value, name):
    if isinstance(value, bool):
        raise ValueError(name + ' must be a finite number')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(name + ' must be a finite number') from error
    if not math.isfinite(result):
        raise ValueError(name + ' must be a finite number')
    return result


def _coordinates(value, name):
    try:
        values = tuple(value)
    except TypeError as error:
        raise ValueError(name + ' must be a two- or three-coordinate point') from error
    if len(values) not in (2, 3):
        raise ValueError(name + ' must be a two- or three-coordinate point')
    return tuple(_number(v, name) for v in values)


def _xz(point):
    return (point[0], point[2]) if len(point) == 3 else point


def _rectangles(boxes, radius):
    radius = _number(radius, 'radius')
    if radius < 0:
        raise ValueError('radius must be nonnegative')
    result = []
    for box in boxes:
        if not isinstance(box, dict) or 'min_world' not in box or 'max_world' not in box:
            raise ValueError('Each obstacle needs min_world and max_world')
        low = _coordinates(box['min_world'], 'min_world')
        high = _coordinates(box['max_world'], 'max_world')
        if len(low) != len(high) or any(a > b for a, b in zip(low, high)):
            raise ValueError('World AABB bounds must be ordered and have matching dimensions')
        a, b = _xz(low), _xz(high)
        result.append((a[0] - radius, a[1] - radius, b[0] + radius, b[1] + radius))
    return result


def _inside(point, rectangle):
    return rectangle[0] <= point[0] <= rectangle[2] and rectangle[1] <= point[1] <= rectangle[3]


def _segment_hits(start, end, rectangle):
    """Inclusive finite-segment/slab intersection, including degenerate paths."""
    enter, leave = 0., 1.
    for axis, lower, upper in ((0, rectangle[0], rectangle[2]), (1, rectangle[1], rectangle[3])):
        delta = end[axis] - start[axis]
        if abs(delta) <= 1e-12:
            if start[axis] < lower or start[axis] > upper:
                return False
            continue
        near, far = (lower - start[axis]) / delta, (upper - start[axis]) / delta
        if near > far:
            near, far = far, near
        enter, leave = max(enter, near), min(leave, far)
        if enter > leave:
            return False
    return True


def path_clear(points, boxes, radius=.25):
    """Whether every segment avoids all radius-expanded obstacle footprints.

    Points may be ``(x,z)`` or native ``(x,y,z)``. Boxes are dictionaries with
    finite ordered ``min_world``/``max_world`` coordinates; other metadata is
    ignored. An empty path returns False; a single point is checked for occupancy.
    Invalid geometry raises ValueError. Inputs are never modified.
    """
    path = [_xz(_coordinates(point, 'path point')) for point in points]
    rectangles = _rectangles(boxes, radius)
    if not path:
        return False
    if any(_inside(path[0], rectangle) for rectangle in rectangles):
        return False
    return not any(_segment_hits(start, end, rectangle)
                   for start, end in zip(path, path[1:]) for rectangle in rectangles)


def obstacle_waypoints(boxes, radius=.25, margin=.06):
    """Return candidate ``(x,z)`` corners outside expanded furniture bounds.

    Corners are offset by radius+margin; candidates inside/on another expanded
    obstacle are removed and duplicates collapsed. These are suggestions only:
    the caller must snap to the native floor/navmesh and check *all resulting
    path segments* again with path_clear. An empty list is not a valid route.
    """
    margin = _number(margin, 'margin')
    if margin <= 0:
        raise ValueError('margin must be positive so corners do not touch blocked boundaries')
    rectangles = _rectangles(boxes, radius)
    points, seen = [], set()
    for left, bottom, right, top in rectangles:
        for point in ((left-margin, bottom-margin), (left-margin, top+margin),
                      (right+margin, bottom-margin), (right+margin, top+margin)):
            key = tuple(round(value, 12) for value in point)
            if key not in seen and not any(_inside(point, rectangle) for rectangle in rectangles):
                seen.add(key)
                points.append(point)
    return points
