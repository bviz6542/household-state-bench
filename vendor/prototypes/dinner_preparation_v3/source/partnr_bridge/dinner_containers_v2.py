"""Native container joints/receptacles for the NEW scripted dinner reference.

Importable without Habitat, NumPy or a renderer. Native imports are lazy. This
helper never steps the simulator or moves food/agents/pots itself. The caller
must register any moving-drawer contents and keep the original pot at the stove.
"""
from __future__ import annotations

import math


def _sim(env):
    return getattr(env, 'sim', env)


def _handle(furniture):
    if isinstance(furniture, str):
        return furniture
    if isinstance(furniture, dict):
        value = furniture.get('handle', furniture.get('sim_handle'))
    else:
        value = getattr(furniture, 'sim_handle', None) or getattr(furniture, 'handle', None)
    if not isinstance(value, str) or not value:
        raise ValueError('Require the exact native furniture handle')
    return value


def _ao(env, furniture):
    if hasattr(furniture, 'joint_positions'):
        return furniture
    result = _sim(env).get_articulated_object_manager().get_object_by_handle(_handle(furniture))
    if result is None:
        raise ValueError('Furniture is not a native articulated object: '+_handle(furniture))
    return result


def _name(rec):
    return str(getattr(rec, 'unique_name', getattr(rec, 'name', '')))


def _values(value):
    if value is None:
        return []
    if hasattr(value, 'values'):
        return list(value.values())
    if hasattr(value, 'keys'):
        return [value[key] for key in value.keys()]
    return list(value)


def all_native_receptacles(env, unfiltered=False):
    """Return actual parsed receptacles; unfiltered parsing is cached once."""
    if unfiltered:
        cached = getattr(env, '_dinner_v2_unfiltered_receptacles', None)
        if cached is None:
            from habitat_llm.utils.sim import find_receptacles
            cached = list(find_receptacles(_sim(env), filter_receptacles=False))
            setattr(env, '_dinner_v2_unfiltered_receptacles', cached)
        return list(cached)
    result = {}
    for source in (getattr(getattr(env, 'perception', None), 'receptacles', None),
                   getattr(_sim(env), 'receptacles', None)):
        for rec in _values(source):
            result[_name(rec)] = rec
    return list(result.values())


def receptacle_point(env, rec):
    """Current world point: recompute after joint movement, never cache a drawer pose."""
    try:
        point = rec.get_global_transform(_sim(env)).transform_point(rec.bounds.center())
    except AttributeError:
        point = rec.sample_uniform_global(_sim(env), .1)
    result = [float(x) for x in point]
    if len(result) != 3 or not all(math.isfinite(x) for x in result):
        raise ValueError('Native receptacle produced a nonfinite world point')
    return result


def find_native_receptacle(env, furn, relation='within', preferkeyword=None):
    """Return (actual rec, current [x,y,z]); within never falls back to a top."""
    if relation not in ('within', 'on'):
        raise ValueError('Relation must be within or on')
    handle = _handle(furn)
    mapping = getattr(getattr(env, 'perception', None), 'fur_obj_handle_to_recs', {})
    candidates = list(mapping.get(handle, {}).get(relation, []))
    if not candidates and relation == 'on':
        candidates = [r for r in all_native_receptacles(env)
                      if getattr(r, 'parent_object_handle', None) == handle
                      and not any(word in _name(r).lower() for word in ('inside', 'insid_', 'drawer'))]
    if not candidates:
        raise ValueError('No native '+relation+' receptacle for '+handle+'; do not substitute furniture top')
    if preferkeyword:
        preferred = [r for r in candidates if str(preferkeyword).lower() in _name(r).lower()]
        if preferred:
            candidates = preferred
    rec = sorted(candidates, key=_name)[0]
    return rec, receptacle_point(env, rec)


def _link_id(ao, value):
    if value is None:
        return None
    if isinstance(value, str):
        for link in ao.get_link_ids():
            if ao.get_link_name(link) == value:
                return int(link)
        raise ValueError('Receptacle refers to an unknown native link: '+value)
    return int(value)


def receptacle_support_id(env, rec):
    """Native support ID, including articulated link IDs for moving drawers."""
    ao = _ao(env, rec.parent_object_handle)
    link = _link_id(ao, getattr(rec, 'parent_link', None))
    if link is None or link < 0:
        return int(ao.object_id)
    return int(ao.link_ids_to_object_ids[link])


class ContainerMotion:
    """Animate real scalar hinge/drawer qpositions, restoring exact initial closed q.

    Construct before any setup code opens this container. Default controls all
    scalar revolute/prismatic links, since fridge shelves may be parented to the
    fixed body rather than to the door occluding them. No source food is moved.
    """
    def __init__(self, env, furn, receptacle=None, duration=.7, links=None,
                 hinge_radians=1.5, drawer_metres=.22, closed_tolerance=.03):
        self.env, self.sim, self.ao = env, _sim(env), _ao(env, furn)
        self.receptacle = receptacle
        self.receptacle_link_id = _link_id(self.ao, getattr(receptacle, 'parent_link', None)) if receptacle else None
        self.duration = float(duration)
        if not all(math.isfinite(float(v)) and float(v) > 0
                   for v in (duration,hinge_radians,drawer_metres)):
            raise ValueError('Animation duration/opening distances must be positive')
        self.initial_positions = [float(x) for x in self.ao.joint_positions]
        self.closed_positions = self.initial_positions[:]
        self.open_positions = self.initial_positions[:]
        lower, upper = self.ao.joint_position_limits
        allowed = None if links is None else {_link_id(self.ao, link) for link in links}
        self.joints = []
        for raw_link in self.ao.get_link_ids():
            link = int(raw_link)
            if allowed is not None and link not in allowed:
                continue
            kind_value = self.ao.get_link_joint_type(link)
            kind = str(getattr(kind_value, 'name', kind_value)).lower()
            if 'revolute' not in kind and 'prismatic' not in kind:
                continue
            if int(self.ao.get_link_num_joint_pos(link)) != 1:
                continue
            index = int(self.ao.get_link_joint_pos_offset(link))
            lo, hi = float(lower[index]), float(upper[index])
            if not all(math.isfinite(v) for v in (lo, hi)) or hi <= lo:
                continue
            q = self.initial_positions[index]; closed_limit = min(max(0., lo), hi)
            if not math.isfinite(q) or abs(q-closed_limit) > closed_tolerance:
                raise ValueError('Container was not initially closed at '+self.ao.get_link_name(link))
            endpoint = max((lo, hi), key=lambda value: abs(value-q))
            cap = hinge_radians if 'revolute' in kind else drawer_metres
            opened = q+math.copysign(min(abs(endpoint-q), cap), endpoint-q)
            self.open_positions[index] = min(max(opened, lo), hi)
            self.joints.append({'link_id': link, 'link_name': self.ao.get_link_name(link),
                'joint_type': kind, 'q_index': index, 'lower': lo, 'upper': hi,
                'initial_closed': q, 'opened': self.open_positions[index]})
        if not self.joints:
            raise ValueError('No bounded scalar revolute/prismatic joints; this is not an openable container')
        self.active = False; self.elapsed = 0.; self.target_open = False
        self._start = self.initial_positions[:]; self._target = self.closed_positions[:]

    def _write(self, values):
        current = [float(x) for x in self.ao.joint_positions]
        for joint in self.joints:
            i = joint['q_index']; current[i] = min(max(float(values[i]), joint['lower']), joint['upper'])
        self.ao.joint_positions = current
        manager = getattr(self.sim, 'kinematic_relationship_manager', None)
        if manager is not None:
            manager.apply_relations()

    def set_fraction(self, fraction):
        fraction = float(fraction)
        if not 0 <= fraction <= 1:
            raise ValueError('Open fraction must be between0 and1')
        self._write([a+(b-a)*fraction for a,b in zip(self.closed_positions,self.open_positions)])
        self.active = False

    def begin(self, opened):
        self.target_open = bool(opened)
        self._start = [float(x) for x in self.ao.joint_positions]
        self._target = (self.open_positions if opened else self.closed_positions)[:]
        self.elapsed = 0.; self.active = True
        return self

    def advance(self, dt):
        if not self.active:
            return True
        dt = float(dt)
        if not math.isfinite(dt) or dt < 0:
            raise ValueError('dt must be finite and nonnegative')
        self.elapsed = min(self.duration, self.elapsed+dt)
        fraction = self.elapsed/self.duration; eased = fraction*fraction*(3-2*fraction)
        self._write([a+(b-a)*eased for a,b in zip(self._start,self._target)])
        if self.elapsed >= self.duration:
            self.finish()
        return not self.active

    def finish(self):
        self._write(self._target); self.elapsed = self.duration; self.active = False
        return self.audit()

    def is_closed(self, tolerance=.02):
        actual = self.ao.joint_positions
        return all(abs(float(actual[j['q_index']])-j['initial_closed']) <= tolerance for j in self.joints)

    def audit(self):
        actual = [float(x) for x in self.ao.joint_positions]
        return {'native_handle': self.ao.handle, 'native_object_id': int(self.ao.object_id),
            'initial_positions': self.initial_positions[:], 'actual_positions': actual,
            'closed_positions': self.closed_positions[:], 'open_positions': self.open_positions[:],
            'controlled_joints': self.joints, 'receptacle_link_id': self.receptacle_link_id,
            'animation_seconds': self.duration, 'active': self.active, 'is_closed': self.is_closed(),
            'food_content_relationships_created_here': False}


def _user_attribute_summary(ao):
    result = {}; attrs = getattr(ao, 'user_attributes', None)
    if attrs is None:
        return result
    for key in ('main_category', 'category', 'default_link'):
        try:
            value = attrs.get(key)
            if value is not None:
                result[key] = str(value)
        except (AttributeError, KeyError, RuntimeError, ValueError, TypeError):
            pass
    try:
        result['subconfig_keys'] = list(attrs.get_subconfig_keys())
    except AttributeError:
        pass
    return result


def _support_point(sim, ao, rec):
    point = receptacle_point(sim, rec)
    if not hasattr(sim, 'cast_ray'):
        return point, {'support_raycast_verified': False, 'point_source': 'native_receptacle'}
    import habitat_sim
    import magnum as mn
    candidates = [point]
    try:
        for x,z in ((.25,.25),(.75,.25),(.25,.75),(.75,.75)):
            local = rec.bounds.center()
            local[0] = rec.bounds.min[0]+x*(rec.bounds.max[0]-rec.bounds.min[0])
            local[2] = rec.bounds.min[2]+z*(rec.bounds.max[2]-rec.bounds.min[2])
            candidates.append([float(v) for v in rec.get_global_transform(sim).transform_point(local)])
    except AttributeError:
        pass
    support_ids = {int(ao.object_id)} | {int(v) for v in ao.link_ids_to_object_ids.values()}
    for candidate in candidates:
        ray = habitat_sim.geo.Ray(mn.Vector3(candidate[0],candidate[1]+.35,candidate[2]), mn.Vector3(0,-1,0))
        for hit in sim.cast_ray(ray).hits:
            if int(hit.object_id) not in support_ids:
                continue
            actual = [float(v) for v in hit.point]
            if abs(actual[1]-candidate[1]) <= .2:
                return actual, {'support_raycast_verified': True, 'support_object_id': int(hit.object_id),
                                'point_source': 'native_stove_surface_ray_hit'}
    raise ValueError('No stove support hit near a native top receptacle; never substitute a floor height')


def get_stove_station(env, handle_prefix='c44931ce', preferkeyword='top'):
    """Bind the actual gas-range AO, even when its main_category is empty.

    Returns dict(handle, native_object_id, point, receptacle, audit). point is a
    world support point, not the pot centre. Keep the original pot there and
    carry separate served bowls; this helper never creates a counter stand-in.
    """
    sim = _sim(env)
    matches = list(sim.get_articulated_object_manager().get_objects_by_handle_substring(handle_prefix).values())
    if len(matches) != 1:
        raise ValueError('Expected exactly one actual stove AO for prefix '+handle_prefix)
    ao = matches[0]
    recs = [r for r in all_native_receptacles(env, unfiltered=True)
            if getattr(r, 'parent_object_handle', None) == ao.handle
            and not any(w in _name(r).lower() for w in ('inside','insid_','drawer'))]
    if not recs:
        raise ValueError('Actual stove AO has no native upper support receptacle')
    preferred = [r for r in recs if preferkeyword and preferkeyword.lower() in _name(r).lower()]
    recs = preferred or recs
    recs.sort(key=lambda r: receptacle_point(env,r)[1], reverse=True)
    errors = []
    for rec in recs:
        try:
            point, support = _support_point(sim, ao, rec)
            audit = {'selection': 'exact native gas-range AO and its parsed receptacle; no semantic/floor fallback',
                'receptacle': _name(rec), 'parent_link': getattr(rec,'parent_link',None),
                'native_receptacle_point': receptacle_point(env,rec), 'support_point': point,
                'user_attributes': _user_attribute_summary(ao), **support}
            return {'handle': ao.handle, 'native_object_id': int(ao.object_id),
                    'point': point, 'receptacle': rec, 'audit': audit}
        except ValueError as error:
            errors.append(str(error))
    raise ValueError('No usable native stove support: '+'; '.join(errors))
