"""Read current native rigid/articulated identities without stepping or rays.

Bounds are eight-corner scene-node visual AABBs, never collision geometry or
reachability proof. Missing/empty visual bounds are retained explicitly. This
module imports no native SDK, constructs no simulator and changes no state.
"""
import math


def _node_bounds(node, mn, np):
    box = node.cumulative_bb
    low, high = ([float(v) for v in row] for row in (box.min, box.max))
    if len(low) != 3 or len(high) != 3 or not all(math.isfinite(v) for v in low+high) or any(a > b for a, b in zip(low, high)):
        raise ValueError('Current node has no finite ordered visual bounds')
    value = node.absolute_transformation
    transform = value() if callable(value) else value
    points = np.asarray([transform.transform_point(mn.Vector3(x, y, z))
        for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=float)
    if points.shape != (8, 3) or not np.isfinite(points).all():
        raise ValueError('Current world-space node corners unavailable')
    return dict(min_world=points.min(0).tolist(), max_world=points.max(0).tolist(),
        raw_local_cumulative_min=low, raw_local_cumulative_max=high,
        visual_bounds_degenerate=any(a == b for a, b in zip(low, high)),
        world_transform_rows=np.asarray(transform, dtype=float).tolist(),
        bounds_scope='CURRENT_SCENE_NODE_CUMULATIVE_VISUAL_EIGHT_CORNERS_NOT_COLLIDER')


def _bounds_row(node, mn, np):
    try:
        return dict(_node_bounds(node, mn, np), bounds_available=True)
    except (ValueError, TypeError, AttributeError, RuntimeError) as error:
        return dict(bounds_available=False, bounds_error=repr(error))


def capture_native_scene_identity(sim, mn, np, *, actor_objects=None, requested_ids=(), tick=None):
    """Map actual native root/link IDs in this paused world, not another run.

    Habitat's ``link_object_ids`` maps globally addressable object IDs to local
    link indices. The indices are checked against this object's actual links;
    an inverted/unknown API shape fails rather than assigning a guessed name.
    """
    before = float(sim.get_world_time())
    if not math.isfinite(before):
        raise ValueError('Actual finite native clock required')
    actors = {int(obj.object_id): int(uid) for uid, obj in (actor_objects or {}).items()}
    rows, articulated = [], []
    rigid_manager = sim.get_rigid_object_manager()
    for handle in sorted(rigid_manager.get_object_handles()):
        obj = rigid_manager.get_object_by_handle(handle)
        rows.append(dict(kind='RIGID_ROOT', native_id=int(obj.object_id), actual_handle=str(handle),
            motion_type=str(obj.motion_type), **_bounds_row(obj.root_scene_node, mn, np)))
    manager = sim.get_articulated_object_manager()
    for handle in sorted(manager.get_object_handles()):
        obj = manager.get_object_by_handle(handle)
        root_id = int(obj.object_id)
        links = [int(v) for v in obj.get_link_ids()]
        raw = obj.link_object_ids
        if not isinstance(raw, dict):
            raise ValueError('Actual native object-ID to link-index dictionary required')
        mapping = {int(native_id): int(link) for native_id, link in raw.items()}
        if any(link not in links and link != -1 for link in mapping.values()):
            raise ValueError('Native link_object_ids orientation/indices do not match actual local links')
        body = dict(actual_handle=str(handle), root_native_id=root_id,
            actor_uid=actors.get(root_id), local_link_ids=links,
            raw_object_id_to_link_index={str(k): v for k, v in mapping.items()},
            motion_type=str(obj.motion_type))
        articulated.append(body)
        rows.append(dict(kind='ARTICULATED_ROOT', native_id=root_id, actual_handle=str(handle),
            actor_uid=actors.get(root_id), **_bounds_row(obj.root_scene_node, mn, np)))
        for native_id, index in sorted(mapping.items()):
            if native_id == root_id and index == -1:
                continue
            row = dict(kind='ARTICULATED_LINK', native_id=native_id, parent_root_native_id=root_id,
                actual_handle=str(handle), actor_uid=actors.get(root_id), local_link_index=index)
            try:
                row.update(actual_link_name=str(obj.get_link_name(index)), link_name_available=True)
            except (ValueError, TypeError, AttributeError, RuntimeError) as error:
                row.update(link_name_available=False, link_name_error=repr(error))
            try:
                row.update(_bounds_row(obj.get_link_scene_node(index), mn, np))
            except (ValueError, TypeError, AttributeError, RuntimeError) as error:
                row.update(bounds_available=False, bounds_error=repr(error))
            rows.append(row)
    after = float(sim.get_world_time())
    if after != before:
        raise RuntimeError('Native world advanced during read-only identity capture')
    requested = {str(int(value)): [row for row in rows if row['native_id'] == int(value)] for value in requested_ids}
    return dict(schema='current_native_scene_identity_v1', tick=tick,
        native_seconds=before, native_seconds_after=after,
        status='CURRENT_SCENE_IDENTITIES_CAPTURED', objects=rows, articulated_objects=articulated,
        requested_id_matches=requested, actor_roots={str(k): v for k, v in actors.items()},
        simulator_stepped=False, extra_ray_queries=0, poses_or_joints_changed=False,
        objects_spawned_or_removed=False, policy_input=False,
        scope='This current world only; no exact replay/identity proof for a different closed run',
        physical_collision_or_route_clearance_validated=False)
