"""One declared evening-care layout, resolved by caller-owned native reads.

This module imports no simulator and never creates/moves an object or actor.
First resolve_fixture_poses(), then the native adapter instantiates each fixture
once and supplies its current identity. resolve_layout() subsequently uses one
declared support query per region, returning initial authoring requests. These
are not released-support, route, contact, FRAME_BOUND or task-success evidence.

Callback API:
  floor_height_callback(x, z, purpose) -> finite Y or {height_y_world_m: Y}
  surface_height_callback(parent_id, x, z, purpose, declared_surface_y_or_None) -> {
      parent_id, sampled_xz_m: [x,z], height_y_world_m,
      support_native_ids: [actual native ID, ...], ...optional raw provenance}
Furniture/fixture evidence records contain native_id, handle, translation_world_m.
Bed45 additionally needs mattress_support_world_m, mattress_usable_world_bounds
({min: xyz, max: xyz}), head_direction_world and human_entry_floor_xz_m. Missing
bed geometry never becomes a zero/default pose. The caller remains responsible
for proving that its callbacks read the current owned SDK objects.
"""
import copy
import math

ITEMS = ('toothbrush', 'toothpaste', 'rinse_cup', 'face_cleanser',
         'face_towel', 'moisturizer', 'shampoo', 'hairdryer', 'night_clothes_bundle')
STATIONS = ('basin', 'vanity', 'bedroom_change', 'bedroom_bed')
RESIDENT = ('toothbrush', 'toothpaste', 'rinse_cup', 'face_cleanser',
            'shampoo', 'moisturizer', 'hairdryer')


class LayoutContractError(ValueError):
    pass


def _require(value, message):
    if not value:
        raise LayoutContractError(message)


def _number(value):
    _require(type(value) in (int, float) and math.isfinite(value), 'Finite numeric coordinate required')
    return float(value)


def _vector(value, n=3):
    _require(isinstance(value, (list, tuple)) and len(value) == n, 'Explicit coordinate vector required')
    return [_number(x) for x in value]


def _quaternion(value):
    q = _vector(value, 4)
    _require(abs(sum(x*x for x in q)-1.) < 1e-6, 'Explicit unit source quaternion required')
    return q


def validate_layout_contract(layout, objects):
    _require(layout.get('scenario_id') == objects.get('scenario_id') == 'after_work_hygiene_v2', 'Wrong versioned scenario')
    _require(layout.get('native_validated') is False and objects.get('native_validated') is False,
             'Authoring candidate must not impersonate native validation')
    rows = objects.get('object_locations', [])
    ids = [r['item_id'] for r in rows]
    _require(len(ids) == len(set(ids)) == 9 and set(ids) == set(ITEMS), 'Exact nine unique logical items required')
    _require(set(layout['stations']) == set(STATIONS), 'Exact four functional stations required')
    _require(all(layout['stations'][s]['room'] == 'bedroom_1' for s in STATIONS[1:]),
             'Vanity/change/bed remain in the same existing bedroom')
    for r in rows:
        if r['item_id'] in RESIDENT:
            _require(r['initial']['region'] == r['use']['region'] == r['final']['region'],
                     'Resident tools are used in place; no compulsory adjacent staging')
            _require(r['default_preparatory_transport'] is False, 'Resident supply must not be manufactured')
        for key in ('initial', 'use'):
            _require(r[key]['region'] in layout['regions'], 'Unknown placement region')
        if r['final']['kind'] != 'semantic_worn':
            _require(r['final']['region'] in layout['regions'], 'Unknown final region')
    clothes = next(r for r in rows if r['item_id'] == 'night_clothes_bundle')
    _require(clothes['final'] == dict(kind='semantic_worn', region='human_worn_semantic', physical_support=None),
             'Worn clothes are an explicit semantic representation, not an invented support')
    c = layout['regions']['used_towel_receiver']['required_containment']
    _require(c['exact_inner_bottom_support_ray'] and c['full_object_bounds_inside_walls'] and
             c['full_object_bounds_below_rim'] and c['rim_release_is_not_inside_success'],
             'Hamper rim/bounds alone cannot complete inside placement')
    return dict(stage='CPU_AUTHORING_CONTRACT_CHECKED', native_validated=False, item_count=9)


def _identity(records, key):
    _require(key in records, 'Missing current native identity: '+key)
    r = records[key]
    _require(type(r.get('native_id')) is int and r['native_id'] >= 0 and isinstance(r.get('handle'), str)
             and bool(r['handle']), 'Native object ID and handle required: '+key)
    _vector(r['translation_world_m'])
    return r


def _surface(callback, records, parent, x, z, purpose, queries, expected_y=None, plane_tolerance=.02):
    identity = _identity(records, parent)
    r = callback(parent, x, z, purpose, expected_y)
    _require(isinstance(r, dict) and r.get('parent_id') == parent, 'Exact support-query parent required')
    sample = _vector(r.get('sampled_xz_m'), 2)
    _require(abs(sample[0]-x) < 1e-6 and abs(sample[1]-z) < 1e-6, 'Support query moved from declared point')
    ids = r.get('support_native_ids')
    _require(isinstance(ids, list) and all(type(i) is int for i in ids) and identity['native_id'] in ids,
             'Support ray must hit the named current parent')
    y = _number(r.get('height_y_world_m'))
    if expected_y is not None:
        _require(abs(y-_number(expected_y)) <= plane_tolerance,
                 'Support ray hit another declared level, not the requested shelf/plane')
    queries.append(dict(purpose=purpose, kind='CALLER_CURRENT_SUPPORT_QUERY',
                        declared_surface_y_world_m=expected_y, raw=copy.deepcopy(r)))
    return y, copy.deepcopy(r)


def _floor(callback, x, z, purpose, queries, cache):
    key = (x, z)
    if key not in cache:
        r = callback(x, z, purpose)
        y = _number(r['height_y_world_m'] if isinstance(r, dict) else r)
        cache[key] = y
        queries.append(dict(purpose=purpose, kind='CALLER_FLOOR_HEIGHT_QUERY', sampled_xz_m=[x, z],
                            height_y_world_m=y, raw=copy.deepcopy(r)))
    return cache[key]


def resolve_fixture_poses(layout, furniture_evidence, floor_height_callback, surface_height_callback):
    """Return each fixed fixture's source-visual-bottom pose; instantiate nothing."""
    poses, queries, cache = {}, [], {}
    for key, row in layout['fixture_declarations'].items():
        q = _quaternion(row['source_rotation_xyzw'])
        kind = row['kind']
        if kind == 'floor':
            point = _vector(row['authored_source_bottom_center_world_m'])
            point[1] = _floor(floor_height_callback, point[0], point[2], 'fixture:'+key, queries, cache) + _number(row['floor_clearance_m'])
            height_basis = 'CALLER_CURRENT_FLOOR_PLUS_DECLARED_GAP'
        elif kind == 'surface_on_existing':
            parent = row['parent_id']; origin = _vector(_identity(furniture_evidence, parent)['translation_world_m'])
            offset = _vector(row['visual_bottom_center_offset_world_m'])
            probe = _vector(row.get('support_query_offset_world_m', offset))
            y, _ = _surface(surface_height_callback, furniture_evidence, parent,
                            origin[0]+probe[0], origin[2]+probe[2], 'fixture:'+key, queries)
            point = [origin[0]+offset[0], y+offset[1], origin[2]+offset[2]]
            height_basis = 'CALLER_NAMED_PARENT_SUPPORT_PLUS_DECLARED_GAP'
        elif kind == 'surface_on_new_fixture':
            parent = row['parent_id']
            _require(parent in poses, 'Declare supporting fixture before child: '+key)
            base = poses[parent]['visual_bottom_center_world_m']; offset = _vector(row['visual_bottom_center_offset_world_m'])
            point = [base[i]+offset[i] for i in range(3)]
            height_basis = 'DECLARED_TEMPLATE_SURFACE_NOT_NATIVE_SUPPORT_PROOF'
        else:
            raise LayoutContractError('Unsupported fixture authoring kind: '+str(kind))
        poses[key] = dict(asset_id=row['asset_id'], visual_bottom_center_world_m=point,
                          source_rotation_xyzw=q, height_source_basis=height_basis,
                          placement_reference='SOURCE_VISUAL_XZ_CENTER_AND_BOTTOM_Y',
                          one_initial_authoring_pose_only=True, actual_released_support_verified=False)
    return dict(candidate_id=layout['candidate_id'], fixtures=poses, measurement_queries=queries,
                source_basis='DECLARED_OFFSETS_PLUS_CALLER_READS_NOT_A_NATIVE_RESULT', native_validated=False)


def resolve_layout(layout, objects, furniture_evidence, fixture_evidence, floor_height_callback,
                   surface_height_callback, fixture_plan):
    """Resolve current region planes and initial tool poses after fixture creation.

    Bed geometry is mandatory before this full-layout resolver returns. Use
    resolve_fixture_poses() first for a geometry-only prerequisite probe.
    """
    validate_layout_contract(layout, objects)
    _require(fixture_plan.get('candidate_id') == layout['candidate_id'], 'Fixture plan belongs to another candidate')
    poses = fixture_plan['fixtures']
    _require(set(poses) == set(layout['fixture_declarations']), 'Exact declared fixture set required')
    for key in poses:
        _identity(fixture_evidence, key)
    records = dict(furniture_evidence); records.update(fixture_evidence)
    bed = _identity(furniture_evidence, 'bed_45')
    bed_point = _vector(bed.get('mattress_support_world_m'))
    bed_head = _vector(bed.get('head_direction_world'))
    _require(abs(bed_head[1]) < 1e-6 and math.hypot(bed_head[0], bed_head[2]) > 1e-6,
             'Actual horizontal bed/head direction required; do not guess an axis')
    n = math.hypot(bed_head[0], bed_head[2]); bed_head = [bed_head[0]/n, 0., bed_head[2]/n]
    bounds = bed.get('mattress_usable_world_bounds', {})
    low, high = _vector(bounds.get('min')), _vector(bounds.get('max'))
    _require(all(low[i] < high[i] and low[i] <= bed_point[i] <= high[i] for i in (0, 2)) and
             low[1] <= bed_point[1] <= high[1],
             'Measured mattress usable bounds must contain the support point')
    bed_entry = _vector(bed.get('human_entry_floor_xz_m'), 2)
    regions, queries, cache = {}, [], {}
    for key, row in layout['regions'].items():
        parent = row['parent_id']; offset = _vector(row['offset_world_m'])
        expected_y = None
        if key == 'bedroom_bed_surface':
            x, z = bed_point[0], bed_point[2]
            expected_y = bed_point[1]
        else:
            origin = poses[parent]['visual_bottom_center_world_m'] if parent in poses else _identity(records, parent)['translation_world_m']
            x, z = origin[0]+offset[0], origin[2]+offset[2]
            if row['height_mode'] in ('authored_open_shelf_surface', 'authored_container_inner_bottom'):
                expected_y = origin[1]+offset[1]
            elif parent == 'dry_vanity_table':
                expected_y = origin[1]+layout['added_context_candidates'][parent]['tabletop_source_y_m']
        y, support = _surface(surface_height_callback, records, parent, x, z, 'region:'+key, queries,
                              expected_y, layout.get('declared_plane_disambiguation_m', .02))
        regions[key] = dict(parent_id=parent, anchor_world_m=[x, y, z], support_query=support,
                            height_mode=row['height_mode'], source_basis='CALLER_CURRENT_NAMED_SUPPORT_QUERY',
                            released_object_support_verified=False)
    tools = {}
    for row in objects['object_locations']:
        key = row['item_id']; region = row['initial']['region']; anchor = regions[region]['anchor_world_m']
        q = _quaternion(layout['regions'][region].get('initial_source_rotation_xyzw', [0, 0, 0, 1]))
        tools[key] = dict(region=region, visual_bottom_center_world_m=[anchor[0], anchor[1]+.002, anchor[2]],
                          source_rotation_xyzw=q, support_parent_id=regions[region]['parent_id'],
                          placement_reference='SOURCE_VISUAL_XZ_CENTER_AND_BOTTOM_Y',
                          source_basis='ONE_INITIAL_AUTHORING_REQUEST_NOT_TRANSPORT_OR_RELEASE',
                          native_id_not_yet_assigned=True)
    stations = {}
    for station in STATIONS:
        parent = layout['stations'][station]['parent_id']
        if station == 'bedroom_bed':
            target = regions['bedroom_bed_surface']['anchor_world_m']
        elif station == 'basin':
            base = poses['basin_fixture']['visual_bottom_center_world_m']
            target = [base[0], base[1]+.055, base[2]]
        elif station == 'vanity':
            base = poses[parent]['visual_bottom_center_world_m']
            top = regions['vanity_lotion_home']['anchor_world_m'][1]
            target = [base[0], top+.15, base[2]]
        elif station == 'bedroom_change':
            target = regions['bedroom_change_stage']['anchor_world_m']
        elif parent in poses:
            target = poses[parent]['visual_bottom_center_world_m']
        else:
            target = _vector(_identity(records, parent)['translation_world_m'])
        approaches = {}
        for uid, offset in layout['station_approach_offsets_world_m'][station].items():
            if station == 'bedroom_bed':
                if uid == '0':
                    approaches[uid] = None  # No robot bed-work/contact action is part of this task.
                    continue
                x, z = bed_entry
            else:
                v = _vector(offset); x, z = target[0]+v[0], target[2]+v[2]
            fy = _floor(floor_height_callback, x, z, 'station:'+station+':'+uid, queries, cache)
            approaches[uid] = dict(floor_request_world_m=[x, fy, z], facing_target_world_m=list(target),
                                   navmesh_projection_and_route_verified=False,
                                   source_basis='DECLARED_APPROACH_PLUS_CALLER_FLOOR_READ')
        stations[station] = dict(parent_id=parent, approaches=approaches, facing_target_world_m=list(target),
                                  direct_pose_assignment_for_later_transitions_allowed=False,
                                  facing_target_is_not_a_phase_specific_gaze_or_contact_proof=True)
    return dict(candidate_id=layout['candidate_id'], stage='RESOLVED_INITIAL_AUTHORING_REQUESTS',
                native_validated=False, source_basis='DECLARED_PLAN_PLUS_CALLER_CURRENT_READBACKS',
                fixtures=copy.deepcopy(poses), regions=regions, initial_tools=tools, stations=stations,
                region_approach_offsets_world_m=copy.deepcopy(layout['region_approach_offsets_world_m']),
                bed_geometry=dict(native_id=bed['native_id'], handle=bed['handle'],
                                  mattress_support_world_m=regions['bedroom_bed_surface']['anchor_world_m'],
                                  mattress_usable_world_bounds=copy.deepcopy(bounds), head_direction_world=bed_head,
                                  human_entry_floor_xz_m=bed_entry), measurement_queries=queries,
                remaining_guards=['Actual import-frame/source-pose readback', 'Initial object support/non-overlap',
                                  'Current route and full-body clearance', 'Actual same-ID grasp/release',
                                  'Garment representation commit', 'Bed-pose/support', 'Full current terminal/video'])


def resolve_nonbed_initial_layout(layout, objects, furniture_evidence, fixture_evidence,
                                  surface_height_callback, fixture_plan):
    """Only static non-bed initial authoring for an explicit geometry survey.

    This does not invoke or relax resolve_layout(). It intentionally returns no
    bed region, bed pose or complete station map and cannot qualify a full run.
    """
    validate_layout_contract(layout, objects)
    _require(fixture_plan.get('candidate_id') == layout['candidate_id'], 'Wrong fixture candidate')
    poses = fixture_plan['fixtures']
    _require(set(poses) == set(layout['fixture_declarations']), 'Exact declared fixture set required')
    for key in poses:
        _identity(fixture_evidence, key)
    records = dict(furniture_evidence); records.update(fixture_evidence)
    regions, queries = {}, []
    for key, row in layout['regions'].items():
        if key == 'bedroom_bed_surface':
            continue
        parent = row['parent_id']; offset = _vector(row['offset_world_m'])
        origin = poses[parent]['visual_bottom_center_world_m'] if parent in poses else _identity(records, parent)['translation_world_m']
        x, z = origin[0]+offset[0], origin[2]+offset[2]; expected = None
        if row['height_mode'] in ('authored_open_shelf_surface', 'authored_container_inner_bottom'):
            expected = origin[1]+offset[1]
        elif parent == 'dry_vanity_table':
            expected = origin[1]+layout['added_context_candidates'][parent]['tabletop_source_y_m']
        y, raw = _surface(surface_height_callback, records, parent, x, z, 'region:'+key,
                          queries, expected, layout.get('declared_plane_disambiguation_m', .02))
        regions[key] = dict(parent_id=parent, anchor_world_m=[x, y, z], support_query=raw,
                            height_mode=row['height_mode'], source_basis='CALLER_CURRENT_NAMED_SUPPORT_QUERY',
                            released_object_support_verified=False)
    tools = {}
    for row in objects['object_locations']:
        item = row['item_id']; region = row['initial']['region']; anchor = regions[region]['anchor_world_m']
        tools[item] = dict(region=region, visual_bottom_center_world_m=[anchor[0], anchor[1]+.002, anchor[2]],
                           source_rotation_xyzw=_quaternion(layout['regions'][region].get('initial_source_rotation_xyzw', [0, 0, 0, 1])),
                           support_parent_id=regions[region]['parent_id'],
                           placement_reference='SOURCE_VISUAL_XZ_CENTER_AND_BOTTOM_Y',
                           source_basis='INITIAL_COMPONENT_AUTHORING_NOT_ACTOR_TRANSPORT', native_id_not_yet_assigned=True)
    return dict(candidate_id=layout['candidate_id'], stage='STATIC_NONBED_INITIAL_SCENE_COMPONENT_ONLY',
                native_validated=False, all_task_stations_resolved=False, omitted_regions=['bedroom_bed_surface'],
                bed_pose=None, model_execution_allowed=False, transport_or_work_allowed=False,
                fixtures=copy.deepcopy(poses), regions=regions, initial_tools=tools,
                measurement_queries=queries)
