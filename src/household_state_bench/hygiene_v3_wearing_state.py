"""Private H3 modeled-wearing evidence; never a public/model observation.

H2 activation remains required. Current camera visibility is a separate axis.
Only actual getters are read: unavailable SDK evidence stays UNVERIFIED.
"""
import copy
import hashlib
import json
import math
from pathlib import Path

from .hygiene_v2_garment_evidence import PARTS

PROFILE = 'hygiene_v3_kinematic7_current_wearing_v1'
CONTRACT = 'benchmark/scenarios/after_work_hygiene_v3/wearing_state_contract.json'
PACKAGED = 'src/household_state_bench/data/scenarios/after_work_hygiene_v3/wearing_state_contract.json'
TOLERANCE = 1e-5  # Existing H2 native bone/part-transform readback tolerance.


def validate_h3_plan(plan, *, repo):
    repo = Path(repo).resolve()
    if plan.get('wearing_state_profile') != PROFILE:
        raise ValueError('Explicit H3 wearing-state profile required')
    pin = plan.get('wearing_state_contract', {})
    path = Path(pin.get('path', '')).resolve()
    if path != repo / CONTRACT or not path.is_file():
        raise ValueError('Exact H3 author contract path required')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin.get('sha256') or (repo / PACKAGED).read_bytes() != raw:
        raise ValueError('H3 contract pin/package copies differ')
    if any(plan.get('source_sha256', {}).get(p) != pin['sha256'] for p in (CONTRACT, PACKAGED)):
        raise ValueError('Both private H3 contract copies must be in source closure')
    value = json.loads(raw)
    if (value.get('schema') != 'hygiene_v3_wearing_contract_v1' or value.get('profile') != PROFILE
            or value.get('activation_minimum_pixels') != 4 or value.get('fit_status') != 'UNSUPPORTED'
            or value.get('subsequent_current_rule') != 'MODELED_WEARING_GRAPH_BOUND'
            or value.get('drawable_group_enabled_renderability') != 'UNVERIFIED_SEPARATE_FROM_GRAPH_STATE'
            or value.get('current_pixel_visibility_required_for_modeled_state') is not False
            or value.get('unknown_current_native_readback_is_pass') is not False
            or set(value.get('C2_mesh_sha256', {})) != set(PARTS)):
        raise ValueError('H3 activation/state distinction or exact C2 profile changed')
    return value


def _matrix(value):
    rows = [[float(x) for x in row] for row in value]
    if len(rows) != 4 or any(len(row) != 4 for row in rows) or not all(math.isfinite(x) for row in rows for x in row):
        raise ValueError('Finite 4x4 current readback required')
    return rows


def _multiply(a, b):
    return [[sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4)] for r in range(4)]


def _close(a, b):
    return max(abs(a[r][c] - b[r][c]) for r in range(4) for c in range(4)) <= TOLERANCE


def _det(a):
    return (a[0][0] * (a[1][1]*a[2][2]-a[1][2]*a[2][1])
            - a[0][1] * (a[1][0]*a[2][2]-a[1][2]*a[2][0])
            + a[0][2] * (a[1][0]*a[2][1]-a[1][1]*a[2][0]))


def _rigid(a):
    if (max(abs(a[3][i] - [0,0,0,1][i]) for i in range(4)) > TOLERANCE
            or abs(_det(a) - 1) > TOLERANCE
            or any(abs(sum(a[k][r]*a[k][c] for k in range(3)) - int(r == c)) > TOLERANCE
                   for r in range(3) for c in range(3))):
        raise ValueError('Current body/bone/part transform is not rigid')
    return a


def _inverse_rigid(a):
    a = _rigid(_matrix(a))
    out = [[a[c][r] for c in range(3)] + [0.] for r in range(3)] + [[0.,0.,0.,1.]]
    for r in range(3):
        out[r][3] = -sum(out[r][k] * a[k][3] for k in range(3))
    return out


def assess_current_wearing(activation, current):
    """PASS/FAIL/UNVERIFIED for private readbacks, never cloth-fit or pixel PASS."""
    fail, unknown = [], []
    if not activation or activation.get('h2_activation_verified') is not True:
        return dict(status='UNVERIFIED', failures=[], unknown=['missing_actual_H2_activation'], fit_status='UNSUPPORTED')
    state = current.get('state', {})
    if (type(state.get('tick')) is not int or state['tick'] < 0
            or type(state.get('native_time_seconds')) not in (int, float)
            or not math.isfinite(state['native_time_seconds'])):
        unknown.append('current_clock_unverified')
    if state.get('tick') != current.get('requested_tick') or state.get('native_time_seconds') != current.get('requested_time'):
        fail.append('stale_current_state')
    if state.get('human_native_id') != activation['state']['human_native_id']:
        fail.append('different_human_actor')
    try:
        _rigid(_matrix(state['human_world']))
        joints = state['human_joints']
        if not joints or not all(math.isfinite(float(v)) for v in joints):
            raise ValueError('Missing finite joints')
        if len(joints) != len(activation['state']['human_joints']):
            fail.append('changed_human_joint_shape')
    except (KeyError, TypeError, ValueError):
        unknown.append('current_human_pose_unverified')
    for part in PARTS:
        old, row = activation.get('parts', {}).get(part), current.get('parts', {}).get(part)
        if not old or not row:
            unknown.append(part + ':current_part_missing'); continue
        for key in ('native_id', 'bone', 'bone_native_id', 'mesh_sha256', 'handle', 'render_asset_handle'):
            if row.get(key) is None:
                unknown.append(part + ':' + key)
            elif row[key] != old.get(key):
                fail.append(part + ':changed_' + key)
        for key in ('bound_alive', 'registry_alive', 'registry_matches', 'current_scene_attachment'):
            if row.get(key) is False:
                fail.append(part + ':' + key)
            elif row.get(key) is not True:
                unknown.append(part + ':' + key)
        try:
            bone, local, actual = [_rigid(_matrix(row[k])) for k in ('bone_world', 'bone_from_visual', 'actual_world')]
            if not _close(local, _matrix(old['bone_from_visual'])) or not _close(_multiply(bone, local), actual):
                fail.append(part + ':off_bone')
            visual = row['visual_nodes']; original = old['visual_nodes']
            if not visual or len(visual) != len(original):
                fail.append(part + ':changed_visual_membership')
            else:
                for i, (node, previous) in enumerate(zip(visual, original)):
                    matrix = _matrix(node['world'])
                    for flag in ('attached_to_owner', 'same_active_scene'):
                        if node.get(flag) is None:
                            unknown.append(part + ':visual_' + str(i) + ':' + flag)
                    if (node['owner_id'] != row['native_id'] or node['drawable_id'] != previous['drawable_id']
                            or node['attached_to_owner'] is False or node['same_active_scene'] is False
                            or any(not math.isfinite(float(v)) or float(v) == 0 for v in node['scaling'])
                            or _det(matrix) == 0
                            or not _close(matrix, _multiply(actual, _matrix(previous['object_from_visual'])))):
                        fail.append(part + ':visual_' + str(i))
        except (KeyError, TypeError, ValueError):
            unknown.append(part + ':current_transform_or_visual_readback')
    unknown.extend(current.get('readback_errors', []))
    return dict(status='FAIL' if fail else 'UNVERIFIED' if unknown else 'PASS',
                failures=fail, unknown=unknown, fit_status='UNSUPPORTED',
                scope='MODELED_WEARING_GRAPH_BOUND_NOT_DRAWABLE_RENDERABILITY_OR_NATURAL_CLOTHING',
                actual_drawable_group_enabled_renderability=dict(status='UNVERIFIED',
                    reason='Owned scene attachment is not actual drawable membership/enabled evidence'),
                current_observability=dict(status='UNKNOWN_NOT_A_WEARING_STATE_PREDICATE'))


def _same_native(a, b):
    if a is b:
        return True
    equal = a == b
    if type(equal) is not bool:
        raise ValueError('Native scene-node identity comparison unsupported')
    return equal


def _read_matrix(value):
    from .native_mesh_frames import native_rows
    return _matrix(native_rows(value))


def _visual_readback(obj, active_scene):
    root = obj.root_scene_node
    visuals = obj.visual_scene_nodes
    if callable(visuals):
        raise ValueError('Native owned visual-node property required')
    result = []
    object_inverse = _inverse_rigid(_read_matrix(obj.transformation))
    for node in visuals:
        cursor, seen, attached = node, set(), False
        for unused in range(128):
            if _same_native(cursor, root):
                attached = True; break
            if id(cursor) in seen:
                raise ValueError('Cyclic current parent chain')
            seen.add(id(cursor)); cursor = cursor.parent  # Missing installed getter is UNVERIFIED, never guessed.
            if cursor is None:
                break
        else:
            raise ValueError('Current parent chain cannot be resolved')
        absolute = node.absolute_transformation
        world = _read_matrix(absolute() if callable(absolute) else absolute)
        scene = node.scene
        result.append(dict(owner_id=int(node.object_semantic_id), drawable_id=int(node.drawable_semantic_id),
            attached_to_owner=attached, same_active_scene=scene is not None and _same_native(scene, active_scene),
            world=world, local=_read_matrix(node.transformation), scaling=[float(x) for x in node.scaling],
            object_from_visual=_multiply(object_inverse, world)))
    return result


def collect_current_native(capture, expected_ids=None):
    """Read the original H2 pose/bone source plus actual registry/owned nodes.

    No node/visibility/property setter or simulator step is called. Current
    SceneNode docs are guidance, not installed support proof: failed getters
    remain explicit readback errors. There is no invented renderer-enabled bit.
    """
    world = capture.w
    before = capture.current_state()
    result = dict(requested_tick=world.tick, requested_time=float(world.sim.get_world_time()),
                  state=before, parts={}, readback_errors=[])
    try:
        binding_readback = capture.current_bindings()
        source = binding_readback['parts']
        result['h2_current_bindings'] = copy.deepcopy(binding_readback)
        if binding_readback.get('state') != before:
            result['readback_errors'].append('binding_pose_is_not_current')
    except Exception as error:
        source = {}; result['readback_errors'].append('current_bindings:' + repr(error))
    try:
        scene = world.sim.get_active_scene_graph().get_root_node().scene
        if scene is None:
            raise ValueError('Active graph root scene unavailable')
    except Exception as error:
        scene = None; result['readback_errors'].append('active_scene:' + repr(error))
    manager = world.sim.get_rigid_object_manager()
    for part, binding in capture.bindings.items():
        row = copy.deepcopy(source.get(part, {})); result['parts'][part] = row
        try:
            bound = binding['native_object']
            alive = bound.is_alive
            row['bound_alive'] = alive if type(alive) is bool else None
            identity = expected_ids[part] if expected_ids else int(bound.object_id)
            row['native_id'] = identity
            registered = manager.get_object_by_id(identity)
            if registered is None:
                row.update(registry_alive=False, registry_matches=False); continue
            alive = registered.is_alive
            row['registry_alive'] = alive if type(alive) is bool else None
            row['handle'] = str(registered.handle)
            row['registry_matches'] = int(registered.object_id) == identity and row['handle'] == str(bound.handle)
            # Fresh initial-template description for this live instance, not a GPU-payload hash.
            row['render_asset_handle'] = str(registered.creation_attributes.render_asset_handle)
            if scene is None:
                continue
            row['visual_nodes'] = _visual_readback(registered, scene)
            row['current_scene_attachment'] = bool(row['visual_nodes']) and all(
                n['attached_to_owner'] and n['same_active_scene'] and n['owner_id'] == identity for n in row['visual_nodes'])
        except Exception as error:
            result['readback_errors'].append(part + ':' + repr(error))
    after = capture.current_state()
    if before != after or before['tick'] != world.tick or before['native_time_seconds'] != float(world.sim.get_world_time()):
        result['readback_errors'].append('native_state_changed_during_readback')
    return result


def capture_current_observability(capture, expected_ids):
    """Save unchanged private QA views; zero pixels do not prove occlusion.

    Count current native-ID visibility only. The actor can change pose after
    activation, so an old RGB pose is not reused as a current change comparison.
    This function is never the modeled-wearing success predicate.
    """
    from .hygiene_v2_garment_evidence import _view as _load_view
    sample = capture.capture('H3_CURRENT_OBSERVABILITY_NOT_WEARING_GATE')
    views = [_load_view(v) for v in sample['views']]
    counts = {part: [int((v['ids'] == identity).sum()) for v in views]
              for part, identity in expected_ids.items()}
    return dict(status='CURRENT_NATIVE_ID_VISIBILITY_MEASURED_NOT_FIT_OR_STATE_PASS',
                metadata_path=sample['metadata_path'], state=sample['bindings']['state'],
                per_part_view_native_ID_pixels=counts,
                per_part_status={p: 'VISIBLE_CONFIRMED' if any(n >= 4 for n in values)
                                 else 'NOT_VISIBLE_CAUSE_UNRESOLVED' for p, values in counts.items()},
                changed_RGB_current_comparison='NOT_APPLICABLE_OLD_POSE_IS_NOT_CURRENT_POSE',
                private_QA_only_not_model_input=True, modeled_wearing_predicate=False)


def activation_baseline(snapshot, *, clothing_evidence, activation_pixels, completed_works, meshes):
    from .hygiene_v2_motions import validate_clothing_evidence
    from .hygiene_v2_garment_evidence import _evidence, _digest
    validate_clothing_evidence(clothing_evidence)  # Original real bundle/pose/visibility contract, not a new rule.
    pixels = _evidence(activation_pixels)
    if (pixels.receipt.get('kind') != 'GARMENT_ACTIVATION_RENDER_EVIDENCE'
            or pixels.receipt.get('minimum_visible_pixels') != 4
            or pixels.state['human_native_id'] != snapshot['state']['human_native_id']):
        raise ValueError('Actual original four-pixel same-actor activation comparison required')
    projection = snapshot.get('h2_current_bindings')
    if (not isinstance(projection, dict) or projection.get('state') != snapshot['state']
            or set(projection.get('parts', {})) != set(PARTS)
            or pixels.state != snapshot['state']
            or pixels.receipt.get('binding_sha256') != _digest(projection)):
        raise ValueError('Activation pixels and immediate current pose/binding projection differ')
    if 'ChangeClothes' not in completed_works or set(snapshot.get('parts', {})) != set(PARTS):
        raise ValueError('Actual completed dressing and seven current parts required')
    if (set(pixels.rows) != {snapshot['parts'][p].get('native_id') for p in PARTS}
            or any(not any(v.get('visible_pixel_count', 0) >= 4 and v.get('changed_visible_pixel_count', 0) >= 4
                           for v in row.get('views', [])) for row in pixels.rows.values())):
        raise ValueError('Seven actual native-ID and changed-RGB activation comparisons required')
    for part, current in snapshot['parts'].items():
        row = pixels.rows[current['native_id']]
        if row.get('part') != part or any(row.get(k) != current.get(k) for k in ('bone', 'bone_native_id', 'mesh_sha256')):
            raise ValueError('Per-part activation source/bone identity differs from current native binding')
    if any(snapshot['parts'][p].get('mesh_sha256') != meshes[p] for p in PARTS):
        raise ValueError('Only exact existing C2 seven-part source bytes are allowed')
    baseline = dict(h2_activation_verified=True, state=copy.deepcopy(snapshot['state']),
                    parts=copy.deepcopy(snapshot['parts']), bundle_native_id=clothing_evidence['native_id'],
                    activation_pixel_receipt_sha256=pixels.receipt['sha256'])
    measured = assess_current_wearing(baseline, snapshot)
    if measured['status'] != 'PASS':
        raise ValueError('Actual activation current native membership unverified: ' + repr(measured))
    return baseline


def h3_terminal(flow, *, spatial_idle, all_native_grippers_empty, current_support_checks,
                activation_verified, current_modeled_wearing, current_bed_rest_verified):
    """The original non-clothing AND conditions, with an explicit H3 predicate."""
    from .hygiene_v2_workflow import ITEMS, MAP, WORKS
    physical = tuple(i for i in ITEMS if i != 'night_clothes_bundle')
    return (set(WORKS) == flow.completed and flow.active_work is None and not flow.claims
            and not flow.transports and all(x is None for x in flow.hands.values())
            and all(flow.support[i] == MAP[i][2] and current_support_checks.get(i) is True for i in physical)
            and flow.support['night_clothes_bundle'] == 'human_worn_semantic'
            and flow.worn_representation_verified is True and activation_verified is True
            and current_modeled_wearing.get('status') == 'PASS'
            and flow.resting_in_bed_verified is True and current_bed_rest_verified is True
            and spatial_idle is True and all_native_grippers_empty is True)
