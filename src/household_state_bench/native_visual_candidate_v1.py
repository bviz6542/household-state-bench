"""CPU-only, nonauthoritative visual-bounds candidates from captured observations.

This does not read live SDK objects, mint a frame capability, validate a semantic
grip, or authorize an action. Point ranges remain unresolved, including points at
the origin. Native membership, collisions and physical usability remain pending.
"""
import copy
import hashlib
import math
import struct

from .geometry_inspection import bounds, multiply, transform
from .native_mesh_frames import (
    BOUNDS_TOLERANCE_M, MATRIX_TOLERANCE, _source_geometry, rigid_inverse,
)


LEGACY_EMPTY_ERROR = 'AttributeError("\'_magnum.Range3D\' object has no attribute \'is_empty\'")'


def _difference(a, b):
    return max(abs(a[r][c] - b[r][c]) for r in range(4) for c in range(4))


def _matrix_key(matrix):
    return tuple(value for row in matrix for value in row)


def _range(row):
    if not isinstance(row, dict):
        raise ValueError('Numeric captured range required')
    if row.get('error') not in (None, LEGACY_EMPTY_ERROR) or (row.get('available') is False and not row.get('error')):
        raise ValueError('Captured range has an unsupported read error')
    low, high = row.get('min'), row.get('max')
    if not isinstance(low, (list, tuple)) or not isinstance(high, (list, tuple)) or len(low) != 3 or len(high) != 3:
        raise ValueError('Range endpoints must be xyz')
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in list(low) + list(high)):
        raise ValueError('Range endpoints must be finite')
    if any(low[i] > high[i] for i in range(3)):
        raise ValueError('Inverted range cannot be assumed empty')
    return dict(min=list(low), max=list(high), classification=(
        'POSITIVE_EXTENT_NUMERIC_BOUND' if any(low[i] < high[i] for i in range(3))
        else 'POINT_OR_NO_MESH_UNRESOLVED'), legacy_empty_getter_error=bool(row.get('error')))


def _corners(box):
    return [[box['max' if i & (1 << axis) else 'min'][axis] for axis in range(3)] for i in range(8)]


def _box_error(a, b):
    return max(abs(a[key][axis] - b[key][axis]) for key in ('min', 'max') for axis in range(3))


def _from_bounds(row):
    return dict(min=row['bounds_min'], max=row['bounds_max'])


def _inside(point, box):
    return all(box['min'][i] - BOUNDS_TOLERANCE_M <= point[i] <= box['max'][i] + BOUNDS_TOLERANCE_M for i in range(3))


def _multiset_match(source_boxes, native_boxes):
    """Perfect bipartite coverage; duplicate boxes retain their multiplicities.

    Matching only assigns already measured boxes within a fixed tolerance. It
    does not fit a transform or select the candidate with the smallest error.
    """
    if len(source_boxes) != len(native_boxes):
        return None
    edges = [[j for j, native in enumerate(native_boxes)
              if _box_error(source, native) <= BOUNDS_TOLERANCE_M]
             for source in source_boxes]
    owners = {}

    def assign(source_index, visited):
        for native_index in edges[source_index]:
            if native_index in visited:
                continue
            visited.add(native_index)
            if native_index not in owners or assign(owners[native_index], visited):
                owners[native_index] = source_index
                return True
        return False

    if not all(assign(i, set()) for i in range(len(source_boxes))):
        return None
    return sorted((dict(source_primitive_index=source_boxes[i]['source_primitive_index'], native_positive_index=j,
                        max_endpoint_error_m=_box_error(source_boxes[i], native_boxes[j]))
                   for j, i in owners.items()), key=lambda row: row['source_primitive_index'])


def evaluate_provisional_visual_candidate(observation, mesh_bytes, *, template_attributes):
    """Return a provisional candidate or diagnostic refusal, always nonactionable.

    Inputs are captured JSON and exact static GLB bytes, not live capabilities.
    Only the old mapper's identity-node, unanimated, unskinned GLB scope and
    actual template scale1 are supported. No directional anchor is accepted.
    """
    result = dict(
        schema='native_visual_candidate_v1', status='PROVISIONAL_INPUT_UNSUPPORTED',
        FRAME_BOUND=False, anchor_ready=False, native_authority=False,
        action_authority=False, native_ready=False, physical_contact_validated=False,
        semantic_anchor_validated=False, live_drawable_membership_verified=False,
        scope='Finite observed-transform/AABB candidates only; no global or semantic frame proof',
        matrix_tolerance=MATRIX_TOLERANCE, bounds_tolerance_m=BOUNDS_TOLERANCE_M,
        candidates=[], unresolved_points=[], source_degenerate_primitives=[],
    )
    try:
        if not isinstance(mesh_bytes, bytes):
            raise ValueError('Exact source GLB bytes required')
        result['source_mesh_sha256'] = hashlib.sha256(mesh_bytes).hexdigest()
        source, frames = _source_geometry(mesh_bytes)
        result['source_node_local_frames'] = frames
        scale = template_attributes.get('scale')
        if not isinstance(scale, (list, tuple)) or len(scale) != 3 or any(
                type(v) not in (int, float) or not math.isfinite(v) or abs(v - 1.) > 1e-7 for v in scale):
            raise ValueError('Captured template scale1 required')
        if not isinstance(observation, dict) or observation.get('collection_errors') or not observation.get('nodes'):
            raise ValueError('Complete captured native observation required')
        if observation.get('node_ownership_source') != 'obj.visual_scene_nodes' or observation.get('root_source') != 'obj.root_scene_node':
            raise ValueError('Captured SDK node/root ownership source required')
        if type(observation.get('native_object_id')) is not int or observation['native_object_id'] < 0:
            raise ValueError('Captured native object ID required')
        result['native_object_id'] = observation['native_object_id']
        result['captured_instance_type'] = observation.get('object_python_type')
        result['captured_template_scale'] = list(scale)
        if type(observation.get('native_visual_node_count')) is not int or observation['native_visual_node_count'] != len(observation['nodes']):
            raise ValueError('Captured native visual count differs from complete node list')
        indices = [node.get('index') for node in observation['nodes']]
        if any(type(index) is not int or index < 0 for index in indices) or len(set(indices)) != len(indices):
            raise ValueError('Unique captured visual node indices required')
        body = observation['body_world_rows']
        inv_body = rigid_inverse(body)
        root = observation['root']
        root_world = root['world_rows']
        root_inverse = rigid_inverse(root_world)
        root_from_body = multiply(root_inverse, body)
        result['body_from_root_rows'] = multiply(inv_body, root_world)
        root_box = _range(root['cumulative_bb'])
        if root_box['classification'] != 'POSITIVE_EXTENT_NUMERIC_BOUND':
            raise ValueError('Root cumulative range must have positive extent')
        result['root_cumulative_numeric_bound'] = root_box
        entries = []
        identities = set()
        for label, node in [('root', root)] + [('node', node) for node in observation['nodes']]:
            identity = node.get('python_identity')
            if type(identity) is not int or identity <= 0:
                raise ValueError('Captured node identity required')
            if node.get('parent', {}).get('available') is not True or node.get('type', {}).get('available') is not True or node.get('parent_chain_reaches_object_root') is not True:
                raise ValueError('Captured parent/type/root ownership is incomplete')
            world = node['world_rows']
            rigid_inverse(world)
            box = _range(node['mesh_bb'])
            _range(node['cumulative_bb'])
            entry = dict(label=label, node_index=node.get('index'), python_identity=identity,
                         own_numeric_bound=box, world_rows=copy.deepcopy(world),
                         body_from_node_rows=multiply(inv_body, world))
            if identity in identities:
                previous = next(e for e in entries if e['python_identity'] == identity)
                if label == 'root' or previous['label'] != 'root' or previous['own_numeric_bound'] != box or _difference(previous['world_rows'], world) > MATRIX_TOLERANCE:
                    raise ValueError('Duplicate or contradictory captured node identity')
                previous['node_index'] = node.get('index')
                continue
            identities.add(identity)
            entries.append(entry)
        # Canonical reporting order only; no measured node is excluded and no
        # geometry gate chooses a node by its identity or list index.
        entries.sort(key=lambda row: (row['label'] != 'root', row['python_identity']))
        result['observed_nodes'] = entries
        positive = [row for row in entries if row['own_numeric_bound']['classification'] == 'POSITIVE_EXTENT_NUMERIC_BOUND']
        if not positive:
            raise ValueError('No positive-extent own numeric bounds')
        source_boxes, all_points = [], []
        for i, primitive in enumerate(source['primitive_bounds']):
            points = primitive['points']
            primitive_box = _from_bounds(bounds(points))
            all_points.extend(points)
            if any(primitive_box['min'][a] < primitive_box['max'][a] for a in range(3)):
                source_boxes.append(dict(primitive_box, source_primitive_index=i))
            else:
                result['source_degenerate_primitives'].append(dict(
                    source_primitive_index=i, points=copy.deepcopy(points), numeric_bound=primitive_box))
        if not source_boxes:
            raise ValueError('No positive-extent source primitives in supported scope')
        result['source_primitive_count'] = len(source['primitive_bounds'])
        result['source_positive_primitive_count'] = len(source_boxes)
        result['source_vertex_instance_count'] = len(all_points)
        result['native_positive_own_bound_count'] = len(positive)
        result['native_positive_observed_nodes'] = [dict(label=row['label'], node_index=row['node_index'],
            python_identity=row['python_identity']) for row in positive]
        native_boxes = [row['own_numeric_bound'] for row in positive]
        matching = _multiset_match(source_boxes, native_boxes)
        result['positive_primitive_multiset_coverage'] = matching
        for row in entries:
            if row['own_numeric_bound']['classification'] == 'POINT_OR_NO_MESH_UNRESOLVED':
                local = row['own_numeric_bound']['min']
                result['unresolved_points'].append(dict(
                    label=row['label'], node_index=row['node_index'], python_identity=row['python_identity'],
                    classification='POINT_OR_NO_MESH_UNRESOLVED', local_point_m=list(local),
                    measured_body_point_m=transform(local, row['body_from_node_rows']),
                    measured_world_point_m=transform(local, row['world_rows']),
                    measured_root_point_m=transform(local, multiply(root_inverse, row['world_rows']))))
        exact_candidates = {}
        for row in entries:
            matrix = row['body_from_node_rows']
            witness = dict(label=row['label'], node_index=row['node_index'], python_identity=row['python_identity'])
            # Only exact numeric duplicates share a record. Tolerance-near
            # matrices must each undergo all gates; proximity is not transitive.
            key = _matrix_key(matrix)
            if key not in exact_candidates:
                exact_candidates[key] = dict(body_from_source_rows=matrix, observed_witnesses=[])
            exact_candidates[key]['observed_witnesses'].append(witness)
        result['candidates'] = [exact_candidates[key] for key in sorted(exact_candidates)]
        for candidate in result['candidates']:
            matrix = candidate['body_from_source_rows']
            mapped = _from_bounds(bounds(transform(point, multiply(root_from_body, matrix)) for point in all_points))
            candidate['full_source_vertex_envelope_in_root'] = mapped
            candidate['root_envelope_max_error_m'] = _box_error(mapped, root_box)
            candidate['uniform_positive_world_matrix_error'] = max(
                _difference(multiply(body, matrix), row['world_rows']) for row in positive)
            candidate['all_unresolved_points_inside_root_and_source_envelopes'] = all(
                _inside(row['measured_root_point_m'], root_box) and _inside(row['measured_root_point_m'], mapped)
                for row in result['unresolved_points'])
            observed_points = [transform(point, multiply(root_inverse, row['world_rows']))
                               for row in positive for point in _corners(row['own_numeric_bound'])]
            observed_points.extend(row['measured_root_point_m'] for row in result['unresolved_points'])
            candidate['recorded_numeric_envelope_in_root'] = _from_bounds(bounds(observed_points))
            candidate['recorded_vs_root_max_error_m'] = _box_error(candidate['recorded_numeric_envelope_in_root'], root_box)
            candidate['accepted'] = bool(matching is not None
                and candidate['root_envelope_max_error_m'] <= BOUNDS_TOLERANCE_M
                and candidate['uniform_positive_world_matrix_error'] <= MATRIX_TOLERANCE
                and candidate['all_unresolved_points_inside_root_and_source_envelopes']
                and candidate['recorded_vs_root_max_error_m'] <= BOUNDS_TOLERANCE_M)
        accepted = [row for row in result['candidates'] if row['accepted']]
        result['accepted_observed_candidate_count'] = len(accepted)
        diameter = max((_difference(a['body_from_source_rows'], b['body_from_source_rows'])
                        for a in accepted for b in accepted), default=None)
        result['accepted_pairwise_matrix_diameter'] = diameter
        result['equivalence_rule'] = 'Every accepted pair must differ by at most the fixed matrix tolerance; no connected-chain merge'
        if accepted and diameter <= MATRIX_TOLERANCE:
            result['status'] = 'PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE'
            result['provisional_body_from_source_rows'] = copy.deepcopy(accepted[0]['body_from_source_rows'])
            result['representative_rule'] = 'Lexicographically smallest row-major accepted measured matrix; canonical reporting, never best-error or node-index selection'
        elif not accepted:
            result['status'] = 'NO_PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE'
        else:
            result['status'] = 'AMBIGUOUS_PROVISIONAL_BOUNDS_CANDIDATES'
        return result
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError, IndexError, struct.error, RecursionError) as error:
        result['failure'] = repr(error)
        return result
