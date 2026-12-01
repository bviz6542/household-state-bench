"""New CPU-only boundaries, no real SDK imports or existing-frame tests rerun."""
import copy
import itertools
import math
import unittest

from household_state_bench.geometry_inspection import bounds, identity, multiply, transform
from household_state_bench.hygiene_assets import box, glb
from household_state_bench.native_mesh_frames import _source_geometry, bound_anchor, rigid_inverse
from household_state_bench.native_visual_candidate_v1 import (
    LEGACY_EMPTY_ERROR, evaluate_provisional_visual_candidate,
)


def rotation(angle, translation=(0, 0, 0)):
    c, s = math.cos(angle), math.sin(angle)
    return [[c, 0, s, translation[0]], [0, 1, 0, translation[1]],
            [-s, 0, c, translation[2]], [0, 0, 0, 1]]


def native_box(low, high, legacy=False):
    row = dict(min=list(low), max=list(high))
    if legacy:
        row.update(available=False, classification='UNSUPPORTED', error=LEGACY_EMPTY_ERROR)
    return row


def fixture(parts=None, candidate=None, root_map=None):
    parts = parts or [box((0, .04, 0), (.26, .08, .70), (1, 1, 1, 1)),
                      box((.1, .06, -.18), (.03, .04, .05), (1, 1, 1, 1))]
    raw = glb(parts)
    source, unused = _source_geometry(raw)
    body = rotation(.31, (1, 2, 3))
    candidate = candidate or rotation(.73)
    root_map = root_map or rotation(-.18, (.01, 0, 0))
    root_world = multiply(body, root_map)
    root_from_body = rigid_inverse(root_map)
    all_points = [point for primitive in source['primitive_bounds'] for point in primitive['points']]
    envelope = bounds(transform(point, multiply(root_from_body, candidate)) for point in all_points)
    root_box = native_box(envelope['bounds_min'], envelope['bounds_max'], True)
    def node(identifier, world, own, index=None):
        return dict(python_identity=identifier, index=index, world_rows=world, mesh_bb=own,
                    cumulative_bb=copy.deepcopy(root_box), parent=dict(available=True, python_identity=10),
                    parent_chain_reaches_object_root=True, type=dict(available=True, value='OBJECT'))
    root = node(10, root_world, native_box([0, 0, 0], [0, 0, 0], True))
    root['parent']['python_identity'] = None
    point = node(11, multiply(body, candidate), native_box([0, .04, .01], [0, .04, .01], True), 0)
    nodes = [point]
    for i, primitive in enumerate(source['primitive_bounds']):
        nodes.append(node(12 + i, multiply(body, candidate), native_box(
            primitive['bounds_min'], primitive['bounds_max'], True), i + 1))
    observation = dict(native_object_id=372, object_python_type='CPU_CAPTURE_FIXTURE',
        body_world_rows=body, root=root, nodes=nodes, collection_errors=[],
        native_visual_node_count=len(nodes), node_ownership_source='obj.visual_scene_nodes',
        root_source='obj.root_scene_node', FRAME_BOUND=True, native_authority=True)
    return raw, observation, candidate


def evaluate(raw, observation):
    return evaluate_provisional_visual_candidate(observation, raw, template_attributes={'scale': [1, 1, 1]})


class ProvisionalVisualCandidate(unittest.TestCase):
    def test_complete_numeric_candidate_retains_actual_points_but_never_authority(self):
        raw, observation, candidate = fixture()
        before = copy.deepcopy(observation)
        result = evaluate(raw, observation)
        self.assertEqual(result['status'], 'PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE')
        self.assertEqual(result['accepted_observed_candidate_count'], 1)
        self.assertEqual(result['source_positive_primitive_count'], 2)
        self.assertEqual(len(result['unresolved_points']), 2)
        self.assertEqual(observation, before)
        point = next(row for row in result['unresolved_points'] if row['node_index'] == 0)
        self.assertEqual(point['local_point_m'], [0, .04, .01])
        expected = transform(point['local_point_m'], multiply(observation['body_world_rows'], candidate))
        self.assertEqual(point['measured_world_point_m'], expected)
        for key in ('FRAME_BOUND', 'anchor_ready', 'native_authority', 'action_authority', 'native_ready'):
            self.assertFalse(result[key])
        with self.assertRaises(ValueError):
            bound_anchor(result, 'tip')

    def test_multiset_counts_and_complete_per_primitive_coverage(self):
        repeated = [box((0, .04, 0), (.26, .08, .70), (1, 1, 1, 1))] * 2
        raw, observation, unused = fixture(repeated)
        self.assertEqual(evaluate(raw, observation)['status'], 'PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE')
        observation['nodes'].pop()
        observation['native_visual_node_count'] -= 1
        result = evaluate(raw, observation)
        self.assertEqual(result['status'], 'NO_PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE')
        self.assertIsNone(result['positive_primitive_multiset_coverage'])
        raw, observation, unused = fixture()
        observation['nodes'][2]['mesh_bb'] = copy.deepcopy(observation['nodes'][1]['mesh_bb'])
        result = evaluate(raw, observation)
        self.assertEqual(result['status'], 'NO_PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE')
        self.assertIsNone(result['positive_primitive_multiset_coverage'])

    def test_nonuniform_positive_world_matrix_refuses_without_fitted_search(self):
        raw, observation, unused = fixture()
        observation['nodes'][2]['world_rows'][0][3] += .005
        result = evaluate(raw, observation)
        self.assertEqual(result['status'], 'NO_PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE')
        self.assertTrue(all(not row['accepted'] for row in result['candidates']))

    def test_outside_nonorigin_point_is_not_dropped_or_replaced(self):
        raw, observation, unused = fixture()
        observation['nodes'][0]['mesh_bb'] = native_box([3, 4, 5], [3, 4, 5])
        result = evaluate(raw, observation)
        self.assertEqual(result['status'], 'NO_PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE')
        point = next(row for row in result['unresolved_points'] if row['node_index'] == 0)
        self.assertEqual(point['local_point_m'], [3, 4, 5])

    def test_invalid_numeric_range_ownership_and_rigid_transform_refuse(self):
        def mutate(row, operation):
            operation(row)
            self.assertEqual(evaluate(raw, row)['status'], 'PROVISIONAL_INPUT_UNSUPPORTED')
        raw, base, unused = fixture()
        operations = [
            lambda o: o['nodes'][0]['mesh_bb'].pop('min'),
            lambda o: o['nodes'][0]['mesh_bb'].update(min=[1, 0, 0], max=[0, 0, 0]),
            lambda o: o['nodes'][0]['mesh_bb'].update(min=[math.nan, 0, 0]),
            lambda o: o['nodes'][0].update(parent_chain_reaches_object_root=False),
            lambda o: o['nodes'][0]['world_rows'][0].__setitem__(0, 2),
            lambda o: o.update(native_visual_node_count=99),
            lambda o: o['nodes'][0]['mesh_bb'].update(error="RuntimeError('other failed read')"),
        ]
        for operation in operations:
            with self.subTest(operation=operation):
                mutate(copy.deepcopy(base), operation)

    def test_planar_linear_and_degenerate_source_points_are_retained(self):
        for size in ((.3, 0, .7), (0, 0, .7)):
            with self.subTest(size=size):
                parts = [box((0, 0, 0), size, (1, 1, 1, 1)),
                         box((0, 0, .02), (0, 0, 0), (1, 1, 1, 1))]
                raw, observation, unused = fixture(parts, candidate=identity(), root_map=identity())
                observation['nodes'][0]['mesh_bb'] = native_box([0, 0, .01], [0, 0, .01])
                result = evaluate(raw, observation)
                self.assertEqual(result['status'], 'PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE')
                self.assertEqual(result['source_positive_primitive_count'], 1)
                self.assertEqual(result['source_primitive_count'], 2)
                self.assertEqual(len(result['source_degenerate_primitives']), 1)
                self.assertGreater(len(result['source_degenerate_primitives'][0]['points']), 0)

    def test_two_tolerance_distinct_measured_candidates_are_not_ranked(self):
        raw, observation, unused = fixture(candidate=identity(), root_map=rotation(0, (-.9e-6, 0, 0)))
        observation['nodes'][0]['world_rows'] = multiply(observation['body_world_rows'], rotation(0, (.9e-6, 0, 0)))
        result = evaluate(raw, observation)
        self.assertEqual(result['status'], 'AMBIGUOUS_PROVISIONAL_BOUNDS_CANDIDATES')
        self.assertEqual(result['accepted_observed_candidate_count'], 3)
        self.assertNotIn('provisional_body_from_source_rows', result)


class CandidateOrderRegression(unittest.TestCase):
    def chain(self, displacement):
        raw, observation, unused = fixture(candidate=identity(), root_map=rotation(0, (.03, 0, 0)))
        additions = []
        for identifier, index, x in ((200, 100, -displacement), (201, 101, displacement)):
            row = copy.deepcopy(observation['nodes'][0])
            row.update(python_identity=identifier, index=index,
                       world_rows=multiply(observation['body_world_rows'], rotation(0, (x, 0, 0))))
            additions.append(row)
        points = [observation['nodes'][0]] + additions
        positive = observation['nodes'][1:]
        observation['native_visual_node_count'] += 2
        return raw, observation, points, positive

    def test_connected_chain_with_endpoints_1_8_tolerance_is_always_ambiguous(self):
        raw, observation, points, positive = self.chain(.9e-6)
        baseline = None
        for order in itertools.permutations(points):
            sample = copy.deepcopy(observation)
            sample['nodes'] = list(order) + positive
            result = evaluate(raw, sample)
            self.assertEqual(result['status'], 'AMBIGUOUS_PROVISIONAL_BOUNDS_CANDIDATES')
            self.assertEqual(result['accepted_observed_candidate_count'], 3)
            self.assertGreater(result['accepted_pairwise_matrix_diameter'], 1e-6)
            self.assertAlmostEqual(result['accepted_pairwise_matrix_diameter'], 1.8e-6, places=12)
            self.assertEqual(sum(len(row['observed_witnesses']) for row in result['candidates']), 6)
            self.assertNotIn('provisional_body_from_source_rows', result)
            if baseline is None:
                baseline = result
            self.assertEqual(result, baseline)

    def test_pairwise_close_set_has_order_invariant_measured_not_best_fit_representative(self):
        raw, observation, points, positive = self.chain(.4e-6)
        baseline = None
        for order in itertools.permutations(points):
            sample = copy.deepcopy(observation)
            sample['nodes'] = list(order) + positive
            result = evaluate(raw, sample)
            self.assertEqual(result['status'], 'PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE')
            self.assertEqual(result['accepted_observed_candidate_count'], 3)
            self.assertLessEqual(result['accepted_pairwise_matrix_diameter'], 1e-6)
            chosen = result['provisional_body_from_source_rows']
            accepted = [row for row in result['candidates'] if row['accepted']]
            self.assertIn(chosen, [row['body_from_source_rows'] for row in accepted])
            self.assertLess(chosen[0][3], 0)
            self.assertIn('never best-error', result['representative_rule'])
            for flag in ('FRAME_BOUND', 'anchor_ready', 'native_authority', 'action_authority'):
                self.assertFalse(result[flag])
            if baseline is None:
                baseline = result
            self.assertEqual(result, baseline)


if __name__ == '__main__':
    unittest.main()
