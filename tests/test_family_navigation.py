"""CPU geometry cases for added-chair/table footprint clearance; no native run."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('family_navigation_geometry', ROOT/'src/household_state_bench/family_navigation.py')
NAV = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NAV)


def box(x0=-1., z0=-1., x1=1., z1=1.):
    return {'id': 'actual_context_prop', 'min_world': [x0, 0., z0], 'max_world': [x1, 1.1, z1]}


class FamilyNavigationGeometry(unittest.TestCase):
    def test_crossing_diagonal_tangent_and_parallel_segments(self):
        obstacles = [box()]
        self.assertFalse(NAV.path_clear([(-2., 0.), (2., 0.)], obstacles, radius=0))
        self.assertFalse(NAV.path_clear([(-2., -2.), (2., 2.)], obstacles, radius=0))
        self.assertFalse(NAV.path_clear([(-2., 1.), (2., 1.)], obstacles, radius=0))
        self.assertTrue(NAV.path_clear([(-2., 1.01), (2., 1.01)], obstacles, radius=0))

    def test_body_radius_closes_an_otherwise_clear_path(self):
        path = [(-2., 1.2), (2., 1.2)]
        self.assertTrue(NAV.path_clear(path, [box()], radius=0))
        self.assertFalse(NAV.path_clear(path, [box()], radius=.25))

    def test_corner_waypoints_enable_a_clear_detour(self):
        obstacles = [box()]
        corners = NAV.obstacle_waypoints(obstacles, .25, .06)
        self.assertEqual(len(corners), 4)
        lower = sorted((p for p in corners if p[1] < 0), key=lambda p: p[0])
        direct = [(-2., 0.), (2., 0.)]
        detour = [direct[0], *lower, direct[-1]]
        self.assertFalse(NAV.path_clear(direct, obstacles))
        self.assertTrue(NAV.path_clear(detour, obstacles))

    def test_native_xyz_is_projected_to_xz_without_flying_over_obstacles(self):
        self.assertFalse(NAV.path_clear([(-2., 100., 0.), (2., 100., 0.)], [box()]))
        self.assertTrue(NAV.path_clear([(-2., 0., 2.), (2., 0., 2.)], [box()]))

    def test_empty_single_and_repeated_points_are_checked(self):
        self.assertFalse(NAV.path_clear([], [box()]))
        self.assertFalse(NAV.path_clear([(0., 0.)], [box()]))
        self.assertFalse(NAV.path_clear([(0., 0.), (0., 0.)], [box()]))
        self.assertTrue(NAV.path_clear([(2., 2.)], [box()]))
        self.assertTrue(NAV.path_clear([(2., 2.), (2., 2.)], [box()]))
        self.assertTrue(NAV.path_clear([(-2., 0.), (2., 0.)], []))

    def test_overlapping_boxes_remove_blocked_or_duplicate_corners(self):
        obstacles = [box(), box(.8, -.5, 2., .5), box()]
        corners = NAV.obstacle_waypoints(obstacles, .25, .06)
        self.assertEqual(len(corners), len(set(corners)))
        self.assertTrue(corners)
        self.assertTrue(all(NAV.path_clear([p], obstacles, .25) for p in corners))

    def test_narrow_gap_does_not_accept_a_point_body_route(self):
        obstacles = [box(-1., -2., 1., -.2), box(-1., .2, 1., 2.)]
        path = [(-2., 0.), (2., 0.)]
        self.assertTrue(NAV.path_clear(path, obstacles, 0.))
        self.assertFalse(NAV.path_clear(path, obstacles, .25))

    def test_inputs_not_mutated_and_invalid_geometry_rejected(self):
        obstacles, points = [box()], [(-2., 2.), (2., 2.)]
        before = deepcopy((obstacles, points))
        NAV.path_clear(points, obstacles)
        NAV.obstacle_waypoints(obstacles, .25, .06)
        self.assertEqual((obstacles, points), before)
        calls = (
            lambda: NAV.path_clear([(float('nan'), 0.)], []),
            lambda: NAV.path_clear([(0., 0.)], [], radius=-.1),
            lambda: NAV.path_clear([(0., 0.)], [box(1., 0., -1., 1.)]),
            lambda: NAV.path_clear([(0., 0.)], [{'min_world': [0., 2., 0.], 'max_world': [1., 1., 1.]}]),
            lambda: NAV.path_clear([(0., 0.)], [{'max_world': [1., 1., 1.]}]),
            lambda: NAV.obstacle_waypoints([], .25, 0.),
            lambda: NAV.obstacle_waypoints([], .25, float('inf')),
        )
        for call in calls:
            with self.subTest(call=call), self.assertRaises(ValueError):
                call()


if __name__ == '__main__':
    unittest.main()
