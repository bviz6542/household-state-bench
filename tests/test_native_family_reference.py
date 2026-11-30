"""CPU regression for native-route orchestration, not native navigation proof."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from household_state_bench import family_navigation
from household_state_bench.native_family_reference import FamilyReference

ROOT = Path(__file__).resolve().parents[1]


def reference_with_straight_navmesh(start, *, table_half_z):
    """The synthetic navmesh knows no added furniture and returns straight paths."""
    import numpy as np

    class ShortestPath:
        pass

    class Pathfinder:
        def __init__(self):
            self.requests = []

        def snap_point(self, point):
            return np.asarray(point, dtype=float).copy()

        def find_path(self, path):
            a, b = np.asarray(path.requested_start), np.asarray(path.requested_end)
            self.requests.append((a.copy(), b.copy()))
            path.points = [a.copy(), b.copy()]
            path.geodesic_distance = float(np.linalg.norm(b - a))
            return True

    def vector3(*args):
        return np.asarray(args[0] if len(args) == 1 else args, dtype=float)

    actor = SimpleNamespace(base_pos=np.asarray(start, dtype=float))
    table = SimpleNamespace(translation=np.asarray([0., 0., 0.]),
                            low=np.asarray([-.4, 0., -table_half_z]),
                            high=np.asarray([.4, 1., table_half_z]))
    chair = SimpleNamespace(translation=np.asarray([10., 0., 10.]),
                            low=np.asarray([-.2, 0., -.2]), high=np.asarray([.2, 1., .2]))
    pathfinder = Pathfinder()
    world = SimpleNamespace(np=np, mn=SimpleNamespace(Vector3=vector3), floor_y=0.,
        hs=SimpleNamespace(ShortestPath=ShortestPath), sim=SimpleNamespace(pathfinder=pathfinder),
        actor=lambda uid: actor, ready_table=table, chair=chair,
        rotated_bounds=lambda obj: (obj.low.copy(), obj.high.copy()))
    reference = FamilyReference.__new__(FamilyReference)
    reference.w = world
    events = []
    reference.event = lambda name, **fields: events.append(dict(event=name, **fields))
    boxes = [dict(min_world=(o.translation + o.low).tolist(), max_world=(o.translation + o.high).tolist())
             for o in (table, chair)]
    return reference, pathfinder, boxes, events


class NativeFamilyRouteRegression(unittest.TestCase):
    def test_candidate_approach_radius_never_changes_body_clearance_at_final_recheck(self):
        import numpy as np
        start = np.asarray([-2., 0., .55])
        target = np.asarray([2., 0., .55])
        reference, pathfinder, boxes, events = reference_with_straight_navmesh(start, table_half_z=.1)
        actual_clear = family_navigation.path_clear
        radii = []

        def checked(points, obstacles, radius=.25):
            radii.append(radius)
            return actual_clear(points, obstacles, radius)

        with patch.object(family_navigation, 'path_clear', side_effect=checked):
            result = reference.route(0, target)
        self.assertTrue(result)
        self.assertGreaterEqual(len(pathfinder.requests), 64)
        self.assertGreater(len(radii), 64)
        self.assertEqual(set(radii), {.25})
        self.assertEqual(events[-1]['inflated_radius_m'], .25)
        self.assertTrue(actual_clear([start, *result], boxes, .25))
        # This fixture deliberately distinguishes the fixed footprint from the
        # final candidate-loop approach distance that used to shadow it.
        self.assertFalse(actual_clear([start, *result], boxes, 1.05))
        np.testing.assert_array_equal(reference.w.actor(0).base_pos, start)

    def test_added_furniture_forces_detour_even_when_native_pathfinder_returns_crossing(self):
        import numpy as np
        start, target = np.asarray([-2., 0., 0.]), np.asarray([2., 0., 0.])
        reference, pathfinder, boxes, events = reference_with_straight_navmesh(start, table_half_z=.6)
        self.assertFalse(family_navigation.path_clear([start, target], boxes, .25))
        result = reference.route(0, target)
        self.assertGreaterEqual(len(result), 3)
        self.assertTrue(family_navigation.path_clear([start, *result], boxes, .25))
        self.assertTrue(any(not family_navigation.path_clear([a, b], boxes, .25)
                            for a, b in pathfinder.requests))
        self.assertTrue(events[-1]['path_clear'])
        self.assertFalse(events[-1]['initial_chair_egress_allowed'])
        travelled = sum(float(np.linalg.norm(b-a)) for a, b in zip([start, *result[:-1]], result))
        self.assertGreater(travelled, float(np.linalg.norm(result[-1]-start)))

    def test_reference_driver_and_launcher_parse_as_python39_without_executing_native(self):
        for relative in ('src/household_state_bench/native_family_reference.py', 'scripts/run_family_reference.py'):
            with self.subTest(source=relative):
                ast.parse((ROOT / relative).read_text(encoding='utf-8'), filename=relative,
                          feature_version=(3, 9))


if __name__ == '__main__':
    unittest.main()
