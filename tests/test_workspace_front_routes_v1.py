"""New synthetic query boundaries only; no native imports or old-suite replay."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from types import ModuleType
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1]/'scripts/probe_workspace_front_routes_v1.py'
SPEC = importlib.util.spec_from_file_location('front_routes_probe', PATH)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


class Path:
    def __init__(self):
        self.points = []
        self.geodesic_distance = float('inf')


class Finder:
    def __init__(self):
        self.snaps = []
        self.paths = []

    def snap_point(self, p):
        self.snaps.append(list(p))
        n = len(self.snaps)-1  # 0=start; endpoint 2 NaN, endpoint 3 over threshold.
        if n == 2:
            return [float('nan'), p[1], p[2]]
        if n == 3:
            return [p[0]+.041, p[1], p[2]]
        return list(p)

    def find_path(self, path):
        self.paths.append((list(path.requested_start), list(path.requested_end)))
        path.points = [path.requested_start, path.requested_end]
        path.geodesic_distance = 2.
        return True


def fixture():
    pf = Finder()
    centers = {'old_desk': [-6.81024, .001, -7.67095], 'new_desk': [-2.88099, .001, -2.06221]}
    focus = {'prepare_laptop': [-7.10024, .7853, -7.52095],
             'install_keyboard': [-2.74099, .7843, -1.91221],
             'install_mouse': [-2.36099, .7843, -1.83221],
             'configure_laptop': [-3.28099, .7853, -2.01221],
             'typing': [-3.28099, .7853, -2.01221]}
    world = SimpleNamespace(sim=SimpleNamespace(pathfinder=pf), actor=lambda uid: SimpleNamespace(base_pos=[-7.1, .18, -7.04]),
        mn=SimpleNamespace(Vector3=lambda p: list(p)), hs=SimpleNamespace(ShortestPath=Path), centers=centers,
        transport_candidate={'front_approach_dz_m': .625}, focus=lambda k, hypothetical: list(focus[k]))
    return world, pf


class FixedRouteBoundaries(unittest.TestCase):
    def test_partial_constructor_does_not_claim_placements_not_attempted(self):
        outcome = dict(workspace_constructor_calls=0, constructor_initial_actor_placements='NOT_REACHED')
        class PartialWorld:
            def __init__(self, *args):
                self.synthetic_actor_placements = 2
                self.state_at_constructor_entry = outcome['constructor_initial_actor_placements']
                raise RuntimeError('Synthetic failure after initial placements')
        world = PartialWorld.__new__(PartialWorld)
        with self.assertRaisesRegex(RuntimeError, 'after initial placements'):
            M.initialize_unchanged_world(world, 'repo', 'runtime', 'out', 1, outcome)
        self.assertEqual(world.synthetic_actor_placements, 2)
        self.assertEqual(world.state_at_constructor_entry, 'CONSTRUCTOR_IN_PROGRESS_PLACEMENTS_UNCONFIRMED')
        self.assertEqual(outcome['workspace_constructor_calls'], 1)
        self.assertEqual(outcome['constructor_initial_actor_placements'], 'UNKNOWN_CONSTRUCTOR_DID_NOT_RETURN')

    def test_nonfinite_and_displaced_points_saved_all_five_no_alternatives(self):
        world, pf = fixture()
        emitted = []
        result = M.inspect_five(world, lambda x: emitted.append(copy.deepcopy(x)))
        self.assertEqual([r['kind'] for r in result['rows']], list(M.ORDER))
        self.assertEqual(len(pf.snaps), 6)
        self.assertEqual(len(pf.paths), 3)
        self.assertEqual(result['rows'][1]['snapped']['raw_xyz'][0], 'NaN')
        self.assertIsNone(result['rows'][1]['xz_error_m'])
        self.assertGreater(result['rows'][2]['xz_error_m'], .04)
        self.assertFalse(result['all_five_pass'])
        self.assertEqual(result['rows'][1]['path_status'], 'NOT_ATTEMPTED_FRONT_SNAP_GATE')
        self.assertEqual(pf.paths[0][0], pf.paths[1][0])
        self.assertEqual(pf.paths[1][0], pf.paths[2][0])
        # Before every path decision, the gate row was emitted durably.
        self.assertTrue(any(x['rows'][-1].get('gate_pass') is False and x['rows'][-1]['path_status'] == 'NOT_ATTEMPTED' for x in emitted))
        json.dumps(result, allow_nan=False)

    def test_original_geometry_and_axis_gate_preserved(self):
        world, _ = fixture()
        target, station, front = M.declared_front(world, 'install_keyboard')
        self.assertEqual(station, 'new_desk')
        self.assertEqual(front, [-2.74099, .18, -1.4372099999999999])
        self.assertTrue(M.snap_gate([0, .18, 0], [.04, 100, 0])['gate_pass'])
        self.assertFalse(M.snap_gate([0, .18, 0], [.040001, .18, 0])['gate_pass'])
        self.assertFalse(M.snap_gate([0, .18, 0], [0, float('inf'), 0])['gate_pass'])
        world.transport_candidate['front_approach_dz_m'] = .7
        with self.assertRaises(ValueError):
            M.declared_front(world, 'install_keyboard')

    def test_invariant_rejects_even_one_actor_joint_or_clock_change(self):
        before = dict(time=0., actors={'human': {'joints': [0., 1.]}}, workflow={'work': None})
        M.require_invariant(before, copy.deepcopy(before))
        for changed in (dict(before, time=.1), dict(before, actors={'human': {'joints': [0., 1.000001]}})):
            with self.assertRaises(RuntimeError):
                M.require_invariant(before, changed)

    def test_missing_required_export_fails_before_any_environment(self):
        hs, nav = ModuleType('habitat_sim'), ModuleType('habitat_sim.nav')
        hs.__file__ = nav.__file__ = str(PATH)
        class MissingSave:
            snap_point = dict.get
            find_path = dict.get
        class Shortest:
            requested_start = requested_end = points = geodesic_distance = object()
        class Settings:
            pass
        for cls in (MissingSave, Shortest, Settings):
            cls.__module__ = 'habitat_sim.nav'
        nav.PathFinder = MissingSave
        hs.nav, hs.ShortestPath, hs.NavMeshSettings = nav, Shortest, Settings
        pins = {name: dict(path=str(PATH.resolve()), sha256=M.sha(PATH)) for name in ('habitat_sim', 'habitat_sim.nav')}
        with patch.dict(sys.modules, {'habitat_sim': hs, 'habitat_sim.nav': nav}):
            result = M.sdk_preflight(pins)
        self.assertEqual(result['status'], 'UNSUPPORTED_PRE_ENV')
        self.assertEqual(result['environment_constructor_calls'], 0)
        self.assertTrue(any('save_nav_mesh' in s for s in result['errors']))
        # Optional latest-doc settings property may be absent in an older SDK.
        MissingSave.save_nav_mesh = dict.get
        for name in ('requested_start', 'requested_end', 'points', 'geodesic_distance'):
            setattr(Shortest, name, property(dict.get))
        with patch.dict(sys.modules, {'habitat_sim': hs, 'habitat_sim.nav': nav}):
            result = M.sdk_preflight(pins)
        self.assertEqual(result['status'], 'SDK_DESCRIPTORS_AND_EXACT_FILES_PASS_NO_ENV')
        self.assertEqual(result['optional_settings_property']['status'], 'NOT_EXPOSED')
        self.assertEqual(result['environment_constructor_calls'], 0)


if __name__ == '__main__':
    unittest.main()
