"""New stage-export regression only; no SDK/native imports or execution."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from household_state_bench.exercise_world_v2 import ExerciseWorldV2, sdk_stage_id

ROOT = Path(__file__).resolve().parents[1]


class StageIdentityV3(unittest.TestCase):
    def fixture(self, hit_id):
        world = ExerciseWorldV2.__new__(ExerciseWorldV2)
        world.layout = json.loads((ROOT/'benchmark/scenarios/home_exercise_v1/layout_candidate_v2.json').read_bytes())
        world.mn = SimpleNamespace(Vector3=lambda *args: list(args[0]) if len(args)==1 else list(args))
        world.hs = SimpleNamespace(stage_id=0, __file__='fixture_sdk.py',
            geo=SimpleNamespace(Ray=lambda origin, direction: (origin, direction)))
        world.actor = lambda uid: SimpleNamespace(sim_obj=SimpleNamespace(object_id=100+uid, link_object_ids={}))
        calls, records = [], []
        world.write = lambda name, value: records.append((name, copy.deepcopy(value)))
        world.sim = SimpleNamespace(cast_ray=lambda ray: (calls.append(ray) or SimpleNamespace(hits=[
            SimpleNamespace(object_id=hit_id, point=[ray[0][0], .0002, ray[0][2]])])))
        return world, calls, records

    def test_sdk_stage_zero_binds_exact_five_unchanged_points(self):
        world, calls, records = self.fixture(0)
        before = copy.deepcopy(world.layout)
        world.bind_declared_floor_once()
        self.assertEqual(len(calls), 5)
        self.assertEqual(world.stage_id, 0)
        self.assertTrue(all(ids==[0] for ids in world.layout['support_ids'].values()))
        self.assertEqual(world.layout['floor_y'], .0002)
        self.assertEqual([ray[0][::2] for ray in calls],
                         [[p[0], p[2]] for p in before['robot_approaches'].values()])
        self.assertEqual(records[0][1]['export'], 'habitat_sim.stage_id')
        self.assertEqual(records[-1][1]['status'], 'MEASURED_INITIAL_FLOOR_ONLY')

    def test_old_placeholder_and_noninteger_exports_fail_closed(self):
        world, calls, records = self.fixture(-1)
        with self.assertRaisesRegex(RuntimeError, 'missing/blocked'):
            world.bind_declared_floor_once()
        self.assertEqual(len(calls), 1)
        row = records[-1][1]['zones']['lift_zone']
        self.assertEqual((row['expected_stage_id'], row['actual_id']), (0, -1))
        for value in (None, False, 0., '0'):
            with self.assertRaises(RuntimeError): sdk_stage_id(SimpleNamespace(stage_id=value))


if __name__ == '__main__':
    unittest.main()
