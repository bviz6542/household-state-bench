"""Exact per-zone floor-cover regressions, with no native SDK import."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from household_state_bench.exercise_world_v2 import ExerciseWorldV2, FLOOR_COVER_TEMPLATE

ROOT=Path(__file__).resolve().parents[1]


class FloorCoverV4(unittest.TestCase):
    def fixture(self, cover_zone='next_station', handle=None, motion='STATIC'):
        w=ExerciseWorldV2.__new__(ExerciseWorldV2)
        w.layout=json.loads((ROOT/'benchmark/scenarios/home_exercise_v1/layout_candidate_v2.json').read_bytes())
        w.mn=SimpleNamespace(Vector3=lambda *a:list(a[0])if len(a)==1 else list(a))
        w.hs=SimpleNamespace(stage_id=0,geo=SimpleNamespace(Ray=lambda o,d:(o,d)),physics=SimpleNamespace(MotionType=SimpleNamespace(STATIC='STATIC')))
        w.actor=lambda uid:SimpleNamespace(sim_obj=SimpleNamespace(object_id=100+uid,link_object_ids={}))
        rug=SimpleNamespace(object_id=193,handle=handle or FLOOR_COVER_TEMPLATE+'_:0000',motion_type=motion)
        w.rom=SimpleNamespace(get_object_by_id=lambda oid: rug if oid==193 else None)
        w.floor_cover_provenance={'fixture_source_pin':'exact real source proofs are checked by worker preflight'}
        calls=[];records=[]
        def cast(ray):
            zone=list(w.layout['robot_approaches'])[len(calls)];calls.append(ray)
            cover=zone==cover_zone
            return SimpleNamespace(hits=[SimpleNamespace(object_id=193 if cover else 0,
                point=[ray[0][0],.026180625 if cover else .0002,ray[0][2]])])
        w.sim=SimpleNamespace(cast_ray=cast)
        w.write=lambda name,value:records.append((name,copy.deepcopy(value)))
        return w,calls,records

    def test_exact_rug_actual_id_is_bound_only_to_next_zone_height(self):
        w,calls,records=self.fixture();before=copy.deepcopy(w.layout)
        w.bind_declared_floor_once()
        self.assertEqual(len(calls),5)
        self.assertEqual(w.layout['support_ids']['next_station'],[0,193])
        self.assertTrue(all(v==[0]for k,v in w.layout['support_ids'].items()if k!='next_station'))
        self.assertEqual(w.floor_heights['next_station'],.026180625)
        self.assertEqual(w.layout['scene_transform_rows'][1][3],.0002)
        self.assertEqual(w.layout['object_initials']['barbell']['position'][1],.0002)
        self.assertEqual(w.layout['object_initials']['yoga_mat']['position'][1],.026180625)
        self.assertAlmostEqual(w.layout['destinations']['next_station']['hand_towel']['position'][1],.032180625)
        for key in before['robot_approaches']:
            self.assertEqual(w.layout['robot_approaches'][key][::2],before['robot_approaches'][key][::2])
        self.assertEqual(records[-1][1]['per_zone_floor_y']['lift_zone'],.0002)

    def test_new_robot_approach_does_not_reauthor_the_prop_support_plane(self):
        w,calls,records=self.fixture();before=copy.deepcopy(w.layout)
        w.layout['floor_measurement_points']=copy.deepcopy(w.layout['robot_approaches'])
        w.layout['robot_approaches']['next_station']=[-4.2,.18,-2.3]
        w.bind_declared_floor_once()
        self.assertEqual(calls[1][0][::2],before['robot_approaches']['next_station'][::2])
        self.assertEqual(w.layout['robot_approaches']['next_station'][::2],[-4.2,-2.3])
        self.assertAlmostEqual(w.layout['object_initials']['yoga_mat']['position'][1],.026180625)
        self.assertAlmostEqual(w.layout['destinations']['next_station']['hand_towel']['position'][1],.032180625)

    def test_unrelated_or_dynamic_object_at_next_zone_is_not_a_floor_cover(self):
        for kwargs in ({'handle':'unrelated_rug_:0000'},{'motion':'DYNAMIC'}):
            w,calls,records=self.fixture(**kwargs)
            with self.assertRaisesRegex(RuntimeError,'missing/blocked: next_station'):
                w.bind_declared_floor_once()
            self.assertEqual(len(calls),2)
            self.assertFalse(records[-1][1]['zones']['next_station']['identity_verified'])

    def test_same_exact_rug_is_not_allowed_at_other_stage_only_zone(self):
        w,calls,records=self.fixture(cover_zone='linen_home')
        with self.assertRaisesRegex(RuntimeError,'missing/blocked: linen_home'):
            w.bind_declared_floor_once()
        self.assertEqual(len(calls),4)
        self.assertEqual(records[-1][1]['zones']['linen_home']['actual_id'],193)


if __name__=='__main__':unittest.main()
