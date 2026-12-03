"""Declared south handling stances only; native navigation/reach is separate."""
import copy
import json
from pathlib import Path
import unittest


ROOT=Path(__file__).resolve().parents[1]
SCENARIO=ROOT/'benchmark/scenarios/home_exercise_v2'
ROBOT=[-5.55,.1802000331878662,-2.02]
HUMAN=[-5.70,.1802000331878662,-1.95]


class ApproachV8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old=json.loads((SCENARIO/'layout_candidate_v7.json').read_text(encoding='utf-8'))
        cls.new=json.loads((SCENARIO/'layout_candidate_v8.json').read_text(encoding='utf-8'))

    def test_original_goals_objects_work_stances_and_actors_unchanged(self):
        for key in ('objects','human_workstations','human_pickup_stances','actor_starts',
                    'use_regions','floor_y_reference','rug_top_y_reference','execution',
                    'deadlift_workspace_translation','actor_clearance_reference',
                    'actors_both_can_transport_and_clear','native_binding'):
            with self.subTest(key=key):self.assertEqual(self.old[key],self.new[key])

    def test_exactly_three_invalid_zone_actor_positions_change(self):
        expected=copy.deepcopy(self.old['zones'])
        expected['clean_towel_home']['robot']=ROBOT
        expected['bottle_home']['robot']=ROBOT
        expected['bottle_home']['human']=HUMAN
        self.assertEqual(expected,self.new['zones'])
        self.assertEqual(self.old['zones']['clean_towel_home']['human'],self.new['zones']['clean_towel_home']['human'])
        self.assertEqual(self.old['zones']['used_towel_home'],self.new['zones']['used_towel_home'])

    def test_every_fixture_pose_asset_and_physical_extent_unchanged(self):
        for name,old in self.old['fixtures'].items():
            new=self.new['fixtures'][name]
            for key in ('pose','asset_id','asset_variant','support_id','support_top_world_y_m',
                        'extent_xz_m','rim_top_world_y_m'):
                with self.subTest(fixture=name,key=key):self.assertEqual(old.get(key),new.get(key))

    def test_fixed_declared_stances_exceed_unchanged_capsule_margins(self):
        # Coarse authored fixture footprint audit, not native collision proof.
        for point,radius in ((ROBOT,.30),(HUMAN,.22)):
            for name in ('refreshment_table','equipment_rack','used_towel_basket'):
                fixture=self.new['fixtures'][name];x,_,z=fixture['pose']['position']
                width,depth=fixture['extent_xz_m']
                dx=max(abs(point[0]-x)-width/2,0.)
                dz=max(abs(point[2]-z)-depth/2,0.)
                with self.subTest(point=point,fixture=name):self.assertGreater((dx*dx+dz*dz)**.5,radius)

    def test_metadata_states_fixed_authoring_and_pending_native(self):
        note=self.new['refreshment_handling_approach_authoring']
        self.assertEqual(note['robot_stance'],ROBOT)
        self.assertEqual(note['human_stance'],HUMAN)
        self.assertFalse(note['runtime_snap_substitution'])
        self.assertFalse(note['goals_props_fixtures_or_thresholds_changed'])
        self.assertEqual(note['native_full_reference_status'],'PENDING_NEW_NATIVE_EXECUTION')
        self.assertEqual(self.old['fixtures']['used_towel_basket'],self.new['fixtures']['used_towel_basket'])
        self.assertEqual(note['changed_cells'],['zones.clean_towel_home.robot','zones.bottle_home.robot','zones.bottle_home.human'])

    def test_packaged_candidate_is_exact_authoring_bytes(self):
        author=SCENARIO/'layout_candidate_v8.json'
        packaged=ROOT/'src/household_state_bench/data/scenarios/home_exercise_v2/layout_candidate_v8.json'
        self.assertEqual(author.read_bytes(),packaged.read_bytes())


if __name__=='__main__':unittest.main()
