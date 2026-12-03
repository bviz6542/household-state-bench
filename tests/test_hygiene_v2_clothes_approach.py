"""Saved failure regression and the one additional authoring cell, not native proof."""
import copy
import hashlib
import json
from pathlib import Path
import unittest

from household_state_bench.family_navigation import path_clear

ROOT=Path(__file__).resolve().parents[1]
SCENARIO=ROOT/'benchmark/scenarios/after_work_hygiene_v2'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def canonical(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),
        ensure_ascii=False,allow_nan=False).encode()).hexdigest()


class ClothesApproachAuthoring(unittest.TestCase):
    def setUp(self):
        self.layout=read(SCENARIO/'layout_candidate.json')
        self.revision=read(SCENARIO/'navigation_endpoints_v2.json')
        self.evidence_path=ROOT/self.revision['evidence']['path']
        self.evidence=read(self.evidence_path)

    def test_only_clothes_robot_cell_and_its_provenance_change(self):
        protected=copy.deepcopy(self.layout)
        self.assertEqual(protected['region_approach_offsets_world_m']['night_clothes_storage']['0'],
                         self.revision['change']['new_offset_world_m'])
        protected['region_approach_offsets_world_m']['night_clothes_storage'].pop('0')
        ref=protected['source_references'].pop('clothes_source_approach_v2')
        self.assertEqual(ref['sha256'],sha(SCENARIO/'navigation_endpoints_v2.json'))
        expected=self.revision['protected_current_layout_except_one_offset_and_this_reference_sha256']
        self.assertEqual(canonical(protected),expected)
        for mutation in ('fixture','human'):
            changed=copy.deepcopy(protected)
            if mutation=='fixture':
                changed['fixture_declarations']['dry_vanity_table']['authored_source_bottom_center_world_m'][0]+=.01
            else:
                changed['region_approach_offsets_world_m']['night_clothes_storage']['1'][0]+=.01
            self.assertNotEqual(canonical(changed),expected)
        self.assertEqual(self.layout['region_approach_offsets_world_m']['night_clothes_storage']['1'],[-.35,0,-.55])

    def test_observed_occupied_goal_is_not_a_detour_problem(self):
        events={r['source_event_index']:r['record'] for r in self.evidence['events']}
        failure=events[141];clearance=events[140];projection=events[139];start=events[138]['actual_actor_start_world']
        self.assertEqual(failure['reason'],'Fixed start or named goal inside added-fixture clearance')
        self.assertIsNone(failure['points']);self.assertEqual(failure['trials'],[])
        self.assertEqual(clearance['inflated_radius_m'],.25)
        boxes=clearance['boxes'];old=projection['canonical_sdk_endpoint_world']
        self.assertTrue(path_clear([start],boxes,.25));self.assertFalse(path_clear([old],boxes,.25))
        # Every path ending at the unchanged invalid goal is still rejected.
        self.assertFalse(path_clear([start,[-7.,start[1],3.],old],boxes,.25))
        self.assertEqual(self.revision['unchanged_floor_xz_guard_m'],.04)

    def test_reuses_actual_towel_endpoint_but_not_its_transport_result(self):
        events={r['source_event_index']:r['record'] for r in self.evidence['events']}
        old=events[139];towel=events[17];change=self.revision['change']
        new=towel['canonical_sdk_endpoint_world'];grip=old['target_world'];offset=change['new_offset_world_m']
        self.assertEqual(offset[1],0.)
        for axis in (0,2):
            self.assertEqual(grip[axis]+offset[axis],new[axis])
        self.assertEqual(change['reused_towel_canonical_sdk_endpoint_world_m'],new)
        self.assertTrue(path_clear([new],events[140]['boxes'],.25))
        self.assertEqual(events[74]['native_id'],events[116]['native_id'])
        self.assertTrue(events[116]['support']['verified'])
        self.assertFalse(events[116]['pose_correction_after_release'])
        self.assertFalse(self.revision['native_ready'])
        self.assertFalse(self.revision['full_reference_completed'])
        self.assertFalse(self.revision['model_evaluated'])
        self.assertEqual(self.evidence['actual_final_tick'],496)
        self.assertEqual(self.evidence['same_case_model_calls'],0)
        self.assertIn('BLOCKED',self.evidence['result_status'])

    def test_packaged_files_and_public_contracts_are_unchanged(self):
        self.assertEqual(sha(self.evidence_path),self.revision['evidence']['sha256'])
        package=ROOT/'src/household_state_bench/data/scenarios/after_work_hygiene_v2'
        for name in ('layout_candidate.json','navigation_endpoints_v2.json'):
            self.assertEqual((SCENARIO/name).read_bytes(),(package/name).read_bytes())
        for name,digest in self.revision['protected_scenario_files_sha256'].items():
            self.assertEqual(sha(SCENARIO/name),digest,name)


if __name__=='__main__':unittest.main()
