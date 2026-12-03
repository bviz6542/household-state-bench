"""Consistency of actual saved-map evidence and narrow authoring corrections.

These checks do not reload the SDK or turn endpoint measurements into route,
body clearance, native reference, garment or model success.
"""
import copy
import hashlib
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
SCENARIO=ROOT/'benchmark/scenarios/after_work_hygiene_v2'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


class MeasuredEndpointConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.config=read(SCENARIO/'navigation_endpoints_v1.json')
        self.layout=read(SCENARIO/'layout_candidate.json')
        # The later clothes approach is one separately evidenced authoring
        # delta. This test still protects the historical five-cell checkpoint.
        revision=read(SCENARIO/'navigation_endpoints_v2.json')
        self.v1_layout=copy.deepcopy(self.layout)
        self.assertEqual(self.v1_layout['region_approach_offsets_world_m']['night_clothes_storage']['0'],
                         revision['change']['new_offset_world_m'])
        self.v1_layout['region_approach_offsets_world_m']['night_clothes_storage']['0']=revision['change']['old_offset_world_m']
        self.v1_layout['source_references'].pop('clothes_source_approach_v2')
        self.assertEqual(hashlib.sha256(json.dumps(self.v1_layout,sort_keys=True,separators=(',',':'),
                        ensure_ascii=False,allow_nan=False).encode()).hexdigest(),revision['baseline_layout_canonical_sha256'])

    def test_only_exact_five_offset_cells_changed_other_layout_fields_are_preserved(self):
        protected=copy.deepcopy(self.v1_layout)
        for uid in ('0','1'):protected['station_approach_offsets_world_m']['bedroom_change'].pop(uid)
        for region,uid in [('bedroom_change_stage','0'),('bedroom_change_stage','1'),('used_towel_receiver','0')]:
            protected['region_approach_offsets_world_m'][region].pop(uid)
        protected['source_references'].pop('measured_navigation_endpoints')
        digest=hashlib.sha256(json.dumps(protected,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        self.assertEqual(digest,self.config['protected_other_layout_fields_sha256'])
        changed=copy.deepcopy(protected);changed['fixture_declarations']['dry_vanity_table']['authored_source_bottom_center_world_m'][0]+=.01
        self.assertNotEqual(hashlib.sha256(json.dumps(changed,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),digest)

    def test_five_fixed_candidates_have_actual_original_native_byte_links_without_task_success(self):
        row=self.config['raw_native_measurement'];path=ROOT/row['path'];self.assertEqual(sha(path),row['sha256'])
        report=read(path);self.assertEqual(report['requests'],5)
        self.assertEqual(report['Env_constructors'],0);self.assertEqual(report['Simulator_constructors'],0)
        for point in report['points']:
            expected=self.config['declared_endpoint_world_m'][point['request']['purpose']]
            self.assertEqual(point['request']['declared_world_m'],expected)
            self.assertTrue(point['passes_existing_floor_04m_guard']);self.assertLess(point['horizontal_snap_distance_m'],.04)
        self.assertFalse(self.config['native_ready']);self.assertFalse(self.config['full_reference_completed'])

    def test_transport_and_station_aliases_share_the_measured_fixed_change_points(self):
        bench=self.layout['existing_context']['bench_49']['observed_native_translation_world_m']
        for uid,purpose in [('1','station:bedroom_change:1'),('0','region:bedroom_change_stage:0')]:
            offsets=self.layout['station_approach_offsets_world_m']['bedroom_change'][uid]
            self.assertEqual(offsets,self.layout['region_approach_offsets_world_m']['bedroom_change_stage'][uid])
            expected=self.config['declared_endpoint_world_m'][purpose]
            self.assertAlmostEqual(bench[0]+offsets[0],expected[0],places=6)
            self.assertAlmostEqual(bench[2]+offsets[2],expected[2],places=6)
        self.assertEqual(self.config['unchanged_floor_xz_gate_m'],.04)

    def test_packaged_authoring_files_match_and_only_two_robot_standbys_are_replaced(self):
        for name in ('layout_candidate.json','navigation_endpoints_v1.json'):
            self.assertEqual((SCENARIO/name).read_bytes(),(ROOT/'src/household_state_bench/data/scenarios/after_work_hygiene_v2'/name).read_bytes())
        for room in ('bathroom_1','laundryroom_1'):
            self.assertEqual(self.config['spatial_standby_floor_world_m'][room]['0'],
                             self.config['declared_endpoint_world_m']['standby:'+room+':0'])
        self.assertEqual(self.config['spatial_standby_floor_world_m']['bedroom_1']['0'],[-7.,.177588552236557,3.])


if __name__=='__main__':unittest.main()
