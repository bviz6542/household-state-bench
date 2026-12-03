"""Private cache declarations and float32 arithmetic; no native replay/renderer."""
import copy
import json
from pathlib import Path
import struct
import unittest

import test_hygiene_v2_garment_binding as binding_fixture
from household_state_bench.geometry_inspection import identity
from household_state_bench.hygiene_task_world import initial_pose_readback_evidence
from household_state_bench.hygiene_v2_garment_binding import (
    GarmentBindingBlocked,offscene_cache_evidence,prepare_native_garment)

ROOT=Path(__file__).resolve().parents[1]


class PrivateCacheBoundaries(unittest.TestCase):
    def setUp(self):
        self.spec=json.loads((ROOT/'benchmark/scenarios/after_work_hygiene_v2/garment_cache_authoring_v3.json').read_text(encoding='utf-8'))

    def test_float32_large_translation_can_fail_unchanged_gate_and_small_translation_passes(self):
        # Numerical example of the left-thigh source-bottom offset, not the
        # missing failed run's actual postassignment matrix.
        new_example=self.spec['offscene_visual_bottom_center_world_m']['left_thigh'][1]+.085
        for intended,passed in ((-999.915,False),(new_example,True)):
            expected=identity();expected[1][3]=intended
            actual=copy.deepcopy(expected);actual[1][3]=struct.unpack('f',struct.pack('f',intended))[0]
            result=initial_pose_readback_evidence(expected,actual)
            self.assertEqual(result['verified'],passed)
            self.assertEqual(result['unchanged_maximum_absolute_error'],1e-5)
            self.assertFalse(result['pose_correction_or_retry'])

    def test_bounded_cache_keeps_whole_visual_below_current_floor_and_rejects_bad_volume(self):
        profile=self.spec['private_cache_staging']
        point=self.spec['offscene_visual_bottom_center_world_m']['torso']
        record=offscene_cache_evidence(point,profile,floor_y=.17758855,visual_height=.46,rotation=[0,0,0,1])
        self.assertGreater(record['visual_top_below_floor_m'],5.)
        with self.assertRaisesRegex(GarmentBindingBlocked,'outside bounded'):
            offscene_cache_evidence([20.,-10.,0.],profile,floor_y=.17758855,visual_height=.46,rotation=[0,0,0,1])
        with self.assertRaisesRegex(GarmentBindingBlocked,'Whole cached visual'):
            offscene_cache_evidence(point,profile,floor_y=.17758855,visual_height=4.,rotation=[0,0,0,1])

    def test_original_legacy_declaration_remains_distinct_and_new_profile_requires_actual_floor(self):
        self.assertEqual(offscene_cache_evidence([0.,-1000.,0.],None)['profile'],'LEGACY_EXPLICIT_ABSOLUTE_Y_CACHE')
        with self.assertRaisesRegex(GarmentBindingBlocked,'off scene'):
            offscene_cache_evidence([0.,-10.,0.],None)
        with self.assertRaisesRegex(GarmentBindingBlocked,'Actual floor'):
            offscene_cache_evidence([-10.,-10.,-8.],self.spec['private_cache_staging'],visual_height=.46,rotation=[0,0,0,1])

    def test_seven_native_double_parts_use_explicit_new_cache_without_scale_or_avatar_change(self):
        w,c,spawned,saved,native=binding_fixture.fixture();w.floor_y=.17758855
        before={part:copy.deepcopy(row) for part,row in c['parts'].items()}
        c['private_cache_staging']=self.spec['private_cache_staging']
        for part,row in c['parts'].items():row['offscene_visual_bottom_center_world_m']=self.spec['offscene_visual_bottom_center_world_m'][part]
        prepared=prepare_native_garment(w,c)
        self.assertEqual(len(spawned),7);self.assertFalse(prepared.report['representation_active'])
        for part,row in prepared.report['part_declarations'].items():
            self.assertGreaterEqual(row['private_cache_evidence']['visual_top_below_floor_m'],5.)
            self.assertEqual(c['parts'][part]['coverage_fraction_range'],before[part]['coverage_fraction_range'])
            self.assertEqual(c['parts'][part]['maximum_overrun_m'],before[part]['maximum_overrun_m'])
            self.assertEqual(row['fit']['source_scale'],[1.,1.,1.])


if __name__=='__main__':unittest.main()
