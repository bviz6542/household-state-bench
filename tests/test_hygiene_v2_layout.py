"""New structural/native-read boundary checks; CPU doubles, not Habitat proof."""
import copy
import json
from pathlib import Path
import unittest

from household_state_bench.hygiene_v2_layout import (
    LayoutContractError, resolve_fixture_poses, resolve_layout, validate_layout_contract,
    resolve_nonbed_initial_layout)


ROOT = Path(__file__).resolve().parents[1]


class LayoutBoundaryTests(unittest.TestCase):
    def setUp(self):
        folder = ROOT/'benchmark/scenarios/after_work_hygiene_v2'
        self.layout = json.loads((folder/'layout_candidate.json').read_text(encoding='utf-8'))
        self.objects = json.loads((folder/'object_locations.json').read_text(encoding='utf-8'))
        self.furniture = {}
        for i, (key, row) in enumerate(self.layout['existing_context'].items()):
            self.furniture[key] = dict(native_id=10+i, handle='test:'+key,
                                      translation_world_m=row['observed_native_translation_world_m'])
        self.furniture['bed_45'].update(
            mattress_support_world_m=[-2.74, .90, 5.01],
            mattress_usable_world_bounds=dict(min=[-3.4, .89, 4.0], max=[-2.0, .91, 6.0]),
            head_direction_world=[0, 0, 1], human_entry_floor_xz_m=[-2.74, 3.40])
        self.floor_calls, self.surface_calls = [], []

    def floor(self, x, z, purpose):
        self.floor_calls.append((x, z, purpose))
        return .177588552236557

    def surface(self, parent, x, z, purpose, expected):
        self.surface_calls.append((parent, x, z, purpose, expected))
        height = expected if expected is not None else {'table_37': .8128, 'table_22': .53335,
                 'bench_49': .42, 'bed_45': .90, 'brush_rest': .8345}.get(parent, .8)
        records = dict(self.furniture); records.update(getattr(self, 'fixtures', {}))
        return dict(parent_id=parent, sampled_xz_m=[x, z], height_y_world_m=height,
                    support_native_ids=[records[parent]['native_id']], TEST_DOUBLE_NOT_NATIVE=True)

    def fixture_plan(self):
        plan = resolve_fixture_poses(self.layout, self.furniture, self.floor, self.surface)
        self.fixtures = {k:dict(native_id=100+i, handle='test:'+k,
                               translation_world_m=p['visual_bottom_center_world_m'])
                         for i, (k, p) in enumerate(plan['fixtures'].items())}
        return plan

    def resolve(self, plan=None, callback=None):
        if plan is None:
            plan = self.fixture_plan()
        return resolve_layout(self.layout, self.objects, self.furniture, self.fixtures,
                              self.floor, callback or self.surface, plan)

    def test_initial_authoring_requests_have_nine_items_without_native_readiness(self):
        resolved = self.resolve()
        self.assertEqual(len(resolved['initial_tools']), 9)
        self.assertEqual(len(resolved['regions']), 13)
        self.assertEqual(set(resolved['region_approach_offsets_world_m']), set(resolved['regions']))
        self.assertFalse(resolved['native_validated'])
        self.assertIsNone(resolved['stations']['bedroom_bed']['approaches']['0'])
        self.assertEqual(resolved['initial_tools']['hairdryer']['source_rotation_xyzw'], [.5]*4)
        rows = [r for r in resolved['measurement_queries'] if r['kind']=='CALLER_CURRENT_SUPPORT_QUERY']
        self.assertEqual(len(rows), 13)
        self.assertEqual(len({r['purpose'] for r in rows}), 13)

    def test_resident_bottle_cannot_be_forced_to_nearby_preparation_stage(self):
        row = next(r for r in self.objects['object_locations'] if r['item_id']=='face_cleanser')
        row['use']['region'] = 'oral_prep_stage'
        with self.assertRaisesRegex(LayoutContractError, 'used in place'):
            validate_layout_contract(self.layout, self.objects)

    def test_missing_bed_surface_never_defaults_to_body_com(self):
        self.furniture['bed_45'].pop('mattress_support_world_m')
        with self.assertRaisesRegex(LayoutContractError, 'Explicit coordinate'):
            self.resolve()

    def test_support_hit_on_wrong_native_parent_is_rejected(self):
        plan = self.fixture_plan()
        def wrong(parent, x, z, purpose, expected):
            row = self.surface(parent, x, z, purpose, expected)
            row['support_native_ids'] = [9999]
            return row
        with self.assertRaisesRegex(LayoutContractError, 'named current parent'):
            self.resolve(plan, wrong)

    def test_lower_shelf_cannot_silently_use_upper_shelf_height(self):
        plan = self.fixture_plan()
        def upper(parent, x, z, purpose, expected):
            row = self.surface(parent, x, z, purpose, expected)
            if purpose=='region:night_clothes_storage':
                row['height_y_world_m'] += .3
            return row
        with self.assertRaisesRegex(LayoutContractError, 'another declared level'):
            self.resolve(plan, upper)

    def test_worn_clothing_and_hamper_inside_cannot_be_fake_supports(self):
        clothes = next(r for r in self.objects['object_locations'] if r['item_id']=='night_clothes_bundle')
        clothes['final']['physical_support'] = 'bedroom_change_stage'
        with self.assertRaisesRegex(LayoutContractError, 'invented support'):
            validate_layout_contract(self.layout, self.objects)
        clothes['final']['physical_support'] = None
        self.layout['regions']['used_towel_receiver']['required_containment']['exact_inner_bottom_support_ray'] = False
        with self.assertRaisesRegex(LayoutContractError, 'Hamper rim'):
            validate_layout_contract(self.layout, self.objects)

    def test_nonfinite_or_unmeasured_geometry_fails_closed(self):
        with self.assertRaises(LayoutContractError):
            resolve_fixture_poses(self.layout, self.furniture, lambda x,z,p:float('nan'), self.surface)
        self.layout['native_validated'] = True
        with self.assertRaisesRegex(LayoutContractError, 'impersonate'):
            validate_layout_contract(self.layout, self.objects)

    def test_flat_mattress_plane_and_work_surface_facing_do_not_use_body_com(self):
        b = self.furniture['bed_45']['mattress_usable_world_bounds']
        b['min'][1] = b['max'][1] = .90
        resolved = self.resolve()
        self.assertEqual(resolved['bed_geometry']['native_id'], self.furniture['bed_45']['native_id'])
        self.assertGreater(resolved['stations']['basin']['facing_target_world_m'][1], .8)
        self.assertGreater(resolved['stations']['vanity']['facing_target_world_m'][1], .9)

    def test_nonbed_survey_does_not_bypass_full_bed_requirement(self):
        self.furniture['bed_45'].pop('mattress_support_world_m')
        plan = self.fixture_plan()
        partial = resolve_nonbed_initial_layout(self.layout, self.objects, self.furniture,
                                                self.fixtures, self.surface, plan)
        self.assertEqual(len(partial['initial_tools']), 9)
        self.assertNotIn('bedroom_bed_surface', partial['regions'])
        self.assertIsNone(partial['bed_pose'])
        self.assertFalse(partial['transport_or_work_allowed'])
        with self.assertRaisesRegex(LayoutContractError, 'Explicit coordinate'):
            self.resolve(plan)


if __name__ == '__main__':
    unittest.main()
