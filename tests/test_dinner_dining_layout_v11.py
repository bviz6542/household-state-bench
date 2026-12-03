"""Regression for the recorded capacity failure, not a native feasibility claim."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from household_state_bench.dinner_dining_layout_v11 import dining_offset, ORIGINAL, INSET
from household_state_bench.dinner_table_placement_v9 import table_candidates


class DiningLayoutV11Tests(unittest.TestCase):
    def test_original_profile_retains_every_existing_offset(self):
        for name in ('plate_1', 'spoon_2', 'napkin_1', 'bread_side', 'soup_bowl_2', 'tomato_a'):
            self.assertEqual(dining_offset(name, (-.23, .26)), (-.23, .26))

    def test_only_named_columns_move_and_inputs_stay_unchanged(self):
        before = [-.23, .26]
        self.assertEqual(dining_offset('napkin_1', before, INSET), (-.21, .26))
        self.assertEqual(dining_offset('spoon_2', (.23, .08), INSET), (.21, .08))
        self.assertEqual(dining_offset('bread_side', (0., .29), INSET), (0., .29))
        self.assertEqual(dining_offset('soup_bowl_1', (-.23, -.47), INSET), (-.23, -.47))
        self.assertEqual(before, [-.23, .26])

    def test_invalid_profiles_and_nonfinite_geometry_do_not_silently_repair(self):
        for name, offset, profile in [('plate_1', (0., 0.), 'unknown'),
                                      ('plate_1', (float('nan'), 0.), INSET),
                                      ('plate_1', (True, 0.), ORIGINAL),
                                      ('plate_1', (0.,), INSET)]:
            with self.subTest(offset=offset, profile=profile):
                with self.assertRaises(ValueError):
                    dining_offset(name, offset, profile)

    def test_recorded_no_pair_becomes_two_slots_without_changing_sizes_or_margins(self):
        fixture = json.loads((Path(__file__).parent / 'fixtures/dinner_v11_saved_congested_table.json').read_text())
        original = deepcopy(fixture)

        def pairs(occupied):
            args = (fixture['table_world_corners'], fixture['nominal_position'], fixture['payload_rotation_envelope'])
            first = table_candidates(*args, occupied, margin_m=fixture['planning_clearance_m'])
            result = []
            for a in first:
                pad = fixture['reservation_padding_m']
                reservation = dict(key='reserved:first_bowl', bounds=[
                    [v-pad for v in a['footprint_bounds'][0]],
                    [v+pad for v in a['footprint_bounds'][1]]])
                for b in table_candidates(*args, occupied + [reservation], margin_m=fixture['planning_clearance_m']):
                    result.append((a, b))
            return result

        self.assertEqual(pairs(fixture['occupied']), [])
        translated = deepcopy(fixture['occupied'])
        for row in translated:
            name = row['key']
            nominal_x = -.23 if name.endswith('_1') else .23
            delta = dining_offset(name, (nominal_x, 0.), INSET)[0] - nominal_x
            for bound in row['bounds']:
                bound[0] += delta
        corrected = pairs(translated)
        self.assertEqual(len(corrected), 110)
        self.assertTrue(any(a['position'][0] < -7.4 and b['position'][0] > -6.3 for a, b in corrected))
        self.assertEqual(fixture, original)


if __name__ == '__main__':
    unittest.main()
