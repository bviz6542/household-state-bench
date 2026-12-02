"""CPU-only audit-boundary classification; no simulator, rendering or model."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest


VERIFY = runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/verify_dinner_v7_reference.py'))
validate = VERIFY['validate_chop_boundaries']


def fixture(duplicate=True):
    def row(boundary, timestamp, moving):
        return dict(boundary=boundary, object_id='potato', native_object_id=375,
            native_time_seconds=timestamp, audit=dict(native_time_seconds=timestamp,
                native_clock_matches_sample=True, motion_sample_dt_seconds=.104 if moving else 0.,
                right_hand_delta_m=.005 if moving else 0., motion_phase=.25 if moving else 0.,
                chop_motion_valid=moving, knife_grasped=True, knife_native_id=999, knife_grip_error_m=0.))
    initial = row('started', 128., False)
    rows = [initial]
    if duplicate:
        copied = deepcopy(initial); copied['boundary'] = 'working'; rows.append(copied)
    rows.extend([row('working', 130., True), row('finished', 132., True)])
    events = [dict(type='chop_started', object_id='potato', time_seconds=127.9, duration_seconds=4.),
              dict(type='work_blocked', object_id='potato', kind='chop', time_seconds=128.),
              dict(type='chop_finished', object_id='potato', time_seconds=132.)]
    return rows, events


class DinnerV7ChopAuditBoundaries(unittest.TestCase):
    def test_exact_initial_duplicate_is_excluded_without_crediting_motion(self):
        rows, events = fixture()
        result = validate(rows, events, 4.)
        self.assertEqual(result['excluded_initial_duplicates'], 1)
        self.assertEqual(result['positive_working_samples'], 1)
        self.assertEqual(result['native_duration_seconds'], 4.)
        self.assertEqual(result['qualified_workflow_seconds'], 4.)
        self.assertFalse(rows[1]['audit']['chop_motion_valid'])

    def test_regular_boundary_without_duplicate_still_passes(self):
        rows, events = fixture(False)
        self.assertEqual(validate(rows, events, 4.)['excluded_initial_duplicates'], 0)

    def test_later_zero_dt_sample_is_never_treated_as_initial_duplicate(self):
        rows, events = fixture()
        rows[1]['native_time_seconds'] = rows[1]['audit']['native_time_seconds'] = 128.1
        with self.assertRaises(ValueError):
            validate(rows, events, 4.)

    def test_only_one_exact_initial_duplicate_is_allowed(self):
        rows, events = fixture()
        rows.insert(2, deepcopy(rows[1]))
        with self.assertRaises(ValueError):
            validate(rows, events, 4.)

    def test_same_time_duplicate_must_keep_exact_audit_and_native_identity(self):
        for mutate in (lambda row: row['audit'].update(knife_grip_error_m=.001),
                       lambda row: row.update(native_object_id=376),
                       lambda row: row.update(object_id='carrot'),
                       lambda row: row['audit'].update(knife_grasped=False)):
            rows, events = fixture(); mutate(rows[1])
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                validate(rows, events, 4.)

    def test_positive_working_and_finished_samples_keep_strict_motion_checks(self):
        for index in (2, 3):
            for field, value in (('motion_sample_dt_seconds', 0.), ('right_hand_delta_m', 0.),
                                 ('chop_motion_valid', False), ('native_clock_matches_sample', False)):
                rows, events = fixture(); rows[index]['audit'][field] = value
                with self.subTest(index=index, field=field), self.assertRaises(ValueError):
                    validate(rows, events, 4.)

    def test_a_duplicate_and_finish_without_later_valid_working_sample_fail(self):
        rows, events = fixture(); del rows[2]
        with self.assertRaises(ValueError):
            validate(rows, events, 4.)

    def test_native_quantization_is_allowed_only_between_distinct_clocks(self):
        rows, events = fixture()
        for row in rows:
            row['native_time_seconds'] -= .004
            row['audit']['native_time_seconds'] -= .004
        self.assertAlmostEqual(validate(rows, events, 4.)['native_duration_seconds'], 4.)
        for row in rows:
            row['native_time_seconds'] += .024
            row['audit']['native_time_seconds'] += .024
        with self.assertRaises(ValueError):
            validate(rows, events, 4.)

    def test_short_native_duration_cannot_be_hidden_by_clock_tolerance(self):
        rows, events = fixture()
        rows[-1]['native_time_seconds'] = rows[-1]['audit']['native_time_seconds'] = 131.996
        with self.assertRaises(ValueError):
            validate(rows, events, 4.)

    def test_initial_observation_is_not_credited_to_workflow_qualified_time(self):
        rows, events = fixture(); events[1]['time_seconds'] = 127.9
        with self.assertRaises(ValueError):
            validate(rows, events, 4.)

    def test_duplicate_stage_boundary_or_missing_start_fails(self):
        for index, boundary in ((0, 'working'), (1, 'started'), (2, 'finished')):
            rows, events = fixture(); rows[index]['boundary'] = boundary
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate(rows, events, 4.)


if __name__ == '__main__':
    unittest.main()
