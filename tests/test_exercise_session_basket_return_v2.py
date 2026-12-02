"""New over-rim return variant only; explicit CPU geometry, no native motion."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from household_state_bench.exercise_session_runtime_v2 import (
    ExerciseSessionRuntimeV2, ExerciseReferenceV2, basket_return_geometry, assess_basket_bounds,
)


def geometry():
    return basket_return_geometry(dict(pose=dict(position=[-6.2, 0., -1.5]), extent_xz_m=[.46, .46],
        support_top_world_y_m=.45, rim_top_world_y_m=.70))


def five_fixtures():
    fixtures = {key: dict(min_world=[10.+i, 0., 10.], max_world=[10.5+i, 1., 10.5])
        for i, key in enumerate(('barbell_rack', 'equipment_rack', 'refreshment_table', 'ready_equipment_pad'))}
    fixtures['used_towel_basket'] = dict(min_world=[-6.43, 0., -1.73], max_world=[-5.97, .70, -1.27])
    return fixtures


class BasketReturnBoundaries(unittest.TestCase):
    def test_high_body_com_cannot_replace_actual_bottom_over_rim(self):
        low, high = [-6.28, .69, -1.60], [-6.12, 1.40, -1.40]
        self.assertGreater((low[1]+high[1])/2, geometry()['rim_top_world_y'])
        result = assess_basket_bounds(low, high, geometry(), 'basket_align_above', five_fixtures())
        self.assertFalse(result['accepted'])
        self.assertFalse(result['actual_bottom_above_horizontal_clearance'])

    def test_sideways_lower_through_rim_is_rejected_despite_high_centre(self):
        low, high = [-6.03, .58, -1.60], [-5.91, .88, -1.40]
        for phase in ('basket_raise_clear', 'basket_vertical_lower'):
            with self.subTest(phase=phase):
                result = assess_basket_bounds(low, high, geometry(), phase, five_fixtures())
                self.assertFalse(result['accepted'])
                self.assertFalse(result['whole_footprint_inside_opening'])
                self.assertIn('used_towel_basket', result['colliding_fixture_aabbs'])
                self.assertEqual(result['declared_opening_exceptions'], [])

    def test_full_footprint_above_then_vertical_inside_permits_only_opening_exception(self):
        opening = assess_basket_bounds([-6.28, .80, -1.60], [-6.12, .83, -1.40], geometry(),
            'basket_align_above', five_fixtures())
        self.assertTrue(opening['accepted'])
        descent = assess_basket_bounds([-6.28, .45, -1.60], [-6.12, .48, -1.40], geometry(),
            'basket_vertical_lower', five_fixtures())
        self.assertTrue(descent['accepted'])
        self.assertEqual([x['fixture_id'] for x in descent['declared_opening_exceptions']], ['used_towel_basket'])
        below_floor = assess_basket_bounds([-6.28, .42, -1.60], [-6.12, .45, -1.40], geometry(),
            'basket_vertical_lower', five_fixtures())
        self.assertFalse(below_floor['accepted'])
        self.assertFalse(descent['continuous_or_contact_force_validated'])

    def test_every_other_current_fixture_remains_a_blocker(self):
        fixtures = five_fixtures()
        fixtures['refreshment_table'] = dict(min_world=[-6.4, .7, -1.7], max_world=[-6., 1., -1.3])
        result = assess_basket_bounds([-6.28, .80, -1.60], [-6.12, .83, -1.40], geometry(),
            'basket_align_above', fixtures)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['colliding_fixture_aabbs'], ['refreshment_table'])

    def test_geometry_requires_the_pinned_opening_instead_of_guessing_from_any_outer_box(self):
        row = dict(pose=dict(position=[-6.2, 0., -1.5]), extent_xz_m=[.46, .46],
            support_top_world_y_m=.45, rim_top_world_y_m=.70)
        expected = basket_return_geometry(row)
        self.assertAlmostEqual(expected['rim_top_world_y']-expected['inside_bottom_world_y']+expected['commanded_rim_clearance_m'], .35)
        for mutation in (dict(extent_xz_m=[.8, .8]), dict(rim_top_world_y_m=.2), dict(rim_top_world_y_m=float('nan'))):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                basket_return_geometry(dict(row, **mutation))

    def test_both_actor_dispatchers_bypass_old_direct_nonbar_release(self):
        runtime = ExerciseSessionRuntimeV2.__new__(ExerciseSessionRuntimeV2)
        job = dict(action='RETURN_ITEM', key='hand_towel', target='used_towel_home', phase='align_release')
        runtime.robot_job = deepcopy(job)
        with patch.object(ExerciseReferenceV2, 'robot_face', side_effect=AssertionError('old direct path')):
            self.assertFalse(runtime.robot_face([0., 0., 0.]))
        self.assertEqual(runtime.robot_job['phase'], 'basket_face')
        runtime.human_job = dict(job, kind='session_transport', phase='face_release')
        runtime.w = SimpleNamespace(np=np, sim=SimpleNamespace(get_world_time=lambda: 1.))
        runtime._face_supply_target = lambda *args: True
        runtime._destination_body = lambda *args: SimpleNamespace(translation=[0., 0., 0.])
        begun = []
        runtime._begin_basket_return = lambda uid, current: begun.append((uid, current['key']))
        runtime.advance_human_transport()
        self.assertEqual(begun, [(1, 'hand_towel')])

    def test_missing_or_nonfinite_fixture_inventory_cannot_silently_admit_path(self):
        for fixtures in ({}, {k: v for k, v in five_fixtures().items() if k != 'equipment_rack'}):
            with self.subTest(fixtures=fixtures), self.assertRaises(ValueError):
                assess_basket_bounds([-6.28, .8, -1.6], [-6.12, .83, -1.4], geometry(), 'basket_align_above', fixtures)
        for low, high in (([float('nan'), 0., 0.], [1., 1., 1.]), ([0., 0.], [1., 1., 1.]), ([2., 0., 0.], [1., 1., 1.])):
            fixtures = five_fixtures()
            fixtures['equipment_rack'] = dict(min_world=low, max_world=high)
            with self.subTest(low=low), self.assertRaises(ValueError):
                assess_basket_bounds([-6.28, .8, -1.6], [-6.12, .83, -1.4], geometry(), 'basket_align_above', fixtures)

    def test_wrong_current_uid_grasp_or_holder_rejected_before_basket_phase_mutation(self):
        runtime = ExerciseSessionRuntimeV2.__new__(ExerciseSessionRuntimeV2)
        for uid, held, snap, holder in ((-1, True, 5, 'human'), (2, True, 5, 'human'),
            (1, False, None, None), (1, True, 6, 'human'), (1, True, 5, 'robot')):
            with self.subTest(uid=uid, held=held, snap=snap, holder=holder):
                runtime.w = SimpleNamespace(np=np, grasp=lambda actor: SimpleNamespace(is_grasped=held, snap_idx=snap),
                    items=dict(hand_towel=SimpleNamespace(object_id=5)), holder=lambda key: holder)
                job = dict(action='RETURN_ITEM', key='hand_towel', target='used_towel_home', phase='face_release')
                original = deepcopy(job)
                with self.assertRaises(RuntimeError):
                    runtime._begin_basket_return(uid, job)
                self.assertEqual(job, original)


if __name__ == '__main__':
    unittest.main()
