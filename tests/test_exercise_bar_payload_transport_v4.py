"""Saved-endpoint regressions and pure planning contracts; no native proof."""
from copy import deepcopy
import json
import math
from pathlib import Path
import unittest

from household_state_bench.exercise_session_bar_transport_v4 import (
    CLEARANCE_M, lift_plan, payload_endpoint, ExerciseSessionRuntimeV4, ExerciseSessionQwenV4,
)
from household_state_bench.exercise_session_motion_v6 import NativeSessionRetargetV6

ROOT = Path(__file__).resolve().parents[1]


class PayloadPlanning(unittest.TestCase):
    def test_supply_and_cleanup_use_same_clearance_above_higher_endpoint(self):
        supply = lift_plan(.3502000272, .0002000332)
        cleanup = lift_plan(.0002000332, .3502000272)
        self.assertAlmostEqual(supply['carry_bottom_y'], .6502000272)
        self.assertAlmostEqual(cleanup['carry_bottom_y'], .6502000272)
        self.assertAlmostEqual(supply['lift_delta_y'], .30)
        self.assertAlmostEqual(cleanup['lift_delta_y'], .649999994)
        self.assertEqual(supply['lift_duration_seconds'], cleanup['lift_duration_seconds'])
        self.assertEqual(supply['lift_duration_seconds'], .8)
        self.assertEqual(CLEARANCE_M, .30)
        with self.assertRaises(ValueError): lift_plan(float('nan'), 0.)

    def supply(self, end_x):
        # Exact saved73 body/base/yaw from failed reference107320003.
        return payload_endpoint([-4.5000008583, .0002000332, -4.6999998093],
            [-3.7750372887, .6501842141, -4.7000212669], 0.,
            [-5.5, .1775885522, -4.6999998093], [end_x, .1775885522, -4.6999998093],
            [-4.7249999046, .0002000332, -4.6999998093])

    def test_old_east_approach_reproduces_saved_payload_overshoot_new_west_does_not(self):
        old, new = self.supply(-3.9), self.supply(-5.45)
        self.assertFalse(old['accepted'])
        self.assertAlmostEqual(old['endpoint_xz_error_m'], 1.5499634743)
        self.assertTrue(new['accepted'])
        self.assertLess(new['endpoint_xz_error_m'], .00005)
        # Current fresh-survey cabinet visual bounds; not a collision proof.
        cabinet_x = (-3.628258705, -1.949301243)
        old_x, new_x = old['predicted_carry_body_xz'][0], new['predicted_carry_body_xz'][0]
        self.assertLess(old_x-.225, cabinet_x[1]); self.assertGreater(old_x+.225, cabinet_x[0])
        self.assertLess(new_x+.225, cabinet_x[0])

    def test_cleanup_direction_rotates_measured_held_frame_not_a_copied_world_offset(self):
        # Synthetic reverse-direction counterpart of the recorded holding frame.
        row = payload_endpoint([-5.45, .0002, -4.7], [-4.72503643, .6502, -4.7], 0.,
            [-5.45, .1776, -4.7], [-5.5, .1776, -4.7], [-6.225, .3502, -4.7])
        self.assertTrue(row['accepted'])
        self.assertAlmostEqual(abs(row['planned_last_leg_yaw']), math.pi)
        self.assertLess(row['endpoint_xz_error_m'], .00005)
        self.assertLess(row['predicted_carry_body_xz'][0], -6.22)

    def test_side_approach_and_nonfinite_commands_are_rejected_without_target_repair(self):
        row = payload_endpoint([-5.5, 0., -4.7], [-6.225, .65, -4.7], math.pi,
            [-5.45, .18, -5.7], [-5.45, .18, -4.7], [-4.725, 0., -4.7])
        self.assertFalse(row['accepted'])
        with self.assertRaises(ValueError):
            payload_endpoint([0, 0, 0], [0, 0, 0], float('inf'), [0, 0, 0], [1, 0, 0], [1, 0, 0])

    def test_layout_changes_only_one_approach_not_objects_human_work_or_assets(self):
        folder = ROOT/'benchmark/scenarios/home_exercise_v2'
        old = json.loads((folder/'layout_candidate_v5.json').read_text(encoding='utf-8'))
        new = json.loads((folder/'layout_candidate_v6.json').read_text(encoding='utf-8'))
        corrected = deepcopy(new)
        corrected.pop('bar_payload_transport_authoring')
        corrected['authoring_revision'] = old['authoring_revision']
        corrected['previous_layout_preserved'] = old['previous_layout_preserved']
        corrected['zones']['deadlift_station']['robot'][0] = old['zones']['deadlift_station']['robot'][0]
        self.assertEqual(corrected, old)
        self.assertEqual(new['zones']['deadlift_station']['robot'], [-5.45, .1802000331878662, -4.7])
        packaged = ROOT/'src/household_state_bench/data/scenarios/home_exercise_v2/layout_candidate_v6.json'
        self.assertEqual((folder/'layout_candidate_v6.json').read_bytes(), packaged.read_bytes())

    def test_reference_and_qwen_share_motor_plan_and_unchanged_native_pose_and_sweep(self):
        for method in ('advance_robot', 'route', 'sweep', 'held_update', 'session_pose', '_fit_work_pose'):
            self.assertIs(getattr(ExerciseSessionRuntimeV4, method), getattr(ExerciseSessionQwenV4, method), method)
        self.assertIs(ExerciseSessionRuntimeV4.session_retarget_class, NativeSessionRetargetV6)


if __name__ == '__main__': unittest.main()
