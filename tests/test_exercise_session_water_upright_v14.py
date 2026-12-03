"""Goal selection/lifecycle/terminal contracts only; no actual IK replay."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from household_state_bench.exercise_session_water_upright_v14 import (
    water_upright_goal_binding_v14, water_upright_membership_v14,
    ExerciseSessionRuntimeV14, ExerciseSessionQwenV14,
    ExerciseSessionCoverageReferenceV14, PROFILE)
from household_state_bench.exercise_session_pregrasp_obstruction_v13 import ExerciseSessionRuntimeV13
from household_state_bench.native_mesh_frames import rigid_inverse


def ry(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rx(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def body(rotation=None):
    value = np.eye(4)
    value[:3, :3] = np.eye(3) if rotation is None else rotation
    value[:3, 3] = [-5.42, .4602, -1.4]
    return value


class Matrix:
    def __init__(self, value): self.value = np.asarray(value, dtype=float).copy()
    @property
    def translation(self): return self.value[:3, 3]
    def rotation(self): return self.value[:3, :3]
    def __matmul__(self, other): return Matrix(self.value@other.value)


class WaterGoalMathV14(unittest.TestCase):
    def test_canonical_member_and_position_are_exact(self):
        canonical = body(ry(-np.pi/2))
        binding = water_upright_goal_binding_v14(canonical, canonical)
        np.testing.assert_array_equal(binding['selected_body'], canonical)
        self.assertEqual(binding['theta_radians'], 0.)
        self.assertTrue(binding['position_exactly_preserved'])

    def test_left_world_yaw_preserves_height_for_non_bodyY_up(self):
        canonical = body(rx(.6)); actual = body(ry(.8)@canonical[:3, :3])
        binding = water_upright_goal_binding_v14(canonical, actual)
        selected = np.asarray(binding['selected_body'])
        np.testing.assert_allclose(selected[:3, :3], actual[:3, :3], atol=1e-12)
        np.testing.assert_array_equal(selected[1], canonical[1])
        self.assertGreater(np.linalg.norm((canonical[:3, :3]@ry(.8))[1]-canonical[1, :3]), .1)
        np.testing.assert_allclose(canonical[:3, :3]@binding['canonical_operational_body_up'], [0, 1, 0], atol=1e-12)

    def test_IEEE_degenerate_tie_selects_canonical_before_any_fit(self):
        canonical = body(); actual = body(np.diag([1., -1., -1.]))
        binding = water_upright_goal_binding_v14(canonical, actual)
        self.assertTrue(binding['IEEE_tie_canonical_selected'])
        self.assertEqual(binding['theta_radians'], 0.)
        np.testing.assert_array_equal(binding['selected_body'], canonical)

    def test_raw_scale_reflection_nan_and_bad_homogeneous_row_rejected_without_projection(self):
        for case in ('scale', 'reflection', 'nan', 'row'):
            with self.subTest(case=case):
                actual = body()
                if case == 'scale': actual[0, 0] = 1.01
                elif case == 'reflection': actual[0, 0] = -1
                elif case == 'nan': actual[0, 0] = float('nan')
                else: actual[3, 0] = .01
                original = actual.copy()
                with self.assertRaises(ValueError): water_upright_membership_v14(body(), actual)
                np.testing.assert_array_equal(actual, original)

    def test_common_upright_family_accepts_heading_but_rejects_tilt(self):
        canonical = body(ry(-np.pi/2))
        self.assertTrue(water_upright_membership_v14(canonical, body(ry(.7)))['at_upright_family'])
        tilted = water_upright_membership_v14(canonical, body(rx(.2)@ry(.7)))
        self.assertFalse(tilted['at_upright_family']); self.assertEqual(tilted['tolerance_frob'], .014)
        self.assertEqual(tilted['native_position_membership_m'], .08)
        self.assertEqual(tilted['regular_FK_position_acceptance_m'], .075)

    def test_actual_fixture_matches_one_saved_goal_without_replaying_IK(self):
        fixture = json.loads((Path(__file__).parent/'fixtures/exercise_water_upright_actual1726_v14.json').read_text())
        binding = water_upright_goal_binding_v14(fixture['canonical_body'], fixture['actual_held_body'])
        np.testing.assert_allclose(binding['selected_body'], fixture['approved_CPU_selected_body'], atol=1e-12)
        self.assertFalse(fixture['old009_relabelled'])


class WaterLifecycleV14(unittest.TestCase):
    def make(self, actor='robot'):
        runtime = ExerciseSessionRuntimeV14.__new__(ExerciseSessionRuntimeV14)
        runtime.robot_job = runtime.human_job = None
        canonical = body(ry(-np.pi/2)); actual = body(ry(-.1))
        gm = SimpleNamespace(is_grasped=True, snap_idx=377)
        attachment = SimpleNamespace(manager=gm, object_id=377, K=np.eye(4).tolist(), check_held=lambda: None)
        job = dict(kind='session_transport', key='water_bottle', action='RETURN_ITEM', target='bottle_home',
                   phase='align_release' if actor == 'robot' else 'face_release', attachment=attachment,
                   actual_contact_body=np.array([[.1, .12, .01], [-.1, .12, .01]]))
        if actor == 'robot': runtime.robot_job = job
        else: runtime.human_job = job
        runtime.w = SimpleNamespace(np=np, tick=10, items={'water_bottle': SimpleNamespace(
            object_id=377, transformation=Matrix(actual))}, grasp=lambda uid: gm,
            frames={'water_bottle': dict(operational_mapping_verified=True, native_object_id=377,
                body_from_mesh_rows=np.eye(4).tolist(), frame_verified=False, FRAME_BOUND=False,
                native_authority=False, anchor_ready=False)},
            native_matrix=Matrix, matrix_rows=lambda value: value.value.tolist(),
            sim=SimpleNamespace(get_world_time=lambda: 1.), write=lambda *args: None)
        runtime.logs = []; runtime._write_row = lambda name, row: runtime.logs.append((name, deepcopy(row)))
        return runtime, job, canonical

    def test_getter_never_selects_before_facing_and_robot_binds_once_after_true(self):
        runtime, job, canonical = self.make()
        with patch.object(ExerciseSessionRuntimeV13, '_destination_body', return_value=Matrix(canonical)):
            runtime._destination_body(job); self.assertNotIn('water_upright_binding_v14', job)
            with patch.object(ExerciseSessionRuntimeV13, 'robot_face', return_value=False):
                self.assertFalse(runtime.robot_face(canonical[:3, 3]))
            self.assertNotIn('water_upright_binding_v14', job)
            with patch.object(ExerciseSessionRuntimeV13, 'robot_face', return_value=True):
                self.assertTrue(runtime.robot_face(canonical[:3, 3]))
                original = deepcopy(job['water_upright_binding_v14'])
                runtime.w.items['water_bottle'].transformation = Matrix(body(ry(.9)))
                runtime.robot_face(canonical[:3, 3])
            self.assertEqual(job['water_upright_binding_v14'], original)
            self.assertEqual(len(runtime.logs), 1)

    def test_human_after_face_binding_preserves_contacts_and_keepT_scope(self):
        runtime, job, canonical = self.make('human'); contacts = job['actual_contact_body'].copy()
        with patch.object(ExerciseSessionRuntimeV13, '_destination_body', return_value=Matrix(canonical)):
            with patch.object(ExerciseSessionRuntimeV13, '_face_supply_target', return_value=False):
                runtime._face_supply_target(job, canonical[:3, 3], True)
            self.assertNotIn('water_upright_binding_v14', job)
            with patch.object(ExerciseSessionRuntimeV13, '_face_supply_target', return_value=True):
                runtime._face_supply_target(job, canonical[:3, 3], True)
                binding = deepcopy(job['water_upright_binding_v14'])
                runtime.w.items['water_bottle'].transformation = Matrix(body(ry(.9)))
                runtime._face_supply_target(job, canonical[:3, 3], True)
                self.assertEqual(job['water_upright_binding_v14'], binding)
            selected = runtime._destination_body(job)
        np.testing.assert_array_equal(job['actual_contact_body'], contacts)
        np.testing.assert_array_equal(selected.value[:3, 3], canonical[:3, 3])
        self.assertTrue(job['water_upright_binding_v14']['human_contacts_and_existing_keep_T_law_unchanged'])
        self.assertIsNone(job['water_upright_binding_v14']['original_robot_K_unchanged'])

    def test_robot_selected_adapter_records_legacy_flag_scope_and_uses_original_solver(self):
        runtime, job, canonical = self.make()
        with patch.object(ExerciseSessionRuntimeV13, '_destination_body', return_value=Matrix(canonical)), \
                patch.object(ExerciseSessionRuntimeV13, 'robot_face', return_value=True):
            runtime.robot_face(canonical[:3, 3])
            oldEE = Matrix(canonical)@Matrix(rigid_inverse(job['attachment'].K))
            with patch.object(ExerciseSessionRuntimeV13, 'robot_arm_target', return_value='original-fit') as solver:
                self.assertEqual(runtime.robot_arm_target(oldEE.translation, oldEE.rotation()), 'original-fit')
            selected = Matrix(job['water_upright_binding_v14']['selected_body'])
            np.testing.assert_array_equal(solver.call_args.args[0], selected.translation)
            np.testing.assert_array_equal(solver.call_args.args[1], selected.rotation())
        sidecar = runtime.logs[-1][1]
        self.assertFalse(sidecar['old_fixed6Dcanonical_unchanged'])
        self.assertTrue(sidecar['numerical_solver_supplied_target_and_gates_unchanged'])
        self.assertIn('Hardcoded', sidecar['legacy_V9_flag_scope'])

    def test_robot_failure_does_not_rebind_and_changed_K_is_rejected(self):
        runtime, job, canonical = self.make()
        with patch.object(ExerciseSessionRuntimeV13, '_destination_body', return_value=Matrix(canonical)), \
                patch.object(ExerciseSessionRuntimeV13, 'robot_face', return_value=True):
            runtime.robot_face(canonical[:3, 3]); binding = deepcopy(job['water_upright_binding_v14'])
            with patch.object(ExerciseSessionRuntimeV13, 'robot_arm_target', side_effect=RuntimeError('original fit failed')):
                with self.assertRaisesRegex(RuntimeError, 'original fit'): runtime.robot_arm_target(canonical[:3, 3], canonical[:3, :3])
            self.assertEqual(job['water_upright_binding_v14'], binding)
            job['attachment'].K[0][3] = .01
            with self.assertRaisesRegex(RuntimeError, 'K changed'): runtime.robot_arm_target(canonical[:3, 3], canonical[:3, :3])

    def test_other_prop_supply_and_precise_solver_calls_delegate(self):
        runtime, job, _ = self.make()
        for change, precise in (({'key': 'dumbbell'}, False), ({'action': 'SUPPLY_ITEM'}, False), ({}, True)):
            with self.subTest(change=change, precise=precise):
                original = job.copy(); job.update(change)
                with patch.object(ExerciseSessionRuntimeV13, 'robot_arm_target', return_value='old') as old:
                    self.assertEqual(runtime.robot_arm_target(np.zeros(3), np.eye(3), precise=precise), 'old')
                    old.assert_called_once()
                job.clear(); job.update(original)

    def test_modes_share_goal_and_terminal_methods(self):
        for name in ('robot_face', '_face_supply_target', '_destination_body', 'robot_arm_target', 'native_terminal'):
            self.assertIs(getattr(ExerciseSessionRuntimeV14, name), getattr(ExerciseSessionQwenV14, name))
            self.assertIs(getattr(ExerciseSessionRuntimeV14, name), getattr(ExerciseSessionCoverageReferenceV14, name))

    def test_foreign_native_frame_and_unheld_identity_are_rejected(self):
        for case in ('frame', 'unheld'):
            with self.subTest(case=case):
                runtime, job, canonical = self.make()
                if case == 'frame': runtime.w.frames['water_bottle']['native_object_id'] = 999
                else: runtime.w.grasp(0).is_grasped = False
                with patch.object(ExerciseSessionRuntimeV13, '_destination_body', return_value=Matrix(canonical)), \
                        patch.object(ExerciseSessionRuntimeV13, 'robot_face', return_value=True):
                    with self.assertRaises(RuntimeError): runtime.robot_face(canonical[:3, 3])
                self.assertNotIn('water_upright_binding_v14', job)

    def test_fit_or_human_lower_cannot_skip_completed_face_binding(self):
        runtime, _, canonical = self.make()
        with patch.object(ExerciseSessionRuntimeV13, 'robot_arm_target') as original:
            with self.assertRaisesRegex(RuntimeError, 'once-bound'): runtime.robot_arm_target(canonical[:3, 3], canonical[:3, :3])
            original.assert_not_called()
        runtime, job, _ = self.make('human'); job['phase'] = 'lower_release'
        with self.assertRaisesRegex(RuntimeError, 'completed-facing'): runtime._destination_body(job)


class WaterTerminalV14(unittest.TestCase):
    make = WaterLifecycleV14.make
    def evidence(self, support=True, at_position=True):
        return dict(objects={'water_bottle': dict(native_id=377, supported=support,
                    released=True, at_final_target=at_position)}, workflow_terminal=True,
                    current_geometry_and_ownership_pass=support and at_position,
                    current_native_terminal_pass=support and at_position, pass_current=support and at_position)

    def test_pending_drain_and_original_strict_failure_are_preserved(self):
        runtime, _, _ = self.make()
        deferred = dict(pass_current=False, strict_native_snapshot_deferred=True)
        with patch.object(ExerciseSessionRuntimeV13, 'native_terminal', return_value=deferred):
            self.assertEqual(runtime.native_terminal(), deferred)
        with patch.object(ExerciseSessionRuntimeV13, 'native_terminal', side_effect=RuntimeError('original C2/ID/hands guard')):
            with self.assertRaisesRegex(RuntimeError, 'original C2'): runtime.native_terminal()

    def test_common_upright_cannot_turn_bad_support_or_position_into_success(self):
        for support, position in ((True, True), (False, True), (True, False)):
            with self.subTest(support=support, position=position):
                runtime, _, canonical = self.make(); runtime.robot_job = None
                runtime.flow = SimpleNamespace(terminal=lambda: True,
                    current_terminal=lambda e: e['current_geometry_and_ownership_pass'] and e['objects']['water_bottle']['at_final_target'])
                with patch.object(ExerciseSessionRuntimeV13, 'native_terminal', return_value=self.evidence(support, position)), \
                        patch.object(ExerciseSessionRuntimeV13, '_destination_body', return_value=Matrix(canonical)):
                    result = runtime.native_terminal()
                self.assertEqual(result['pass_current'], support and position)

    def test_semantic_done_but_raw_tilt_is_unscored_backend_violation(self):
        runtime, _, canonical = self.make(); runtime.robot_job = None
        runtime.w.items['water_bottle'].transformation = Matrix(body(rx(.2)))
        runtime.flow = SimpleNamespace(terminal=lambda: True, current_terminal=lambda e: False)
        with patch.object(ExerciseSessionRuntimeV13, 'native_terminal', return_value=self.evidence()), \
                patch.object(ExerciseSessionRuntimeV13, '_destination_body', return_value=Matrix(canonical)):
            with self.assertRaisesRegex(RuntimeError, 'UNSCORED_NATIVE_WATER_UPRIGHT'): runtime.native_terminal()

    def test_wrong_native_ID_and_invalid_raw_rotation_do_not_become_upright_success(self):
        for case in ('ID', 'rawR'):
            with self.subTest(case=case):
                runtime, _, canonical = self.make(); runtime.robot_job = None
                runtime.flow = SimpleNamespace(terminal=lambda: True, current_terminal=lambda e: True)
                evidence = self.evidence()
                if case == 'ID': evidence['objects']['water_bottle']['native_id'] = 999
                else: runtime.w.items['water_bottle'].transformation.value[0, 0] = 2.
                with patch.object(ExerciseSessionRuntimeV13, 'native_terminal', return_value=evidence), \
                        patch.object(ExerciseSessionRuntimeV13, '_destination_body', return_value=Matrix(canonical)):
                    with self.assertRaises((RuntimeError, ValueError)): runtime.native_terminal()


class WaterPublicProtocolV14(unittest.TestCase):
    def test_public_pair_hash_static_language_and_profile_are_atomic(self):
        import hashlib
        root = Path(__file__).resolve().parents[1]
        scenario = root/'benchmark/scenarios/home_exercise_v2'
        package = root/'src/household_state_bench/data/scenarios/home_exercise_v2'
        for name in ('definition.json', 'inference_protocol.json', 'water_bottle_upright_goal_v14.json'):
            self.assertEqual((scenario/name).read_bytes(), (package/name).read_bytes())
        protocol = json.loads((scenario/'inference_protocol.json').read_text())
        spec = json.loads((scenario/'water_bottle_upright_goal_v14.json').read_text())
        self.assertEqual(protocol['neutral_prompt_sha256'], hashlib.sha256(protocol['neutral_prompt'].encode()).hexdigest())
        self.assertEqual(protocol['neutral_prompt'].count(spec['new_protocol_notice']), 1)
        self.assertEqual(len(protocol['complete_static_grammar']), 11)
        self.assertEqual(spec['profile'], PROFILE)
        self.assertFalse(spec['flags']['native_ready'])


if __name__ == '__main__': unittest.main()
