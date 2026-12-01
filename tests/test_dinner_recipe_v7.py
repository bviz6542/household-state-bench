"""V7 resource invariants, not native gait/grasp/vision success evidence."""
import json
from pathlib import Path
import unittest

from household_state_bench import dinner_recipe_v6 as v6
from household_state_bench import dinner_recipe_v7 as recipe

ROOT = Path(__file__).resolve().parents[1]
AUTHORING = ROOT/'benchmark/scenarios/dinner_preparation_v7'
PACKAGED = ROOT/'src/household_state_bench/data/scenarios/dinner_preparation_v7'


def load(name):
    return json.loads((AUTHORING/name).read_text(encoding='utf-8'))


class DinnerRecipeV7Tests(unittest.TestCase):
    def test_exact_counts_separate_payload_cleanup_and_ladle(self):
        definition = load('definition.json')
        self.assertEqual(recipe.PAYLOAD_OBJECT_COUNT, 13)
        self.assertEqual(recipe.GOAL_OBJECT_COUNT, 15)
        self.assertEqual(recipe.INTERACTABLE_OBJECT_COUNT, 16)
        self.assertEqual(len(set(recipe.INTERACTABLE_OBJECT_IDS)), 16)
        self.assertEqual({row['id'] for row in definition['task_objects']}, set(recipe.GOAL_OBJECT_IDS))
        self.assertEqual(definition['task_instance_count'], 15)
        self.assertEqual(definition['native_id_binding']['payload_native_id_map_count'], 13)
        self.assertTrue(definition['native_id_binding']['cleanup_tools_bound_separately'])
        self.assertTrue(set(recipe.CLEANUP_TOOL_IDS).isdisjoint(recipe.PAYLOAD_OBJECT_IDS))
        self.assertNotIn('ladle', recipe.GOAL_OBJECT_IDS)
        self.assertEqual(definition['supporting_props'][0]['id'], 'ladle')

    def test_v6_foods_assets_grid_and_nonoverlapping_durations_preserved(self):
        for name in ('INGREDIENT_IDS', 'TABLE_SETTING_IDS', 'FINAL_DINING_IDS', 'INGREDIENT_OFFSETS',
                     'COLLISION_MARGIN_M', 'WASH_SECONDS', 'CHOP_SECONDS', 'STIR_AFTER_EACH_ADD_SECONDS',
                     'EXPECTED_INTERMEDIATE_STIR_COUNT', 'TOTAL_INTERMEDIATE_STIR_SECONDS', 'FINAL_COOK_SECONDS'):
            self.assertEqual(getattr(recipe, name), getattr(v6, name))
        self.assertIs(recipe.create_v7_extra_ingredients, v6.create_v6_extra_ingredients)
        times = load('definition.json')['authored_processing_times_seconds']
        self.assertEqual((times['stir_after_each_add'], times['intermediate_stir_count'],
                          times['total_intermediate_stir'], times['cook_after_all_adds_and_stirs']), (4., 5, 20., 25.))

    def test_physical_same_pot_handoff_and_used_tool_cleanup_are_terminal_goals(self):
        definition = load('definition.json')
        goals = {row['id']: row['requires'] for row in definition['sub_goals']}
        self.assertTrue(recipe.REQUIRE_SERVING_HANDOFF)
        self.assertTrue(recipe.REQUIRE_POSTCOOK_CLEANUP)
        handoff = goals['physical_serving_handoff']
        self.assertEqual((handoff['actor'], handoff['pot_id'], handoff['source'], handoff['destination']),
                         ('human', 'meal_pot', 'pot', recipe.FINAL_HANDOFF_STATION))
        for key in ('same_native_instance', 'native_grasp_release_support', 'released_before_robot_pickup', 'persistent_physical_cue'):
            self.assertTrue(handoff[key])
        cleanup = goals['used_tools_cleared']
        self.assertEqual(tuple(cleanup['tool_ids']), recipe.CLEANUP_TOOL_IDS)
        self.assertEqual(cleanup['destination'], recipe.CLEANUP_DESTINATION)
        self.assertEqual(recipe.CLEANUP_DESTINATION, 'sink')
        for key in ('after_cooked_pot_handoff', 'distinct_supported_offsets', 'same_native_used_tools', 'all_released_and_supported'):
            self.assertTrue(cleanup[key])
        self.assertEqual(tuple(goals['dinner_table_ready']['current_on_dining_table_ids']), recipe.FINAL_DINING_IDS)

    def test_actual_rendered_ladle_geometry_required_and_both_actors_walk(self):
        definition = load('definition.json')
        goals = {row['id']: row['requires'] for row in definition['sub_goals']}
        self.assertTrue(recipe.REQUIRE_ACTUAL_LADLE_RENDER_GEOMETRY)
        self.assertTrue(recipe.REQUIRE_BOTH_ACTOR_WALK_MOTION)
        for name in ('stir_after_each_add', 'final_cook_on_stove'):
            self.assertTrue(goals[name]['actual_ladle_render_bowl_com_below_liquid_surface'])
            self.assertTrue(goals[name]['actual_rendered_bowl_inside_pot'])
            self.assertTrue(goals[name]['desired_ik_target_alone_is_not_evidence'])
        bindings = load('motion_bindings.json')['bindings']
        stir = next(row for row in bindings if row['work'] == 'STIR_AFTER_ADD_AND_FINAL_COOK')
        walk = next(row for row in bindings if row['work'] == 'HUMAN_AND_ROBOT_WALK')
        self.assertTrue(stir['source'].endswith('dinner_stir_motion_v7.py'))
        self.assertTrue(walk['source'].endswith('dinner_locomotion_v7.py'))
        self.assertEqual(set(walk['actors']), {'human', 'robot'})
        self.assertFalse(walk['dynamic_balance_or_contact'])

    def test_observation_contract_excludes_ready_progress_and_action_hints(self):
        definition = load('definition.json')
        public = definition['public_observation_contract']
        self.assertEqual(public['image_count'], 3)
        self.assertEqual(public['views'], ['bird', 'human', 'robot'])
        self.assertTrue(public['same_native_tick'])
        self.assertTrue(public['identity_labels_only'])
        self.assertEqual(public['static_goal_ko'], recipe.PUBLIC_GOAL_KO)
        self.assertFalse(recipe.PUBLIC_READINESS_TEXT_ALLOWED)
        self.assertFalse(public['dynamic_ready_progress_action_or_future_captions_allowed'])
        self.assertTrue({'READY', 'meal_ready', 'Cooked'}.issubset(public['forbidden_dynamic_text']))
        self.assertTrue(public['hidden_state_text_not_model_input'])
        self.assertTrue(public['model_input_or_public_video_must_not_use_operator_QA_detail_sources'])
        self.assertFalse(load('motion_bindings.json')['public_video_operator_detail_inset'])

    def test_new_version_does_not_inherit_native_or_model_proof(self):
        definition = load('definition.json')
        motion = load('motion_bindings.json')
        private = load('private/human_variations.json')
        self.assertFalse(load('external_asset_manifest.json')['prior_native_evidence_transferred_to_v7'])
        if definition['native_runs'] == 0:
            self.assertFalse(definition['native_ready'])
            self.assertFalse(motion['native_pose_or_execution_validated'])
            self.assertEqual(motion['evidence'], [])
            self.assertFalse(definition['initial_setting']['new_layout_validated'])
        if private['native_runs'] == 0:
            self.assertEqual(private['native_evidence'], [])
            for row in private['policies']:
                self.assertFalse(row['executed'])
                self.assertEqual(row['native_reference_runs'], 0)
                self.assertEqual(row['handoff_destination'], 'serving_counter')
                self.assertEqual(row['cleanup_destination'], 'sink')
        if definition['model_runs'] == 0:
            protocol = definition['model_evaluation']
            self.assertEqual(protocol['status'], 'NOT_IMPLEMENTED_FOR_V7')
            self.assertTrue(protocol['native_scripted_reference_only'])
            self.assertFalse(protocol['previous_protocol_reusable_without_review'])
            self.assertFalse((AUTHORING/'inference_protocol.json').exists())

    def test_partial_native_audit_does_not_claim_full_readiness_or_three_strategies(self):
        definition = load('definition.json')
        audit = definition.get('independent_json_audit', {})
        if audit.get('status') != 'PARTIAL':
            return
        self.assertLess(audit['passed'], audit['total'])
        self.assertFalse(definition['native_ready'])
        self.assertFalse(definition['physical_contact_validated'])
        self.assertNotEqual(definition['status'], 'NATIVE_REFERENCE_VALIDATED')
        checklist = load('checklist.json')
        self.assertFalse(checklist['native_ready'])
        complete = next(row for row in checklist['checks'] if row['id'] == 'complete_native_reference_and_final_current_state_audit')
        self.assertEqual(complete['status'], 'PENDING')
        private = load('private/human_variations.json')
        self.assertFalse(private['all_declared_policies_executed'])
        self.assertEqual(sum(row['executed'] for row in private['policies']), private['executed_policy_count'])
        self.assertEqual(sum(row['native_reference_runs'] for row in private['policies']),
                         private['successful_native_reference_runs'])
        self.assertEqual(definition['engineering_attempt_count'],
                         definition['successful_native_reference_runs'] + definition['failed_native_reference_attempts'])
        self.assertEqual(load('motion_bindings.json')['independent_json_audit']['status'], 'PARTIAL')
        self.assertFalse(load('external_asset_manifest.json')['native_grasp_motion_validated'])

    def test_scoped_reference_promotion_preserves_original_failure_and_readiness_limits(self):
        definition = load('definition.json')
        if definition['runtime_status'] != 'ONE_POLICY03_NATIVE_REFERENCE_VALIDATED_MODEL_PROTOCOL_PENDING':
            return
        self.assertEqual(definition['status'], 'NATIVE_REFERENCE_VALIDATED')
        self.assertFalse(definition['native_ready'])
        self.assertEqual(definition['model_runs'], 0)
        self.assertFalse(definition['all_declared_human_policies_executed'])
        self.assertEqual(definition['successful_native_reference_runs'], 1)
        self.assertEqual(definition['executed_human_policy_count'], 1)
        audit = definition['independent_json_audit']
        self.assertEqual((audit['status'], audit['passed'], audit['total']), ('PASS', 9, 9))
        history = audit['historical_checker_correction']
        self.assertEqual((history['original_status'], history['original_passed']), ('FAIL', 8))
        self.assertEqual((history['new_status'], history['new_passed']), ('PASS', 9))
        self.assertNotEqual(history['original_receipt'], history['new_receipt'])
        self.assertTrue(history['original_receipt_preserved'])
        self.assertFalse(history['raw_run_modified'])
        self.assertFalse(history['new_native_run_or_strategy_created'])
        self.assertEqual(history['excluded_initial_duplicate_observations'], 1)
        self.assertEqual(history['zero_dt_samples_credited_as_work'], 0)
        self.assertAlmostEqual(history['potato_native_duration_seconds'], 4.)
        self.assertAlmostEqual(history['potato_qualified_workflow_seconds'], 4.)
        video = definition['video_decode']
        self.assertEqual((video['status'], video['decoded_frames'], video['returncode'], video['stderr']),
                         ('PASS', 2631, 0, ''))
        self.assertFalse(video['visual_readability_or_pixel_OCR_validated'])
        motion = load('motion_bindings.json')
        self.assertTrue(motion['native_pose_or_execution_validated'])
        self.assertFalse(motion['three_view_readability_validated'])
        self.assertFalse(motion['physical_contact_validated'])
        assets = load('external_asset_manifest.json')
        self.assertTrue(assets['native_grasp_motion_validated'])
        self.assertFalse(assets['rights_review_complete'])
        checklist = load('checklist.json')
        self.assertEqual(checklist['stage'], 'NATIVE_REFERENCE_VALIDATED')
        self.assertFalse(checklist['native_ready'])
        private = load('private/human_variations.json')
        self.assertEqual([row['variant_id'] for row in private['policies'] if row['executed']],
                         ['private_dinner_priority_03'])
        self.assertEqual(sum(row['native_reference_runs'] for row in private['policies']), 1)

    def test_five_packaged_resources_match_and_historical_version_stays_separate(self):
        names = {path.relative_to(AUTHORING).as_posix() for path in AUTHORING.rglob('*.json')}
        self.assertEqual(names, {'definition.json', 'checklist.json', 'motion_bindings.json',
                                 'external_asset_manifest.json', 'private/human_variations.json'})
        for name in names:
            self.assertEqual((AUTHORING/name).read_bytes(), (PACKAGED/name).read_bytes(), name)
        old = json.loads((ROOT/'benchmark/scenarios/dinner_preparation_v6/definition.json').read_text(encoding='utf-8'))
        self.assertEqual(old['scenario_id'], 'dinner_preparation_v6')
        self.assertEqual(old['task_instance_count'], 13)
        self.assertNotIn('used_tools_cleared', {g['id'] for g in old['sub_goals']})


if __name__ == '__main__':
    unittest.main()
