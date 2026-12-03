"""V8 task boundaries and resource packaging; no native success is implied."""
import json
from pathlib import Path
import unittest

from household_state_bench import dinner_recipe_v7 as v7
from household_state_bench import dinner_recipe_v8 as recipe

ROOT = Path(__file__).resolve().parents[1]
AUTHORING = ROOT/'benchmark/scenarios/dinner_preparation_v8'
PACKAGED = ROOT/'src/household_state_bench/data/scenarios/dinner_preparation_v8'


def load(name):return json.loads((AUTHORING/name).read_text(encoding='utf-8'))


class DinnerRecipeV8Tests(unittest.TestCase):
    def test_ordinary_goal_working_and_native_binding_counts_are_distinct(self):
        definition = load('definition.json')
        self.assertEqual((recipe.PAYLOAD_OBJECT_COUNT, recipe.GOAL_OBJECT_COUNT, recipe.INTERACTABLE_OBJECT_COUNT), (14,16,18))
        self.assertEqual(len(set(recipe.INTERACTABLE_OBJECT_IDS)), 18)
        self.assertEqual({row['id'] for row in definition['task_objects']}, set(recipe.GOAL_OBJECT_IDS))
        self.assertEqual(len(recipe.BASE_RECIPE_BINDING_IDS), 13)
        self.assertIn('meal_pot', recipe.BASE_RECIPE_BINDING_IDS)
        self.assertNotIn('meal_pot', recipe.PAYLOAD_OBJECT_IDS)
        self.assertEqual(tuple(definition['soup_bowl_ids']), ('soup_bowl_1','soup_bowl_2'))
        self.assertTrue(definition['native_id_binding']['soup_bowls_bound_separately'])
        self.assertTrue(definition['native_id_binding']['cleanup_tools_bound_separately'])
        self.assertEqual(len(definition['final_dining_object_ids']), 9)

    def test_pot_stays_on_stove_and_delivery_cleanup_have_no_fixed_actor(self):
        definition = load('definition.json')
        self.assertTrue(recipe.POT_STAYS_ON_STOVE)
        self.assertFalse(recipe.REQUIRE_SERVING_HANDOFF)
        self.assertTrue(recipe.SHARED_BOWL_DELIVERY)
        self.assertTrue(recipe.SHARED_TOOL_CLEANUP)
        self.assertFalse(definition['roles']['pot_transport_allowed'])
        goals = {row['id']:row['requires'] for row in definition['sub_goals']}
        self.assertNotIn('physical_serving_handoff', goals)
        self.assertTrue(goals['finish_cleanly']['current_same_pot_on_stove'])
        self.assertFalse(goals['dinner_table_ready']['fixed_owner_required'])
        self.assertFalse(goals['used_tools_cleared']['fixed_owner_required'])
        self.assertEqual(set(goals['dinner_table_ready']['allowed_delivery_actors']), {'human','robot'})
        self.assertEqual(set(goals['used_tools_cleared']['allowed_actors']), {'human','robot'})
        private = load('private/human_variations.json')
        self.assertFalse(private['scripted_reference_preferences']['success_owner_constraints'])
        self.assertFalse(private['scripted_reference_preferences']['eligibility_mask'])

    def test_two_prepositioned_empty_bowls_require_two_six_second_scoops_each(self):
        definition = load('definition.json')
        self.assertEqual(recipe.INGREDIENT_IDS, v7.INGREDIENT_IDS)
        self.assertEqual(recipe.FINAL_COOK_SECONDS, 25.)
        self.assertEqual(recipe.TOTAL_INTERMEDIATE_STIR_SECONDS, 20.)
        self.assertEqual((recipe.SCOOPS_PER_BOWL,recipe.SECONDS_PER_SCOOP,recipe.PORTION_SECONDS_PER_BOWL,recipe.TOTAL_PORTION_SECONDS), (2,6.,12.,24.))
        initial = definition['initial_setting']
        self.assertEqual(initial['soup_bowls_initial_station'], 'serving_counter')
        self.assertTrue(initial['soup_bowls_initially_empty'])
        self.assertFalse(definition['work_flow']['empty_bowl_fetch_required'])
        for key in recipe.SOUP_BOWL_IDS:
            row = next(o for o in definition['task_objects'] if o['id']==key)
            self.assertEqual(row['initial_fill_fraction'], 0.)
        portion = next(g['requires'] for g in definition['sub_goals'] if g['id']=='two_soup_bowls_portioned')
        self.assertEqual((portion['actual_scoops_per_bowl'],portion['qualified_seconds_per_scoop']), (2,6.))
        self.assertTrue(portion['native_grasp_dip_pour_evidence_required'])
        self.assertTrue(portion['native_bowl_ids_unchanged'])

    def test_new_native_model_and_contact_validation_are_not_inherited(self):
        definition = load('definition.json')
        manifest = load('external_asset_manifest.json')
        self.assertFalse(manifest['prior_native_evidence_transferred_to_v8'])
        self.assertFalse(manifest['external_bowl_meshes_used'])
        self.assertFalse(manifest['physical_contact_validated'])
        self.assertTrue(manifest['native_bowl_and_insert_ids_stable'])
        if definition['native_runs']==0:
            self.assertFalse(definition['native_ready'])
            self.assertFalse(definition['initial_setting']['new_layout_validated'])
            self.assertFalse(load('motion_bindings.json')['native_pose_or_execution_validated'])
            private=load('private/human_variations.json')
            self.assertEqual(private['native_evidence'], [])
            self.assertFalse(any(row['executed'] for row in private['policies']))
        if definition['model_runs']==0:
            self.assertEqual(definition['model_evaluation']['status'], 'NOT_IMPLEMENTED_FOR_V8')
            self.assertFalse(definition['model_evaluation']['previous_protocol_reusable_without_review'])
        self.assertFalse(definition['public_observation_contract']['dynamic_ready_progress_action_or_future_captions_allowed'])

    def test_original_five_and_explicit_private_progress_files_are_packaged(self):
        names={p.relative_to(AUTHORING).as_posix() for p in AUTHORING.rglob('*.json')}
        original={'definition.json','checklist.json','motion_bindings.json','external_asset_manifest.json','private/human_variations.json'}
        progress={'private/human_progress_variations_v1.json','private/progress_assistance_profile_v1.json','private/progress_state_pairs_v1.json'}
        self.assertEqual(names, original | progress)
        self.assertEqual(names - progress, original)
        for name in names:self.assertEqual((AUTHORING/name).read_bytes(),(PACKAGED/name).read_bytes(),name)
        old=json.loads((ROOT/'benchmark/scenarios/dinner_preparation_v7/definition.json').read_text(encoding='utf-8'))
        self.assertIn('meal_pot',old['final_dining_object_ids'])
        self.assertEqual(old['task_instance_count'],15)
        self.assertNotIn('soup_bowl_1',old['payload_object_ids'])

    def test_single_verified_reference_keeps_setup_attempts_roles_and_readiness_separate(self):
        definition=load('definition.json')
        if definition['runtime_status']!='ONE_POLICY03_NATIVE_REFERENCE_VERIFIED_MODEL_PROTOCOL_PENDING':return
        self.assertEqual(definition['status'],'NATIVE_REFERENCE_VALIDATED')
        self.assertFalse(definition['native_ready'])
        self.assertEqual(definition['model_runs'],0)
        self.assertEqual(definition['model_evaluation']['declared_public_action_candidate_count'],17)
        self.assertEqual((definition['engineering_attempt_count'],definition['native_setup_attempt_count'],definition['native_reference_runs']),(6,5,1))
        self.assertEqual(definition['successful_setup_attempt_count']+definition['failed_setup_attempt_count'],5)
        self.assertEqual(definition['successful_native_reference_runs'],1)
        self.assertEqual(definition['failed_native_reference_runs'],0)
        audit=definition['independent_json_audit']
        self.assertEqual((audit['status'],audit['passed'],audit['total']),('PASS',6,6))
        run=definition['native_reference_evidence']
        self.assertEqual((run['source_commit'],run['seed']),('449e3bc',104720002))
        self.assertTrue(run['same_pot_stays_on_stove'])
        self.assertFalse(run['full_run_initial_rest_used'])
        self.assertEqual(run['qualified_seconds_per_bowl'],12.)
        transports=run['observed_shared_transports']
        self.assertTrue(transports['assignments_are_observations_not_fixed_permissions'])
        self.assertEqual({row['actor'] for row in transports['bowl_deliveries']},{'human','robot'})
        self.assertEqual({row['actor'] for row in transports['tool_cleanups']},{'robot'})
        self.assertFalse(definition['roles']['bowl_or_cleanup_fixed_actor_is_success_predicate'])
        private=load('private/human_variations.json')
        self.assertEqual([row['variant_id']for row in private['policies']if row['executed']],['private_dinner_priority_03'])
        self.assertEqual(sum(row['native_reference_runs']for row in private['policies']),1)
        self.assertFalse(private['all_declared_policies_executed'])
        self.assertTrue(load('motion_bindings.json')['native_pose_or_execution_validated'])
        self.assertFalse(load('motion_bindings.json')['three_view_readability_validated'])
        self.assertFalse(load('external_asset_manifest.json')['rights_review_complete'])
        self.assertFalse(load('external_asset_manifest.json')['physical_contact_validated'])
        if definition['video_decode']['status']=='RUNNING':
            self.assertIsNone(definition['video_decode']['decoded_frames'])
            self.assertIsNone(definition['video_decode']['exit_code'])


if __name__=='__main__':unittest.main()
