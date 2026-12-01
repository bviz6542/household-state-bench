"""V6 recipe/resource contracts; these checks are not native execution proof."""
import json
from pathlib import Path
import unittest

from household_state_bench import dinner_recipe_v5 as v5
from household_state_bench import dinner_recipe_v6 as recipe

ROOT = Path(__file__).resolve().parents[1]
AUTHORING = ROOT/'benchmark/scenarios/dinner_preparation_v6'
PACKAGED = ROOT/'src/household_state_bench/data/scenarios/dinner_preparation_v6'


def load(name):
    return json.loads((AUTHORING/name).read_text(encoding='utf-8'))


class DinnerRecipeV6Tests(unittest.TestCase):
    def test_reuses_v5_assets_and_grid_without_relabeling_provenance(self):
        self.assertEqual(recipe.SCENARIO_ID, 'dinner_preparation_v6')
        self.assertEqual(recipe.ASSET_SOURCE_SCENARIO_ID, v5.SCENARIO_ID)
        for name in ('INGREDIENT_IDS', 'TABLE_SETTING_IDS', 'FINAL_DINING_IDS',
                     'LABELS', 'TEMPLATE_KEYS', 'INGREDIENT_OFFSETS',
                     'COLLISION_MARGIN_M', 'ASSET_TERMS'):
            self.assertEqual(getattr(recipe, name), getattr(v5, name))
        self.assertIs(recipe.create_v6_extra_ingredients, v5.create_v5_extra_ingredients)
        self.assertIs(recipe.procedural_food_geometry, v5.procedural_food_geometry)
        manifest = load('external_asset_manifest.json')
        self.assertFalse(manifest['new_food_assets'])
        self.assertFalse(manifest['ingredient_quantity_changed'])
        self.assertFalse(manifest['native_v5_evidence_transferred_to_v6'])
        self.assertEqual(manifest['reused_geometry_native_receipts_identify_source_version'], v5.SCENARIO_ID)

    def test_exact_foods_and_goal_objects_exclude_work_tools(self):
        definition = load('definition.json')
        self.assertEqual(tuple(definition['ingredient_ids']), recipe.INGREDIENT_IDS)
        self.assertEqual(tuple(definition['final_dining_object_ids']), recipe.FINAL_DINING_IDS)
        self.assertEqual(len(definition['task_objects']), definition['task_instance_count'])
        self.assertEqual(definition['task_instance_count'], 13)
        self.assertEqual(definition['final_dining_object_count'], 8)
        goal_ids = {row['id'] for row in definition['task_objects']}
        self.assertEqual(len(goal_ids), 13)
        self.assertTrue({'kitchen_knife', 'ladle', 'cutting_board'}.isdisjoint(goal_ids))
        self.assertEqual(goal_ids, set(recipe.INGREDIENT_IDS + recipe.FINAL_DINING_IDS))

    def test_five_intermediate_stirs_and_separate_final_cooking(self):
        self.assertEqual(recipe.STIR_AFTER_EACH_ADD_SECONDS, 4.)
        self.assertEqual(recipe.EXPECTED_INTERMEDIATE_STIR_COUNT, 5)
        self.assertEqual(recipe.TOTAL_INTERMEDIATE_STIR_SECONDS, 20.)
        self.assertEqual(recipe.FINAL_COOK_SECONDS, recipe.COOK_SECONDS)
        self.assertEqual(recipe.COOK_SECONDS, 25.)
        self.assertTrue(recipe.REQUIRE_HUMAN_STIR)
        goals = {row['id']: row['requires'] for row in load('definition.json')['sub_goals']}
        stir = goals['stir_after_each_add']
        self.assertEqual(tuple(stir['ingredient_ids']), recipe.INGREDIENT_IDS)
        self.assertEqual(stir['completed_stir_count'], 5)
        self.assertEqual(stir['seconds_per_stir'], 4.)
        self.assertEqual(stir['total_intermediate_stir_seconds'], 20.)
        self.assertTrue(stir['one_verified_stir_after_each_actual_add'])
        self.assertTrue(stir['native_motion_evidence_required'])
        final = goals['final_cook_on_stove']
        self.assertTrue(final['all_intermediate_stirs_completed'])
        self.assertFalse(final['overlaps_last_intermediate_stir'])
        self.assertEqual(final['final_cook_seconds'], 25.)
        self.assertEqual(load('definition.json')['authored_processing_times_seconds']['total_stir_and_final_cooking'], 45.)

    def test_shared_supply_override_preserves_private_processing_priorities(self):
        definition = load('definition.json')
        self.assertTrue(recipe.HUMAN_CAN_SUPPLY_INGREDIENTS)
        self.assertTrue(definition['roles']['human_can_supply_ingredients'])
        self.assertTrue(definition['roles']['ingredient_supply_actor_not_success_predicate'])
        variations = load('private/human_variations.json')
        self.assertEqual(variations['policy_count'], len(variations['policies']))
        self.assertEqual(variations['policy_count'], 3)
        for row in variations['policies']:
            override = row['supply_override']
            self.assertEqual(override['action_kind'], 'SUPPLY_INGREDIENT')
            self.assertTrue(override['only_when_no_feasible_processing_ingredient'])
            self.assertTrue(override['before_setting_transport'])
            self.assertTrue(override['requires_available_unclaimed_fridge_ingredient'])
            self.assertTrue(override['does_not_interrupt_current_work_or_tool_ownership'])
            # The conditional override is not a new unconditional priority.
            self.assertNotIn('SUPPLY_INGREDIENT', row['priority_rules'])
            self.assertTrue(row['skip_achieved_or_unavailable'])

    def test_chop_has_real_tool_grasp_and_supported_food_contract(self):
        self.assertTrue(recipe.CHOP_USES_TOOL_GRASP)
        bindings = load('motion_bindings.json')
        chop = next(row for row in bindings['bindings'] if row['work'] == 'CHOP')
        self.assertTrue(chop['source'].endswith('dinner_cooking_motion_v6.py'))
        self.assertIn('set_gripped_chop_pose', chop.get('symbols', chop.get('proposed_symbols', [])))
        self.assertFalse(chop['knife_is_goal_object'])
        self.assertFalse(chop['food_mesh_cutting'])
        self.assertFalse(chop['native_contact_force'])
        self.assertFalse(bindings['work_tools_counted_in_goal_objects'])
        self.assertIn('released onto supported board', chop['behavior'])

    def test_declarations_do_not_copy_v5_native_or_model_success(self):
        definition = load('definition.json')
        variations = load('private/human_variations.json')
        motion = load('motion_bindings.json')
        if definition['native_runs'] == 0:
            self.assertFalse(definition['native_ready'])
            self.assertEqual(definition['successful_native_reference_runs'], 0)
            self.assertFalse(definition['initial_setting']['new_layout_validated'])
            self.assertFalse(motion['new_native_pose_or_execution_validated'])
            self.assertEqual(motion['evidence'], [])
        if variations['native_runs'] == 0:
            self.assertEqual(variations['native_evidence'], [])
            for row in variations['policies']:
                self.assertFalse(row['executed'])
                self.assertEqual(row['native_reference_runs'], 0)
        protocol = definition['model_evaluation']
        self.assertFalse(protocol['v5_protocol_reusable_without_review'])
        self.assertEqual(len(protocol['expected_actions']), 14)
        self.assertEqual(protocol['expected_static_robot_action_count'], 14)
        if definition['model_runs'] == 0:
            self.assertEqual(protocol['status'], 'NOT_IMPLEMENTED_FOR_V6')
            self.assertTrue(protocol['native_scripted_reference_only'])
            self.assertFalse((AUTHORING/'inference_protocol.json').exists())

    def test_packaged_json_is_exact_and_new_version_is_separate(self):
        files = {path.relative_to(AUTHORING).as_posix() for path in AUTHORING.rglob('*.json')}
        self.assertEqual(files, {'definition.json', 'checklist.json', 'motion_bindings.json',
                                 'external_asset_manifest.json', 'private/human_variations.json'})
        for name in files:
            self.assertEqual((AUTHORING/name).read_bytes(), (PACKAGED/name).read_bytes(), name)
        old = json.loads((ROOT/'benchmark/scenarios/dinner_preparation_v5/definition.json').read_text(encoding='utf-8'))
        self.assertEqual(old['scenario_id'], v5.SCENARIO_ID)
        self.assertNotIn('stir_after_each_add', old['authored_processing_times_seconds'])
        self.assertEqual(old['authored_processing_times_seconds']['cook_after_all_adds'], 25.)


if __name__ == '__main__':
    unittest.main()
