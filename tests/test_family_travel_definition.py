"""Family goal/sequence/version boundaries; no native or model execution."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import uuid
import unittest

from household_state_bench.cli import main
from household_state_bench.family_tasks import (
    BAG_MEMBERS, family_public_projection, load_family_definition,
    scenario_directory, validate_family_definition, validate_current_tasks,
    load_adaptive_human_policies, validate_adaptive_human_policies, assert_no_adaptive_policy_leak,
)

ROOT = Path(__file__).resolve().parents[1]


class FamilyDefinitionTests(unittest.TestCase):
    def test_current_inspect_returns_four_bag_workflow_and_legacy_requires_opt_in(self):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(['inspect', '9501']), 0)
        current = json.loads(output.getvalue())
        self.assertEqual(current['scenario_id'], 'family_travel_packing_v2')
        self.assertEqual(len(current['bags']), 4)
        self.assertIsNone(current['options'])
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(['inspect', '9501', '--legacy']), 0)
        legacy = json.loads(output.getvalue())
        self.assertIn('PACK notebooks bin_1', legacy['options'])
        self.assertEqual(legacy['definition_scope'], 'HISTORICAL_FINAL_STATE_SNAPSHOT')

    def test_wrong_bag_or_premature_delivery_or_private_subgoal_is_rejected(self):
        mutations = [
            lambda t: t['bags'][0]['required_item_ids'].__setitem__(0, 'hat'),
            lambda t: t['work_flow']['per_bag'].remove('all_required_items_committed'),
            lambda t: t['work_flow'].__setitem__('supply_alone_is_not_packing', False),
            lambda t: t['work_flow'].__setitem__('bag_order_is_globally_fixed', True),
            lambda t: t['sub_goals'][0].update(human_plan=['SECRET_FUTURE']),
            lambda t: t['work_flow'].update(human_plan=['SECRET_FUTURE']),
            lambda t: t['roles']['human'].__setitem__('seated_pose_native_validated', False),
            lambda t: t.__setitem__('native_ready', True),
            lambda t: t.__setitem__('runtime_implemented', False),
            lambda t: t['initial_setting'].__setitem__('work_table_capacity', 3),
            lambda t: t['initial_setting'].__setitem__('packing_duration_seconds', 6.0),
            lambda t: t['work_flow'].__setitem__('hidden_automatic_bag_swap', True),
            lambda t: t['robot_observation_contract'].__setitem__('image_count', 4),
            lambda t: t['robot_observation_contract'].__setitem__('demo_overlays_are_model_inputs', True),
            lambda t: t['evaluation_plan'].__setitem__('new_Qwen_runs', 1),
            lambda t: t['packing_semantics'].__setitem__('physical_cloth_zipper_or_bag_interior_simulation', True),
            lambda t: t['packing_semantics'].__setitem__('visibility_change_alone_completes_goal', True),
        ]
        for mutate in mutations:
            task = deepcopy(load_family_definition())
            mutate(task)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                validate_family_definition(task)

    def test_public_projection_excludes_authoring_paths_and_hidden_policy(self):
        task = deepcopy(load_family_definition())
        task['private_human_plan'] = ['SECRET_UNSEEN_ORDER']
        task['roles']['human']['selected_variant_id'] = 'SECRET_SELECTED'
        rendered = json.dumps(family_public_projection(task))
        for secret in ('SECRET_UNSEEN_ORDER', 'SECRET_SELECTED', 'private/human_variations.json',
                       'private/adaptive_human_policies.json', 'motion_checklist'):
            self.assertNotIn(secret, rendered)

    def test_every_declared_object_has_exact_model_config_source_and_rights_inventory(self):
        inventory = json.loads((ROOT/'assets/family_travel_packing_v2.json').read_text(encoding='utf-8'))
        rows = {a['id']: a for a in inventory['assets']}
        expected = set(BAG_MEMBERS) | {i for members in BAG_MEMBERS.values() for i in members}
        self.assertEqual(set(rows), expected)
        for key, row in rows.items():
            for field, digest in (('mesh', 'mesh_sha256'), ('object_config', 'config_sha256'), ('source_record', 'source_record_sha256')):
                path = ROOT/row[field]
                self.assertTrue(path.is_file(), key)
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row[digest])
            if key not in BAG_MEMBERS:
                self.assertIn(key, BAG_MEMBERS[row['bag_assignment']])
            self.assertFalse(row['new_four_bag_native_validated'])

    def test_new_task_cannot_be_launched_or_silently_built_as_old_suite(self):
        for args in (['run', '9501'], ['build', '--out', str(ROOT/'build/should-not-exist-family-build')]):
            error = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(error):
                self.assertEqual(main(args), 2)
            self.assertTrue(error.getvalue())
        self.assertFalse((ROOT/'build/should-not-exist-family-build').exists())

    def test_active_catalog_reports_new_family_and_retained_other_definitions(self):
        report = validate_current_tasks()
        self.assertEqual([c['case_id'] for c in report['cases']], ['9501','9502','9503','9504','9505'])
        self.assertEqual(report['cases'][0]['physical_objects'], 16)
        self.assertEqual(report['cases'][0]['private_human_declarations']['policies'], 3)
        self.assertFalse(report['cases'][0]['private_human_declarations']['fixed_next_item_order'])
        self.assertEqual(report['cases'][0]['historical_fixed_order_examples']['policies'], 8)
        self.assertFalse(report['cases'][0]['historical_fixed_order_examples']['current_runtime_policy'])
        self.assertTrue(report['cases'][0]['scripted_reference_available'])
        self.assertEqual(report['cases'][0]['human_semantic_actions'], 20)
        self.assertFalse(report['native_ready'])
        self.assertTrue(all(c['definition_status'] == 'HISTORICAL_PENDING_USER_ALIGNMENT' for c in report['cases'][1:]))

    def test_current_three_private_priorities_are_adaptive_and_historical_eight_stay_historical(self):
        catalog = load_adaptive_human_policies()
        self.assertEqual(validate_adaptive_human_policies(catalog)['policies'], 3)
        self.assertEqual({p['bag_priority'][0] for p in catalog['policies']}, {'backpack', 'suitcase', 'toiletry_bag'})
        edits = (
            lambda c: c['policies'][0]['bag_priority'].reverse(),
            lambda c: c['semantics'].update(fixed_hidden_next_item=True),
            lambda c: c['semantics'].update(intent_list_is_actual_execution_log=True),
            lambda c: c['semantics'].update(selected_policy_and_future_actions_are_model_inputs=True),
            lambda c: c.update(native_ready=True),
            lambda c: c.update(evaluation_partition='held_out_test'),
        )
        for edit in edits:
            changed = deepcopy(catalog)
            edit(changed)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                validate_adaptive_human_policies(changed)
        historical = json.loads((scenario_directory()/'private/human_variations.json').read_text(encoding='utf-8'))
        self.assertEqual(historical['catalog_role'], 'historical_fixed_order_authored_examples')
        self.assertIs(historical['runtime_selection_mechanism'], False)
        self.assertEqual(len(historical['policies']), 8)

    def test_current_private_policy_ids_priorities_and_future_captions_are_excluded(self):
        catalog = load_adaptive_human_policies()
        assert_no_adaptive_policy_leak(family_public_projection(), catalog)
        for payload in ({'caption': 'Use '+catalog['policies'][0]['policy_id']},
                        {'nested': {'bag_priority': catalog['policies'][0]['bag_priority']}},
                        {'selected_policy': catalog['policies'][0]}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                assert_no_adaptive_policy_leak(payload, catalog)

    def test_source_implementation_is_separate_from_native_and_model_results(self):
        task = load_family_definition()
        self.assertTrue(task['runtime_implemented'] and task['scripted_reference_available'])
        self.assertEqual(task['validation_status'], 'NATIVE_REFERENCE_VALIDATED_PRIMARY_POLICY')
        self.assertFalse(task['native_ready'])
        self.assertEqual(task['evaluation_plan']['validated_complete_native_reference_runs'], 1)
        self.assertEqual(task['evaluation_plan']['new_Qwen_runs'], 3)
        self.assertEqual(task['evaluation_plan']['new_Qwen_model_calls'], 192)
        self.assertEqual(task['evaluation_plan']['new_Qwen_successes'], 0)
        self.assertEqual(task['evaluation_plan']['new_training_runs'], 0)
        self.assertEqual(task['qwen_pilot_evidence']['scope'], 'THREE_AUTHORED_EXAMPLES_NOT_GENERAL_BENCHMARK')
        summary = scenario_directory()/task['qwen_pilot_evidence']['summary']
        self.assertEqual(summary.read_bytes(), (ROOT/'docs/evidence/family_qwen_pilot_v4/summary.json').read_bytes())
        self.assertEqual(hashlib.sha256(summary.read_bytes()).hexdigest(), task['qwen_pilot_evidence']['summary_sha256'])
        report = validate_family_definition(task)
        self.assertEqual(report['registered_qwen_pilot_evidence']['accepted_runs'], 3)
        self.assertEqual(report['registered_Qwen_model_calls'], 192)
        self.assertTrue(report['model_adapter_evaluated'])
        self.assertFalse(report['models_executed'])  # This validation command makes no model request.
        self.assertEqual(len(task['action_language']['options']), 29)
        self.assertEqual(task['work_flow']['human_semantic_action_counts'],
                         {'SelectBag':4, 'PackItem':12, 'FinishBag':4, 'conditional_Wait':True})

    def test_pending_qwen_mode_can_claim_only_zero_calls_without_an_attached_result(self):
        task = deepcopy(load_family_definition())
        task.pop('qwen_pilot_evidence')
        task['evaluation_plan'].update(new_Qwen_runs=0, new_Qwen_model_calls=0, new_Qwen_successes=0)
        task['action_language'].update(status='EXPERIMENTAL_QWEN_ADAPTER_SOURCE_AVAILABLE_NOT_EVALUATED', options=None)
        report = validate_family_definition(task)
        self.assertFalse(report['model_adapter_evaluated'])
        self.assertEqual(report['registered_Qwen_runs'], 0)
        task['evaluation_plan']['new_Qwen_runs'] = 3
        with self.assertRaises(ValueError):
            validate_family_definition(task)

    def test_baseline_counts_scope_action_catalog_and_summary_binding_fail_closed(self):
        edits = (
            lambda t:t['evaluation_plan'].update(new_Qwen_runs=4),
            lambda t:t['evaluation_plan'].update(new_Qwen_model_calls=191),
            lambda t:t['evaluation_plan'].update(new_Qwen_successes=1),
            lambda t:t['evaluation_plan'].update(new_training_runs=1),
            lambda t:t['evaluation_plan'].update(Qwen_evaluation_scope='GENERAL_BENCHMARK'),
            lambda t:t['qwen_pilot_evidence'].update(summary_sha256='0'*64),
            lambda t:t['qwen_pilot_evidence'].update(summary='../summary.json'),
            lambda t:t['action_language']['options'].pop(),
        )
        for edit in edits:
            task = deepcopy(load_family_definition())
            edit(task)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                validate_family_definition(task)
        task = load_family_definition()
        directory = ROOT/'build/family-qwen-evidence-tests'/uuid.uuid4().hex
        directory.mkdir(parents=True)
        changed = json.loads((scenario_directory()/task['qwen_pilot_evidence']['summary']).read_text(encoding='utf-8'))
        changed['episodes'][0].update(success=True, model_calls=63)
        payload = (json.dumps(changed)+'\n').encode('utf-8')
        (directory/'qwen_pilot_v4_summary.json').write_bytes(payload)
        with self.assertRaises(ValueError):
            validate_family_definition(task, qwen_evidence_root=directory)
        # Rebinding a fabricated result to its own hash cannot replace the
        # accepted original controller summary or manufacture successes.
        task = deepcopy(task)
        task['qwen_pilot_evidence']['summary_sha256'] = hashlib.sha256(payload).hexdigest()
        with self.assertRaises(ValueError):
            validate_family_definition(task, qwen_evidence_root=directory)

    def test_packaged_declarations_match_checkout_including_private_catalog(self):
        packaged = ROOT/'src/household_state_bench/data/scenarios'
        self.assertEqual((ROOT/'benchmark/scenarios/index.json').read_bytes(), (packaged/'index.json').read_bytes())
        for source in scenario_directory().rglob('*.json'):
            self.assertEqual(source.read_bytes(), (packaged/'family_travel_packing_v2'/source.relative_to(scenario_directory())).read_bytes())

    def test_actual_motion_helpers_are_archived_without_claiming_seated_execution(self):
        source = json.loads((ROOT/'vendor/prototypes/family_travel_packing_v1/SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
        self.assertTrue(source['archival_only'])
        self.assertFalse(source['runtime_registration'])
        self.assertEqual(source['source_file_count'], 3)
        for row in source['source_files']:
            payload = (ROOT/row['path']).read_bytes()
            self.assertEqual(len(payload), row['bytes'])
            self.assertEqual(hashlib.sha256(payload).hexdigest(), row['sha256'])
        motion = json.loads((scenario_directory()/'checklist_motion.json').read_text(encoding='utf-8'))
        self.assertTrue(motion['native_motion_ready'])
        self.assertEqual(motion['validation_scope'], 'primary_policy_01 only; authored kinematic transitions; contact/comfort not validated')
        reach = next(row for row in motion['items'] if row['id'] == 'external_native_reach_data')
        self.assertFalse(reach['included_in_git'])


if __name__ == '__main__':
    unittest.main()
