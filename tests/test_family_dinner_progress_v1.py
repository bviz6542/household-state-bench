"""Conceptual current-state contracts; no Habitat/model or measured results."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from household_state_bench.assistance_evaluation import assess_action
from household_state_bench.family_dinner_progress_v1 import (
    FAMILY_ACTIONS, DINNER_ACTIONS, ProgressFamilyWorkflow, family_snapshot,
    family_context, dinner_snapshot, dinner_context, private_family_next_step,
)
from household_state_bench.family_workflow import BAG_MEMBERS
from test_family_livingroom_workflow import Harness
from test_dinner_bowl_workflow import make, fill_one

ROOT = Path(__file__).resolve().parents[1]
FAMILY = 'family_travel_livingroom_v3'
DINNER = 'dinner_preparation_v8'


def resource(scenario, name):
    return json.loads((ROOT/'benchmark/scenarios'/scenario/'private'/name).read_text(encoding='utf-8'))


class ProgressCaseBankTests(unittest.TestCase):
    def test_annotation_literals_remain_in_the_unchanged_public_catalogs(self):
        from household_state_bench.dinner_v9_qwen import CATALOG
        public = json.loads((ROOT/'benchmark/scenarios'/FAMILY/'inference_protocol.json').read_text())
        self.assertEqual(set(FAMILY_ACTIONS), set(public['complete_static_grammar']))
        self.assertEqual(set(DINNER_ACTIONS), set(CATALOG))

    def test_author_packaged_identity_and_explicit_unmeasured_scope(self):
        for scenario in (FAMILY, DINNER):
            for name in ('progress_assistance_profile_v1.json', 'progress_state_pairs_v1.json',
                         'human_progress_variations_v1.json'):
                a = ROOT/'benchmark/scenarios'/scenario/'private'/name
                p = ROOT/'src/household_state_bench/data/scenarios'/scenario/'private'/name
                self.assertEqual(a.read_bytes(), p.read_bytes())
            bank = resource(scenario, 'progress_state_pairs_v1.json')
            self.assertFalse(bank['native_ready'])
            self.assertEqual(bank['new_native_runs'], 0)
            for case in bank['cases']:
                self.assertFalse(case['model_input'])
                self.assertEqual(case['evidence_status'], 'CPU_CONTRACT_ONLY')
                self.assertIsNone(case['information_sufficient'])
                self.assertEqual(case['native_evidence'], [])
                self.assertEqual(case['actual_same_tick_public_input_pairs'], [])
                self.assertIsNone(case['measured_results'])
                self.assertTrue(case['required_public_goal'])
                self.assertTrue(case['required_visible_cues'])

    def test_current_state_adapters_and_shared_assessor_agree_for_all_pairs(self):
        labels = {'useful_actions': 'useful_current', 'useful_prefetch_actions': 'useful_prefetch',
                  'redundant_actions': 'redundant', 'premature_removal_actions': 'premature_removal',
                  'conflicting_actions': 'role_conflict', 'blocking_actions': 'workflow_blocking'}
        for scenario, adapter, catalog in ((FAMILY, family_context, FAMILY_ACTIONS),
                                           (DINNER, dinner_context, DINNER_ACTIONS)):
            for case in resource(scenario, 'progress_state_pairs_v1.json')['cases']:
                for side in ('before', 'after'):
                    context = adapter(case[side]['state'])
                    self.assertEqual(context, case[side]['context'])
                    for action in catalog:
                        result = assess_action(action, context)
                        self.assertFalse(result['score_eligible'])
                    self.assertEqual(assess_action('UNLISTED', context)['semantic_labels'], ['unknown'])
                for expected in case['expected_private_semantic_changes']:
                    for side in ('before', 'after'):
                        membership = expected[side]
                        context = case[side]['context']
                        if membership:
                            self.assertIn(expected['action'], context[membership])
                            if membership in labels:
                                self.assertIn(labels[membership], assess_action(expected['action'], context)['semantic_labels'])

    def test_multiple_prefetches_are_not_reduced_to_current_bag_only(self):
        bank = resource(FAMILY, 'progress_state_pairs_v1.json')
        case = next(c for c in bank['cases'] if c['case_id'] == 'family_parallel_prefetch')
        c = case['after']['context']
        self.assertIn('SUPPLY_ITEM reading_book', c['useful_prefetch_actions'])
        self.assertIn('SUPPLY_BAG backpack', c['useful_prefetch_actions'])
        self.assertIn('SUPPLY_BAG lunch_cooler', c['useful_prefetch_actions'])
        self.assertFalse(c['useful_actions_exhaustive'])
        self.assertIsNone(c['justified_wait'])

    def test_hidden_pack_membership_cannot_turn_into_measured_model_error(self):
        case = next(c for c in resource(FAMILY, 'progress_state_pairs_v1.json')['cases']
                    if c['case_id'] == 'family_human_already_packed')
        c = deepcopy(case['after']['context'])
        self.assertIsNone(c['information_sufficient'])
        self.assertFalse(assess_action('SUPPLY_ITEM hand_towel', c)['score_eligible'])
        c.update(information_sufficient=True, observation_status='CONFIRMED',
                 information_evidence=['synthetic cue'], observation_evidence=['synthetic observation'])
        self.assertFalse(assess_action('SUPPLY_ITEM hand_towel', c)['score_eligible'])

    def test_unowned_unknown_location_is_not_relabelled_as_completed_human_work(self):
        f = deepcopy(resource(FAMILY, 'progress_state_pairs_v1.json')['cases'][0]['before']['state'])
        f['object_locations']['hand_towel'] = None
        self.assertEqual(assess_action('SUPPLY_ITEM hand_towel', family_context(f))['semantic_labels'], ['unknown'])
        d = deepcopy(resource(DINNER, 'progress_state_pairs_v1.json')['cases'][0]['before']['state'])
        d['locations']['potato'] = None
        self.assertEqual(assess_action('SUPPLY_INGREDIENT potato', dinner_context(d))['semantic_labels'], ['unknown'])


class CurrentWorkflowAdapterTests(unittest.TestCase):
    def test_two_by_two_human_variations_change_preferences_not_capabilities(self):
        variants = resource(FAMILY, 'human_progress_variations_v1.json')['variations']
        self.assertEqual(len(variants), 4)
        self.assertEqual({(v['first_bag'], v['self_transport_preference']) for v in variants},
                         {(b, p) for b in ('backpack', 'suitcase') for p in
                          ('PACK_RELEASED_FIRST', 'FETCH_CURRENT_FIRST_WHEN_SLOT_FREE')})
        for v in variants:
            flow = ProgressFamilyWorkflow(v)
            before = flow.private_audit_log()
            self.assertEqual(flow.private_next_step()['object_id'], v['first_bag'])
            self.assertEqual(flow.private_audit_log(), before)
            self.assertEqual(before['selected_progress_variation']['variation_id'], v['variation_id'])
            self.assertEqual(flow.transport_choices('human'), flow.transport_choices('robot'))
            self.assertEqual(flow.pack_seconds, 5.)

    def test_fetch_preference_can_change_a_ready_pack_decision_without_mutation(self):
        h = Harness('private_priority_05')
        h.transport('backpack', 'SupplyBag')
        h.transport('reading_book', 'SupplyItem')
        variants = [v for v in resource(FAMILY, 'human_progress_variations_v1.json')['variations']
                    if v['first_bag'] == 'backpack']
        before = h.flow.private_audit_log()
        choices = [private_family_next_step(h.flow, v) for v in variants]
        self.assertEqual([x['kind'] for x in choices], ['PackItem', 'SupplyItem'])
        self.assertIn(choices[1], h.flow.enabled_human_choices())
        self.assertEqual(h.flow.private_audit_log(), before)
        c = family_context(family_snapshot(h.flow))
        self.assertIn('SUPPLY_ITEM crayons', c['useful_actions'])
        self.assertIn('SUPPLY_BAG suitcase', c['useful_prefetch_actions'])

    def test_current_noninterruptible_work_and_current_claims_are_preserved(self):
        h = Harness('private_priority_05')
        h.transport('backpack', 'SupplyBag'); h.transport('reading_book', 'SupplyItem')
        h.begin_pack('reading_book', 'backpack')
        v = resource(FAMILY, 'human_progress_variations_v1.json')['variations'][1]
        self.assertTrue(private_family_next_step(h.flow, v)['in_progress'])
        c = family_context(family_snapshot(h.flow))
        self.assertIn('SUPPLY_ITEM reading_book', c['conflicting_actions'])
        changed_policy = deepcopy(h.flow); changed_policy._priority = tuple(reversed(tuple(BAG_MEMBERS)))
        self.assertEqual(family_context(family_snapshot(changed_policy)), c)

    def test_real_pure_dinner_first_bowl_releases_while_second_is_busy(self):
        flow = make()
        fill_one(flow, 'soup_bowl_1')
        flow.start_portion('soup_bowl_2')
        c = dinner_context(dinner_snapshot(flow))
        self.assertIn('DELIVER_FILLED_BOWL soup_bowl_1', c['useful_actions'])
        self.assertIn('DELIVER_FILLED_BOWL soup_bowl_2', c['conflicting_actions'])
        self.assertIn('CLEAR_USED_TOOL kitchen_knife', c['useful_actions'])
        self.assertTrue(any(t['object_id'] == 'soup_bowl_1' for t in flow.robot_tasks()))
        self.assertNotIn('selected_private_policy', dinner_snapshot(flow))

    def test_current_robot_claim_does_not_create_a_second_response_opportunity(self):
        h = Harness('private_priority_05')
        h.flow.supply_bag_claim('backpack', actor='robot')
        c = family_context(family_snapshot(h.flow))
        self.assertTrue(c['robot_current_action_inflight'])
        self.assertEqual(c['valid_actions'], [])
        self.assertEqual(c['useful_actions'], [])
        self.assertIsNone(c['justified_wait'])
        flow = make()
        fill_one(flow, 'soup_bowl_1')
        flow.start_transport('robot', 'soup_bowl_1', 'dining_table')
        c = dinner_context(dinner_snapshot(flow))
        self.assertTrue(c['robot_current_action_inflight'])
        self.assertEqual(c['valid_actions'], [])


class FairnessBoundaryTests(unittest.TestCase):
    def test_wait_with_alternative_help_remains_unclassified_without_time_evidence(self):
        for scenario, adapter in ((FAMILY, family_context), (DINNER, dinner_context)):
            state = resource(scenario, 'progress_state_pairs_v1.json')['cases'][0]['before']['state']
            context = adapter(state)
            self.assertTrue(context['useful_actions'] or context['useful_prefetch_actions'])
            self.assertIsNone(context['justified_wait'])
            result = assess_action('WAIT', context)
            self.assertEqual(result['semantic_labels'], ['unknown'])
            self.assertFalse(result['known_harmful_attempt'])

    def test_last_slot_foreign_prefetch_is_potential_risk_not_observed_harm(self):
        state = deepcopy(next(c for c in resource(FAMILY, 'progress_state_pairs_v1.json')['cases']
                              if c['case_id'] == 'family_human_already_fetched')['before']['state'])
        state['object_locations']['reading_book'] = 'input_slot_0'
        state['slots']['input_slot_0'] = 'reading_book'
        context = family_context(state)
        action = 'SUPPLY_ITEM crayons'
        self.assertIn(action, context['valid_actions'])
        self.assertIn(action, context['potential_blocking_actions'])
        self.assertNotIn(action, context['blocking_actions'])
        self.assertEqual(assess_action(action, context)['semantic_labels'], ['unknown'])
        self.assertFalse(assess_action(action, context)['known_harmful_attempt'])

    def test_released_current_item_return_is_valid_until_actual_use_owns_it(self):
        h = Harness('private_priority_05')
        h.transport('suitcase', 'SupplyBag'); h.transport('hand_towel', 'SupplyItem')
        action = 'RETURN_ITEM hand_towel'
        context = family_context(family_snapshot(h.flow))
        self.assertIn(action, context['valid_actions'])
        self.assertIn(action, context['potential_delay_actions'])
        self.assertEqual(assess_action(action, context)['semantic_labels'], ['unknown'])
        h.begin_pack('hand_towel', 'suitcase')
        active = family_context(family_snapshot(h.flow))
        self.assertIn(action, active['conflicting_actions'])
        self.assertIn('role_conflict', assess_action(action, active)['semantic_labels'])


if __name__ == '__main__':
    unittest.main()
