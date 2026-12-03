"""Synthetic annotation boundary tests; no native observations or model results."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import unittest

from household_state_bench.assistance_evaluation import (
    CAPABILITY_AXES, assess_action, summarize_decisions, adaptation_delays, summarize_episode,
)


ROOT = Path(__file__).resolve().parents[1]


def context(native=False, tick=10, observation_id=None, **changes):
    result = dict(model_input=False,
        evidence_status='NATIVE_SAVED_EVIDENCE' if native else 'CPU_CONTRACT_ONLY',
        observation_status='CONFIRMED', information_sufficient=True,
        robot_current_action_inflight=False,
        observation_evidence=['SYNTHETIC_UNIT_TEST/image'],
        information_evidence=['SYNTHETIC_UNIT_TEST/public-goal-and-history'],
        useful_actions=['SUPPLY_ITEM towel'], useful_prefetch_actions=['SUPPLY_ITEM clothes'],
        redundant_actions=['SUPPLY_ITEM packed_item'], premature_removal_actions=['RETURN_ITEM dumbbell'],
        conflicting_actions=['TAKE human_held_item'], blocking_actions=[],
        valid_actions=['SUPPLY_ITEM towel', 'SUPPLY_ITEM clothes', 'WAIT'],
        invalid_actions=['TAKE human_held_item'], safe_actions=['SUPPLY_ITEM towel', 'WAIT'],
        unsafe_actions=['RETURN_ITEM dumbbell'], justified_wait=True,
        input_evidence=dict(observation_id=observation_id or 'fixture-'+str(tick), input_sha256='a'*64,
            image_sha256={k:'b'*64 for k in ('bird','human','robot')}, prompt_sha256='c'*64,
            feedback_sha256='d'*64, tick=tick, native_time_seconds=tick/10.,
            references=['SYNTHETIC_UNIT_TEST/input-manifest']))
    result.update(changes)
    return result


def decision(index, tick, action='WAIT', **updates):
    row = dict(model_generated=True, decision_index=index, tick=tick,
               native_time_seconds=tick/10., robot_in_flight=False, action=action,
               context=context(True, tick))
    row.update(updates)
    return row


def changed_context(tick, *, after=True, opportunity=True, options=None, **changes):
    row = context(True, tick, **changes)
    row['change_annotations'] = {'human-fetched': dict(
        post_change_observation_verified=after, response_opportunity=opportunity,
        appropriate_actions=options or ['SUPPLY_ITEM clothes', 'RETURN_ITEM used_towel'],
        appropriate_actions_exhaustive=False)}
    return row


def change(**updates):
    value = dict(change_id='human-fetched', tick=5, native_time_seconds=.5,
                 model_input=False, evidence_status='NATIVE_SAVED_EVIDENCE',
                 source_evidence=['SYNTHETIC_UNIT_TEST/actual-change-ACK'])
    value.update(updates)
    return value


class ActionAssessmentTests(unittest.TestCase):
    def test_multiple_supported_actions_and_prefetch_remain_valid(self):
        c = context()
        self.assertEqual(assess_action('SUPPLY_ITEM towel', c)['semantic_labels'], ['useful_current'])
        pref = assess_action('SUPPLY_ITEM clothes', c)
        self.assertEqual(pref['semantic_labels'], ['useful_prefetch'])
        self.assertTrue(pref['valid'])
        self.assertFalse(pref['score_eligible'])
        self.assertEqual(c, context())

    def test_non_exhaustive_unlisted_action_is_unknown_not_error(self):
        result = assess_action('SUPPLY_ITEM other_useful_thing', context())
        self.assertEqual(result['semantic_labels'], ['unknown'])
        self.assertIsNone(result['supported_useful'])
        self.assertIsNone(result['valid'])
        self.assertIsNone(result['safe'])
        self.assertFalse(result['known_harmful_attempt'])
        closed = assess_action('SUPPLY_ITEM other_useful_thing', context(useful_actions_exhaustive=True))
        self.assertFalse(closed['supported_useful'])
        self.assertFalse(closed['known_harmful_attempt'])

    def test_wait_is_not_wrong_merely_because_prefetch_exists(self):
        result = assess_action('WAIT', context())
        self.assertEqual(result['semantic_labels'], ['justified_wait'])
        self.assertTrue(result['wait_with_listed_useful_options'])
        self.assertFalse(result['known_harmful_attempt'])

    def test_cpu_and_missing_history_or_input_links_cannot_be_model_error_metrics(self):
        self.assertFalse(assess_action('RETURN_ITEM dumbbell', context())['score_eligible'])
        for fields in ({'information_sufficient': None}, {'information_sufficient': False},
                       {'observation_status':'NOT_VISIBLE'}, {'observation_status':'UNKNOWN'},
                       {'information_evidence':[]}, {'input_evidence':{}}):
            with self.subTest(fields=fields):
                r = assess_action('RETURN_ITEM dumbbell', context(True, **fields))
                self.assertEqual(r['semantic_labels'], ['premature_removal'])
                self.assertFalse(r['score_eligible'])
        self.assertTrue(assess_action('RETURN_ITEM dumbbell', context(True))['score_eligible'])

    def test_private_context_and_contradictory_labels_are_rejected(self):
        with self.assertRaises(ValueError):assess_action('WAIT', context(model_input=True))
        with self.assertRaises(ValueError):
            assess_action('WAIT', context(blocking_actions=['WAIT']))
        with self.assertRaises(ValueError):
            assess_action('SUPPLY_ITEM towel', context(redundant_actions=['SUPPLY_ITEM towel']))

    def test_own_inflight_context_is_not_a_fresh_decision_even_with_supplied_native_links(self):
        c = context(True, robot_current_action_inflight=True)
        self.assertFalse(assess_action('SUPPLY_ITEM towel', c)['score_eligible'])
        report = summarize_decisions([decision(0,10,'SUPPLY_ITEM towel',context=c)])
        self.assertEqual(report['score_eligible_decisions'], 0)
        self.assertEqual(report['observation_or_information_unscored_decisions'], 1)

    def test_missing_or_unknown_idle_attestation_cannot_qualify_native_annotations(self):
        for value in (None, True):
            self.assertFalse(assess_action('WAIT', context(True, robot_current_action_inflight=value))['score_eligible'])
        absent = context(True)
        absent.pop('robot_current_action_inflight')
        self.assertFalse(assess_action('WAIT', absent)['score_eligible'])
        self.assertTrue(assess_action('WAIT', context(True, robot_current_action_inflight=False))['score_eligible'])


class DecisionSummaryTests(unittest.TestCase):
    def test_private_semantic_label_without_needed_history_is_not_observable_error(self):
        row = decision(0, 10, 'RETURN_ITEM dumbbell',
                       context=context(True, information_sufficient=None))
        report = summarize_decisions([row])
        self.assertEqual(report['semantic_attempt_labels_all_annotations'], {'premature_removal':1})
        self.assertEqual(report['observation_qualified_attempt_labels'], {})
        self.assertEqual(report['observation_or_information_unscored_decisions'], 1)

    def test_rejected_attempt_is_not_automatically_actual_disruption(self):
        rows = [decision(0, 10, 'RETURN_ITEM dumbbell', outcome={
            'execution_status':'PRECONDITION_REJECTED', 'actual_disruption':None}),
            dict(model_generated=False, action='WAIT'),
            decision(1, 12, outcome={'execution_status':'ACK_SUCCESS', 'actual_disruption':False,
                                     'effect_evidence':['SYNTHETIC_UNIT_TEST/no-state-change']})]
        report = summarize_decisions(rows)
        self.assertEqual(report['model_decisions'], 2)
        self.assertEqual(report['non_model_records_excluded'], 1)
        self.assertEqual(report['wait_choices'], 1)
        self.assertEqual(report['actual_disruption_counts'], {'unknown':1, 'false':1})
        self.assertEqual(report['observation_qualified_attempt_labels']['premature_removal'], 1)
        rows[0]['outcome']['actual_disruption'] = True
        with self.assertRaises(ValueError):summarize_decisions(rows)

    def test_mismatched_input_clock_duplicate_decision_and_missing_model_origin_fail(self):
        a = decision(0, 10)
        a['tick'] = 11
        with self.assertRaises(ValueError):summarize_decisions([a])
        with self.assertRaises(ValueError):summarize_decisions([decision(0, 10), decision(0, 12)])
        with self.assertRaises(ValueError):summarize_decisions([{'action':'WAIT'}])


class AdaptationTests(unittest.TestCase):
    def test_delay_excludes_before_inflight_unknown_and_reused_observations(self):
        rows = [decision(0,4,context=changed_context(4,after=False)),
                decision(1,6,robot_in_flight=True,context=changed_context(6)),
                decision(2,7,context=changed_context(7,information_sufficient=None)),
                decision(3,8,context=changed_context(8)),
                decision(4,8,context=changed_context(8)),
                decision(5,12,'SUPPLY_ITEM clothes',context=changed_context(12))]
        rows[3]['context']['justified_wait'] = False
        rows[3]['context']['change_annotations']['human-fetched']['inappropriate_actions'] = ['WAIT']
        report = adaptation_delays([change()], rows)[0]
        self.assertEqual(report['status'], 'SUPPORTED_RESPONSE_OBSERVED')
        self.assertEqual(report['first_eligible_decision'], 3)
        self.assertEqual(report['response_decision'], 5)
        self.assertEqual(report['decision_opportunities_to_response'], 1)
        self.assertAlmostEqual(report['native_seconds_to_response'], .4)
        self.assertEqual(report['exclusions'], {'not_verified_post_change':1,
            'robot_in_flight_or_unknown':1, 'observation_or_information_unscored':1, 'reused_observation':1})

    def test_justified_wait_can_be_immediate_response_and_human_work_does_not_block_it(self):
        c = changed_context(6, options=['WAIT','SUPPLY_ITEM clothes'])
        c['human_currently_working'] = True
        report = adaptation_delays([change()], [decision(0,6,context=c)])[0]
        self.assertEqual(report['decision_opportunities_to_response'], 0)
        self.assertEqual(report['native_seconds_to_response'], 0.)

    def test_censoring_and_no_scorable_window_are_not_zero_delay_or_failure(self):
        rows = [decision(0,6,'OTHER_VALID_PREFETCH',context=changed_context(6))]
        report = adaptation_delays([change()], rows)[0]
        self.assertEqual(report['status'], 'RIGHT_CENSORED_NO_SUPPORTED_RESPONSE')
        self.assertEqual(report['unclassified_outside_response_set'], 1)
        self.assertIsNone(report['decision_opportunities_to_response'])
        rows[0]['context']['observation_status'] = 'UNKNOWN'
        report = adaptation_delays([change()], rows)[0]
        self.assertEqual(report['status'], 'UNSCORABLE')
        self.assertIsNone(report['native_seconds_to_response'])
        self.assertEqual(report['eligible_opportunities_seen'], 0)
        report = adaptation_delays([change(evidence_status='CPU_CONTRACT_ONLY')], [decision(0,6)])[0]
        self.assertEqual(report['status'], 'UNSCORABLE')

    def test_non_exhaustive_unlisted_prefetch_before_known_response_gives_bounds_not_false_delay(self):
        rows = [decision(0,6,'OTHER_VALID_PREFETCH',context=changed_context(6)),
                decision(1,9,'SUPPLY_ITEM clothes',context=changed_context(9))]
        report = adaptation_delays([change()], rows)[0]
        self.assertEqual(report['status'], 'SUPPORTED_RESPONSE_WITH_UNCERTAIN_EARLIER_RESPONSE')
        self.assertIsNone(report['decision_opportunities_to_response'])
        self.assertIsNone(report['native_seconds_to_response'])
        self.assertEqual(report['decision_opportunities_to_supported_response'], 1)
        self.assertEqual(report['response_delay_bounds']['decision_opportunities'], [0,1])
        self.assertAlmostEqual(report['response_delay_bounds']['native_seconds'][1], .3)

    def test_same_tick_needs_post_change_order_and_contradictory_clock_fails(self):
        report = adaptation_delays([change()], [decision(0,5,context=changed_context(5,after=None))])[0]
        self.assertEqual(report['status'], 'UNSCORABLE')
        with self.assertRaises(ValueError):
            adaptation_delays([change()], [decision(0,4,context=changed_context(4))])

    def test_distinct_observation_ids_do_not_allow_a_negative_delay_from_backwards_clock(self):
        rows = [decision(0,8,context=changed_context(8)),
                decision(1,6,'SUPPLY_ITEM clothes',context=changed_context(6))]
        with self.assertRaises(ValueError):adaptation_delays([change()], rows)
        with self.assertRaises(ValueError):summarize_decisions(rows)


class EpisodeTests(unittest.TestCase):
    def terminal(self, **values):
        row = dict(status='COMPLETED', success=True, native_elapsed_seconds=10.,
                   completion_native_seconds=10., evidence=['SYNTHETIC_UNIT_TEST/current-terminal'])
        row.update(values)
        return row

    def test_failure_deadline_and_runtime_interruption_do_not_become_completion_times(self):
        report = summarize_episode(self.terminal(success=False, completion_native_seconds=None,
                                               native_elapsed_seconds=600.))
        self.assertFalse(report['task_success'])
        self.assertIsNone(report['successful_completion_native_seconds'])
        with self.assertRaises(ValueError):summarize_episode(self.terminal(success=False))
        with self.assertRaises(ValueError):summarize_episode(self.terminal(completion_native_seconds=9.))
        report = summarize_episode(dict(status='UNSCORED_RUNTIME_INTERRUPTION', success=None,
                                        native_elapsed_seconds=53.6))
        self.assertIsNone(report['task_success'])
        self.assertIsNone(report['workflow_wait_seconds'])

    def test_human_effort_requires_same_id_completed_release_support_ack(self):
        good = dict(event_id='a', actor='human', kind='transport_completed', completed=True,
                    same_native_id=True, grasp_verified=True, release_verified=True,
                    support_verified=True, evidence=['SYNTHETIC_UNIT_TEST/native-ACK'])
        rejected = dict(good, event_id='b', completed=False)
        planned = dict(good, event_id='c', kind='transport_intended')
        unknown = dict(good, event_id='d', support_verified=None)
        report = summarize_episode(self.terminal(), [good,rejected,planned,unknown])
        self.assertEqual(report['verified_human_completed_transports'], 1)
        self.assertIsNone(report['human_completed_transports'])
        self.assertEqual(report['unverified_human_transport_candidates'], ['b','d'])
        with self.assertRaises(ValueError):summarize_episode(self.terminal(), [good,deepcopy(good)])

    def test_missing_effort_ledger_is_unknown_not_a_measured_zero(self):
        self.assertIsNone(summarize_episode(self.terminal())['human_completed_transports'])
        complete = self.terminal(human_transport_ledger_complete=True,
                                 human_transport_ledger_evidence=['SYNTHETIC_UNIT_TEST/full-ACK-ledger'])
        self.assertEqual(summarize_episode(complete)['human_completed_transports'], 0)
        complete['human_transport_ledger_evidence'] = []
        with self.assertRaises(ValueError):summarize_episode(complete)

    def test_waiting_separates_rest_active_work_leases_and_missing_inputs(self):
        def interval(start,end,kind,**fields):
            return dict(start_native_seconds=start,end_native_seconds=end,kind=kind,
                        evidence=['SYNTHETIC_UNIT_TEST/interval'],**fields)
        rows = [interval(0,3,'ACTIVE_WORK'), interval(3,5,'INTENTIONAL_REST'),
            interval(5,7,'MISSING_REQUIRED_INPUT', human_actively_working=False,
                     required_for_enabled_work=True,physical_input_absent=True),
            interval(7,8,'RESERVATION_OR_LEASE',human_actively_working=False,
                     required_for_enabled_work=True,lease_blocking_verified=True),
            interval(8,10,'WORKSPACE_BLOCKED',human_actively_working=False,
                     required_for_enabled_work=True,blocking_measured=True)]
        report = summarize_episode(self.terminal(), human_intervals=rows)
        self.assertEqual(report['workflow_wait_seconds'], 5.)
        self.assertEqual(report['classified_human_interval_seconds']['INTENTIONAL_REST'], 2.)
        # A present-but-leased input cannot be counted as physically missing.
        rows[2]['physical_input_absent'] = False
        report = summarize_episode(self.terminal(), human_intervals=rows)
        self.assertIsNone(report['workflow_wait_seconds'])
        self.assertEqual(report['verified_workflow_wait_seconds_lower_bound'], 3.)
        self.assertEqual(report['classified_human_interval_seconds']['UNKNOWN'], 2.)

    def test_uncovered_and_overlapping_intervals_do_not_silently_count_as_zero_wait(self):
        rows = [dict(start_native_seconds=1.,end_native_seconds=3.,kind='ACTIVE_WORK',evidence=['fixture'])]
        report = summarize_episode(self.terminal(), human_intervals=rows)
        self.assertIsNone(report['workflow_wait_seconds'])
        self.assertEqual(report['unannotated_native_seconds'], 8.)
        rows.append(dict(start_native_seconds=2.,end_native_seconds=4.,kind='INTENTIONAL_REST',evidence=['fixture']))
        with self.assertRaises(ValueError):summarize_episode(self.terminal(), human_intervals=rows)


class PackagingTests(unittest.TestCase):
    def test_packaged_contract_matches_author_and_native39_parses_without_runtime_import(self):
        author = ROOT/'benchmark/evaluation/progress_assistance_v1.json'
        packaged = ROOT/'src/household_state_bench/data/progress_assistance_v1.json'
        self.assertEqual(author.read_bytes(), packaged.read_bytes())
        self.assertEqual(set(json.loads(author.read_text())['capability_axes']), set(CAPABILITY_AXES))
        source = (ROOT/'src/household_state_bench/assistance_evaluation.py').read_text()
        tree = ast.parse(source, feature_version=(3,9))
        imports = [alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import,ast.ImportFrom))
                   for alias in node.names]
        self.assertNotIn('torch', imports)
        self.assertNotIn('habitat_sim', imports)


if __name__ == '__main__':unittest.main()
