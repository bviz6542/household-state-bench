"""Adaptive dinner contracts with synthetic adapter attestations; no native run."""
import ast
from copy import deepcopy
from pathlib import Path
import unittest

from household_state_bench.dinner_workflow import DinnerConfig, DinnerWorkflow, STIR_EVIDENCE_FIELDS, WorkflowError


def make(policy='private_dinner_priority_01', initial=None):
    flow = DinnerWorkflow(private_policy=policy, initial_locations=initial)
    flow.bind_native_ids({key: i + 100 for i, key in enumerate(flow.locations)})
    return flow


def proof(flow, key, **fields):
    return dict(object_id=key, native_object_id=flow._native_ids[key], same_id_verified=True, **fields)


def complete_transport(flow, transport, *, retained=False):
    key, actor = transport.object_id, transport.actor
    if flow._held[key] is None:
        grasp = proof(flow, key, actor=actor, grasp_verified=True, source_container_open_at_pick=True)
        flow.ack_grasp(key, actor, grasp)
    evidence = proof(flow, key, actor=actor, observed=True, destination=transport.destination,
                     arrived=True, source_container_closed=True)
    if retained:
        evidence.update(human_holds=True, work_location_verified=True)
    else:
        evidence.update(released=True, supported=True)
    if transport.destination == 'pot':
        evidence.update(pot_id=flow.config.meal_container,
                        pot_native_object_id=flow._native_ids[flow.config.meal_container], added_to_pot_verified=True)
    flow.finish_transport(transport.transport_id, actual_location=transport.destination, native_evidence=evidence)


def observe_work(flow, *, pose_valid=True):
    work = flow._active_work()
    if flow._held[work[1]] is None:
        flow.ack_grasp(work[1], 'human', proof(flow, work[1], actor='human', grasp_verified=True))
    flow.observe_work(proof(flow, work[1], actor='human', station=work[2],
                            pose_valid=pose_valid, at_station=True, human_holds=True))


def finish_work(flow):
    work = flow.work_ready
    flow.finish_work(proof(flow, work['object_id'], actor='human', kind=work['kind'], station=work['station'],
                           pose_valid=True, work_motion_verified=True, human_released=True,
                           supported=True, at_station=True, native_clean_state=True))


def cooking_proof(flow, on_stove=True):
    return dict(pot_id=flow.config.meal_container, native_object_id=flow._native_ids[flow.config.meal_container],
                on_stove=on_stove, ingredients_retained=True)


def native_terminal(flow):
    dining = (*flow.config.table_settings, flow.config.meal_container)
    return dict(observed=True, native_object_ids=dict(flow._native_ids), washed_ids=list(flow.config.ingredients),
        added_ids=list(flow.config.ingredients), dining_support={k: True for k in dining},
        dining_unheld={k: True for k in dining}, containers_closed={'fridge': True, 'storage': True},
        hands_free={'robot': True, 'human': True}, same_pot_id_verified=True,
        pot_carried_by_robot=True, native_jobs_empty=True, container_claims_empty=True)


def drive(flow, *, stop_at_cooking=False):
    """Exercise actual pure APIs with synthetic immediate transport ACKs."""
    for _ in range(250):
        flow.tick(0)
        if stop_at_cooking and flow.cooking:
            return
        if not flow._busy_actor('robot'):
            options = flow.robot_tasks()
            if options:
                choice = next((v for v in options if v['object_id'] == 'meal_pot'), options[0])
                flow.start_transport(choice['actor'], choice['object_id'], choice['destination'])
        for transport in list(flow.pending_transports.values()):
            complete_transport(flow, transport, retained=transport.actor == 'human'
                               and transport.destination in ('sink', 'chopping_board'))
        flow.tick(0)
        if stop_at_cooking and flow.cooking:
            return
        if flow._active_work():
            observe_work(flow)
        if flow.cooking:
            flow.observe_cooking(cooking_proof(flow))
        flow.tick(1.)
        if flow.work_ready:
            finish_work(flow)
        if flow.semantic_complete:
            return
    raise AssertionError('Pure synthetic sequence failed to finish')


class DinnerWorkflowContracts(unittest.TestCase):
    def test_defaults_match_actual_v4_foods_and_python39_grammar(self):
        config = DinnerConfig()
        self.assertEqual(config.ingredients, ('tomato_a', 'tomato_b', 'potato'))
        self.assertEqual((config.wash_seconds, config.chop_seconds, config.cook_seconds), (5., 4., 8.))
        ast.parse((Path(__file__).parents[1] / 'src/household_state_bench/dinner_workflow.py').read_text(encoding='utf-8'),
                  feature_version=(3, 9))

    def test_bound_native_ids_and_open_pick_close_are_required_and_bad_ack_is_atomic(self):
        flow = make()
        transfer = flow.start_transport('robot', 'tomato_a', 'input_counter')
        with self.assertRaises(WorkflowError):
            flow.ack_grasp('tomato_a', 'robot', proof(flow, 'tomato_a', actor='robot', grasp_verified=True))
        self.assertIsNone(flow._held['tomato_a'])
        flow.ack_grasp('tomato_a', 'robot', proof(flow, 'tomato_a', actor='robot', grasp_verified=True,
                                                source_container_open_at_pick=True))
        before = deepcopy((flow.locations, flow._held, flow.pending_transports))
        with self.assertRaises(WorkflowError):
            flow.finish_transport(transfer.transport_id, native_evidence=proof(flow, 'tomato_a',
                actor='robot', observed=True, arrived=True, destination='input_counter', released=True, supported=True))
        self.assertEqual(before, (flow.locations, flow._held, flow.pending_transports))
        bad = proof(flow, 'tomato_a', actor='robot', observed=True)
        bad['native_object_id'] += 99
        with self.assertRaises(WorkflowError):
            flow.finish_transport(transfer.transport_id, native_evidence=bad)
        complete_transport(flow, transfer)
        self.assertEqual(flow.locations['tomato_a'], 'input_counter')
        self.assertIsNone(flow._held['tomato_a'])
        with self.assertRaises(KeyError):
            flow.finish_transport(transfer.transport_id, native_evidence=proof(flow, 'tomato_a',
                actor='robot', observed=True, arrived=True, destination='input_counter', released=True, supported=True))

    def test_actor_object_and_container_claims_are_exclusive(self):
        flow = make()
        flow.start_transport('human', 'plate_1', 'dining_table')
        with self.assertRaises(WorkflowError):
            flow.start_transport('robot', 'plate_1', 'dining_table')
        with self.assertRaises(WorkflowError):
            flow.start_transport('human', 'plate_2', 'dining_table')
        self.assertTrue(flow.claim_container('cupboard', 'human'))
        self.assertFalse(flow.claim_container('storage', 'robot'))
        with self.assertRaises(WorkflowError):
            flow.release_container('cupboard', 'human', {'container': 'cupboard', 'actor': 'human'})
        flow.release_container('cupboard', 'human', {'container': 'cupboard', 'actor': 'human', 'closed_verified': True})
        self.assertTrue(flow.claim_container('storage', 'robot'))

    def test_missing_preferred_item_does_not_block_another_arrived_ingredient(self):
        flow = make(initial={'tomato_b': 'input_counter'})
        before = deepcopy(flow.private_audit_log())
        choice = flow.private_next_step()
        self.assertEqual((choice['kind'], choice['object_id']), ('WASH_AVAILABLE', 'tomato_b'))
        self.assertEqual(before, flow.private_audit_log())

    def washed_first_then_arrive_potato(self, policy):
        initial = {'tomato_a': 'sink', **{k: None for k in DinnerConfig().table_settings}}
        flow = make(policy, initial)
        flow.tick(0)
        observe_work(flow)
        flow.tick(5.)
        finish_work(flow)
        complete_transport(flow, flow.start_transport('robot', 'potato', 'input_counter'))
        return flow

    def test_private_policies_change_enabled_order_not_just_logged_names(self):
        one = self.washed_first_then_arrive_potato('private_dinner_priority_01')
        two = self.washed_first_then_arrive_potato('private_dinner_priority_02')
        a, b = one.private_next_step(), two.private_next_step()
        self.assertEqual((a['kind'], a['object_id']), ('CHOP_WASHED', 'tomato_a'))
        self.assertEqual((b['kind'], b['object_id']), ('WASH_AVAILABLE', 'potato'))
        self.assertIsNone(two._held['tomato_a'])

    def test_balanced_policy_alternates_feasible_setting_and_processing(self):
        flow = make('private_dinner_priority_03', {'tomato_a': 'sink'})
        self.assertEqual(flow.private_next_step()['kind'], 'TRANSPORT_UNCLAIMED_SETTING')
        flow.tick(0)
        transfer = next(iter(flow.pending_transports.values()))
        complete_transport(flow, transfer)
        self.assertEqual(flow.private_next_step()['kind'], 'WASH_AVAILABLE')
        flow.tick(0)
        observe_work(flow)
        flow.tick(5.)
        finish_work(flow)
        next_choice = flow.private_next_step()
        self.assertEqual(next_choice['kind'], 'TRANSPORT_UNCLAIMED_SETTING')
        self.assertNotEqual(next_choice['object_id'], transfer.object_id)

    def test_timer_and_pose_alone_never_commit_work_without_native_release_and_clean_state(self):
        flow = make(initial={'tomato_a': 'sink'})
        flow.tick(0)
        flow.tick(20.)
        self.assertEqual(flow.wash_elapsed_seconds, 0.)
        self.assertIsNone(flow.work_ready)
        observe_work(flow)
        flow.tick(5.)
        self.assertIsNotNone(flow.work_ready)
        self.assertNotIn('tomato_a', flow.washed)
        for bad in ({}, proof(flow, 'tomato_a', actor='human', kind='wash', station='sink', pose_valid=True,
                               work_motion_verified=True, human_released=True, supported=True, at_station=True)):
            with self.assertRaises(WorkflowError):
                flow.finish_work(bad)
        self.assertIsNotNone(flow.washing_object)
        finish_work(flow)
        self.assertIn('tomato_a', flow.washed)
        self.assertIsNone(flow._held['tomato_a'])

    def test_work_observation_must_be_fresh_and_invalid_pose_resets_qualified_time(self):
        flow = make(initial={'tomato_a': 'sink'})
        flow.tick(0)
        observe_work(flow)
        flow.tick(2.)
        self.assertEqual(flow.wash_elapsed_seconds, 2.)
        flow.tick(1.)
        self.assertEqual(flow.wash_elapsed_seconds, 0.)
        observe_work(flow, pose_valid=False)
        flow.tick(5.)
        self.assertIsNone(flow.work_ready)

    def test_partial_failed_held_transport_can_recover_only_the_same_native_object(self):
        flow = make()
        t = flow.start_transport('robot', 'tomato_a', 'input_counter')
        flow.ack_grasp('tomato_a', 'robot', proof(flow, 'tomato_a', actor='robot', grasp_verified=True,
                                                source_container_open_at_pick=True))
        flow.finish_transport(t.transport_id, False, native_evidence=proof(flow, 'tomato_a',
            actor='robot', observed=True, held_by='robot'))
        with self.assertRaises(WorkflowError):
            flow.start_transport('robot', 'potato', 'input_counter')
        self.assertEqual([c['object_id'] for c in flow.robot_tasks()], ['tomato_a'])
        complete_transport(flow, flow.start_transport('robot', 'tomato_a', 'input_counter'))
        self.assertEqual(flow.locations['tomato_a'], 'input_counter')

    def test_cooking_requires_current_stove_evidence_and_does_not_force_human_idle(self):
        flow = make()
        drive(flow, stop_at_cooking=True)
        self.assertTrue(flow.cooking)
        flow.observe_cooking(cooking_proof(flow))
        flow.tick(4.)
        self.assertEqual(flow.cook_elapsed_seconds, 4.)
        flow.tick(8.)
        self.assertEqual(flow.cook_elapsed_seconds, 0.)
        self.assertFalse(flow.meal_ready)
        flow.observe_cooking(cooking_proof(flow, on_stove=False))
        flow.tick(8.)
        self.assertFalse(flow.meal_ready)
        flow.observe_cooking(cooking_proof(flow))
        flow.tick(8.)
        self.assertTrue(flow.meal_ready)
        # Early useful table-setting transports were actually selected before
        # all ingredients reached the pot in this synthetic execution.
        events = flow.private_audit_log()['events']
        first_setting = next(i for i,e in enumerate(events) if e['type']=='transport_requested'
                             and e['actor']=='human' and e['object_id'] in flow.config.table_settings)
        cooking = next(i for i,e in enumerate(events) if e['type']=='cooking_started')
        self.assertLess(first_setting, cooking)

    def test_complete_semantic_sequence_needs_current_eight_object_native_terminal_audit(self):
        flow = make()
        drive(flow)
        self.assertTrue(flow.semantic_complete)
        self.assertFalse(flow.success)
        e = native_terminal(flow)
        for mutate in (lambda x:x['dining_support'].update(plate_1=False),
                       lambda x:x['hands_free'].update(human=False),
                       lambda x:x['containers_closed'].update(storage=False),
                       lambda x:x.update(same_pot_id_verified=False),
                       lambda x:x['native_object_ids'].update(meal_pot=99999)):
            bad = deepcopy(e)
            mutate(bad)
            self.assertFalse(flow.observe_terminal(bad))
        self.assertTrue(flow.observe_terminal(e))
        self.assertTrue(flow.success)
        flow.update_locations({'plate_1':'storage'})
        self.assertFalse(flow.success)

    def test_actual_wait_is_an_observation_not_a_private_choice_query(self):
        flow = make(initial={key: None for key in DinnerConfig().ingredients + DinnerConfig().table_settings})
        self.assertEqual(flow.private_next_step()['kind'], 'Wait')
        self.assertEqual(flow.private_audit_log()['events'], [])
        with self.assertRaises(WorkflowError):
            flow.observe_wait(1., 'unavailable', {})
        flow.observe_wait(1., 'unavailable', {'actor':'human','idle_observed':True})
        self.assertEqual(flow.private_audit_log()['events'][-1]['type'], 'human_wait_observed')


class DinnerHumanStirContracts(unittest.TestCase):
    """Synthetic adapter evidence checks; no native hand/tool validation claim."""

    INGREDIENTS = ('tomato_a', 'tomato_b', 'potato', 'carrot', 'onion')

    def prepared_flow(self, require_stir=True):
        # This fixture begins with an already prepared pot so each cooking
        # gate can be exercised independently of the wash/chop API tests.
        config = DinnerConfig(ingredients=self.INGREDIENTS, table_settings=('plate_1',),
                              cook_seconds=25., require_human_stir=require_stir)
        flow = DinnerWorkflow(config, initial_locations={k: 'pot' for k in config.ingredients})
        flow.bind_native_ids({k: i + 500 for i, k in enumerate(flow.locations)})
        flow.washed.update(config.ingredients)
        flow.chopped.update(config.ingredients)
        flow.added.update(config.ingredients)
        flow.tick(0)
        return flow

    def stir_proof(self, flow):
        return dict(cooking_proof(flow), **{k: True for k in STIR_EVIDENCE_FIELDS})

    def test_stir_requirement_is_opt_in_strict_boolean_and_v4_evidence_stays_valid(self):
        self.assertFalse(DinnerConfig().require_human_stir)
        for value in (0, 1, None, 'true'):
            with self.subTest(value=value), self.assertRaises(WorkflowError):
                DinnerConfig(require_human_stir=value)
        flow = self.prepared_flow(require_stir=False)
        started = next(e for e in flow.private_audit_log()['events'] if e['type'] == 'cooking_started')
        self.assertEqual(set(started), {'type', 'time_seconds', 'duration_seconds'})
        self.assertTrue(any(t.actor == 'human' for t in flow.pending_transports.values()))
        flow.observe_cooking(cooking_proof(flow))
        flow.tick(25.)
        self.assertTrue(flow.meal_ready)

    def test_five_ingredients_follow_the_existing_prepare_sequence_before_stirring(self):
        config = DinnerConfig(ingredients=self.INGREDIENTS, cook_seconds=25., require_human_stir=True)
        flow = DinnerWorkflow(config)
        flow.bind_native_ids({k: i + 500 for i, k in enumerate(flow.locations)})
        drive(flow, stop_at_cooking=True)
        self.assertEqual(flow.washed, set(self.INGREDIENTS))
        self.assertEqual(flow.chopped, set(self.INGREDIENTS))
        self.assertEqual(flow.added, set(self.INGREDIENTS))
        self.assertTrue(flow.cooking)
        self.assertFalse(flow.meal_ready)
        self.assertEqual(flow.cook_elapsed_seconds, 0.)
        self.assertTrue(flow._busy_actor('human'))

    def test_human_cannot_reserve_a_setting_while_stirring_but_robot_can_help(self):
        flow = self.prepared_flow()
        self.assertTrue(flow._busy_actor('human'))
        self.assertEqual(flow.enabled_human_actions(), [])
        self.assertEqual(flow.private_next_step(), {'kind': 'Wait', 'reason': 'human_busy'})
        self.assertEqual(flow.pending_transports, {})
        with self.assertRaisesRegex(WorkflowError, 'already reserved or working'):
            flow.start_transport('human', 'plate_1', 'dining_table')
        self.assertEqual([v['object_id'] for v in flow.robot_tasks()], ['plate_1'])
        started = next(e for e in flow.private_audit_log()['events'] if e['type'] == 'cooking_started')
        self.assertEqual((started['actor'], started['visual']), ('human', 'right_hand_ladle_stir_pose'))

    def test_time_pot_only_or_each_missing_stir_fact_cannot_complete_cooking(self):
        flow = self.prepared_flow()
        flow.tick(25.)
        self.assertFalse(flow.meal_ready)
        flow.observe_cooking(cooking_proof(flow))
        flow.tick(25.)
        self.assertEqual(flow.cook_elapsed_seconds, 0.)
        for field in (*STIR_EVIDENCE_FIELDS, 'on_stove', 'ingredients_retained'):
            for value in (None, False):
                flow = self.prepared_flow()
                evidence = self.stir_proof(flow)
                if value is None:
                    del evidence[field]
                else:
                    evidence[field] = value
                flow.observe_cooking(evidence)
                flow.tick(25.)
                with self.subTest(field=field, value=value):
                    self.assertFalse(flow.meal_ready)
                    self.assertEqual(flow.cook_elapsed_seconds, 0.)

    def test_stir_evidence_is_fresh_and_keeps_native_pot_identity_gate(self):
        flow = self.prepared_flow()
        bad = self.stir_proof(flow)
        bad['native_object_id'] += 1
        with self.assertRaisesRegex(WorkflowError, 'identity/actor/station mismatch'):
            flow.observe_cooking(bad)
        self.assertIsNone(flow._cook_observation)
        flow.observe_cooking(self.stir_proof(flow))
        flow.tick(2.)
        self.assertEqual(flow.cook_elapsed_seconds, 2.)
        flow.tick(1.)
        self.assertEqual(flow.cook_elapsed_seconds, 0.)
        self.assertFalse(flow.meal_ready)

    def test_stir_completion_releases_human_scheduling_and_membership_loss_cancels(self):
        flow = self.prepared_flow()
        for _ in range(24):
            flow.observe_cooking(self.stir_proof(flow))
            flow.tick(1.)
            self.assertFalse(flow.meal_ready)
        flow.observe_cooking(self.stir_proof(flow))
        flow.tick(1.)
        self.assertTrue(flow.meal_ready)
        self.assertFalse(flow.cooking)
        self.assertFalse(flow._busy_actor('human'))
        self.assertEqual(flow.pending_transports, {})
        flow.tick(0)
        self.assertEqual([(t.actor, t.object_id) for t in flow.pending_transports.values()], [('human', 'plate_1')])
        cancelled = self.prepared_flow()
        cancelled.observe_cooking(self.stir_proof(cancelled))
        cancelled.tick(2.)
        cancelled.update_locations({'onion': None})
        self.assertFalse(cancelled.cooking)
        self.assertFalse(cancelled._busy_actor('human'))
        self.assertEqual(cancelled.cook_elapsed_seconds, 0.)
        self.assertEqual(cancelled.private_audit_log()['events'][-1]['type'], 'cooking_cancelled')


if __name__ == '__main__':
    unittest.main()
