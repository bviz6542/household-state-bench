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


class DinnerPerAddStirContracts(unittest.TestCase):
    """v6 opt-in sequencing using synthetic, explicitly non-native attestations."""

    def make_flow(self, *, ingredients=('tomato_a',), auto=False, **overrides):
        config = DinnerConfig(ingredients=ingredients, table_settings=('plate_1',),
                              cook_seconds=25., require_human_stir=True,
                              stir_after_each_add_seconds=4., **overrides)
        flow = DinnerWorkflow(config, auto_human=auto,
                              initial_locations={k: 'chopping_board' for k in ingredients})
        flow.bind_native_ids({k: i+600 for i, k in enumerate(flow.locations)})
        flow.washed.update(ingredients)
        flow.chopped.update(ingredients)
        return flow

    def add(self, flow, key='tomato_a'):
        complete_transport(flow, flow.start_transport('human', key, 'pot'))

    def stir_proof(self, flow):
        return proof(flow, flow.stirring_object, pot_id=flow.config.meal_container,
                     pot_native_object_id=flow._native_ids[flow.config.meal_container],
                     on_stove=True, ingredients_retained=True, **{k: True for k in STIR_EVIDENCE_FIELDS})

    def test_new_features_are_opt_in_and_configuration_is_strict(self):
        default = DinnerConfig()
        self.assertEqual(default.stir_after_each_add_seconds, 0.)
        self.assertFalse(default.human_can_supply_ingredients)
        self.assertFalse(default.chop_uses_tool_grasp)
        for value in (-1., float('nan'), float('inf'), True, None):
            with self.subTest(duration=value), self.assertRaises(WorkflowError):
                DinnerConfig(stir_after_each_add_seconds=value)
        for field in ('human_can_supply_ingredients', 'chop_uses_tool_grasp'):
            for value in (0, 1, None, 'true'):
                with self.subTest(field=field, value=value), self.assertRaises(WorkflowError):
                    DinnerConfig(**{field: value})
        old = make()
        self.assertNotIn('stirring_object', old.snapshot())
        self.assertNotIn('chopping_tool_native_id', old.snapshot())

    def test_each_successful_add_requires_a_short_stir_before_next_human_job(self):
        flow = self.make_flow(ingredients=('tomato_a', 'tomato_b'))
        self.add(flow)
        self.assertEqual(flow.stirring_object, 'tomato_a')
        self.assertEqual(flow.enabled_human_actions(), [])
        with self.assertRaises(WorkflowError):
            flow.start_transport('human', 'tomato_b', 'pot')
        with self.assertRaises(WorkflowError):
            flow.start_transport('human', 'plate_1', 'dining_table')
        self.assertEqual(flow.robot_tasks(), [dict(verb='transport', actor='robot', object_id='plate_1', destination='dining_table')])
        flow.observe_stir(self.stir_proof(flow))
        flow.tick(4.)
        self.assertIsNone(flow.stirring_object)
        self.assertFalse(flow.cooking)
        self.assertEqual(flow.stirred_after_add, {'tomato_a'})
        self.assertFalse(flow._busy_actor('human'))
        self.add(flow, 'tomato_b')
        flow.tick(0)
        self.assertFalse(flow.cooking)
        flow.observe_stir(self.stir_proof(flow))
        flow.tick(4.)
        self.assertFalse(flow.cooking)
        flow.tick(0)
        self.assertTrue(flow.cooking)
        self.assertEqual(flow.cook_elapsed_seconds, 0.)
        events = flow.private_audit_log()['events']
        sequence = [(e['type'], e.get('object_id')) for e in events
                    if e['type'] in ('stir_started', 'stir_finished', 'cooking_started')]
        self.assertEqual(sequence, [('stir_started', 'tomato_a'), ('stir_finished', 'tomato_a'),
                                    ('stir_started', 'tomato_b'), ('stir_finished', 'tomato_b'), ('cooking_started', None)])
        flow.observe_cooking(dict(cooking_proof(flow), **{k: True for k in STIR_EVIDENCE_FIELDS}))
        flow.tick(25.)
        self.assertTrue(flow.meal_ready)

    def test_time_only_missing_or_false_native_stir_evidence_never_finishes(self):
        for field in ('on_stove', 'ingredients_retained', *STIR_EVIDENCE_FIELDS):
            for missing in (False, True):
                flow = self.make_flow()
                self.add(flow)
                flow.observe_stir(self.stir_proof(flow))
                flow.tick(2.)
                bad = self.stir_proof(flow)
                if missing:
                    del bad[field]
                else:
                    bad[field] = False
                flow.observe_stir(bad)
                flow.tick(4.)
                with self.subTest(field=field, missing=missing):
                    self.assertEqual(flow.stir_elapsed_seconds, 0.)
                    self.assertEqual(flow.stirring_object, 'tomato_a')
                    self.assertFalse(flow.cooking)
        flow = self.make_flow()
        self.add(flow)
        flow.tick(20.)
        self.assertEqual(flow.stir_elapsed_seconds, 0.)
        flow.observe_stir(self.stir_proof(flow))
        flow.tick(2.)
        flow.tick(2.)
        self.assertEqual(flow.stir_elapsed_seconds, 0.)

    def test_stir_identity_is_atomic_and_membership_loss_cancels_qualification(self):
        flow = self.make_flow()
        self.add(flow)
        for field in ('object_id', 'native_object_id', 'pot_id', 'pot_native_object_id'):
            bad = self.stir_proof(flow)
            bad[field] = 'wrong' if isinstance(bad[field], str) else bad[field]+1
            with self.subTest(field=field), self.assertRaises(WorkflowError):
                flow.observe_stir(bad)
            self.assertIsNone(flow._stir_observation)
        flow.observe_stir(self.stir_proof(flow))
        flow.tick(2.)
        flow.update_locations({'tomato_a': None})
        self.assertIsNone(flow.stirring_object)
        self.assertEqual(flow.stir_elapsed_seconds, 0.)
        self.assertIsNone(flow._stir_observation)
        self.assertFalse(flow._busy_actor('human'))
        self.assertEqual(flow.private_audit_log()['events'][-1]['type'], 'stir_cancelled')
        flow.update_locations({'tomato_a': 'chopping_board'})
        self.add(flow)
        flow.observe_stir(self.stir_proof(flow))
        flow.tick(4.)
        self.assertIn('tomato_a', flow.stirred_after_add)
        flow.update_locations({'tomato_a': None})
        self.assertNotIn('tomato_a', flow.stirred_after_add)

    def test_five_foods_each_get_add_stir_then_independent_final_cooking(self):
        config = DinnerConfig(ingredients=DinnerHumanStirContracts.INGREDIENTS, wash_seconds=1., chop_seconds=1.,
                              cook_seconds=25., require_human_stir=True, stir_after_each_add_seconds=4.,
                              human_can_supply_ingredients=True)
        flow = DinnerWorkflow(config, private_policy='private_dinner_priority_03')
        flow.bind_native_ids({k: i+700 for i, k in enumerate(flow.locations)})
        for _ in range(300):
            flow.tick(0)
            if not flow._busy_actor('robot') and flow.robot_tasks():
                choices = flow.robot_tasks()
                choice = next((c for c in choices if c['object_id'] == 'meal_pot'), choices[0])
                flow.start_transport(choice['actor'], choice['object_id'], choice['destination'])
            for transport in list(flow.pending_transports.values()):
                complete_transport(flow, transport, retained=transport.actor == 'human'
                                   and transport.destination in ('sink', 'chopping_board'))
            flow.tick(0)
            if flow._active_work():
                observe_work(flow)
            if flow.stirring_object is not None:
                flow.observe_stir(self.stir_proof(flow))
            if flow.cooking:
                flow.observe_cooking(dict(cooking_proof(flow), **{k: True for k in STIR_EVIDENCE_FIELDS}))
            flow.tick(1.)
            if flow.work_ready:
                finish_work(flow)
            if flow.semantic_complete:
                break
        self.assertTrue(flow.semantic_complete)
        self.assertEqual(flow.stirred_after_add, set(config.ingredients))
        self.assertTrue(flow.observe_terminal(native_terminal(flow)))
        events = flow.private_audit_log()['events']
        for key in config.ingredients:
            added = next(i for i, e in enumerate(events) if e['type'] == 'transport_finished'
                         and e['object_id'] == key and e['destination'] == 'pot')
            started = next(i for i, e in enumerate(events) if e['type'] == 'stir_started' and e['object_id'] == key)
            finished = next(i for i, e in enumerate(events) if e['type'] == 'stir_finished' and e['object_id'] == key)
            self.assertLess(added, started)
            self.assertLess(started, finished)
            self.assertAlmostEqual(events[finished]['time_seconds']-events[started]['time_seconds'], 4.)
            self.assertFalse(any(e['type'] in ('wash_started', 'chop_started') or e['type'] == 'transport_requested'
                                 and e['actor'] == 'human' for e in events[started+1:finished]))
        last_stir = max(i for i, e in enumerate(events) if e['type'] == 'stir_finished')
        cook = next(i for i, e in enumerate(events) if e['type'] == 'cooking_started')
        ready = next(i for i, e in enumerate(events) if e['type'] == 'meal_ready')
        self.assertLess(last_stir, cook)
        self.assertAlmostEqual(events[ready]['time_seconds']-events[cook]['time_seconds'], 25.)

    def test_prepared_pot_without_add_stir_history_cannot_skip_v6_stirs(self):
        flow = self.make_flow()
        flow.update_locations({'tomato_a': 'pot'})
        flow.added.add('tomato_a')
        flow.tick(0)
        self.assertFalse(flow.cooking)


class DinnerHumanSupplyContracts(unittest.TestCase):
    def flow(self, policy='private_dinner_priority_01', initial=None, enabled=True):
        flow = DinnerWorkflow(DinnerConfig(human_can_supply_ingredients=enabled),
                              private_policy=policy, initial_locations=initial)
        flow.bind_native_ids({k: i+800 for i, k in enumerate(flow.locations)})
        return flow

    def test_existing_policy01_does_not_wait_when_settings_are_available(self):
        flow = self.flow(enabled=False)
        self.assertEqual(flow.private_next_step()['kind'], 'TRANSPORT_UNCLAIMED_SETTING')
        with self.assertRaises(WorkflowError):
            flow.start_transport('human', 'tomato_a', 'input_counter')

    def test_v6_policies_supply_before_settings_when_no_processing_is_available(self):
        for policy in ('private_dinner_priority_01', 'private_dinner_priority_02', 'private_dinner_priority_03'):
            flow = self.flow(policy)
            self.assertEqual(flow.private_next_step()['kind'], 'SUPPLY_INGREDIENT')
            flow.tick(0)
            transfer = next(iter(flow.pending_transports.values()))
            self.assertEqual((transfer.actor, transfer.source, transfer.destination), ('human', 'fridge', 'input_counter'))
            complete_transport(flow, transfer)
            self.assertIsNone(flow._held[transfer.object_id])
            self.assertEqual(flow.locations[transfer.object_id], 'input_counter')
        self.assertEqual(self.flow(initial={'tomato_a': 'input_counter'}).private_next_step()['kind'], 'WASH_AVAILABLE')

    def test_balanced_policy_keeps_existing_setting_processing_alternation(self):
        flow = self.flow('private_dinner_priority_03', {'tomato_a': 'input_counter'})
        self.assertEqual(flow.private_next_step()['kind'], 'TRANSPORT_UNCLAIMED_SETTING')
        flow.tick(0)
        complete_transport(flow, next(iter(flow.pending_transports.values())))
        self.assertEqual(flow.private_next_step()['kind'], 'WASH_AVAILABLE')

    def test_human_does_other_available_work_when_food_or_fridge_is_claimed(self):
        flow = self.flow()
        flow.claim_container('fridge', 'robot')
        self.assertEqual(flow.private_next_step()['kind'], 'TRANSPORT_UNCLAIMED_SETTING')
        flow = self.flow()
        flow.start_transport('robot', 'tomato_a', 'input_counter')
        choice = flow.private_next_step()
        self.assertEqual(choice['kind'], 'SUPPLY_INGREDIENT')
        self.assertNotEqual(choice['object_id'], 'tomato_a')
        with self.assertRaises(WorkflowError):
            flow.start_transport('human', 'tomato_a', 'input_counter')


class DinnerKnifeGraspContracts(unittest.TestCase):
    def flow(self, station='chopping_board', bind=True):
        flow = DinnerWorkflow(DinnerConfig(ingredients=('tomato_a',), table_settings=('plate_1',),
                                          chop_uses_tool_grasp=True), initial_locations={'tomato_a': station})
        flow.bind_native_ids({k: i+900 for i, k in enumerate(flow.locations)})
        if bind:
            flow.bind_chopping_tool(999)
        if station == 'chopping_board':
            flow.washed.add('tomato_a')
        return flow

    def start(self, flow):
        flow.tick(0)
        flow.ack_grasp('tomato_a', 'human', proof(flow, 'tomato_a', actor='human', grasp_verified=True))

    def transition(self, flow):
        return proof(flow, 'tomato_a', actor='human', station='chopping_board', tool_native_object_id=999,
                     food_released=True, food_supported=True, at_station=True,
                     tool_grasp_verified=True, human_holds_tool=True)

    def observation(self, flow):
        return dict(self.transition(flow), pose_valid=True)

    def finish(self, flow):
        return proof(flow, 'tomato_a', actor='human', station='chopping_board', kind='chop', tool_native_object_id=999,
                     pose_valid=True, work_motion_verified=True, food_released=True, food_supported=True,
                     at_station=True, tool_released=True, hands_free=True)

    def test_knife_is_bound_once_separately_from_goal_native_ids(self):
        flow = self.flow(bind=False)
        before = deepcopy(flow._native_ids)
        for invalid in (-1, True, 900, None):
            with self.subTest(native_id=invalid), self.assertRaises(WorkflowError):
                flow.bind_chopping_tool(invalid)
        flow.bind_chopping_tool(999)
        self.assertEqual(flow._native_ids, before)
        self.assertNotIn(999, flow._native_ids.values())
        with self.assertRaises(WorkflowError):
            flow.bind_chopping_tool(1000)
        unbound = self.flow(bind=False)
        with self.assertRaises(WorkflowError):
            unbound.tick(0)
        self.assertIsNone(unbound._claims['tomato_a'])

    def test_atomic_food_to_real_knife_transition_preserves_human_chop_claim(self):
        flow = self.flow()
        self.start(flow)
        before = deepcopy((flow._held, flow._claims))
        for field in ('food_released', 'food_supported', 'at_station', 'tool_grasp_verified', 'human_holds_tool'):
            bad = self.transition(flow)
            bad[field] = False
            with self.subTest(field=field), self.assertRaises(WorkflowError):
                flow.ack_chop_tool_grasp(bad)
            self.assertEqual((flow._held, flow._claims), before)
        bad = self.transition(flow)
        bad['tool_native_object_id'] = 998
        with self.assertRaises(WorkflowError):
            flow.ack_chop_tool_grasp(bad)
        flow.ack_chop_tool_grasp(self.transition(flow))
        self.assertIsNone(flow._held['tomato_a'])
        self.assertEqual(flow._claims['tomato_a'], {'actor': 'human', 'kind': 'chop'})
        self.assertTrue(flow._chop_tool_held)
        with self.assertRaises(WorkflowError):
            flow.ack_chop_tool_grasp(self.transition(flow))

    def test_food_holding_cannot_count_as_tool_work_and_native_packets_are_fresh(self):
        flow = self.flow()
        self.start(flow)
        with self.assertRaises(WorkflowError):
            flow.observe_work(proof(flow, 'tomato_a', actor='human', station='chopping_board',
                                    pose_valid=True, at_station=True, human_holds=True))
        flow.observe_work(self.observation(flow))
        flow.tick(4.)
        self.assertEqual(flow.chop_elapsed_seconds, 0.)
        flow.ack_chop_tool_grasp(self.transition(flow))
        wrong = self.observation(flow)
        wrong['tool_native_object_id'] = 998
        with self.assertRaises(WorkflowError):
            flow.observe_work(wrong)
        for field in ('pose_valid', 'at_station', 'food_released', 'food_supported', 'tool_grasp_verified', 'human_holds_tool'):
            flow.observe_work(self.observation(flow))
            flow.tick(2.)
            bad = self.observation(flow)
            bad[field] = False
            flow.observe_work(bad)
            flow.tick(4.)
            self.assertIsNone(flow.work_ready)
            self.assertEqual(flow.chop_elapsed_seconds, 0.)
        flow.observe_work(self.observation(flow))
        flow.tick(2.)
        flow.tick(2.)
        self.assertEqual(flow.chop_elapsed_seconds, 0.)

    def test_chop_finishes_only_after_knife_release_empty_hands_and_food_support(self):
        flow = self.flow()
        self.start(flow)
        flow.ack_chop_tool_grasp(self.transition(flow))
        flow.observe_work(self.observation(flow))
        flow.tick(4.)
        self.assertIsNotNone(flow.work_ready)
        for field in ('tool_released', 'hands_free', 'food_released', 'food_supported'):
            bad = self.finish(flow)
            bad[field] = False
            with self.subTest(field=field), self.assertRaises(WorkflowError):
                flow.finish_work(bad)
            self.assertNotIn('tomato_a', flow.chopped)
            self.assertTrue(flow._chop_tool_held)
        flow.finish_work(self.finish(flow))
        self.assertIn('tomato_a', flow.chopped)
        self.assertIsNone(flow._held['tomato_a'])
        self.assertIsNone(flow._claims['tomato_a'])
        self.assertFalse(flow._chop_tool_held)

    def test_board_membership_loss_cancels_tool_work_and_washing_keeps_food_grasp_contract(self):
        flow = self.flow()
        self.start(flow)
        flow.ack_chop_tool_grasp(self.transition(flow))
        flow.update_locations({'tomato_a': 'sink'})
        self.assertIsNone(flow.chopping_object)
        self.assertIsNone(flow._claims['tomato_a'])
        self.assertFalse(flow._chop_tool_held)
        self.assertEqual(flow.private_audit_log()['events'][-1]['type'], 'chop_cancelled')
        wash = self.flow(station='sink')
        wash.tick(0)
        observe_work(wash)
        wash.tick(5.)
        finish_work(wash)
        self.assertIn('tomato_a', wash.washed)
        self.assertFalse(wash._chop_tool_held)


class DinnerServingHandoffCleanupContracts(unittest.TestCase):
    """V7 event/ownership contracts with synthetic adapter packets, not a native run."""

    def cooked(self, *, handoff=True, cleanup=True, bind=True):
        config = DinnerConfig(ingredients=('tomato_a',), table_settings=('plate_1',), cook_seconds=1.,
                              require_human_stir=True, chop_uses_tool_grasp=True,
                              require_serving_handoff=handoff, require_postcook_cleanup=cleanup)
        flow = DinnerWorkflow(config, initial_locations={'tomato_a': 'pot', 'plate_1': 'dining_table'})
        flow.bind_native_ids({k: i+1100 for i, k in enumerate(flow.locations)})
        flow.bind_chopping_tool(1190)
        if cleanup and bind:
            flow.bind_cleanup_tools({'kitchen_knife': 1190, 'cutting_board': 1191})
        flow.washed.add('tomato_a'); flow.chopped.add('tomato_a'); flow.added.add('tomato_a')
        flow.tick(0)
        flow.observe_cooking(dict(cooking_proof(flow), **{k: True for k in STIR_EVIDENCE_FIELDS}))
        flow.tick(1.)
        self.assertTrue(flow.meal_ready)
        return flow

    def packet(self, flow, key, **fields):
        ids = dict(flow._native_ids, **flow._cleanup_ids)
        return dict(object_id=key, native_object_id=ids[key], same_id_verified=True, **fields)

    def finish_move(self, flow, transfer):
        key, actor = transfer.object_id, transfer.actor
        if flow._held[key] is None:
            flow.ack_grasp(key, actor, self.packet(flow, key, actor=actor, grasp_verified=True,
                                                 source_container_open_at_pick=True))
        evidence = self.packet(flow, key, actor=actor,
            observed=True, arrived=True, destination=transfer.destination, released=True, supported=True,
            source_container_closed=True)
        if transfer.destination == 'pot':
            evidence.update(pot_id=flow.config.meal_container,
                            pot_native_object_id=flow._native_ids[flow.config.meal_container], added_to_pot_verified=True)
        flow.finish_transport(transfer.transport_id, native_evidence=evidence)

    def terminal(self, flow):
        evidence = native_terminal(flow)
        evidence.update(serving_handoff_verified=True, serving_handoff_pot_native_id=flow._native_ids['meal_pot'],
                        cleanup_native_object_ids=dict(flow._cleanup_ids),
                        cleanup_support={k: True for k in flow._cleanup_ids}, cleanup_unheld={k: True for k in flow._cleanup_ids})
        return evidence

    def finish_handoff(self, flow):
        flow.tick(0)
        transfer = next(t for t in flow.pending_transports.values() if t.object_id == 'meal_pot')
        self.assertEqual((transfer.actor, transfer.source, transfer.destination), ('human', 'pot', 'serving_counter'))
        self.finish_move(flow, transfer)

    def test_flags_are_strict_and_default_v4_v5_v6_snapshots_do_not_change(self):
        config = DinnerConfig()
        self.assertFalse(config.require_serving_handoff)
        self.assertFalse(config.require_postcook_cleanup)
        for field in ('require_serving_handoff', 'require_postcook_cleanup'):
            for value in (None, 0, 1, 'true'):
                with self.subTest(field=field, value=value), self.assertRaises(WorkflowError):
                    DinnerConfig(**{field: value})
        flow = make()
        self.assertNotIn('handoff_complete', flow.snapshot())
        self.assertNotIn('cleanup_done', flow.snapshot())
        with self.assertRaises(WorkflowError):
            flow.bind_cleanup_tools({'kitchen_knife': 1190, 'cutting_board': 1191})

    def test_cleanup_ids_are_separate_exact_once_and_same_chopping_knife(self):
        flow = self.cooked(bind=False)
        # The fixture has already advanced time; late binding must fail.
        with self.assertRaises(WorkflowError):
            flow.bind_cleanup_tools({'kitchen_knife': 1190, 'cutting_board': 1191})
        config = DinnerConfig(require_postcook_cleanup=True, chop_uses_tool_grasp=True)
        flow = DinnerWorkflow(config)
        goal_ids = {k: i+1200 for i, k in enumerate(flow.locations)}
        flow.bind_native_ids(goal_ids); flow.bind_chopping_tool(1290)
        for mapping in ({'kitchen_knife': 1290}, {'kitchen_knife': 1290, 'cutting_board': 1290},
                        {'kitchen_knife': 1291, 'cutting_board': 1292},
                        {'kitchen_knife': 1290, 'cutting_board': 1200}):
            with self.subTest(mapping=mapping), self.assertRaises(WorkflowError):
                flow.bind_cleanup_tools(mapping)
            self.assertEqual(flow._cleanup_ids, {})
            self.assertEqual(set(flow.locations), set(goal_ids))
        flow.bind_cleanup_tools({'kitchen_knife': 1290, 'cutting_board': 1291})
        self.assertEqual(flow._native_ids, goal_ids)
        self.assertEqual(len(flow._native_ids), 11)
        with self.assertRaises(WorkflowError):
            flow.bind_cleanup_tools({'kitchen_knife': 1290, 'cutting_board': 1291})

    def test_cooked_alone_never_offers_robot_pot_before_actual_handoff_ack(self):
        flow = self.cooked()
        self.assertEqual(flow.private_next_step()['kind'], 'HANDOFF_POT')
        self.assertFalse(any(a['object_id'] == 'meal_pot' for a in flow.robot_tasks()))
        with self.assertRaises(WorkflowError):
            flow.start_transport('robot', 'meal_pot', 'dining_table')
        flow.tick(10.)
        self.assertFalse(flow.handoff_complete)
        self.assertFalse(flow.meal_served)
        transfer = next(iter(flow.pending_transports.values()))
        self.finish_move(flow, transfer)
        self.assertTrue(flow.handoff_complete)
        self.assertFalse(flow.meal_served)
        self.assertEqual(flow.locations['meal_pot'], 'serving_counter')
        self.assertTrue(any(a['object_id'] == 'meal_pot' for a in flow.robot_tasks()))

    def test_handoff_bad_identity_or_no_release_support_is_atomic(self):
        flow = self.cooked(); flow.tick(0)
        transfer = next(iter(flow.pending_transports.values()))
        flow.ack_grasp('meal_pot', 'human', self.packet(flow, 'meal_pot', actor='human', grasp_verified=True))
        valid = self.packet(flow, 'meal_pot', actor='human', observed=True, arrived=True,
                            destination='serving_counter', released=True, supported=True)
        for field, value in (('native_object_id', 99999), ('released', False), ('supported', False), ('arrived', False)):
            bad = dict(valid); bad[field] = value
            with self.subTest(field=field), self.assertRaises(WorkflowError):
                flow.finish_transport(transfer.transport_id, native_evidence=bad)
            self.assertFalse(flow.handoff_complete)
            self.assertFalse(flow.meal_served)
            self.assertEqual(flow._held['meal_pot'], 'human')
        self.finish_move(flow, transfer)
        self.assertEqual(flow.private_audit_log()['events'][-1]['type'], 'meal_handoff_finished')

    def test_human_cleans_actual_tools_while_robot_delivers_same_pot(self):
        flow = self.cooked()
        self.finish_handoff(flow)
        for key, kind in (('kitchen_knife', 'CLEAR_USED_KNIFE'), ('cutting_board', 'CLEAR_USED_BOARD')):
            self.assertEqual(flow.private_next_step()['kind'], kind)
            flow.tick(0)
            human = next(t for t in flow.pending_transports.values() if t.actor == 'human')
            self.assertEqual((human.object_id, human.destination), (key, 'sink'))
            if key == 'kitchen_knife':
                robot = flow.start_transport('robot', 'meal_pot', 'dining_table')
                self.finish_move(flow, robot)
                self.assertTrue(flow.meal_served)
                self.assertFalse(flow.semantic_complete)
            self.finish_move(flow, human)
        self.assertEqual(flow.cleanup_done, {'kitchen_knife', 'cutting_board'})
        self.assertTrue(flow.semantic_complete)
        self.assertEqual(flow._native_ids['meal_pot'], 1102)
        self.assertEqual(len(flow._native_ids), 3)
        self.assertTrue(flow.observe_terminal(self.terminal(flow)))
        self.assertEqual([e['object_id'] for e in flow.private_audit_log()['events'] if e['type'] == 'cleanup_finished'],
                         ['kitchen_knife', 'cutting_board'])

    def test_cleanup_cannot_be_done_by_waiting_early_robot_move_or_wrong_tool(self):
        flow = self.cooked()
        for actor in ('human', 'robot'):
            with self.assertRaises(WorkflowError):
                flow.start_transport(actor, 'kitchen_knife', 'sink')
        self.finish_handoff(flow); flow.tick(0)
        transfer = next(t for t in flow.pending_transports.values() if t.object_id == 'kitchen_knife')
        bad = self.packet(flow, 'kitchen_knife', actor='human', grasp_verified=True)
        bad['native_object_id'] = 1191
        with self.assertRaises(WorkflowError):
            flow.ack_grasp('kitchen_knife', 'human', bad)
        self.assertIsNone(flow._held['kitchen_knife'])
        flow.tick(20.)
        self.assertEqual(flow.cleanup_done, set())
        self.finish_move(flow, transfer)
        flow.update_locations({'kitchen_knife': 'chopping_board'})
        self.assertNotIn('kitchen_knife', flow.cleanup_done)

    def test_current_native_handoff_and_cleanup_terminal_fields_are_required(self):
        flow = self.cooked(); self.finish_handoff(flow)
        self.finish_move(flow, flow.start_transport('robot', 'meal_pot', 'dining_table'))
        for _ in range(2):
            flow.tick(0)
            self.finish_move(flow, next(iter(flow.pending_transports.values())))
        self.assertTrue(flow.semantic_complete)
        self.assertFalse(flow.observe_terminal(native_terminal(flow)))
        valid = self.terminal(flow)
        for mutate in (lambda e: e.update(serving_handoff_verified=False),
                       lambda e: e.update(serving_handoff_pot_native_id=999),
                       lambda e: e['cleanup_native_object_ids'].update(kitchen_knife=999),
                       lambda e: e['cleanup_support'].update(cutting_board=False),
                       lambda e: e['cleanup_unheld'].update(kitchen_knife=False)):
            bad = deepcopy(valid); mutate(bad)
            self.assertFalse(flow.observe_terminal(bad))
        self.assertTrue(flow.observe_terminal(valid))
        flow.update_locations({'cutting_board': 'chopping_board'})
        self.assertFalse(flow.success)

    def test_handoff_only_and_cleanup_only_can_be_enabled_independently(self):
        handoff = self.cooked(cleanup=False)
        self.finish_handoff(handoff)
        self.finish_move(handoff, handoff.start_transport('robot', 'meal_pot', 'dining_table'))
        self.assertTrue(handoff.semantic_complete)
        evidence = native_terminal(handoff)
        evidence.update(serving_handoff_verified=True, serving_handoff_pot_native_id=handoff._native_ids['meal_pot'])
        self.assertTrue(handoff.observe_terminal(evidence))
        cleanup = self.cooked(handoff=False)
        self.assertEqual(cleanup.private_next_step()['kind'], 'CLEAR_USED_KNIFE')
        self.finish_move(cleanup, cleanup.start_transport('robot', 'meal_pot', 'dining_table'))
        for _ in range(2):
            cleanup.tick(0)
            self.finish_move(cleanup, next(iter(cleanup.pending_transports.values())))
        self.assertTrue(cleanup.observe_terminal(self.terminal(cleanup)))

    def test_failed_held_handoff_recovers_same_pot_without_faking_delivery(self):
        flow = self.cooked(); flow.tick(0)
        transfer = next(iter(flow.pending_transports.values()))
        flow.ack_grasp('meal_pot', 'human', self.packet(flow, 'meal_pot', actor='human', grasp_verified=True))
        flow.finish_transport(transfer.transport_id, False,
            native_evidence=self.packet(flow, 'meal_pot', actor='human', observed=True, held_by='human'))
        self.assertEqual(flow.locations['meal_pot'], 'held_human')
        self.assertFalse(flow.handoff_complete)
        self.assertFalse(flow.meal_served)
        self.assertEqual(flow.private_next_step()['kind'], 'HANDOFF_POT')
        flow.tick(0)
        self.finish_move(flow, next(iter(flow.pending_transports.values())))
        self.assertTrue(flow.handoff_complete)
        self.assertFalse(flow.meal_served)

    def test_five_food_sequence_keeps_thirteen_goal_ids_and_requires_handoff_cleanup(self):
        config = DinnerConfig(ingredients=DinnerHumanStirContracts.INGREDIENTS, wash_seconds=1., chop_seconds=1.,
                              cook_seconds=25., require_human_stir=True, stir_after_each_add_seconds=4.,
                              human_can_supply_ingredients=True, require_serving_handoff=True, require_postcook_cleanup=True)
        flow = DinnerWorkflow(config, private_policy='private_dinner_priority_03')
        flow.bind_native_ids({k: i+1300 for i, k in enumerate(flow.locations)})
        task_ids = dict(flow._native_ids)
        flow.bind_cleanup_tools({'kitchen_knife': 1390, 'cutting_board': 1391})
        for _ in range(350):
            flow.tick(0)
            if not flow._busy_actor('robot') and flow.robot_tasks():
                choices = flow.robot_tasks()
                choice = next((c for c in choices if c['object_id'] == 'meal_pot'), choices[0])
                flow.start_transport(choice['actor'], choice['object_id'], choice['destination'])
            for transport in list(flow.pending_transports.values()):
                if transport.actor == 'human' and transport.destination in ('sink', 'chopping_board') and transport.object_id in config.ingredients:
                    complete_transport(flow, transport, retained=True)
                else:
                    self.finish_move(flow, transport)
            flow.tick(0)
            if flow._active_work():
                observe_work(flow)
            if flow.stirring_object is not None:
                flow.observe_stir(DinnerPerAddStirContracts.stir_proof(self, flow))
            if flow.cooking:
                flow.observe_cooking(dict(cooking_proof(flow), **{k: True for k in STIR_EVIDENCE_FIELDS}))
            flow.tick(1.)
            if flow.work_ready:
                finish_work(flow)
            if flow.semantic_complete:
                break
        self.assertEqual(flow._native_ids, task_ids)
        self.assertEqual(len(task_ids), 13)
        self.assertEqual(len(flow.locations), 15)
        self.assertTrue(flow.semantic_complete)
        self.assertTrue(flow.observe_terminal(self.terminal(flow)))
        events = flow.private_audit_log()['events']
        order = [e['type'] for e in events if e['type'] in ('meal_ready', 'meal_handoff_finished', 'cleanup_finished')]
        self.assertEqual(order, ['meal_ready', 'meal_handoff_finished', 'cleanup_finished', 'cleanup_finished'])


if __name__ == '__main__':
    unittest.main()
