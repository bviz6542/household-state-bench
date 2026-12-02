"""V8 bowl/portion/shared-postcook contracts; all evidence is synthetic CPU data."""
from copy import deepcopy
import unittest

from household_state_bench.dinner_workflow import DinnerConfig, DinnerWorkflow, SERVING_BOWLS, STIR_EVIDENCE_FIELDS, WorkflowError


FOODS = ('tomato_a', 'tomato_b', 'potato', 'carrot', 'onion')


def make(*, storage=False, bind=True, advance=True):
    config = DinnerConfig(ingredients=FOODS, cook_seconds=1., require_human_stir=True,
        chop_uses_tool_grasp=True, require_postcook_cleanup=True, serve_in_bowls=True,
        shared_postcook_tasks=True, portion_seconds=12.)
    initial = {k: 'pot' for k in FOODS}
    initial.update({k: 'dining_table' for k in config.table_settings})
    flow = DinnerWorkflow(config, initial_locations=initial, auto_human=False)
    flow.bind_native_ids({k: i+1000 for i, k in enumerate(flow.locations)})
    flow.bind_chopping_tool(1090)
    flow.bind_cleanup_tools({'kitchen_knife': 1090, 'cutting_board': 1091})
    if bind:
        flow.bind_serving_bowls(dict(zip(SERVING_BOWLS, (1092, 1093))), ladle_native_id=1094,
            initial_locations=None if storage else dict.fromkeys(SERVING_BOWLS, 'serving_counter'))
    flow.washed.update(FOODS); flow.chopped.update(FOODS); flow.added.update(FOODS)
    if advance:
        flow.tick(0)
        flow.observe_cooking(dict(pot_id='meal_pot', native_object_id=flow._native_ids['meal_pot'],
            on_stove=True, ingredients_retained=True, **{k: True for k in STIR_EVIDENCE_FIELDS}))
        flow.tick(1.)
    return flow


def packet(flow, key, **fields):
    ids = dict(flow._native_ids, **flow._cleanup_ids, **flow._bowl_ids)
    return dict(object_id=key, native_object_id=ids[key], same_id_verified=True, **fields)


def portion_base(flow):
    return packet(flow, flow.portioning_bowl, actor='human', station='serving_counter', pot_id='meal_pot',
                  pot_native_object_id=flow._native_ids['meal_pot'], ladle_native_object_id=1094)


def observe(flow):
    return dict(portion_base(flow), pot_on_stove=True, ingredients_retained=True, bowl_supported=True,
        bowl_released=True, human_at_station=True, ladle_grasped=True, portion_motion_valid=True)


def filled(flow):
    return dict(portion_base(flow), pot_on_stove=True, ingredients_retained=True, bowl_supported=True,
        bowl_released=True, at_station=True, portion_motion_verified=True, native_fill_observed=True,
        ladle_released=True, hands_free=True, native_dip_count=2, native_pour_count=2)


def finish_move(flow, move):
    key, actor = move.object_id, move.actor
    if flow._held[key] is None:
        flow.ack_grasp(key, actor, packet(flow, key, actor=actor, grasp_verified=True, source_container_open_at_pick=True))
    flow.finish_transport(move.transport_id, native_evidence=packet(flow, key, actor=actor, observed=True,
        destination=move.destination, arrived=True, released=True, supported=True, source_container_closed=True, native_fill_observed=True))


def fill_one(flow, key):
    flow.start_portion(key)
    flow.observe_portion(observe(flow)); flow.tick(12.)
    flow.finish_portion(filled(flow))


def terminal(flow):
    targets = (*flow.config.table_settings, *SERVING_BOWLS)
    return dict(observed=True, native_object_ids=dict(flow._native_ids), washed_ids=list(FOODS), added_ids=list(FOODS),
        dining_support=dict.fromkeys(targets, True), dining_unheld=dict.fromkeys(targets, True),
        containers_closed={'fridge': True, 'storage': True}, hands_free={'robot': True, 'human': True},
        same_pot_id_verified=True, native_jobs_empty=True, container_claims_empty=True,
        bowl_native_object_ids=dict(flow._bowl_ids), filled_bowl_ids=list(SERVING_BOWLS),
        pot_on_stove_verified=True, pot_native_object_id=flow._native_ids['meal_pot'],
        cleanup_native_object_ids=dict(flow._cleanup_ids), cleanup_support=dict.fromkeys(flow._cleanup_ids, True),
        cleanup_unheld=dict.fromkeys(flow._cleanup_ids, True))


class DinnerBowlWorkflow(unittest.TestCase):
    def test_opt_in_flags_duration_and_conflicting_pot_handoff_are_validated(self):
        self.assertFalse(DinnerConfig().serve_in_bowls)
        self.assertFalse(DinnerConfig().shared_postcook_tasks)
        for field in ('serve_in_bowls', 'shared_postcook_tasks'):
            for value in (None, 1, 'true'):
                with self.subTest(field=field, value=value), self.assertRaises(WorkflowError):
                    DinnerConfig(**{field: value})
        for value in (0, -1, True, float('nan')):
            with self.subTest(value=value), self.assertRaises(WorkflowError):
                DinnerConfig(portion_seconds=value)
        with self.assertRaises(WorkflowError):
            DinnerConfig(serve_in_bowls=True, require_serving_handoff=True)

    def test_bindings_are_exact_separate_immutable_and_allow_initial_counter(self):
        flow = make(bind=False, advance=False); original = dict(flow._native_ids)
        valid = dict(zip(SERVING_BOWLS, (1092, 1093)))
        for mapping in ({SERVING_BOWLS[0]: 1092}, dict.fromkeys(SERVING_BOWLS, 1092),
                        {SERVING_BOWLS[0]: 1090, SERVING_BOWLS[1]: 1093}):
            with self.subTest(mapping=mapping), self.assertRaises(WorkflowError):
                flow.bind_serving_bowls(mapping, ladle_native_id=1094)
        with self.assertRaises(WorkflowError):
            flow.bind_serving_bowls(valid, ladle_native_id=1092)
        flow.bind_serving_bowls(valid, ladle_native_id=1094, initial_locations=dict.fromkeys(SERVING_BOWLS, 'serving_counter'))
        self.assertEqual(flow._native_ids, original)
        self.assertEqual(len(original), 13); self.assertEqual(len(flow.locations), 17)
        self.assertEqual(flow.filled_bowls, set())
        with self.assertRaises(WorkflowError):
            flow.bind_serving_bowls(valid, ladle_native_id=1094)

    def test_pot_cannot_be_moved_and_empty_bowls_can_be_supplied_by_either_actor(self):
        flow = make(storage=True)
        for actor in ('human', 'robot'):
            with self.assertRaises(WorkflowError):
                flow.start_transport(actor, 'meal_pot', 'dining_table')
        self.assertFalse(any(c['object_id'] == 'meal_pot' for c in flow.robot_tasks()))
        for actor, key in zip(('human', 'robot'), SERVING_BOWLS):
            move = flow.start_transport(actor, key, 'serving_counter')
            with self.assertRaises(WorkflowError):
                flow.start_transport('robot' if actor == 'human' else 'human', key, 'serving_counter')
            finish_move(flow, move)
            self.assertEqual(flow.locations[key], 'serving_counter')

    def test_time_and_each_missing_false_native_fact_cannot_fill_a_bowl(self):
        for field in ('pot_on_stove', 'ingredients_retained', 'bowl_supported', 'bowl_released',
                      'human_at_station', 'ladle_grasped', 'portion_motion_valid', 'same_id_verified'):
            flow = make(); flow.start_portion(SERVING_BOWLS[0])
            flow.observe_portion(observe(flow)); flow.tick(6.)
            bad = observe(flow); bad[field] = False
            if field == 'same_id_verified':
                with self.assertRaises(WorkflowError):
                    flow.observe_portion(bad)
                flow.tick(12.)
            else:
                flow.observe_portion(bad); flow.tick(12.)
            with self.subTest(field=field):
                self.assertEqual(flow.portion_elapsed_seconds, 0.)
                self.assertIsNone(flow.portion_ready); self.assertEqual(flow.filled_bowls, set())
        flow = make(); flow.start_portion(SERVING_BOWLS[0]); flow.tick(12.)
        self.assertIsNone(flow.portion_ready)
        flow.observe_portion(observe(flow)); flow.tick(6.); flow.tick(6.)
        self.assertEqual(flow.portion_elapsed_seconds, 0.)

    def test_portion_ids_are_atomic_and_completion_requires_observed_fill_and_two_cycles(self):
        flow = make(); flow.start_portion(SERVING_BOWLS[0])
        for key in ('native_object_id', 'pot_native_object_id', 'ladle_native_object_id'):
            bad = observe(flow); bad[key] += 1
            with self.subTest(key=key), self.assertRaises(WorkflowError):
                flow.observe_portion(bad)
            self.assertIsNone(flow._portion_observation)
        flow.observe_portion(observe(flow)); flow.tick(12.)
        self.assertIsNotNone(flow.portion_ready); self.assertEqual(flow.filled_bowls, set())
        for key, value in (('native_fill_observed', False), ('ladle_released', False), ('hands_free', False),
                           ('native_dip_count', 1), ('native_pour_count', 1), ('native_dip_count', True)):
            bad = filled(flow); bad[key] = value
            with self.subTest(key=key), self.assertRaises(WorkflowError):
                flow.finish_portion(bad)
            self.assertEqual(flow.filled_bowls, set())
        flow.finish_portion(filled(flow))
        self.assertEqual(flow.filled_bowls, {SERVING_BOWLS[0]})

    def test_portion_claim_is_exclusive_but_other_actor_can_clear_a_tool(self):
        flow = make(); flow.start_portion(SERVING_BOWLS[0])
        with self.assertRaises(WorkflowError):
            flow.start_transport('robot', SERVING_BOWLS[0], 'dining_table')
        with self.assertRaises(WorkflowError):
            flow.start_transport('human', 'kitchen_knife', 'sink')
        finish_move(flow, flow.start_transport('robot', 'cutting_board', 'sink'))
        self.assertEqual(flow.cleanup_done, {'cutting_board'})
        self.assertEqual(flow.portioning_bowl, SERVING_BOWLS[0])

    def test_both_delivery_and_cleanup_role_assignments_reach_same_semantic_goal(self):
        for actors in (('robot', 'human'), ('human', 'robot')):
            flow = make()
            for key, actor in zip(SERVING_BOWLS, actors):
                fill_one(flow, key)
                self.assertTrue(any(c['object_id'] == key for c in flow.robot_tasks()))
                self.assertTrue(any(c['object_id'] == key for c in flow.enabled_human_actions()))
                finish_move(flow, flow.start_transport(actor, key, 'dining_table'))
            for key, actor in zip(('cutting_board', 'kitchen_knife'), actors):
                finish_move(flow, flow.start_transport(actor, key, 'sink'))
            with self.subTest(actors=actors):
                self.assertTrue(flow.meal_served); self.assertTrue(flow.semantic_complete)
                self.assertEqual(flow.locations['meal_pot'], 'pot')
                self.assertTrue(flow.observe_terminal(terminal(flow)))

    def test_filled_delivery_needs_actual_current_fill_and_terminal_needs_stove_and_bowls(self):
        flow = make(); fill_one(flow, SERVING_BOWLS[0])
        move = flow.start_transport('robot', SERVING_BOWLS[0], 'dining_table')
        flow.ack_grasp(move.object_id, 'robot', packet(flow, move.object_id, actor='robot', grasp_verified=True))
        bad = packet(flow, move.object_id, actor='robot', observed=True, arrived=True, released=True,
                     supported=True, destination='dining_table')
        with self.assertRaises(WorkflowError):
            flow.finish_transport(move.transport_id, native_evidence=bad)
        finish_move(flow, move); fill_one(flow, SERVING_BOWLS[1])
        finish_move(flow, flow.start_transport('human', SERVING_BOWLS[1], 'dining_table'))
        for key in flow._cleanup_ids:
            finish_move(flow, flow.start_transport('robot', key, 'sink'))
        valid = terminal(flow)
        for mutate in (lambda e: e.update(pot_on_stove_verified=False), lambda e: e.update(pot_native_object_id=999),
                       lambda e: e.update(filled_bowl_ids=[SERVING_BOWLS[0]]),
                       lambda e: e['dining_support'].update(soup_bowl_1=False),
                       lambda e: e['bowl_native_object_ids'].update(soup_bowl_2=999)):
            bad = deepcopy(valid); mutate(bad)
            self.assertFalse(flow.observe_terminal(bad))
        self.assertTrue(flow.observe_terminal(valid))

    def test_moving_bowl_or_pot_cancels_portion_and_does_not_commit_fill(self):
        for key, where in ((SERVING_BOWLS[0], None), ('meal_pot', 'serving_counter')):
            flow = make(); flow.start_portion(SERVING_BOWLS[0])
            flow.observe_portion(observe(flow)); flow.tick(6.)
            flow.update_locations({key: where})
            self.assertIsNone(flow.portioning_bowl); self.assertEqual(flow.filled_bowls, set())
            self.assertIsNone(flow._claims[SERVING_BOWLS[0]])
            self.assertEqual(flow.private_audit_log()['events'][-1]['type'], 'portion_cancelled')

    def test_claimed_bowl_cannot_count_as_released_while_actually_held(self):
        flow = make(); key = SERVING_BOWLS[0]; flow.start_portion(key)
        flow.observe_portion(observe(flow)); flow.tick(12.)
        flow.ack_grasp(key, 'human', packet(flow, key, actor='human', grasp_verified=True))
        with self.assertRaises(WorkflowError):
            flow.finish_portion(filled(flow))
        self.assertEqual(flow.filled_bowls, set())
        flow.observe_portion(observe(flow)); flow.tick(1.)
        self.assertIsNone(flow.portion_ready)


if __name__ == '__main__':
    unittest.main()
