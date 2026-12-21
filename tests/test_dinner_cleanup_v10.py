"""V10 opt-in cleanup with synthetic ACKs through the existing pure FSM.

These are CPU contracts, not native geometry, model results or observations.
"""
import ast
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from household_state_bench.dinner_cleanup_v10 import (
    PROFILE, PUBLIC_RULE, DinnerPrepCleanupWorkflowV10, cleanup_opportunities,
    verify_cleanup_pickup, workflow_class_for_profile)
from household_state_bench.dinner_recipe_v8 import INGREDIENT_IDS, TABLE_SETTING_IDS
from household_state_bench.dinner_v9_qwen import DinnerV9Dispatcher
from household_state_bench.dinner_workflow import (
    DinnerConfig, DinnerWorkflow, STIR_EVIDENCE_FIELDS, WorkflowError)

ROOT = Path(__file__).resolve().parents[1]


def make(kind=DinnerPrepCleanupWorkflowV10):
    config = DinnerConfig(ingredients=INGREDIENT_IDS, table_settings=TABLE_SETTING_IDS,
        wash_seconds=5., chop_seconds=4., cook_seconds=25., require_human_stir=True,
        stir_after_each_add_seconds=4., human_can_supply_ingredients=True,
        chop_uses_tool_grasp=True, require_postcook_cleanup=True, serve_in_bowls=True,
        shared_postcook_tasks=True, portion_seconds=12.)
    flow = kind(config, auto_human=False)
    flow.bind_native_ids({key: i + 1000 for i, key in enumerate(flow.locations)})
    flow.bind_chopping_tool(1090)
    flow.bind_cleanup_tools(dict(kitchen_knife=1090, cutting_board=1091))
    flow.bind_serving_bowls(dict(soup_bowl_1=1092, soup_bowl_2=1093), ladle_native_id=1094,
                            initial_locations=dict(soup_bowl_1='serving_counter', soup_bowl_2='serving_counter'))
    return flow


def packet(flow, key, **data):
    ids = dict(flow._native_ids, **flow._cleanup_ids, **flow._bowl_ids)
    return dict(object_id=key, native_object_id=ids[key], same_id_verified=True, **data)


def move(flow, actor, key, destination, *, retained=False):
    transfer = flow.start_transport(actor, key, destination)
    flow.ack_grasp(key, actor, packet(flow, key, actor=actor, grasp_verified=True,
                                    source_container_open_at_pick=True))
    proof = packet(flow, key, actor=actor, observed=True, destination=destination,
                   arrived=True, source_container_closed=True, released=True, supported=True)
    if retained:
        proof.update(human_holds=True, work_location_verified=True)
    if destination == 'pot':
        proof.update(pot_id='meal_pot', pot_native_object_id=flow._native_ids['meal_pot'],
                     added_to_pot_verified=True)
    flow.finish_transport(transfer.transport_id, native_evidence=proof)


def prepare(flow, key, *, stop_before_chop_release=False):
    move(flow, 'robot', key, 'input_counter')
    move(flow, 'human', key, 'sink', retained=True)
    flow._start_work('wash', key)
    flow.observe_work(packet(flow, key, actor='human', station='sink',
                            pose_valid=True, at_station=True, human_holds=True))
    flow.tick(5.)
    flow.finish_work(packet(flow, key, actor='human', kind='wash', station='sink',
        pose_valid=True, work_motion_verified=True, human_released=True,
        supported=True, at_station=True, native_clean_state=True))
    move(flow, 'human', key, 'chopping_board', retained=True)
    flow._start_work('chop', key)
    chopping = dict(actor='human', station='chopping_board', tool_native_object_id=1090,
                    food_released=True, food_supported=True, at_station=True,
                    tool_grasp_verified=True, human_holds_tool=True)
    flow.ack_chop_tool_grasp(packet(flow, key, **chopping))
    flow.observe_work(packet(flow, key, pose_valid=True, **chopping))
    flow.tick(4.)
    if stop_before_chop_release:
        return
    finish_chop(flow, key)
    add(flow, key)


def finish_chop(flow, key):
    flow.finish_work(packet(flow, key, actor='human', kind='chop', station='chopping_board',
        tool_native_object_id=1090, pose_valid=True, work_motion_verified=True,
        food_released=True, food_supported=True, at_station=True,
        tool_released=True, hands_free=True))


def add(flow, key):
    move(flow, 'human', key, 'pot')
    flow.observe_stir(packet(flow, key, pot_id='meal_pot',
        pot_native_object_id=flow._native_ids['meal_pot'], on_stove=True,
        ingredients_retained=True, **dict.fromkeys(STIR_EVIDENCE_FIELDS, True)))
    flow.tick(4.)


def prepared(kind=DinnerPrepCleanupWorkflowV10):
    flow = make(kind)
    for key in INGREDIENT_IDS:
        prepare(flow, key)
    flow.tick(0)
    return flow


def accepted_clear(flow, key, **overrides):
    dispatcher = DinnerV9Dispatcher(flow)
    args = dict(tick=0, native_time_seconds=flow.time_seconds,
                actual_locations=dict(flow.locations), native_held_object=lambda actor: None,
                native_at_source=lambda key, source: True, moving_object_ids=())
    args.update(overrides)
    return dispatcher.dispatch('CLEAR_USED_TOOL ' + key, **args)


class DinnerCleanupV10Tests(unittest.TestCase):
    def test_last_chop_timer_alone_or_last_release_without_add_never_opens_cleanup(self):
        flow = make()
        for key in INGREDIENT_IDS[:-1]:
            prepare(flow, key)
        last = INGREDIENT_IDS[-1]
        prepare(flow, last, stop_before_chop_release=True)
        self.assertIsNotNone(flow.work_ready)
        self.assertTrue(flow._chop_tool_held)
        self.assertFalse(flow.cleanup_stage_ready())
        self.assertFalse(cleanup_opportunities(flow))
        self.assertEqual(accepted_clear(flow, 'cutting_board')['status'], 'REJECTED_PRECONDITION')
        finish_chop(flow, last)
        self.assertFalse(flow.cleanup_stage_ready())  # Released but still needs adding.
        add(flow, last)
        self.assertTrue(flow.cleanup_stage_ready())
        self.assertFalse(flow.meal_ready)
        self.assertEqual({r['object_id'] for r in cleanup_opportunities(flow)},
                         {'kitchen_knife', 'cutting_board'})

    def test_new_stage_allows_existing_robot_bridge_during_actual_FSM_cooking(self):
        flow = prepared()
        self.assertTrue(flow.cooking)
        self.assertFalse(flow.meal_ready)
        self.assertFalse(flow.semantic_complete)
        self.assertEqual(accepted_clear(flow, 'kitchen_knife')['status'], 'ACCEPTED')
        # Human cannot abandon its qualified stirring to clear simultaneously.
        self.assertFalse(any(a['kind'].startswith('CLEAR_USED') for a in flow.enabled_human_actions()))
        with self.assertRaises(WorkflowError):
            flow.start_transport('human', 'cutting_board', 'sink')

    def test_release_support_ID_ownership_and_current_membership_guards_remain(self):
        flow = prepared()
        result = accepted_clear(flow, 'kitchen_knife', native_at_source=lambda key, source: False)
        self.assertEqual(result['status'], 'REJECTED_PRECONDITION')
        self.assertFalse(flow.pending_transports)
        result = accepted_clear(flow, 'kitchen_knife', native_held_object=lambda actor: 'kitchen_knife' if actor == 'human' else None)
        self.assertEqual(result['status'], 'REJECTED_PRECONDITION')
        transfer = flow.start_transport('robot', 'kitchen_knife', 'sink')
        with self.assertRaises(WorkflowError):
            flow.ack_grasp('kitchen_knife', 'robot', dict(packet(flow, 'kitchen_knife',
                actor='robot', grasp_verified=True), native_object_id=99999))
        flow.ack_grasp('kitchen_knife', 'robot', packet(flow, 'kitchen_knife', actor='robot', grasp_verified=True))
        before = deepcopy((flow.locations, flow.cleanup_done, flow.pending_transports))
        with self.assertRaises(WorkflowError):
            flow.finish_transport(transfer.transport_id, native_evidence=packet(flow, 'kitchen_knife',
                actor='robot', observed=True, destination='sink', arrived=True, released=True, supported=False))
        self.assertEqual(before, (flow.locations, flow.cleanup_done, flow.pending_transports))
        flow.update_locations({INGREDIENT_IDS[-1]: 'input_counter'})
        self.assertFalse(flow.cleanup_stage_ready())  # No stale all-added latch.

    def test_legacy_hook_still_waits_for_cook_and_new_stage_keeps_shared_cleanup(self):
        old, new = prepared(DinnerWorkflow), prepared()
        self.assertFalse(old.cleanup_stage_ready())
        self.assertFalse(cleanup_opportunities(old))
        with self.assertRaises(WorkflowError):
            old.start_transport('robot', 'kitchen_knife', 'sink')
        for flow in (old, new):
            flow.observe_cooking(dict(pot_id='meal_pot', native_object_id=flow._native_ids['meal_pot'],
                on_stove=True, ingredients_retained=True, **dict.fromkeys(STIR_EVIDENCE_FIELDS, True)))
            flow.tick(25.)
            self.assertTrue(flow.meal_ready)
            self.assertTrue(flow.cleanup_stage_ready())
            self.assertFalse(flow.success)  # Unchanged final bowls/settings/terminal evidence.
            for actor, key in (('robot', 'kitchen_knife'), ('human', 'cutting_board')):
                move(flow, actor, key, 'sink')
            self.assertEqual(flow.cleanup_done, {'kitchen_knife', 'cutting_board'})

    def test_current_native_pickup_attestations_are_required_again_with_no_repair(self):
        flow = prepared()
        transfer = flow.start_transport('robot', 'cutting_board', 'sink')
        evidence = dict(actor='robot', transport_id=transfer.transport_id,
            source='chopping_board', actual_location='chopping_board', same_id=True,
            source_supported=True, native_holders=dict(robot=None, human='ladle'),
            ingredients_retained=True, pot_on_stove=True)
        verify_cleanup_pickup(flow, 'cutting_board', **evidence)
        before = deepcopy(flow.snapshot())
        for key, value in (('source_supported', False), ('same_id', False), ('ingredients_retained', False),
                           ('pot_on_stove', False), ('actual_location', None),
                           ('actor', 'human'), ('transport_id', 'unknown_transport'),
                           ('native_holders', dict(robot=None, human='cutting_board'))):
            with self.subTest(key=key), self.assertRaises(WorkflowError):
                verify_cleanup_pickup(flow, 'cutting_board', **dict(evidence, **{key: value}))
        self.assertEqual(before, flow.snapshot())

    def test_explicit_profile_fails_before_native_or_old_model_protocol_can_run(self):
        args = SimpleNamespace(cleanup_readiness_profile=PROFILE, scenario_version='v8',
            robot_controller='scripted_reference', setup_only=False, human_motion_profile='natural_v9',
            portion_motion_profile='legacy', wash_seconds=5., chop_seconds=4., cook_seconds=25.)
        self.assertIs(workflow_class_for_profile(args), DinnerPrepCleanupWorkflowV10)
        for key, value in (('robot_controller', 'frozen_qwen27b'), ('robot_controller', 'scripted_teacher'),
                           ('setup_only', True), ('scenario_version', 'v7'), ('cook_seconds', 5.)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                workflow_class_for_profile(SimpleNamespace(**dict(vars(args), **{key: value})))
        self.assertIs(workflow_class_for_profile(SimpleNamespace()), DinnerWorkflow)

    def test_direct_native_entry_rejects_old_Qwen_before_repo_or_native_imports(self):
        from household_state_bench.native_dinner_reference import _execute
        # No repo/runtime/assets/seed fields are present: rejection must precede
        # even source resolution, not merely an eventual native constructor.
        args = SimpleNamespace(cleanup_readiness_profile=PROFILE, scenario_version='v8',
            robot_controller='frozen_qwen27b', setup_only=False, human_motion_profile='natural_v9',
            portion_motion_profile='legacy', wash_seconds=5., chop_seconds=4., cook_seconds=25.)
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0'}), self.assertRaisesRegex(ValueError, 'old frozen Qwen'):
            _execute(args)

    def test_actual_natural_human_grasp_boundary_rechecks_before_any_snap(self):
        source = ROOT/'src/household_state_bench/native_dinner_reference.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        advance = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'advance')
        boundary = next(n for n in ast.walk(advance) if isinstance(n, ast.If)
                        and ast.unparse(n.test) == "audit['ready_to_grasp']")
        snap = next(i for i, n in enumerate(boundary.body) if isinstance(n, ast.Expr)
                    and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
                    and n.value.func.attr == 'snap_to_obj')
        code = compile(ast.fix_missing_locations(ast.Module(body=boundary.body[:snap+1], type_ignores=[])),
                       str(source), 'exec')
        calls = []
        def check(event):
            calls.append('fresh_guard')
            if event['source_support'] is False:
                raise WorkflowError('changed current native support')
        scope = dict(job={'event': {'source_support': False}}, verify_v10_cleanup_source=check,
            mn=SimpleNamespace(Matrix4=lambda value: value),
            obj=SimpleNamespace(transformation='unchanged', object_id=1091),
            motion=SimpleNamespace(keep_transform='existing_motion_keep'),
            current_grasp=SimpleNamespace(snap_to_obj=lambda *args, **kwargs: calls.append('snap')))
        with self.assertRaisesRegex(WorkflowError, 'changed current native support'):
            exec(code, scope)
        self.assertEqual(calls, ['fresh_guard'])
        calls.clear(); scope['job']['event']['source_support'] = True
        exec(code, scope)
        self.assertEqual(calls, ['fresh_guard', 'snap'])

    def test_packaged_public_rule_scope_and_default_hook_are_exact_and_Python39(self):
        author = ROOT/'benchmark/profiles/dinner_cleanup_v10/profile.json'
        packaged = ROOT/'src/household_state_bench/data/dinner_cleanup_v10.json'
        self.assertEqual(author.read_bytes(), packaged.read_bytes())
        profile = json.loads(author.read_bytes())
        self.assertEqual(profile['public_rule'], PUBLIC_RULE)
        self.assertFalse(profile['native_ready'])
        self.assertEqual(profile['native_runs'], 0)
        self.assertEqual(profile['model_runs'], 0)
        tree = ast.parse((ROOT/'src/household_state_bench/dinner_workflow.py').read_text(encoding='utf-8'), feature_version=(3, 9))
        hook = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'cleanup_stage_ready')
        self.assertEqual(ast.dump(hook.body[-1]), ast.dump(ast.Return(ast.Attribute(ast.Name('self', ast.Load()), 'meal_ready', ast.Load()))))
        for rel in ('dinner_cleanup_v10.py', 'native_dinner_reference.py'):
            ast.parse((ROOT/'src/household_state_bench'/rel).read_text(encoding='utf-8'), feature_version=(3, 9))


if __name__ == '__main__':
    unittest.main()
