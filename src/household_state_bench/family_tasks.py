"""Current family-trip declaration, separate from the pinned final-state snapshot.

No native episode, action dispatcher, model input or hidden-policy selection is
constructed here. The public projection never reads the private policy catalog.
"""
from __future__ import annotations
from copy import deepcopy
from importlib import resources
import hashlib
import json
from pathlib import Path

SCENARIO_ID = 'family_travel_packing_v2'
REFERENCE_STATUS = 'SCRIPTED_REFERENCE_IMPLEMENTED_PENDING_NATIVE_VALIDATION'
VALIDATED_REFERENCE_STATUS = 'NATIVE_REFERENCE_VALIDATED_PRIMARY_POLICY'
QWEN_PILOT_STATUS = 'EVALUATED_QWEN_BASELINE_THREE_AUTHORED_EXAMPLES'
QWEN_PILOT_SCOPE = 'THREE_AUTHORED_EXAMPLES_NOT_GENERAL_BENCHMARK'
QWEN_PILOT_V4_SHA256 = '35f460db962f30799cd199738d31e8bc9ec99146a6e138e27b227539ab26debb'
REFERENCE_AUDIT_CHECKS = frozenset({
    'required_saved_evidence', 'clean_complete_reference_scope', 'actual_twenty_human_work_completions',
    'conditional_wait_and_ownership_replay', 'preserved_native_identity_and_release_events',
    'current_entrance_floor_nonoverlap_and_hands', 'twelve_seated_packing_endpoint_pairs',
    'uncut_three_view_recording_and_two_second_hold', 'owned_cleanup',
    'source_video_hash_and_optional_actual_decode',
})
BAG_MEMBERS = {
    'backpack': ['reading_book', 'crayons', 'handheld_game'],
    'suitcase': ['hat', 'hand_towel', 'sneaker'],
    'lunch_cooler': ['snack_cup', 'chocolate_bar', 'raisin_chocolate'],
    'toiletry_bag': ['conditioner_tube', 'boxed_cleanser', 'boxed_moisturizer'],
}


def scenario_directory() -> Path:
    checkout = Path(__file__).resolve().parents[2] / 'benchmark/scenarios' / SCENARIO_ID
    if checkout.is_dir():
        return checkout
    return Path(str(resources.files('household_state_bench').joinpath('data/scenarios/' + SCENARIO_ID)))


def load_family_definition() -> dict:
    return json.loads((scenario_directory() / 'definition.json').read_text(encoding='utf-8'))


def load_adaptive_human_policies() -> dict:
    return json.loads((scenario_directory() / 'private/adaptive_human_policies.json').read_text(encoding='utf-8'))


def validate_adaptive_human_policies(catalog: dict | None = None) -> dict:
    """Validate the current three private priorities against the pure runner."""
    from .family_workflow import PRIVATE_BAG_PRIORITIES
    catalog = load_adaptive_human_policies() if catalog is None else catalog
    def require(ok, message):
        if not ok:
            raise ValueError(message)
    require(catalog['schema_version'] == 1 and catalog['scenario_id'] == SCENARIO_ID, 'Wrong adaptive catalog schema')
    require(catalog['catalog_role'] == 'current_adaptive_reference_policies'
            and catalog['status'] == 'IMPLEMENTED_REFERENCE_PENDING_NATIVE_VALIDATION'
            and catalog['native_ready'] is False, 'Current policy source is not native validation')
    require(catalog['bag_membership'] == BAG_MEMBERS, 'Adaptive policies use the exact four-bag mapping')
    require(catalog['evaluation_partition'] == 'none; three authored bag-priority examples only',
            'Three private priorities do not establish held-out evaluation')
    policies = catalog['policies']
    require(len(policies) == 3 and all(set(p) == {'policy_id', 'bag_priority'} for p in policies),
            'Current policies declare only a private identifier and bag priority')
    require(len({p['policy_id'] for p in policies}) == 3
            and {p['policy_id']: tuple(p['bag_priority']) for p in policies} == PRIVATE_BAG_PRIORITIES,
            'Policy declarations must match the implemented three priority examples')
    semantics = catalog['semantics']
    expected = {
        'policy_storage': 'private_runner_state_only',
        'bag_selection': 'follow_private_bag_priority_after_actual_previous_bag_finish_release',
        'item_selection': 'choose_any_appropriate_already_released_available_item_within_active_bag',
        'fixed_hidden_next_item': False,
        'missing_item_behavior': 'observed_wait_only_when_no_appropriate_released_item_available',
        'missing_bag_or_work_pose_behavior': 'block_or_fail_with_actual_evidence_never_timer_only_success',
        'human_action_counts': {'SelectBag': 4, 'PackItem': 12, 'FinishBag': 4, 'conditional_Wait': True},
        'selected_policy_and_future_actions_are_model_inputs': False,
        'intent_list_is_actual_execution_log': False,
    }
    require(all(semantics.get(key) == value for key, value in expected.items()),
            'Adaptive availability, private information and actual-log rules must remain explicit')
    return dict(status='CURRENT_ADAPTIVE_SOURCE_VALIDATED_NATIVE_PENDING', policies=3,
                fixed_next_item_order=False, executed_actions_claimed=0, native_ready=False)


def assert_no_adaptive_policy_leak(payload: dict, catalog: dict | None = None) -> None:
    """Structural public boundary; arbitrary caption truth still needs auditing."""
    from .human_variations import PRIVATE_INPUT_KEYS
    catalog = load_adaptive_human_policies() if catalog is None else catalog
    validate_adaptive_human_policies(catalog)
    private_ids = {p['policy_id'] for p in catalog['policies']}
    private_keys = PRIVATE_INPUT_KEYS | {'bag_priority', 'private_bag_id'}
    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in private_keys or key in private_ids:
                    raise ValueError('Private adaptive human field leaked into public inputs')
                visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)
        elif isinstance(value, str) and any(identifier in value for identifier in private_ids):
            raise ValueError('Private adaptive policy ID leaked into public text')
    visit(payload)


def validate_native_reference_evidence(task: dict, evidence_root: Path | None = None) -> dict:
    """Only a bound decoded PASS receipt can support one primary-policy result.

    The receipt is copied to the scenario root for portable package resources.
    Original run files/video remain external and are identified by receipt hashes.
    This reads evidence only; it does not run Habitat or change the definition.
    """
    def require(ok, message):
        if not ok:
            raise ValueError(message)
    def sha(value):
        return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)
    count = task['evaluation_plan']['validated_complete_native_reference_runs']
    require(type(count) is int, 'Validated reference count must be an integer')
    declaration = task.get('native_reference_evidence')
    if task['status'] == REFERENCE_STATUS:
        require(count == 0 and declaration is None and task['validation_status'] == 'PENDING_NATIVE_REFERENCE_VALIDATION',
                'Pending definitions cannot claim validated reference runs or attach unaccepted evidence')
        return dict(validated_reference_runs=0, primary_policy_validated=False, evidence_status='PENDING')
    require(task['status'] == VALIDATED_REFERENCE_STATUS and task['validation_status'] == VALIDATED_REFERENCE_STATUS
            and count == 1, 'Only one scoped primary-policy reference result is supported here')
    require(isinstance(declaration, dict) and set(declaration) ==
            {'scope', 'private_policy', 'audit_receipt', 'audit_receipt_sha256'}, 'Exact scoped evidence descriptor required')
    require(declaration['scope'] == 'scripted_kinematic_native_reference'
            and declaration['private_policy'] == 'private_priority_01', 'Evidence is only for the scripted primary reference policy')
    filename = declaration['audit_receipt']
    require(isinstance(filename, str) and filename.endswith('.json') and '/' not in filename and '\\' not in filename and ':' not in filename
            and filename not in ('.json', '..json'), 'Audit receipt must be a JSON basename inside the scenario directory')
    path = (scenario_directory() if evidence_root is None else Path(evidence_root)) / filename
    payload = path.read_bytes()
    require(sha(declaration['audit_receipt_sha256'])
            and hashlib.sha256(payload).hexdigest() == declaration['audit_receipt_sha256'], 'Bound native audit receipt SHA mismatch')
    receipt = json.loads(payload)
    require(receipt.get('schema') == 'independent_family_reference_output_audit_v1'
            and receipt.get('status') == 'PASS' and receipt.get('result_status') == 'COMPLETE'
            and receipt.get('reference_scope') == declaration['scope']
            and receipt.get('selected_private_policy') == declaration['private_policy']
            and receipt.get('decode_video_requested') is True, 'A decoded complete scripted primary-policy PASS audit is required')
    checks = receipt.get('checks', [])
    require(len(checks) == len(REFERENCE_AUDIT_CHECKS) and {row.get('name') for row in checks} == REFERENCE_AUDIT_CHECKS
            and all(row.get('status') == 'PASS' for row in checks), 'All ten independent evidence checks must pass exactly once')
    evidence = {row['name']: row.get('evidence', {}) for row in checks}
    scope = evidence['clean_complete_reference_scope']
    require(scope.get('model_calls') == 0 and scope.get('optimizer_steps') == 0 and scope.get('progress_complete') is True,
            'Scripted reference evidence cannot imply model evaluation or training')
    human = evidence['actual_twenty_human_work_completions']
    identity = evidence['preserved_native_identity_and_release_events']
    seated = evidence['twelve_seated_packing_endpoint_pairs']
    require([human.get(k) for k in ('SelectBag', 'PackItem', 'FinishBag')] == [4, 12, 4]
            and identity.get('preserved_native_objects') == 16 and identity.get('native_pack_releases') == 12
            and identity.get('native_deliveries') == 4 and seated.get('seated_packing_pairs') == 12
            and seated.get('verified_endpoints') == 24, 'Reference action/native-ID/seated-pose evidence is incomplete')
    geometry = evidence['current_entrance_floor_nonoverlap_and_hands']
    errors = geometry.get('entrance_center_errors_m', {})
    cleanup = evidence['owned_cleanup']
    require(set(errors) == set(BAG_MEMBERS) and all(isinstance(x, (int, float)) and 0 <= x <= .04 for x in errors.values())
            and geometry.get('pair_overlaps') == [] and geometry.get('native_hands_empty') is True
            and evidence['conditional_wait_and_ownership_replay'].get('final_claims') == 0
            and cleanup.get('owned_environment_closed') is True and cleanup.get('other_process_signals') == 0,
            'Entrance/empty-hands/ownership/owned-cleanup evidence is incomplete')
    frames = evidence['uncut_three_view_recording_and_two_second_hold']
    video = evidence['source_video_hash_and_optional_actual_decode']
    require(video.get('decoded') is True and video.get('decode_status') == 'PASS' and sha(video.get('sha256'))
            and video.get('dimensions') == [1600, 1200] and video.get('fps') == 10
            and video.get('decoded_frames') == frames.get('frames')
            and frames.get('final_hold_frames') == 20 and frames.get('presentation_hold_seconds') == 2.
            and frames.get('native_hold_time_seconds') == 0., 'Actual video decode and uncut two-second final hold must be bound')
    sources = receipt.get('source_receipts', {})
    require(all(name in sources and sha(sources[name].get('sha256')) and sources[name].get('bytes', 0) > 0
                for name in ('result.json', 'events.json', 'private_actual_sequence.json', 'frame_metadata.jsonl',
                             'cleanup.json', 'owned_cleanup.json', 'initial_geometry.json', 'execution_freeze.json', 'human_pose_audit.json')),
            'Required original run-file hashes are absent from the independent receipt')
    return dict(validated_reference_runs=1, primary_policy_validated=True, evidence_status=VALIDATED_REFERENCE_STATUS,
                reference_scope=declaration['scope'], video_sha256=video['sha256'], model_evaluation_established=False)


def validate_qwen_pilot_evidence(task: dict, evidence_root: Path | None = None) -> dict:
    """Read the accepted original baseline summary; never run inference.

    The exact v4 bytes are pinned in addition to the task's SHA binding. Further
    experiments need separate receipts, not edits to this accepted baseline.
    """
    def require(ok, message):
        if not ok:
            raise ValueError(message)
    plan, language = task['evaluation_plan'], task['action_language']
    runs = plan.get('new_Qwen_runs')
    calls = plan.get('new_Qwen_model_calls', 0)
    successes = plan.get('new_Qwen_successes', 0)
    require(all(type(v) is int and v >= 0 for v in (runs, calls, successes))
            and type(plan.get('new_training_runs')) is int and plan['new_training_runs'] == 0,
            'Qwen counters require exact nonnegative integers; no training is established')
    declaration = task.get('qwen_pilot_evidence')
    if runs == 0:
        require(calls == successes == 0 and declaration is None and language['options'] is None
                and language['status'] in {'SCRIPTED_REFERENCE_ONLY_MODEL_ADAPTER_PENDING',
                                          'EXPERIMENTAL_QWEN_ADAPTER_SOURCE_AVAILABLE_NOT_EVALUATED'},
                'Pending model mode cannot attach results, options or evaluated status')
        return dict(accepted_runs=0, model_calls=0, successes=0, optimizer_steps=0,
                    evaluated=False, evidence_status='PENDING')
    require(runs == 3 and calls == 192 and successes == 0
            and language['status'] == QWEN_PILOT_STATUS
            and plan.get('Qwen_evaluation_scope') == QWEN_PILOT_SCOPE
            and plan.get('Qwen_baseline_status') == 'COMPLETED_THREE_PILOTS',
            'Only the accepted bounded three-run baseline is supported')
    require(isinstance(declaration, dict) and set(declaration) == {'scope', 'summary', 'summary_sha256'}
            and declaration['scope'] == QWEN_PILOT_SCOPE
            and declaration['summary'] == 'qwen_pilot_v4_summary.json'
            and declaration['summary_sha256'] == QWEN_PILOT_V4_SHA256,
            'Exact scoped original Qwen baseline binding required')
    path = (scenario_directory() if evidence_root is None else Path(evidence_root)) / declaration['summary']
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == declaration['summary_sha256'], 'Bound Qwen baseline summary SHA mismatch')
    summary = json.loads(payload)
    episodes = summary.get('episodes', [])
    require(summary.get('status') == 'COMPLETED_THREE_PILOTS' and summary.get('error') is None
            and len(episodes) == 3 and summary.get('successful_tasks') == 0
            and summary.get('training') is False and type(summary.get('optimizer_steps')) is int
            and summary['optimizer_steps'] == 0, 'Baseline completion scope or zero-training proof differs')
    require([e.get('policy') for e in episodes] == ['private_priority_01', 'private_priority_02', 'private_priority_03']
            and [e.get('seed') for e in episodes] == [104610031, 104610032, 104610033]
            and all(type(e.get('returncode')) is int and e['returncode'] == 0
                    and e.get('status') == 'DECISION_LIMIT' and e.get('success') is False
                    and type(e.get('model_calls')) is int and e['model_calls'] == 64 for e in episodes),
            'Three zero-exit decision-limit failures with exactly 64 calls each are required')
    bags = list(BAG_MEMBERS)
    items = [key for members in BAG_MEMBERS.values() for key in members]
    options = (['SUPPLY_ITEM ' + key for key in items] + ['RETURN_ITEM ' + key for key in items]
               + ['DELIVER_READY_BAG ' + key for key in bags] + ['WAIT'])
    require(language['options'] == options and len(options) == 29,
            'Evaluated action possibilities must be the full unmasked static public catalog')
    return dict(accepted_runs=3, model_calls=192, successes=0, optimizer_steps=0, evaluated=True,
                scope=QWEN_PILOT_SCOPE, evidence_status=summary['status'], summary_sha256=declaration['summary_sha256'])


def validate_family_definition(task: dict | None = None, *, evidence_root: Path | None = None,
                               qwen_evidence_root: Path | None = None) -> dict:
    task = load_family_definition() if task is None else task
    def require(ok, message):
        if not ok:
            raise ValueError(message)
    require(task['scenario_id'] == SCENARIO_ID and task['case_id'] == '9501', 'Wrong family definition version')
    require(task['status'] in {REFERENCE_STATUS, VALIDATED_REFERENCE_STATUS} and task['native_ready'] is False
            and task['runtime_implemented'] is True and task['scripted_reference_available'] is True,
            'Reference source availability must remain separate from native/model validation')
    reference = validate_native_reference_evidence(task, evidence_root)
    primary_validated = reference['primary_policy_validated']
    require(all(isinstance(task['ultimate_goal'][key], str) and task['ultimate_goal'][key].strip() for key in ('ko', 'en')),
            'Both ultimate goal descriptions are required')
    bags = task['bags']
    require(len(bags) == 4 and len({b['id'] for b in bags}) == 4, 'Exactly four distinct bags are required')
    require(all(set(b) == {'id', 'name_ko', 'required_item_ids', 'required_item_names_ko'} for b in bags),
            'Public bag requirements cannot embed private plans')
    require({b['id']: b['required_item_ids'] for b in bags} == BAG_MEMBERS, 'Incorrect bag-to-item assignment')
    items = [i for b in bags for i in b['required_item_ids']]
    require(len(items) == len(set(items)) == 12, 'Twelve distinct content items are required')
    goals = task['sub_goals']
    require(len(goals) == len({g['id'] for g in goals}) == 5, 'Four packing goals and one entrance goal are required')
    packing = [g for g in goals if g['kind'] == 'bag_packing_complete']
    packing_keys = {'id', 'label_ko', 'description_ko', 'kind', 'bag_id', 'progress', 'requires_no_active_pack_or_claim'}
    require(all(set(g) == packing_keys for g in packing), 'Public sub-goals cannot embed private plans')
    require(len(packing) == 4 and {g['bag_id'] for g in packing} == set(BAG_MEMBERS), 'Every bag needs a packing goal')
    require(all(g['progress'] == {'metric': 'currently_committed_required_items', 'target': 3}
                and g['requires_no_active_pack_or_claim'] is True for g in packing), 'Packing completion must count committed items')
    final = goals[-1]
    require(set(final) == {'id', 'label_ko', 'description_ko', 'kind', 'bag_ids', 'progress', 'both_partners_empty_handed'},
            'Public entrance goal cannot embed private plans')
    require(final['kind'] == 'completed_bags_staged' and set(final['bag_ids']) == set(BAG_MEMBERS)
            and final['progress'] == {'metric': 'completed_released_bags_at_entrance', 'target': 4}
            and final['both_partners_empty_handed'] is True, 'Entrance completion requires all released completed bags')
    flow = task['work_flow']
    require(set(flow) == {'per_item', 'per_bag', 'bag_order_is_globally_fixed', 'item_order_is_globally_fixed',
                         'independent_bags_need_not_all_finish_before_first_delivery', 'completion_uses_current_membership_and_placement',
                         'supply_alone_is_not_packing', 'bag_cannot_be_delivered_before_ready', 'table_space_is_freed_after_packing_commit',
                         'human_semantic_action_counts', 'human_item_selection', 'hidden_automatic_bag_swap'},
            'Public workflow cannot embed private plans')
    require(flow['per_item'] == ['supplied_to_work_table', 'released_and_accessible', 'human_packing', 'packing_committed'],
            'Item supply/release must precede human packing')
    require(flow['per_bag'] == ['human_grasp_staged_bag', 'human_release_bag_at_work_table', 'all_required_items_committed',
            'no_active_packing_or_item_transfer', 'human_finish_grasp_bag', 'human_release_bag_at_visible_completed_area',
            'completed_bag_transport', 'released_at_entrance'], 'Actual human Select/Finish and completed-area release precede delivery')
    require(flow['human_semantic_action_counts'] == {'SelectBag': 4, 'PackItem': 12, 'FinishBag': 4, 'conditional_Wait': True}
            and flow['human_item_selection'] == 'choose_any_appropriate_already_released_available_item_within_active_bag'
            and flow['hidden_automatic_bag_swap'] is False, 'Twenty human work completions plus adaptive availability and actual WAIT')
    require(flow['bag_order_is_globally_fixed'] is False and flow['item_order_is_globally_fixed'] is False,
            'One global human action order must not define the scenario')
    require(flow['supply_alone_is_not_packing'] and flow['bag_cannot_be_delivered_before_ready']
            and flow['completion_uses_current_membership_and_placement'], 'Packing and final-state dependencies missing')
    human = task['roles']['human']
    require(human['desired_pose'] == 'seated' and human['seated_pose_implemented'] is True
            and human['seated_pose_native_validated'] is primary_validated
            and human['primary_work'] == ['SelectBag', 'PackItem', 'FinishBag', 'conditional Wait']
            and human['packing_posture'] == 'seated for all twelve PackItem operations'
            and human['select_and_finish_posture'] == 'standing native walk/reach/carry/release',
            'Source implementation of seated packing is not a validated posture or native run')
    require(set(task['roles']['robot']) == {'expected_complementary_work'}, 'Public robot role cannot embed private plans')
    require(task['initial_setting']['physical_object_count'] == 16
            and task['initial_setting']['new_layout_validated'] is primary_validated,
            'Layout validation must agree with the accepted primary reference evidence')
    require(task['initial_setting']['work_table_capacity'] == 2
            and task['initial_setting']['packing_duration_seconds'] == 4.0
            and task['initial_setting']['finish_bag_duration_seconds'] == 1.2,
            'Reference input capacity and declared simulation-time durations must match the current configuration')
    require(task['robot_observation_contract']['future_schedule_may_be_visible'] is False
            and task['evaluation_plan']['GT_is_model_input'] is False, 'Private future policy/GT must stay out of model inputs')
    observation = task['robot_observation_contract']
    require(observation['image_count'] == 3 and observation['image_views'] == ['bird', 'human', 'robot']
            and observation['same_simulation_tick'] is True and observation['demo_overlays_are_model_inputs'] is False,
            'Exactly three same-tick raw views; demo overlays never become model inputs')
    qwen = validate_qwen_pilot_evidence(task, qwen_evidence_root)
    require(task['action_language']['candidate_intents'] == ['SUPPLY_ITEM', 'RETURN_ITEM', 'DELIVER_READY_BAG', 'WAIT'],
            'Only public supply/return/deliver/wait intents are supported')
    packing = task['packing_semantics']
    require(packing['planned_representation'] == 'explicit_timed_human_work_and_item_membership'
            and packing['physical_cloth_zipper_or_bag_interior_simulation'] is False
            and packing['visibility_change_alone_completes_goal'] is False,
            'Packing requires explicit work and membership, not hidden-object or physical-interior claims')
    return dict(status='PASS', case_id='9501', scenario_id=SCENARIO_ID,
                stage=VALIDATED_REFERENCE_STATUS if primary_validated else 'SCRIPTED_REFERENCE_SOURCE_NATIVE_VALIDATION_PENDING',
                bags=4, content_items=12, physical_objects=16, sub_goals=5, native_ready=False,
                runtime_implemented=True, scripted_reference_available=True, human_semantic_actions=20,
                conditional_wait=True, input_capacity=2, pack_seconds=4.0, finish_seconds=1.2,
                action_adapter_implemented=task.get('experimental_qwen_adapter_source_available',False), model_adapter_evaluated=qwen['evaluated'],
                experimental_qwen_adapter_source_available=task.get('experimental_qwen_adapter_source_available',False),
                models_executed=False, native_reference_evidence=reference, registered_qwen_pilot_evidence=qwen,
                registered_Qwen_runs=qwen['accepted_runs'], registered_Qwen_model_calls=qwen['model_calls'])


def family_public_projection(task: dict | None = None) -> dict:
    task = load_family_definition() if task is None else task
    validate_family_definition(task)
    return {
        'case_id': task['case_id'], 'scenario_id': task['scenario_id'], 'title_ko': task['title_ko'],
        'status': task['status'], 'native_ready': False, 'goal': deepcopy(task['ultimate_goal']),
        'bags': deepcopy(task['bags']), 'sub_goals': deepcopy(task['sub_goals']),
        'work_flow': deepcopy(task['work_flow']),
        'human_role': {'primary_work': 'select bags, pack twelve items seated, finish bags into the completed area',
                       'packing_posture': 'seated', 'select_finish_posture': 'standing walk/reach/carry/release'},
        'robot_role': deepcopy(task['roles']['robot']),
        'action_language_status': task['action_language']['status'], 'options': None,
        'note': 'Public task requirements only; not a current observation or executable model request.',
    }


def validate_current_tasks() -> dict:
    from .suite import validate_definitions
    from .human_variations import load_variations, validate_variations, assert_public_variation_free
    historical = validate_definitions()
    family = validate_family_definition()
    variations = load_variations(scenario_directory() / 'private/human_variations.json')
    if variations.get('catalog_role') != 'historical_fixed_order_authored_examples' or variations.get('runtime_selection_mechanism') is not False:
        raise ValueError('The eight fixed-order examples must remain historical, not the current runtime policy')
    variation_report = validate_variations(variations)
    assert_public_variation_free(family_public_projection(), variations)
    adaptive = load_adaptive_human_policies()
    adaptive_report = validate_adaptive_human_policies(adaptive)
    assert_no_adaptive_policy_leak(family_public_projection(), adaptive)
    family['private_human_declarations'] = adaptive_report
    family['historical_fixed_order_examples'] = dict(variation_report, historical=True, current_runtime_policy=False)
    cases = [family] + [dict(row, definition_status='HISTORICAL_PENDING_USER_ALIGNMENT')
                        for row in historical['cases'] if row['case_id'] != '9501']
    return dict(status='PASS', stage='TASK_AUTHORING', cases=cases, native_ready=False,
                accepted_native_reference_runs=family['native_reference_evidence']['validated_reference_runs'],
                historical_final_state_snapshot_valid=True,
                message='9501 uses the new four-bag declaration; 9502-9505 retain historical definitions awaiting review.',
                simulator_executed=False, models_executed=False)
