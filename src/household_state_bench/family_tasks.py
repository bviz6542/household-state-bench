"""Current family-trip declaration, separate from the pinned final-state snapshot.

No native episode, action dispatcher, model input or hidden-policy selection is
constructed here. The public projection never reads the private policy catalog.
"""
from __future__ import annotations
from copy import deepcopy
from importlib import resources
import json
from pathlib import Path

SCENARIO_ID = 'family_travel_packing_v2'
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


def validate_family_definition(task: dict | None = None) -> dict:
    task = load_family_definition() if task is None else task
    def require(ok, message):
        if not ok:
            raise ValueError(message)
    require(task['scenario_id'] == SCENARIO_ID and task['case_id'] == '9501', 'Wrong family definition version')
    require(task['status'] == 'DEFINITION_ONLY' and task['native_ready'] is False and task['runtime_implemented'] is False,
            'A declaration is not an executed family workflow')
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
                         'supply_alone_is_not_packing', 'bag_cannot_be_delivered_before_ready', 'table_space_is_freed_after_packing_commit'},
            'Public workflow cannot embed private plans')
    require(flow['per_item'] == ['supplied_to_work_table', 'released_and_accessible', 'human_packing', 'packing_committed'],
            'Item supply/release must precede human packing')
    require(flow['per_bag'] == ['all_required_items_committed', 'no_active_packing_or_item_transfer', 'bag_ready', 'bag_transport', 'released_at_entrance'],
            'All packing and release must precede bag delivery')
    require(flow['bag_order_is_globally_fixed'] is False and flow['item_order_is_globally_fixed'] is False,
            'One global human action order must not define the scenario')
    require(flow['supply_alone_is_not_packing'] and flow['bag_cannot_be_delivered_before_ready']
            and flow['completion_uses_current_membership_and_placement'], 'Packing and final-state dependencies missing')
    require(task['roles']['human']['desired_pose'] == 'seated' and task['roles']['human']['seated_pose_implemented'] is False,
            'Desired seating must be separated from unimplemented motion')
    require(set(task['roles']['robot']) == {'expected_complementary_work'}, 'Public robot role cannot embed private plans')
    require(task['initial_setting']['physical_object_count'] == 16 and task['initial_setting']['new_layout_validated'] is False,
            'New layout must remain unvalidated')
    require(task['robot_observation_contract']['future_schedule_may_be_visible'] is False
            and task['evaluation_plan']['GT_is_model_input'] is False, 'Private future policy/GT must stay out of model inputs')
    require(task['action_language']['options'] is None and task['evaluation_plan']['new_Qwen_runs'] == 0,
            'Do not manufacture executable candidates or Qwen results')
    packing = task['packing_semantics']
    require(packing['planned_representation'] == 'explicit_timed_human_work_and_item_membership'
            and packing['physical_cloth_zipper_or_bag_interior_simulation'] is False
            and packing['visibility_change_alone_completes_goal'] is False,
            'Packing requires explicit work and membership, not hidden-object or physical-interior claims')
    return dict(status='PASS', case_id='9501', scenario_id=SCENARIO_ID, stage='GOAL_AND_RESOURCE_DECLARATION',
                bags=4, content_items=12, physical_objects=16, sub_goals=5, native_ready=False,
                action_adapter_implemented=False, models_executed=False)


def family_public_projection(task: dict | None = None) -> dict:
    task = load_family_definition() if task is None else task
    validate_family_definition(task)
    return {
        'case_id': task['case_id'], 'scenario_id': task['scenario_id'], 'title_ko': task['title_ko'],
        'status': task['status'], 'native_ready': False, 'goal': deepcopy(task['ultimate_goal']),
        'bags': deepcopy(task['bags']), 'sub_goals': deepcopy(task['sub_goals']),
        'work_flow': deepcopy(task['work_flow']),
        'human_role': {'primary_work': 'packing at the living-room table', 'desired_pose': 'seated'},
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
    variation_report = validate_variations(variations)
    assert_public_variation_free(family_public_projection(), variations)
    family['private_human_declarations'] = variation_report
    cases = [family] + [dict(row, definition_status='HISTORICAL_PENDING_USER_ALIGNMENT')
                        for row in historical['cases'] if row['case_id'] != '9501']
    return dict(status='PASS', stage='TASK_AUTHORING', cases=cases, native_ready=False,
                historical_final_state_snapshot_valid=True,
                message='9501 uses the new four-bag declaration; 9502-9505 retain historical definitions awaiting review.',
                simulator_executed=False, models_executed=False)
