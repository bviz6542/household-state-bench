"""Explicit V10 preparation-complete cleanup; no native/model imports or runs.

This changes only when the existing released knife/board may be transported.
Logical FSM facts come from the existing ACK bridge; source support and same-ID
ownership still require the unchanged native transport/dispatcher checks.
"""
from .dinner_recipe_v8 import INGREDIENT_IDS, TABLE_SETTING_IDS, CLEANUP_TOOL_IDS
from .dinner_workflow import DinnerWorkflow, WorkflowError


LEGACY_PROFILE = 'after_cooking_v8'
PROFILE = 'after_all_prep_v10'
PUBLIC_RULE = (
    'After all five recipe ingredients have been washed, chopped and added to '
    'meal_pot, and the last chopping operation has ended with the knife '
    'released, either partner may carry a released, unclaimed kitchen_knife '
    'or cutting_board from chopping_board to sink, including while the human '
    'stirs the soup. Do not take any tool still held or in use. Ladle stirring '
    'and bowl portioning remain human-only and do not require these two tools. '
    'All final soup, setting, tool, support, release and ownership requirements '
    'are unchanged.')


def preparation_complete(flow):
    """One current-state predicate, shared by opportunities and transport gate.

    This is not a timer or a perceptual claim. Native source support is checked
    again for the selected actual tool before its normal transport begins.
    """
    return (set(flow._cleanup_ids) == set(CLEANUP_TOOL_IDS)
            and flow.locations.get(flow.config.meal_container) == 'pot'
            and flow._pot_complete()
            and flow._active_work() is None
            and not flow._chop_tool_held)


class DinnerPrepCleanupWorkflowV10(DinnerWorkflow):
    """Opt-in workflow; existing V8 instances keep their after-cooking gate."""
    def __init__(self, config, **kwargs):
        if (tuple(config.ingredients) != INGREDIENT_IDS
                or tuple(config.table_settings) != TABLE_SETTING_IDS
                or not config.require_postcook_cleanup or not config.serve_in_bowls
                or not config.shared_postcook_tasks or not config.chop_uses_tool_grasp
                or not config.require_human_stir or not config.human_can_supply_ingredients
                or config.require_serving_handoff
                or (config.wash_seconds, config.chop_seconds, config.cook_seconds,
                    config.stir_after_each_add_seconds, config.portion_seconds) != (5., 4., 25., 4., 12.)):
            raise WorkflowError('V10 cleanup requires the unchanged five-ingredient/two-bowl task')
        super().__init__(config, **kwargs)

    def cleanup_stage_ready(self):
        return preparation_complete(self)

    def snapshot(self):
        result = super().snapshot()
        result.update(cleanup_readiness_profile=PROFILE,
                      cleanup_stage_ready=self.cleanup_stage_ready())
        return result  # Runner/evaluator-only, never a public readiness caption.


def cleanup_opportunities(flow):
    """Current evaluator opportunities from the very same dispatch gate.

    Does not assert native geometry, observed information sufficiency or that
    waiting is harmful. No selected human policy/future queue is inspected.
    """
    return [dict(row) for row in flow.robot_tasks()
            if row['object_id'] in CLEANUP_TOOL_IDS]


def verify_cleanup_pickup(flow, key, *, actor, transport_id, source, actual_location, same_id,
                          source_supported, native_holders,
                          ingredients_retained, pot_on_stove):
    """Selected V10 tool still needs fresh native attestations before pickup.

    The native runner calls this before approach and again at actual pickup.
    False/unknown evidence blocks; it never moves, repairs or relabels a prop.
    A human holding the independent ladle is allowed, not a held cleanup tool.
    """
    claim = flow._claims.get(key)
    transfer = flow.pending_transports.get(transport_id)
    if (key not in CLEANUP_TOOL_IDS or not preparation_complete(flow)
            or actor not in ('robot', 'human')
            or claim != dict(actor=actor, kind='transport', transport_id=transport_id)
            or transfer is None or transfer.actor != actor or transfer.object_id != key
            or transfer.source != source
            or source != 'chopping_board' or actual_location != source
            or same_id is not True or source_supported is not True
            or ingredients_retained is not True or pot_on_stove is not True
            or set(native_holders) != {'robot', 'human'}
            or any(key == held for held in native_holders.values())
            or flow._held[key] is not None):
        raise WorkflowError('V10 cleanup needs current released same-ID source/support '
                            'and completed preparation/pot evidence')


def workflow_class_for_profile(args):
    """Reject unsupported opt-ins before native imports, seeds or model calls."""
    selected = getattr(args, 'cleanup_readiness_profile', LEGACY_PROFILE)
    if selected == LEGACY_PROFILE:
        return DinnerWorkflow
    if selected != PROFILE:
        raise ValueError('Unknown explicit Dinner cleanup readiness profile')
    expected = dict(scenario_version='v8', robot_controller='scripted_reference',
                    setup_only=False, human_motion_profile='natural_v9',
                    portion_motion_profile='legacy', wash_seconds=5.,
                    chop_seconds=4., cook_seconds=25.)
    if any(getattr(args, key, None) != value for key, value in expected.items()):
        raise ValueError('V10 is a separately qualified scripted full V8/V9 reference only; '
                         'do not reuse an old frozen Qwen protocol')
    return DinnerPrepCleanupWorkflowV10
