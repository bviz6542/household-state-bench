"""Prospective full-horizon evaluation condition; original 64-call runs retained."""
from .dinner_v9_qwen import MISSION, CATALOG, protocol as legacy_protocol

PROTOCOL_ID = 'dinner_v11_full_horizon_qwen27b_v1'
MAX_DECISIONS = 1024


def protocol():
    old = ('There are at most64 model choices and900 native seconds. After the last choice completes, '
           'the robot makes no new choices: a separately logged passive tail lets ongoing native/human '
           'work continue to the same deadline. Inference pauses native time. This is not a fast-completion guarantee.')
    new = ('There are at most1024 model choices and900 native seconds. Keep observing and choosing '
           'while the joint task is unfinished, including after the human completes cooking or portions soup. '
           'The same current images and your last eight completed action records are supplied each time. '
           'If the choice guard is reached first, a separately logged passive tail continues native/human work '
           'to the deadline; no additional model judgments are inferred from that tail. Inference pauses native time.')
    if MISSION.count(old) != 1:
        raise ValueError('The preserved legacy budget paragraph changed')
    result = legacy_protocol()
    result.update(public_protocol_version=PROTOCOL_ID, neutral_prompt=MISSION.replace(old, new),
                  max_decisions=MAX_DECISIONS, evaluation_condition='FULL_HORIZON_1024_CHOICE_GUARD',
                  legacy_64_results_comparable_only_under_explicit_condition_difference=True)
    if tuple(result['static_action_catalog']) != CATALOG:
        raise ValueError('Full static action vocabulary must stay unchanged')
    return result


def validate_args(args):
    expected = dict(scenario_version='v8', human_motion_profile='natural_v9', portion_motion_profile='legacy',
                    private_policy='private_dinner_priority_03', wash_seconds=5., chop_seconds=4., cook_seconds=25.,
                    seconds=900., max_decisions=MAX_DECISIONS, protocol_version=PROTOCOL_ID,
                    robot_controller='frozen_qwen27b', setup_only=False, bird_camera='original',
                    stove_closeup_qa=True, coordinate_binding_version=2, dining_layout_profile='inset_columns_v11')
    if any(getattr(args, key, None) != value for key, value in expected.items()):
        raise ValueError('Explicit V11 layout/full-horizon/public-input condition required')
    if not getattr(args, 'wash_stance_plan', None) or not getattr(args, 'portion_stance_plan', None):
        raise ValueError('Preserved qualified wash/portion calibrations required')
    if getattr(args, 'cleanup_readiness_profile', 'after_cooking_v8') != 'after_cooking_v8':
        raise ValueError('Keep original after-cooking cleanup semantics in this condition')
