"""Evaluator-only current-need annotations from the existing pure workflows.

These opt-in CPU annotations neither dispatch actions nor certify visibility,
motor feasibility or a native result.  A producer must separately bind actual
public inputs/history and native evidence before any model response is scored.
"""
from .workspace_seated_flow_v4 import ITEMS as WORKSPACE_ITEMS, DESTINATIONS
from .exercise_session_workflow_v2 import EQUIPMENT, MOVABLE, STAGING


def _context():
    return dict(model_input=False, evidence_status='CPU_CONTRACT_ONLY',
        observation_status='UNKNOWN', observation_evidence=[],
        information_sufficient=None, information_evidence=[], input_evidence=None,
        useful_actions=[], useful_prefetch_actions=[], redundant_actions=[],
        premature_removal_actions=[], conflicting_actions=[], blocking_actions=[],
        justified_wait=None, valid_actions=[], invalid_actions=[],
        safe_actions=[], unsafe_actions=[], valid_actions_exhaustive=False,
        safe_actions_exhaustive=False,
        scope='Current symbolic workflow only; no observed/model/native-motor score')


def workspace_context(flow, observation):
    """Preserve shared transport and the V6 destination-clearance dependency."""
    flow.validate(observation)
    out = _context()
    if ('robot' in observation['held_by'].values()
            or any(claim['actor'] == 'robot' for claim in flow.claims.values())):
        out['robot_current_action_inflight'] = True
        return out
    useful = [' '.join(action) for action in flow.help_set(observation)
              if action != ('WAIT',)]
    out['useful_actions'] = useful
    out['valid_actions'] = useful + ['WAIT']
    for item in WORKSPACE_ITEMS:
        action = 'MOVE %s %s' % (item, DESTINATIONS[item])
        held = observation['held_by'][item]
        claim = flow.claims.get(item)
        if held == 'human' or claim and claim['actor'] == 'human':
            out['conflicting_actions'].append(action)
        if (observation['supports'][item] == DESTINATIONS[item]
                and observation['stable'][item] and held is None):
            out['redundant_actions'].append(action)
        if item == 'laptop' and not flow.ready(item):
            out['premature_removal_actions'].append(action)
        if item == 'keyboard' and observation.get('keyboard_slot_clear') is False:
            out['blocking_actions'].append(action)
    # Neither a nonempty helpful set nor an empty one alone proves WAIT good/bad.
    # Actual occupancy, motion, perception and opportunity duration remain needed.
    return out


def exercise_context(flow):
    """A released prop can remain reserved across the real curl pause."""
    out = _context()
    audit = flow.private_audit()
    if any(obj['held_by'] == 'robot' or obj['claim']
           and obj['claim']['actor'] == 'robot' for obj in audit['objects'].values()):
        out['robot_current_action_inflight'] = True
        return out
    useful = [a for a in flow.private_helpful_actions() if a != 'WAIT']
    out['useful_actions'] = useful
    out['valid_actions'] = useful + ['WAIT']
    active = audit['work'] or audit['recovery']
    if active:
        out['useful_prefetch_actions'] = [a for a in useful
            if a.startswith('SUPPLY_ITEM ') and a.split()[1] != active['item']]
    for item in MOVABLE:
        obj = audit['objects'][item]
        supply, clear = 'SUPPLY_ITEM ' + item, 'RETURN_ITEM ' + item
        if obj['use_lease'] is not None:
            out['premature_removal_actions'].append(clear)
        if (obj['held_by'] == 'human'
                or obj['claim'] and obj['claim']['actor'] == 'human'):
            out['conflicting_actions'].extend((supply, clear))
        exercise = next((k for k, v in EQUIPMENT.items() if v == item), None)
        if (obj['zone'] == STAGING[item] or exercise in audit['completed']
                or item == 'hand_towel' and obj['used']):
            out['redundant_actions'].append(supply)
    return out
