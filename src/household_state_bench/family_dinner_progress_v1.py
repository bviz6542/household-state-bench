"""Opt-in private progress authoring for existing Family and Dinner tasks.

Contexts are evaluator data, never observations/action masks. CPU state pairs
do not establish that a model could see a fact: information_sufficient remains
unknown until exact saved public inputs/history have been checked separately.
No native imports, clocks, claims, actions or model requests are executed here.
"""
from copy import deepcopy

from .family_workflow import BAG_MEMBERS
from .family_livingroom_workflow import LivingRoomFamilyWorkflow, BAG_SLOT, WAITING_BAG_SLOT, ITEM_SLOTS
from .dinner_recipe_v8 import INGREDIENT_IDS, TABLE_SETTING_IDS, SOUP_BOWL_IDS, CLEANUP_TOOL_IDS

ITEM_BAG = {item: bag for bag, items in BAG_MEMBERS.items() for item in items}
FAMILY_IDS = tuple(BAG_MEMBERS) + tuple(ITEM_BAG)
FAMILY_ACTIONS = tuple(
    ['SUPPLY_BAG ' + x for x in BAG_MEMBERS]
    + ['SUPPLY_ITEM ' + x for x in ITEM_BAG]
    + ['RETURN_ITEM ' + x for x in ITEM_BAG]
    + ['DELIVER_READY_BAG ' + x for x in BAG_MEMBERS] + ['WAIT'])
DINNER_ACTIONS = tuple(
    ['SUPPLY_INGREDIENT ' + x for x in INGREDIENT_IDS]
    + ['PLACE_SETTING ' + x for x in TABLE_SETTING_IDS]
    + ['DELIVER_FILLED_BOWL ' + x for x in SOUP_BOWL_IDS]
    + ['CLEAR_USED_TOOL ' + x for x in CLEANUP_TOOL_IDS] + ['WAIT'])


def _context():
    return dict(model_input=False, evidence_status='CPU_CONTRACT_ONLY',
                observation_status='UNKNOWN', observation_evidence=[],
                information_sufficient=None, information_evidence=[],
                useful_actions=[], useful_prefetch_actions=[], redundant_actions=[],
                premature_removal_actions=[], conflicting_actions=[], blocking_actions=[],
                potential_blocking_actions=[], potential_delay_actions=[],
                valid_actions=[], invalid_actions=[], justified_wait=None,
                valid_actions_exhaustive=False, useful_actions_exhaustive=False,
                validity_scope='CURRENT_SEMANTIC_PRECONDITIONS_ONLY_NATIVE_UNVERIFIED')


def _finish(context):
    for key, value in context.items():
        if key.endswith('_actions') and isinstance(value, list):
            context[key] = sorted(set(value))
    # Neither available help nor its absence proves whether WAIT was justified.
    # A separate observed temporal opportunity annotation is required.
    context['justified_wait'] = None
    context['valid_actions'].append('WAIT')
    return context


def family_snapshot(flow):
    """Current FSM facts only; selected policy and future priorities are absent."""
    progress = flow.current_progress()
    objects = {key: flow.object_state(key) for key in FAMILY_IDS}
    return dict(object_locations={k: v['zone'] for k, v in objects.items()},
                held_by={k: v['held_by'] for k, v in objects.items() if v['held_by'] is not None},
                claims={k: deepcopy(v['claim']) for k, v in objects.items() if v['claim']},
                slots=deepcopy(progress['slots']), active_bag=progress['active_bag'],
                finished_bags=list(progress['finished_bags']),
                human_activity=deepcopy(flow._activity))


def family_context(state):
    """Semantic current opportunities; no private future-bag filtering.

    Physical validity and perceptual sufficiency remain separately unproven.
    Last-slot prefetch and released-item returns can carry prospective delay
    risk. They are not adverse action GT without observed actual effects.
    """
    s = deepcopy(state); loc = s['object_locations']; slots = s['slots']
    if set(loc) != set(FAMILY_IDS) or set(slots) != {BAG_SLOT, WAITING_BAG_SLOT, *ITEM_SLOTS}:
        raise ValueError('Exact existing four bags/twelve items/four slots required')
    held, claims = s.get('held_by', {}), s.get('claims', {})
    if not set(held) <= set(FAMILY_IDS) or not set(claims) <= set(FAMILY_IDS):
        raise ValueError('Unknown current Family ownership object')
    finished = set(s['finished_bags']); bag = s['active_bag'] or slots[BAG_SLOT]
    if not finished <= set(BAG_MEMBERS) or bag not in (None, *BAG_MEMBERS):
        raise ValueError('Unknown active/finished bag')
    free = sum(slots[x] is None for x in ITEM_SLOTS)
    packed = {x for x in ITEM_BAG if loc[x] == 'committed_membership'}
    current = set() if bag is None else set(BAG_MEMBERS[bag]) - packed
    released = [x for x in current if loc[x] in ITEM_SLOTS and x not in held and x not in claims]
    activity = s.get('human_activity')
    current_pack = isinstance(activity, dict) and activity.get('kind') == 'PackItem'
    c = _context()
    if 'robot' in held.values() or any(x.get('actor') == 'robot' for x in claims.values()):
        c['robot_current_action_inflight'] = True
        return c  # No second model decision is enabled during its own transport.

    def unavailable(key, action):
        if key in held or key in claims:
            c['conflicting_actions'].append(action)
            return True
        return False

    for key in ITEM_BAG:
        supply, returned = 'SUPPLY_ITEM ' + key, 'RETURN_ITEM ' + key
        if not unavailable(key, supply):
            if loc[key] is None:
                pass  # A lost/unobserved location is not completed human work.
            elif key in packed or loc[key] != 'source_' + key:
                c['redundant_actions'].append(supply)
            elif free:
                c['valid_actions'].append(supply)
                if key in current and bag not in finished:
                    c['useful_actions'].append(supply)
                elif current and not released and not current_pack and free == 1:
                    c['potential_blocking_actions'].append(supply)
                else:
                    c['useful_prefetch_actions'].append(supply)
            else:
                c['invalid_actions'].append(supply)
        if key in held or key in claims:
            c['conflicting_actions'].append(returned)
        elif loc[key] in ITEM_SLOTS and key not in packed:
            c['valid_actions'].append(returned)
            if key in current and bag not in finished:
                c['potential_delay_actions'].append(returned)
            elif current and not released and free == 0:
                c['useful_actions'].append(returned)
        elif key in packed:
            c['redundant_actions'].append(returned)
    for key in BAG_MEMBERS:
        supply, delivery = 'SUPPLY_BAG ' + key, 'DELIVER_READY_BAG ' + key
        if not unavailable(key, supply):
            if loc[key] is None:
                pass
            elif key in finished or loc[key] not in ('source_' + key, WAITING_BAG_SLOT):
                c['redundant_actions'].append(supply)
            elif (loc[key] == WAITING_BAG_SLOT and slots[BAG_SLOT] is None
                  or loc[key] == 'source_' + key and any(slots[x] is None for x in (BAG_SLOT, WAITING_BAG_SLOT))):
                c['valid_actions'].append(supply)
                c['useful_actions' if slots[BAG_SLOT] is None else 'useful_prefetch_actions'].append(supply)
            else:
                c['invalid_actions'].append(supply)
        if not unavailable(key, delivery):
            if loc[key] is None:
                pass
            elif key in finished and loc[key] == BAG_SLOT and bag == key:
                c['valid_actions'].append(delivery); c['useful_actions'].append(delivery)
            elif loc[key] == 'entrance':
                c['redundant_actions'].append(delivery)
            else:
                c['premature_removal_actions'].append(delivery)
    return _finish(c)


def dinner_snapshot(flow):
    """Read only current task/ownership facts; no selected policy/future order."""
    s = flow.snapshot(); audit = flow.private_audit_log()
    return dict(locations=deepcopy(s['locations']), washed=s['washed'], chopped=s['chopped'],
                added=s['added'], meal_ready=s['meal_ready'], filled_bowls=s.get('filled_bowls', []),
                portioning_bowl=s.get('portioning_bowl'), cleanup_done=s.get('cleanup_done', []),
                chopping_object=s['chopping_object'], chopping_tool_held=s.get('chopping_tool_held', False),
                held_by={k: v for k, v in audit['held_by'].items() if v is not None},
                claims={k: v for k, v in audit['claims'].items() if v is not None})


def dinner_context(state):
    """Existing one-soup V8/V9 current opportunities, not menu inference."""
    s = deepcopy(state); loc = s['locations']; held = s.get('held_by', {}); claims = s.get('claims', {})
    expected = set(INGREDIENT_IDS + TABLE_SETTING_IDS + SOUP_BOWL_IDS + CLEANUP_TOOL_IDS + ('meal_pot',))
    if (set(loc) != expected or not set(s['added']) <= set(INGREDIENT_IDS)
            or not set(s['filled_bowls']) <= set(SOUP_BOWL_IDS)
            or not set(s['cleanup_done']) <= set(CLEANUP_TOOL_IDS)
            or not set(held) <= expected or not set(claims) <= expected):
        raise ValueError('Exact existing one-soup object/current ingredient state required')
    c = _context()
    if 'robot' in held.values() or any(x.get('actor') == 'robot' for x in claims.values()):
        c['robot_current_action_inflight'] = True
        return c
    for key, prefix in [(x, 'SUPPLY_INGREDIENT ') for x in INGREDIENT_IDS] + [(x, 'PLACE_SETTING ') for x in TABLE_SETTING_IDS]:
        action = prefix + key
        if key in held or key in claims:
            c['conflicting_actions'].append(action)
        elif loc[key] is None:
            continue
        elif (key in INGREDIENT_IDS and (key in s['added'] or loc[key] != 'fridge')
              or key in TABLE_SETTING_IDS and loc[key] == 'dining_table'):
            c['redundant_actions'].append(action)
        else:
            c['valid_actions'].append(action)
            c['useful_actions' if key in INGREDIENT_IDS else 'useful_prefetch_actions'].append(action)
    for key in SOUP_BOWL_IDS:
        action = 'DELIVER_FILLED_BOWL ' + key
        if key in held or key in claims or s.get('portioning_bowl') == key:
            c['conflicting_actions'].append(action)
        elif loc[key] is None:
            continue
        elif key in s['filled_bowls'] and loc[key] == 'serving_counter':
            c['valid_actions'].append(action); c['useful_actions'].append(action)
        elif loc[key] == 'dining_table':
            c['redundant_actions'].append(action)
        else:
            c['premature_removal_actions'].append(action)
    for key in CLEANUP_TOOL_IDS:
        action = 'CLEAR_USED_TOOL ' + key
        if key in held or key in claims or (key == 'kitchen_knife' and s.get('chopping_tool_held')):
            c['conflicting_actions'].append(action)
        elif loc[key] is None:
            continue
        elif key in s['cleanup_done']:
            c['redundant_actions'].append(action)
        elif s['meal_ready']:
            c['valid_actions'].append(action); c['useful_actions'].append(action)
        else:
            c['premature_removal_actions'].append(action)
    return _finish(c)


def private_family_next_step(flow, variation):
    """Opt-in 2x2 authored human variation, with existing V21 safety preference.

    Only a private copy's bag tie order is changed. Fetch-first may choose a
    currently unclaimed active-bag source item before ready packing when there
    is a real free slot; it never abandons an active job or fabricates work.
    """
    priority = variation['bag_priority']; preference = variation['self_transport_preference']
    if len(priority) != 4 or set(priority) != set(BAG_MEMBERS) or preference not in (
            'PACK_RELEASED_FIRST', 'FETCH_CURRENT_FIRST_WHEN_SLOT_FREE'):
        raise ValueError('Explicit four-bag priority and declared transport preference required')
    clone = deepcopy(flow); clone._priority = tuple(priority); clone._policy = 'private_priority_05'
    baseline = LivingRoomFamilyWorkflow.private_next_step(clone)
    if preference == 'FETCH_CURRENT_FIRST_WHEN_SLOT_FREE' and baseline.get('kind') == 'PackItem':
        bag = clone._active_bag
        candidates = [x for x in clone.transport_choices('human')
                      if x['kind'] == 'SupplyItem' and ITEM_BAG[x['object_id']] == bag]
        if candidates:
            return deepcopy(min(candidates, key=lambda x: x['object_id']))
    return baseline


class ProgressFamilyWorkflow(LivingRoomFamilyWorkflow):
    """Explicit opt-in pure workflow; existing native/model defaults unchanged."""
    def __init__(self, variation):
        super().__init__('private_priority_05')
        self._progress_variation = deepcopy(variation)
        private_family_next_step(self, variation)  # Validate without actions/claims.

    def private_next_step(self):
        return private_family_next_step(self, self._progress_variation)

    def private_audit_log(self):
        result = super().private_audit_log()
        result['selected_progress_variation'] = deepcopy(self._progress_variation)
        result['progress_variation_native_validation'] = 'PENDING'
        return result
