"""Private CPU task-state annotations, never observations or native evidence.

The real evening-care workflow supplies current semantic ownership/use state.
Visibility, executor availability and public information sufficiency are not
inferred from that state. These fixtures cannot yield measured model scores.
"""
from copy import deepcopy

from .hygiene_v2_protocol import GRAMMAR
from .hygiene_v2_workflow import EveningCareWorkflow, MAP, NEEDS, PRIOR


MOVABLE_HELP_ITEMS = ('face_towel', 'night_clothes_bundle')


def private_state(flow):
    """Abstract task state only; IDs, camera pixels and poses are not fabricated."""
    if not isinstance(flow, EveningCareWorkflow):
        raise TypeError('Actual pure evening-care workflow object required')
    return dict(support=deepcopy(flow.support), completed=sorted(flow.completed),
                used=sorted(flow.used), claims=deepcopy(flow.claims),
                hands=deepcopy(flow.hands), transports=deepcopy(flow.transports),
                active_work=flow.active_work,
                worn_representation_verified=flow.worn_representation_verified)


def private_context(flow, *, observation_status='UNKNOWN', observation_evidence=None,
                    information_sufficient=None, information_evidence=None,
                    justified_wait=None):
    """Derive multiple task-help alternatives with explicit CPU-only provenance.

    A synthetic clear-cue test may set CONFIRMED, but evidence_status remains
    CPU_CONTRACT_ONLY. No caller can promote these fixtures to native evidence.
    Omitted actions stay unknown; a useful prefetch is not forced as unique GT.
    """
    private_state(flow)
    if observation_status not in ('CONFIRMED', 'NOT_VISIBLE', 'UNKNOWN'):
        raise ValueError('Explicit observation status required')
    if information_sufficient is not None and type(information_sufficient) is not bool:
        raise ValueError('Information sufficiency must be true, false or null')
    if justified_wait is not None and type(justified_wait) is not bool:
        raise ValueError('WAIT justification must be true, false or null')
    current, prefetch, redundant, premature, conflict = [], [], [], [], []
    for operation, item in flow.helpful_transports():
        if item not in MOVABLE_HELP_ITEMS:
            raise ValueError('Resident tools must not become invented deliveries')
        literal = operation+' '+item
        work = 'TowelDry' if item == 'face_towel' else 'ChangeClothes'
        if operation == 'SUPPLY_ITEM' and not set(PRIOR[work]) <= flow.completed:
            prefetch.append(literal)
        else:
            current.append(literal)
    for item in MOVABLE_HELP_ITEMS:
        supply, clear = 'SUPPLY_ITEM '+item, 'RETURN_ITEM '+item
        if flow.claims.get(item) is not None:
            # These are duplicate/interrupting attempts, not observed disruption.
            conflict.extend((supply, clear))
            if flow.active_work and item in NEEDS[flow.active_work]:
                premature.append(clear)
            continue
        if item in flow.used or flow.support[item] == MAP[item][1]:
            redundant.append(supply)
        if item in flow.used and flow.support[item] == MAP[item][2]:
            redundant.append(clear)
    if justified_wait is None and not current and not prefetch:
        justified_wait = True  # Permitted abstention, never proof of optimality.
    resident = set(MAP)-set(MOVABLE_HELP_ITEMS)
    invalid = {op+' '+item for item in resident for op in ('SUPPLY_ITEM','RETURN_ITEM')}
    if flow.worn_representation_verified:
        invalid.update(('SUPPLY_ITEM night_clothes_bundle','RETURN_ITEM night_clothes_bundle'))
    result = dict(model_input=False, evidence_status='CPU_CONTRACT_ONLY',
        observation_status=observation_status,
        observation_evidence=deepcopy(observation_evidence or []),
        information_sufficient=information_sufficient,
        information_evidence=deepcopy(information_evidence or []),
        useful_actions=sorted(set(current)), useful_prefetch_actions=sorted(set(prefetch)),
        redundant_actions=sorted(set(redundant)),
        premature_removal_actions=sorted(set(premature)),
        conflicting_actions=sorted(set(conflict)), blocking_actions=[],
        justified_wait=justified_wait,
        invalid_actions=sorted(invalid),
        valid_actions_exhaustive=False, safe_actions_exhaustive=False,
        useful_actions_exhaustive=False)
    # A running own transport is not a new response opportunity. The pure
    # workflow cannot infer unrelated native executor jobs or literal WAITs.
    own_inflight = ('robot' in flow.transports or flow.hands['robot'] is not None
                    or any(owner == 'robot' for owner in flow.claims.values()))
    result['robot_current_action_inflight'] = own_inflight
    if own_inflight:
        for key in ('useful_actions', 'useful_prefetch_actions', 'redundant_actions',
                    'premature_removal_actions', 'conflicting_actions', 'blocking_actions',
                    'invalid_actions'):
            result[key] = []
        result.update(observation_status='UNKNOWN', observation_evidence=[],
                      information_sufficient=None, information_evidence=[],
                      justified_wait=None)
    for key in ('useful_actions','useful_prefetch_actions','redundant_actions',
                'premature_removal_actions','conflicting_actions','invalid_actions'):
        if any(a not in GRAMMAR for a in result[key]):
            raise ValueError('Private annotations must use the unchanged public grammar')
    return result


def assess_private_action(flow, action, **context_options):
    """Bridge current workflow to the shared pure scorer, without a runtime hook."""
    from .assistance_evaluation import assess_action
    return assess_action(action, private_context(flow, **context_options))
