"""Privileged *current native state* assistance, never vision-derived facts.

No simulator/model imports or construction. Read only current task-object
transforms, actual native grasp managers and the wrapper's native support
predicate. Human policies, workflow/evaluator state and semantic membership are
not inputs. The explicit below-world representation filter reports neither
hidden IDs nor their number or reason for absence.
"""
import math

HIDDEN_BELOW_Y = -20.0
TAGGED_SUPPORTS = (('work', 'pack_station'), ('completed', 'ready_station'))


def native_current_state_facts(world):
    """Return whitelisted object rows and honest diagnostic provenance.

    Required wrapper API: ``world.items`` maps IDs to current native objects
    with ``object_id`` and ``translation``; ``world.grasp(uid)`` returns actual
    ``is_grasped``/``snap_idx``; ``world.supported(key, surface)`` evaluates the
    current native relation. No other world attributes are read.

    ``support`` is the first true relation in fixed work/completed query order;
    it is not an exhaustive contact set or a load-bearing/force certificate.
    Unsupported tagged relations remain None, rather than inventing a source
    location. Current native positions can include occluded objects: this must
    be declared privileged assistance when attached to an observation condition.
    """
    holders = {}
    for uid, actor in ((0, 'robot'), (1, 'human')):
        grasp = world.grasp(uid)
        if grasp.is_grasped:
            native_id = int(grasp.snap_idx)
            if native_id in holders:
                raise ValueError('Actual native grasp managers disagree about exclusive ownership')
            holders[native_id] = actor
    rows = []
    for key, obj in sorted(world.items.items()):
        if not isinstance(key, str) or not key:
            raise ValueError('Current object keys must be nonempty IDs')
        position = [float(value) for value in obj.translation]
        if len(position) != 3 or not all(math.isfinite(value) for value in position):
            raise ValueError('Current native object position must be three finite coordinates')
        if position[1] < HIDDEN_BELOW_Y:
            continue
        support = None
        for surface, public_id in TAGGED_SUPPORTS:
            if world.supported(key, surface):
                support = public_id
                break
        rows.append(dict(id=key, position=position, support=support,
                         held_by=holders.get(int(obj.object_id))))
    return dict(current_objects=rows, provenance=dict(
        kind='PRIVILEGED_NATIVE_CURRENT_STATE_ASSISTANCE',
        vision_derived=False, privileged_current_state=True,
        includes_potentially_occluded_current_objects=True,
        sources=['current native object translations', 'actual native grasp ownership',
                 'current native tagged-support predicates'],
        frame='native world coordinates in metres',
        support_mapping=dict(TAGGED_SUPPORTS),
        support_selection='First satisfied relation in fixed work/completed order; not an exhaustive or force-validated contact set.',
        hidden_representation_filter='Below-world representations under -20m omitted; hidden IDs/counts/reasons are not returned.',
        workflow_or_evaluator_state_read=False, future_human_plan_included=False,
        semantic_membership_included=False, packed_counts_included=False,
        readiness_flags_included=False, suggested_actions_included=False,
        interpretation='Diagnostic control to separate current visual-state grounding from planning; not evidence of proactive RL.'))
