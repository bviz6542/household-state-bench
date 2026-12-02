"""Private finite human preferences for V2; never part of model observations.

All preferences use the same public prerequisites/capabilities. This is an
authored controller, not a measured human distribution or a unique robot GT.
"""
from .hygiene_v2_workflow import MAP, NEEDS, PRIOR, WORKS, STATION

POLICIES = {
    'face_hair_teeth': ('WashFace','ShampooHair','BrushTeeth','TowelDry',
                        'Moisturize','BlowDryHair','ChangeClothes','Sleep'),
    'teeth_face_hair': ('BrushTeeth','WashFace','ShampooHair','TowelDry',
                        'BlowDryHair','Moisturize','ChangeClothes','Sleep'),
    'hair_teeth_face': ('ShampooHair','BrushTeeth','WashFace','TowelDry',
                        'Moisturize','BlowDryHair','ChangeClothes','Sleep'),
}

def choose_human(flow, policy):
    """Return one private intention; execute/ACK nothing and never force WAIT.

    Try another ready personal work when a preferred one is unavailable. Fetch
    a missing next-stage prop only after its public work prerequisites hold.
    Clear remaining released used tools before going to bed, rather than wake
    up solely to satisfy an evaluator. Other actors retain the same transport.
    """
    order=POLICIES[policy]
    if flow.active_work is not None or flow.hands['human'] is not None or 'human' in flow.transports:
        return None
    helpful=flow.helpful_transports()
    returns=tuple(p for p in helpful if p[0]=='RETURN_ITEM')
    ready=flow.ready_works()
    if ready==('Sleep',) and returns:
        return returns[0]
    for work in order:
        if work in ready:return ('HUMAN_WORK',work)
    for work in order:
        if work in flow.completed or not set(PRIOR[work])<=flow.completed:continue
        for item in NEEDS[work]:
            if ('SUPPLY_ITEM',item) in helpful:return ('SUPPLY_ITEM',item)
    if returns:return returns[0]
    return ('WAIT',None)

def validate_preferences():
    for order in POLICIES.values():
        if len(order)!=len(WORKS) or set(order)!=set(WORKS):raise ValueError('Same eight works required')
        done=set()
        for work in order:
            if not set(PRIOR[work])<=done:raise ValueError('Preference violates public prerequisites')
            done.add(work)
    return True
