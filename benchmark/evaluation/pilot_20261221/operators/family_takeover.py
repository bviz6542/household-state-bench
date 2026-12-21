"""Optional v21 family rule. Install on the trial instance before trial.run().
The source checkout, robot action interface and default human policy stay intact.
Call install(trial) after native_driver_class(version='v21')(...).
"""
from copy import deepcopy

BAG_SLOT = 'active_bag_slot'
WAITING_BAG_SLOT = 'bag_waiting_slot'

def install(trial):
    """Activate only once the robot's final skill has returned feedback.

    Selection goes through enabled_human_choices. The original driver still has
    to navigate, grasp, physically clear the old slot, place and acknowledge.
    """
    if hasattr(trial, 'bag_takeovers'):
        raise ValueError('Takeover already installed')
    flow = trial.flow
    original = flow.private_next_step
    trial.bag_takeovers = []

    def select():
        if (trial.passive_tail_started_tick is None or flow._activity
                or flow._busy('human') or flow._active_bag is not None
                or flow._slots[BAG_SLOT] is not None or not flow._slots[WAITING_BAG_SLOT]):
            return original()
        bag = flow._slots[WAITING_BAG_SLOT]
        for choice in flow.enabled_human_choices():
            if (choice['kind'] == 'SupplyBag' and choice['object_id'] == bag
                    and choice['destination'] == BAG_SLOT):
                if (trial.model_requests != trial.max_decisions
                        or len(trial.robot_feedback) != trial.max_decisions):
                    raise RuntimeError('Passive tail started before last feedback')
                if not trial.bag_takeovers or trial.bag_takeovers[-1]['tick'] != trial.w.tick:
                    trial.bag_takeovers.append(dict(tick=trial.w.tick, choice=deepcopy(choice),
                        prior=original(), state=flow.current_progress()))
                    trial.w.write('human_bag_takeovers.json', trial.bag_takeovers)
                return choice
        return original()

    flow.private_next_step = select
    return trial

def install_reach_margin(trial):
    """Limit the endpoint search on this trial only. Keep the native geometry tests."""
    from types import MethodType, FunctionType
    if not hasattr(trial, 'bag_takeovers'):
        raise ValueError('Use install(trial) before enabling close approaches')
    if getattr(trial,'conservative_approach',False):
        raise ValueError('Reach margin already installed')
    for name in ('route_transport_destination','begin_transport_putdown'):
        func = getattr(trial, name).__func__
        local = dict(func.__globals__)
        check = local['optimistic_human_table_reach']
        def restrict(*args, _current=check, **kw):
            row = _current(*args, **kw)
            if (trial.passive_tail_started_tick is not None and kw.get('body_motion')
                    and row['accepted'] and row['optimistic_required_m'] > .62):
                return dict(row, accepted=False, original_necessary_pass=True, extra_reach_margin=True)
            return row
        local['optimistic_human_table_reach'] = restrict
        scoped = FunctionType(func.__code__, local, func.__name__, func.__defaults__, func.__closure__)
        scoped.__kwdefaults__ = func.__kwdefaults__
        setattr(trial,name,MethodType(scoped,trial))
    trial.conservative_approach = True
    return trial
