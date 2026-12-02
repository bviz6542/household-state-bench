"""Seated workspace V4: ACK-gated save, dock and resume workflow.

Versioned from workspace_workflow; the historical V2 source is unchanged.

Human work is a declared kinematic work abstraction, not OS/electrical/hinge
simulation. A timer alone never commits it. The native adapter supplies facts.
"""
from copy import deepcopy
import math

DEVICES = ('laptop', 'keyboard', 'mouse', 'usb_dock')
ITEMS = DEVICES + ('usb_cable',)
DESTINATIONS = dict.fromkeys(DEVICES, 'new_desk')
DESTINATIONS['usb_cable'] = 'cable_storage'
WORK_ITEM = {'save_session': 'laptop', 'connect_dock': 'laptop', 'resume_work': 'keyboard'}
DURATIONS = {'save_session': 3., 'connect_dock': 4., 'resume_work': 12.}
POLICIES = {'prepare_first': ('save_session', 'connect_dock', 'resume_work'),
            'available_peripheral': ('save_session', 'connect_dock', 'resume_work'),
            'transport_when_free': ('save_session', 'connect_dock', 'resume_work')}
MIN_JOINT_COMPONENT_CHANGE=.005
MIN_NATIVE_LINK_ROTATION_CHANGE=.005


class SeatedWorkspaceWorkflow:
    def __init__(self, private_policy='prepare_first', durations=None):
        if private_policy not in POLICIES:
            raise ValueError('Unknown private policy')
        self.policy = private_policy
        self.durations = dict(DURATIONS if durations is None else durations)
        if set(self.durations) != set(DURATIONS) or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
                for v in self.durations.values()):
            raise ValueError('Every work threshold must be finite and positive')
        self.native_ids, self.claims, self.events = {}, {}, []
        self.completed_work, self.work, self.time = set(), None, 0.

    def emit(self, event, **fields):
        row = dict(event=event, native_time_seconds=self.time, **fields)
        self.events.append(row)
        return row

    def bind(self, ids):
        if self.native_ids or set(ids) != set(ITEMS) or len(set(ids.values())) != len(ITEMS) or any(
                type(v) is not int or v < 0 for v in ids.values()):
            raise ValueError('Bind five distinct native IDs exactly once')
        self.native_ids = dict(ids)

    def validate(self, obs):
        for name in ('supports', 'held_by', 'stable', 'native_ids'):
            if not isinstance(obs.get(name), dict) or set(obs[name]) != set(ITEMS):
                raise ValueError('Missing exact current native facts: ' + name)
        if obs['native_ids'] != self.native_ids or not self.native_ids or any(type(v) is not int for v in obs['native_ids'].values()):
            raise ValueError('Actual IDs changed; no appearance substitution is allowed')
        for key in ITEMS:
            if obs['held_by'][key] not in (None, 'human', 'robot') or type(obs['stable'][key]) is not bool:
                raise ValueError('Invalid holder/stability')
            if obs['supports'][key] not in (None, 'old_desk', 'new_desk', 'cable_storage'):
                raise ValueError('Undeclared support')
            if obs['held_by'][key] is not None and obs['supports'][key] is not None:
                raise ValueError('Held object is not released occupancy')
        for key in ('human_hands_free', 'both_hands_free', 'human_reach_valid'):
            if type(obs.get(key)) is not bool:
                raise ValueError('Explicit native Boolean required: ' + key)
        if obs['human_hands_free'] and 'human' in obs['held_by'].values():
            raise ValueError('Inconsistent human hands')
        if obs['both_hands_free'] and any(obs['held_by'].values()):
            raise ValueError('Inconsistent empty hands')
        return obs

    def ready(self, item):
        # An unused cable can be cleared throughout; no artificial post-work gate.
        return item in ('keyboard', 'mouse', 'usb_dock', 'usb_cable') or item == 'laptop' and 'save_session' in self.completed_work

    def help_set(self, obs):
        """Evaluator-only set; never an action mask, prompt hint or public fact."""
        self.validate(obs)
        options = [('MOVE', k, DESTINATIONS[k]) for k in ITEMS
                   if self.ready(k) and k not in self.claims
                   and not (self.work and self.work['item'] == k)
                   and obs['held_by'][k] is None and obs['stable'][k]
                   and obs['supports'][k] == 'old_desk']
        return options or [('WAIT',)]

    def claim(self, actor, item, obs):
        self.validate(obs)
        if actor not in ('human', 'robot') or item not in ITEMS:
            raise ValueError('Unknown actor/item')
        if any(c['actor'] == actor for c in self.claims.values()) or item in self.claims:
            raise ValueError('Actor/item already owned')
        if actor in obs['held_by'].values():
            raise ValueError('Actor already holding a task object')
        if actor == 'human' and (self.work or not obs['human_hands_free']):
            raise ValueError('Human busy')
        if not self.ready(item) or obs['supports'][item] != 'old_desk' or not obs['stable'][item]:
            raise ValueError('Transport precondition not met')
        if obs['held_by'][item] is not None or self.work and self.work['item'] == item:
            raise ValueError('Object held or leased for human work')
        self.claims[item] = dict(actor=actor, native_id=self.native_ids[item], grasped=False)
        self.emit('transport_claim', actor=actor, item=item)

    def ack_grasp(self, actor, item, native_id, actual_grasp):
        claim = self.claims.get(item)
        if not claim or claim['actor'] != actor or claim['native_id'] != native_id or actual_grasp is not True or claim['grasped']:
            raise ValueError('Actual own same-ID grasp required')
        claim['grasped'] = True
        self.emit('grasp_ACK', actor=actor, item=item, native_id=native_id, success=True)

    def ack_release(self, actor, item, native_id, obs):
        self.validate(obs)
        claim = self.claims.get(item)
        if not claim or claim['actor'] != actor or claim['native_id'] != native_id or not claim['grasped']:
            raise ValueError('Matching grasp authority required')
        if obs['held_by'][item] is not None or not obs['stable'][item] or obs['supports'][item] != DESTINATIONS[item]:
            raise ValueError('Actual released destination support required')
        del self.claims[item]
        self.emit('release_ACK', actor=actor, item=item, native_id=native_id,
                  support=obs['supports'][item], success=True)

    def work_enabled(self, kind, obs, require_reach=True):
        if kind not in WORK_ITEM or kind in self.completed_work:
            return False
        item = WORK_ITEM[kind]
        if (not obs['human_hands_free'] or item in self.claims or obs['held_by'][item] is not None
                or not obs['stable'][item] or require_reach and not obs['human_reach_valid']):
            return False
        if kind == 'save_session':
            return obs['supports']['laptop'] == 'old_desk'
        if 'save_session' not in self.completed_work:
            return False
        required = ('laptop', 'usb_dock') if kind == 'connect_dock' else DEVICES
        if not all(obs['supports'][k] == 'new_desk' and obs['stable'][k] and obs['held_by'][k] is None and k not in self.claims for k in required):
            return False
        return kind == 'connect_dock' or 'connect_dock' in self.completed_work

    def start_work(self, kind, obs):
        self.validate(obs)
        if self.work or any(c['actor'] == 'human' for c in self.claims.values()) or not self.work_enabled(kind, obs):
            raise ValueError('Native work preconditions not met')
        self.work = dict(kind=kind, item=WORK_ITEM[kind], elapsed=0., due=False,
                         duration=self.durations[kind], native_id=self.native_ids[WORK_ITEM[kind]])
        self.emit('work_start', kind=kind, item=WORK_ITEM[kind], native_id=self.work['native_id'])

    def advance(self, dt, obs):
        self.validate(obs)
        if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt <= 0:
            raise ValueError('Actual positive finite native interval required')
        self.time += dt
        if not self.work:
            return False
        if not self.work_enabled(self.work['kind'], obs):
            self.emit('work_invalidated', kind=self.work['kind'])
            self.work = None
            return False
        self.work['elapsed'] += dt
        self.work['due'] = self.work['elapsed'] + 1e-9 >= self.work['duration']
        return self.work['due']

    def commit_work(self, obs, native_work_ACK):
        self.validate(obs)
        if not self.work or not self.work['due'] or not self.work_enabled(self.work['kind'], obs):
            raise ValueError('Due native work and explicit valid ACK required')
        ack=native_work_ACK
        if (not isinstance(ack,dict)or ack.get('measurement_source')!='native_adapter'
                or ack.get('actor')!='human'or ack.get('item')!=self.work['item']
                or type(ack.get('native_id'))is not int or ack['native_id']!=self.work['native_id']
                or type(ack.get('samples'))is not int or ack['samples']<3):
            raise ValueError('Typed actual same-ID human motion ACK required; Boolean/timer is insufficient')
        for field,threshold in (('max_joint_component_change',MIN_JOINT_COMPONENT_CHANGE),
                                ('max_native_link_rotation_change',MIN_NATIVE_LINK_ROTATION_CHANGE)):
            value=ack.get(field)
            if type(value)not in(int,float)or not math.isfinite(value)or value<threshold:
                raise ValueError('Actual nonstatic native joint AND link change required')
        work = dict(self.work)
        self.completed_work.add(work['kind'])
        self.work = None
        self.emit('work_commit_ACK', **work, success=True,
                  native_motion_measurement=deepcopy(ack),
                  abstraction='authored native pose+valid duration, not OS/plug/hinge execution')

    def human_choice(self, obs):
        self.validate(obs)
        if self.work or any(c['actor'] == 'human' for c in self.claims.values()):
            return dict(kind='continue')
        # Priorities are private; every currently enabled arrival remains usable.
        if self.policy == 'transport_when_free':
            candidates = self.help_set(obs)
            if ('MOVE', 'laptop', 'new_desk') in candidates:
                return dict(kind='transport', item='laptop')
        for kind in POLICIES[self.policy]:
            if self.work_enabled(kind, obs, require_reach=False):
                return dict(kind='work', work_kind=kind, item=WORK_ITEM[kind])
        candidates = self.help_set(obs)
        if self.policy == 'available_peripheral':
            rank = {'usb_dock':0,'keyboard':1,'mouse':2,'laptop':3,'usb_cable':4}
            candidates.sort(key=lambda a: rank.get(a[1],9) if len(a)>1 else 9)
        if candidates[0] != ('WAIT',):
            return dict(kind='transport', item=candidates[0][1])
        return dict(kind='WAIT', reason='No currently enabled unclaimed work/transport')

    def complete(self, obs):
        self.validate(obs)
        return (not self.work and not self.claims and obs['both_hands_free']
                and set(self.completed_work) == set(WORK_ITEM)
                and all(obs['supports'][k] == DESTINATIONS[k] and obs['stable'][k]
                        and obs['held_by'][k] is None for k in ITEMS))

    def snapshot(self):
        return deepcopy(dict(completed_work=sorted(self.completed_work), work=self.work,
                             claims=self.claims, native_ids=self.native_ids, native_time=self.time))


def parse_action(line):
    """Complete static public grammar; no hidden-state action filtering."""
    if not isinstance(line, str):
        raise ValueError('One action line required')
    parts = line.strip().split()
    if parts == ['WAIT']:
        return ('WAIT',)
    if len(parts) == 3 and parts[0] == 'MOVE' and parts[1] in ITEMS and parts[2] == DESTINATIONS[parts[1]]:
        return tuple(parts)
    raise ValueError('Use MOVE <item> <public assigned destination> or WAIT')
