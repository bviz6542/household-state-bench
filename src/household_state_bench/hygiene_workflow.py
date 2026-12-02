"""Pure personal-care contract. Attestations are measured by a separate adapter.

This module never imports a simulator or treats a timer as work. A successful
pure test proves contract behavior, not bodily cleanliness or native execution.
"""
import copy
import math

ITEMS = ('toothbrush', 'toothpaste', 'rinse_cup', 'face_cleanser', 'face_towel', 'moisturizer')
WORKS = ('BrushTeeth', 'WashFace', 'DryFace', 'Moisturize')
MAP = {
    'toothbrush': ('care_storage_oral_shelf', 'brush_rest_home', 'care_storage_oral_shelf', 'brush_rest_home'),
    'toothpaste': ('care_storage_oral_shelf', 'oral_prep_stage', 'care_storage_oral_shelf', 'care_storage_oral_shelf'),
    'rinse_cup': ('basin_cup_home', 'rinse_cup_stage', 'basin_cup_home', 'basin_cup_home'),
    'face_cleanser': ('care_storage_face_shelf', 'cleanser_stage', 'care_storage_face_shelf', 'care_storage_face_shelf'),
    'face_towel': ('bedroom_linen_home', 'clean_towel_stage', 'bedroom_linen_home', 'used_towel_receiver'),
    'moisturizer': ('bedroom_care_home', 'moisturizer_stage', 'bedroom_care_home', 'bedroom_care_home'),
}
NEEDS = {'BrushTeeth': ('toothbrush', 'toothpaste', 'rinse_cup'), 'WashFace': ('face_cleanser',),
         'DryFace': ('face_towel',), 'Moisturize': ('moisturizer',)}
PRIOR = {'BrushTeeth': (), 'WashFace': (), 'DryFace': ('WashFace',), 'Moisturize': ('DryFace',)}
POLICIES = {
    'oral_first_if_available': WORKS,
    'face_chain_preferred': ('WashFace', 'DryFace', 'Moisturize', 'BrushTeeth'),
    'available_work_with_oral_before_cream_tiebreak': ('WashFace', 'DryFace', 'BrushTeeth', 'Moisturize'),
}
PHASES = {'toothpaste_dispense': ('BrushTeeth', 'toothpaste', True),
          'brush_strokes': ('BrushTeeth', 'toothbrush', True), 'rinse': ('BrushTeeth', 'rinse_cup', True),
          'cleanser_dispense': ('WashFace', 'face_cleanser', False), 'face_rub': ('WashFace', None, False),
          'towel_dry': ('DryFace', 'face_towel', True),
          'moisturizer_dispense': ('Moisturize', 'moisturizer', False), 'lotion_rub': ('Moisturize', None, False)}
USE_PHASE = {'toothpaste': 'toothpaste_dispense', 'toothbrush': 'brush_strokes', 'rinse_cup': 'rinse',
             'face_cleanser': 'cleanser_dispense', 'moisturizer': 'moisturizer_dispense'}


class ContractError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ContractError(message)


class HygieneWorkflow:
    def __init__(self, native_ids):
        require(set(native_ids) == set(ITEMS), 'Exactly six native IDs required')
        require(all(type(v) is int and v >= 0 for v in native_ids.values()), 'Native IDs must be nonnegative integers')
        require(len(set(native_ids.values())) == 6, 'Native IDs must be unique')
        self.ids = dict(native_ids)
        self.support = {k: MAP[k][0] for k in ITEMS}
        self.claims, self.transports = {}, {}
        self.hands = {'human': None, 'robot': None}
        self.phases, self.used, self.completed = set(), set(), set()
        self.human_work = None
        self.releases, self.events = {}, []

    def event(self, kind, **fields):
        row = dict(index=len(self.events), kind=kind, **fields)
        self.events.append(row)
        return row

    def _physical(self, actor, item, evidence):
        require(actor in self.hands and item in ITEMS, 'Unknown actor/item')
        require(evidence.get('measurement_source') == 'native_adapter', 'Native measurement attestation required')
        require(evidence.get('actor') == actor and type(evidence.get('native_id')) is int and
                evidence['native_id'] == self.ids[item], 'Actor/native-ID mismatch')
        require(evidence.get('same_id_verified') is True, 'Same-ID verification missing')

    def return_target(self, item):
        require(item in ITEMS, 'Unknown item')
        return MAP[item][3] if item in self.used else MAP[item][2]

    def check_transport(self, actor, action, item):
        require(actor in self.hands and item in ITEMS, 'Unknown actor/item')
        require(action in ('SUPPLY_ITEM', 'RETURN_ITEM'), 'Unknown transport')
        require(actor not in self.transports and self.hands[actor] is None, 'Actor busy/holding')
        require(item not in self.claims and item not in self.hands.values(), 'Object owned or reserved')
        require(not (action == 'SUPPLY_ITEM' and item == 'face_towel' and item in self.used), 'Used towel cannot become clean supply')
        target = MAP[item][1] if action == 'SUPPLY_ITEM' else self.return_target(item)
        require(self.support[item] != target, 'Already at target; do not invent transport')
        return target

    def begin_transport(self, actor, action, item):
        target = self.check_transport(actor, action, item)
        self.claims[item] = actor
        self.transports[actor] = dict(action=action, item=item, target=target)
        self.event('transport_started', actor=actor, item=item, target=target)
        return target

    def ack_grasp(self, actor, item, evidence):
        self._physical(actor, item, evidence)
        require(self.claims.get(item) == actor and self.hands[actor] is None, 'Exclusive claim/empty hand required')
        require(item not in self.hands.values(), 'Other actor holds item')
        require(evidence.get('grasp_verified') is True, 'Actual grasp ACK required')
        self.hands[actor], self.support[item] = item, None
        self.event('native_grasp_ack', actor=actor, item=item, native_id=self.ids[item])

    def ack_release(self, actor, item, target, evidence):
        self._physical(actor, item, evidence)
        require(self.hands[actor] == item and self.claims.get(item) == actor, 'Releasing wrong item/actor')
        if actor in self.transports:
            require(target == self.transports[actor]['target'], 'Wrong transport destination')
        else:
            allowed = set(MAP[item]) | ({'used_towel_stage'} if item == 'face_towel' else set())
            require(target in allowed, 'Undeclared release support')
        require(evidence.get('released') is True and evidence.get('hand_empty') is True,
                'Native release and empty-hand ACK required')
        require(evidence.get('support_verified') is True and evidence.get('support_id') == target,
                'Current support measurement missing/mismatched')
        self.hands[actor], self.support[item] = None, target
        row = self.event('native_release_ack', actor=actor, item=item, native_id=self.ids[item], support=target)
        self.releases[item] = row
        if actor in self.transports:
            del self.transports[actor]
            del self.claims[item]

    def begin_work(self, work):
        require(work in WORKS and work not in self.completed and self.human_work is None, 'Invalid/active work')
        require(all(x in self.completed for x in PRIOR[work]), 'Work prerequisite incomplete')
        require(self.hands['human'] is None and 'human' not in self.transports, 'Human busy')
        for item in NEEDS[work]:
            require(self.support[item] == MAP[item][1] and item not in self.claims, 'Required prop not released/reachable')
        if work == 'BrushTeeth':
            require(self.releases.get('toothbrush', {}).get('support') == 'brush_rest_home',
                    'Named-actor brush-rest release required')
            self.claims['toothbrush'] = 'human'  # Supported use reservation, not a second grasp.
        self.human_work = work
        self.event('human_work_started', work=work)

    def claim_use(self, item):
        require(self.human_work is not None and item in NEEDS[self.human_work], 'Not a current work tool')
        require(self.hands['human'] is None and item not in self.hands.values(), 'One human grasp only')
        require(self.claims.get(item) in (None, 'human'), 'Other actor owns tool')
        require(self.support[item] == MAP[item][1], 'Tool not at reachable work support')
        if item == 'toothbrush':
            require('toothpaste' in self.used, 'Release toothpaste before grasping brush')
        if item == 'rinse_cup':
            require('toothbrush' in self.used, 'Release brush before grasping cup')
        self.claims[item] = 'human'

    def commit_phase(self, phase, evidence):
        require(phase in PHASES and phase not in self.phases, 'Unknown/repeated phase')
        work, item, grasped = PHASES[phase]
        require(self.human_work == work, 'Wrong active work')
        require(evidence.get('measurement_source') == 'native_adapter', 'Native gesture attestation required')
        require(evidence.get('actor') == 'human' and evidence.get('phase') == phase, 'Gesture identity mismatch')
        require(type(evidence.get('samples')) is int and evidence['samples'] >= 3, 'Actual motion samples missing')
        for field in ('hand_path_length_m', 'max_target_error_m', 'declared_tolerance_m'):
            value = evidence.get(field)
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0, 'Invalid motion measurement')
        require(evidence['hand_path_length_m'] > .005, 'A static pose/timer is not work')
        require(0 < evidence['declared_tolerance_m'] <= .04 and
                evidence['max_target_error_m'] <= evidence['declared_tolerance_m'], 'Gesture fit failed')
        require(evidence.get('work_pose_valid') is True and evidence.get('trajectory_complete') is True,
                'Incomplete path/invalid body pose')
        if item:
            require(self.claims.get(item) == 'human', 'Tool use reservation missing')
            require((self.hands['human'] == item) if grasped else self.hands['human'] is None,
                    'Wrong tool/hand state')
            if not grasped:
                require(self.support[item] == MAP[item][1], 'Supported dispenser moved')
            require(type(evidence.get('native_id')) is int and evidence['native_id'] == self.ids[item],
                    'Gesture tool native ID mismatch')
        else:
            require(self.hands['human'] is None, 'Hands must be free for face rub')
            required = 'cleanser_dispense' if phase == 'face_rub' else 'moisturizer_dispense'
            require(required in self.phases, 'Dispense before application')
        if phase == 'toothpaste_dispense':
            require(self.support['toothbrush'] == 'brush_rest_home' and self.claims.get('toothbrush') == 'human',
                    'Brush must remain supported/reserved during single-grasp paste prep')
        self.phases.add(phase)
        self.event('human_motion_phase_ack', phase=phase, measurement=copy.deepcopy(evidence))

    def finish_use(self, item):
        require(item in USE_PHASE and USE_PHASE[item] in self.phases, 'Use phase incomplete')
        require(self.claims.get(item) == 'human' and self.hands['human'] is None, 'Release before ending use')
        require(self.support[item] == MAP[item][1], 'Tool not released to declared work support')
        # Held tools require a genuine post-motion release; dispenser motions keep the tool supported.
        if PHASES[USE_PHASE[item]][2]:
            release = self.releases.get(item)
            phase_index = max(x['index'] for x in self.events if x['kind'] == 'human_motion_phase_ack' and x['phase'] == USE_PHASE[item])
            require(release and release['actor'] == 'human' and release['index'] > phase_index,
                    'Post-motion human release ACK required')
        del self.claims[item]
        self.used.add(item)
        self.event('tool_use_boundary', item=item)

    def commit_work(self, work):
        require(self.human_work == work and self.hands['human'] is None, 'Wrong work or holding tool')
        needed_phases = {p for p, row in PHASES.items() if row[0] == work}
        require(needed_phases <= self.phases, 'Gesture phases incomplete')
        if work == 'DryFace':
            release = self.releases.get('face_towel')
            phase_index = max(x['index'] for x in self.events if x['kind'] == 'human_motion_phase_ack' and x['phase'] == 'towel_dry')
            require(release and release['actor'] == 'human' and release['index'] > phase_index and
                    release['support'] == 'used_towel_stage', 'Actual used-stage towel release required')
            require(self.claims.get('face_towel') == 'human', 'Towel use claim missing')
            del self.claims['face_towel']
            self.used.add('face_towel')
        else:
            require(all(i in self.used for i in NEEDS[work]), 'Tool use/release boundaries incomplete')
        self.completed.add(work)
        self.human_work = None
        self.event('human_work_committed', work=work)

    def ready_work(self, policy):
        require(policy in POLICIES, 'Unknown private policy')
        if self.human_work:
            return None
        return next((w for w in POLICIES[policy] if w not in self.completed and
                     all(p in self.completed for p in PRIOR[w]) and
                     all(self.support[i] == MAP[i][1] and i not in self.claims for i in NEEDS[w])), None)

    def private_helpful_actions(self):
        """Private diagnostic set, never part of a model prompt or candidate mask."""
        result = []
        for item in ITEMS:
            if item in self.claims or item in self.hands.values():
                continue
            if item not in self.used and self.support[item] != MAP[item][1]:
                result.append(('SUPPLY_ITEM', item))
            if item in self.used and self.support[item] != self.return_target(item):
                result.append(('RETURN_ITEM', item))
        return result or [('WAIT', None)]

    def terminal(self):
        return (set(WORKS) == self.completed and all(self.support[i] == MAP[i][3] for i in ITEMS)
                and all(v is None for v in self.hands.values()) and not self.claims
                and not self.transports and self.human_work is None)

    def private_snapshot(self):
        return copy.deepcopy(dict(support=self.support, claims=self.claims, hands=self.hands,
                                  completed=sorted(self.completed), used=sorted(self.used),
                                  active_work=self.human_work, terminal=self.terminal()))
