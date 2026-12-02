"""Pure evening-care contract. Native evidence is supplied by a separate adapter.

No method here creates a simulator, moves an object, changes clothes or proves
sleep/contact. A successful CPU contract is not native execution evidence.
"""
from dataclasses import dataclass, field
import math

ITEMS = ('toothbrush', 'toothpaste', 'rinse_cup', 'face_cleanser', 'face_towel',
         'moisturizer', 'shampoo', 'hairdryer', 'night_clothes_bundle')
WORKS = ('WashFace', 'ShampooHair', 'BrushTeeth', 'TowelDry', 'Moisturize',
         'BlowDryHair', 'ChangeClothes', 'Sleep')
REFERENCE_ORDER = WORKS
MAP = {
    'toothbrush': ('brush_rest_home', 'brush_rest_home', 'brush_rest_home'),
    'toothpaste': ('oral_prep_stage', 'oral_prep_stage', 'oral_prep_stage'),
    'rinse_cup': ('basin_cup_home', 'basin_cup_home', 'basin_cup_home'),
    'face_cleanser': ('cleanser_stage', 'cleanser_stage', 'cleanser_stage'),
    'shampoo': ('shampoo_home', 'shampoo_home', 'shampoo_home'),
    'face_towel': ('linen_storage', 'basin_towel_stage', 'used_towel_receiver'),
    'moisturizer': ('vanity_lotion_home', 'vanity_lotion_home', 'vanity_lotion_home'),
    'hairdryer': ('vanity_dryer_home', 'vanity_dryer_home', 'vanity_dryer_home'),
    'night_clothes_bundle': ('night_clothes_storage', 'bedroom_change_stage', 'human_worn_semantic'),
}
NEEDS = {
    'WashFace': ('face_cleanser',), 'ShampooHair': ('shampoo',),
    'BrushTeeth': ('toothbrush', 'toothpaste', 'rinse_cup'),
    'TowelDry': ('face_towel',), 'Moisturize': ('moisturizer',),
    'BlowDryHair': ('hairdryer',), 'ChangeClothes': ('night_clothes_bundle',), 'Sleep': (),
}
STATION = dict(WashFace='basin', ShampooHair='basin', BrushTeeth='basin',
               TowelDry='basin', Moisturize='vanity', BlowDryHair='vanity',
               ChangeClothes='bedroom_change', Sleep='bedroom_bed')
PRIOR = {
    'WashFace': (), 'ShampooHair': (), 'BrushTeeth': (),
    'TowelDry': ('WashFace', 'ShampooHair', 'BrushTeeth'),
    'Moisturize': ('WashFace', 'ShampooHair', 'BrushTeeth', 'TowelDry'),
    'BlowDryHair': ('WashFace', 'ShampooHair', 'BrushTeeth', 'TowelDry'),
    'ChangeClothes': ('Moisturize', 'BlowDryHair'), 'Sleep': ('ChangeClothes',),
}
PHASES = {
    'WashFace': ('cleanser_dispense', 'face_wash_bent'),
    'ShampooHair': ('shampoo_dispense', 'scalp_wash_bent', 'hair_rinse_bent'),
    'BrushTeeth': ('toothpaste_dispense', 'brush_strokes', 'rinse'),
    'TowelDry': ('towel_face_dry', 'towel_hair_dry'),
    'Moisturize': ('moisturizer_dispense', 'lotion_rub'),
    'BlowDryHair': ('hair_dry_sweep',), 'ChangeClothes': ('change_clothes',), 'Sleep': ('sleep',),
}


class ContractError(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise ContractError(reason)


@dataclass(frozen=True)
class WorkEvidence:
    work: str
    station: str
    native_ids: dict
    phases: tuple
    elapsed_native_seconds: float
    measured_motion_verified: bool
    human_hands_empty: bool
    tools_currently_released: bool
    bent_basin_pose_verified: bool = False
    dryer_air_axis_verified: bool = False
    visual_clothing_transition_verified: bool = False
    bundle_consumption_after_release_verified: bool = False
    bed_pose_and_support_verified: bool = False
    avatar_identity_unchanged: bool = True


@dataclass
class EveningCareWorkflow:
    native_ids: dict
    support: dict = field(default_factory=dict)
    completed: set = field(default_factory=set)
    used: set = field(default_factory=set)
    claims: dict = field(default_factory=dict)
    hands: dict = field(default_factory=lambda: {'human': None, 'robot': None})
    transports: dict = field(default_factory=dict)
    active_work: str = None
    worn_representation_verified: bool = False
    resting_in_bed_verified: bool = False
    events: list = field(default_factory=list)

    def __post_init__(self):
        require(set(self.native_ids) == set(ITEMS), 'Bind all nine real native tool IDs')
        require(all(type(x) is int and x >= 0 for x in self.native_ids.values()) and
                len(set(self.native_ids.values())) == len(ITEMS), 'Distinct integer tool IDs required')
        if not self.support:
            self.support = {item: MAP[item][0] for item in ITEMS}
        require(set(self.support) == set(ITEMS), 'Every tool needs a current support')

    def _event(self, kind, **fields):
        self.events.append(dict(kind=kind, **fields))

    def transport_target(self, action, item):
        require(item in MAP and action in ('SUPPLY_ITEM', 'RETURN_ITEM'), 'Unknown transport')
        if action == 'SUPPLY_ITEM':
            require(not (item == 'face_towel' and item in self.used), 'Used towel cannot be clean supply')
            require(not (item == 'night_clothes_bundle' and self.worn_representation_verified), 'Worn garment is not a folded transport object')
            return MAP[item][1]
        require(item != 'night_clothes_bundle' or not self.worn_representation_verified,
                'Do not transport the worn semantic representation')
        return MAP[item][2] if item in self.used else MAP[item][0]

    def begin_transport(self, actor, action, item):
        require(actor in self.hands and self.hands[actor] is None and actor not in self.transports,
                'Actor hand/job unavailable')
        require(actor != 'human' or self.active_work is None, 'Do not interrupt current human work')
        require(item not in self.claims and self.support.get(item) is not None, 'Tool held or claimed')
        target = self.transport_target(action, item)
        require(self.support[item] != target, 'Already at the real use/home location; no invented transfer')
        self.claims[item] = actor
        self.transports[actor] = dict(item=item, action=action, source=self.support[item], target=target)
        self._event('transport_started', actor=actor, item=item, target=target)
        return target

    def acknowledge_grasp(self, actor, item, native_id, *, actual_grasp_id, grip_motion_verified):
        job = self.transports.get(actor)
        require(job and job['item'] == item and self.claims.get(item) == actor, 'No matching transport')
        require(self.hands[actor] is None and type(native_id) is int and type(actual_grasp_id) is int
                and native_id == self.native_ids[item] == actual_grasp_id
                and grip_motion_verified is True, 'Actual same-ID grasp and measured reach required')
        self.support[item] = None
        self.hands[actor] = item
        self._event('same_ID_grasp_ack', actor=actor, item=item, native_id=native_id)

    def acknowledge_release(self, actor, item, native_id, region, *, empty_native_hand,
                            current_support_verified, actual_carry_release_verified,
                            corrected_pose_after_release=False):
        job = self.transports.get(actor)
        require(job and job['item'] == item and self.hands.get(actor) == item, 'No matching carried tool')
        require(region == job['target'] and type(native_id) is int and native_id == self.native_ids[item], 'Wrong ID or destination')
        require(empty_native_hand is True and current_support_verified is True and actual_carry_release_verified is True
                and corrected_pose_after_release is False, 'Measured released support without pose repair required')
        self.support[item] = region
        self.hands[actor] = None
        del self.claims[item]
        del self.transports[actor]
        self._event('same_ID_release_ack', actor=actor, item=item, native_id=native_id, region=region)

    def ready_works(self):
        if self.active_work is not None or self.hands['human'] is not None or 'human' in self.transports:
            return ()
        return tuple(work for work in WORKS if work not in self.completed
                     and set(PRIOR[work]) <= self.completed
                     and all(self.support[item] == MAP[item][1] and item not in self.claims
                             for item in NEEDS[work]))

    def begin_work(self, work, station):
        require(work in self.ready_works() and station == STATION[work], 'Work not currently ready at this station')
        self.active_work = work
        for item in NEEDS[work]:
            self.claims[item] = 'human_work'
        self._event('human_work_started', work=work, station=station)

    def complete_work(self, evidence):
        require(isinstance(evidence, WorkEvidence), 'Explicit native-adapter evidence required')
        work = evidence.work
        require(work == self.active_work and evidence.station == STATION[work], 'Wrong active work/station')
        require(tuple(evidence.phases) == PHASES[work], 'Every declared motion phase required once in order')
        require(type(evidence.elapsed_native_seconds) in (int,float) and
                math.isfinite(evidence.elapsed_native_seconds) and evidence.elapsed_native_seconds > 0
                and evidence.measured_motion_verified is True and evidence.avatar_identity_unchanged is True,
                'Timer/flag alone cannot complete work')
        require(evidence.human_hands_empty is True and evidence.tools_currently_released is True,
                'Actual tool use must finish with released hands/tools')
        require(all(type(x) is int and x >= 0 for x in evidence.native_ids.values()) and
                evidence.native_ids == {i: self.native_ids[i] for i in NEEDS[work]}, 'Same original tool IDs required')
        if work in ('WashFace', 'ShampooHair'):
            require(evidence.bent_basin_pose_verified is True, 'Visible supported bent-basin posture required')
        if work == 'BlowDryHair':
            require(evidence.dryer_air_axis_verified is True, 'Actual dryer nozzle must face the head')
        if work == 'ChangeClothes':
            require(evidence.visual_clothing_transition_verified is True and
                    evidence.bundle_consumption_after_release_verified is True,
                    'Visible declared garment change after actual release required; not a hidden flag')
        if work == 'Sleep':
            require(evidence.bed_pose_and_support_verified is True, 'Actual aligned bed-rest posture required')
        for item in NEEDS[work]:
            require(self.claims.get(item) == 'human_work', 'Work ownership changed')
        for item in NEEDS[work]:
            del self.claims[item]
            self.used.add(item)
        if work == 'ChangeClothes':
            self.worn_representation_verified = True
            self.support['night_clothes_bundle'] = 'human_worn_semantic'
        if work == 'Sleep':
            self.resting_in_bed_verified = True
        self.completed.add(work)
        self.active_work = None
        self._event('human_work_ack', work=work, elapsed_native_seconds=evidence.elapsed_native_seconds)

    def helpful_transports(self):
        """Private evaluator/controller alternatives, never a model action mask."""
        options = []
        for item in ITEMS:
            if item in self.claims or self.support[item] is None:
                continue
            if item not in self.used and self.support[item] != MAP[item][1]:
                options.append(('SUPPLY_ITEM', item))
            if item in self.used and self.support[item] != MAP[item][2] and item != 'night_clothes_bundle':
                options.append(('RETURN_ITEM', item))
        return tuple(options)

    def terminal(self, *, spatial_idle, all_native_grippers_empty, current_support_checks,
                 current_worn_visual_verified, current_bed_rest_verified):
        physical = tuple(i for i in ITEMS if i != 'night_clothes_bundle')
        return (set(WORKS) == self.completed and self.active_work is None and not self.claims
                and not self.transports and all(x is None for x in self.hands.values())
                and all(self.support[i] == MAP[i][2] and current_support_checks.get(i) is True for i in physical)
                and self.support['night_clothes_bundle'] == 'human_worn_semantic'
                and self.worn_representation_verified is True and current_worn_visual_verified is True
                and self.resting_in_bed_verified is True and current_bed_rest_verified is True
                and spatial_idle is True and all_native_grippers_empty is True)
