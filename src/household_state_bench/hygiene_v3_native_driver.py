"""Explicit H3 measurement variant; all H2 motions/activation stay unchanged."""
import copy

from .hygiene_v2_native_driver import EveningCareNativeDriver, DriverBlocked, ITEMS, MAP
from .hygiene_v2_qwen_driver import EveningCareQwenDriver
from .hygiene_v2_motions import native_bed_sample, _validate_bed_geometry, BED_EDGE_SEATED
from .hygiene_v3_wearing_state import (PROFILE, validate_h3_plan, collect_current_native,
    activation_baseline, assess_current_wearing, capture_current_observability, h3_terminal)


class EveningCareH3NativeDriver(EveningCareNativeDriver):
    """Only current wearing/observability differs; default H2 is never patched."""
    def __init__(self, world, *, garment=None):
        self.h3_contract = validate_h3_plan(world.plan, repo=world.repo)
        self.h3_activation = None
        self.h3_current_rows = []
        super().__init__(world, garment=garment)

    def _current_wearing(self):
        if self.h3_activation is None:
            return dict(status='UNVERIFIED', failures=[], unknown=['missing_actual_H2_activation'])
        capture = self.garment.capture
        ids = {p: row['native_id'] for p, row in self.h3_activation['parts'].items()}
        current = collect_current_native(capture, ids)
        measured = assess_current_wearing(self.h3_activation, current)
        row = dict(measurement_variant=PROFILE, current=current, result=measured,
                   private_evaluator_only=True, not_model_input=True)
        self.h3_current_rows.append(row)
        self.w.write('private/h3_current_wearing_readbacks.json', self.h3_current_rows)
        return measured

    def human_work(self, work):
        if work == 'Sleep' and self._current_wearing()['status'] != 'PASS':
            raise DriverBlocked('H3 fresh current modeled-wearing prerequisite unverified before Sleep')
        # Includes the original bundle grasp/use/release/time/pose/pixel gates
        # and the original bed transition. No garment visibility method is replaced.
        yield from super().human_work(work)
        if work == 'ChangeClothes':
            if not self.work_acks or self.work_acks[-1]['work'] != work or not self.work_acks[-1]['workflow_acknowledged']:
                raise DriverBlocked('Actual H2 dressing work ACK missing')
            snapshot = collect_current_native(self.garment.capture)
            self.h3_activation = activation_baseline(snapshot, clothing_evidence=self.clothing_evidence,
                activation_pixels=self.garment.capture.activation,
                completed_works=self.flow.completed, meshes=self.h3_contract['C2_mesh_sha256'])
            self.w.write('private/h3_actual_activation_native_baseline.json', self.h3_activation)

    def terminal_snapshot(self):
        supports = {i: self.w.supported(i, MAP[i][2]) for i in ITEMS if i != 'night_clothes_bundle'}
        ids = {i: int(self.w.items[i].object_id) for i in ITEMS}
        empty = all(not g.is_grasped for u, i, g in self.all_grasps())
        rest = False
        if self.bed_contract is not None and self.bed_evidence is not None and self.flow.resting_in_bed_verified:
            _validate_bed_geometry(native_bed_sample(self, self.bed_contract), self.bed_contract)
            rest = True
        idle = (not self.jobs and not any(self.access.values()) and self.spatial.idle()
                and getattr(self, 'access_detour_owner', None) is None)
        wearing = self._current_wearing()
        observable = dict(status='NOT_CAPTURED_OR_UNVERIFIED', modeled_wearing_predicate=False)
        if self.h3_activation is not None and wearing['status'] == 'PASS':
            part_ids = {p: row['native_id'] for p, row in self.h3_activation['parts'].items()}
            observable = capture_current_observability(self.garment.capture, part_ids)
        passed = ids == self.flow.native_ids and h3_terminal(self.flow, spatial_idle=idle,
            all_native_grippers_empty=empty, current_support_checks=supports,
            activation_verified=self.h3_activation is not None,
            current_modeled_wearing=wearing, current_bed_rest_verified=rest)
        return dict(current_terminal_verified=passed, measurement_variant=PROFILE,
            bed_rest_profile=self.w.plan.get('bed_rest_profile','legacy_lying_bed_v1'),
            ultimate_rest_goal=('BED_EDGE_SEATED_REST' if self.w.plan.get('bed_rest_profile')==BED_EDGE_SEATED else 'LEGACY_LYING_BED_REST'),
            completed_works=sorted(self.flow.completed), current_supports=supports, native_ids=ids,
            all_native_slots_empty=empty, pending_jobs=list(self.jobs), access_leases=copy.deepcopy(self.access),
            spatial_idle=idle, current_bed_rest_verified=rest,
            h3_activation_verified=self.h3_activation is not None,
            current_modeled_wearing=wearing, current_observability=observable,
            actual_drawable_renderability=dict(status='UNVERIFIED_NOT_INFERRED_FROM_GRAPH_STATE'),
            reference_visual_integrity=dict(status='PENDING_ACTUAL_VIDEO_REVIEW',
                modeled_graph_PASS_is_not_render_integrity_PASS=True),
            current_worn_visual_verified=None, current_pixel_PASS_not_inferred=True,
            representation='KINEMATIC_SEVEN_SEGMENT_OUTFIT', fit_status='UNSUPPORTED',
            tick=self.w.tick, native_time_seconds=float(self.w.sim.get_world_time()), model_calls=0, training_steps=0)


class EveningCareH3QwenDriver(EveningCareQwenDriver, EveningCareH3NativeDriver):
    """MRO reuses the unmodified H2 public model loop and H3 private predicates."""
    pass
