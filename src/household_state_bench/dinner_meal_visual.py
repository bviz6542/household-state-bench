"""Unvalidated same-pot meal-stage geometry, separate from workflow truth.

Importing this module needs only the standard library. The native class factory
lazily subclasses the preserved v3 PotMealVisual after the dinner bootstrap has
installed its pinned partnr_bridge namespace. No labels, model inputs, workflow
state, environment construction or native stepping are supplied here.
"""
import importlib
import math


MEAL_STAGES = ("empty", "filled", "cooking", "ready", "served")
READABILITY_STATUS = "UNVALIDATED_REQUIRES_NATIVE_RAW_THREE_VIEW_AND_ENCODED_REVIEW"
# Exact authored vertical half-extents of the archived soup and food ellipsoids.
# These concern non-colliding decorations, not the actual ingredient instances.
SOUP_HALF_HEIGHT_M = .008
FOOD_HALF_HEIGHT_M = .011
SUBMERGE_MARGIN_M = .003


def _stage(value):
    if value not in MEAL_STAGES:
        raise ValueError("Unknown explicit dinner visual stage: " + str(value))
    return value


def next_meal_stage(current, requested):
    """Allow repeats or one forward edge; no regression or early ready jump."""
    before, after = MEAL_STAGES.index(_stage(current)), MEAL_STAGES.index(_stage(requested))
    if after not in (before, before + 1):
        raise ValueError("Dinner visual stages must advance one explicit edge at a time")
    return requested


def meal_prop_layout(stage, original_offsets, *, surface_y):
    """Return four local translations: original soup then three food props.

    Ready/served submerge the same decorative chunks below the opaque soup's
    lower surface; the original mesh, color, x/z positions and IDs stay fixed.
    No time, human policy or evaluator value is read to choose a stage.
    """
    _stage(stage)
    offsets = tuple(tuple(offset) for offset in original_offsets)
    if len(offsets) != 4 or any(len(offset) != 3 for offset in offsets):
        raise ValueError("Archived layout requires exactly one soup and three food offsets")
    if (isinstance(surface_y, bool) or not isinstance(surface_y, (int, float))
            or not math.isfinite(surface_y)
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                   for offset in offsets for v in offset)):
        raise ValueError("Finite numeric local offsets and surface_y required")
    if abs(offsets[0][1] - surface_y) > 1e-7:
        raise ValueError("Soup center must agree with the archived surface_y binding")
    if stage == "empty":
        return ((0., -1000., 0.),) * 4
    if stage in ("filled", "cooking"):
        return offsets
    below_surface = float(surface_y) - SOUP_HALF_HEIGHT_M - FOOD_HALF_HEIGHT_M - SUBMERGE_MARGIN_M
    return (offsets[0],) + tuple((offset[0], below_surface, offset[2]) for offset in offsets[1:])


def _native_translation(offset):
    import magnum as mn
    return mn.Matrix4.translation(mn.Vector3(offset))


def apply_meal_layout(pot, props, stage, *, original_offsets, surface_y, translation_matrix=None):
    """Apply absolute pot-local translations; never touch the pot or steam.

    Inject a translation-matrix constructor for CPU doubles. The default imports
    Magnum only at actual application time. All target matrices are calculated
    before assignments, so invalid layout/matrix construction does not half-edit
    the prop list. Native setter failures still require adapter failure handling.
    """
    entries = tuple(props)
    if len(entries) != 4:
        raise ValueError("Exactly four archived meal props required")
    offsets = meal_prop_layout(stage, original_offsets, surface_y=surface_y)
    translate = _native_translation if translation_matrix is None else translation_matrix
    transform = pot.transformation
    targets = tuple(transform @ translate(offset) for offset in offsets)
    for (obj, _), target in zip(entries, targets):
        obj.transformation = target
    return offsets


def build_native_meal_visual_class(base_class=None, *, translation_matrix=None):
    """Return a real v3 subclass without importing native dependencies eagerly.

    ``base_class``/``translation_matrix`` are dependency-injection seams for CPU
    contract tests. Production omits both and uses the pinned archived helper.
    The caller must bootstrap that archive; this factory does not modify paths.
    """
    if base_class is None:
        base_class = importlib.import_module("partnr_bridge.dinner_visuals_v3").PotMealVisual

    class DinnerMealVisual(base_class):
        """Explicit visual stages; native readability is not yet validated."""

        def __init__(self, *args, **kwargs):
            self._meal_stage = "empty"
            self._meal_initialized = False
            # Both archived constructors dispatch self.update() before returning.
            # Until then only their existing code may touch incomplete props.
            super().__init__(*args, **kwargs)
            self._original_meal_offsets = tuple(tuple(float(v) for v in offset) for _, offset in self.props)
            meal_prop_layout("empty", self._original_meal_offsets, surface_y=self.surface_y)
            self._meal_pot_id = int(self.pot.object_id)
            self._meal_prop_ids = tuple(int(obj.object_id) for obj, _ in self.props)
            self._meal_steam_ids = tuple(int(obj.object_id) for obj in self.steam_props)
            if len(set((self._meal_pot_id,) + self._meal_prop_ids + self._meal_steam_ids)) != 1 + len(self.props) + len(self.steam_props):
                raise ValueError("Pot, food decorations and steam must retain distinct native IDs")
            self._meal_initialized = True
            self.update(self._last_tick)

        @property
        def meal_stage(self):
            return self._meal_stage

        def _assert_meal_identity(self):
            if (int(self.pot.object_id) != self._meal_pot_id
                    or tuple(int(obj.object_id) for obj, _ in self.props) != self._meal_prop_ids
                    or tuple(int(obj.object_id) for obj in self.steam_props) != self._meal_steam_ids):
                raise ValueError("Same pot/decorative/steam instance IDs must be preserved")

        def set_stage(self, stage):
            requested = next_meal_stage(self._meal_stage, stage)
            self._assert_meal_identity()
            self._meal_stage = requested
            self.filled = requested != "empty"
            self.hot = requested in ("cooking", "ready", "served")
            self.update(self._last_tick)

        def set_filled(self, filled=True, *, hot=None):
            """Legacy calls can fill/heat, but cannot infer ready from hot=True.

            After cooking, completion must be explicit set_stage('ready'); a
            later repeated hot=True call keeps ready/served instead of regressing.
            """
            if not self._meal_initialized:
                return super().set_filled(filled, hot=hot)
            if type(filled) is not bool or hot is not None and type(hot) is not bool:
                raise ValueError("Boolean filled/hot values required")
            if not filled:
                requested = "empty"
            elif hot is True:
                requested = self._meal_stage if self._meal_stage in ("ready", "served") else "cooking"
            elif hot is False:
                requested = "filled"
            else:
                requested = "filled" if self._meal_stage == "empty" else self._meal_stage
            self.set_stage(requested)

        def update(self, tick=0):
            if self._meal_initialized:
                self._assert_meal_identity()
            # The inherited v3 routine exclusively owns the unchanged steam
            # motion/visibility. Reapply meal translations after its base offsets.
            result = super().update(tick)
            if self._meal_initialized:
                apply_meal_layout(self.pot, self.props, self._meal_stage,
                                  original_offsets=self._original_meal_offsets, surface_y=self.surface_y,
                                  translation_matrix=translation_matrix)
            return result

        def audit(self):
            self._assert_meal_identity()
            result = super().audit()
            result["meal_stage_cue"] = dict(
                version="same_props_submerged_chunks_v1", stage=self._meal_stage,
                pot_native_id=self._meal_pot_id, prop_native_ids=list(self._meal_prop_ids),
                local_offsets=[list(v) for v in meal_prop_layout(
                    self._meal_stage, self._original_meal_offsets, surface_y=self.surface_y)],
                steam_implementation="unchanged_archived_v3", visual_only=True,
                readiness_source="explicit_adapter_stage_boundary_not_internal_timer",
                workflow_updated_here=False, fluid_or_heat_physics=False,
                model_input=False, scope="RUNNER_DIAGNOSTIC_ONLY",
                native_readability_status=READABILITY_STATUS)
            return result

    DinnerMealVisual.__module__ = __name__
    return DinnerMealVisual


def create_dinner_meal_visual(*args, **kwargs):
    """Lazy native construction with the archived v3 constructor arguments."""
    return build_native_meal_visual_class()(*args, **kwargs)
