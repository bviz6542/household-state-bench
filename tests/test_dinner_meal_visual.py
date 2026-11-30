"""Actual transform contracts on CPU doubles; not native rendering evidence."""
import ast
from copy import deepcopy
import importlib
import math
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from household_state_bench.dinner_meal_visual import (
    FOOD_HALF_HEIGHT_M, SOUP_HALF_HEIGHT_M, READABILITY_STATUS,
    apply_meal_layout, build_native_meal_visual_class, meal_prop_layout, next_meal_stage,
)


class Matrix:
    def __init__(self, values):
        self.rows = tuple(tuple(float(v) for v in row) for row in values)

    def __matmul__(self, other):
        return Matrix([[sum(self.rows[i][k] * other.rows[k][j] for k in range(4))
                        for j in range(4)] for i in range(4)])

    def __eq__(self, other):
        return isinstance(other, Matrix) and self.rows == other.rows

    def transform_point(self, value):
        coords = tuple(value) + (1.,)
        return Vector(tuple(sum(self.rows[i][k] * coords[k] for k in range(4)) for i in range(3)))


class Vector:
    def __init__(self, *values):
        self.values = tuple(values[0]) if len(values) == 1 else tuple(values)

    def __iter__(self):
        return iter(self.values)

    def __add__(self, other):
        return Vector(tuple(a + b for a, b in zip(self, other)))


def translate(offset):
    x, y, z = offset
    return Matrix(((1, 0, 0, x), (0, 1, 0, y), (0, 0, 1, z), (0, 0, 0, 1)))


class Prop:
    def __init__(self, identifier, transform=None):
        self.object_id = identifier
        self.handle = 'cpu_fake_' + str(identifier)
        self.transformation = translate((0, 0, 0)) if transform is None else transform

    @property
    def translation(self):
        return Vector(tuple(self.transformation.rows[i][3] for i in range(3)))

    @translation.setter
    def translation(self, value):
        rows = [list(row) for row in self.transformation.rows]
        for i, v in enumerate(value):
            rows[i][3] = v
        self.transformation = Matrix(rows)


class FakeV3Base:
    """Replicates constructor callback/offset overwrite and steam ownership."""
    def __init__(self):
        self.surface_y = .095
        self.radius = .125
        self.pot = Prop(383, translate((2, 3, 4)))
        self.props = [(Prop(384), (0, .095, 0)), (Prop(385), (-.04375, .102, -.02875)),
                      (Prop(386), (.0425, .102, -.03375)), (Prop(387), (.01, .102, .04375))]
        self.steam_props = [Prop(388), Prop(389)]
        self.filled = self.hot = False
        self._last_tick = 0
        self.base_updates = 0
        self.update(0)  # v1 dispatches before v3 construction has completed.
        self.update(0)  # v3 dispatches again after adding steam.

    def update(self, tick=0):
        self._last_tick = tick
        self.base_updates += 1
        for prop, offset in self.props:
            prop.transformation = self.pot.transformation @ translate(offset if self.filled else (0, -1000, 0))
        for i, prop in enumerate(self.steam_props):
            prop.transformation = translate((i, tick * .01, 1)) if self.hot else translate((0, -1000, 0))

    def set_filled(self, filled=True, *, hot=None):
        self.filled = bool(filled)
        if hot is not None:
            self.hot = bool(hot)
        self.update(self._last_tick)

    def audit(self):
        return dict(steam=dict(version='v3_sparse_tapered_wisps', tick=self._last_tick),
                    pot_object_id=self.pot.object_id)


def make():
    return build_native_meal_visual_class(FakeV3Base, translation_matrix=translate)()


class DinnerMealVisualContracts(unittest.TestCase):
    def test_import_has_no_native_dependency_and_uses_python39_grammar(self):
        module = importlib.import_module('household_state_bench.dinner_meal_visual')
        path = Path(module.__file__)
        source = path.read_text(encoding='utf-8')
        ast.parse(source, feature_version=(3, 9))
        with patch('importlib.import_module', side_effect=AssertionError('Unexpected native import')):
            importlib.reload(module)
            self.assertEqual(module.meal_prop_layout('filled', ((0, .1, 0),) * 4, surface_y=.1), ((0, .1, 0),) * 4)

    def test_constructor_callbacks_are_safe_and_initial_stage_hides_all_props(self):
        visual = make()
        self.assertGreaterEqual(visual.base_updates, 3)
        self.assertEqual(visual.meal_stage, 'empty')
        self.assertFalse(visual.filled or visual.hot)
        self.assertTrue(all(prop.transformation == visual.pot.transformation @ translate((0, -1000, 0))
                            for prop, _ in visual.props))

    def test_actual_archived_v3_constructor_and_update_work_with_cpu_native_doubles(self):
        # Execute preserved constructor/update code, replacing only native
        # object creation, mesh writing and Magnum math. This is not a native
        # API or renderer validation, but tests the actual parent call sequence.
        archive = Path(__file__).parents[1]/'vendor/prototypes/dinner_preparation_v3/source/partnr_bridge'
        namespace = types.ModuleType('partnr_bridge')
        namespace.__path__ = [str(archive)]
        def rotation_y(angle):
            c, s = math.cos(angle), math.sin(angle)
            return Matrix(((c, 0, s, 0), (0, 1, 0, 0), (-s, 0, c, 0), (0, 0, 0, 1)))
        def scaling(value):
            x, y, z = value
            return Matrix(((x, 0, 0, 0), (0, y, 0, 0), (0, 0, z, 0), (0, 0, 0, 1)))
        magnum = types.SimpleNamespace(Vector3=Vector, Rad=float,
            Matrix4=types.SimpleNamespace(translation=translate, rotation_y=rotation_y, scaling=scaling))
        pot = Prop(383, translate((2, 3, 4)))
        sim = types.SimpleNamespace(get_rigid_object_manager=lambda:types.SimpleNamespace(get_object_by_handle=lambda handle:pot))
        created = []
        def visual_object(simulator, path, name):
            prop = Prop(384 + len(created))
            created.append(prop)
            return prop
        with patch.dict(sys.modules, {'partnr_bridge':namespace, 'magnum':magnum}):
            v1 = importlib.import_module('partnr_bridge.dinner_visuals')
            v3 = importlib.import_module('partnr_bridge.dinner_visuals_v3')
            with patch.object(v1, '_write_ellipsoid', return_value=Path('unused.obj')), \
                    patch.object(v1, '_visual_object', side_effect=visual_object), \
                    patch.object(v3, '_visual_object', side_effect=visual_object), \
                    patch.object(v3, '_write_wisp', return_value=Path('unused.obj')):
                native_class = build_native_meal_visual_class(translation_matrix=translate)
                self.assertTrue(issubclass(native_class, v3.PotMealVisual))
                visual = native_class(sim, 'same_pot', 'unused', radius=.125, surface_y=.095)
                for stage in ('filled', 'cooking'):
                    visual.set_stage(stage)
                visual.update(7)
                steam = deepcopy(visual._steam_state)
                transforms = [deepcopy(p.transformation) for p in visual.steam_props]
                visual.set_stage('ready')
                self.assertEqual(visual._steam_state, steam)
                self.assertEqual([p.transformation for p in visual.steam_props], transforms)
                self.assertIs(visual.pot, pot)
                self.assertEqual(len(created), 6)
                self.assertEqual(visual.audit()['meal_stage_cue']['native_readability_status'], READABILITY_STATUS)

    def test_only_explicit_monotonic_edges_can_enter_ready(self):
        visual = make()
        for target in ('ready', 'served', 'cooking', 'cold'):
            with self.subTest(target=target), self.assertRaises(ValueError):
                visual.set_stage(target)
        visual.set_filled(True, hot=False)
        visual.set_filled(True, hot=True)
        self.assertEqual(visual.meal_stage, 'cooking')
        visual.set_filled(True, hot=True)
        visual.update(1000000)  # Elapsed tick cannot make a visual completion.
        self.assertEqual(visual.meal_stage, 'cooking')
        visual.set_stage('ready')
        with self.assertRaises(ValueError):
            visual.set_filled(True, hot=False)
        self.assertEqual(visual.meal_stage, 'ready')
        visual.set_stage('served')
        visual.set_filled(True, hot=True)
        self.assertEqual(visual.meal_stage, 'served')

    def test_ready_submerges_same_chunks_without_changing_soup_pot_or_steam(self):
        visual = make()
        visual.set_stage('filled')
        visual.set_stage('cooking')
        visual.update(7)
        cooking = [deepcopy(prop.transformation) for prop, _ in visual.props]
        pot_before = deepcopy(visual.pot.transformation)
        steam_before = [deepcopy(prop.transformation) for prop in visual.steam_props]
        identifiers = [prop.object_id for prop, _ in visual.props]
        visual.set_stage('ready')
        ready = [prop.transformation for prop, _ in visual.props]
        self.assertEqual(cooking[0], ready[0])
        self.assertNotEqual(cooking[1:], ready[1:])
        self.assertEqual(visual.pot.transformation, pot_before)
        self.assertEqual([p.object_id for p, _ in visual.props], identifiers)
        self.assertEqual([p.transformation for p in visual.steam_props], steam_before)
        offsets = meal_prop_layout('ready', visual._original_meal_offsets, surface_y=visual.surface_y)
        for old, new in zip(visual._original_meal_offsets[1:], offsets[1:]):
            self.assertEqual((old[0], old[2]), (new[0], new[2]))
            self.assertLess(new[1] + FOOD_HALF_HEIGHT_M, visual.surface_y - SOUP_HALF_HEIGHT_M)
        self.assertTrue(visual.hot)  # Ready is not represented by cold/no steam.

    def test_ready_and_served_remain_attached_under_rotated_translated_pot(self):
        visual = make()
        for stage in ('filled', 'cooking', 'ready'):
            visual.set_stage(stage)
        # A 90-degree rotation about x exercises y/z coupling, not translation only.
        rotated = Matrix(((1, 0, 0, 6), (0, 0, -1, 7), (0, 1, 0, 8), (0, 0, 0, 1)))
        visual.pot.transformation = rotated
        visual.update(19)
        offsets = meal_prop_layout('ready', visual._original_meal_offsets, surface_y=visual.surface_y)
        self.assertEqual([p.transformation for p, _ in visual.props], [rotated @ translate(v) for v in offsets])
        visual.set_stage('served')
        visual.update(22)
        self.assertEqual([p.transformation for p, _ in visual.props], [rotated @ translate(v) for v in offsets])

    def test_changed_native_identity_or_invalid_layout_fails_before_new_assignments(self):
        visual = make()
        before = [deepcopy(prop.transformation) for prop, _ in visual.props]
        with self.assertRaises(ValueError):
            apply_meal_layout(visual.pot, visual.props, 'ready', original_offsets=[(float('nan'), 0, 0)] * 4,
                              surface_y=.095, translation_matrix=translate)
        self.assertEqual(before, [p.transformation for p, _ in visual.props])
        visual.pot.object_id += 1
        with self.assertRaises(ValueError):
            visual.set_stage('filled')
        self.assertEqual(visual.meal_stage, 'empty')
        with self.assertRaises(ValueError):
            next_meal_stage('ready', 'filled')

    def test_audit_is_diagnostic_only_and_preserves_parent_steam_audit(self):
        visual = make()
        audit = visual.audit()
        self.assertEqual(audit['steam']['version'], 'v3_sparse_tapered_wisps')
        cue = audit['meal_stage_cue']
        self.assertEqual(cue['native_readability_status'], READABILITY_STATUS)
        self.assertFalse(cue['model_input'] or cue['workflow_updated_here'] or cue['fluid_or_heat_physics'])
        self.assertEqual(cue['pot_native_id'], 383)


if __name__ == '__main__':
    unittest.main()
