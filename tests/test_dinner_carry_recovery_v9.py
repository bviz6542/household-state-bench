"""CPU authority/trajectory contracts; these are not native visual validation."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from household_state_bench import dinner_carry_recovery_v9 as recovery


class Matrix:
    def __init__(self, translation=(0., 0., 0.)): self.translation = tuple(translation)
    def __getitem__(self, c): return tuple(float(i == c) for i in range(3))+(0.,) if c < 3 else self.translation+(1.,)
    def transform_point(self, p): return tuple(a+b for a, b in zip(self.translation, p))
    def inverted(self): return Matrix(tuple(-v for v in self.translation))


class CarryRecoveryTests(unittest.TestCase):
    def setUp(self):
        native = patch.dict('sys.modules', {'magnum': SimpleNamespace(Vector3=lambda p: tuple(p))})
        native.start(); self.addCleanup(native.stop)
        self.sim = SimpleNamespace(now=0.); self.sim.get_world_time = lambda: self.sim.now
        self.human = SimpleNamespace(base_pos=(0., 0., 0.), base_transformation=Matrix(), hands=((.5, .2, 0.), (.1, .2, .2)))
        self.human.ee_transform = lambda hand: Matrix(self.human.hands[hand])
        self.human.sim_obj = SimpleNamespace(get_link_ids=lambda: ())
        self.obj = SimpleNamespace(object_id=19, transformation=Matrix(self.human.hands[0]))
        self.gm = SimpleNamespace(is_grasped=True, snap_idx=19, ee_index=0)
        self.env = SimpleNamespace(sim=self.sim); self.applied = []
        self.base = recovery._matrix_snapshot(Matrix())
        self.before = recovery.NativePoseState(tuple(v for hand in self.human.hands for v in hand), self.base, self.base)
        target = (.3, .9, -.1)
        self.after = recovery.NativePoseState(target+(.1, .9, .2), self.base, self.base)
        def state(actor):
            return recovery.NativePoseState(tuple(v for hand in actor.hands for v in hand), self.base,
                recovery._matrix_snapshot(actor.base_transformation))
        def apply(actor, value):
            self.applied.append(value); actor.hands = (tuple(value.joints[:3]), tuple(value.joints[3:]))
            actor.base_transformation = Matrix(value.base[3][:3]); actor.base_pos = value.base[3][:3]
        def blend(a, b, alpha, unused):
            return recovery.NativePoseState(tuple(x*(1-alpha)+y*alpha for x, y in zip(a.joints, b.joints)), a.offset, a.base)
        helper = SimpleNamespace(_sim=lambda env: env.sim, _human=lambda sim, uid: self.human, _object=lambda env, obj: obj)
        for patcher in (patch.object(recovery, '_state', side_effect=state), patch.object(recovery, '_apply_state', side_effect=apply),
                        patch.object(recovery, '_blend_states', side_effect=blend), patch.object(recovery, '_legacy', return_value=helper)):
            patcher.start(); self.addCleanup(patcher.stop)
        self.motion = recovery.UprightCarryRecovery(self.env, self.human, self.obj, self.gm, 1, 0, 0., 1.2,
            (self.before, self.after), (), target, (0., 0., 0.), self.human.hands, {}, {})

    def advance(self, first, last, update=True):
        for i in range(first, last+1):
            self.sim.now = i/10.; self.motion.apply()
            if update: self.obj.transformation = Matrix(self.human.hands[0])

    def test_body_relative_target_uses_actual_forward_and_hand_side(self):
        self.assertEqual(recovery.comfortable_carry_target((1., .2, 2.), (1., 0., 0.)), (1.3, 1.1, 1.9))
        target = recovery.comfortable_carry_target((1., .2, 2.), (0., 5., -2.))
        self.assertAlmostEqual(target[0], .9); self.assertAlmostEqual(target[2], 1.7)
        self.assertAlmostEqual(recovery.comfortable_carry_target((0., 0., 0.), (1., 0., 0.), hand=1)[2], .1)
        with self.assertRaises(ValueError): recovery.comfortable_carry_target((0., 0., 0.), (0., 1., 0.))

    def test_full_duration_recovery_keeps_same_grasp_and_requires_caller_hold_update(self):
        owner = deepcopy(vars(self.gm)); self.motion.apply(); self.advance(1, 6)
        self.assertAlmostEqual(self.human.hands[0][1], .55)
        self.assertFalse(self.motion.audit()['completed'])
        self.advance(7, 12); audit = self.motion.audit()
        self.assertTrue(audit['completed']); self.assertTrue(audit['carry_recovery_valid'])
        self.assertEqual(vars(self.gm), owner); self.assertEqual(self.sim.now, 1.2)
        self.assertFalse(audit['cabinet_counter_clearance_validated'])

    def test_no_object_update_by_helper_and_missing_caller_update_cannot_complete(self):
        original = self.obj.transformation.translation; self.motion.apply(); self.advance(1, 12, update=False)
        self.assertEqual(self.obj.transformation.translation, original)
        self.assertFalse(self.motion.audit()['completed'])
        self.assertGreater(self.motion.audit()['hand_to_actual_grip_m'], .08)

    def test_both_hands_have_runtime12cm_guard(self):
        self.motion.apply(); self.sim.now = .1
        bad = recovery.NativePoseState(self.before.joints[:3]+(1., .2, .2), self.base, self.base)
        with patch.object(recovery, '_blend_states', return_value=bad):
            with self.assertRaisesRegex(RuntimeError, '12cm'): self.motion.apply()

    def test_external_root_change_is_rejected_before_pose_is_written(self):
        self.motion.apply(); before_count = len(self.applied)
        self.human.base_transformation = Matrix((.003, 0., 0.)); self.sim.now = .1
        with self.assertRaisesRegex(RuntimeError, 'externally moved'): self.motion.apply()
        self.assertEqual(len(self.applied), before_count)
        self.assertEqual(self.human.base_transformation.translation, (.003, 0., 0.))

    def test_clock_gap_same_id_loss_and_stale_audit_are_rejected(self):
        self.motion.apply(); self.sim.now = .3
        with self.assertRaisesRegex(RuntimeError, 'consecutive'): self.motion.apply()
        self.sim.now = .1; self.gm.snap_idx = 20
        with self.assertRaisesRegex(RuntimeError, 'same-ID'): self.motion.apply()
        self.gm.snap_idx = 19
        self.assertFalse(self.motion.audit()['native_clock_matches_sample'])

    def test_constructor_forecasts_fast_half_but_execution_uses_whole_duration_and_restores_pose(self):
        initial = self.human.hands; object_before = self.obj.transformation.translation; owner_before = deepcopy(vars(self.gm))
        seen = {}
        def fit(env, human, original, target, **kw):
            recovery._apply_state(human, self.after); return self.after, {'fit': True}
        def forecast(env, human, obj, states, hand, starts, minimum):
            seen.update(states=states, minimum=minimum); return 2.4, {'candidates': [{'passes': True}]}
        with patch.object(recovery, '_fit_upright_endpoint', side_effect=fit), patch.object(recovery, '_choose_native_duration', side_effect=forecast):
            planned = recovery.set_upright_carry_recovery(self.env, self.obj, 0., self.gm)
        self.assertEqual(seen['states'], (self.before, self.after, self.after))
        self.assertEqual(planned.duration_seconds, 2.4)
        self.assertTrue(planned.duration_forecast['execution_is_slower_than_forecast'])
        self.assertEqual(self.human.hands, initial); self.assertEqual(self.obj.transformation.translation, object_before)
        self.assertEqual(vars(self.gm), owner_before); self.assertEqual(self.sim.now, 0.)

    def test_native_dependencies_lazy_existing_arm_only_solver_and3_9_syntax(self):
        source = Path(recovery.__file__).read_text(encoding='utf-8'); tree = ast.parse(source, feature_version=(3, 9))
        imports = '\n'.join(ast.get_source_segment(source, n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)))
        self.assertNotIn('import magnum', imports); self.assertNotIn('import habitat', imports)
        self.assertIn('allow_spine=False, strict=True', source)
        self.assertIn('sdk.calculate_stop_pose()', source)
        self.assertNotIn('update_object_to_grasp(', source); self.assertNotIn('step_physics(', source)


if __name__ == '__main__': unittest.main()
