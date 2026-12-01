"""New role-snapshot regressions only; no SDK, native environment or seed."""
import ast
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/probe_workspace_front_routes_v2.py'
SPEC = importlib.util.spec_from_file_location('front_routes_role_snapshot_v2', SCRIPT)
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


def fake_world():
    eye = [[float(i == j) for j in range(4)] for i in range(4)]
    robot = SimpleNamespace(sim_obj=SimpleNamespace(joint_positions=[.1, .2], transformation=copy.deepcopy(eye)),
                            base_transformation=copy.deepcopy(eye))
    human = SimpleNamespace(sim_obj=SimpleNamespace(joint_positions=[.3, .4], transformation=copy.deepcopy(eye)),
                            base_transformation=copy.deepcopy(eye), offset_transform=copy.deepcopy(eye))
    managers = [SimpleNamespace(is_grasped=False, snap_idx=None) for _ in range(2)]
    actors = [robot, human]
    np = SimpleNamespace(asarray=lambda x: SimpleNamespace(tolist=lambda: copy.deepcopy(x)))
    return SimpleNamespace(np=np, actor=lambda uid: actors[uid], grasp=lambda uid: managers[uid]), actors


class FrontRoleSnapshotTests(unittest.TestCase):
    def test_robot_without_human_offset_is_a_complete_role_snapshot(self):
        world, actors = fake_world()
        self.assertFalse(hasattr(actors[0], 'offset_transform'))
        row = PROBE.actor_state(world, 0)
        self.assertEqual(row['actor_role'], 'SPOT_ROBOT')
        self.assertEqual(row['joints'], [.1, .2])
        self.assertEqual(len(row['native_root']), 4)
        self.assertIsNone(row['offset'])
        self.assertEqual(row['offset_applicability'], 'NOT_APPLICABLE_TO_PINNED_SPOT_ROBOT_ROLE')

    def test_human_offset_is_mandatory_and_copied_for_invariance(self):
        world, actors = fake_world()
        before = PROBE.actor_state(world, 1)
        actors[1].offset_transform[0][3] = 1.0
        after = PROBE.actor_state(world, 1)
        self.assertEqual(before['offset'][0][3], 0.0)
        self.assertNotEqual(before, after)
        del actors[1].offset_transform
        with self.assertRaises(AttributeError):
            PROBE.actor_state(world, 1)

    def test_robot_joints_and_grasp_are_still_mandatory_and_unknown_role_rejected(self):
        world, actors = fake_world()
        before = PROBE.actor_state(world, 0)
        actors[0].sim_obj.joint_positions[0] = 2.0
        self.assertNotEqual(before, PROBE.actor_state(world, 0))
        del actors[0].sim_obj.joint_positions
        with self.assertRaises(AttributeError):
            PROBE.actor_state(world, 0)
        with self.assertRaises(ValueError):
            PROBE.actor_state(world, 2)

    def test_fixed_geometry_queries_and_gate_are_unchanged(self):
        def functions(path):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            return {node.name: ast.dump(node, include_attributes=False)
                    for node in tree.body if isinstance(node, ast.FunctionDef)}
        old, new = functions(ROOT / 'scripts/probe_workspace_front_routes_v1.py'), functions(SCRIPT)
        for name in ('declared_front', 'snap_gate', 'inspect_five', 'require_invariant'):
            self.assertEqual(old[name], new[name], name)


if __name__ == '__main__':
    unittest.main()
