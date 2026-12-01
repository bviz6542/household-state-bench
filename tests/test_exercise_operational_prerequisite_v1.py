"""Task-owned synthetic BODY/manager boundaries; no SDK/native evidence."""
import ast
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest
import uuid

from household_state_bench.geometry_inspection import identity, multiply
from household_state_bench.exercise_operational_prerequisite_v1 import (
    InstalledManagers, KinematicAttachment, pose_error,
)


def pose(angle=0., position=(0, 0, 0)):
    c, s = math.cos(angle), math.sin(angle)
    return [[c, 0, s, position[0]], [0, 1, 0, position[1]],
            [-s, 0, c, position[2]], [0, 0, 0, 1]]


class Object:
    object_id = 372
    def __init__(self, matrix):
        self._matrix, self.writes = copy.deepcopy(matrix), 0
        self.root_scene_node = SimpleNamespace(absolute_transformation=pose(0, (99, 98, 97)))
    @property
    def transformation(self):
        return self._matrix
    @transformation.setter
    def transformation(self, value):
        self.writes += 1
        self._matrix = copy.deepcopy(value)


class Actor:
    def __init__(self, ee):
        self.ee = ee
    def ee_transform(self, index):
        return copy.deepcopy(self.ee)


class Manager:
    def __init__(self, sim, actor, slot):
        self._sim, self._managed_articulated_agent, self.ee_index = sim, actor, slot
        self._snapped_obj_id = self._snapped_marker_id = None
        self._snap_constraints = []
        self._keep_T = self._leave_info = None
        self._kinematic_mode = self._automatically_update_snapped_object = True
        self.calls, self.jump = [], False
    @property
    def snap_idx(self):
        return self._snapped_obj_id
    @property
    def snapped_marker_id(self):
        return self._snapped_marker_id
    @property
    def is_grasped(self):
        return self.snap_idx is not None or self.snapped_marker_id is not None
    def snap_to_obj(self, object_id, force=True):
        self.calls.append(('snap', force))
        self._snapped_obj_id = object_id
        if self.jump:
            matrix = copy.deepcopy(self._sim.obj.transformation)
            matrix[0][3] += 1
            self._sim.obj.transformation = matrix
        if force:
            self.update_object_to_grasp()
    def update_object_to_grasp(self):
        self.calls.append(('update', self.snap_idx))
        if self.snap_idx is None or not self._automatically_update_snapped_object:
            return
        self._sim.obj.transformation = multiply(self._managed_articulated_agent.ee_transform(self.ee_index),
                                               identity() if self._keep_T is None else self._keep_T)
    def desnap(self, force=False):
        self.calls.append(('desnap', force))
        self._snapped_obj_id = self._snapped_marker_id = None
        # Faithful no-constraint branch: private offset remains until shim clears it.


class Data:
    def __init__(self, actor, managers):
        self.articulated_agent, self.grasp_mgrs = actor, managers
        self.cfg = SimpleNamespace(grasp_managers=len(managers))


class Agents:
    def __init__(self, sim, rows):
        self._sim, self._all_agent_data = sim, rows
    def __len__(self):
        return len(self._all_agent_data)
    def __getitem__(self, index):
        return self._all_agent_data[index]


class Graph:
    def __init__(self):
        self.obj_to_children, self.obj_to_parents, self.relation_types = {}, {}, {}


class KRM:
    def __init__(self, sim):
        self.sim, self.relationship_graph, self.prev_root_obj_state = sim, Graph(), {}


class World:
    def __init__(self):
        self.tick, self.records, self.fail_label = 0, {}, None
        self.obj = Object(pose(.7, (.45, .2, -.3)))
        self.sim = SimpleNamespace(obj=self.obj, habitat_config=SimpleNamespace(kinematic_mode=True), get_world_time=lambda:0.)
        self.sim.kinematic_relationship_manager = KRM(self.sim)
        self.actors = [Actor(pose(.4, (.4, .2, -.3))), Actor(identity())]
        rows = [Data(actor, [Manager(self.sim, actor, i) for i in range(count)])
                for actor, count in zip(self.actors, (1, 2))]
        self.sim.agents_mgr = Agents(self.sim, rows)
        # Explicit CPU double; production factory requires actual loaded module/code.
        self.contract = object.__new__(InstalledManagers)
        self.contract.classes = (Manager, Agents, Data, KRM, Graph)
        self.contract.check = lambda:None
    def actor(self, uid):
        return self.actors[uid]
    def matrix_rows(self, matrix):
        return copy.deepcopy(matrix)
    def native_matrix(self, matrix):
        return copy.deepcopy(matrix)
    def write(self, name, value):
        self.records[name] = copy.deepcopy(value)
        if self.fail_label and value[-1].get('label') == self.fail_label:
            self.fail_label = None
            raise OSError('Synthetic partial record failure after snap')
    def attachment(self):
        return KinematicAttachment(self, self.contract, self.obj, [-.05, 0, 0])


class OperationalBoundaries(unittest.TestCase):
    def test_measured_body_K_native_only_carry_and_released_offset_clear(self):
        world = World(); trial = world.attachment()
        original = copy.deepcopy(world.obj.transformation)
        K = trial.acquire()
        self.assertEqual(trial.manager.calls[0], ('snap', False))
        self.assertLess(pose_error(world.obj.transformation, original)['translation_m'], 1e-12)
        self.assertEqual(world.obj.writes, 1)  # The synthetic native update is the sole setter.
        self.assertNotEqual(K, world.obj.root_scene_node.absolute_transformation)
        world.actors[0].ee = pose(.9, (.8, .25, -.5))
        trial.update()
        self.assertEqual(trial.K, K)
        self.assertEqual(world.obj.transformation, multiply(world.actors[0].ee, K))
        released = trial.release()
        self.assertIsNone(trial.manager._keep_T)
        self.assertIsNone(trial.manager.snap_idx)
        self.assertFalse(trial.manager.is_grasped)
        before = world.obj.writes
        trial.manager.update_object_to_grasp()
        self.assertEqual(world.obj.writes, before)
        self.assertEqual(world.obj.transformation, released)

    def test_all_EE_slots_include_foreign_second_human_hand(self):
        world = World()
        foreign = world.sim.agents_mgr[1].grasp_mgrs[1]
        foreign._snapped_obj_id = 999
        trial = world.attachment()
        with self.assertRaisesRegex(RuntimeError, 'foreign'):
            trial.acquire()
        self.assertEqual(foreign.snap_idx, 999)
        self.assertFalse(trial.manager.calls)

    def test_all_slot_count_and_EE_owner_contract_mismatches_refuse(self):
        for mutate in (lambda w:setattr(w.sim.agents_mgr[1].cfg, 'grasp_managers', 1),
                       lambda w:setattr(w.sim.agents_mgr[1].grasp_mgrs[1], 'ee_index', 0)):
            world = World(); mutate(world)
            with self.assertRaises(RuntimeError):
                world.attachment()

    def test_registered_bar_child_refuses_without_graph_or_foreign_changes(self):
        world = World(); trial = world.attachment()
        graph = world.sim.kinematic_relationship_manager.relationship_graph
        graph.obj_to_children[372] = [999]
        graph.obj_to_parents[999] = 372
        graph.relation_types[(372, 999)] = 'ontop'
        original = copy.deepcopy(graph.__dict__)
        with self.assertRaisesRegex(RuntimeError, 'dependent'):
            trial.acquire()
        self.assertEqual(graph.__dict__, original)
        self.assertFalse(trial.manager.calls)

    def test_raw_acquisition_jump_is_not_undone(self):
        world = World(); trial = world.attachment()
        before = copy.deepcopy(world.obj.transformation)
        trial.manager.jump = True
        with self.assertRaisesRegex(RuntimeError, 'jump'):
            trial.acquire()
        self.assertAlmostEqual(world.obj.transformation[0][3], before[0][3]+1)
        self.assertIsNone(trial.manager.snap_idx)
        self.assertIsNone(trial.manager._keep_T)
        self.assertFalse(any(call[0] == 'update' for call in trial.manager.calls))

    def test_post_snap_failure_desnaps_before_any_identity_fallback_update(self):
        world = World(); trial = world.attachment()
        world.fail_label = 'after_snap_before_offset'
        with self.assertRaises(OSError):
            trial.acquire()
        self.assertEqual([call[0] for call in trial.manager.calls], ['snap', 'desnap'])
        self.assertEqual(world.obj.writes, 0)
        self.assertIsNone(trial.manager.snap_idx)
        self.assertIsNone(trial.manager._keep_T)
        self.assertIn('acquisition_failure_raw', [row['label'] for row in trial.rows])

    def test_stale_offset_flags_far_EE_and_invalid_body_refuse_before_snap(self):
        mutations = [lambda w,t:setattr(t.manager, '_keep_T', identity()),
                     lambda w,t:setattr(t.manager, '_automatically_update_snapped_object', False),
                     lambda w,t:setattr(w.actors[0], 'ee', pose(0, (10, 20, 30))),
                     lambda w,t:w.obj._matrix[0].__setitem__(0, math.nan)]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                world = World(); trial = world.attachment(); mutate(world, trial)
                with self.assertRaises((RuntimeError, ValueError)):
                    trial.acquire()
                self.assertFalse(trial.manager.calls)

    def test_retuned_offset_or_foreign_marker_stops_carry(self):
        world = World(); trial = world.attachment(); trial.acquire()
        trial.manager._keep_T[0][3] += .01
        with self.assertRaisesRegex(RuntimeError, 'retuned'):
            trial.update()
        trial.cleanup()
        world = World(); trial = world.attachment(); trial.acquire()
        world.sim.agents_mgr[1].grasp_mgrs[1]._snapped_marker_id = 'foreign_marker'
        with self.assertRaisesRegex(RuntimeError, 'foreign'):
            trial.update()
        trial.cleanup()
        self.assertEqual(world.sim.agents_mgr[1].grasp_mgrs[1].snapped_marker_id, 'foreign_marker')

    def test_DRAFT_plan_fails_before_any_runtime_or_output(self):
        repo = Path(__file__).resolve().parents[1]
        folder = repo/'build'/('operational-contract-'+uuid.uuid4().hex)
        folder.mkdir(parents=True)
        try:
            path = folder/'draft.json'; path.write_text(json.dumps({'kind':'exercise_operational_prerequisite_v1', 'status':'DRAFT'}))
            spec = importlib.util.spec_from_file_location('exercise_component_preflight_cpu', repo/'scripts/probe_exercise_operational_prerequisite_v1.py')
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            with self.assertRaisesRegex(ValueError, 'DRAFT'):
                module.preflight(repo, path, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual({p.name for p in folder.iterdir()}, {'draft.json'})
        finally:
            assert folder.resolve().is_relative_to((repo/'build').resolve())
            shutil.rmtree(folder)


if __name__ == '__main__':
    unittest.main()
