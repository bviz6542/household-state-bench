"""New controller boundaries under explicit CPU worlds; no Habitat evidence."""
from copy import deepcopy
from contextlib import nullcontext
import importlib
import importlib.util
import math
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


# The human-work owner may still be writing its independent module. This test
# stub is only a deferred import boundary; none of its work methods is invoked.
_work_name = "household_state_bench.exercise_session_human_work_v2"
if importlib.util.find_spec(_work_name) is None:
    _work_stub = ModuleType(_work_name)
    _work_stub.HumanWorkMixin = type("HumanWorkMixin", (), {})
    with patch.dict(sys.modules, {_work_name: _work_stub}):
        runtime_module = importlib.import_module("household_state_bench.exercise_session_runtime_v2")
else:
    runtime_module = importlib.import_module("household_state_bench.exercise_session_runtime_v2")

from household_state_bench.exercise_session_workflow_v2 import (
    EXERCISES, HOME, ExerciseSessionWorkflowV2,
)

Runtime = runtime_module.ExerciseSessionRuntimeV2


class NativePathFixture:
    """A straight-line native-path stand-in, deliberately no collision logic."""
    @staticmethod
    def snap_point(point):
        return np.asarray(point).copy()

    @staticmethod
    def find_path(path):
        path.points = [np.asarray(path.requested_start), np.asarray(path.requested_end)]
        return True


class RuntimeBoundaries(unittest.TestCase):
    def make_runtime(self, folder):
        runtime = Runtime.__new__(Runtime)
        actors = {0: SimpleNamespace(base_pos=np.asarray([0., .18, 0.])),
                  1: SimpleNamespace(base_pos=np.asarray([10., .18, 10.]))}
        bounds = {"fixture": ([1., 0., -.2], [2., 1., .2])}
        world = SimpleNamespace(np=np, mn=SimpleNamespace(Vector3=np.asarray),
            hs=SimpleNamespace(ShortestPath=SimpleNamespace),
            sim=SimpleNamespace(pathfinder=NativePathFixture(), get_world_time=lambda: 1.),
            fixture_keys=("fixture",), tick=10, dt=.1, out=Path(folder),
            robot_navmesh_floor_delta=0., actor=lambda uid: actors[uid],
            world_bounds=lambda key: bounds[key], events=[], last_native_elapsed=.104)
        runtime.w = world
        runtime.human_job = runtime.robot_job = None
        runtime.route_rows, runtime._current_route_blocks = [], []
        runtime.transport_rows = []
        runtime.cpu_written_rows = []
        runtime._write_row = lambda filename, row: runtime.cpu_written_rows.append((filename, deepcopy(row)))
        runtime.flow = ExerciseSessionWorkflowV2()
        runtime._last_wait_tick = {}
        return runtime, actors, bounds

    def test_bounded_native_corner_route_keeps_declared_target_and_no_departed_key(self):
        with nullcontext("CPU_MEMORY_ONLY") as folder:
            runtime, _, _ = self.make_runtime(folder)
            target = np.asarray([3., .18, 0.])
            original = target.copy()
            points = runtime.route(0, target)
            np.testing.assert_array_equal(target, original)
            np.testing.assert_allclose(points[-1], target)
            row = runtime.route_rows[-1]
            self.assertTrue(runtime_module.path_clear(row["points"], row["actual_obstacles"], radius=.30))
            self.assertFalse(row["legacy_departed_gate_used"])
            self.assertGreater(len(points), 1)
            self.assertNotIn("departed", runtime.flow.private_audit())

    def test_current_other_actor_block_is_waitable_not_static_layout_success_search(self):
        with nullcontext("CPU_MEMORY_ONLY") as folder:
            runtime, actors, bounds = self.make_runtime(folder)
            bounds["fixture"] = ([6., 0., 6.], [7., 1., 7.])
            actors[1].base_pos = np.asarray([3., .18, 0.])
            with self.assertRaises(runtime_module.CurrentRouteBlocked):
                runtime.route(0, [3., .18, 0.])
            self.assertTrue(runtime._current_route_blocks[-1]["current_dynamic_blocked"])
            self.assertFalse(runtime._current_route_blocks[-1]["native_action_issued"])
            np.testing.assert_array_equal(actors[0].base_pos, [0., .18, 0.])

    def test_same_interval_dynamic_guard_issues_no_locomotion(self):
        with nullcontext("CPU_MEMORY_ONLY") as folder:
            runtime, actors, bounds = self.make_runtime(folder)
            bounds["fixture"] = ([6., 0., 6.], [7., 1., 7.])
            actors[1].base_pos = np.asarray([.5, .18, 0.])
            points = [np.asarray([3., .18, 0.])]
            before = actors[0].base_pos.copy()
            self.assertFalse(runtime.move(0, points))
            np.testing.assert_array_equal(before, actors[0].base_pos)
            self.assertEqual(len(points), 1)
            self.assertEqual(runtime.w.events[-1]["event"], "current_locomotion_wait")
            self.assertFalse(runtime.w.events[-1]["native_action_issued"])

    def test_unavailable_current_route_cannot_create_transport_claim(self):
        with nullcontext("CPU_MEMORY_ONLY") as folder:
            runtime, _, _ = self.make_runtime(folder)
            runtime.w.layout = {"human_approaches": {HOME["dumbbell"]: [1., 0., 0.]}}
            # Current source-body exclusion has its own two geometry tests;
            # this fixture isolates route-before-claim ordering only.
            runtime._source_manipulation_clearance = lambda *args: None
            runtime.route = lambda *args: (_ for _ in ()).throw(runtime_module.CurrentRouteBlocked("current actor"))
            before = runtime.flow.private_audit()
            with self.assertRaises(runtime_module.CurrentRouteBlocked):
                runtime._start_transport("human", "SUPPLY_ITEM dumbbell")
            self.assertEqual(runtime.flow.private_audit(), before)
            self.assertIsNone(runtime.human_job)

    def test_human_allocation_changes_preference_not_shared_transport_capability(self):
        for action in ("SUPPLY_ITEM", "RETURN_ITEM"):
            choices = [action+" dumbbell", action+" barbell"]
            self.assertEqual(runtime_module.allocation_candidates(choices, "human", "human_dumbbell"),
                [action+" dumbbell"])
            self.assertEqual(runtime_module.allocation_candidates(choices, "robot", "human_dumbbell"),
                [action+" barbell"])
        # A private allocation cannot prohibit either actor's actual contract.
        for actor in ("human", "robot"):
            flow = ExerciseSessionWorkflowV2()
            self.assertEqual(flow.claim_transport(actor, "SUPPLY_ITEM", "dumbbell"), "curl_station")
        with self.assertRaises(ValueError):
            runtime_module.allocation_candidates([], "human", "robot_only_capability")

    def test_recovery_uses_current_distinct_gap_and_prop_release(self):
        flow = ExerciseSessionWorkflowV2()
        audit = flow.private_audit()
        required = flow.required_recoveries
        self.assertIsNone(runtime_module.pick_recovery(audit, required))
        audit["completed"] = [EXERCISES[0]]
        self.assertEqual(runtime_module.pick_recovery(audit, required), "Rest")
        audit["rest_boundaries"] = [1]
        audit["recovery_counts"]["Rest"] = 1
        audit["objects"]["water_bottle"]["zone"] = "recovery_station"
        self.assertEqual(runtime_module.pick_recovery(audit, required), "DrinkWater")
        audit["objects"]["water_bottle"]["claim"] = {"actor": "robot"}
        self.assertIsNone(runtime_module.pick_recovery(audit, required))
        audit["completed"] = list(EXERCISES)
        audit["objects"]["water_bottle"]["claim"] = None
        self.assertEqual(runtime_module.pick_recovery(audit, required), "DrinkWater")

    def test_fit_failure_is_saved_before_rejection_without_false_ack(self):
        with nullcontext("CPU_MEMORY_ONLY") as folder:
            runtime, actors, _ = self.make_runtime(folder)
            actors[1].ee_transform = lambda i: SimpleNamespace(translation=[0., 1., i*.3])
            actors[1].sim_obj = SimpleNamespace(joint_positions=[0., 0., 0., 1.])
            row = dict(native_pose_verified=False, max_hand_error=.2)
            hands = np.asarray([[0., 1., 0.], [0., 1., .3]])
            job = dict(key="dumbbell", phase="reach_grasp", source="dumbbell_storage", target="curl_station",
                pose=SimpleNamespace(anatomy={}, initial_hands=hands, work_forward=[1., 0., 0.],
                    fit_targets=lambda *args, **kwargs: deepcopy(row)))
            # The new posture adapter is a separate tested boundary; retain
            # this original assertion on recording a rejected native FK row.
            proposal = dict(original_hands=hands, profile={}, pelvis_drop_m=.24,
                torso_pitch_radians=math.radians(30.), elbow_targets=hands, diagnostic=[], body={})
            with patch("household_state_bench.exercise_session_transport_pose_v2.transport_pose_targets", return_value=proposal), \
                    self.assertRaisesRegex(RuntimeError, "strict native"):
                runtime._fit_transport(job, hands, 1.)
            self.assertFalse(runtime.transport_rows[-1]["audit"]["native_pose_verified"])
            self.assertNotIn("last_fit", job)

    def test_current_terminal_is_reread_and_can_be_lost(self):
        runtime = Runtime.__new__(Runtime)
        runtime.allocation = "shared"
        snapshots = iter([dict(current_geometry_and_ownership_pass=True), dict(current_geometry_and_ownership_pass=False)])
        runtime.flow = SimpleNamespace(terminal=lambda: True,
            terminal_current_evidence=lambda final: next(snapshots),
            current_terminal=lambda evidence: evidence["current_geometry_and_ownership_pass"])
        self.assertTrue(runtime.native_terminal()["pass_current"])
        self.assertFalse(runtime.native_terminal()["pass_current"])

    def test_completed_robot_lift_retains_exact_held_job_during_dynamic_block(self):
        runtime = Runtime.__new__(Runtime)
        runtime.robot_job = dict(phase="lift_carry", key="dumbbell", target="curl_station", action="SUPPLY_ITEM")
        runtime.w = SimpleNamespace(grasp=lambda uid: SimpleNamespace(is_grasped=True, snap_idx=302),
            items=dict(dumbbell=SimpleNamespace(object_id=302)))
        waits, events = [], []
        runtime._wait = lambda actor, reason: waits.append((actor, reason))
        runtime.event = lambda name, **fields: events.append((name, fields))
        with patch.object(runtime_module.ExerciseReferenceV2, "advance_robot",
                side_effect=runtime_module.CurrentRouteBlocked("current human")):
            runtime.advance_robot()
        self.assertEqual(runtime.robot_job["phase"], "await_carry_route")
        self.assertIsNone(runtime.robot_job["route"])
        self.assertEqual(events[0][0], "robot_held_route_pending")
        self.assertTrue(events[0][1]["physical_body_retained"])
        self.assertEqual(waits[0][0], "robot")
        runtime.w.layout = dict(robot_approaches=dict(curl_station=[1., 0., 0.]))
        runtime.route = lambda *args: (_ for _ in ()).throw(runtime_module.CurrentRouteBlocked("still occupied"))
        retained = []
        runtime.held_update = lambda *args: retained.append(args)
        runtime.advance_robot()
        self.assertEqual(runtime.robot_job["phase"], "await_carry_route")
        self.assertEqual(len(retained), 1)
        with patch.object(runtime_module.ExerciseReferenceV2, "advance_robot") as advance:
            runtime.route = lambda *args: [np.asarray([1., 0., 0.])]
            runtime.advance_robot()
        self.assertEqual(runtime.robot_job["phase"], "carry")
        advance.assert_called_once_with(runtime)

    def test_human_work_replan_accepts_work_target_record_without_transport_source(self):
        with nullcontext("CPU_MEMORY_ONLY") as folder:
            runtime, actors, bounds = self.make_runtime(folder)
            bounds["fixture"] = ([6., 0., 6.], [7., 1., 7.])
            actors[1].base_pos = np.asarray([0., .18, 0.])
            actors[0].base_pos = np.asarray([.5, .18, 0.])
            runtime.human_job = dict(kind="session_work", phase="approach_work",
                target=dict(position=[3., .18, 0.], yaw=0.))
            requested = []
            def blocked(uid, target):
                requested.append((uid, target))
                raise runtime_module.CurrentRouteBlocked("current other actor")
            runtime.route = blocked
            points = [np.asarray([3., .18, 0.])]
            self.assertFalse(runtime.move(1, points))
            self.assertEqual(requested, [(1, [3., .18, 0.])])
            self.assertEqual(runtime.human_job["phase"], "approach_work")
            self.assertEqual(len(points), 1)

    def test_blocked_available_exercise_can_fall_back_to_current_self_preparation(self):
        runtime = Runtime.__new__(Runtime)
        runtime.human_job = None
        runtime.flow = ExerciseSessionWorkflowV2()
        runtime.allocation = "shared"
        runtime._ordered_transport_choices = lambda actor: ["SUPPLY_ITEM dumbbell"]
        attempted = []
        def blocked_work(kind):
            attempted.append(("work", kind))
            raise runtime_module.CurrentRouteBlocked("current other actor")
        runtime.begin_human_work = blocked_work
        runtime._start_transport = lambda actor, command: attempted.append((actor, command)) or True
        runtime.advance_human()
        self.assertEqual(attempted, [("work", "YogaSequence"), ("human", "SUPPLY_ITEM dumbbell")])


if __name__ == "__main__":
    unittest.main()
