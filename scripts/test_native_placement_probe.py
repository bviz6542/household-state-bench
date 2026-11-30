"""CPU plan/trace/ownership boundaries; no Habitat/model/native execution."""
from copy import deepcopy
import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from household_state_bench.native_authoring import create_survey_plan
from household_state_bench.native_placement_probe import create_placement_plan, validate_placement_plan, validate_poses
import native_placement_probe as worker
import launch_native_placement_probe as launcher


class Range:
    min = [0.0, 0.0, 0.0]
    max = [1.0, 1.0, 1.0]


class PlacementProbeCPU(unittest.TestCase):
    def plan(self):
        return create_placement_plan(ROOT, ROOT / "benchmark/native_authoring/placement_9502_candidate.json")

    def test_actual_candidate_and_raw_completed_survey_form_unfrozen_twelve_pose_plan(self):
        plan = self.plan()
        self.assertEqual(validate_placement_plan(plan, ROOT)["status"], "INITIAL_PLACEMENT_PLAN_VALID")
        self.assertIsNone(plan["execution"])
        self.assertFalse(plan["native_ready"])
        self.assertEqual(len(plan["placements"]), 12)
        base = create_survey_plan(ROOT)
        self.assertTrue({p["path"] for p in base["source_locks"]} <= {p["path"] for p in plan["source_locks"]})

    def test_pose_or_single_attempt_limit_mutation_fails(self):
        for edit in (lambda p: p["placements"][0]["position"].__setitem__(1, 999),
                     lambda p: p["snap_policy"].update(calls_per_object_max=2),
                     lambda p: p["limits"].update(environment_steps=1)):
            changed = self.plan()
            edit(changed)
            with self.assertRaises(ValueError):
                validate_placement_plan(changed, ROOT)

    def test_duplicate_or_unobserved_receptacle_is_not_a_new_candidate(self):
        plan = self.plan()
        geometry = worker.read_link(plan["survey_evidence"]["native_geometry"], ROOT)
        for edit in (lambda p: p.__setitem__(1, deepcopy(p[0])),
                     lambda p: p[0].update(receptacle_name="unobserved_fallback")):
            poses = deepcopy(plan["placements"])
            edit(poses)
            with self.assertRaises(ValueError):
                validate_poses(poses, plan["requested_objects"], geometry)

    def test_passive_trace_records_one_false_return_and_restores_hook(self):
        def fake_snap(sim, obj, support_obj_ids=None, ignore_obj_ids=None, dbv=None, max_collision_depth=.01):
            bb_ray_prescreen_results = {"surface_snap_point": None}
            return False
        result, trace = worker.snap_once_with_trace(fake_snap, None, SimpleNamespace(object_id=7), [3])
        self.assertFalse(result)
        self.assertEqual(trace["calls"], 1)
        self.assertEqual(len(trace["returns"]), 1)
        self.assertIsNone(trace["returns"][0]["locals"]["bb_ray_prescreen_results"]["surface_snap_point"])
        self.assertTrue(trace["trace_restored"])
        self.assertIsNone(sys.gettrace())

    def test_native_function_exception_retains_trace_without_retry(self):
        def broken_snap(sim, obj, **kwargs):
            raise RuntimeError("CPU fixture: native API failure")
        result, trace = worker.snap_once_with_trace(broken_snap, None, SimpleNamespace(object_id=7), [3])
        self.assertIsNone(result)
        self.assertEqual(trace["calls"], 1)
        self.assertEqual(trace["function_error"]["type"], "RuntimeError")
        self.assertTrue(trace["trace_restored"])

    def test_origin_bounds_frame_mismatch_fails_before_pose_assignment(self):
        obj = SimpleNamespace(aabb=Range(), collision_shape_aabb=Range())
        before = {"object_exposed": {k: {"min": [0., 0., 0.], "max": [1., 1., 1.]} for k in ("aabb", "collision_shape_aabb")}}
        self.assertEqual(worker.verify_origin_bounds(obj, before)["max_abs_errors_m"]["aabb"], 0.)
        changed = deepcopy(before)
        changed["object_exposed"]["collision_shape_aabb"]["min"][0] = .01
        with self.assertRaises(ValueError):
            worker.verify_origin_bounds(obj, changed)

    def test_new_worker_marker_is_blocked_without_signaling(self):
        with mock.patch.object(launcher, "owned_compute_jobs", return_value=[]), \
                mock.patch.object(Path, "iterdir", return_value=iter([Path("/proc/999")])), \
                mock.patch.object(Path, "read_text", return_value="Uid:\t123\t123\t123\t123\n"), \
                mock.patch.object(Path, "read_bytes", return_value=b"python\0scripts/native_placement_probe.py\0"):
            jobs = launcher.stage_jobs(Path("/fake"), uid=123, excluded_pid=1)
        self.assertEqual(jobs[0]["pid"], 999)

    def test_python39_syntax_no_step_model_or_StateWorld(self):
        for path in (ROOT / "src/household_state_bench/native_placement_probe.py", ROOT / "scripts/native_placement_probe.py", ROOT / "scripts/launch_native_placement_probe.py"):
            tree = ast.parse(path.read_bytes(), feature_version=(3, 9))
            bad = [n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id in {"StateWorld", "StateEngine"}]
            bad += [n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr in {"step", "step_physics", "generate", "backward"}]
            self.assertEqual(bad, [])
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("habitat_sim", sys.modules)


if __name__ == "__main__":
    unittest.main()
