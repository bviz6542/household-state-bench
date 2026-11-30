"""CPU checks for the one-attempt survey worker; native code is never imported."""
import ast
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("native_scene_survey", ROOT / "scripts/native_scene_survey.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class Vector:
    def __iter__(self):
        return iter([1.0, 2.0, 3.0])

    def min(self):
        return 1.0

    def max(self):
        return 3.0


class Range:
    min = Vector()
    max = Vector()


class NativeSurveyCPU(unittest.TestCase):
    def test_vector_reduction_methods_and_range_properties_are_distinct(self):
        self.assertEqual(worker.native_value(Vector()), [1.0, 2.0, 3.0])
        self.assertEqual(worker.native_value(Range()), {"min": [1.0, 2.0, 3.0], "max": [1.0, 2.0, 3.0]})

    def test_wrong_plan_hash_stops_before_plan_import_validation_or_output_creation(self):
        with mock.patch.object(worker, "digest", return_value="different"), \
                mock.patch.object(worker, "validate_survey_plan") as validate, \
                mock.patch.object(Path, "mkdir") as mkdir:
            with self.assertRaisesRegex(ValueError, "plan bytes differ"):
                worker.preflight("frozen.json", "expected", "paths.json", "fresh")
            validate.assert_not_called()
            mkdir.assert_not_called()

    def test_draft_cannot_start_native_or_create_an_attempt(self):
        with mock.patch.object(worker, "digest", return_value="expected"), \
                mock.patch.object(worker, "read", return_value={"status": "DRAFT_UNFROZEN", "execution": None}), \
                mock.patch.object(worker, "validate_survey_plan"), \
                mock.patch.object(Path, "mkdir") as mkdir:
            with self.assertRaisesRegex(ValueError, "CPU draft cannot"):
                worker.preflight("draft.json", "expected", "paths.json", "fresh")
            mkdir.assert_not_called()
        self.assertNotIn("habitat_sim", sys.modules)
        self.assertNotIn("torch", sys.modules)

    def test_worker_and_adapter_have_python39_syntax_and_no_explicit_step_or_snap_calls(self):
        # This is a parser compatibility check in the CPU interpreter, not an
        # assertion that the actual native3.9 interpreter or APIs ran successfully.
        for path in (ROOT / "scripts/native_scene_survey.py", ROOT / "src/household_state_bench/native_runtime_adapter.py"):
            tree = ast.parse(path.read_bytes(), feature_version=(3, 9))
            forbidden = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute) and node.func.attr in {"step", "step_physics", "snap_down"}:
                        forbidden.append(node.func.attr)
                    elif isinstance(node.func, ast.Name) and node.func.id in {"StateWorld", "StateEngine"}:
                        forbidden.append(node.func.id)
            self.assertEqual(forbidden, [])


if __name__ == "__main__":
    unittest.main()
