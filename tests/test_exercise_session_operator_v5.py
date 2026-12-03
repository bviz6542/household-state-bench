"""Latest-main and complete-reference operator gates, no native imports."""
import copy
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("exercise_operator_v5", ROOT/"scripts/run_exercise_session_native_v5.py")
operator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(operator)
DIGEST = "a"*64


class NativePlan(unittest.TestCase):
    def plan(self):
        return dict(schema="exercise_session_native_v5", training=False, mode="qwen", max_native_seconds=600,
            layout="benchmark/scenarios/home_exercise_v2/layout_candidate_v8.json", repo=str(ROOT), main_commit="b"*40,
            source_files=[dict(path="src/actual.py", sha256=DIGEST)],
            runtime=dict(path="runtime.json", sha256=DIGEST),
            external_files=[dict(path="native.py", sha256=DIGEST)],
            descriptor_proof={k:dict(path="docs/"+k+".json", sha256=DIGEST) for k in ("metadata", "parent_launch")},
            reviews=[dict(path="review.json", sha256=DIGEST, required_status="CPU_PASS")],
            max_choices=64, model_calls_planned=64,
            complete_reference=dict(path="reference.json", sha256=DIGEST))

    def reference(self):
        return dict(current_native_terminal_pass=True, environment_closed=True, execution_main_commit="b"*40,
                    mode="reference", model_calls=0,
                    reference_controller="CONTROLLED_SCRIPTED_REFERENCE_DEFER_BAR_RETURN_TO_HUMAN",
                    controlled_reference_human_bar_return_covered=True)

    def check(self, plan, reference=None, branch="main", dirty="", external_bad=False):
        def read(path):
            if str(path) == "plan.json": return plan
            if str(path) == "reference.json": return reference if reference is not None else self.reference()
            return dict(status="CPU_PASS")
        def git(argv, **kwargs):
            if argv[1:3] == ["rev-parse", "HEAD"]: return "b"*40+"\n"
            if argv[1:3] == ["branch", "--show-current"]: return branch+"\n"
            return dirty
        def sha(path):
            return "wrong" if external_bad and str(path) == "native.py" else DIGEST
        with patch.object(operator, "read", side_effect=read), patch.object(operator, "sha", side_effect=sha), \
                patch.object(operator.subprocess, "check_output", side_effect=git):
            return operator.validate_plan("plan.json", DIGEST)

    def test_valid_complete_same_main_reference_admits_plan_only(self):
        self.assertEqual(self.check(self.plan())["mode"], "qwen")

    def test_dirty_or_nonmain_execution_and_mismatched_external_bytes_reject(self):
        for kwargs in (dict(branch="codex/draft"), dict(dirty=" M src/actual.py"), dict(external_bad=True)):
            with self.subTest(kwargs=kwargs), self.assertRaises(AssertionError):
                self.check(self.plan(), **kwargs)

    def test_missing_or_incomplete_or_different_source_reference_rejects(self):
        missing = self.plan()
        missing.pop("complete_reference")
        with self.assertRaises(KeyError): self.check(missing)
        for field, value in (("current_native_terminal_pass", False), ("environment_closed", False),
                             ("execution_main_commit", "c"*40), ("mode", "qwen"), ("model_calls", 1)):
            reference = self.reference(); reference[field] = value
            with self.subTest(field=field), self.assertRaises(AssertionError):
                self.check(self.plan(), reference)

    def test_empty_source_review_or_external_inventory_rejects(self):
        for key in ("source_files", "reviews", "external_files"):
            plan = self.plan(); plan[key] = []
            with self.subTest(key=key), self.assertRaises(AssertionError):
                self.check(plan)

    def test_missing_false_or_other_controller_human_branch_coverage_rejects(self):
        for field in ("reference_controller", "controlled_reference_human_bar_return_covered"):
            reference = self.reference(); reference.pop(field)
            with self.subTest(missing=field), self.assertRaises(KeyError):
                self.check(self.plan(), reference)
        for field,value in (("reference_controller", "DEFAULT_REFERENCE"),
                            ("controlled_reference_human_bar_return_covered", False)):
            reference = self.reference(); reference[field] = value
            with self.subTest(field=field,value=value), self.assertRaises(AssertionError):
                self.check(self.plan(), reference)


if __name__ == "__main__": unittest.main()
