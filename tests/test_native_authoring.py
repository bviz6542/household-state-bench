from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import unittest
import uuid

from household_state_bench.native_authoring import (
    LOCK_FILES, REQUIRED_EXECUTION_SOURCES, create_survey_plan, declare_placement_plan,
    freeze_survey_plan, validate_survey_plan, write_draft_plan,
)

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def fixture_repo():
    base = ROOT / "build" / "native-authoring-tests"
    base.mkdir(parents=True, exist_ok=True)
    temporary = base / uuid.uuid4().hex
    temporary.mkdir()
    try:
        for relative in LOCK_FILES:
            target = temporary / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
        for relative in REQUIRED_EXECUTION_SOURCES:
            target = temporary / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("# synthetic source-lock test fixture; never executed\n", encoding="utf-8")
        yield temporary
    finally:
        target = temporary.resolve()
        if not target.is_relative_to(base.resolve()) or target == base.resolve():
            raise RuntimeError("Unsafe authoring test cleanup")
        shutil.rmtree(target)


def execution_arguments():
    runtime = {key: "/synthetic-test-only/" + key for key in (
        "partnr_root", "scenes_dir", "humanoid_urdf", "humanoid_motion", "dataset",
        "metadata_root", "upstream_handoff_root", "native_python", "output")}
    runtime["object_template_dirs"] = []
    return dict(seed=123, source_episode_id="source-fixture-only", survey_episode_id="survey_fixture_only",
        source_dataset_sha256="a"*64,
        physical_gpu_uuid="GPU-synthetic-test-only", runtime=runtime,
        execution_source_paths=sorted(REQUIRED_EXECUTION_SOURCES),
        seed_inventory_receipt={"path": "test-only-inventory.json", "sha256": "0"*64})


class NativeAuthoringTests(unittest.TestCase):
    def test_draft_records_twelve_assets_without_native_handles_poses_or_seed(self):
        plan = create_survey_plan(ROOT)
        self.assertEqual(validate_survey_plan(plan, ROOT)["status"], "PLAN_VALID")
        self.assertIsNone(plan["execution"])
        self.assertEqual(len(plan["requested_objects"]), 12)
        self.assertEqual(sum(r["is_container"] for r in plan["requested_objects"]), 2)
        self.assertEqual(plan["protocol"]["planned_current_final_predicates"], 15)
        for row in plan["requested_objects"]:
            self.assertIsNone(row["native_object_handle"])
            self.assertIsNone(row["world_position"])
            self.assertIsNone(row["world_rotation_xyzw"])
            self.assertEqual(len(row["template"]["template_sha256"]), 64)
        self.assertEqual(plan["survey"]["new_task_objects_placed"], 0)
        self.assertFalse(plan["survey"]["state_world_or_state_engine_constructed"])
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("habitat", sys.modules)

    def test_source_protocol_case_and_scope_mutations_rejected(self):
        with self.assertRaisesRegex(ValueError, "limited to dinner"):
            create_survey_plan(ROOT, "9501")
        plan = create_survey_plan(ROOT)
        for mutate in (
            lambda p: p["limits"].update(environment_steps=1),
            lambda p: p["limits"].update(automatic_retries=1),
            lambda p: p["requested_objects"][0].update(world_position=[0, 1, 0]),
            lambda p: p["source_locks"][0].update(sha256="0"*64),
            lambda p: p.update(native_ready=True),
        ):
            changed = deepcopy(plan)
            mutate(changed)
            with self.assertRaisesRegex(ValueError, "changed from this reviewed draft"):
                validate_survey_plan(changed, ROOT)

    def test_explicit_freeze_pins_adapter_and_worker_cannot_refreeze(self):
        with fixture_repo() as root:
            draft = create_survey_plan(root)
            frozen = freeze_survey_plan(draft, root, **execution_arguments())
            self.assertTrue(validate_survey_plan(frozen, root)["frozen"])
            self.assertIsNone(draft["execution"])
            with self.assertRaisesRegex(ValueError, "Cannot refreeze"):
                freeze_survey_plan(frozen, root, **execution_arguments())
            (root / sorted(REQUIRED_EXECUTION_SOURCES)[0]).write_text("# changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "adapter source changed"):
                validate_survey_plan(frozen, root)

    def test_freeze_rejects_bool_seed_other_gpu_reused_identity_or_missing_source_lock(self):
        with fixture_repo() as root:
            draft = create_survey_plan(root)
            for update in (dict(seed=True), dict(seed=-1), dict(survey_episode_id="9502"),
                dict(survey_episode_id="source-fixture-only"), dict(source_dataset_sha256=""),
                dict(execution_source_paths=[])):
                arguments = execution_arguments()
                arguments.update(update)
                with self.assertRaises(ValueError):
                    freeze_survey_plan(draft, root, **arguments)
            frozen = freeze_survey_plan(draft, root, **execution_arguments())
            frozen["execution"]["physical_gpu_index"] = 1
            with self.assertRaisesRegex(ValueError, "physical GPU0"):
                validate_survey_plan(frozen, root)

    def test_draft_writer_is_exclusive_and_does_not_create_native_episode(self):
        with fixture_repo() as root:
            path = root / "new_plan.json"
            report = write_draft_plan(root, path)
            self.assertFalse(report["seed_reserved"])
            self.assertFalse(report["native_or_model_started"])
            with self.assertRaises(FileExistsError):
                write_draft_plan(root, path)
            self.assertEqual(list(root.rglob("episodes.json.gz")), [])

    def test_pose_declaration_requires_completed_evidence_and_one_finite_pose_per_object(self):
        plan = create_survey_plan(ROOT)
        receipt = dict(status="SCENE_ASSET_GEOMETRY_SURVEY_COMPLETE", owned_process_exited=True,
            target_blueprint_sha256=plan["target_blueprint_sha256"], raw_manifest_sha256="0"*64)
        poses = [dict(object_id=r["id"], support_id=r["initial_support"],
            receptacle_name="synthetic-test-only", position=[0, 0, 0], rotation_xyzw=[0, 0, 0, 1])
            for r in plan["requested_objects"]]
        result = declare_placement_plan(receipt, plan, ROOT, poses)
        self.assertFalse(result["native_ready"])
        self.assertIsNone(result["seed"])
        self.assertFalse(result["automatic_retry_or_pose_search"])
        for change in (lambda p: p.pop(), lambda p: p[0].update(position=[float("nan"), 0, 0]),
            lambda p: p[0].update(rotation_xyzw=[0, 0, 0, 0]),
            lambda p: p[0].update(support_id="unknown"),
            lambda p: p[0].update(alternative_positions=[[1, 2, 3]])):
            changed = deepcopy(poses)
            change(changed)
            with self.assertRaises(ValueError):
                declare_placement_plan(receipt, plan, ROOT, changed)
        receipt["owned_process_exited"] = False
        with self.assertRaisesRegex(ValueError, "owned-exit"):
            declare_placement_plan(receipt, plan, ROOT, poses)


if __name__ == "__main__":
    unittest.main()
