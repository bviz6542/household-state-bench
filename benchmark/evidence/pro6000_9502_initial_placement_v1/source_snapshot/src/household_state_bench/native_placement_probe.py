"""Source-only plans for ONE declared initial-placement prerequisite attempt.

This stage follows a completed scene/asset survey. It is not native episode
authoring, a complete task reset/reference, an action rollout or a model run.
No simulator/native module is imported by these functions.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path, PurePosixPath
import re

from .native_authoring import canonical_sha256, create_survey_plan
from .native_runtime_adapter import digest, validate_runtime_paths


KIND = "household_state_bench.initial_placement_probe_plan"
STAGE = "INITIAL_PLACEMENT_PREREQUISITE"
CASE_ID = "9502"
SNAP_POLICY = {"calls_per_object_max": 1, "max_collision_depth_m": 0.01,
               "dbv": None, "ignore_obj_ids": None,
               "support_ids": "fresh live IDs from the one declared exact receptacle",
               "stop_at_first_false": True, "alternative_pose_or_surface_search": False}
SOURCE_PATHS = (
    "benchmark/definitions/private_tasks.json", "benchmark/definitions/public_tasks.json",
    "benchmark/definitions/protocol_lock.json", "assets/manifest.json", "assets/upstream_files.json",
    "benchmark/native_authoring/asset_geometry.json", "src/household_state_bench/suite.py",
    "src/household_state_bench/compiler.py", "src/household_state_bench/native_authoring.py",
    "src/household_state_bench/native_runtime_adapter.py",
    "src/household_state_bench/native_placement_probe.py", "scripts/native_scene_survey.py",
    "src/household_state_bench/placement_authoring.py",
    "scripts/launch_native_survey.py", "scripts/native_placement_probe.py",
    "scripts/launch_native_placement_probe.py",
)
EVIDENCE_KEYS = {"native_geometry", "completed_receipt", "owned_exit", "raw_manifest", "frozen_survey_plan"}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def relative(value):
    need(isinstance(value, str) and value and ":" not in value and "\\" not in value,
         "Expected a portable relative source/evidence path")
    path = PurePosixPath(value)
    need(not path.is_absolute() and not any(p in ("", ".", "..") for p in value.split("/")),
         "Source/evidence path escapes its selected root")
    return value


def read_link(link, root):
    need(isinstance(link, dict) and set(link) == {"path", "sha256"}, "Malformed evidence file link")
    path = (Path(root) / relative(link["path"])).resolve()
    need(path.is_relative_to(Path(root).resolve()) and path.is_file(), "Missing evidence or escaping evidence path")
    need(digest(path) == link["sha256"], "Evidence/source bytes changed: " + link["path"])
    return json.loads(path.read_text(encoding="utf-8"))


def validate_survey_links(links, evidence_root, blueprint_sha256):
    need(isinstance(links, dict) and set(links) == EVIDENCE_KEYS, "Link exact raw survey/manifest/exit/completion/plan files")
    records = {name: read_link(link, evidence_root) for name, link in links.items()}
    geometry, completed, exited = (records[n] for n in ("native_geometry", "completed_receipt", "owned_exit"))
    need(geometry.get("status") == completed.get("status") == "SCENE_ASSET_GEOMETRY_SURVEY_COMPLETE",
         "A completed actual scene/asset survey is required")
    need(geometry.get("target_blueprint_sha256") == completed.get("target_blueprint_sha256") == blueprint_sha256,
         "Actual survey does not link this exact revised blueprint")
    need(completed.get("owned_process_exited") is True and exited.get("proc_exists") is False
         and exited.get("pid") == geometry.get("pid") and exited.get("signals_sent") == 0,
         "Actual matching owned-process exit evidence is required")
    need(geometry.get("cleanup", {}).get("owned_environment_closed") is True,
         "Prior survey did not close its owned environment")
    need(completed.get("raw_manifest_sha256") == links["raw_manifest"]["sha256"], "Raw survey manifest link differs")
    rows = records["raw_manifest"]["files"]
    geometry_row = next((r for r in rows if r["path"] == "native_geometry.json"), None)
    need(geometry_row is not None and geometry_row["sha256"] == links["native_geometry"]["sha256"],
         "Actual native geometry is not the byte-linked committed raw record")
    need(geometry.get("plan_sha256") == links["frozen_survey_plan"]["sha256"]
         == completed.get("plan_sha256"), "Prior native plan hash differs")
    need(geometry.get("seed") == records["frozen_survey_plan"]["execution"]["seed"], "Prior survey seed link differs")
    need(len(geometry.get("assets", [])) == 12 and len({a["logical_object_id"] for a in geometry["assets"]}) == 12,
         "All twelve exact asset observations are required")
    return records


def validate_poses(placements, requested, geometry):
    expected = {r["id"]: r for r in requested}
    need(isinstance(placements, list) and len(placements) == 12
         and len({p["object_id"] for p in placements}) == 12, "Declare exactly one pose for each of twelve objects")
    recs = {p["id"]: {r["unique_name"] for f in p["furniture"] for r in f["receptacles"]}
            for p in geometry["locations"]}
    for pose in placements:
        need(set(pose) == {"object_id", "support_id", "receptacle_name", "position", "rotation_xyzw"},
             "Unexpected placement/search/role field")
        need(pose["object_id"] in expected and pose["support_id"] == expected[pose["object_id"]]["initial_support"],
             "Do not change the task's declared logical initial support")
        need(pose["receptacle_name"] in recs.get(pose["support_id"], set()), "Receptacle was not observed on the declared source support")
        for key, count in (("position", 3), ("rotation_xyzw", 4)):
            need(isinstance(pose[key], list) and len(pose[key]) == count
                 and all(type(v) in (int, float) and math.isfinite(v) for v in pose[key]), "Finite declared pose required")
        need(abs(sum(v*v for v in pose["rotation_xyzw"]) - 1) < 1e-6, "Declared root quaternion must be normalized")


def create_placement_plan(repo_root, candidate_path, evidence_root=None):
    root = Path(repo_root).resolve()
    candidate_path = Path(candidate_path).resolve()
    need(candidate_path.is_relative_to(root), "Placement candidate must belong to this benchmark checkout")
    candidate_relative = candidate_path.relative_to(root).as_posix()
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    need(candidate.get("kind") == "household_state_bench.initial_placement_candidate", "Unexpected initial placement candidate")
    base = create_survey_plan(root, CASE_ID)
    need(candidate.get("case_id") == CASE_ID and candidate.get("target_blueprint_sha256") == base["target_blueprint_sha256"]
         and candidate.get("native_ready") is False and candidate.get("seed") is None,
         "Candidate must remain the exact unexecuted dinner initial-placement proposal")
    need(candidate.get("authoring_source_sha256") == digest(root / "src/household_state_bench/placement_authoring.py"),
         "Candidate generator source differs from its preserved authoring record")
    links = candidate["survey_evidence"]
    prior = validate_survey_links(links, evidence_root or root, base["target_blueprint_sha256"])
    placements = candidate["placements"]
    validate_poses(placements, base["requested_objects"], prior["native_geometry"])
    return {
        "schema_version": 1, "kind": KIND, "stage": STAGE, "status": "DRAFT_UNFROZEN",
        "target_case_id": CASE_ID, "target_suite_id": base["target_suite_id"], "native_ready": False,
        "target_blueprint_sha256": base["target_blueprint_sha256"],
        "target_public_sha256": base["target_public_sha256"],
        "candidate": {"path": candidate_relative, "sha256": digest(candidate_path)},
        "survey_evidence": deepcopy(links),
        "source_locks": [{"path": p, "sha256": digest(root / p)} for p in dict.fromkeys(
            [r["path"] for r in base["source_locks"]] + list(SOURCE_PATHS))],
        "requested_objects": deepcopy(base["requested_objects"]),
        "placements": deepcopy(placements), "snap_policy": deepcopy(SNAP_POLICY),
        "limits": {"environment_initializations": 1, "object_instantiations": 12,
            "poses_per_object": 1, "snap_calls_per_object_max": 1, "environment_steps": 0,
            "motor_commands": 0, "model_generations": 0, "optimizer_steps": 0,
            "StateWorld_or_StateEngine": 0, "automatic_retries": 0, "replacement_seeds": 0},
        "scope": "All12 source-template instances at declared initial poses; single downward support-snap check each; not complete task reset, reach, PACK, reference or current15-goal scoring",
        "execution": None,
    }


def validate_execution(execution, root):
    required = {"seed", "source_episode_id", "survey_episode_id", "physical_gpu_index", "physical_gpu_uuid",
                "runtime", "source_dataset_sha256", "seed_inventory_receipt", "snap_api"}
    need(isinstance(execution, dict) and set(execution) == required, "Explicit one-attempt placement execution fields required")
    need(type(execution["seed"]) is int and 0 <= execution["seed"] < 2**31, "Explicit unused integer seed required")
    need(type(execution["physical_gpu_index"]) is int and execution["physical_gpu_index"] == 0, "Only physical GPU0 is authorized")
    need(isinstance(execution["physical_gpu_uuid"], str) and execution["physical_gpu_uuid"].startswith("GPU-"), "Actual GPU0 UUID required")
    need(isinstance(execution["source_episode_id"], str) and execution["source_episode_id"], "Source scene scaffold ID required")
    need(isinstance(execution["survey_episode_id"], str) and re.fullmatch(r"survey_[A-Za-z0-9_]+", execution["survey_episode_id"])
         and execution["survey_episode_id"] != execution["source_episode_id"], "New empty-survey scaffold episode ID required")
    need(isinstance(execution["source_dataset_sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", execution["source_dataset_sha256"]), "Pin source dataset bytes")
    runtime = validate_runtime_paths(execution["runtime"])
    need(all(runtime[k].startswith("/") for k in runtime if k != "object_template_dirs")
         and all(p.startswith("/") for p in runtime.get("object_template_dirs", [])), "Native runtime paths must be absolute Linux paths")
    receipt = execution["seed_inventory_receipt"]
    need(isinstance(receipt, dict) and set(receipt) == {"path", "sha256"}, "Unused-seed receipt must be hash-linked")
    snap = execution["snap_api"]
    need(isinstance(snap, dict) and set(snap) == {"module_path", "module_sha256", "function_text_sha256", "signature", "proof"}, "Exact installed snap source/API proof is required")
    need(isinstance(snap["module_path"], str) and snap["module_path"].startswith("/") and isinstance(snap["signature"], str) and snap["signature"], "Installed source path/signature required")
    for value in (snap["module_sha256"], snap["function_text_sha256"], receipt.get("sha256")):
        need(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "Exact SHA256 required")
    proof = read_link(snap["proof"], root)
    need(proof.get("module") == snap["module_path"] and proof.get("module_sha256") == snap["module_sha256"]
         and proof.get("function_sha256") == snap["function_text_sha256"]
         and proof.get("signature") == snap["signature"]
         and proof.get("status") == "SOURCE_ONLY_API_BINDING_NO_SIM",
         "Installed snap API identity must match the actual preserved source-only proof")


def validate_placement_plan(plan, repo_root, evidence_root=None):
    need(isinstance(plan, dict) and plan.get("kind") == KIND, "Unexpected placement stage kind")
    candidate = plan["candidate"]
    expected = create_placement_plan(repo_root, Path(repo_root) / relative(candidate["path"]), evidence_root)
    base = deepcopy(plan)
    execution = base.get("execution")
    if execution is not None:
        base["execution"] = None
        base["status"] = "DRAFT_UNFROZEN"
    need(base == expected, "Placement pose/source/protocol/single-attempt limits changed")
    if execution is not None:
        need(plan.get("status") == "FROZEN_SINGLE_ATTEMPT", "Placement execution must be frozen separately")
        validate_execution(execution, repo_root)
    return {"status": "INITIAL_PLACEMENT_PLAN_VALID", "frozen": execution is not None,
            "stage": STAGE, "native_ready": False, "planned_objects": 12,
            "native_or_model_started": False}


def freeze_placement_plan(draft, repo_root, execution, evidence_root=None):
    need(draft.get("status") == "DRAFT_UNFROZEN" and draft.get("execution") is None, "Cannot refreeze or retry a placement attempt")
    validate_placement_plan(draft, repo_root, evidence_root)
    validate_execution(execution, repo_root)
    result = deepcopy(draft)
    result["status"] = "FROZEN_SINGLE_ATTEMPT"
    result["execution"] = deepcopy(execution)
    validate_placement_plan(result, repo_root, evidence_root)
    return result
