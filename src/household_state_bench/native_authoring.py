"""Source-only geometry-survey plans; this module never imports a simulator.

The first milestone is an EMPTY-movable house/asset survey, not the revised
12-object task. Real object handles and world poses remain unassigned. A later
single-attempt placement plan must cite that native survey and declare every
pose before another native launch; no success-seeking placement loop is provided.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath

from .suite import file_sha256, inspect_case, read_json, write_json


PLAN_KIND = "household_state_bench.native_geometry_survey_plan"
STAGE = "SCENE_ASSET_GEOMETRY_SURVEY"
CASE_ID = "9502"
RUNTIME_KEYS = {
    "partnr_root", "scenes_dir", "humanoid_urdf", "humanoid_motion", "dataset",
    "metadata_root", "upstream_handoff_root", "native_python", "output",
    "object_template_dirs",
}
LIMITS = {
    "environment_initializations": 1,
    "motor_commands": 0,
    "environment_steps": 0,
    "snap_down_calls": 0,
    "model_generations": 0,
    "optimizer_steps": 0,
    "automatic_retries": 0,
    "replacement_seeds": 0,
    "placement_search": 0,
}
LOCK_FILES = (
    "benchmark/definitions/source_manifest.json",
    "benchmark/definitions/designs.json",
    "benchmark/definitions/asset_catalog.json",
    "benchmark/definitions/private_tasks.json",
    "benchmark/definitions/public_tasks.json",
    "benchmark/definitions/protocol_lock.json",
    "assets/manifest.json", "assets/bindings.json", "assets/upstream_files.json",
    "vendor/household_state/SOURCE_MANIFEST.json",
    "src/household_state_bench/compiler.py",
    "src/household_state_bench/reference_contract.py",
    "src/household_state_bench/__init__.py",
    "src/household_state_bench/suite.py",
    "src/household_state_bench/native_authoring.py",
    "src/household_state_bench/geometry_inspection.py",
    "benchmark/native_authoring/asset_geometry.json",
)
REQUIRED_EXECUTION_SOURCES = {
    "src/household_state_bench/native_runtime_adapter.py",
    "scripts/native_scene_survey.py",
    "scripts/launch_native_survey.py",
}


def canonical_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _relative(path):
    _need(isinstance(path, str) and path and "\\" not in path and ":" not in path,
        "Expected a portable relative asset path")
    pure = PurePosixPath(path)
    _need(not pure.is_absolute() and ".." not in pure.parts, "Asset path escapes selected root")
    return path


def _template_record(binding, local_rows, upstream_rows):
    path = _relative(binding["template_config"])
    origin = binding["origin"]
    rows = local_rows if origin == "included_acquired_asset" else upstream_rows
    # Upstream inventory canonicalizes symlinks; requested_by preserves each
    # original configuration path and its exact unchanged payload identity.
    match = next((r for r in rows if r["path"] == path or any(
        q.get("logical_path") == path for q in r.get("requested_by", []))), None)
    _need(match is not None, "Template is missing an explicit source receipt: " + path)
    return {
        "namespace": "repository" if origin == "included_acquired_asset" else "upstream_handoff",
        "template_config": path,
        "template_sha256": match["sha256"],
        "canonical_payload_path": match["path"],
    }


def create_survey_plan(repo_root: str | Path, case_id: str = CASE_ID) -> dict:
    """Declare a CPU draft. No seed reservation, pose assignment or native I/O."""
    _need(case_id == CASE_ID, "This first geometry milestone is explicitly limited to dinner case 9502")
    root = Path(repo_root)
    task = inspect_case(case_id, root / "benchmark/definitions", private=True)
    public = inspect_case(case_id, root / "benchmark/definitions")
    bindings = read_json(root / "assets/bindings.json")
    local = read_json(root / "assets/manifest.json")["files"]
    upstream = read_json(root / "assets/upstream_files.json")["files"]
    containers = {r["id"]: r for r in task["containers"]}
    objects = []
    for obj in task["objects"]:
        if obj["is_container"]:
            # The two original real bins are not ordinary catalog replacements.
            definition = containers[obj["id"]]["asset_definition"]
            binding = {"origin": "external_supplied_handoff", "template_config":
                "data/hri-household-state/assets/" + definition["template_config"]}
        else:
            binding = bindings[obj["asset_binding_id"]]
        objects.append({
            "id": obj["id"], "asset_binding_id": obj["asset_binding_id"],
            "is_container": obj["is_container"], "initial_support": obj["initial_support"],
            "initial_room": obj["initial_room"], "native_object_handle": None,
            "world_position": None, "world_rotation_xyzw": None,
            "template": _template_record(binding, local, upstream),
        })
    return {
        "schema_version": 1, "kind": PLAN_KIND, "stage": STAGE,
        "status": "DRAFT_UNFROZEN", "target_case_id": case_id,
        "target_suite_id": task["suite_id"], "native_ready": False,
        "target_blueprint_sha256": canonical_sha256(task),
        "target_public_sha256": canonical_sha256(public),
        "source_locks": [{"path": p, "sha256": file_sha256(root / p)} for p in LOCK_FILES],
        "requested_objects": objects,
        "requested_locations": [{"id": p["id"], "source_furniture_handles": p["handles"],
            "room": p["room"]} for p in task["destinations"]],
        "protocol": {
            "planned_physical_objects": 12, "planned_open_bins": 2,
            "planned_current_final_predicates": 15, "planned_private_human_priorities": 4,
            "action_grammar": public["action_grammar"], "actor_free": True,
            "mandatory_precedence_edges": [], "full_task_validation_performed": False,
        },
        "survey": {
            "dataset_mode": "NEW_EMPTY_MOVABLE_SCENE_SURVEY",
            "source_movable_objects_retained": False,
            "source_goals_retained": False,
            "new_task_objects_placed": 0,
            "state_world_or_state_engine_constructed": False,
            "requested_observations": ["scene identity", "native receptacle/support IDs and transforms",
                "furniture native bounding boxes", "navmesh availability",
                "exact template native COM/collision/visual bounds"],
            "new_task_or_reference_success_claimed": False,
            "pose_authoring": "PENDING; explicit single pose per object after recorded native geometry",
        },
        "limits": deepcopy(LIMITS),
        "execution": None,
        "after_survey": [
            "Preserve both successful and failed raw survey observations with owned-exit evidence",
            "Review exact native receptacles, support space, asset COM and collision bounds",
            "Declare every new object world pose in a distinct source-only placement plan before launch",
            "Validate one declared placement per object; no automatic alternative surface/height/seed search",
            "Only later test all12 released support/nonoverlap, reach/grasp/release, actualinside and bin carry",
            "A survey does not make the new tasks native-ready and does not publish a performance score",
        ],
    }


def validate_survey_plan(plan: dict, repo_root: str | Path) -> dict:
    """Validate exact draft semantics, optional explicit one-attempt execution."""
    _need(isinstance(plan, dict), "Survey plan must be a JSON object")
    expected = create_survey_plan(repo_root, plan.get("target_case_id"))
    base = deepcopy(plan)
    execution = base.get("execution")
    if execution is not None:
        base["execution"] = None
        base["status"] = "DRAFT_UNFROZEN"
    _need(base == expected, "Survey source/protocol/requested geometry/limits changed from this reviewed draft")
    if execution is not None:
        required = {"seed", "source_episode_id", "survey_episode_id", "physical_gpu_index",
            "physical_gpu_uuid", "runtime", "execution_source_locks", "seed_inventory_receipt"}
        required.add("source_dataset_sha256")
        _need(set(execution) == required and plan["status"] == "FROZEN_SINGLE_ATTEMPT", "Malformed execution freeze")
        _validate_execution(execution)
        for row in execution["execution_source_locks"]:
            _relative(row["path"])
            _need(file_sha256(Path(repo_root) / row["path"]) == row["sha256"], "Execution adapter source changed")
    return {"status": "PLAN_VALID", "stage": STAGE,
        "frozen": execution is not None, "target_case_id": CASE_ID,
        "requested_objects": 12, "new_task_objects_placed": 0,
        "native_ready": False, "simulator_started_by_validation": False}


def _validate_execution(execution):
    _need(type(execution["seed"]) is int and 0 <= execution["seed"] < 2**31, "Explicit unused integer seed required")
    _need(execution["physical_gpu_index"] == 0 and type(execution["physical_gpu_index"]) is int,
        "Only physical GPU0 is authorized")
    _need(isinstance(execution["physical_gpu_uuid"], str) and execution["physical_gpu_uuid"].startswith("GPU-"),
        "Actual physical GPU UUID required at freeze")
    source, survey = execution["source_episode_id"], execution["survey_episode_id"]
    _need(isinstance(source, str) and source and isinstance(survey, str) and survey and source != survey,
        "Survey must have a distinct episode identity")
    _need(re.fullmatch(r"survey_[A-Za-z0-9_]+", survey) is not None,
        "A survey requires a distinct survey_* identity, not a benchmark task episode")
    _need(isinstance(execution["source_dataset_sha256"], str)
        and re.fullmatch(r"[0-9a-f]{64}", execution["source_dataset_sha256"]) is not None,
        "Pin exact source dataset bytes before any native environment is initialized")
    runtime = execution["runtime"]
    _need(isinstance(runtime, dict) and set(runtime) == RUNTIME_KEYS, "Explicit isolated native runtime paths required")
    for key in RUNTIME_KEYS - {"object_template_dirs"}:
        _need(isinstance(runtime[key], str) and runtime[key].startswith("/"), "Native runtime paths must be absolute Linux paths: " + key)
    _need(isinstance(runtime["object_template_dirs"], list) and all(isinstance(p, str) and p.startswith("/")
        for p in runtime["object_template_dirs"]), "Object template roots must be explicit absolute paths")
    _need(runtime["output"] not in {runtime["partnr_root"], runtime["upstream_handoff_root"]}, "Output cannot replace an input root")
    receipt = execution["seed_inventory_receipt"]
    _need(isinstance(receipt, dict) and set(receipt) == {"path", "sha256"}
        and isinstance(receipt["path"], str) and receipt["path"] and isinstance(receipt["sha256"], str)
        and re.fullmatch(r"[0-9a-f]{64}", receipt["sha256"]) is not None,
        "ROOT must link a reviewed unused-seed inventory receipt")
    _need(isinstance(execution["execution_source_locks"], list)
        and len(execution["execution_source_locks"]) >= len(REQUIRED_EXECUTION_SOURCES),
        "Actual native adapter, worker and launcher source locks required")
    paths = [r["path"] for r in execution["execution_source_locks"]]
    _need(len(paths) == len(set(paths)) and REQUIRED_EXECUTION_SOURCES <= set(paths),
        "Pin the actual native adapter, scene-survey worker and launcher once each")


def freeze_survey_plan(draft: dict, repo_root: str | Path, *, seed: int,
        source_episode_id: str, survey_episode_id: str, physical_gpu_uuid: str,
        source_dataset_sha256: str, runtime: dict, execution_source_paths: list[str],
        seed_inventory_receipt: dict) -> dict:
    """Source-only ROOT freeze; caller must separately check live PID/GPU/admission.

    No path is launched or created. Native worker must reject an existing output,
    validate the linked inventory receipt and own the one attempt before Env init.
    """
    _need(draft.get("status") == "DRAFT_UNFROZEN" and draft.get("execution") is None,
        "Cannot refreeze/retry an execution plan")
    validate_survey_plan(draft, repo_root)
    frozen = deepcopy(draft)
    frozen["status"] = "FROZEN_SINGLE_ATTEMPT"
    frozen["execution"] = {
        "seed": seed, "source_episode_id": source_episode_id, "survey_episode_id": survey_episode_id,
        "physical_gpu_index": 0, "physical_gpu_uuid": physical_gpu_uuid,
        "source_dataset_sha256": source_dataset_sha256,
        "runtime": deepcopy(runtime), "seed_inventory_receipt": deepcopy(seed_inventory_receipt),
        "execution_source_locks": [{"path": _relative(p), "sha256": file_sha256(Path(repo_root) / p)}
            for p in execution_source_paths],
    }
    validate_survey_plan(frozen, repo_root)
    return frozen


def declare_placement_plan(survey_receipt: dict, draft: dict, repo_root: str | Path,
        poses: list[dict]) -> dict:
    """Check an explicit future single placement per object; never sample/search.

    A receipt is evidence linkage, not a declaration that physical fit is valid.
    No native handles are assigned and no benchmark readiness is promoted here.
    """
    validate_survey_plan(draft, repo_root)
    _need(survey_receipt.get("status") == "SCENE_ASSET_GEOMETRY_SURVEY_COMPLETE"
        and survey_receipt.get("owned_process_exited") is True,
        "A completed native geometry survey and owned-exit proof are required before poses")
    _need(survey_receipt.get("target_blueprint_sha256") == draft["target_blueprint_sha256"],
        "Survey does not link the exact target blueprint")
    _need(isinstance(survey_receipt.get("raw_manifest_sha256"), str)
        and re.fullmatch(r"[0-9a-f]{64}", survey_receipt["raw_manifest_sha256"]) is not None,
        "Native raw survey manifest hash required")
    expected = {o["id"]: o for o in draft["requested_objects"]}
    _need(isinstance(poses, list) and len(poses) == 12 and len({p["object_id"] for p in poses}) == 12,
        "Declare one and only one world pose per each of twelve objects")
    for pose in poses:
        _need(set(pose) == {"object_id", "support_id", "receptacle_name", "position", "rotation_xyzw"}, "Unexpected pose/search fields")
        _need(pose["object_id"] in expected and pose["support_id"] == expected[pose["object_id"]]["initial_support"],
            "Do not change a declared logical initial support")
        _need(isinstance(pose["receptacle_name"], str) and pose["receptacle_name"], "Native surveyed receptacle name required")
        for key, count in (("position", 3), ("rotation_xyzw", 4)):
            _need(isinstance(pose[key], list) and len(pose[key]) == count
                and all(type(v) in (int, float) and math.isfinite(v) for v in pose[key]), "Finite explicit world pose required")
        _need(abs(sum(v*v for v in pose["rotation_xyzw"])-1) < 1e-6, "Rotation quaternion must be normalized")
    return {"schema_version": 1, "kind": "household_state_bench.native_single_placement_draft",
        "status": "DRAFT_REQUIRES_INDEPENDENT_REVIEW_AND_SEPARATE_FREEZE", "native_ready": False,
        "target_blueprint_sha256": draft["target_blueprint_sha256"],
        "survey_receipt_sha256": canonical_sha256(survey_receipt), "placements": deepcopy(poses),
        "receipt_verification_scope": "LINK_ONLY_ROOT_MUST_VERIFY_RAW_ARCHIVE_AND_OWNED_EXIT",
        "per_object_declared_attempts": 1, "automatic_retry_or_pose_search": False,
        "native_support_reach_inside_validated": False, "seed": None}


def write_draft_plan(repo_root: str | Path, output: str | Path, case_id: str = CASE_ID) -> dict:
    plan = create_survey_plan(repo_root, case_id)
    validate_survey_plan(plan, repo_root)
    write_json(Path(output), plan)
    return {"status": "SURVEY_PLAN_DRAFT_WRITTEN", "path": str(Path(output).resolve()),
        "sha256": file_sha256(Path(output)), "native_ready": False, "seed_reserved": False,
        "native_or_model_started": False}
