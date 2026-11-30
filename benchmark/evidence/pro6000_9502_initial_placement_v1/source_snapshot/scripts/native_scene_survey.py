#!/usr/bin/env python3
"""One frozen native scene/asset survey; no task rollout, model or placement search.

Run only through the reviewed manual launcher with the isolated native Python.
All native imports are below the immutable-plan, input-hash and exclusive-output
gates. Each requested template is instantiated once at its default origin, read,
and removed before the next. This does not place any of the 12 task objects.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback


REPOSITORY = Path(__file__).resolve().parents[1]
# Native3.9 loads this checked-out source directly; never install the >=3.10 CPU
# package or inject system/runtime_overrides through PYTHONPATH into native.
sys.path.insert(0, str(REPOSITORY / "src"))
from household_state_bench.native_authoring import validate_survey_plan
from household_state_bench.native_runtime_adapter import (
    build_scene_survey_dataset, digest, initialize_native_scene,
    resolve_asset_reference, validate_runtime_paths, write_survey_dataset,
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(raw)


def update(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def native_value(value):
    """JSON projection of exposed native values; unavailable fields stay explicit."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if hasattr(value, "tolist"):
        return native_value(value.tolist())
    low, high = getattr(value, "min", None), getattr(value, "max", None)
    # Range3D has vector-valued min/max properties; Vector3 has reduction
    # methods with the same names and must instead serialize its xyz iterable.
    if low is not None and high is not None and not callable(low) and not callable(high):
        return {"min": native_value(low), "max": native_value(high)}
    try:
        return [native_value(v) for v in value]
    except TypeError:
        return {"unconverted_native_type": type(value).__name__, "repr": repr(value)}


def exposed_fields(value, names):
    result = {}
    for name in names:
        try:
            result[name] = native_value(getattr(value, name))
        except (AttributeError, RuntimeError) as error:
            result[name] = {"available": False, "reason": str(error)}
    return result


def inspect_locations(environment, requested, records=None):
    from habitat.sims.habitat_simulator.sim_utilities import get_obj_from_handle
    sim = environment.sim
    receptacles = sim.receptacles
    receptacles = list(receptacles.values()) if isinstance(receptacles, dict) else list(receptacles)
    rows = records if records is not None else []
    for place in requested:
        furniture = []
        rows.append({"id": place["id"], "room": place["room"], "furniture": furniture,
                     "released_task_object_support_tested": False})
        for handle in place["source_furniture_handles"]:
            obj = get_obj_from_handle(sim, handle)
            if obj is None:
                furniture.append({"handle": handle, "exists": False})
                continue
            matches = [r for r in receptacles if r.parent_object_handle == handle]
            rec_rows = []
            for rec in matches:
                rec_rows.append({
                    "unique_name": str(rec.unique_name),
                    "parent_object_handle": rec.parent_object_handle,
                    "parent_link": rec.parent_link,
                    "support_object_ids": [int(x) for x in rec.get_support_object_ids(sim)],
                    "global_transform": native_value(rec.get_global_transform(sim)),
                    "local_bounds": exposed_fields(rec, ["bounds"]),
                })
            furniture.append({"handle": handle, "exists": True,
                "native_object_id": int(obj.object_id),
                "exposed_native_fields": exposed_fields(obj, ["transformation", "translation", "aabb", "collision_shape_aabb"]),
                "receptacles": rec_rows})
    return rows


def inspect_template(sim, requested, runtime):
    template = requested["template"]
    reference = {"root_namespace": template["namespace"],
                 "path": template["canonical_payload_path"],
                 "sha256": template["template_sha256"]}
    config_path = resolve_asset_reference(reference, REPOSITORY, runtime["upstream_handoff_root"])
    source_config = read(config_path)
    template_manager = sim.get_object_template_manager()
    rigid_manager = sim.get_rigid_object_manager()
    before_handles = sorted(rigid_manager.get_object_handles())
    obj = None
    row = {"logical_object_id": requested["id"], "asset_binding_id": requested["asset_binding_id"],
           "status": "RUNNING",
           "template_source": reference, "source_config": source_config,
           "source_config_sha256_before": digest(config_path),
           "instantiation_attempts": 0, "scope": "DEFAULT_ORIGIN_INSTANCE_BOUNDING_BOX_ONLY",
           "task_initial_or_final_position_tested": False, "actual_grasp_or_release_tested": False,
           "placement_or_inside_tested": False}
    try:
        ids = template_manager.load_configs(str(config_path), True)
        if len(ids) != 1:
            raise ValueError("Expected one exact native template, not a directory search: " + str(config_path))
        attributes = template_manager.get_template_by_id(ids[0])
        row["instantiation_attempts"] = 1
        obj = rigid_manager.add_object_by_template_id(ids[0])
        if obj is None:
            raise ValueError("Exact template could not create a native instance: " + requested["id"])
        row["temporary_native_id"] = int(obj.object_id)
        row["temporary_native_handle"] = obj.handle
        row["attributes_exposed"] = exposed_fields(attributes, ["handle", "scale", "com", "com_is_set",
            "render_asset_handle", "collision_asset_handle", "orient_up", "orient_front", "margin"])
        row["object_exposed"] = exposed_fields(obj, ["transformation", "translation", "aabb", "collision_shape_aabb"])
        row["visual_node_cumulative_bb"] = native_value(obj.root_scene_node.cumulative_bb)
        row["native_aabb_semantics"] = "ManagedRigidObject.aabb as exposed by the installed API; a missing separate collision_shape_aabb is recorded unavailable, not inferred"
        row["status"] = "ORIGIN_TEMPLATE_INSPECTION_COMPLETE"
    except Exception as error:
        row["status"] = "ORIGIN_TEMPLATE_INSPECTION_ERROR"
        row["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
    finally:
        try:
            if obj is not None:
                rigid_manager.remove_object_by_id(obj.object_id)
            row["temporary_object_removed"] = sorted(rigid_manager.get_object_handles()) == before_handles
            row["source_config_sha256_after"] = digest(config_path)
            if row["source_config_sha256_before"] != row["source_config_sha256_after"]:
                raise ValueError("Template source file changed during read-only inspection")
            if not row["temporary_object_removed"]:
                raise ValueError("Temporary instance cleanup did not restore the rigid-object handle set")
        except Exception as error:
            row["status"] = "ORIGIN_TEMPLATE_INSPECTION_ERROR"
            row["cleanup_error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
    return row


def verify_asset_inputs(plan, runtime):
    """Hash included and selected upstream source bytes before native imports."""
    receipts = []
    local = read(REPOSITORY / "assets/manifest.json")
    for row in local["files"]:
        reference = {"root_namespace": "repository", "path": row["path"], "sha256": row["sha256"]}
        path = resolve_asset_reference(reference, REPOSITORY, runtime["upstream_handoff_root"])
        if path.stat().st_size != row["size_bytes"]:
            raise ValueError("Included asset size changed: " + row["path"])
        receipts.append({**reference, "bytes": path.stat().st_size})
    selected_bindings = {row["asset_binding_id"] for row in plan["requested_objects"]}
    upstream = read(REPOSITORY / "assets/upstream_files.json")
    for row in upstream["files"]:
        if not any(r["binding"] in selected_bindings for r in row["requested_by"]):
            continue
        reference = {"root_namespace": "upstream_handoff", "path": row["path"], "sha256": row["sha256"]}
        path = resolve_asset_reference(reference, REPOSITORY, runtime["upstream_handoff_root"])
        if path.stat().st_size != row["size_bytes"]:
            raise ValueError("Selected upstream asset size changed: " + row["path"])
        receipts.append({**reference, "bytes": path.stat().st_size})
    # Each requested config must resolve individually, including two ordinary
    # instances sharing the plate/spoon template and both real open bins.
    for row in plan["requested_objects"]:
        template = row["template"]
        resolve_asset_reference({"root_namespace": template["namespace"],
            "path": template["canonical_payload_path"], "sha256": template["template_sha256"]},
            REPOSITORY, runtime["upstream_handoff_root"])
    geometry = read(REPOSITORY / "benchmark/native_authoring/asset_geometry.json")
    for requested in plan["requested_objects"]:
        asset = geometry["assets"][requested["asset_binding_id"]]
        for kind in ("template_config", "render_asset", "collision_asset"):
            reference = asset[kind]
            path = resolve_asset_reference(reference, REPOSITORY, runtime["upstream_handoff_root"])
            if path.stat().st_size != reference["size_bytes"]:
                raise ValueError("Reviewed geometry-input size changed: " + reference["path"])
            receipts.append({**reference, "requested_object": requested["id"], "input_kind": kind})
    return receipts


def preflight(plan_path, plan_sha256, paths_path, output):
    plan_path, paths_path = Path(plan_path), Path(paths_path)
    if digest(plan_path) != plan_sha256:
        raise ValueError("Frozen plan bytes differ from the explicit launch digest")
    plan = read(plan_path)
    validate_survey_plan(plan, REPOSITORY)
    if plan.get("status") != "FROZEN_SINGLE_ATTEMPT" or plan.get("execution") is None:
        raise ValueError("A CPU draft cannot start a native environment")
    execution = plan["execution"]
    runtime = validate_runtime_paths(read(paths_path), require_exists=True)
    if runtime != execution["runtime"]:
        raise ValueError("Runtime binding file differs from the frozen plan")
    output = Path(output).resolve()
    if output != Path(runtime["output"]).resolve() or not output.is_relative_to(REPOSITORY):
        raise ValueError("New output must match the frozen path inside this benchmark checkout")
    if output.exists():
        raise ValueError("The one-attempt output already exists; no retry or overwrite is allowed")
    if digest(runtime["dataset"]) != execution["source_dataset_sha256"]:
        raise ValueError("Source dataset bytes changed before the new empty-survey construction")
    # Reuse the launcher's reviewed pure declaration/evidence check even when
    # somebody invokes this worker directly. Importing the module does not run
    # its main() or start another process.
    from launch_native_survey import check_seed_inventory
    check_seed_inventory(execution, REPOSITORY)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"0", execution["physical_gpu_uuid"]}:
        raise ValueError("Visible GPU differs from the single physical GPU0 binding")
    receipts = verify_asset_inputs(plan, runtime)
    return plan, runtime, output, receipts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        plan, runtime, output, receipts = preflight(args.plan, args.plan_sha256, args.paths, args.out)
    except Exception as error:
        print("PRE_NATIVE_GATE_FAILED: " + str(error), file=sys.stderr, flush=True)
        return 2
    output.mkdir(parents=True, exist_ok=False)
    write(output / "frozen_plan.json", plan)
    write(output / "runtime_paths.json", runtime)
    write(output / "input_asset_receipts.json", {"files": receipts,
        "scope": "Included repository files plus selected target-case upstream asset receipts; not complete scene dependencies"})
    execution = plan["execution"]
    report = {"schema_version": 1, "status": "RUNNING", "pid": os.getpid(),
        "python": sys.executable, "plan_sha256": args.plan_sha256,
        "target_blueprint_sha256": plan["target_blueprint_sha256"],
        "target_case_id": plan["target_case_id"], "seed": execution["seed"],
        "survey_episode_id": execution["survey_episode_id"],
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "initialization": {}, "locations": [], "assets": [], "cleanup": {},
        "controlled_calls": {"environment_steps": 0, "motor_commands": 0, "snap_down": 0,
                             "state_world_or_state_engine": 0, "model_generations": 0, "optimizer_steps": 0},
        "controlled_call_scope": "Survey-worker explicit calls; EnvironmentInterface.reset and native constructor internals are not asserted to have zero internal initialization operations",
        "new_task_objects_placed": 0, "new_task_native_ready": False,
        "benchmark_success_claimed": False, "owned_process_exited": False}
    environment = None
    return_code = 0
    try:
        update(output / "progress.json", {"stage": "writing_empty_scene_survey_dataset", "pid": os.getpid()})
        with gzip.open(runtime["dataset"], "rt", encoding="utf-8") as stream:
            source_dataset = json.load(stream)
        dataset = build_scene_survey_dataset(source_dataset, execution["source_episode_id"], execution["survey_episode_id"])
        dataset_path = output / "scene_survey.json.gz"
        report["survey_dataset"] = write_survey_dataset(dataset_path, dataset)
        update(output / "progress.json", {"stage": "initializing_one_native_scene", "pid": os.getpid()})
        environment, _, _ = initialize_native_scene(runtime, dataset_path, execution["survey_episode_id"],
            execution["seed"], output, create_executor=False, initialization_audit=report["initialization"])
        sim = environment.sim
        report["native_kinematic_mode"] = bool(sim._kinematic_mode)
        report["world_time_before_survey"] = float(sim.get_world_time())
        report["navmesh"] = {"is_loaded": bool(sim.pathfinder.is_loaded),
                             "scope": "Loaded native pathfinder only; no oracle approach/reach test"}
        inspect_locations(environment, plan["requested_locations"], report["locations"])
        for requested in plan["requested_objects"]:
            update(output / "progress.json", {"stage": "inspecting_one_template", "pid": os.getpid(),
                                                "object_id": requested["id"], "recorded_templates": len(report["assets"])})
            row = inspect_template(sim, requested, runtime)
            report["assets"].append(row)
            write(output / ("asset_" + requested["id"] + ".json"), row)
            if row["status"] != "ORIGIN_TEMPLATE_INSPECTION_COMPLETE":
                raise ValueError("One-attempt native asset inspection failed; raw partial row retained: " + requested["id"])
        report["world_time_after_survey"] = float(sim.get_world_time())
        if report["world_time_after_survey"] != report["world_time_before_survey"]:
            raise ValueError("Survey changed native time without an allowed environment step")
        missing = [p["id"] for p in report["locations"] if not all(f["exists"] for f in p["furniture"])]
        if missing:
            raise ValueError("Declared source furniture was not found: " + ",".join(missing))
        report["status"] = "SCENE_ASSET_GEOMETRY_SURVEY_COMPLETE"
    except Exception as error:
        return_code = 1
        report["status"] = "SCENE_ASSET_GEOMETRY_SURVEY_ERROR"
        report["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        print(report["error"]["traceback"], file=sys.stderr, flush=True)
    finally:
        if environment is not None:
            try:
                environment.env.close()
                report["cleanup"]["owned_environment_closed"] = True
            except Exception as error:
                return_code = 1
                report["status"] = "SCENE_ASSET_GEOMETRY_SURVEY_ERROR"
                report["cleanup"]["close_error"] = repr(error)
        else:
            report["cleanup"]["environment_returned_to_worker"] = False
            report["cleanup"]["scope"] = "See initialization audit for constructor failure and adapter cleanup; process-exit proof is external"
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write(output / "native_geometry.json", report)
        update(output / "progress.json", {"stage": "terminal", "status": report["status"], "pid": os.getpid(),
                                            "recorded_templates": len(report["assets"]), "owned_process_exited": False})
        payloads = [p for p in output.rglob("*") if p.is_file()]
        write(output / "raw_manifest.json", {"schema_version": 1, "files": [
            {"path": p.relative_to(output).as_posix(), "bytes": p.stat().st_size, "sha256": digest(p)}
            for p in sorted(payloads)], "status": report["status"], "owned_exit_proof": "External launcher/ROOT must record actual PID absence after this worker exits"})
    print(json.dumps({"status": report["status"], "recorded_templates": len(report["assets"]),
                      "new_task_native_ready": False, "owned_process_exited": False}), flush=True)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
