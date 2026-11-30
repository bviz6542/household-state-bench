#!/usr/bin/env python3
"""Single-attempt initial-placement prerequisite; not a task/reset/reference run."""
from __future__ import annotations

from datetime import datetime, timezone
import argparse
import gzip
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import traceback


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from household_state_bench.native_placement_probe import read_link, validate_placement_plan, validate_survey_links
from household_state_bench.native_runtime_adapter import (
    build_scene_survey_dataset, digest, initialize_native_scene, resolve_asset_reference,
    validate_runtime_paths, write_survey_dataset,
)
import native_scene_survey as source_io
from launch_native_survey import check_seed_inventory


def json_native(value):
    if isinstance(value, dict):
        return {str(k): json_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_native(v) for v in value]
    if hasattr(value, "object_id_a") and hasattr(value, "object_id_b"):
        return source_io.exposed_fields(value, ["object_id_a", "object_id_b", "link_id_a", "link_id_b",
            "contact_distance", "position_on_a_in_ws", "position_on_b_in_ws", "contact_normal_on_b_in_ws"])
    if hasattr(value, "object_id") and hasattr(value, "ray_distance"):
        return source_io.exposed_fields(value, ["object_id", "ray_distance", "point", "normal"])
    if hasattr(value, "hits"):
        return {"hits": [json_native(h) for h in value.hits]}
    return source_io.native_value(value)


def snap_once_with_trace(function, sim, obj, support_ids):
    """Observe one exact original function call; no replacement or extra queries."""
    if sys.gettrace() is not None:
        raise ValueError("An existing trace hook prevents the reviewed passive snap trace")
    events = {"calls": 0, "line_numbers": [], "returns": [], "trace_projection_errors": []}
    code = function.__code__
    def trace(frame, event, argument):
        if frame.f_code is not code:
            return None
        try:
            if event == "call":
                events["calls"] += 1
            elif event == "line":
                events["line_numbers"].append(frame.f_lineno)
            elif event == "return":
                values = {k: v for k, v in frame.f_locals.items() if k not in {"sim", "obj", "aom", "dbv", "ao_a", "ao_b"}}
                if "cps" in values:
                    values["cps"] = [cp for cp in values["cps"] if obj.object_id in (cp.object_id_a, cp.object_id_b)]
                events["returns"].append({"line": frame.f_lineno, "value": json_native(argument), "locals": json_native(values)})
            elif event == "exception":
                events["exception"] = {"type": argument[0].__name__, "message": str(argument[1])}
        except Exception as error:
            # Observation failure must not alter the original snap function.
            events["trace_projection_errors"].append(repr(error))
        return trace
    sys.settrace(trace)
    try:
        result = function(sim, obj, support_obj_ids=list(support_ids), ignore_obj_ids=None,
                          dbv=None, max_collision_depth=0.01)
    except Exception as error:
        result = None
        events["function_error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
    finally:
        sys.settrace(None)
        events["trace_restored"] = sys.gettrace() is None
    return result, events


def state_of(obj, sim):
    native = source_io.exposed_fields(obj, ["transformation", "translation", "aabb", "collision_shape_aabb"])
    native["rotation_xyzw"] = [float(obj.rotation.vector[i]) for i in range(3)] + [float(obj.rotation.scalar)]
    return {"native_id": int(obj.object_id), "handle": obj.handle,
        "held_by": [uid for uid in (0, 1) if sim.agents_mgr[uid].grasp_mgr.snap_idx == obj.object_id],
        "native": native, "matrix_storage": "Magnum iterable columns"}


def numeric_box(box):
    if not isinstance(box, dict) or set(box) != {"min", "max"}:
        raise ValueError("Numeric measured native bounding volume required")
    values = box["min"] + box["max"]
    if len(values) != 6 or not all(type(v) in (int, float) and math.isfinite(v) for v in values):
        raise ValueError("Nonfinite or unavailable native bounds")
    return values


def verify_origin_bounds(obj, prior):
    actual = source_io.exposed_fields(obj, ["aabb", "collision_shape_aabb"])
    errors = {}
    for field in ("aabb", "collision_shape_aabb"):
        previous_values = numeric_box(prior["object_exposed"][field])
        current_values = numeric_box(actual[field])
        errors[field] = max(abs(a-b) for a, b in zip(previous_values, current_values))
    if max(errors.values()) > 1e-6:
        raise ValueError("Actual native origin frame differs from the measured candidate evidence")
    return {"actual": actual, "max_abs_errors_m": errors, "tolerance_m": 1e-6}


def nearest_support_rays(sim, obj, support_ids):
    """The original StateWorld's fixed nine short downward samples, read-only."""
    import magnum as mn
    import habitat_sim
    from habitat.sims.habitat_simulator.sim_utilities import get_bb_corners
    points = [obj.transformation.transform_point(p) for p in get_bb_corners(obj.aabb)]
    low = [min(float(p[i]) for p in points) for i in range(3)]
    high = [max(float(p[i]) for p in points) for i in range(3)]
    center = [(a+b)/2 for a, b in zip(low, high)]
    samples = [(center[0], center[2])]
    samples += [(x, z) for x in (low[0]+.003, high[0]-.003) for z in (low[2]+.003, high[2]-.003)]
    samples += [(center[0], low[2]+.003), (center[0], high[2]-.003),
                (low[0]+.003, center[2]), (high[0]-.003, center[2])]
    ignore = {obj.object_id}
    for uid in (0, 1):
        body = sim.agents_mgr[uid].articulated_agent.sim_obj
        ignore.update([body.object_id, *body.link_object_ids.keys()])
    rows = []
    for x, z in samples:
        ray = habitat_sim.geo.Ray(mn.Vector3(float(x), float(low[1]+.025), float(z)), mn.Vector3(0, -1, 0))
        hits = sim.cast_ray(ray, max_distance=.085).hits
        nearest = next((hit for hit in hits if hit.object_id not in ignore), None)
        rows.append({"origin": [float(x), float(low[1]+.025), float(z)], "max_distance_m": .085,
                     "nearest_unignored_hit": json_native(nearest),
                     "matches_declared_support": nearest is not None and int(nearest.object_id) in support_ids})
    return {"samples": rows, "ray_calls": 9, "declared_support_seen": any(r["matches_declared_support"] for r in rows),
            "scope": "Nearest short-ray evidence for this already snapped object; no placement correction or complete task-goal scoring"}


def post_contacts(sim, objects):
    # Exactly one extra, authorized read-only scan after all attempted snaps.
    sim.perform_discrete_collision_detection()
    contacts = list(sim.get_physics_contact_points())
    ids = {int(obj.object_id): key for key, obj in objects.items()}
    selected = [cp for cp in contacts if cp.object_id_a in ids or cp.object_id_b in ids]
    penetrating = [cp for cp in selected if cp.object_id_a in ids and cp.object_id_b in ids
                   and cp.object_id_a != cp.object_id_b and cp.contact_distance < -1e-6]
    return {"explicit_post_collision_detection_calls": 1, "contacts_involving_new_instances": json_native(selected),
            "native_task_pair_penetrations": json_native(penetrating),
            "no_native_task_pair_penetration_detected": not penetrating,
            "scope": "Installed native contact distances with unchanged source collision settings; not a claim of exact visual-mesh separation or force dynamics"}


def preflight(args):
    if digest(args.plan) != args.plan_sha256:
        raise ValueError("Initial-placement plan bytes differ")
    plan = source_io.read(args.plan)
    validate_placement_plan(plan, REPO)
    if plan.get("status") != "FROZEN_SINGLE_ATTEMPT":
        raise ValueError("An unfrozen placement draft cannot initialize a simulator")
    execution = plan["execution"]
    runtime = validate_runtime_paths(source_io.read(args.paths), require_exists=True)
    if runtime != execution["runtime"]:
        raise ValueError("Placement runtime paths differ from the frozen plan")
    output = Path(args.out).resolve()
    if output != Path(runtime["output"]).resolve() or not output.is_relative_to(REPO) or output.exists():
        raise ValueError("Placement output must be new and match the declared in-repository path")
    check_seed_inventory(execution, REPO)
    if digest(runtime["dataset"]) != execution["source_dataset_sha256"]:
        raise ValueError("Source scene-scaffold dataset changed")
    if digest(execution["snap_api"]["module_path"]) != execution["snap_api"]["module_sha256"]:
        raise ValueError("Installed original snap module changed before Env initialization")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"0", execution["physical_gpu_uuid"]}:
        raise ValueError("Exactly the frozen physical GPU0 must be visible")
    if sys.gettrace() is not None:
        raise ValueError("Existing trace hook prevents the one-shot passive snap observer")
    receipts = source_io.verify_asset_inputs(plan, runtime)
    prior = validate_survey_links(plan["survey_evidence"], REPO, plan["target_blueprint_sha256"])
    return plan, runtime, output, receipts, prior


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        plan, runtime, output, receipts, prior = preflight(args)
    except Exception as error:
        print("PRE_NATIVE_GATE_FAILED: " + str(error), file=sys.stderr, flush=True)
        return 2
    output.mkdir(parents=True, exist_ok=False)
    source_io.write(output / "frozen_plan.json", plan)
    source_io.write(output / "runtime_paths.json", runtime)
    source_io.write(output / "input_asset_receipts.json", {"files": receipts})
    execution = plan["execution"]
    report = {"schema_version": 1, "stage": plan["stage"], "status": "RUNNING", "pid": os.getpid(),
        "plan_sha256": args.plan_sha256, "target_blueprint_sha256": plan["target_blueprint_sha256"],
        "seed": execution["seed"], "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "initialization": {}, "instances": [], "snap_attempts": [], "cleanup": {},
        "native_ready": False, "full_task_or_reference_success": False, "owned_process_exited": False,
        "controlled_calls": {"environment_steps": 0, "motor_commands": 0, "model_generations": 0,
            "optimizer_steps": 0, "StateWorld_or_StateEngine": 0, "object_instantiations": 0,
            "snap_down_calls": 0, "snap_call_attempts": 0,
            "post_collision_detection_calls": 0, "post_support_ray_calls": 0}}
    environment, objects = None, {}
    result_code = 0
    try:
        with gzip.open(runtime["dataset"], "rt", encoding="utf-8") as stream:
            source_dataset = json.load(stream)
        dataset = build_scene_survey_dataset(source_dataset, execution["source_episode_id"], execution["survey_episode_id"])
        dataset_path = output / "empty_scene_scaffold.json.gz"
        report["scene_scaffold"] = write_survey_dataset(dataset_path, dataset)
        # Native imports are now behind every immutable-plan/input/output gate.
        import magnum as mn
        import habitat_sim
        from habitat.sims.habitat_simulator import sim_utilities as su
        snap = execution["snap_api"]
        if (Path(su.__file__).resolve() != Path(snap["module_path"]).resolve()
                or hashlib.sha256(inspect.getsource(su.snap_down).encode("utf-8")).hexdigest() != snap["function_text_sha256"]
                or str(inspect.signature(su.snap_down)) != snap["signature"]):
            raise ValueError("Actual loaded snap source/signature differs from its frozen native proof")
        report["actual_snap_api_matched"] = True
        environment, _, _ = initialize_native_scene(runtime, dataset_path, execution["survey_episode_id"], execution["seed"],
            output, create_executor=False, initialization_audit=report["initialization"])
        sim = environment.sim
        report["world_time_before"] = float(sim.get_world_time())
        report["native_kinematic_mode"] = bool(sim._kinematic_mode)
        if not report["native_kinematic_mode"]:
            raise ValueError("The declared native kinematic mode was not loaded")
        recs = sim.receptacles
        recs = list(recs.values()) if isinstance(recs, dict) else list(recs)
        by_rec = {rec.unique_name: rec for rec in recs}
        candidate = read_link(plan["candidate"], REPO)
        report["live_receptacle_bindings"] = []
        for selected in candidate["selected_receptacles"]:
            if selected["receptacle_name"] not in by_rec:
                raise ValueError("Declared receptacle is absent; no substitute is allowed")
            rec = by_rec[selected["receptacle_name"]]
            matrix = rec.get_global_transform(sim)
            actual = [[float(matrix[column][row]) for column in range(4)] for row in range(4)]
            error = max(abs(actual[i][j]-selected["global_transform_row_major"][i][j]) for i in range(4) for j in range(4))
            if rec.parent_object_handle != selected["furniture_handle"] or error > 1e-5:
                raise ValueError("Live source furniture/receptacle transform differs from measured pose evidence")
            report["live_receptacle_bindings"].append({"receptacle_name": rec.unique_name,
                "fresh_support_ids": [int(v) for v in rec.get_support_object_ids(sim)],
                "global_transform_row_major": actual, "max_transform_error": error})
        requested = {r["id"]: r for r in plan["requested_objects"]}
        previous_assets = {r["logical_object_id"]: r for r in prior["native_geometry"]["assets"]}
        rigid = sim.get_rigid_object_manager()
        templates = sim.get_object_template_manager()
        # All twelve exist at their one declared pose before the first snap.
        for pose in plan["placements"]:
            key = pose["object_id"]
            record = {"object_id": key, "declared_pose": pose, "instantiation_attempts": 0, "snap_attempted": False}
            report["instances"].append(record)
            binding = requested[key]["template"]
            config = resolve_asset_reference({"root_namespace": binding["namespace"], "path": binding["canonical_payload_path"],
                "sha256": binding["template_sha256"]}, REPO, runtime["upstream_handoff_root"])
            ids = templates.load_configs(str(config), True)
            if len(ids) != 1:
                raise ValueError("Expected one exact source template per declared instance")
            record["source_config_sha256_before"] = digest(config)
            record["source_config_path"] = str(config)
            record["instantiation_attempts"] = 1
            report["controlled_calls"]["object_instantiations"] += 1
            obj = rigid.add_object_by_template_id(ids[0])
            if obj is None:
                raise ValueError("Native creation returned no instance: " + key)
            objects[key] = obj
            record["origin_bounds_match"] = verify_origin_bounds(obj, previous_assets[key])
            obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
            x, y, z, w = pose["rotation_xyzw"]
            obj.rotation = mn.Quaternion(mn.Vector3(x, y, z), w)
            obj.translation = mn.Vector3(*pose["position"])
            record["assigned"] = state_of(obj, sim)
            if max(abs(float(obj.translation[i])-pose["position"][i]) for i in range(3)) > 1e-5:
                raise ValueError("Native assignment ignored the one declared object root pose")
            actual_q = record["assigned"]["native"]["rotation_xyzw"]
            wanted_q = pose["rotation_xyzw"]
            if min(max(abs(a-b) for a, b in zip(actual_q, wanted_q)), max(abs(a+b) for a, b in zip(actual_q, wanted_q))) > 1e-5:
                raise ValueError("Native rotation differs from the one declared root quaternion")
        unsupported = None
        for index, pose in enumerate(plan["placements"]):
            key = pose["object_id"]
            obj, record = objects[key], report["instances"][index]
            source_io.update(output / "progress.json", {"stage": "single_declared_snap", "object_id": key,
                "snap_calls": report["controlled_calls"]["snap_down_calls"], "pid": os.getpid()})
            if pose["receptacle_name"] not in by_rec:
                raise ValueError("The one declared surveyed receptacle is missing; no replacement is allowed")
            rec = by_rec[pose["receptacle_name"]]
            support_ids = [int(v) for v in rec.get_support_object_ids(sim)]
            attempt = {"object_id": key, "native_id": int(obj.object_id), "receptacle_name": rec.unique_name,
                "fresh_support_ids": support_ids, "before": state_of(obj, sim), "max_collision_depth_m": .01,
                "dbv": None, "ignore_obj_ids": None}
            report["snap_attempts"].append(attempt)
            record["snap_attempted"] = True
            report["controlled_calls"]["snap_call_attempts"] += 1
            success, trace = snap_once_with_trace(su.snap_down, sim, obj, support_ids)
            report["controlled_calls"]["snap_down_calls"] += trace["calls"]
            attempt.update(snap_return=success, passive_original_function_trace=trace, after=state_of(obj, sim))
            attempt["nearest_support"] = nearest_support_rays(sim, obj, support_ids)
            report["controlled_calls"]["post_support_ray_calls"] += 9
            source_io.write(output / ("snap_" + key + ".json"), attempt)
            if "function_error" in trace or type(success) is not bool:
                raise ValueError("Original native snap raised or did not return a real boolean; raw trace retained")
            if trace["calls"] != 1 or len(trace["returns"]) != 1 or trace["trace_projection_errors"] or not trace["trace_restored"]:
                raise ValueError("Original snap call/return trace could not be preserved exactly")
            if not success or not attempt["nearest_support"]["declared_support_seen"] or attempt["after"]["held_by"]:
                unsupported = key
                break
        report["post_contacts"] = post_contacts(sim, objects)
        report["controlled_calls"]["post_collision_detection_calls"] = 1
        report["final_instances"] = {key: state_of(obj, sim) for key, obj in objects.items()}
        report["final_hands"] = [{"uid": uid, "is_grasped": bool(sim.agents_mgr[uid].grasp_mgr.is_grasped),
            "snap_idx": sim.agents_mgr[uid].grasp_mgr.snap_idx} for uid in (0, 1)]
        report["both_hands_empty"] = all(not h["is_grasped"] and h["snap_idx"] is None for h in report["final_hands"])
        report["world_time_after"] = float(sim.get_world_time())
        if report["world_time_after"] != report["world_time_before"]:
            raise ValueError("Native time advanced during the zero-step placement prerequisite")
        for record in report["instances"]:
            record["source_config_sha256_after"] = digest(record["source_config_path"])
            if record["source_config_sha256_after"] != record["source_config_sha256_before"]:
                raise ValueError("Source configuration changed during the prerequisite")
        report["stopped_at_first_unsupported_object"] = unsupported
        report["status"] = ("INITIAL_PLACEMENT_PREREQUISITE_PASS" if unsupported is None
            and report["post_contacts"]["no_native_task_pair_penetration_detected"] and report["both_hands_empty"]
            else "UNSUPPORTED_INITIAL_PLACEMENT")
    except Exception as error:
        result_code = 1
        report["status"] = "INFRASTRUCTURE_OR_IMPLEMENTATION_ERROR"
        report["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        print(report["error"]["traceback"], file=sys.stderr, flush=True)
    finally:
        if environment is not None:
            try:
                # Preserve every created object, including unsnapped/failed ones,
                # until closing the owned environment. No individual removals.
                if "final_instances" not in report:
                    report["final_instances"] = {key: state_of(obj, environment.sim) for key, obj in objects.items()}
            except Exception as error:
                report["cleanup"]["final_snapshot_error"] = repr(error)
            try:
                environment.env.close()
                report["cleanup"]["owned_environment_closed"] = True
            except Exception as error:
                result_code = 1
                report["cleanup"]["close_error"] = repr(error)
                report["status"] = "INFRASTRUCTURE_OR_IMPLEMENTATION_ERROR"
        else:
            report["cleanup"]["scope"] = "Environment did not return to worker; see initializer audit and external process exit"
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        source_io.write(output / "native_placement.json", report)
        source_io.update(output / "progress.json", {"stage": "terminal", "status": report["status"], "pid": os.getpid(),
            "snap_calls": report["controlled_calls"]["snap_down_calls"], "owned_process_exited": False})
        source_io.write(output / "raw_manifest.json", {"schema_version": 1, "status": report["status"], "files": [
            {"path": p.relative_to(output).as_posix(), "bytes": p.stat().st_size, "sha256": digest(p)}
            for p in sorted(output.rglob("*")) if p.is_file()], "owned_exit_proof": "External actual PID absence must be recorded after this process exits"})
    print(json.dumps({"status": report["status"], "snap_calls": report["controlled_calls"]["snap_down_calls"],
                      "native_ready": False, "full_task_or_reference_success": False}), flush=True)
    return result_code


if __name__ == "__main__":
    raise SystemExit(main())
