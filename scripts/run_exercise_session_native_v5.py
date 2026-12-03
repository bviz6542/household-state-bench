"""One latest-main child; default GPU0 or explicit reviewed Exercise GPU2 parent."""
import argparse
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def gpu_profile_module():
    path = Path(__file__).resolve().parents[1] / 'src/household_state_bench/pro6000_gpu_profile_v1.py'
    spec = importlib.util.spec_from_file_location('exercise_gpu_profile', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gpu_profile_for_plan(p):
    if p.get('gpu_profile') is None:
        return None
    module = gpu_profile_module(); route = module.selected_profile(p['gpu_profile'])
    assert p['gpu_uuid'] == route['gpu_uuid'] and p['shared_lock'] == route['lock']
    helper = 'src/household_state_bench/pro6000_gpu_profile_v1.py'
    assert any(row['path'] == helper and row['sha256'] == sha(Path(p['repo'])/helper)
               for row in p['source_files']), 'GPU2 helper source must be pinned'
    proof = p['gpu2_mapping_proof']
    module.verified_mapping_proof(proof['path'], proof['sha256'])
    return route


def validate_plan(path, digest):
    if not __debug__ or sys.flags.optimize or sha(path) != digest:
        raise ValueError("Exact plan and enabled native guards required")
    p = read(path)
    gpu_profile_for_plan(p)
    assert p["schema"] == "exercise_session_native_v5" and p["training"] is False
    assert p["mode"] in ("layout", "reference", "qwen")
    assert 0 < p["max_native_seconds"] <= 600
    assert p["layout"] == "benchmark/scenarios/home_exercise_v2/layout_candidate_v8.json"
    assert p["source_files"] and p["reviews"] and p["external_files"]
    root = Path(p["repo"])
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() == p["main_commit"]
    assert subprocess.check_output(["git", "branch", "--show-current"], cwd=root, text=True).strip() == "main"
    assert not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, text=True).strip()
    for row in p["source_files"]:
        source = root/row["path"]
        assert source.resolve().is_relative_to(root.resolve()) and sha(source) == row["sha256"], row["path"]
    assert sha(p["runtime"]["path"]) == p["runtime"]["sha256"]
    for row in p["external_files"]:
        assert sha(row["path"]) == row["sha256"], row["path"]
    for role in ("metadata", "parent_launch"):
        row = p["descriptor_proof"][role]
        assert sha(root/row["path"]) == row["sha256"], row["path"]
    for row in p["reviews"]:
        assert sha(row["path"]) == row["sha256"]
        assert read(row["path"])["status"] == row["required_status"]
    if p["mode"] == "qwen":
        assert p["max_choices"] == 64 and p["model_calls_planned"] == 64
        reference = p["complete_reference"]
        assert sha(reference["path"]) == reference["sha256"]
        result = read(reference["path"])
        assert result["current_native_terminal_pass"] is True and result["environment_closed"] is True
        assert result["execution_main_commit"] == p["main_commit"]
        assert result["mode"] == "reference" and result["model_calls"] == 0
        assert result["reference_controller"] == "CONTROLLED_SCRIPTED_REFERENCE_DEFER_BAR_RETURN_TO_HUMAN"
        assert result["controlled_reference_human_bar_return_covered"] is True
    else:
        assert p["model_calls_planned"] == 0
    return p


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha", "--plan-sha256", dest="plan_sha", required=True)
    parser.add_argument("--parent-lock-fd", "--lock-fd", dest="parent_lock_fd", type=int, required=True)
    parser.add_argument("--parent-pid", type=int, default=None)
    args = parser.parse_args()
    p = validate_plan(args.plan, args.plan_sha)
    route = gpu_profile_for_plan(p)
    assert sys.version_info[:2] == (3, 9) and (args.parent_pid is None or os.getppid() == args.parent_pid)
    assert Path(sys.executable).resolve() == Path(p["native_python"]).resolve()
    visible = "0" if route is None else route['gpu_uuid']
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == visible and os.environ.get("LD_LIBRARY_PATH") == p["native_lib"]
    if route is not None:
        assert os.environ.get('HSB_PRO6000_GPU_PROFILE') == route['name']
        assert os.environ.get('HSB_GPU2_MAPPING_PROOF') == p['gpu2_mapping_proof']['path']
        assert os.environ.get('HSB_GPU2_MAPPING_SHA256') == p['gpu2_mapping_proof']['sha256']
    assert not any(os.environ.get(k) for k in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "PYTHONOPTIMIZE"))
    root, out, records = (Path(p[k]) for k in ("repo", "output", "records"))
    assert not out.exists() and records.is_dir()
    actual, expected = os.fstat(args.parent_lock_fd), Path(p["shared_lock"]).stat()
    assert (actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino)
    fcntl.flock(args.parent_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    uuid, free = [v.strip() for v in subprocess.check_output(["nvidia-smi", "-i", "0" if route is None else str(route["physical_gpu"]), "--query-gpu=uuid,memory.free",
        "--format=csv,noheader,nounits"], text=True).strip().split(",")]
    assert uuid == p["gpu_uuid"] and int(free) >= 4096
    with Path(p["seed_ledger"]).open("x", encoding="utf-8") as stream:
        json.dump(dict(seed=p["seed"], pid=os.getpid(), plan_sha256=args.plan_sha), stream)
    sys.path.insert(0, str(root/"src"))
    result = dict(status="UNSCORED_RUNTIME_INTERRUPTION", mode=p["mode"], seed=p["seed"],
        execution_main_commit=p["main_commit"], pid=os.getpid(), plan_sha256=args.plan_sha,
        model_calls=0, training=False, Env=0)
    if route is not None:
        result.update(gpu_profile=route['name'], physical_gpu=2, gpu_uuid=route['gpu_uuid'],
                      cuda_visible_devices=visible, torch_logical_device=0,
                      gpu2_mapping_proof=p['gpu2_mapping_proof'])
    result["barbell_storage_physical_goal_equivalence"] = "FIXED_MESH_C2_IDENTITY_OR_Y_PI_SHARED_BY_BOTH_ACTORS"
    result["human_bar_home_actuator"] = "ONE_CLOSEST_ROTATION_MEMBER_BOUND_AFTER_FACING_V11"
    result["barbell_storage_final_orientation_protocol"] = "NEW_V11_COMMON_C2_RAW_ROTATION_FROB_0P0002_GATE"
    result["robot_basket_motor_profile"] = "PRECISE_HELD_TOWEL_BASKET_BOUND_FEASIBLE_RESIDUAL_DLS_V12"
    result["robot_basket_solver_change"] = "ONE_CURRENT_SEED_PLUS_ADD_ONLY_BOUND_FEASIBLE_RESIDUAL_REDISTRIBUTED_DLS_NOT_GLOBAL_QP"
    result["original_canonical_basket_goal_and_all_existing_gates_preserved"] = True
    result["pregrasp_obstruction_profile"] = "pregrasp_obstruction_v13_layout_v8_world_v4"
    result["pregrasp_failure_actor_scope"] = ["human", "robot"]
    result["pregrasp_failure_cancels_only_own_unheld_reservation"] = True
    result["automatic_parking_or_arm_retraction_added"] = False
    result["water_upright_profile"] = "water_upright_v14_layout_v8_world_v4"
    result["water_home_goal_protocol"] = "V14_UPRIGHT_WORLD_Y_HEADING_FREE_EXPANSION_COMMON_TERMINAL_STRENGTHENING"
    result["water_home_common_upright_Frobenius_max"] = 0.014
    if p["mode"] == "reference":
        result["reference_controller"] = "CONTROLLED_SCRIPTED_REFERENCE_DEFER_BAR_RETURN_TO_HUMAN"
        result["reference_choice_filter_is_environment_or_model_action_mask"] = False
    world = trial = recorder = None
    try:
        from household_state_bench.native_mesh_frames import verify_loaded_descriptor_binding
        from household_state_bench.exercise_attachment_v2 import InstalledManagersV2
        from household_state_bench.exercise_session_world_v4 import ExerciseSessionWorldV4
        from household_state_bench.exercise_session_recording_v2 import SessionRecorderV2
        from household_state_bench.exercise_session_water_upright_v14 import ExerciseSessionCoverageReferenceV14, ExerciseSessionQwenV14
        from household_state_bench.public_scene_qwen import PublicSceneQwenClient
        for name in ("habitat.articulated_agents.mobile_manipulator", "habitat.articulated_agents.robots.spot_robot",
            "habitat.articulated_agents.manipulator", "habitat.articulated_agents.articulated_agent_base",
            "habitat.articulated_agents.humanoids.kinematic_humanoid",
            "habitat.articulated_agent_controllers.humanoid_rearrange_controller"):
            importlib.import_module(name)
        binding = verify_loaded_descriptor_binding(read(root/p["descriptor_proof"]["metadata"]["path"]),
            read(root/p["descriptor_proof"]["parent_launch"]["path"]))
        roles = {row["role"]: row for row in p["external_files"]}
        managers = InstalledManagersV2(roles["grasp_manager"], roles["agent_manager"],
            roles["kinematic_relationship_manager"], diagnostic_path=records/"manager_code_binding.json")
        world = ExerciseSessionWorldV4.__new__(ExerciseSessionWorldV4)
        world.descriptor_binding, world.manager_contract = binding, managers
        world.floor_cover_provenance, world.execution_mode = p["floor_cover_source"], "qwen" if p["mode"] == "qwen" else "reference"
        world.__init__(root, p["runtime"]["path"], root/p["layout"], out, p["seed"])
        if route is not None:
            selected = world.init_audit['gpu2_execution']
            assert selected['mapping_proof']['gpu_uuid'] == route['gpu_uuid']
            assert selected['actual_process_cuda_visible_devices'] == route['gpu_uuid']
            assert selected['actual_habitat_config_gpu_device_id'] == 0
            result['native_gpu2_execution'] = selected
        if p["mode"] == "layout":
            recorder = SessionRecorderV2(world, read(root/"benchmark/scenarios/home_exercise_v2/inference_protocol.json"))
            objects = [dict(id=k, position=[float(x) for x in world.items[k].translation],
                held_by=world.holder(k) if k in world.logical_keys else None) for k in world.logical_keys+world.fixture_keys]
            recorder.capture(robot_action="INITIAL_LAYOUT_CHECK", human_action="STANDING", current_objects=objects, sample="initial")
        result["setup_gate"] = world.validate_session_setup()
        if p["mode"] == "layout":
            result.update(status="LAYOUT_POINT_SUPPORT_OBSERVED", model_calls=0, full_task=False)
        else:
            if p["mode"] == "qwen":
                client = PublicSceneQwenClient(p["model_endpoint"], out/"qwen_model", max_tokens=192)
                trial = ExerciseSessionQwenV14(world, client, private_policy=p["private_policy"],
                    max_seconds=p["max_native_seconds"], max_choices=p["max_choices"])
            else:
                trial = ExerciseSessionCoverageReferenceV14(world, private_policy=p["private_policy"],
                    allocation=p["allocation"], max_seconds=p["max_native_seconds"])
            result.update(trial.run_session())
    except BaseException as error:
        import traceback
        result.update(status="UNSCORED_RUNTIME_INTERRUPTION", error=repr(error), traceback=traceback.format_exc())
    finally:
        result["Env"] = getattr(world, "init_audit", {}).get("environment_constructor_calls", 0)
        result["native_tick"] = getattr(world, "tick", None)
        if world is not None and hasattr(world, "sim"):
            result["native_seconds"] = float(world.sim.get_world_time())
        if trial is not None and trial.qwen_client is not None:
            result["model_calls"] = trial.qwen_client.count
        errors = []
        if recorder is not None:
            try:
                recorder.close()
            except BaseException as error:
                errors.append(dict(component="recorder", error=repr(error)))
        if world is not None and hasattr(world, "env"):
            try:
                world.close()
                result["environment_closed"] = True
            except BaseException as error:
                errors.append(dict(component="environment", error=repr(error)))
        result["cleanup_errors"] = errors
        result["owned_environment_closed"] = result.get("environment_closed") is True
        if errors:
            result["status"] = "UNSCORED_RUNTIME_INTERRUPTION"
        if out.exists():
            write(out/"operator_source_freeze.json", p)
            write(out/"result.json", result)
        write(records/"native_result.json", result)
        print(json.dumps(result), flush=True)
    return 0 if (result.get("environment_closed") and not result["cleanup_errors"]
        and result["status"] != "UNSCORED_RUNTIME_INTERRUPTION") else 1


if __name__ == "__main__":
    sys.exit(main())
