"""One manual new-layout or scripted session run; never a model or retry loop."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        allow_nan=False)+"\n", encoding="utf-8")


def validate_plan(plan, digest):
    if not __debug__ or sys.flags.optimize != 0:
        raise RuntimeError("Optimized Python disables native execution guards")
    if sha(plan) != digest:
        raise ValueError("Exact predeclared plan required")
    p = read(plan)
    assert p["schema"] == "exercise_session_native_v3"
    assert p["mode"] in ("layout", "reference")
    assert p["training"] is False and p["model_calls_planned"] == 0
    assert p["allocation"] in ("shared", "human_dumbbell", "human_all_transport")
    assert 0 < p["max_native_seconds"] <= 600
    root = Path(p["repo"])
    for row in p["source_files"]:
        path = root/row["path"]
        assert path.resolve().is_relative_to(root.resolve())
        assert sha(path) == row["sha256"], row["path"]
    assert sha(p["runtime"]["path"]) == p["runtime"]["sha256"]
    for review in p["reviews"]:
        assert sha(review["path"]) == review["sha256"], review["path"]
        assert read(review["path"])["status"] == review["required_status"]
    return p


def capture_layout(world, recorder, name):
    objects = [dict(id=key, position=[float(x) for x in world.items[key].translation],
        held_by=world.holder(key) if key in world.logical_keys else None)
        for key in world.logical_keys+world.fixture_keys]
    return recorder.capture(robot_action="INITIAL_LAYOUT_CHECK", human_action="STANDING",
        current_objects=objects, sample=name)


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha", required=True)
    parser.add_argument("--lock-fd", type=int, required=True)
    args = parser.parse_args()
    p = validate_plan(args.plan, args.plan_sha)
    assert sys.version_info[:2] == (3, 9) and __debug__
    assert Path(sys.executable).resolve() == Path(p["native_python"]).resolve()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    assert os.environ.get("LD_LIBRARY_PATH") == p["native_lib"]
    assert not any(os.environ.get(k) for k in
        ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "PYTHONOPTIMIZE"))
    root, out, group = (Path(p[k]) for k in ("repo", "output", "records"))
    assert not out.exists() and not group.exists()
    if args.lock_fd < 0 or Path("/proc/self/fd/"+str(args.lock_fd)).resolve() != Path(p["shared_lock"]).resolve():
        raise RuntimeError("Wrong inherited task-group lease descriptor")
    lease = os.fdopen(args.lock_fd, "a+")
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = read(p["owner"]) if Path(p["owner"]).exists() else {}
    for key in ("pid", "parent_pid", "server_pid", "native_pid"):
        pid = previous.get(key)
        assert not pid or not Path("/proc", str(int(pid))).exists()
    uuid, free = [x.strip() for x in subprocess.check_output(["nvidia-smi", "-i", "0",
        "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"], text=True).strip().split(",")]
    assert uuid == p["gpu_uuid"] and int(free) >= 4096
    group.mkdir(parents=True, exist_ok=False)
    with Path(p["seed_ledger"]).open("x", encoding="utf-8") as stream:
        json.dump(dict(seed=p["seed"], pid=os.getpid(), plan_sha256=args.plan_sha), stream)
    write(p["owner"], dict(status="EXERCISE_SESSION_V2_"+p["mode"].upper(),
        pid=os.getpid(), physical_gpu=0, gpu_lock_held=True, output=str(out)))
    sys.path.insert(0, str(root/"src"))
    result = dict(status="NATIVE_OR_IMPLEMENTATION_ERROR", mode=p["mode"], seed=p["seed"],
        pid=os.getpid(), plan_sha256=args.plan_sha, model_calls=0, training=False,
        Env=0, full_task=p["mode"] == "reference", global_native_ready=False)
    world = trial = recorder = None
    try:
        from household_state_bench.native_mesh_frames import verify_loaded_descriptor_binding
        from household_state_bench.exercise_attachment_v2 import InstalledManagersV2
        from household_state_bench.exercise_session_world_v2 import ExerciseSessionWorldV2
        from household_state_bench.exercise_session_recording_v2 import SessionRecorderV2
        for name in ("habitat.articulated_agents.mobile_manipulator", "habitat.articulated_agents.robots.spot_robot",
            "habitat.articulated_agents.manipulator", "habitat.articulated_agents.articulated_agent_base",
            "habitat.articulated_agents.humanoids.kinematic_humanoid",
            "habitat.articulated_agent_controllers.humanoid_rearrange_controller"):
            importlib.import_module(name)
        binding = verify_loaded_descriptor_binding(read(root/p["descriptor_proof"]["metadata"]["path"]),
            read(root/p["descriptor_proof"]["parent_launch"]["path"]))
        roles = {x["role"]: x for x in p["external_files"]}
        managers = InstalledManagersV2(roles["grasp_manager"], roles["agent_manager"],
            roles["kinematic_relationship_manager"], diagnostic_path=group/"manager_code_binding.json")
        world = ExerciseSessionWorldV2.__new__(ExerciseSessionWorldV2)
        world.descriptor_binding, world.manager_contract = binding, managers
        world.floor_cover_provenance, world.execution_mode = p["floor_cover_source"], "reference"
        world.__init__(root, p["runtime"]["path"], root/p["layout"], out, p["seed"])
        if p["mode"] == "layout":
            protocol = read(root/"benchmark/scenarios/home_exercise_v2/inference_protocol.json")
            recorder = SessionRecorderV2(world, protocol)
            capture_layout(world, recorder, "initial_layout")
        gate = world.validate_session_setup()
        result["setup_gate"] = gate
        if p["mode"] == "layout":
            world.step()
            capture_layout(world, recorder, "first_native_tick")
            result.update(status="LAYOUT_POINT_SUPPORT_OBSERVED", actual_work_motion=False,
                all_actor_transport_validated=False, full_task=False)
        else:
            from household_state_bench.exercise_session_runtime_v2 import ExerciseSessionRuntimeV2
            trial = ExerciseSessionRuntimeV2(world, private_policy=p["private_policy"],
                allocation=p["allocation"], max_seconds=p["max_native_seconds"])
            result.update(trial.run_session())
    except BaseException as exc:
        result.update(error=repr(exc), stop_reason="NATIVE_OR_IMPLEMENTATION_ERROR")
        if world is not None and hasattr(world, "sim") and out.exists():
            try:
                folder = out/"actual_failure_same_tick"
                folder.mkdir(exist_ok=False)
                capture = world.capture_now()
                for name in ("bird", "human", "robot"):
                    capture["frames"][name].save(folder/(name+".png"))
                write(folder/"metadata.json", dict(tick=world.tick,
                    native_seconds=float(world.sim.get_world_time()), error=repr(exc),
                    repaired=False, stepped_for_capture=False))
            except BaseException as capture_error:
                write(group/"failure_capture_error.json", dict(error=repr(capture_error)))
    finally:
        result["Env"] = getattr(world, "init_audit", {}).get("environment_constructor_calls", 0)
        result["native_tick"] = getattr(world, "tick", None)
        if world is not None and hasattr(world, "sim"):
            result["native_seconds"] = float(world.sim.get_world_time())
        cleanup_errors = []
        if recorder is not None:
            try:
                recorder.close()
            except BaseException as exc:
                cleanup_errors.append(dict(component="recorder", error=repr(exc)))
        if world is not None and hasattr(world, "env"):
            try:
                world.close()
                result["environment_closed"] = True
            except BaseException as exc:
                cleanup_errors.append(dict(component="environment", error=repr(exc)))
        if cleanup_errors:
            result.update(cleanup_errors=cleanup_errors, status="NATIVE_OR_IMPLEMENTATION_ERROR",
                stop_reason="CLEANUP_ERROR")
        if out.exists():
            write(out/"operator_source_freeze.json", p)
            write(out/"result.json", result)
        write(group/"native_result.json", result)
        write(p["owner"], dict(status="RELEASED_EXERCISE_SESSION_V2", pid=None,
            last_pid=os.getpid(), gpu_lock_held=False, output=str(out), updated_at=time.time()))
        lease.close()
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
