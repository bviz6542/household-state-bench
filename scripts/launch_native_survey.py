#!/usr/bin/env python3
"""Manually launch one frozen, owned GPU0 geometry survey on Linux.

This launcher never freezes a plan, chooses a seed, retries, stops another
process, installs dependencies, or starts a policy. Native imports are confined
to the child worker. Launch records and logs must be NEW and outside its output.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import time


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from household_state_bench.native_authoring import validate_survey_plan
from household_state_bench.suite import file_sha256, read_json


COMPUTE_MARKERS = (
    "native_scene_survey.py", "tools.state_native_worker",
    "state_native_worker.py", "run_household_state.py", "vlm_worker.py",
    "tools.train_surface_reactive_skill_worker", "tools.eval_reactive_skill_worker",
    "tools.train_qwen_", "tools.evaluate_qwen_", "tools.run_workspace_relocation_",
    "tools.run_travel_packing_", "tools.run_dinner_",
)


def check_gpu_row(text, expected_uuid, minimum_free_mib=4096):
    rows = [line.strip() for line in text.splitlines() if line.strip()]
    if len(rows) != 1:
        raise ValueError("Expected exactly one physical GPU0 query result")
    fields = [value.strip() for value in rows[0].split(",")]
    if len(fields) != 3 or fields[0] != "0" or fields[1] != expected_uuid:
        raise ValueError("Physical GPU0 UUID differs from the frozen plan")
    free = int(fields[2])
    if free < minimum_free_mib:
        raise ValueError("Native admission requires at least 4096 MiB free on physical GPU0")
    return {"physical_index": 0, "uuid": expected_uuid, "free_mib": free}


def owned_compute_jobs(proc_root=Path("/proc"), uid=None, excluded_pid=None):
    """Read markers before cwd; never inspect unrelated processes' cwd or signal them."""
    current_uid = os.getuid() if uid is None else uid
    current_pid = os.getpid() if excluded_pid is None else excluded_pid
    jobs = []
    for directory in Path(proc_root).iterdir():
        if not directory.name.isdigit() or int(directory.name) == current_pid:
            continue
        try:
            status = (directory / "status").read_text()
            owner = next(line for line in status.splitlines() if line.startswith("Uid:"))
            if int(owner.split()[1]) != current_uid:
                continue
            command = (directory / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            markers = [marker for marker in COMPUTE_MARKERS if marker in command]
            if markers:
                jobs.append({"pid": int(directory.name), "compute_markers": markers})
        except (FileNotFoundError, ProcessLookupError):
            continue
        except (PermissionError, StopIteration, ValueError):
            # An uninspectable same-UID process cannot be proved irrelevant.
            jobs.append({"pid": int(directory.name), "scope": "ownership_or_command_unresolved"})
    return jobs


def child_environment(native_python, gpu_uuid, parent=None):
    env = dict(os.environ if parent is None else parent)
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE"):
        env.pop(key, None)
    env.update(
        CUDA_VISIBLE_DEVICES=gpu_uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID",
        LD_LIBRARY_PATH=str(Path(native_python).parent.parent / "lib"),
        PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
        OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
        __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json",
    )
    return env


def validate_seed_inventory_content(value, seed):
    """Check the explicit operator declaration; hash-linked evidence is read separately."""
    if (not isinstance(value, dict) or value.get("kind") != "household_state_bench.seed_inventory"
            or value.get("status") != "UNUSED_SEED_CONFIRMED"
            or type(value.get("candidate_seed")) is not int or value["candidate_seed"] != seed
            or value.get("inventory_scope") != "local_and_remote_owned_project_records"
            or value.get("remote_inventory_completed") is not True):
        raise ValueError("Seed inventory must confirm this exact unused seed in local and remote records")
    for key in ("consumed_seeds", "protected_seeds"):
        values = value.get(key)
        if not isinstance(values, list) or any(type(v) is not int for v in values) or seed in values:
            raise ValueError("Seed is consumed/protected or the inventory is malformed: " + key)
    evidence = value.get("evidence")
    if not isinstance(evidence, dict) or set(evidence) != {"local", "remote"}:
        raise ValueError("Both local and remote inventory evidence must be hash-linked")
    for row in evidence.values():
        if not isinstance(row, dict) or set(row) != {"path", "sha256"}:
            raise ValueError("Malformed seed inventory evidence")
        relative = row["path"]
        if (not isinstance(relative, str) or not relative or ":" in relative or "\\" in relative
                or PurePosixPath(relative).is_absolute() or ".." in PurePosixPath(relative).parts
                or not isinstance(row["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", row["sha256"])):
            raise ValueError("Unsafe path or invalid hash in inventory evidence")
    return evidence


def check_seed_inventory(execution, repository=REPO):
    link = execution["seed_inventory_receipt"]
    path = Path(link["path"])
    if not path.is_absolute():
        path = repository / path
    if file_sha256(path) != link["sha256"]:
        raise ValueError("Unused-seed receipt bytes differ from the frozen plan")
    evidence = validate_seed_inventory_content(read_json(path), execution["seed"])
    for row in evidence.values():
        target = (repository / row["path"]).resolve()
        if repository.resolve() not in target.parents or file_sha256(target) != row["sha256"]:
            raise ValueError("Local/remote seed inventory evidence is missing, changed or outside the repository")
    return {"candidate_seed": execution["seed"], "unused_seed_receipt_sha256": link["sha256"],
        "inventory_scope": "local_and_remote_owned_project_records", "evidence": evidence}


def check_record_paths(output, record, log):
    output, record, log = (Path(p).resolve() for p in (output, record, log))
    if output.exists() or record.exists() or log.exists():
        raise ValueError("The output, launch record and log must all be new")
    if record == log or any(p == output or output in p.parents for p in (record, log)):
        raise ValueError("Launch record/log must be distinct and outside the worker-owned output")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--record", required=True, type=Path)
    parser.add_argument("--log", required=True, type=Path)
    args = parser.parse_args(argv)
    if sys.platform != "linux":
        parser.error("Actual native work is restricted to the authorized NHN Linux GPU0 host")
    if file_sha256(args.plan) != args.plan_sha256:
        parser.error("Frozen plan SHA256 differs")
    plan = read_json(args.plan)
    validation = validate_survey_plan(plan, REPO)
    if not validation["frozen"]:
        parser.error("An unfrozen draft cannot launch a survey")
    execution = plan["execution"]
    runtime = read_json(args.paths)
    if runtime != execution["runtime"]:
        parser.error("Runtime paths differ from the frozen plan")
    seed_inventory = check_seed_inventory(execution)
    output = Path(runtime["output"])
    check_record_paths(output, args.record, args.log)
    native = Path(runtime["native_python"])
    if not native.is_file() or not (native.parent.parent / "lib").is_dir():
        parser.error("Frozen native Python/library root is not installed")
    jobs = owned_compute_jobs()
    if jobs:
        parser.error("Another owned HRI compute process is present or unresolved: " + json.dumps(jobs))
    gpu_query = subprocess.run(
        ["nvidia-smi", "-i", "0", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    gpu = check_gpu_row(gpu_query.stdout, execution["physical_gpu_uuid"])
    worker = REPO / "scripts/native_scene_survey.py"
    command = [str(native), "-u", str(worker), "--plan", str(args.plan.resolve()),
        "--plan-sha256", args.plan_sha256, "--paths", str(args.paths.resolve()), "--out", str(output)]
    record = {"stage": "OWNED_PRELAUNCH", "created_at_unix": time.time(),
        "plan_sha256": args.plan_sha256, "source_sha256": file_sha256(Path(__file__)),
        "worker_sha256": file_sha256(worker), "gpu": gpu, "other_owned_compute": jobs,
        "seed_inventory": seed_inventory,
        "command": command, "automatic_retry": False}
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive receipts are the no-retry gate, including Popen failures.
    with args.record.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    with args.log.open("x", encoding="utf-8") as log:
        child = subprocess.Popen(command, cwd=REPO, env=child_environment(native, execution["physical_gpu_uuid"]),
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    record.update(stage="LAUNCHED", pid=child.pid, launched_at_unix=time.time())
    # This file was created exclusively by this invocation; no external record is replaced.
    args.record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
