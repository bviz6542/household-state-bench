#!/usr/bin/env python3
"""Manual one-shot launch for the distinct INITIAL_PLACEMENT_PREREQUISITE stage."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from household_state_bench.native_placement_probe import STAGE, validate_placement_plan
from household_state_bench.native_runtime_adapter import digest
from launch_native_survey import (
    check_gpu_row, check_record_paths, check_seed_inventory, child_environment,
    owned_compute_jobs,
)


def stage_jobs(proc_root=Path("/proc"), uid=None, excluded_pid=None):
    """Add the new worker marker without changing the original survey launcher."""
    owner = os.getuid() if uid is None else uid
    self_pid = os.getpid() if excluded_pid is None else excluded_pid
    rows = owned_compute_jobs(proc_root, owner, self_pid)
    seen = {r["pid"] for r in rows}
    for path in Path(proc_root).iterdir():
        if not path.name.isdigit() or int(path.name) == self_pid or int(path.name) in seen:
            continue
        try:
            status = (path / "status").read_text()
            uid_line = next(s for s in status.splitlines() if s.startswith("Uid:"))
            if int(uid_line.split()[1]) != owner:
                continue
            command = (path / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            if "native_placement_probe.py" in command and "launch_native_placement_probe.py" not in command:
                rows.append({"pid": int(path.name), "compute_markers": ["native_placement_probe.py"]})
        except (FileNotFoundError, ProcessLookupError):
            continue
        except (PermissionError, ValueError, StopIteration):
            rows.append({"pid": int(path.name), "scope": "ownership_or_command_unresolved"})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=[STAGE])
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--record", required=True, type=Path)
    parser.add_argument("--log", required=True, type=Path)
    args = parser.parse_args(argv)
    if sys.platform != "linux":
        parser.error("The manually authorized native attempt requires its frozen Linux physical GPU0 host")
    if digest(args.plan) != args.plan_sha256:
        parser.error("Placement plan SHA256 differs")
    plan = json.loads(args.plan.read_text())
    validation = validate_placement_plan(plan, REPO)
    if not validation["frozen"] or plan["stage"] != args.stage:
        parser.error("Only this separately frozen INITIAL_PLACEMENT_PREREQUISITE may launch")
    execution = plan["execution"]
    runtime = json.loads(args.paths.read_text())
    if runtime != execution["runtime"]:
        parser.error("Placement runtime paths differ")
    seed_inventory = check_seed_inventory(execution, REPO)
    output = Path(runtime["output"]).resolve()
    if not output.is_relative_to(REPO):
        parser.error("The new placement output must belong to the benchmark checkout")
    check_record_paths(output, args.record, args.log)
    if digest(runtime["dataset"]) != execution["source_dataset_sha256"]:
        parser.error("Source dataset bytes differ")
    native = Path(runtime["native_python"])
    if not native.is_file() or not (native.parent.parent / "lib").is_dir():
        parser.error("Frozen native Python/library root is not installed")
    jobs = stage_jobs()
    if jobs:
        parser.error("Another owned HRI process is present or unresolved: " + json.dumps(jobs))
    query = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
                           check=True, capture_output=True, text=True, timeout=15)
    gpu = check_gpu_row(query.stdout, execution["physical_gpu_uuid"])
    worker = REPO / "scripts/native_placement_probe.py"
    command = [str(native), "-u", str(worker), "--plan", str(args.plan.resolve()),
               "--plan-sha256", args.plan_sha256, "--paths", str(args.paths.resolve()), "--out", str(output)]
    record = {"stage": "OWNED_PRELAUNCH", "scope": STAGE, "created_at_unix": time.time(),
        "plan_sha256": args.plan_sha256, "launcher_sha256": digest(Path(__file__)),
        "worker_sha256": digest(worker), "gpu": gpu, "seed_inventory": seed_inventory,
        "other_owned_compute": jobs, "command": command, "automatic_retry": False}
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.record.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    with args.log.open("x", encoding="utf-8") as log:
        child = subprocess.Popen(command, cwd=REPO, env=child_environment(native, execution["physical_gpu_uuid"]),
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    record.update(stage="LAUNCHED", pid=child.pid, launched_at_unix=time.time())
    args.record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
