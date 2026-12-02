"""Wait on the shared kernel lease, then exec exactly one pinned native run.

No watcher, polling, retry, signal, model constructor or dependency installer.
The same PID and inherited open-file lease survive exec for the whole Env.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def main():
    import fcntl
    if not __debug__ or sys.flags.optimize != 0:
        raise RuntimeError("Optimized Python is forbidden")
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha", required=True)
    args = parser.parse_args()
    plan_path = Path(args.plan).resolve()
    raw = plan_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.plan_sha:
        raise RuntimeError("Queued plan bytes differ")
    p = json.loads(raw)
    root, entry = Path(p["repo"]), Path(p["repo"])/p["queued_entry"]
    if not entry.resolve().is_relative_to(root.resolve()):
        raise RuntimeError("Native entry escaped its pinned repository")
    pins = {row["path"]: row["sha256"] for row in p["source_files"]}
    for path in (p["queued_entry"], p["queue_launcher"]):
        if hashlib.sha256((root/path).read_bytes()).hexdigest() != pins[path]:
            raise RuntimeError("Queue/entry source differs")
    if (root/p["queue_launcher"]).resolve() != Path(__file__).resolve():
        raise RuntimeError("Wrong queue source")
    record = Path(p["queue_record"])
    value = dict(pid=os.getpid(), plan_sha256=args.plan_sha,
        status="WAITING_SHARED_KERNEL_LEASE", Env=0, model_calls=0,
        native_seed_consumed=False, time=time.time(), no_retry=True)
    with record.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
    lease = Path(p["shared_lock"]).open("a+")
    fcntl.flock(lease, fcntl.LOCK_EX)
    os.set_inheritable(lease.fileno(), True)
    value.update(status="LEASE_ACQUIRED_EXEC_NATIVE_ONCE", time=time.time(),
        inherited_lock_fd=lease.fileno(), native_checks_still_required=True)
    record.write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")
    env = dict(os.environ)
    for name in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "PYTHONOPTIMIZE"):
        env.pop(name, None)
    env.update(CUDA_VISIBLE_DEVICES="0", LD_LIBRARY_PATH=p["native_lib"],
        __EGL_VENDOR_LIBRARY_FILENAMES=p["egl_vendor"], PYTHONNOUSERSITE="1")
    os.chdir(root)
    os.execve(p["native_python"], [p["native_python"], "-B", str(entry),
        "--plan", str(plan_path), "--plan-sha", args.plan_sha,
        "--lock-fd", str(lease.fileno())], env)


if __name__ == "__main__":
    main()
