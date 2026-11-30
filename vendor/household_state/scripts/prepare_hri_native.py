"""Launch the supplied PARTNR worker in a local tree with restored asset paths."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import sys


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "HRI_worker_Qwen_reproduction_source"
INPUTS = ROOT / "data/hri"
DEPLOY = INPUTS / "runtime"
WORKER = "tools/train_surface_reactive_skill_worker_v1.py"
INIT = "tools/run_official_hard_case_v2.py"
ORIGINAL = "tools/eval_reactive_skill_worker.py"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def link(dest, target):
    if dest.is_symlink() and dest.resolve() == target.resolve():
        return
    dest.symlink_to(os.path.relpath(target, dest.parent), target_is_directory=target.is_dir())


def write_if_changed(path, data):
    if path.exists() and path.read_bytes() == data:
        return
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def prepare():
    DEPLOY.mkdir(parents=True, exist_ok=True)
    with (DEPLOY / ".setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (DEPLOY / "tools").mkdir(exist_ok=True)
        repo = DEPLOY / "third_party/partnr-planner"
        repo.mkdir(parents=True, exist_ok=True)
        link(repo / "habitat_llm", BUNDLE / "third_party/partnr-planner/habitat_llm")
        link(repo / "data", INPUTS / "data")
        link(DEPLOY / "partnr_bridge", BUNDLE / "partnr_bridge")
        for name in ("tools/__init__.py", ORIGINAL, INIT):
            link(DEPLOY / name, BUNDLE / name)

        setup = json.loads((BUNDLE / "configs/simulation/simulation_task_setup.json").read_text())
        command = setup["current_native_command"]
        if (digest(BUNDLE / WORKER) != command["worker_source_sha256"]
                or digest(BUNDLE / INIT) != command["initialize_source_sha256"]):
            raise ValueError("Worker/initializer does not match the task snapshot")
        # The upstream command checks the originating server's fixed name. Bind this
        # deployment to the actual local hostname, keeping the native control loop intact.
        original = (BUNDLE / WORKER).read_bytes()
        guard = b"os.environ.get('HRI_EXECUTION_HOST') == 'nhncloud_1'"
        if original.count(guard) != 1:
            raise ValueError("Unrecognized worker hostname check")
        write_if_changed(DEPLOY / WORKER, original.replace(guard, b"os.environ.get('HRI_EXECUTION_HOST') == os.uname().nodename"))

        assets = DEPLOY / "assets"
        assets.mkdir(exist_ok=True)
        link(assets / "files", INPUTS / "data/objects_ovmm")
        provenance = json.loads((INPUTS / "provenance.json").read_text())
        expected = set()
        for entry in setup["original_tasks"]:
            episode = json.loads((BUNDLE / "configs/simulation" / entry["original_episode_file"]).read_text())
            expected.update(name for name, _ in episode["rigid_objs"])
        paths = {}
        for record in provenance["source_files"]:
            source = Path(record["source"])
            if record["repo"] == "ai-habitat/OVMM_objects" and source.name in expected:
                if digest(assets / "files" / source) != record["sha256"]:
                    raise ValueError(f"Changed object configuration {source}")
                paths[source.name] = str(source)
        if set(paths) != expected:
            raise ValueError("Restore the episode objects with scripts/fetch_hri_task_data.py")
        manifest = {"episode_ids": provenance["episode_ids"], "template_config_paths": paths,
                    "local_provenance_sha256": digest(INPUTS / "provenance.json")}
        write_if_changed(assets / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
    return assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-id", choices=["536", "545"], required=True)
    parser.add_argument("--human-order", choices=["forward", "reverse"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deadline", type=int, choices=[6000], default=6000)
    args = parser.parse_args()
    assets = prepare()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    receipt = {
        "host": socket.gethostname(), "python": sys.executable,
        "input_worker_sha256": digest(BUNDLE / WORKER),
        "deployed_worker_sha256": digest(DEPLOY / WORKER),
        "initializer_sha256": digest(DEPLOY / INIT),
        "worker_change": "Only the fixed historical hostname was adapted to compare against this host's kernel nodename.",
        "assets_manifest": str(assets / "manifest.json"), "assets_manifest_sha256": digest(assets / "manifest.json"),
        "dataset_sha256": digest(INPUTS / "train_2k.json.gz"),
    }
    write_if_changed(out / "local_native_setup.json", (json.dumps(receipt, indent=2) + "\n").encode())
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="0", HRI_EXECUTION_HOST=os.uname().nodename,
               PYTHONHASHSEED="0", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    os.chdir(DEPLOY)
    os.execve(sys.executable, [
        sys.executable, "-u", "-m", "tools.train_surface_reactive_skill_worker_v1",
        "--dataset", str(INPUTS / "train_2k.json.gz"), "--assets", str(assets),
        "--episode-id", args.episode_id, "--seed", str(args.seed), "--human-order", args.human_order,
        "--out", str(out), "--deadline", str(args.deadline),
    ], env)


if __name__ == "__main__":
    main()
