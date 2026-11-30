"""Deploy the role-assigned worker for the authored household episodes."""
import argparse
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from prepare_hri_native import (
    BUNDLE, DEPLOY as ORIGINAL_DEPLOY, INIT, ORIGINAL, ROOT, WORKER,
    digest, link, prepare, write_if_changed,
)

SCENARIOS = ROOT / "scenarios/household-long"
DEPLOY = ROOT / "data/hri-long/runtime"
ASSETS = ROOT / "data/hri-long/assets"
PATCH = ROOT / "scripts/hri_long_worker.patch"


def install_worker(deploy=DEPLOY, patch=PATCH, worker_base=None):
    original_assets = prepare()
    deploy.mkdir(parents=True, exist_ok=True)
    with (deploy / ".setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for folder in ["third_party", "partnr_bridge"]:
            link(deploy / folder, ORIGINAL_DEPLOY / folder)
        (deploy / "tools").mkdir(exist_ok=True)
        for file in ("tools/__init__.py", INIT, ORIGINAL):
            link(deploy / file, BUNDLE / file)
        with tempfile.TemporaryDirectory(dir=deploy) as tmp:
            checkout = Path(tmp)
            (checkout / "tools").mkdir()
            shutil.copyfile(worker_base if worker_base else BUNDLE / WORKER, checkout / WORKER)
            subprocess.run(["git", "apply", "--no-index", str(patch)], cwd=checkout, check=True)
            write_if_changed(deploy / WORKER, (checkout / WORKER).read_bytes())
    return original_assets


def main(hard=False, bird=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--human-order", choices=["forward", "reverse"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deadline", type=int, default=6000)
    parser.add_argument("--idle-control", action="store_true", default=os.getenv("HRI_IDLE_CONTROL") == "1")
    args = parser.parse_args()
    if not 1 <= args.deadline <= 20000:
        parser.error("deadline must lie in the native environment range 1–20000")
    scenario_dir = ROOT / "scenarios/household-hard" if hard else SCENARIOS
    deploy = ROOT / "data/hri-hard/runtime" if hard else DEPLOY
    patch = ROOT / "scripts/hri_hard_worker.patch" if hard else PATCH
    manifest = scenario_dir / "manifest.json"
    dataset = scenario_dir / "episodes.json.gz"
    with gzip.open(dataset, "rt") as stream:
        matches = [row for row in json.load(stream)["episodes"] if str(row["episode_id"]) == args.episode_id]
    if len(matches) != 1 or str(matches[0]["scene_id"]) != "102817140":
        parser.error("Expected one matching episode in the calibrated HSSD house")
    episode = matches[0]
    suite = json.loads(manifest.read_text())
    dataset_sha256 = digest(dataset)
    if suite["dataset_sha256"] != dataset_sha256:
        parser.error("Household episodes do not match their authored manifest")
    manifest_rows = suite["scenarios"]
    matches = [row for row in manifest_rows if str(row["episode_id"]) == args.episode_id]
    if len(matches) != 1:
        parser.error("Missing or duplicated role assignment for requested episode")
    human_goals = matches[0]["human_goal_indices"]
    count = len(episode["evaluation_propositions"])
    if (not 0 < len(human_goals) < count or len(set(human_goals)) != len(human_goals)
            or any(type(i) is not int or not 0 <= i < count for i in human_goals)):
        parser.error("Invalid allocation of human/Spot goals")
    original_assets = install_worker()
    if hard:
        # Build the staged worker on the exact role-aware implementation and keep
        # both runtime trees available for replaying the original experiment.
        if bird:
            replay_base = ROOT / "data/hri-hard/bird-runtime-base"
            install_worker(replay_base, patch, DEPLOY / WORKER)
            deploy = ROOT / "data/hri-hard/bird-runtime"
            patch = ROOT / "scripts/hri_hard_bird_worker.patch"
            install_worker(deploy, patch, replay_base / WORKER)
            link(deploy / "hri_house_birdview.py", ROOT / "scripts/hri_house_birdview.py")
        else:
            install_worker(deploy, patch, DEPLOY / WORKER)
        for file in ["hri_hard_stages.py", "hri_hard_human.py"]:
            link(deploy / file, ROOT / "scripts" / file)
    assets = ASSETS if (ASSETS / "manifest.json").is_file() else original_assets
    templates = json.loads((assets / "manifest.json").read_text())["template_config_paths"]
    for name, _ in episode["rigid_objs"]:
        if name not in templates or not (assets / "files" / templates[name]).is_file():
            parser.error(f"Missing native object template {name}")
    case = dict(episode_id=args.episode_id, dataset_sha256=dataset_sha256, human_goal_indices=human_goals,
                goal_count=count, idle_control=args.idle_control)
    if hard:
        row = matches[0]
        if args.human_order != "forward" or not row["stages"]:
            parser.error("Hard suite uses the authored fixed human stage sequence")
        case.update(stages=row["stages"], human_stage_order=row["human_stage_order"])
    gpu = os.environ.get("HRI_NATIVE_GPU", "0")
    if not gpu.isdigit():
        parser.error("HRI_NATIVE_GPU must be one physical GPU index")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    receipt = {
        "input_worker_sha256": digest(BUNDLE / WORKER), "worker_patch_sha256": digest(patch),
        "deployed_worker_sha256": digest(deploy / WORKER), "initializer_sha256": digest(BUNDLE / INIT),
        "assets_manifest": str(assets / "manifest.json"), "assets_manifest_sha256": digest(assets / "manifest.json"),
        "scenario_manifest_sha256": digest(manifest), "gpu": gpu, **case,
    }
    if hard:
        receipt["base_role_worker_patch_sha256"] = digest(PATCH)
        receipt["stage_logic_sha256"] = {f: digest(deploy / f) for f in ("hri_hard_stages.py", "hri_hard_human.py")}
    write_if_changed(out / "local_native_setup.json", (json.dumps(receipt, indent=2) + "\n").encode())
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, HRI_EXECUTION_HOST=os.uname().nodename,
               HRI_LONG_CASE=json.dumps(case), PYTHONHASHSEED="0", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    os.chdir(deploy)
    os.execve(sys.executable, [
        sys.executable, "-u", "-m", "tools.train_surface_reactive_skill_worker_v1",
        "--dataset", str(dataset), "--assets", str(assets),
        "--episode-id", args.episode_id, "--human-order", args.human_order, "--seed", str(args.seed),
        "--out", str(out), "--deadline", str(args.deadline),
    ], env)


if __name__ == "__main__":
    main()
