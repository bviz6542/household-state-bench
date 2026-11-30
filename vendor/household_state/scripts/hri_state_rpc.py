"""Isolated RPC deployment for the state-completion household benchmark."""
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
from contextlib import contextmanager

from prepare_hri_native import ROOT, BUNDLE, INIT, ORIGINAL, link, prepare
from run_visual_collab_suite import receive

DEPLOY = ROOT / "data/hri-household-state/runtime"
ASSETS = ROOT / "data/hri-household-state/assets"


def deploy_worker(deploy=DEPLOY):
    prepare()
    deploy = Path(deploy)
    deploy.mkdir(parents=True, exist_ok=True)
    (deploy / "tools").mkdir(exist_ok=True)
    for folder in ("third_party", "partnr_bridge"):
        link(deploy / folder, ROOT / "data/hri/runtime" / folder)
    for file in ("tools/__init__.py", INIT, ORIGINAL):
        link(deploy / file, BUNDLE / file)
    link(deploy / "tools/state_native_worker.py", ROOT / "scripts/state_native_worker.py")
    for name in ("state_native_initialize.py", "state_native_runtime.py", "hri_house_birdview.py", "hri_themed_actor_camera.py"):
        link(deploy / name, ROOT / "scripts" / name)
    return deploy


@contextmanager
def worker(deploy, dataset, root, task, seed, deadline, gpu, assets=ASSETS):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    metadata = ROOT / "data/hri-household-state/metadata"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HRI_EXECUTION_HOST=socket.gethostname(),
        HRI_STATE_TASK=json.dumps(task), HRI_STATE_METADATA=str(metadata),
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1", __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    cmd = [str(ROOT / ".env-hri/bin/python"), "-u", "-m", "tools.state_native_worker", "--dataset", str(dataset),
        "--episode-id", str(task["episode_id"]), "--assets", str(assets), "--out", str(root),
        "--seed", str(seed), "--deadline", str(deadline)]
    with (root / "native.stderr.log").open("w") as err, (root / "native-requests.jsonl").open("w") as wire:
        proc = subprocess.Popen(cmd, cwd=deploy, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        def rpc(msg=None):
            if msg is not None:
                line = json.dumps(msg, ensure_ascii=False) + "\n"
                wire.write(line); wire.flush(); proc.stdin.write(line.encode()); proc.stdin.flush()
            timer = threading.Timer(900, proc.kill); timer.daemon = True; timer.start()
            try:
                return receive(proc)
            finally:
                timer.cancel()
        try:
            yield rpc
            proc.stdin.close()
            code = proc.wait(timeout=45)
            if code:
                raise RuntimeError(f"State native worker exited {code}; see {root/'native.stderr.log'}")
        finally:
            if proc.poll() is None:
                proc.kill(); proc.wait()
