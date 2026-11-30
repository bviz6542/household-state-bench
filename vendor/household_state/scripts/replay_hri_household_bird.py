"""Replay original native requests through a fixed whole-house camera and verify the trajectory."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
WIRE_PREFIX = b"@@TRAIN@@"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def receive(worker):
    for line in worker.stdout:
        if line.startswith(WIRE_PREFIX):
            response = json.loads(line[len(WIRE_PREFIX):])
            if "error" in response:
                raise RuntimeError(response["error"])
            return response
    raise RuntimeError(f"Worker stopped before the next response, status {worker.poll()}")


def same(actual, recorded, fields, context):
    for key in fields:
        if recorded[key] != actual[key]:
            raise ValueError(f"{context}: native field {key!r} differs from original")


def verify_trial(run, name, gpu, width):
    directory = run / "episodes" / name
    setup = json.loads((directory / "local_native_setup.json").read_text())
    gpu = setup["gpu"] if gpu is None else gpu
    requests = directory / "native_requests.jsonl"
    responses = directory / "native_responses.jsonl"
    destination = run / "birdview" / "native"
    destination.mkdir(parents=True, exist_ok=True)
    verified = destination / (name + ".json")
    movie = destination / (name + ".mp4")
    with (destination / (name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if verified.is_file() and movie.is_file():
            saved = json.loads(verified.read_text())
            if (saved["native_requests_sha256"] == digest(requests) and saved["video_sha256"] == digest(movie)
                    and saved["fps"] == 10 and saved["sample_every_ticks"] == 2):
                return saved
        with tempfile.TemporaryDirectory(prefix=name+"-", dir=destination) as scratch:
            scratch = Path(scratch)
            camera = scratch / "bird.mp4"
            env = dict(os.environ, HRI_BIRD_VIDEO=str(camera), HRI_NATIVE_GPU=str(gpu),
                       HRI_BIRD_WIDTH=str(width))
            command = [str(ROOT / "scripts/run_hri_hard_bird_native.sh"), "--episode-id", setup["episode_id"],
                       "--seed", str(json.loads((directory/"progress.json").read_text())["seed"]),
                       "--human-order", "forward", "--deadline", "12000", "--out", str(scratch)]
            with requests.open("rb") as commands, responses.open("rb") as original, \
                    (destination / (name+".stderr.log")).open("w") as errors:
                worker = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=errors, env=env)
                try:
                    ready = receive(worker)
                    recorded = json.loads(next(original))
                    same(ready, recorded, ("initial_native_audit", "stage_status_for_audit_only",
                         "dataset_sha256_for_audit_only", "block_catalog_for_audit_only"), "READY")
                    choice_count = 0
                    rgb_matches = 0
                    for raw in commands:
                        instruction = json.loads(raw)
                        worker.stdin.write(raw)
                        worker.stdin.flush()
                        actual = receive(worker)
                        recorded = json.loads(next(original))
                        if instruction["cmd"] == "step":
                            same(actual, recorded, ("event", "done", "stop_reason", "stage_status_for_audit_only",
                                 "planner_view_for_audit_only"), f"STEP {choice_count}")
                            same(actual["obs"], recorded["obs"], ("instruction", "world_description", "tools"),
                                 f"public observation {choice_count}")
                            rgb_matches += int(actual["obs"]["rgb_jpeg"] == recorded["obs"]["rgb_jpeg"])
                            choice_count += 1
                            continue
                        if instruction["cmd"] != "finish":
                            raise ValueError(f"Unexpected original wire command {instruction['cmd']}")
                        same(actual["result"], recorded["result"], ("initial_native_audit", "native_tick_trace",
                             "final_native_audit", "response_snapshots", "stage_status_for_audit_only",
                             "stage_release_events", "jobs", "steps", "stop_reason", "collaboration_success"),
                             "terminal trajectory")
                        actual_ticks = actual["result"]["steps"]
                        expected_frames = actual_ticks // 2
                        if (actual["frames"] != recorded["frames"] or actual["bird_frame_count"] != expected_frames
                                or actual["bird_stride"] != 2 or actual["bird_fps"] != 10):
                            raise ValueError("Bird cadence or original camera timestamps changed")
                    if next(original, None) is not None:
                        raise ValueError("Recorded native responses continue after the last request")
                    worker.stdin.close()
                    if worker.wait(timeout=120):
                        raise RuntimeError(f"Worker exited with status {worker.returncode}")
                finally:
                    if worker.poll() is None:
                        worker.kill()
                        worker.wait()
            frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(camera))
            if frames != expected_frames or frames != actual_ticks // 2 or abs(seconds - frames / 10) > .07:
                raise ValueError(f"Video timestamps do not match the original trajectory: {frames}, {actual_ticks}")
            receipt = {"trial": name, "verified": True, "ticks": actual_ticks, "frames": frames, "fps": 10,
                       "sample_every_ticks": 2, "requests_before_finish": choice_count,
                       "matching_original_rgb_observations": rgb_matches, "camera_width": width,
                       "native_requests_sha256": digest(requests), "native_responses_sha256": digest(responses),
                       "video_sha256": digest(camera), "path": "birdview/native/"+movie.name,
                       "verified_fields": ["all native tick snapshots", "agent positions", "object transforms",
                                           "grips", "jobs", "stages", "releases", "public text", "stop reason"]}
            camera.replace(movie)
            temp = scratch / "receipt.json"
            temp.write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+"\n")
            temp.replace(verified)
            print(f"{name} native camera verified: {frames} frames, {actual_ticks} identical ticks", flush=True)
            return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--trials", nargs="+", required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--width", type=int, default=600)
    parser.add_argument("--gpu", type=int, help="Defaults to each original trial's physical GPU")
    opts = parser.parse_args()
    failures = []
    with ThreadPoolExecutor(max_workers=opts.jobs) as pool:
        futures = {pool.submit(verify_trial, opts.run.resolve(), name, opts.gpu, opts.width): name for name in opts.trials}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as error:
                failures.append(f"{futures[future]}: {error}")
                print(failures[-1], flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} camera replays did not verify.")


if __name__ == "__main__":
    main()
