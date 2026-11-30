"""Record and execute the authored state-completion benchmark in native Habitat."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import traceback

PREFIX = "@@TRAIN@@"


def emit(value):
    print(PREFIX + json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "assets", "episode-id", "out"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--deadline", type=int, default=12000)
    args = parser.parse_args()
    task = json.loads(os.environ["HRI_STATE_TASK"])
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).absolute().parents[1]
    env = bird = actors = bird_writer = actor_writer = None
    count = dict(bird=0, actor=0)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from PIL import Image
            import imageio.v2 as imageio
            from state_native_initialize import initialize
            from hri_house_birdview import HouseCamera
            from hri_themed_actor_camera import ActorPair
            env, executor, _ = initialize(root, Path(args.dataset), args.episode_id, out,
                args.seed, args.assets, os.environ["HRI_STATE_METADATA"])
            from state_native_runtime import StateEngine
            bird, actors = HouseCamera(env.sim, 960), ActorPair(env.sim)
            writer_options = dict(format="ffmpeg", codec="libx264", macro_block_size=1,
                ffmpeg_params=["-crf", "19", "-preset", "veryfast", "-threads", "1"])
            bird_writer = imageio.get_writer(out / "native.mp4", fps=10, **writer_options)
            actor_writer = imageio.get_writer(out / "actors.mp4", fps=5, **writer_options)
            for folder in ("camera", "actors-camera", "state-camera"):
                (out / folder).mkdir(exist_ok=True)
            def record(state, boundary=False):
                tick = state["t"]
                if not boundary and tick % 2 == 0:
                    rgb = bird.capture(); bird_writer.append_data(rgb); count["bird"] += 1
                if not boundary and tick % 4 == 0:
                    rgb = actors.capture(); actor_writer.append_data(rgb); count["actor"] += 1
                if boundary or tick % 10 == 0:
                    Image.fromarray(bird.capture()).save(out / "camera" / f"{tick:06d}.jpg", quality=95, subsampling=0)
                    Image.fromarray(actors.capture()).save(out / "actors-camera" / f"{tick:06d}.jpg", quality=95, subsampling=0)
                    (out / "state-camera" / f"{tick:06d}.json").write_text(json.dumps(state, ensure_ascii=False))
            engine = StateEngine(env, executor, task, args.deadline, record)
        emit(dict(ready=True, state=engine.initial, done=engine.done,
            native_kinematic_mode=bool(env.sim._kinematic_mode),
            actual_object_names=engine.world.names, actual_destination_names=engine.world.destination_names))
        for line in sys.stdin:
            msg = json.loads(line)
            if msg["cmd"] == "close":
                emit(dict(closed=True))
                break
            with contextlib.redirect_stdout(sys.stderr):
                if msg["cmd"] == "finish":
                    result = engine.finish(msg.get("reason", "collector_stopped"))
                    # A FINISH at tick zero has no physics frames. Preserve an
                    # actual still of that state so the failed episode remains
                    # viewable; explicitly identify it instead of adding ticks.
                    still_ticks = dict(bird=None, actor=None)
                    if count["bird"] == 0:
                        bird_writer.append_data(bird.capture()); count["bird"] = 1
                        still_ticks["bird"] = engine.tick
                    if count["actor"] == 0:
                        actor_writer.append_data(actors.capture()); count["actor"] = 1
                        still_ticks["actor"] = engine.tick
                    result["degenerate_still_frame_ticks"] = still_ticks
                    bird_writer.close(); actor_writer.close()
                    reply = dict(result=result, bird_frame_count=count["bird"], bird_stride=2, bird_fps=10,
                        actor_frame_count=count["actor"], actor_stride=4, actor_fps=5,
                        degenerate_still_frame_ticks=still_ticks)
                elif msg["cmd"] == "step":
                    reply = engine.step(msg["action"], msg.get("wait_ticks", 120))
                else:
                    raise ValueError("Unknown RPC: " + str(msg))
            emit(reply)
    except Exception:
        emit(dict(error=traceback.format_exc()))
        raise
    finally:
        for item in (bird_writer, actor_writer, bird, actors):
            if item is not None:
                item.close()
        if env is not None:
            with contextlib.redirect_stdout(sys.stderr):
                env.env.close()


if __name__ == "__main__":
    main()
