"""Freeze five physical final-state references, then run audited visual Qwen trials."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path

from hri_state_rpc import ASSETS, DEPLOY, ROOT, deploy_worker, worker
from probe_household_state_qwen import StateQwen, infer, verify_request
from state_benchmark_contract import complete, complementary_gt, goal_flags, reference_choice, transport_lower_bound
from state_observation_image import compose_observation

SOURCE = ROOT / "scenarios/household-state"
RUN = ROOT / "runs/hri-household-state-qwen27b"
CASES = {str(i) for i in range(9501, 9506)}
CAP, DEADLINE = 48, 12000
PORTS = (18413, 18414, 18417, 18415)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(2**20), b""):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def state_from(response):
    return response["state"]


def tick_of(state):
    return int(state.get("tick", state.get("t")))


def make_observation(folder, task, design, state, history):
    tick = tick_of(state)
    wanted = sorted({max(0, (tick-offset)//10*10) for offset in (80, 40)} | {tick})
    frames, times = [], []
    for target in wanted:
        snap_path = folder / "state-camera" / f"{target:06d}.json"
        home = folder / "camera" / f"{target:06d}.jpg"
        actors = folder / "actors-camera" / f"{target:06d}.jpg"
        require(snap_path.is_file() and home.is_file() and actors.is_file(),
                f"Missing synchronized source images/state at {folder.name}/{target}")
        snapshot = read(snap_path)
        require(tick_of(snapshot) == target, "Snapshot and capture timestamps differ")
        output = folder / "model-camera" / f"{target:06d}.jpg"
        receipt = compose_observation(home, actors, snapshot, task, output)
        save(output.with_suffix(".json"), receipt)
        frames.append(output)
        times.append(target)
    rd = folder / f"round-{len(history)+1:02d}"
    rd.mkdir(parents=True, exist_ok=True)
    obs = dict(goal=design["goal"], options=design["options"],
               frames=[os.path.relpath(p, rd) for p in frames], previous=history.copy())
    save(rd / "observation.json", obs)
    return rd, obs, frames, times


def physical_feedback(response):
    event = response.get("event", {})
    message = event.get("response", event.get("result", ""))
    return str(message or "Execution completed")


def rollout(folder, task, design, dataset_sha, policy, gpu, models=None, reference=None):
    decisions, history, boundaries = [], [], []
    with worker(DEPLOY, SOURCE/"episodes.json.gz", folder, task, task["seed"], DEADLINE, gpu) as rpc:
        response = rpc()
        state = state_from(response)
        initial = state
        require(tick_of(initial) == 0, "Robot must begin observing at the initial state")
        save(folder/"initial.json", initial)
        if reference is not None:
            require(initial == read(reference/"initial.json"), "Reference and model reset states differ")
            for name in ("camera", "actors-camera"):
                require(digest(folder/name/"000000.jpg") == digest(reference/name/"000000.jpg"),
                        "Reference and model initial camera bytes differ")
        save(folder/"native-setup.json", dict(episode_id=task["episode_id"], seed=task["seed"],
            mode=policy, dataset_sha256=dataset_sha, deadline=DEADLINE, choice_cap=CAP,
            source_sha256=source_hashes(),
            robot_start_tick=0, inference_pauses_simulation=True,
            matched_frozen_reference=reference is not None,
            native_camera=dict(width=960,height=806,stride=2,fps=10),
            actor_camera=dict(width=768,height=288,stride=4,fps=5)))
        reason = None
        while not response.get("done") and len(decisions) < CAP:
            before = state
            tick = tick_of(state)
            gt = complementary_gt(task, state, design["options"])
            if policy == "reference":
                action, gt = reference_choice(task, state, design["options"])
                frames = []
            else:
                try:
                    rd, observation, pictures, frames = make_observation(folder, task, design, state, history)
                    record = infer(models, pictures, observation)
                    record["observation_sha256"] = digest(rd/"observation.json")
                    record["frame_ticks"] = frames
                    save(rd/"decision.json", record)
                    verify_request(rd/"observation.json")
                    action = record["action"]
                except Exception as error:
                    # Keep the live simulator long enough to close its actual
                    # videos and preserve its partial physics. Never fabricate
                    # a model FINISH or turn an infrastructure fault into a
                    # model failure. Any unexecuted request remains evidence.
                    save(folder/"infrastructure-error.json",dict(tick=tick,
                        unexecuted_round=len(history)+1,type=type(error).__name__,message=str(error),
                        attempts=getattr(error,"attempts",[])))
                    failed_round=folder/f"round-{len(history)+1:02d}"
                    if failed_round.exists():
                        archive=folder/"unexecuted";archive.mkdir(exist_ok=True)
                        failed_round.rename(archive/failed_round.name)
                    reason="inference_infrastructure_error"
                    break
            # Preserve invalid model output as invalid; never invent a repaired action.
            response = rpc(dict(cmd="step", action=action or "INVALID_MODEL_OUTPUT"))
            state = state_from(response)
            feedback = physical_feedback(response)
            end = tick_of(state)
            require(end > tick or response.get("done") or action == "FINISH",
                    "Native rejection must still advance the shared clock")
            history.append(f"{action or 'INVALID_MODEL_OUTPUT'}: {feedback}")
            row = dict(tick=tick, end_tick=end, action=action, result=feedback,
                       frame_ticks=frames, gt_before=gt,
                       goal_flags_before=goal_flags(before), goal_flags_after=goal_flags(state))
            decisions.append(row)
            boundaries.append(state)
            save(folder/"decisions.json", decisions)
            print(policy, task["episode_id"], len(decisions), tick, "->", end, action,
                  sum(goal_flags(state)), "/", len(goal_flags(state)), feedback, flush=True)
            if action == "FINISH":
                reason = "robot_declared_finish"
                break
        reason = reason or ("native_terminal" if response.get("done") else "decision_budget")
        finished = rpc(dict(cmd="finish", reason=reason))
    result = finished["result"]
    with gzip.open(folder/"native-physics.json.gz", "wt") as stream:
        json.dump(result, stream, ensure_ascii=False)
    final = result.get("final", state)
    trace = result.get("trace", [initial, *boundaries])
    with gzip.open(folder/"state-history.json.gz", "wt") as stream:
        json.dump(trace, stream, ensure_ascii=False)
    progress = []
    for snapshot in [initial, *trace, final]:
        flags = goal_flags(snapshot)
        if not progress or flags != progress[-1]["flags"]:
            progress.append(dict(t=tick_of(snapshot), flags=flags))
    if not progress or progress[-1]["t"] != tick_of(final):
        progress.append(dict(t=tick_of(final), flags=goal_flags(final)))
    save(folder/"native-result.json", dict(episode_id=str(task["episode_id"]), mode=policy,
        dataset_sha256=dataset_sha, seed=task["seed"], ticks=tick_of(final),
        status=result.get("stop_reason", reason), initial=initial, final=final,
        disposition="infrastructure_error" if (folder/"infrastructure-error.json").is_file() else
                    "success" if complete(final) else "goal_incomplete",
        decisions=decisions, goal_history=progress, final_goals=goal_flags(final), success=complete(final),
        actions=result.get("actions", []), human_events=result.get("human_events", []),
        pending_actions=result.get("pending_actions", []),
        degenerate_still_frame_ticks=finished.get("degenerate_still_frame_ticks"),
        video_frames=finished.get("bird_frame_count"), frames_per_second=10, ticks_per_frame=2))
    # Save a real final model-format state, including when native success stops
    # before a further VLM request. It is for review, never an unmade inference.
    end = tick_of(final)
    home, actors = folder/"camera"/f"{end:06d}.jpg", folder/"actors-camera"/f"{end:06d}.jpg"
    if home.is_file() and actors.is_file():
        receipt = compose_observation(home, actors, final, task, folder/"final-observation.jpg")
        save(folder/"final-observation.json", receipt)


def media_audit(path, expected_width, expected_height, fps, ticks, stride):
    import cv2
    video = cv2.VideoCapture(str(path))
    try:
        width, height = [round(video.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
        count, actual_fps = round(video.get(cv2.CAP_PROP_FRAME_COUNT)), video.get(cv2.CAP_PROP_FPS)
        require((width,height) == (expected_width,expected_height) and abs(actual_fps-fps)<.01,
                f"Wrong native camera metadata: {path}")
        require(count > 0 and count == max(1,ticks//stride), f"Native video clock mismatch: {path}, {count}, ticks={ticks}")
        for index in (0, count//2, count-1):
            video.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok, frame = video.read()
            require(ok and frame.std()>4, f"Unreadable/blank native video: {path}/{index}")
        return dict(width=width,height=height,nb_frames=count,fps=actual_fps,ticks_per_frame=stride)
    finally:
        video.release()


def validate(folder, task, design, policy):
    result = read(folder/"native-result.json")
    require(result["mode"] == policy and result["seed"] == task["seed"], "Wrong trial metadata")
    require(len(goal_flags(result["final"])) == len(task["goals"]), "Goal count differs from declared contract")
    require(result["success"] == complete(result["final"]), "Success does not match physical final state")
    infrastructure=(folder/"infrastructure-error.json").is_file()
    require((result["decisions"] and result["decisions"][0]["tick"] == 0) or infrastructure,
            "Missing initial robot choice without an infrastructure receipt")
    if policy == "qwen":
        history = []
        for index, decision in enumerate(result["decisions"], 1):
            path = folder/f"round-{index:02d}"/"observation.json"
            obs = read(path)
            model = verify_request(path)
            require(obs["goal"] == design["goal"] and obs["options"] == design["options"] and obs["previous"] == history,
                    "Changed public goal/menu or fabricated own history")
            require(model["action"] == decision["action"] and model["frame_ticks"] == decision["frame_ticks"],
                    "Native action or observation time differs from actual Qwen output")
            history.append(f"{decision['action'] or 'INVALID_MODEL_OUTPUT'}: {decision['result']}")
        require(len(list(folder.glob("round-*/decision.json"))) == len(result["decisions"]), "Unexecuted model decisions present")
    optimum = transport_lower_bound(task,result["initial"])
    actions = result.get("actions", [])
    # Native events, including both partners, must prove the bound was attained.
    successful = [a for a in actions if (a.get("success") is True or a.get("result") == "Successful execution!") and
                  a.get("action", "").split()[0] in {"MOVE", "PACK", "PLACE"}]
    attempts = [a for a in [*actions, *result.get("pending_actions", [])]
                if a.get("action", "").split()[0] in {"MOVE", "PACK", "PLACE"}]
    optimum.update(observed_successful_transfers=len(successful), observed_transfer_attempts=len(attempts),
                   bound_attained=bool(actions) and result["success"] and
                       len(attempts)==len(successful)==optimum["lower_bound"])
    audit = dict(episode_id=str(task["episode_id"]), mode=policy, strict_success=complete(result["final"]),
        disposition="infrastructure_error" if infrastructure else "success" if complete(result["final"]) else "goal_incomplete",
        final_goals=sum(goal_flags(result["final"])), total_goals=len(task["goals"]),
        choices=len(result["decisions"]), ticks=result["ticks"], status=result["status"],
        actor_and_order_free=True, reference_optimality=optimum,
        media=media_audit(folder/"native.mp4",960,806,10,result["ticks"],2),
        actor_media=media_audit(folder/"actors.mp4",768,288,5,result["ticks"],4),
        actual_model_requests_verified=len(result["decisions"]) if policy=="qwen" else 0)
    save(folder/"native-audit.json",audit)
    return audit


def source_hashes():
    paths = [SOURCE/"episodes.json.gz", SOURCE/"manifest.json", SOURCE/"public.json", ASSETS/"manifest.json"]
    paths += [ROOT/"scripts"/name for name in ("run_household_state.py", "probe_household_state_qwen.py",
        "state_benchmark_contract.py", "state_observation_image.py", "hri_state_rpc.py", "state_native_worker.py",
        "state_native_runtime.py", "state_native_initialize.py", "build_household_state.py", "state_household_design.py",
        "hri_house_birdview.py", "hri_themed_actor_camera.py", "household_long_qwen.py",
        "check_household_state_assets.py")]
    # Pin actual asset bytes and visual caption dependencies, not just their
    # manifest. The independent asset checker can reproduce this inventory.
    paths += [ROOT/"scenarios/household-hard/birdview/projection.json",
              Path("/home1/irteam/humangaze/assets/fonts/pagen_noto_kr/NotoSansKR-Regular.otf")]
    result={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):digest(p) for p in paths}
    for p in (ROOT/"data/hri-household-state/metadata").rglob("*"):
        if p.is_file():
            result[str(p.relative_to(ROOT))]=digest(p)
    for path, expected in asset_file_hashes().items():
        result[path]=expected
    return result


def asset_file_hashes():
    """Read the independently recorded physical asset inventory."""
    from check_household_state_assets import inventory
    return inventory()["actual_file_sha256"]


def frozen_references(run, tasks, designs):
    refs, audits = {}, []
    for task in tasks:
        eid = str(task["episode_id"])
        folder = run/"reference"/eid
        require(read(folder/"frozen-task.json")==task and read(folder/"frozen-design.json")==designs[eid],
                "Reference contract changed")
        require(read(folder/"native-setup.json")["source_sha256"]==source_hashes(),
                "Reference was collected with a different runtime, dataset or model policy")
        audit = validate(folder,task,designs[eid],"reference")
        require(audit["strict_success"], f"Reference {eid} did not reach its full final state")
        audits.append(audit)
        refs[eid] = {name:digest(folder/name) for name in ("initial.json", "native-result.json", "native-physics.json.gz",
            "native.mp4", "actors.mp4", "native-requests.jsonl", "native-setup.json")}
    return dict(source_hashes=source_hashes(),references=refs),audits


def run_task(run, task, design, sha, policy, gpu, ports):
    eid = str(task["episode_id"])
    folder = run/"reference"/eid if policy=="reference" else run/eid
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/".native.lock").open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        for name,value in (("frozen-task.json",task),("frozen-design.json",design)):
            if (folder/name).exists():
                require(read(folder/name)==value, "Archive prior preparation before changing its contract")
            else:
                save(folder/name,value)
        if not (folder/"native-result.json").exists():
            models,server_checks=None,[]
            if policy=="qwen":
                models=[]
                for port in ports:
                    try:
                        models.append(StateQwen(port))
                        server_checks.append(dict(port=port,status="ready"))
                    except Exception as error:
                        server_checks.append(dict(port=port,status="unavailable",error=str(error)))
                save(folder/"inference-server-checks.json",server_checks)
                require(models,"No matching Qwen endpoint is available; no native trial was started")
            rollout(folder,task,design,sha,policy,gpu,models,run/"reference"/eid if policy=="qwen" else None)
        audit = validate(folder,task,design,policy)
        if policy=="reference":
            require(audit["strict_success"], f"Reference {eid} failed; inspect {folder}")
        return audit


def verify_pairing(run, tasks):
    rows=[]
    for task in tasks:
        eid=str(task["episode_id"])
        ref,model=run/"reference"/eid,run/eid
        if not (model/"native-result.json").is_file():
            continue
        same=read(ref/"initial.json")==read(model/"initial.json")
        cameras={name:digest(ref/name/"000000.jpg")==digest(model/name/"000000.jpg")
                 for name in ("camera","actors-camera")}
        require(same and all(cameras.values()),"Physical reset or synchronized initial views differ")
        rows.append(dict(episode_id=eid,same_initial_native_state=same,initial_camera_bytes_match=cameras,
                         human_policy_identical=read(ref/"frozen-task.json")["human_plan"]==
                                               read(model/"frozen-task.json")["human_plan"]))
    save(run/"paired-start-audit.json",rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("reference","freeze","evaluate","verify"))
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--ids",nargs="+")
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--ports",type=int,nargs="+",default=list(PORTS))
    args=parser.parse_args()
    deploy_worker()
    source=read(SOURCE/"manifest.json")
    designs={str(d["episode_id"]):d for d in read(SOURCE/"public.json")["scenarios"]}
    tasks=sorted(source["scenarios"],key=lambda t:str(t["episode_id"]))
    require({str(t["episode_id"]) for t in tasks}==CASES==set(designs),"Expected five state-completion scenarios")
    require(digest(SOURCE/"episodes.json.gz")==source["dataset_sha256"],"Native dataset differs from manifest")
    require(1<=args.jobs<=4,"Use one to four native workers")
    run=args.run.resolve();run.mkdir(parents=True,exist_ok=True)
    selected=[t for t in tasks if not args.ids or str(t["episode_id"]) in args.ids]
    if args.phase in {"freeze","evaluate","verify"}:
        frozen,audits=frozen_references(run,tasks,designs)
        lock=run/"reference-lock.json"
        if args.phase=="freeze":
            require(not list(run.glob("95*/round-*/decision.json")),"References must be frozen before Qwen runs")
            if lock.exists():
                require(read(lock)["frozen"]==frozen,"Existing reference lock differs")
            else:
                save(lock,dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),frozen=frozen))
            save(run/"reference-audit.json",audits)
            print("Frozen five physically successful references before Qwen inference.",flush=True)
            return
        require(lock.exists() and read(lock)["frozen"]==frozen,"Reference or runtime changed after freezing")
    if args.phase=="verify":
        rows=[validate(run/str(t["episode_id"]),t,designs[str(t["episode_id"])],"qwen") for t in tasks]
    else:
        policy="reference" if args.phase=="reference" else "qwen"
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures=[]
            for index,task in enumerate(selected):
                ports=args.ports[index%len(args.ports):]+args.ports[:index%len(args.ports)]
                futures.append(pool.submit(run_task,run,task,designs[str(task["episode_id"])],source["dataset_sha256"],policy,index%4,ports))
            rows=[f.result() for f in as_completed(futures)]
    save(run/("reference-audit.json" if args.phase=="reference" else "native-audit.json"),sorted(rows,key=lambda r:r["episode_id"]))
    if args.phase in {"evaluate","verify"}:
        verify_pairing(run,tasks)
    print("Complete:",sum(r["strict_success"] for r in rows),"/",len(rows),"successful",flush=True)


if __name__=="__main__":
    main()
