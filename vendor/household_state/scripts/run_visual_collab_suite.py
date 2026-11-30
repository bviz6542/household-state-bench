"""Run paired Habitat household trials from the authored visual-cooperation manifest."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
import traceback

from PIL import Image, ImageStat

from prepare_hri_native import ROOT, WORKER, link
from prepare_hri_long_native import ASSETS, install_worker
from replay_hri_household_bird import receive
from run_visual_collab_pilot import await_decision, save

SOURCE = ROOT / "scenarios/visual-collab"
RUN = ROOT / "runs/hri-visual-collab-10-qwen27b"
PILOT = ROOT / "runs/hri-visual-collab-qwen27b"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def deploy_worker():
    deploy = ROOT / "data/hri-visual-collab/suite-runtime"
    install_worker(deploy, ROOT/"scripts/hri_visual_suite_worker.patch", ROOT/"data/hri-visual-collab/runtime"/WORKER)
    for file in ("hri_hard_human.py", "hri_hard_stages.py", "hri_house_birdview.py"):
        link(deploy/file, ROOT/"scripts"/file)
    return deploy


def physical(snapshot):
    return all(f["raw_satisfied"] for f in snapshot["native_goal_flags"]) and all(
        not a["is_grasped"] and a["held_object_id"] is None for a in snapshot["agents"])


def choose_first_ticks(root, scene):
    windows = {}
    for variant in scene["variants"]:
        first = variant["human_objects"][0]
        result = read(root/("idle-"+first)/"native-result.json")
        pickup = next((r for r in result["releases"] if r["uid"] == 1 and r.get("pickup_tick") is not None
                       and r["object_handle"] == result["objects"][first]), None)
        if not pickup:
            raise ValueError(f'{scene["id"]} idle human failed to transport {first}')
        windows[first] = [pickup["pickup_tick"], pickup["t"]]
    latest_start = max(p[0] for p in windows.values())
    earliest_end = min(p[1] for p in windows.values())
    common = (latest_start+39)//10*10
    if common < earliest_end:
        chosen = dict.fromkeys(windows,common)
    else:
        chosen = {name:min((start+39)//10*10,(end-1)//10*10) for name,(start,end) in windows.items()}
    if not all(start <= chosen[name] < end and chosen[name] >= 100 for name,(start,end) in windows.items()):
        raise ValueError(f"No useful visual carrying interval {windows}")
    save(root/"first-decision-timing.json", {"idle_pickup_to_release":windows,"first_tick":chosen,
         "shared_tick":len(set(chosen.values()))==1,
         "rule":"A common 10-tick frame at least 30 ticks after both pickups when possible, otherwise pickup-relative phase."})
    return chosen


@contextmanager
def worker(deploy, dataset, root, spec, seed, deadline, gpu, assets=ASSETS):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HRI_EXECUTION_HOST=socket.gethostname(),HRI_LONG_CASE=json.dumps(spec),
             HRI_BIRD_VIDEO=str(root/"native.mp4"),HRI_BIRD_WIDTH="960",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
             PYTHONHASHSEED="0",PYTHONDONTWRITEBYTECODE="1",PYTHONNOUSERSITE="1",
             __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    for key in ("PYTHONPATH","PYTHONHOME"):
        env.pop(key,None)
    cmd=[str(ROOT/".env-hri/bin/python"),"-u","-m","tools.train_surface_reactive_skill_worker_v1","--dataset",str(dataset),
         "--episode-id",spec["episode_id"],"--assets",str(assets),"--human-order","forward","--out",str(root),
         "--seed",str(seed),"--deadline",str(deadline)]
    with (root/"native.stderr.log").open("w") as err, (root/"native-requests.jsonl").open("w") as wire:
        proc=subprocess.Popen(cmd,cwd=deploy,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err)
        def rpc(msg=None):
            if msg is not None:
                line=json.dumps(msg,ensure_ascii=False)+"\n"
                wire.write(line); wire.flush()
                proc.stdin.write(line.encode()); proc.stdin.flush()
            timer=threading.Timer(210,proc.kill)
            timer.daemon=True;timer.start()
            try:
                return receive(proc)
            finally:
                timer.cancel()
        try:
            yield rpc
            proc.stdin.close()
            if proc.wait(timeout=45):
                raise RuntimeError(f"Native worker exited {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.kill();proc.wait()


def native_rollout(design, variant, mode, folder, dataset, dataset_hash, deploy, gpu, decision_at, cap, deadline):
    objects=design["objects"]
    names=[o["name"] for o in objects]
    human_names=variant["human_objects"]
    stages=[{"id":o["name"],"goal_index":i,"requires":[],"final":True,
             "destination_handles":[o["target_handle"]],"destination_nodes":[o["target_node"]],
             "destination_en":o["destination_en"],"agent":"human" if o["name"] in human_names else "robot"}
             for i,o in enumerate(objects)]
    spec={"episode_id":design["episode_id"],"goal_count":len(names),"dataset_sha256":dataset_hash,"stages":stages,
          "human_goal_indices":[names.index(k) for k in human_names],"human_stage_order":human_names,"idle_control":mode=="idle"}
    options={o.get("option",f'Move the {o["en"]} to {o["destination_en"]}'): "move_"+o["name"] for o in objects}
    options.update({"Wait":"wait","Finish":"done"})
    camera=folder/"camera"
    records=[]
    history=[]
    with worker(deploy,dataset,folder,spec,design["seed"],deadline,gpu) as rpc:
        state=rpc()
        photo=camera/"000000.jpg"
        with Image.open(photo) as image:
            lum=ImageStat.Stat(image.convert("L")).mean[0]
            if image.size!=(960,806) or lum<43:
                raise RuntimeError(f"Invalid native renderer on GPU {gpu}: brightness {lum:.2f} dimensions {image.size}")
        link(folder/"shared-start.jpg",photo)
        initial=state["initial_native_audit"]
        save(folder/"initial.json",initial)
        save(folder/"native-setup.json",{"gpu":gpu,"dataset_sha256":dataset_hash,"worker_sha256":digest(deploy/WORKER),
             "reset_sha256":digest(photo),"reset_luminance":lum,"human_script":human_names,"seed":design["seed"],
             "cap":cap,"deadline":deadline,"mode":mode})
        blocks={names[b["proposition_index"]]:b for b in state["block_catalog_for_audit_only"]}
        tick=0
        while not state.get("done",False):
            if mode=="idle" or tick<decision_at:
                wait_ticks=120 if mode=="idle" else min(120,decision_at-tick)
                state=rpc({"cmd":"step","text":"Agent_0_Action: Wait[]","wait_ticks":wait_ticks})
                tick=int(state["planner_view_for_audit_only"]["t"])
                continue
            if len(records)>=cap:
                break
            latest=tick//10*10
            recent=[latest-i for i in (100,80,60,40,20,0)]
            rd=folder/f"round-{len(records)+1:02}"
            rd.mkdir(exist_ok=True)
            live=state["planner_view_for_audit_only"]
            on_target={names[b["proposition_index"]]:bool(b["raw_satisfied"]) for b in live["blocks"]}
            if mode=="reference":
                remaining=[n for n in names if n not in human_names and not on_target[n]]
                # Retry physical failures fairly across the uncompleted robot work.
                attempt={n:sum(r["action"]=="move_"+n for r in records) for n in remaining}
                move="move_"+min(remaining,key=attempt.get) if remaining else "wait"
            else:
                obs={"goal":design["goal"],"frames":[os.path.relpath(camera/f"{t:06}.jpg",rd) for t in recent],
                     "previous":list(history),"options":options}
                if not all((rd/f).is_file() for f in obs["frames"]):
                    raise ValueError(f"Missing camera frames {rd} {recent}")
                if (rd/"observation.json").exists() and read(rd/"observation.json")!=obs:
                    raise ValueError(f"Existing observation differs from deterministic replay at {rd}")
                save(rd/"observation.json",obs)
                decision=await_decision(rd/"decision.json",timeout=420)
                if decision["frame_sha256"]!=[digest(rd/f) for f in obs["frames"]]:
                    raise ValueError(f"Decision photographed a different rollout at {rd}")
                move=decision["action"]
                if move is not None and move not in options.values():
                    raise ValueError(f"Unknown model action {move}")
            if move and move.startswith("move_"):
                command="Rearrange["+blocks[move[5:]]["rearrange_argument"]+"]"
            else:
                command="Done[]" if move=="done" else "Wait[]"
            start=tick
            state=rpc({"cmd":"step","text":"Agent_0_Action: "+command})
            tick=int(state["planner_view_for_audit_only"]["t"])
            response=state["event"]["response"]
            public="succeeded" if response=="Successful execution!" else ("completed" if move in ("wait","done") else "failed")
            history.append((move or "unrecognized response").replace("_"," ")+": "+public)
            records.append({"tick":start,"end_tick":tick,"frame_ticks":recent,"action":move,"command":command,
                 "result":response,"physical_goal_at_choice":on_target,"native_human_active_block":live["human_active_block_id"],
                 "observed_human_held_id":live["agents"][1]["held_object_id"]})
            save(folder/"decisions.json",records)
            if move=="done": break
        while not state.get("done",False):
            state=rpc({"cmd":"step","text":"Agent_0_Action: Wait[]","commit_idle_tail":True})
        end=rpc({"cmd":"finish","reason":"declared_done" if records and records[-1]["action"]=="done" else "decision_budget"})
    result=end["result"]
    final=result["final_native_audit"]
    trace=[initial,*result["native_tick_trace"],final]
    tracks=[]; grasps=[]; hands=[None,None]
    for snap in trace:
        if snap["t"]%4==0 and (not tracks or tracks[-1][0]!=snap["t"]):
            tracks.append([snap["t"],*[[a["base_position"][i] for i in (0,2)] for a in snap["agents"]]])
        for uid,agent in enumerate(snap["agents"]):
            after=agent["held_object_handle"]
            if after!=hands[uid]:
                grasps.append({"t":snap["t"],"uid":uid,"before":hands[uid],"after":after})
                hands[uid]=after
    goals=dict(zip(names,[bool(f["raw_satisfied"]) for f in final["native_goal_flags"]]))
    save(folder/"tracks.json",tracks)
    save(folder/"native-result.json",{"status":result["stop_reason"],"ticks":result["steps"],
         "dataset_sha256":dataset_hash,"seed":design["seed"],"human":human_names[0],"human_objects":human_names,
         "mode":mode,"decisions":records,"initial":initial,"final":final,"grasps":grasps,
         "releases":result["stage_release_events"],"stages":result["stage_status_for_audit_only"],
         "objects":{n:b["object_handle"] for n,b in blocks.items()},"final_goals":goals,
         "all_goals_at_targets":all(goals.values()),"all_released":result["all_released"],
         "first_physical_success_tick":next((s["t"] for s in trace if physical(s)),None),
         "video_frames":end["bird_frame_count"],"frames_per_second":10,"ticks_per_frame":2,
         "native_collaboration":result["collaboration_success"]})
    return goals


def branch_name(mode,variant):
    return ("human" if mode=="qwen" else mode)+"-"+variant["human_objects"][0]


def run_job(job, gpu, context):
    scene,variant,mode=job
    run,dataset,sha,deploy=context
    case_root=run/scene["id"]
    branch=branch_name(mode,variant)
    folder=case_root/branch
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/".trial.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (folder/"native-result.json").is_file():
            d=read(folder/"native-result.json")
            if d["dataset_sha256"]!=sha: raise ValueError("Existing trial's dataset differs")
            return
        timing=0 if mode=="idle" else read(case_root/"first-decision-timing.json")["first_tick"][variant["human_objects"][0]]
        cap=6 if len(scene["objects"])==2 else 10
        deadline=3200 if len(scene["objects"])<=3 else 4200
        print(f'START {scene["id"]} {branch} GPU {gpu}',flush=True)
        goals=native_rollout(scene,variant,mode,folder,dataset,sha,deploy,gpu,timing,cap,deadline)
        print(f'END {scene["id"]} {branch} {goals}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--gpus",type=int,nargs="+",default=[0,1,2,3,0,1,2,3])
    parser.add_argument("--cases",nargs="+")
    parser.add_argument("--modes",nargs="+",choices=("idle","qwen","reference"),default=["idle","qwen","reference"])
    args=parser.parse_args()
    run=args.run.resolve();run.mkdir(parents=True,exist_ok=True)
    manifest=read(SOURCE/"manifest.json")
    dataset=SOURCE/"episodes.json.gz";sha=digest(dataset)
    assert sha==manifest["dataset_sha256"]
    selected=[s for s in manifest["scenarios"] if not args.cases or s["id"] in args.cases]
    if not selected: raise ValueError("No selected scenes")
    with gzip.open(dataset,"rt") as handle:
        rows={str(e["episode_id"]):e for e in json.load(handle)["episodes"]}
    for s in selected:
        assert rows[s["id"]]["instruction"]==s["goal"]
        if s["id"]=="9201":
            with gzip.open(PILOT/"episode.json.gz","rt") as f:
                assert json.load(f)["episodes"][0]==rows["9201"]
            link(run/"9201",PILOT)
        else:
            out=run/s["id"];out.mkdir(exist_ok=True)
            design_path=out/"design.json"
            if design_path.exists() and read(design_path)!=s:
                raise ValueError(f"{out} already contains another scenario design")
            for receipt in out.glob("*/native-result.json"):
                if read(receipt)["dataset_sha256"]!=sha:
                    raise ValueError(f"{receipt} records another dataset")
            save(design_path,s)
    deploy=deploy_worker()
    context=(run,dataset,sha,deploy)
    pending=[(s,v,mode) for s in selected if s["id"]!="9201" for mode in args.modes for v in s["variants"]
             if not (run/s["id"]/branch_name(mode,v)/"native-result.json").exists()]
    errors=[]
    def eligible(job):
        scene,_,mode=job
        if mode=="idle": return True
        root=run/scene["id"]
        if (root/"first-decision-timing.json").exists(): return True
        if not all((root/branch_name("idle",v)/"native-result.json").exists() for v in scene["variants"]): return False
        try:
            choose_first_ticks(root,scene)
        except Exception as err:
            raise ValueError(f'Cannot calibrate {scene["id"]}: {err}') from err
        return True
    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        active={};free=list(args.gpus)
        while pending or active:
            for job in pending[:]:
                if not free: break
                if not eligible(job): continue
                gpu=free.pop(0)
                active[pool.submit(run_job,job,gpu,context)]=(job,gpu)
                pending.remove(job)
            if not active:
                raise RuntimeError(f"Missing idle controls for pending cases {[(t[0]['id'],t[2]) for t in pending]}")
            finished,_=wait(active,return_when=FIRST_COMPLETED)
            for future in finished:
                job,gpu=active.pop(future);free.append(gpu)
                try: future.result()
                except Exception as err:
                    traceback.print_exc()
                    errors.append((job[0]["id"],branch_name(job[2],job[1]),str(err)))
                    print("ERROR",errors[-1],flush=True)
    if errors: raise RuntimeError(f"Failed native rollouts: {errors}")


if __name__=="__main__":
    main()
