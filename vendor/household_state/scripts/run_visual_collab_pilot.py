"""Execute two goal-only, clean-camera household trials and matched idle controls in Habitat."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from prepare_hri_native import ROOT, WORKER, link, write_if_changed
from prepare_hri_long_native import ASSETS, install_worker
from replay_hri_household_bird import receive


GOAL = "The tray and the book should both end up on the guest bedroom table."
RUN = ROOT / "runs/hri-visual-collab-qwen27b"
EP = "9201"
SEED = 2026112904
NAMES = ["tray", "book"]
CAP = 6
DEADLINE = 2000


def save(path, value):
    write_if_changed(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def setup():
    base = ROOT / "data/hri-hard/bird-runtime"
    deploy = ROOT / "data/hri-visual-collab/runtime"
    install_worker(deploy, ROOT/"scripts/hri_visual_goal_worker.patch", base/WORKER)
    for name in ("hri_hard_stages.py", "hri_hard_human.py", "hri_house_birdview.py"):
        link(deploy/name, ROOT/"scripts"/name)
    source = ROOT/"scenarios/household-hard"
    cases = json.loads((source/"manifest.json").read_text())["scenarios"]
    original = next(c for c in cases if c["episode_id"] == "9104")
    with gzip.open(source/"episodes.json.gz","rt") as f:
        suite = json.load(f)
    ep = next(c for c in suite["episodes"] if c["episode_id"] == "9104")
    suite["episodes"] = [ep]
    indices = [next(g["index"] for g in original["goals"] if g["object_en"] == name) for name in NAMES]
    spec = next(g for g in original["stages"] if g["goal_index"] == indices[0] and g["final"])
    target = spec["destination_handles"][spec["destination_nodes"].index("table_22")]
    # Both arms share the same bytes, goal, starting poses, two objects, table, and seed.
    ep["episode_id"] = EP
    ep["instruction"] = GOAL
    ep["rigid_objs"] = [ep["rigid_objs"][i] for i in indices]
    ep["evaluation_propositions"] = [ep["evaluation_propositions"][i] for i in indices]
    ep["info"]["initial_state"] = [ep["info"]["initial_state"][i] for i in indices]
    ep["name_to_receptacle"] = {g["args"]["object_handles"][0]:ep["name_to_receptacle"][g["args"]["object_handles"][0]] for g in ep["evaluation_propositions"]}
    for prop in ep["evaluation_propositions"]:
        prop["args"]["receptacle_handles"] = [target]
    ep["evaluation_constraints"][0]["args"]["n_propositions"] = 2
    ep["evaluation_constraints"][1]["args"]["proposition_indices"] = [0,1]
    dataset=RUN/"episode.json.gz"
    RUN.mkdir(parents=True,exist_ok=True)
    packed = gzip.compress(json.dumps(suite,separators=(",",":")).encode(),mtime=0)
    write_if_changed(dataset,packed)
    common = {"episode_id":EP,"goal_count":2,"dataset_sha256":hashlib.sha256(packed).hexdigest()}
    stages = [{"id":name,"goal_index":i,"requires":[],"final":True,"destination_handles":[target],
               "destination_nodes":["table_22"],"destination_en":"the guest bedroom table"} for i,name in enumerate(NAMES)]
    save(RUN/"design.json",{"goal":GOAL,"native_episode":EP,"scene":"102817140","dataset_sha256":common["dataset_sha256"],
         "source":"household-hard/9104","seed":SEED,"object_order":NAMES,"goal_table":"table_22",
         "initial_furniture":{name:original["goals"][i]["initial_support"] for name,i in zip(NAMES,indices)},
         "decision_cap":CAP,"deadline_ticks":DEADLINE,"camera":{"width":960,"height":806,"video_sample_ticks":2,"fps":10},
         "initial_intervention":"Spot remains still until the first matched decision point; resident chooses one of the two objects.",
         "grounding":"Both object-to-table macros resolve by privileged native object handle; no locations, handles, annotations, episode labels or human actions in the model observations.",
         "native_worker_patch_sha256":hashlib.sha256((ROOT/"scripts/hri_visual_goal_worker.patch").read_bytes()).hexdigest()})
    return deploy,dataset,common,stages


def request(worker, message):
    worker.stdin.write((json.dumps(message)+"\n").encode())
    worker.stdin.flush()
    return receive(worker)


def await_decision(path, timeout=360):
    limit=time.monotonic()+timeout
    while not path.is_file():
        if time.monotonic()>limit:
            raise TimeoutError(f"Missing model output {path}")
        time.sleep(.4)
    return json.loads(path.read_text())


def matched_first_ticks():
    intervals = {}
    for name in NAMES:
        r=await_decision(RUN/("idle-"+name)/"native-result.json")
        release=next(e for e in r["releases"] if e["uid"]==1 and e["credited_stages"]==[name])
        intervals[name]=[release["pickup_tick"],release["t"]]
    start=max(a for a,_ in intervals.values())
    end=min(b for _,b in intervals.values())
    shared=((start+30+9)//10)*10
    if shared < end:
        chosen={n:shared for n in NAMES}
    else:
        chosen={n:((a+30+9)//10)*10 for n,(a,b) in intervals.items()}
    if not all(a <= chosen[n] < b for n,(a,b) in intervals.items()):
        raise ValueError(f"No informative first frames: {intervals}, {chosen}")
    save(RUN/"first-decision-timing.json",{"idle_pickup_to_release":intervals,"first_tick":chosen,
         "rule":"First common multiple of ten at least 30 ticks after both human pickups, if both still holding; otherwise individually match that pickup-relative phase."})
    return chosen


def trial(config, human, mode, decision_at, gpu):
    deploy,dataset,common,stages = config
    folder = RUN/({"idle":"idle-", "qwen":"human-", "reference":"reference-"}[mode]+human)
    folder.mkdir(exist_ok=True)
    camera=folder/"camera"
    case={**common,"stages":[{**s,"agent":"human" if s["id"]==human else "robot"} for s in stages],
          "human_goal_indices":[NAMES.index(human)],"human_stage_order":[human],"idle_control":mode=="idle"}
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HRI_EXECUTION_HOST=os.uname().nodename,HRI_LONG_CASE=json.dumps(case),
             HRI_BIRD_VIDEO=str(folder/"native.mp4"),HRI_BIRD_WIDTH="960",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",
             PYTHONHASHSEED="0",PYTHONDONTWRITEBYTECODE="1",PYTHONNOUSERSITE="1",
             __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    env.pop("PYTHONPATH",None); env.pop("PYTHONHOME",None)
    cmd=[str(ROOT/".env-hri/bin/python"),"-u","-m","tools.train_surface_reactive_skill_worker_v1","--dataset",str(dataset),
         "--episode-id",EP,"--assets",str(ASSETS),"--human-order","forward","--out",str(folder),"--seed",str(SEED),
         "--deadline",str(DEADLINE)]
    with (folder/"native.stderr.log").open("w") as err:
        p=subprocess.Popen(cmd,cwd=deploy,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err)
        try:
            ready=receive(p)
            if (folder/"shared-start.jpg").is_symlink() is False:
                (folder/"shared-start.jpg").symlink_to("camera/000000.jpg")
            save(folder/"initial.json",ready["initial_native_audit"])
            blocks={NAMES[b["proposition_index"]]:b for b in ready["block_catalog_for_audit_only"]}
            tick=0
            state=ready
            if mode!="idle" and decision_at is None:
                decision_at=matched_first_ticks()[human]
            records=[]
            history=[]
            def step(action,wait=None):
                msg={"cmd":"step","text":"Agent_0_Action: "+action}
                if wait is not None: msg["wait_ticks"]=wait
                return request(p,msg)
            while not state.get("done",False):
                if mode=="idle" or tick<decision_at:
                    state=step("Wait[]",120 if mode=="idle" else min(decision_at-tick,120))
                    tick=state["planner_view_for_audit_only"]["t"]
                    continue
                if len(records)>=CAP:
                    break
                rd=folder/f"round-{len(records)+1:02}"
                rd.mkdir(exist_ok=True)
                last=tick//10*10
                recent=[max(0,last-offset) for offset in (100,80,60,40,20,0)]
                obs={"goal":GOAL,"frames":[os.path.relpath(camera/f"{t:06}.jpg",rd) for t in recent],"previous":history}
                assert all((rd/f).is_file() for f in obs["frames"])
                if mode=="reference":
                    move="move_"+next(name for name in NAMES if name!=human) if not records else "wait"
                else:
                    observation_path=rd/"observation.json"
                    if observation_path.exists() and json.loads(observation_path.read_text())!=obs:
                        raise ValueError(f"{rd} already contains another observation; choose a fresh --run directory")
                    save(observation_path,obs)
                    decision=await_decision(rd/"decision.json")
                    expected=[hashlib.sha256((rd/f).read_bytes()).hexdigest() for f in obs["frames"]]
                    if expected!=decision["frame_sha256"]:
                        raise ValueError(f"The recorded decision does not match the current images in {rd}")
                    move=decision["action"]
                if move in ("move_book","move_tray"):
                    b=blocks[move[5:]]
                    command="Rearrange["+b["rearrange_argument"]+"]"
                elif move in ("wait","done"):
                    command={"wait":"Wait[]","done":"Done[]"}[move]
                elif move is None:
                    command="Wait[]"
                else:
                    raise ValueError(f"Invalid model action {move!r}")
                start=tick
                state=step(command)
                tick=state["planner_view_for_audit_only"]["t"]
                ev=state["event"]
                public_result="succeeded" if ev["response"]=="Successful execution!" else ("completed" if move in ("wait","done") else "failed")
                history=history+[f"{(move or 'unrecognized response, no command issued').replace('_',' ')}: {public_result}"]
                records.append(dict(tick=start,frame_ticks=recent,action=move,command=command,result=ev["response"],end_tick=tick))
                save(folder/"decisions.json",records)
                print(folder.name,records[-1],flush=True)
                if move=="done": break
            if mode!="idle" and not state.get("done",False):
                # A stopped decision policy leaves the human free to finish their physical work.
                while not state.get("done",False):
                    state=request(p,{"cmd":"step","text":"Agent_0_Action: Wait[]","commit_idle_tail":True})
            end=request(p,{"cmd":"finish","reason":"declared_done" if records and records[-1]["action"]=="done" else "decision_budget"})
            p.stdin.close()
            if p.wait(timeout=90): raise RuntimeError("Worker exited abnormally")
        finally:
            if p.poll() is None: p.kill();p.wait()
    r=end["result"]
    final=r["final_native_audit"]
    outcome=[bool(flag["raw_satisfied"]) for flag in final["native_goal_flags"]]
    tracks=[]
    grasps=[]
    prior=[None,None]
    for snapshot in [r["initial_native_audit"],*r["native_tick_trace"],final]:
        if snapshot["t"]%4==0 and (not tracks or tracks[-1][0]!=snapshot["t"]):
            tracks.append([snapshot["t"],*[[a["base_position"][i] for i in (0,2)] for a in snapshot["agents"]]])
        for i,a in enumerate(snapshot["agents"]):
            if prior[i]!=a["held_object_handle"]:
                grasps.append({"t":snapshot["t"],"uid":i,"before":prior[i],"after":a["held_object_handle"]})
                prior[i]=a["held_object_handle"]
    save(folder/"tracks.json",tracks)
    results={"status":r["stop_reason"],"ticks":r["steps"],"dataset_sha256":common["dataset_sha256"],"seed":SEED,
             "human":human,"mode":mode,"decisions":records,"initial":r["initial_native_audit"],"final":final,"grasps":grasps,
             "releases":r["stage_release_events"],"stages":r["stage_status_for_audit_only"],"objects":{k:b["object_handle"] for k,b in blocks.items()},
             "final_goals":dict(zip(NAMES,outcome)),"both_objects_on_table":all(outcome),"all_released":r["all_released"],
             "video_frames":end["bird_frame_count"],"frames_per_second":10,"ticks_per_frame":2,"native_collaboration":r["collaboration_success"]}
    save(folder/"native-result.json",results)
    print(folder.name,"finished",results["final_goals"],results["ticks"],grasps,flush=True)
    return results


def main():
    global RUN
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--mode",choices=("idle","qwen","reference"),required=True)
    a.add_argument("--tick-tray",type=int)
    a.add_argument("--tick-book",type=int)
    a.add_argument("--run",type=Path,default=RUN)
    a.add_argument("--gpus",type=int,nargs=2,default=[0,1],metavar=("TRAY","BOOK"))
    args=a.parse_args()
    RUN=args.run.resolve()
    cfg=setup()
    with ThreadPoolExecutor(max_workers=2) as pool:
        fs=[pool.submit(trial,cfg,h,args.mode,t,g) for h,t,g in (("tray",args.tick_tray,args.gpus[0]),("book",args.tick_book,args.gpus[1]))]
        for f in fs: f.result()


if __name__=="__main__": main()
