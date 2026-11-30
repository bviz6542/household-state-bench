"""Independent recorded-state, geometry, source and transfer-count review."""
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def world_corners(row):
    low,high=np.array(row["local_aabb"],dtype=float)
    points=np.array(list(itertools.product(*zip(low,high))))
    matrix=np.array(row["transformation"],dtype=float)
    return points@matrix[:3,:3].T+matrix[:3,3]


def overlap(a,b):
    pa,pb=world_corners(a),world_corners(b)
    ra,rb=[np.array(r["transformation"],dtype=float)[:3,:3] for r in (a,b)]
    axes=[*ra.T,*rb.T]+[np.cross(x,y) for x in ra.T for y in rb.T]
    gaps=[]
    for axis in axes:
        norm=np.linalg.norm(axis)
        if norm<1e-6: continue
        axis=axis/norm; aa,bb=pa@axis,pb@axis
        gaps.append(float(max(bb.min()-aa.max(),aa.min()-bb.max())))
    return max(gaps)<-.001,max(gaps)


def state_review(task,state):
    objects={r["id"]:r for r in state["objects"]}
    bins={r["id"]:r for r in state["containers"]}
    bounds={r["id"]:np.array(r["interior_bounds"],dtype=float) for r in task["containers"]}
    flags=[]
    for goal in task["goals"]:
        kind=goal["relation"]
        if kind=="empty_hands":
            value=all(a["held_object_id"] is None for a in state["agents"])
        else:
            row=objects[goal["object_id"]]
            if kind=="on":
                value=goal["target_id"] in row["support_ids"] and row["container_id"] is None and row["held_by"] is None
            elif kind=="inside":
                value=row["container_id"]==goal["target_id"] and row["held_by"] is None
            elif kind=="contents_exact":
                value=sorted(bins[goal["object_id"]]["contents"])==sorted(goal["member_ids"])
            else: raise AssertionError(kind)
        flags.append(bool(value))
    assert flags==state["goal_flags"], f"Predicate mismatch at tick {state['t']}"
    inside=[]
    for cid,b in bins.items():
        actual=sorted(o["id"] for o in objects.values() if o["container_id"]==cid)
        assert actual==sorted(b["contents"]),f"Container registry mismatch: {cid}"
        inv=np.linalg.inv(np.array(objects[cid]["transformation"],dtype=float))
        local={}
        for oid in actual:
            points=world_corners(objects[oid]);p=points@inv[:3,:3].T+inv[:3,3]
            low,high=p.min(0),p.max(0)
            assert np.all(low>=bounds[cid][0]-.0061) and np.all(high<=bounds[cid][1]+.0061),f"Reported inside without bounding containment: {oid} in {cid}"
            assert objects[oid]["held_by"] is None
            local[oid]=(low,high)
            inside.append(dict(object_id=oid,container_id=cid,local_min=low.tolist(),local_max=high.tolist()))
        for a,b in itertools.combinations(actual,2):
            al,ah=local[a];bl,bh=local[b]
            penetration=np.minimum(ah,bh)-np.maximum(al,bl)
            assert not np.all(penetration>.001),f"Packed object bounding volumes overlap: {a}/{b} in {cid}"
    return dict(tick=state["t"],satisfied=sum(flags),predicates=len(flags),geometrically_contained_objects=inside)


def review_trial(folder):
    task=read(folder/"frozen-task.json")
    setup=read(folder/"native-setup.json")
    result=read(folder/"native-result.json")
    for name,want in setup["source_sha256"].items():
        assert sha(ROOT/name)==want,f"Bound source changed: {name}"
    initial,final=result["initial"],result["final"]
    assert initial==read(folder/"initial.json")
    checks=[state_review(task,initial),state_review(task,final)]
    for d in result["decisions"]:
        for tick in (d["tick"],d["end_tick"]):
            path=folder/"state-camera"/f"{tick:06d}.json"
            if path.is_file():checks.append(state_review(task,read(path)))
    expected_success=all(final["goal_flags"]) and all(a["held_object_id"] is None for a in final["agents"])
    assert result["success"]==expected_success
    assert not any(c["contents"] for c in initial["containers"]),"Lower-bound proof assumes empty initial bins"
    expected={g["object_id"] for g,flag in zip(task["goals"],initial["goal_flags"]) if g["relation"] in {"on","inside"} and not flag}
    transfers=[a for a in result.get("actions",[]) if a["action"].split()[0] in {"MOVE","PACK","PLACE"}]
    pending=[a for a in result.get("pending_actions",[]) if a["action"].split()[0] in {"MOVE","PACK","PLACE"}]
    successful=[a for a in transfers if a["result"]=="Successful execution!"]
    attained=expected_success and len(transfers)+len(pending)==len(successful)==len(expected)
    initial_overlaps=[]
    for a,b in itertools.combinations(initial["objects"],2):
        hit,gap=overlap(a,b)
        if hit:initial_overlaps.append(dict(object_a=a["id"],object_b=b["id"],minimum_axis_penetration=-gap))
    return dict(episode_id=task["episode_id"],mode=result["mode"],source_hashes_match=True,
        successful=expected_success,final_predicates=sum(final["goal_flags"]),checked_snapshots=len(checks),
        final_geometry=checks[1],initial_bounding_volume_overlaps=initial_overlaps,
        lower_bound=len(expected),successful_transfers=len(successful),transfer_attempts=len(transfers)+len(pending),
        unit_transfer_optimum_attained=attained,
        geometry_scope="Recomputed from recorded native transforms/local bounds/support IDs; no claim of independent mesh-contact or continuous-dynamics validation")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--mode",choices=("reference","qwen","both"),default="both")
    args=parser.parse_args()
    folders=[]
    if args.mode in {"reference","both"}: folders+=sorted((args.run/"reference").glob("95*"))
    if args.mode in {"qwen","both"}: folders+=sorted(args.run.glob("95*"))
    rows=[review_trial(p) for p in folders if (p/"native-result.json").is_file()]
    assert rows,"No completed trials to review"
    out=args.run/f"independent-{args.mode}-audit.json"
    out.write_text(json.dumps(dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),status="passed",trials=rows),ensure_ascii=False,indent=2)+"\n")
    print(f"Reviewed {len(rows)} completed trials; {sum(r['successful'] for r in rows)} successful; {sum(r['unit_transfer_optimum_attained'] for r in rows)} attain the unit-transfer lower bound.")


if __name__=="__main__":
    main()
