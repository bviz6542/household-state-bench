"""Recompute all eight measures from public, reduced pilot records on CPU."""
import argparse
import collections
import csv
import json
from pathlib import Path

from predicates import classify, et, move, obj, tasks, terminal, waits, when, who

ROOT = Path(__file__).resolve().parent
LABELS = ("Qwen 27B", "Kimi-VL", "GPT-6 Astra")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def controller(variant):
    return LABELS[{"qwen": 0, "kimi": 1, "astra": 2}[variant.split("_")[0]]]


def placements(task, events, workflow):
    """Require native evidence and use the earlier release time for exercise."""
    moves = []
    for event in events:
        completed = move(task, event)
        if completed:
            actor, item, target = completed
            check(actor in ("robot", "human"), (task, item))
            moves.append(dict(actor=actor, object=item, to=target, t_s=when(event)))
    if task in ("family", "exercise"):
        key = "private_actual_sequence.json" if task == "family" else "private_workflow_audit.json"
        releases = collections.defaultdict(collections.deque)
        for e in workflow[key]["events"]:
            if et(e) in ("transport_release_ack", "transport_release_acknowledged"):
                releases[who(e), obj(e)].append(e)
        for m in moves:
            ack = releases[m["actor"], m["object"]].popleft()
            if task == "exercise":
                t = round(ack["native_seconds"], 4)
                check(t <= m["t_s"] + 0.0001, "Release after motion completion")
                m["t_s"] = t
        check(not any(releases.values()), "Unmatched releases")
    return moves


def response(window, decisions):
    """Use the reviewed interval and acceptable command set, never its stored answer."""
    if not window["first_index"]:
        check(window["status"] == "budget before cue", "Missing review interval")
        return "", "budget before cue", ""
    start, end = int(window["first_index"]), int(window["through_index"])
    check(0 <= start <= end < len(decisions), "Invalid review bounds")
    check(decisions[start]["t_s"] == float(window["start_s"]), "Cue clock mismatch")
    options = set(window["acceptable"].split("|"))
    eligible = decisions[start:end + 1]
    check(not any(x["continuation"] for x in eligible), "Review includes a WAIT continuation")
    for delay, d in enumerate(eligible):
        if d["accepted"] and not any(d["flags"]) and d["command"] in options:
            return str(delay), "responded", str(delay + 1)
    return "", "unobserved", str(len(eligible))


def score(record, window):
    task, variant = record["task"], record["variant"]
    name = controller(variant)
    workflow, frames = record["workflow"], record["frames"]
    events, decisions = record["events"], record["decisions"]
    status, success, completion = terminal(task, workflow)
    check(status == "complete" and abs(completion - frames[-1][1]) < .11, (task, name))
    moves = placements(task, events, workflow)
    actors = collections.Counter(m["actor"] for m in moves)
    wait_s, spans = waits(task, variant, workflow.get("events.json", events),
                          frames, frames[-1][1], {}, status, workflow)
    check(wait_s is not None, ("Unresolved waiting interval", spans))
    for d in decisions:
        d["flags"] = classify(task, d["t_s"], d["command"], d["detail"], moves,
                              events, d["accepted"])[:3] if not d["invalid"] else (False,) * 3
    counts = [sum(d["flags"][i] for d in decisions) for i in range(3)]
    delay, cue, reviewed = response(window, decisions)
    return dict(activity=task, controller=name, success=success, completion_s=completion,
                human_moves=actors["human"], workflow_wait_s=wait_s, redundant=counts[0],
                premature=counts[1], conflict=counts[2], delay_at_cue=delay, cue_status=cue,
                reviewed_choices=reviewed, robot_moves=actors["robot"],
                decisions=sum(not d["continuation"] for d in decisions))


def verify():
    windows = {(x["activity"], x["controller"]): x for x in rows("transitions.csv")}
    expected = rows("episodes.csv")
    keys = [(task, label) for task in tasks for label in LABELS]
    check(list(windows) == keys and len(expected) == len(keys), "Expected five tasks x three VLMs")
    found = {}
    for file in sorted((ROOT / "records").glob("*.json")):
        item = json.loads(file.read_bytes())
        key = item["task"], controller(item["variant"])
        check(key not in found, ("Duplicate condition", key))
        found[key] = score(item, windows[key])
    check(set(keys) == set(found), "Missing condition")
    for key, original in zip(keys, expected):
        for field, value in found[key].items():
            actual = original[field]
            ok = float(actual) == value if isinstance(value, (float, int)) else actual == value
            check(ok, (key, field, actual, value))
    return [found[k] for k in keys]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write a new CSV without overwriting existing files")
    options = parser.parse_args()
    result = verify()
    if options.out:
        with options.out.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)
    print("Verified all 15 rows:", dict(collections.Counter(x["cue_status"] for x in result)))
