"""Publish the fixed goals and transport vocabulary for the original household handoff tasks."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scenarios/household-hard"
OUTPUT = ROOT / "scenarios/household-hard-visual"
ACTOR = {"human": "the resident", "robot": "Spot"}


def slug(label):
    label = re.sub(r"^(?:the|a|an) ", "", label)
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def join_conditions(parts):
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return " and ".join(parts)
    return ", ".join(parts[:-1]) + ", and " + parts[-1]


def public_goal(case, definitions):
    stages = {s["id"]: s for s in case["stages"]}

    def observation_clause(sid):
        s = stages[sid]
        return f'{ACTOR[s["agent"]]} has placed the {definitions[s["goal_index"]]["object_en"]} on {s["destination_en"]}'

    lines = [
        "The shared goal is to leave each item in its final location with both partners' hands empty. "
        "A handoff requires one partner to put the item down on the specified surface and the other partner to pick it up from that same surface. "
        "The placement agreements below are grouped by item. Independent jobs can overlap.",
    ]
    grouped = defaultdict(list)
    for s in case["stages"]:
        grouped[s["goal_index"]].append(s)
    for idx in sorted(grouped, key=lambda i: definitions[i]["object_en"]):
        sentences = []
        for s in grouped[idx]:
            actor = ACTOR[s["agent"]]
            actor = actor[0].upper() + actor[1:]
            item = definitions[idx]["object_en"]
            kind = "final placement" if s["final"] else "handoff placement"
            text = f'{actor} is responsible for the {kind} of the {item} on {s["destination_en"]}'
            if s["requires"]:
                text += " only after " + join_conditions([observation_clause(x) for x in s["requires"]])
            sentences.append(text + ".")
        lines.append(" ".join(sentences))
    return "\n".join(lines)


def build_case(case):
    objects = {g["index"]: g for g in case["goals"]}
    stages = case["stages"]
    dest_steps = defaultdict(list)
    item_dest = {}
    depth = {}
    for s in stages:
        place = s["destination_en"]
        dest_steps[place].append(s)
        key = s["goal_index"], place
        if key in item_dest:
            raise ValueError(f'Duplicate placement of an item in {case["episode_id"]}: {key}')
        item_dest[key] = s
        depth[s["id"]] = 1 + max((depth[r] for r in s["requires"]), default=0)
    # Sibling physical primitives must not depend on the current location of the item,
    # the official role assignment, previously executed jobs or stage eligibility.
    options, commands = {}, {}
    for i in sorted(objects, key=lambda j: objects[j]["object_en"]):
        name = objects[i]["object_en"]
        for dest in sorted(dest_steps, key=slug):
            candidates = dest_steps[dest]
            if len({tuple(s["destination_handles"]) for s in candidates}) != 1:
                raise ValueError(f'Ambiguous destination {dest} in {case["episode_id"]}')
            matching = item_dest.get((i, dest))
            nominal = matching or min(candidates, key=lambda s: (objects[s["goal_index"]]["object_en"], s["id"]))
            aid = f"move_{slug(name)}_to_{slug(dest)}"
            label = f"Move the {name} to {dest}"
            if aid in commands or label in options:
                raise ValueError(f"Duplicate option {label}")
            options[label] = aid
            commands[aid] = {
                "goal_index": i, "stage_id": matching["id"] if matching else None,
                "destination_stage_id": nominal["id"], "destination_en": dest,
                "destination_node": nominal["destination_nodes"][0],
                "destination_nodes": nominal["destination_nodes"], "destination_handles": nominal["destination_handles"],
            }
    options.update(Wait="wait", Finish="done")
    assert len(commands) == len(objects)*len(dest_steps)
    assert sum(x["stage_id"] is not None for x in commands.values()) == len(stages)
    handoffs = sum(1 for s in stages if not s["final"])
    return {
        "episode_id": case["episode_id"], "title_ko": case["title_ko"], "seed": case["seed"],
        "goal": public_goal(case, objects), "options": options, "commands": commands,
        "complexity": {
            "objects": len(objects), "placements":len(stages), "surface_handoffs":handoffs,
            "human_placements": sum(s["agent"]=="human" for s in stages),
            "robot_placements": sum(s["agent"]=="robot" for s in stages),
            "direct_prerequisite_links":sum(len(s["requires"]) for s in stages),
            "longest_precedence_chain":max(depth.values()), "distinct_destinations":len(dest_steps),
            "fixed_transport_choices":len(commands), "task_declared_transports":len(stages),
        },
    }


def main():
    original = json.loads((SOURCE/"manifest.json").read_text())
    episode_hash = sha256((SOURCE/"episodes.json.gz").read_bytes()).hexdigest()
    if episode_hash != original["dataset_sha256"]:
        raise ValueError("The archived native episode dataset has changed")
    cases = [build_case(c) for c in original["scenarios"]]
    data = {
        "scene_id": original["scene_id"], "native_dataset": "../household-hard/episodes.json.gz",
        "native_manifest": "../household-hard/manifest.json", "dataset_sha256":episode_hash,
        "public_fields":["goal","options"], "scenarios":cases,
    }
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT/"manifest.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    print("episodes",len(cases),"stage placements",sum(c["complexity"]["placements"] for c in cases))


if __name__ == "__main__":
    main()
