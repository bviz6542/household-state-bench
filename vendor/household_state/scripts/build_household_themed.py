"""Compile the five physical reference contracts and static public Qwen menus."""
from copy import deepcopy
import csv
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path

from build_household_hard_visual import build_case
from build_hri_long_tasks import ROOT, SCENE, TRAIN_SHA
from themed_household_design import CASES, COORDINATION_KO
from themed_household_objects import ITEMS

OUT = ROOT / "scenarios/household-themed"
ASSETS = ROOT / "data/hri-household-themed/assets"
METADATA = ROOT / "data/hri/data/hssd-partnr-ci/metadata"
# Contextual descriptions and the exact native support share the same geometry.
PLACES = {
    "kitchen": ("a kitchen counter", "주방 조리대", "counter_19"),
    "main": ("the main dining table in the living room (table_10)", "거실 식탁", "table_10"),
    "side": ("the side serving table in the living room (table_46)", "거실 보조 탁자", "table_46"),
    "hall": ("the hallway table", "복도 탁자", "table_30"),
    "desk": ("the main workstation table in the living room (table_10)", "거실 주 작업대", "table_10"),
    "partstand": ("the living-room stand reserved for spare equipment", "거실 부품 보관 스탠드", "stand_55"),
    "shelf": ("the living-room shelves", "거실 선반", "shelves_26"),
    "call": ("the auxiliary call table in the living room (table_46)", "거실 통화용 보조 탁자", "table_46"),
    "vanity": ("the dressing table in bedroom_1 (table_22)", "침실 화장대", "table_22"),
    "wash": ("the washstand table in bathroom_1 (table_37)", "욕실 세면용 탁자", "table_37"),
    "washbench": ("the bench in bathroom_1", "욕실 벤치", "bench_48"),
    "modeltable": ("the models' table in the living room (table_46)", "거실 모형 탁자", "table_46"),
    "drawtable": ("the drawing table in the living room (table_10)", "거실 그림 탁자", "table_10"),
    "entry": ("the entryway bench", "현관 벤치", "bench_51"),
    "checktable": ("the living-room table for checking travel supplies (table_46)", "거실 여행 물품 확인 탁자", "table_46"),
}


def read(path):
    return json.loads(path.read_bytes())


def dump(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def curated_source_info(key, originals, templates, categories, products, supports):
    source_id, index, en, ko = ITEMS[key]
    orig = originals[source_id]
    tpl, matrix = orig["rigid_objs"][index]
    asset = tpl.split(".")[0]
    handle, receptacle = list(orig["name_to_receptacle"].items())[index]
    if handle != asset + "_:0000":
        raise ValueError(f"Unbound source instance {key} {handle}")
    node, room = supports[receptacle.split("|")[0]]
    conf_path = Path("files") / templates[tpl]
    conf = read(ASSETS / conf_path)
    render = (ASSETS / conf_path.parent / conf["render_asset"])
    collision = (ASSETS / conf_path.parent / conf["collision_asset"])
    if not render.is_file() or not collision.is_file():
        raise FileNotFoundError((render, collision))
    return {"key": key, "object_en": en, "object_ko": ko, "object_handle": handle,
            "source_episode_id": str(source_id), "source_rigid_index": index, "initial_room": room, "initial_support": node,
            "asset_id": asset, "native_category": categories[asset], "native_product_label": products.get(asset) or asset,
            "template_config": str(conf_path), "render_asset": str(render.relative_to(ASSETS)),
            "render_sha256": sha256(render.read_bytes()).hexdigest(), "collision_sha256": sha256(collision.read_bytes()).hexdigest()}, matrix, receptacle, tpl


def compile_case(authored, serial, originals, catalog, furniture):
    eid = str(9300 + serial)
    ep = deepcopy(originals[545])
    ep.update(episode_id=eid, info={"task_gen": "authored_thematic_home", "object_labels": {}, "initial_state": []},
              rigid_objs=[], name_to_receptacle={}, evaluation_propositions=[])
    decl = authored["stages"]
    keys = list(dict.fromkeys(k for _, _, k, _, _ in decl))
    if set(keys) != set(authored["reasons"]):
        raise ValueError(f"{eid} every scored item needs one concrete use")
    goals = []
    positions = []
    last_support = {}
    for i, key in enumerate(keys):
        row, pose, receptacle, tpl = catalog[key]
        pos = [r[3] for r in pose[:3]]
        if any(math.dist(pos, prev) < .13 for prev in positions):
            raise ValueError(f"{eid}: overlapping initial transforms for {key}")
        positions.append(pos)
        ep["rigid_objs"].append([tpl, pose])
        ep["name_to_receptacle"][row["object_handle"]] = receptacle
        ep["info"]["initial_state"].append(dict(number=1, object_classes=[row["native_category"]],
              furniture_names=[row["initial_support"]], allowed_regions=[row["initial_room"]]))
        goals.append(dict(row, index=i, reason_ko=authored["reasons"][key]))
        last_support[key] = row["initial_support"]
    if len(ep["name_to_receptacle"]) != len(keys):
        raise ValueError(f"{eid}: duplicate physical object")
    last = {k: max(i for i, r in enumerate(decl) if r[2] == k) for k in keys}
    stages, person, prev_for_object, ancestors = [], [], {}, {}
    for n, (sid, actor, key, place, prior) in enumerate(decl):
        en, ko, node = PLACES[place]
        support = furniture[node]["handle"]
        if node == last_support[key] or not set(prior).issubset(ancestors) or sid in ancestors:
            raise ValueError(f"Invalid prior stages or redundant placement {eid}/{sid}/{key}")
        previous = prev_for_object.get(key)
        requires = list(prior)
        if previous:
            previous_id, previous_actor = previous
            if actor == previous_actor:
                raise ValueError("A surface handoff needs different partners")
            if previous_id not in requires:
                requires.append(previous_id)
        if actor == "H" and person and person[-1] not in requires and not any(person[-1] in ancestors[r] for r in requires):
            requires.append(person[-1])
        ancestors[sid] = set(requires)
        for dependency in requires:
            ancestors[sid].update(ancestors[dependency])
        role = {"H": "human", "R": "robot"}[actor]
        if actor == "H":
            person.append(sid)
        index = keys.index(key)
        final = n == last[key]
        stages.append(dict(id=sid, goal_index=index, agent=role, destination_en=en, destination_ko=ko,
                           destination_nodes=[node], destination_handles=[support], requires=requires, final=final))
        if final:
            goals[index].update(agent=role, destination_en=en, destination_ko=ko, destination_nodes=[node], receptacle_handles=[support])
        last_support[key] = node
        prev_for_object[key] = sid, actor
    for g in goals:
        ep["evaluation_propositions"].append({"function_name": "is_on_top", "args": dict(object_handles=[g["object_handle"]],
                   receptacle_handles=g["receptacle_handles"], number=1, is_same_receptacle=False)})
    ep["evaluation_constraints"] = [{"type":"TemporalConstraint", "args":{"dag_edges":[],"n_propositions":len(goals)}},
        {"type":"TerminalSatisfactionConstraint", "args":{"proposition_indices":list(range(len(goals))),"n_propositions":None}}]
    case = dict(episode_id=eid, slug=authored["id"], title_ko=authored["title"], context_ko=authored["context"],
                resident_request_ko=authored["context"], seed=2026120100 + serial, human_order="forward",
                human_stage_order=person, human_goal_indices=[g["index"] for g in goals if g["agent"]=="human"],
                robot_goal_indices=[g["index"] for g in goals if g["agent"]=="robot"], placement_order=[], stages=stages, goals=goals)
    public = build_case(case)
    public["goal"] = authored["english"]+"\n"+public["goal"]
    ep["instruction"] = case["instruction"] = public["goal"]
    return ep, case, public


def describe(cases, visual):
    lines = ["# 집 안에서 실제 도구를 나누어 준비하는 협업 과제 5개", "",
        "시나리오별로 명시한 물건만 이동 대상과 채점 대상이다. 각 집에는 원래의 바닥과 가구가 보인다. 참조 실행은 아래 담당자·순서·인계 가구를 물리적으로 충족해야 한다. 사람은 표에 표시한 자기 단계 순서로 움직인다. Spot은 선행 단계가 끝난 서로 독립적인 자기 작업의 순서를 바꿀 수 있다. 인계하려면 지정 가구에 내려놓고 상대가 같은 가구에서 다시 집어 후속 배치를 끝내야 한다.", "",
        "[고정 시드·단계·가구·원본 물체 모델](manifest.json) · [모델이 받는 목표와 행동 선택지](public.json) · [물체 모델·텍스처·방향 검증](asset-audit.json)", "",
        "29가지 물체 모델에서 쓰이는 32개 물건을 확인했다. 스펀지는 실물 형상에 맞춰 낱개로, 신발은 한 짝으로 표시한다. 상자는 글자와 포장 형태가 보이는 제품만 상자로 표기했다. Google Scanned Objects 14종에는 이 과제 전용 축 보정을 적용했다. 바구니 손잡이, 그릇 입구, 피규어 머리가 향하는 방향을 실제 Habitat 렌더링으로 확인했고, 원래 지지면 기준 높이가 유지되는지도 검사했다.", ""]
    for c, v in zip(cases, visual):
        lines.extend([f'## {c["episode_id"]} · {c["title_ko"]}', "", c["context_ko"], "", COORDINATION_KO[c["slug"]], "",
            f'물건 {len(c["goals"])}개, 배치 {len(c["stages"])}단계, 인계 {v["complexity"]["surface_handoffs"]}회. '
            f'사람의 고정 단계 순서는 {" → ".join(c["human_stage_order"])}이다.', "", "| 실제 물건 | 이 일에 필요한 이유 |", "|---|---|"])
        for g in c["goals"]:
            lines.append(f'| {g["object_ko"]} | {g["reason_ko"]} |')
        lines.extend(["", "| 단계 | 담당 | 물건 → 가구 | 먼저 끝나야 할 단계 |", "|---|---|---|---|"])
        for s in c["stages"]:
            lines.append(f'| {s["id"]} | {"거주자" if s["agent"]=="human" else "Spot"} | {c["goals"][s["goal_index"]]["object_ko"]} → {s["destination_ko"]} | {", ".join(s["requires"]) or "없음"} |')
        lines.append("")
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = (ROOT/"data/hri/train_2k.json.gz").read_bytes()
    if sha256(source).hexdigest() != TRAIN_SHA:
        raise ValueError("Unexpected source dataset")
    raw = json.loads(gzip.decompress(source))
    originals = {int(x["episode_id"]): x for x in raw["episodes"] if x["scene_id"] == SCENE}
    furn = read(ROOT/"scenarios/household-long/furniture.json")
    supports = {v["handle"]:(node,v["room"]) for node,v in furn.items() if v["handle"]!="floor"}
    cats = {r["id"]:r["clean_category"] for r in csv.DictReader((METADATA/"object_categories_filtered.csv").open())}
    products = {r["id"]:r["name"] for r in csv.DictReader((METADATA/"fpmodels-with-decomposed.csv").open())}
    templates = read(ASSETS/"manifest.json")["template_config_paths"]
    catalog = {k: curated_source_info(k, originals, templates, cats, products, supports) for k in ITEMS}
    rows = [compile_case(x, i, originals, catalog, furn) for i,x in enumerate(CASES, 1)]
    episodes, cases, public = [list(col) for col in zip(*rows)]
    assert len(cases) == 5 and set(ITEMS) == {g["key"] for t in cases for g in t["goals"]}
    payload = gzip.compress(json.dumps(dict(config=raw["config"], episodes=episodes), ensure_ascii=False,separators=(",",":")).encode(),mtime=0)
    (OUT/"episodes.json.gz").write_bytes(payload)
    common = dict(scene_id=SCENE, dataset_sha256=sha256(payload).hexdigest(), source_train_sha256=TRAIN_SHA)
    dump("manifest.json", dict(common,scenarios=cases))
    dump("public.json", dict(common, native_dataset="episodes.json.gz", native_manifest="manifest.json",
                              public_fields=["goal","options"], scenarios=public))
    (OUT/"README.md").write_text(describe(cases,public))
    for p in public:
        print(p["episode_id"],p["complexity"])


if __name__ == "__main__":
    main()
