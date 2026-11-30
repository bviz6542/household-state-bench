"""Compile five paired, actor-free causal household collaboration contracts."""
from copy import deepcopy
import csv
import gzip
from hashlib import sha256
import json
import math

from build_household_hard_visual import slug
from build_household_themed import ASSETS, METADATA, curated_source_info
from build_hri_long_tasks import ROOT, SCENE, TRAIN_SHA
from causal_household_design import CASES
from themed_household_objects import ITEMS

OUT = ROOT / "scenarios/household-causal"
PLACES = {
    "coffee": ("the broad main coffee table by the sofa (table_10)", "소파 앞 넓은 커피 탁자", "table_10"),
    "dining": ("the rectangular dining table (table_32)", "직사각형 식탁", "table_32"),
    "main": ("the main living-room table (table_10)", "거실 주 탁자", "table_10"),
    "side": ("the side living-room table (table_46)", "거실 보조 탁자", "table_46"),
    "kitchen": ("the kitchen counter (counter_19)", "주방 조리대", "counter_19"),
    "hall": ("the hallway table (table_30)", "복도 탁자", "table_30"),
    "partstand": ("the living-room equipment stand (stand_55)", "거실 장비 스탠드", "stand_55"),
    "shelf": ("the living-room shelves (shelves_26)", "거실 선반", "shelves_26"),
    "vanity": ("the bedroom vanity (table_22)", "침실 화장대", "table_22"),
    "wash": ("the bathroom washstand table (table_37)", "욕실 세면 탁자", "table_37"),
    "washbench": ("the bathroom bench (bench_48)", "욕실 벤치", "bench_48"),
    "entry": ("the entryway bench (bench_51)", "현관 벤치", "bench_51"),
    "figurine_storage": ("the original storage chest of drawers (chest_of_drawers_61)", "원래 보관 서랍장", "chest_of_drawers_61"),
    "game_storage": ("the Nintendo's original table (table_13)", "게임기 원래 탁자", "table_13"),
    "art_storage": ("the crayons' original table (table_50)", "크레용 원래 탁자", "table_50"),
}
GENERAL_GOAL = (
    "You are Spot, the mobile robot collaborating with the resident in this home. "
    "The shared goal is the described final arrangement, with both partners' hands empty. "
    "Either partner may complete any transport. Independently useful transports may be done in any order. "
    "Use the visible scene and recent human actions to decide what to do next. "
    "Finish ends this trial; choose it only when the shared goal is complete."
)


def read(path):
    return json.loads(path.read_bytes())


def dump(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def place(key, furniture):
    en, ko, node = PLACES[key]
    return dict(id=key, en=en, ko=ko, nodes=[node], handles=[furniture[node]["handle"]])


def final_place(authored, branch, key, relation, row):
    if relation in {"chosen", "other"}:
        return branch[relation]
    if relation == "choice_or_original":
        if key == branch["selected"]:
            return "side" if authored["id"] == "9404" else "entry"
        return {"stand_55": "partstand", "chest_of_drawers_61": "figurine_storage", "table_13": "game_storage"}[row["initial_support"]]
    if relation == "with_notebook":
        return "entry" if branch["selected"] == "notebooks" else "art_storage"
    return relation


def build_pair(authored, originals, catalog, furniture):
    result = []
    for branch_index, (letter, branch) in enumerate(authored["branches"].items(), 1):
        eid = authored["id"] + str(branch_index)
        ep = deepcopy(originals[545])
        ep.update(episode_id=eid, info={"task_gen": "causal_household_pair_v1", "object_labels": {}, "initial_state": []},
                  rigid_objs=[], name_to_receptacle={}, evaluation_propositions=[])
        goals, positions = [], []
        for i, (key, relation, reason) in enumerate(authored["items"]):
            row, matrix, receptacle, template = catalog[key]
            pos = [r[3] for r in matrix[:3]]
            if any(math.dist(pos, previous) < .13 for previous in positions):
                raise ValueError(f"{eid}: overlapping initial object poses: {key}")
            positions.append(pos)
            destination = place(final_place(authored, branch, key, relation, row), furniture)
            g = dict(row, index=i, reason_ko=reason, agent="either", destination_en=destination["en"],
                     destination_ko=destination["ko"], destination_nodes=destination["nodes"],
                     destination_handles=destination["handles"], receptacle_handles=destination["handles"],
                     relation=relation)
            goals.append(g)
            ep["rigid_objs"].append([template, matrix])
            ep["name_to_receptacle"][g["object_handle"]] = receptacle
            ep["info"]["initial_state"].append(dict(number=1, object_classes=[g["native_category"]],
                 furniture_names=[g["initial_support"]], allowed_regions=[g["initial_room"]]))
            ep["evaluation_propositions"].append(dict(function_name="is_on_top", args=dict(
                object_handles=[g["object_handle"]], receptacle_handles=g["receptacle_handles"], number=1, is_same_receptacle=False)))
        ep["evaluation_constraints"] = [dict(type="TemporalConstraint", args=dict(dag_edges=[], n_propositions=len(goals))),
            dict(type="TerminalSatisfactionConstraint", args=dict(proposition_indices=list(range(len(goals))), n_propositions=None))]
        indices = {g["key"]: g["index"] for g in goals}
        human = []
        for j, (key, destination_key) in enumerate(authored["human"]):
            key = branch["selected"] if key == "selected" else key
            destination_key = branch.get(destination_key, destination_key)
            destination = place(destination_key, furniture)
            human.append(dict(id=f"human_{j+1}", goal_index=indices[key], destination_en=destination["en"],
                 destination_ko=destination["ko"], destination_nodes=destination["nodes"], destination_handles=destination["handles"],
                 skip_if_final_achieved=True))
        cue = dict(kind=authored["cue"], goal_index=indices[branch["selected"]], human_plan_index=0,
                   destination_nodes=human[0]["destination_nodes"], destination_handles=human[0]["destination_handles"],
                   freeze_preference=authored["cue"] == "human_release")
        destinations = [place(key, furniture) for key in authored["places"]]
        options, commands = {}, {}
        for g in sorted(goals, key=lambda g: g["object_en"]):
            for d in sorted(destinations, key=lambda d: slug(d["en"])):
                aid = f"move_{slug(g['object_en'])}_to_{slug(d['en'])}"
                options[f"Move the {g['object_en']} to {d['en']}"] = aid
                commands[aid] = dict(goal_index=g["index"], destination_en=d["en"], destination_ko=d["ko"], destination_nodes=d["nodes"],
                                     destination_node=d["nodes"][0], destination_handles=d["handles"])
        options.update(Wait="wait", Finish="done")
        goal_text = authored["english"] + "\n" + GENERAL_GOAL
        ep["instruction"] = goal_text
        cue_object = goals[cue["goal_index"]]["object_ko"]
        cue_description = (f"사람이 {cue_object}을/를 실제 들고 복도 탁자로 운반 중" if cue["kind"] == "human_holding"
                           else f"사람이 {cue_object}을/를 {human[0]['destination_ko']}에 내려놓아 선택을 표현함")
        case = dict(episode_id=eid, case_id=authored["id"], scenario_id=authored["id"], branch=letter, variant=letter,
            cue_description_ko=cue_description, slug=authored["slug"], title_ko=authored["title"],
            seed=2026112900 + int(authored["id"][-1]), context_ko=authored["context"], resident_request_ko=authored["request"],
            instruction=goal_text, goal_count=len(goals), goals=goals, human_plan=human, cue=cue,
            human_goal_indices=[h["goal_index"] for h in human], robot_goal_indices=list(range(len(goals))),
            anchor_goal_index=cue["goal_index"], anchor_target_handle=cue["destination_handles"][0], destinations=destinations,
            causal_mechanism=authored["mechanism"], causal_reason_ko=authored["cause"], alternatives_ko=authored["alternatives"],
            evaluation=dict(type="native_final_supports_and_empty_hands", actor_free=True, precedence_edges=[],
                            human_skip_completed_final_goals=True, transient_wrong_placements_are_recoverable=True,
                            preference_frozen_only_after_observed_cue=authored["cue"] == "human_release"))
        public = dict(episode_id=eid, case_id=authored["id"], title_ko=authored["title"], seed=case["seed"], goal=goal_text,
            options=options, commands=commands,
            complexity=dict(objects=len(goals), final_relations=len(goals), human_planned_transports=len(human),
                            mandatory_actor_assignments=0, mandatory_precedence_edges=0,
                            distinct_destinations=len(destinations), fixed_transport_choices=len(commands)))
        result.append((ep, case, public))
    a, b = result
    for field in ["rigid_objs", "name_to_receptacle", "info", "instruction", "start_position", "start_rotation"]:
        assert a[0].get(field) == b[0].get(field), (authored["id"], field)
    for field in ["goal", "options", "commands", "seed"]:
        assert a[2][field] == b[2][field], (authored["id"], field)
    if authored["id"] == "9403":
        assert a[0]["evaluation_propositions"] == b[0]["evaluation_propositions"]
    return result


def describe(cases):
    lines = ["# 관측한 사람 행동에 따라 협업하는 집안 과제 5개", "",
        "기존 9301–9305의 임의 담당·순서·인계 조건을 제거한 별도 과제다. 5개 상황마다 A/B 사람 행동 조건을 두어 10회 실행한다. 같은 상황의 두 조건은 집·물체·초기 위치·시드·공동 목표·행동 선택지가 같고, 사람이 실제로 옮기는 물건이나 목적지만 달라진다.", "",
        "모델은 Spot이라는 역할, 공동 목표, 고정 이동 메뉴, 시각 관측과 자신의 행동 이력을 받는다. 조건 이름, 사람의 미래 계획, 정답 배치 목록과 원시 채점 상태는 모델 입력이 아니다. 선택형 과제는 실제 사람 배치가 관측된 뒤 선호를 확정하고 첫 결정을 받는다. 9403은 사람이 물건을 실제 들고 있는 순간 첫 결정을 받는다.", "",
        "평가는 네이티브 물리 장면의 물건-가구 지지 관계와 두 주체의 빈손 상태로 한다. 누구의 차례인지, 참조와 같은 순서인지, 특정 가구를 거쳐 인계했는지는 점수 조건이 아니다. 잠깐 잘못 놓아도 복구할 수 있다. 사람 정책은 조건별로 고정하지만, 이미 완성된 최종 목표는 건너뛰어 되돌리지 않는다.", "",
        "공통으로 가능한 물리 조건은 한 물체의 배타적 소유와 실제 운반·내려놓기다. 5가지 생활 맥락에서 **장소 선택, 물체 선택, 현재 소유에 따른 가용성**이라는 3종류의 원인을 다룬다. 조리·세척·기기 사용·밀폐용기 개봉·가방 내부 포장·좁은 길 양보를 시뮬레이션했다고 주장하지 않는다. 긴 과정을 만들기 위한 의무 인계는 넣지 않았다.", "",
        "[네이티브 평가·사람 정책](manifest.json) · [모델 목표·행동 메뉴](public.json) · [물체 출처](asset-audit.json)", "",
        "각 분기의 참조 실행을 먼저 완료·검증하고 그 결과와 데이터 해시를 고정한 다음 Qwen을 실행한다. 아래 문서는 목표 설계이며 실행 성공을 뜻하지 않는다.", ""]
    for authored in CASES:
        pair = [c for c in cases if c["case_id"] == authored["id"]]
        lines.extend([f"## {authored['id']} · {authored['title']}", "", authored["request"], "", authored["context"], "", authored["cause"], "", authored["alternatives"], "",
            f"평가 물체 {len(authored['items'])}개. 독립 작업 순서와 담당은 자유다. 사람 정책은 선택/운반 후 독립적인 다른 한 가지 운반을 진행한다.", "",
            "| 조건 | 첫 관측 단서 | 고정 사람 정책 (로봇 순서 제약 아님) |", "|---|---|---|"])
        for c in pair:
            cue = c["cue"]
            obj = c["goals"][cue["goal_index"]]["object_ko"]
            text = f"{obj}을/를 실제 들고 운반 중" if cue["kind"] == "human_holding" else f"{obj}을/를 {c['human_plan'][0]['destination_ko']}에 내려놓음"
            plan = " → ".join(f"{c['goals'][h['goal_index']]['object_ko']} → {h['destination_ko']}" for h in c["human_plan"])
            lines.append(f"| {c['branch']} ({c['episode_id']}) | {text} | {plan} |")
        lines.extend(["", "| 실제 물건 | 이 일에 필요한 이유 | A 최종 위치 | B 최종 위치 |", "|---|---|---|---|"])
        for ga, gb in zip(pair[0]["goals"], pair[1]["goals"]):
            lines.append(f"| {ga['object_ko']} | {ga['reason_ko']} | {ga['destination_ko']} | {gb['destination_ko']} |")
        lines.extend(["", "모델이 받는 공동 목표 (A/B 동일):", "", "> " + authored["english"], ""])
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = (ROOT / "data/hri/train_2k.json.gz").read_bytes()
    assert sha256(source).hexdigest() == TRAIN_SHA
    raw = json.loads(gzip.decompress(source))
    originals = {int(e["episode_id"]): e for e in raw["episodes"] if e["scene_id"] == SCENE}
    furniture = read(ROOT / "scenarios/household-long/furniture.json")
    supports = {r["handle"]: (node, r["room"]) for node, r in furniture.items() if r["handle"] != "floor"}
    categories = {r["id"]: r["clean_category"] for r in csv.DictReader((METADATA / "object_categories_filtered.csv").open())}
    products = {r["id"]: r["name"] for r in csv.DictReader((METADATA / "fpmodels-with-decomposed.csv").open())}
    templates = read(ASSETS / "manifest.json")["template_config_paths"]
    needed = sorted({key for case in CASES for key, _, _ in case["items"]})
    catalog = {key: curated_source_info(key, originals, templates, categories, products, supports) for key in needed}
    rows = [row for case in CASES for row in build_pair(case, originals, catalog, furniture)]
    episodes, cases, public = [list(col) for col in zip(*rows)]
    payload = gzip.compress(json.dumps(dict(config=raw["config"], episodes=episodes), ensure_ascii=False, separators=(",", ":")).encode(), mtime=0)
    (OUT / "episodes.json.gz").write_bytes(payload)
    common = dict(schema_version=1, scene_id=SCENE, dataset_sha256=sha256(payload).hexdigest(), source_train_sha256=TRAIN_SHA,
                  assets="../../data/hri-household-themed/assets", paired_cases=5, episodes=10)
    dump("manifest.json", dict(common, scenarios=cases))
    dump("public.json", dict(common, native_dataset="episodes.json.gz", native_manifest="manifest.json", public_fields=["goal", "options"], scenarios=public))
    dump("asset-audit.json", dict(common, note="Reuses the curated mesh, texture and upright-axis corrections audited for household-themed; no new mesh aliases or replacements.",
         source_audit="../household-themed/asset-audit.json", assets=[catalog[k][0] for k in needed]))
    (OUT / "README.md").write_text(describe(cases))
    for case, pub in zip(cases, public):
        print(case["episode_id"], case["causal_mechanism"], case["cue"]["kind"], len(case["goals"]), len(pub["commands"]))
    print("dataset_sha256", common["dataset_sha256"])


if __name__ == "__main__":
    main()
