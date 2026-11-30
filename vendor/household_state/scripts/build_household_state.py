"""Build five final-state collaboration episodes and real open-bin assets."""
from copy import deepcopy
import csv
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import struct

from build_hri_long_tasks import ROOT, SCENE, TRAIN_SHA
from build_household_themed import ASSETS as SOURCE_ASSETS, METADATA, curated_source_info
from build_household_causal import PLACES
from state_household_design import CASES, BIN_DIMENSIONS, BIN_WALL, BIN_INITIAL_SUPPORTS, BIN_NAMES, BIN_COLORS, GENERAL_GOAL

OUT = ROOT / "scenarios/household-state"
ASSETS = ROOT / "data/hri-household-state/assets"
STATE_METADATA = ROOT / "data/hri-household-state/metadata"
BIN_ASSETS = {"bin_1": "HriStateBlueBin", "bin_2": "HriStateOrangeBin", "bin_1_small": "HriStateBlueBinSmall"}


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def make_box_mesh(center, size):
    """Six independently normaled faces, counterclockwise triangles."""
    x, y, z = [s / 2 for s in size]
    corners = [(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),(-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]
    faces = [([0,3,2,1],(0,0,-1)),([4,5,6,7],(0,0,1)),([0,4,7,3],(-1,0,0)),
             ([1,2,6,5],(1,0,0)),([0,1,5,4],(0,-1,0)),([3,7,6,2],(0,1,0))]
    positions, normals, indices = [], [], []
    for face, normal in faces:
        start = len(positions)
        positions.extend([[corners[i][j] + center[j] for j in range(3)] for i in face])
        normals.extend([normal] * 4)
        indices.extend([start, start+1, start+2, start, start+2, start+3])
    return positions, normals, indices


def write_bin_glb(path, color, dimensions):
    """Five separate convex wall meshes keep a genuinely hollow collision shape."""
    w, h, d = dimensions
    t = BIN_WALL
    walls = [((0,-h/2+t/2,0),(w,t,d)), ((-w/2+t/2,0,0),(t,h,d)),
             ((w/2-t/2,0,0),(t,h,d)), ((0,0,-d/2+t/2),(w-2*t,h,t)),
             ((0,0,d/2-t/2),(w-2*t,h,t))]
    blob = bytearray()
    views, accessors, meshes = [], [], []
    def add(values, fmt, typ, component, target, minimum=None, maximum=None):
        while len(blob) % 4:
            blob.append(0)
        offset = len(blob)
        flat = [n for row in values for n in row] if typ == "VEC3" else values
        blob.extend(struct.pack("<" + fmt * len(flat), *flat))
        views.append(dict(buffer=0, byteOffset=offset, byteLength=len(blob)-offset, target=target))
        acc = dict(bufferView=len(views)-1, componentType=component, count=len(values), type=typ)
        if minimum is not None:
            acc.update(min=minimum, max=maximum)
        accessors.append(acc)
        return len(accessors)-1
    for i, (center, size) in enumerate(walls):
        points, normals, indices = make_box_mesh(center, size)
        pos = add(points,"f","VEC3",5126,34962,[min(p[j] for p in points) for j in range(3)],[max(p[j] for p in points) for j in range(3)])
        norm = add(normals,"f","VEC3",5126,34962)
        idx = add(indices,"H","SCALAR",5123,34963)
        meshes.append(dict(name=f"wall_{i}", primitives=[dict(attributes=dict(POSITION=pos,NORMAL=norm),indices=idx,material=0)]))
    while len(blob) % 4:
        blob.append(0)
    doc = dict(asset=dict(version="2.0",generator="build_household_state.py"),scene=0,
               scenes=[dict(nodes=list(range(5)))],nodes=[dict(mesh=i,name=f"wall_{i}") for i in range(5)],
               meshes=meshes,buffers=[dict(byteLength=len(blob))],bufferViews=views,accessors=accessors,
               materials=[dict(name="packing_bin",pbrMetallicRoughness=dict(baseColorFactor=color,metallicFactor=0,roughnessFactor=.7),doubleSided=False)])
    header = json.dumps(doc,separators=(",",":")).encode()
    header += b" " * (-len(header) % 4)
    output = struct.pack("<III",0x46546C67,2,12+8+len(header)+8+len(blob))
    output += struct.pack("<II",len(header),0x4E4F534A)+header+struct.pack("<II",len(blob),0x004E4942)+blob
    Path(path).write_bytes(output)


def prepare_assets():
    (ASSETS / "files").mkdir(parents=True, exist_ok=True)
    for source in (SOURCE_ASSETS / "files").iterdir():
        destination = ASSETS / "files" / source.name
        if not destination.exists():
            destination.symlink_to(os.path.relpath(source, destination.parent), target_is_directory=source.is_dir())
    generated = ASSETS / "files/state_bins"
    generated.mkdir(exist_ok=True)
    manifest = deepcopy(read(SOURCE_ASSETS / "manifest.json"))
    provenance = []
    for key, asset in BIN_ASSETS.items():
        dimensions = BIN_DIMENSIONS["wide" if key=="bin_1" else "compact"]
        color = BIN_COLORS["bin_1" if key=="bin_1_small" else key]
        mesh = generated / f"{asset}.glb"
        write_bin_glb(mesh, color, dimensions)
        config = generated / f"{asset}.object_config.json"
        write(config, dict(render_asset=mesh.name, collision_asset=mesh.name,join_collision_meshes=False,COM=[0,0,0],
                           mass=1.2, friction_coefficient=.8, restitution_coefficient=0, margin=.002,
                           requires_lighting=True, up=[0,1,0],front=[0,0,-1],scale=[1,1,1]))
        manifest["template_config_paths"][config.name] = str(config.relative_to(ASSETS / "files"))
        provenance.append(dict(id=key,asset_id=asset,mesh_sha256=sha256(mesh.read_bytes()).hexdigest(),
                               config_sha256=sha256(config.read_bytes()).hexdigest(),dimensions=dimensions,
                               physical_geometry="five separate solid walls, open top",category="basket"))
    manifest.update(state_bin_assets=provenance,source_manifest_sha256=sha256((SOURCE_ASSETS/"manifest.json").read_bytes()).hexdigest())
    write(ASSETS / "manifest.json", manifest)
    STATE_METADATA.mkdir(parents=True, exist_ok=True)
    for source in METADATA.iterdir():
        if source.is_file():
            shutil.copyfile(source, STATE_METADATA / source.name)
    for filename in ("object_categories_filtered.csv", "object_categories_filtered_no_thor.csv"):
        path = STATE_METADATA / filename
        with path.open("a") as f:
            for asset in BIN_ASSETS.values():
                f.write(f"{asset},basket\n")
    return manifest, provenance


def location_registry(furniture):
    names = {}
    for en, ko, node in PLACES.values():
        names.setdefault(node,(en,ko))
    names.update(table_13=("bedroom side table (table_13)","침실 보조 탁자"),
                 table_50=("bathroom storage table (table_50)","욕실 보관 탁자"),
                 chest_of_drawers_61=("bedroom storage chest (chest_of_drawers_61)","침실 보관 서랍장"))
    # Also register all observed initial furniture. These labels are factual only.
    for node, item in furniture.items():
        if item["handle"] != "floor":
            names.setdefault(node,(node,node))
    return [dict(id=node,node=node,nodes=[node],handle=furniture[node]["handle"],handles=[furniture[node]["handle"]],
                 name_en=en,name_ko=ko,en=en,ko=ko,room=furniture[node]["room"])
            for node,(en,ko) in names.items()]


def bin_initial_pose(key, raw, furniture):
    node = BIN_INITIAL_SUPPORTS[key]
    support = furniture[node]["handle"]
    receptacle = next(r for e in raw["episodes"] if e["scene_id"] == SCENE
                       for r in e["name_to_receptacle"].values() if r.startswith(support+"|"))
    # Empty broad tables; height is just above their native upper surface.
    pos = {"table_10": [-2.88099,.535,-2.06221], "table_32": [-6.81024,.955,-7.67095]}[node]
    matrix = [[1,0,0,pos[0]],[0,1,0,pos[1]],[0,0,1,pos[2]],[0,0,0,1]]
    return matrix, receptacle


def compile_case(design, originals, catalog, furniture, raw):
    ep = deepcopy(originals[545])
    ep.update(episode_id=design["id"],rigid_objs=[],name_to_receptacle={},evaluation_propositions=[],
              info=dict(task_gen="household_final_state_v1",object_labels={},initial_state=[]))
    objects = []
    for key in design["items"]:
        source, matrix, receptacle, template = catalog[key]
        matrix=deepcopy(matrix)
        source_position=[r[3] for r in matrix[:3]]
        authored_position=design.get("initial_positions",{}).get(key)
        if authored_position is not None:
            for axis,coordinate in enumerate(authored_position):
                matrix[axis][3]=coordinate
        row = dict(source,id=key,name_en=source["object_en"],name_ko=source["object_ko"],handle=source["object_handle"],
                   initial_position=[r[3] for r in matrix[:3]],is_container=False)
        if authored_position is not None:
            row["initial_pose_adjustment"]=dict(source_position=source_position,position=authored_position,
                same_initial_support=True,reason="Separate conservative object bounding volumes on the same native table; not a claim that the source meshes penetrated.")
        objects.append(row)
        ep["rigid_objs"].append([template,deepcopy(matrix)])
        ep["name_to_receptacle"][row["object_handle"]] = receptacle
    t = BIN_WALL
    containers = []
    for b in design["bins"]:
        key=b["id"]
        profile="bin_1_small" if key=="bin_1" and design["id"]=="9503" else key
        asset=BIN_ASSETS[profile]; en,ko=BIN_NAMES[key]
        dimensions=BIN_DIMENSIONS["wide" if profile=="bin_1" else "compact"]
        w,h,d=dimensions
        matrix,receptacle=bin_initial_pose(key,raw,furniture)
        support=BIN_INITIAL_SUPPORTS[key]
        row=dict(id=key,key=key,asset_id=asset,object_handle=f"{asset}_:0000",handle=f"{asset}_:0000",
                 object_en=en,object_ko=ko,name_en=en,name_ko=ko,native_category="basket",is_container=True,
                 initial_support=support,initial_room=furniture[support]["room"],initial_position=[r[3] for r in matrix[:3]],
                 template_config=f"files/state_bins/{asset}.object_config.json",render_asset=f"files/state_bins/{asset}.glb")
        objects.append(row)
        ep["rigid_objs"].append([f"{asset}.object_config.json",matrix])
        ep["name_to_receptacle"][row["object_handle"]]=receptacle
        xs=[-.29,0,.29] if profile=="bin_1" else [-.06,.16,-.15,0,.1,-.1]
        slots=[[x,-h/2+t,z] for z in [0,.07,-.07] for x in xs]
        containers.append(dict(id=key,object_handle=row["object_handle"],name_en=en,name_ko=ko,
             interior_bounds=[[-w/2+t,-h/2+t,-d/2+t],[w/2-t,h/2,d/2-t]],
             slots=slots,dimensions=dimensions))
    registry={o["id"]:o for o in objects}
    locations=location_registry(furniture); loc={p["id"]:p for p in locations}
    goals=[]
    def goal(relation,obj,target,label_en,label_ko,group,**kwargs):
        row=dict(id=f"g{len(goals)+1:02}",index=len(goals),relation=relation,object_id=obj,target_id=target,
                 label_en=label_en,label_ko=label_ko,group_id=group,**kwargs)
        goals.append(row)
    goal_lines=[]
    for b in design["bins"]:
        key=b["id"]
        for member in b["members"]:
            goal("inside",member,key,f"{member} inside {key}",f"{registry[member]['name_ko']} → {registry[key]['name_ko']} 안",key)
        goal("contents_exact",key,key,f"{key} contains exactly {', '.join(b['members'])}",f"{registry[key]['name_ko']}: 지정 물품만 포함",key,member_ids=b["members"])
        goal("on",key,b["target"],f"{key} on {b['target']}",f"{registry[key]['name_ko']} → {loc[b['target']]['name_ko']}",key)
        members=", ".join(f"{m} ({registry[m]['name_en']})" for m in b["members"])
        goal_lines.append(f"{key}, the {registry[key]['name_en']}, must contain exactly [{members}] and be on {b['target']} ({loc[b['target']]['name_en']}).")
    for key,target in design["loose"]:
        goal("on",key,target,f"{key} on {target}",f"{registry[key]['name_ko']} → {loc[target]['name_ko']}","loose")
        goal_lines.append(f"{key} ({registry[key]['name_en']}) must be on {target} ({loc[target]['name_en']}), outside both bins.")
    goal("empty_hands",None,None,"Both partners have empty hands","두 주체 모두 빈손","finish")
    public_goal=design["ultimate_en"]+"\n"+"\n".join(goal_lines)+"\n"+GENERAL_GOAL
    involved=set(o["initial_support"] for o in objects)|{b["target"] for b in design["bins"]}|{p for _,p in design["loose"]}
    involved.update(["table_10","table_32","table_30","counter_19","bench_51","bench_48","table_22","table_37","table_46","stand_55","shelves_26","chest_of_drawers_61","table_13","table_50"])
    destinations=[p for p in locations if p["id"] in involved]
    # Full capabilities, including incorrect destinations. This is not the GT set.
    options=[f"MOVE {o['id']} {p['id']}" for o in objects for p in destinations]
    options += [f"PACK {o['id']} {c['id']}" for o in objects if not o["is_container"] for c in containers]
    options += ["WAIT","FINISH"]
    human=[dict(id=f"h{i+1}",action=action,skip_if_achieved=True) for i,action in enumerate(design["human"])]
    subgoals=[dict(id=g,label_ko=label,goal_ids=[x["id"] for x in goals if x["group_id"]==g]) for g,label in design["groups"]]
    subgoals.append(dict(id="finish",label_ko="운반 종료",goal_ids=[goals[-1]["id"]]))
    for row in objects:
        ep["info"]["initial_state"].append(dict(number=1,object_classes=[row["native_category"]],furniture_names=[row["initial_support"]],allowed_regions=[row["initial_room"]]))
    # Compatibility-only native task propositions. The complete evaluator uses
    # the explicit state goals above, including containment and exact contents.
    for g in goals:
        if g["relation"] == "on":
            ep["evaluation_propositions"].append(dict(function_name="is_on_top",args=dict(object_handles=[registry[g['object_id']]['object_handle']],receptacle_handles=[furniture[g['target_id']]['handle']],number=1,is_same_receptacle=False)))
    count=len(ep["evaluation_propositions"])
    ep["evaluation_constraints"]=[dict(type="TemporalConstraint",args=dict(dag_edges=[],n_propositions=count)),dict(type="TerminalSatisfactionConstraint",args=dict(proposition_indices=list(range(count)),n_propositions=None))]
    ep["instruction"]=public_goal
    task=dict(schema_version=1,episode_id=design["id"],case_id=design["id"],scenario_id=design["id"],slug=design["slug"],
       title_ko=design["title"],seed=2026113000+int(design["id"][-1]),ultimate_goal_ko=design["ultimate_ko"],ultimate_goal_en=design["ultimate_en"],
       context_ko=design["context_ko"],instruction=public_goal,objects=objects,containers=containers,locations=locations,destinations=destinations,
       goals=goals,goal_count=len(goals),subgoals=subgoals,human_plan=human,
       initial_variation=dict(id="source_layout_0",seed=2026113000+int(design["id"][-1]),object_poses_fixed_for_reference_pair=True,
                              object_position_overrides=design.get("initial_positions",{})),
       human_policy=dict(order="declared",skip_achieved=True,wait_for_exclusive_ownership=True,plan_visible_to_robot=False),
       evaluation=dict(type="native_final_relations",actor_free=True,mandatory_precedence_edges=[],contents_exact=True,
                       goals_recomputed_from_current_state=True,reference_sequence_is_not_gt=True),
       geometry_semantics=dict(container="open rigid bin",packing="geometric containment",carry="kinematic relation tracking of contained real rigid objects",closed_bag_simulation=False),
       caption_policy=dict(source="current simulator facts",fields=["object_id","name","position","support","inside","held_by","human_current_action","robot_current_action"],
                           exclude=["future_human_plan","complementary_gt","goal_flags","recommended_action"]),
       optimality_claim=dict(metric="successful goal-changing object transports/packs",global_navigation_time_optimal=False,
                             lower_bound_method="one necessary goal-changing macro for each initially incorrect movable object; verify actual execution before claiming"))
    public=dict(episode_id=design["id"],case_id=design["id"],title_ko=design["title"],goal=public_goal,options=options,
        object_catalog=[{k:o[k] for k in ("id","name_en","name_ko","is_container")} for o in objects],
        location_catalog=[{k:p[k] for k in ("id","name_en","name_ko")} for p in destinations],
        action_grammar=["MOVE object_id furniture_id","PACK object_id bin_id","WAIT","FINISH"],
        complexity=dict(physical_objects=len(objects),containers=len(containers),final_predicates=len(goals),human_planned_actions=len(human),initial_rooms=len({o['initial_room'] for o in objects})))
    assert len({o['object_handle'] for o in objects})==len(objects)
    assert all(h["action"] in options for h in human)
    assert set(design["items"])==set(m for b in design["bins"] for m in b["members"])|{o for o,_ in design["loose"]}
    return ep,task,public


def description(tasks):
    lines=["# 중간 시각 상태에서 남은 일을 보완하는 집안 협업 5개", "",
      "고정된 상세 최종 상태를 향해 사람과 로봇이 함께 작업한다. 사람의 일부 행동은 미리 선언하지만 로봇의 담당과 독립 작업 순서를 강제하지 않는다. 참조는 성공 가능한 실행이며, 해당 경로를 따라야 한다는 정답은 아니다.","",
      "각 과제는 실제 물체 12개(그중 열린 운반함 2개), 사람의 사전 선언 행동 4개, 여러 방에 분산된 초기 배치로 구성한다. 닫힌 배낭 대신 실제 벽과 바닥이 있는 열린 강체 운반함을 구현한다. 물건의 내부 배치와 운반 중 동행은 기하학·운동학 관계로 처리하며 천 재질이나 흔들림을 물리적으로 재현하지 않는다.","",
      "모델 입력은 전체 집 Bird View, 로봇 상태를 보여 주는 Robot View, 사람 상태를 보여 주는 Human View, 사실 Caption, 공개 공동 목표, 고정 Action Candidate다. 화면의 객체 ID와 행동의 객체 ID는 일치한다. 사람의 미래 계획·GT·채점 결과는 모델 입력에서 제외한다.","",
      "현재 출판한 에피소드는 과제마다 source_layout_0 한 개다. 초기 위치는 episode 객체 pose에 분리되어 있으며, 새로운 위치 variation은 도달 가능성·충돌·완수 가능성을 별도로 확인한 뒤 실행해야 한다.","",
      "[전체 상태·사람 정책](manifest.json) · [로봇 입력 계약](public.json) · [자산 근거](asset-audit.json)",""]
    for task in tasks:
        names={o["id"]:o["name_ko"] for o in task["objects"]}
        lines += [f"## {task['episode_id']} · {task['title_ko']}","",task["ultimate_goal_ko"],"",task["context_ko"],"",
                  "| 물체 ID | 물체 | 초기 위치 |", "|---|---|---|"]
        lines += [f"| {o['id']} | {o['name_ko']} | {o['initial_support']} ({o['initial_room']}) |" for o in task["objects"]]
        lines += ["","최종 상태:",""]+[f"- {g['label_ko']}" for g in task["goals"]]
        lines += ["","사람의 사전 선언 작업(평가용 비공개 계획):",""]+[f"{i+1}. `{h['action']}`" for i,h in enumerate(task["human_plan"])]
        lines += ["","이미 끝난 작업은 건너뛰고, 물체 점유가 충돌하면 기다린다. 로봇은 가능한 다른 작업을 수행할 수 있다.",""]
    return "\n".join(lines)


def validate_contract(episodes, tasks, public):
    """Reject malformed relations, leaked plans and action menus before simulation."""
    checks=[]
    forbidden={"human_plan","complementary_gt","reference_actions","next_expected_action","goal_flags"}
    def inspect_public(value):
        if isinstance(value,dict):
            assert not forbidden.intersection(value), forbidden.intersection(value)
            for item in value.values(): inspect_public(item)
        elif isinstance(value,list):
            for item in value: inspect_public(item)
    for ep,task,view in zip(episodes,tasks,public):
        objects={o["id"]:o for o in task["objects"]}
        bins={c["id"]:c for c in task["containers"]}
        places={p["id"]:p for p in task["locations"]}
        assert len(objects)==12 and len(bins)==2
        assert len(ep["rigid_objs"])==len(ep["name_to_receptacle"])==len(objects)
        assert len({o["object_handle"] for o in objects.values()})==len(objects)
        primary={}
        for g in task["goals"]:
            assert g["relation"] in {"on","inside","contents_exact","empty_hands"}
            if g["relation"]=="empty_hands": continue
            assert g["object_id"] in objects
            if g["relation"]=="on":
                assert g["target_id"] in places
            else:
                assert g["target_id"] in bins
            if g["relation"] in {"on","inside"}:
                assert g["object_id"] not in primary
                primary[g["object_id"]]=g
            if g["relation"]=="contents_exact":
                assert len(g["member_ids"])==len(set(g["member_ids"]))
                assert set(g["member_ids"]).issubset(set(objects)-set(bins))
                expected={x["object_id"] for x in task["goals"] if x["relation"]=="inside" and x["target_id"]==g["target_id"]}
                assert set(g["member_ids"])==expected
            assert not {"agent","requires","assigned_role"}.intersection(g)
        assert set(primary)==set(objects)
        assert sum(g["relation"]=="empty_hands" for g in task["goals"])==1
        assert len(view["options"])==len(set(view["options"]))
        assert all(h["action"] in view["options"] for h in task["human_plan"])
        assert task["evaluation"]["mandatory_precedence_edges"]==[]
        inspect_public(view)
        for action in view["options"]:
            words=action.split()
            if words[0] in {"WAIT","FINISH"}:
                assert len(words)==1
                continue
            assert len(words)==3 and words[1] in objects
            assert words[0] in {"MOVE","PLACE","PACK"}
            assert words[2] in (bins if words[0]=="PACK" else places)
            if words[0]=="PACK": assert words[1] not in bins
        # Every object has alternatives: the menu cannot encode only final GT.
        for obj in objects:
            moves=[a for a in view["options"] if a.startswith(f"MOVE {obj} ")]
            assert len(moves)>=3
        checks.append(dict(episode_id=task["episode_id"],physical_objects=len(objects),predicates=len(task["goals"]),
                           human_actions=len(task["human_plan"]),public_private_boundary=True,
                           all_objects_have_unique_final_relation=True,no_actor_or_order_constraints=True,
                           static_menu_contains_wrong_destinations=True))
    return dict(status="passed",checks=checks,native_geometry_and_feasibility="must be verified in reference execution")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source=(ROOT/"data/hri/train_2k.json.gz").read_bytes()
    assert sha256(source).hexdigest()==TRAIN_SHA
    raw=json.loads(gzip.decompress(source))
    originals={int(e["episode_id"]):e for e in raw["episodes"] if e["scene_id"]==SCENE}
    furniture=read(ROOT/"scenarios/household-long/furniture.json")
    supports={r["handle"]:(node,r["room"]) for node,r in furniture.items() if r["handle"]!="floor"}
    categories={r["id"]:r["clean_category"] for r in csv.DictReader((METADATA/"object_categories_filtered.csv").open())}
    products={r["id"]:r["name"] for r in csv.DictReader((METADATA/"fpmodels-with-decomposed.csv").open())}
    templates=read(SOURCE_ASSETS/"manifest.json")["template_config_paths"]
    keys=sorted({k for c in CASES for k in c["items"]})
    catalog={k:curated_source_info(k,originals,templates,categories,products,supports) for k in keys}
    asset_manifest,bin_provenance=prepare_assets()
    rows=[compile_case(c,originals,catalog,furniture,raw) for c in CASES]
    episodes,tasks,public=[list(x) for x in zip(*rows)]
    validation=validate_contract(episodes,tasks,public)
    payload=gzip.compress(json.dumps(dict(config=raw["config"],episodes=episodes),ensure_ascii=False,separators=(",",":")).encode(),mtime=0)
    (OUT/"episodes.json.gz").write_bytes(payload)
    common=dict(schema_version=1,scene_id=SCENE,dataset_sha256=sha256(payload).hexdigest(),source_train_sha256=TRAIN_SHA,
                assets="../../data/hri-household-state/assets",metadata="../../data/hri-household-state/metadata",scenario_count=5,episode_count=5)
    write(OUT/"manifest.json",dict(common,scenarios=tasks))
    write(OUT/"public.json",dict(common,native_dataset="episodes.json.gz",native_manifest="manifest.json",public_fields=["goal","options","object_catalog","location_catalog"],scenarios=public))
    write(OUT/"asset-audit.json",dict(common,source_asset_audit="../household-themed/asset-audit.json",objects=[catalog[k][0] for k in keys],procedural_bins=bin_provenance))
    write(OUT/"schema-audit.json",dict(common,**validation))
    (OUT/"README.md").write_text(description(tasks))
    for task,view in zip(tasks,public):
        print(task["episode_id"],view["complexity"],"options",len(view["options"]))
    print("dataset_sha256",common["dataset_sha256"])


if __name__=="__main__":
    main()
