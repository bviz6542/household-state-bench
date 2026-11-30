"""Pure design compiler for a NEW suite using Drive pr1's final-state protocol.

compile_design(design, source_task, asset_catalog) returns two JSON dictionaries.
validate_suite(private_tasks, public_tasks) checks exactly the five9501..9505
designs. Neither function reads files, builds episodes or initializes a runtime.
Only on/inside/exact-contents/empty-hands are modeled: no wash/cook/install/type
or hidden-packing condition. Native placement, collision and reach remain pending.
"""
from copy import deepcopy
import hashlib
import json
import re

SUITE_ID='household_state_protocol_refinement_v1'
SOURCE_MANIFEST_SHA256='a88baddb0cb0878750dd57f61abaeda74d5e2f9df433796d688238cd672e87dc'
SOURCE_CONTRACT_SHA256='75a237506bb44ae7b4b28fdffe8872923a9a4e516f0762be12f3bda1415995da'
SOURCE_TASK_SHA256={
    '9501':'09190a432d974ad637c9bbedbfecd2f64f15b0025fda813d1e3838d2a864afd6',
    '9502':'0bbf7e4b0275b02e54d775f8fba2359dc666a9dcaacb42a42314199d31178363',
    '9503':'a9342ee4ba4cb9bed34f75a4f5c0298b2eed0cd576218d47da865c6e86a7ef50',
    '9504':'864e88df0cd95db3804868180b85a7b5f6d4472a422ce2149cd49ffe7ec3b6dd',
    '9505':'11aee98533bb34e0d27e0cdd90a3f4ab2102cd986c62150a2e8c38c371827253'}
SOURCE_DESTINATIONS={
    '9501':(19,'c785a1d5d20956a32dd566d77d414dc040ab62400c0d7d786b9944b731722d3d'),
    '9502':(18,'2758cf6cea1cc04e0300d09525ecdff3dfb3214f9d7ffa276a0d44f89700bc44'),
    '9503':(19,'1954113b38d2547a0c5810db144745b180fdf90d49b9da2d28f41464c5af3099'),
    '9504':(18,'f50cb95c3dc90cf4146b16f634841ef8a476e0cba58d22892cee60486140e470'),
    '9505':(19,'43a79aa3d77e27d1137dbee095b142695f00ee3e139ad53f1bd16945384663ed')}
SOURCE_LOCATIONS_SHA256='bd3f8c0faf9af26566dc82271dd862401c96da89051da45d63bd99bf2b100db0'
SOURCE_CONTAINERS_SHA256='ed8b3d9601a03b7038bd13ad15d3048c9e84c9ce66dce5b7b977572fcf5a2d82'
SOURCE_SMALL_CONTAINERS_SHA256='71864de85e49680ccae2fc418095c41712d9cfa84fbed0605dc5b2397830d4d0'
EVALUATION=dict(type='native_final_relations',actor_free=True,mandatory_precedence_edges=[],
    contents_exact=True,goals_recomputed_from_current_state=True,reference_sequence_is_not_gt=True)
HUMAN_POLICY=dict(order='declared',skip_achieved=True,wait_for_exclusive_ownership=True,plan_visible_to_robot=False)
CAPTION_POLICY=dict(source='current simulator facts',fields=['object_id','name','position','support','inside',
    'held_by','human_current_action','robot_current_action'],exclude=['future_human_plan','complementary_gt','goal_flags','recommended_action'])
GEOMETRY_SEMANTICS=dict(container='open rigid bin',packing='geometric containment',
    carry='kinematic relation tracking of contained real rigid objects',closed_bag_simulation=False)
GENERAL_GOAL=("You are Spot, the robot collaborating with the resident. Achieve the complete final state below. "
    "Either partner may perform any action; no actor or independent-action order is prescribed. "
    "The resident is also working: observe the current images and factual state captions to complement their actions. "
    "Keep each bin's contents exactly as specified: no missing or extra objects. Contents move with a carried bin. "
    "Packing may happen before or after moving a bin, provided the final state is correct. "
    "Do not take an object or bin while the other partner is holding it. "
    "MOVE or PACK can finish placing the object you are already holding after a failed action; release it before picking another. "
    "Finish only after all final conditions hold and both partners have empty hands.")
DESIGN_KEYS={'id','slug','title','ultimate_ko','ultimate_en','context_ko','items','bins','loose','human','initial_supports'}
PUBLIC_KEYS={'episode_id','case_id','title_ko','goal','options','object_catalog','location_catalog','action_grammar','complexity'}
PRIVATE_KEYS={'schema_version','suite_id','artifact_kind','native_ready','seed','episode_id','case_id','scenario_id','slug','title_ko',
    'ultimate_goal_ko','ultimate_goal_en','context_ko','parent_source','objects','containers','locations','destinations','goals','goal_count',
    'human_plan','human_policy','evaluation','caption_policy','geometry_semantics','initial_variation','geometry_pending','instruction'}
OBJECT_KEYS={'id','name_en','name_ko','asset_binding_id','is_container','initial_support','initial_room'}
GRAMMAR=['MOVE object_id furniture_id','PACK object_id bin_id','WAIT','FINISH']


def _need(value,message):
    if not value:raise ValueError(message)


def _hash(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _id(value):
    _need(type(value) is str and re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',value) is not None,'Invalid logical ID')
    return value


def _indexed(rows):
    _need(type(rows) is list and all(type(r) is dict for r in rows),'Expected JSON object rows')
    ids=[r['id'] for r in rows];_need(len(ids)==len(set(ids)),'Duplicate logical rows')
    return {r['id']:r for r in rows}


def _container_copies(source):
    objects=_indexed(source['objects']);result=[]
    for original in source['containers']:
        row={k:deepcopy(v) for k,v in original.items() if k!='object_handle'}
        obj=objects[row['id']];row['asset_binding_id']=obj['asset_id']
        row['asset_definition']={k:deepcopy(obj[k]) for k in ('asset_id','template_config','render_asset','native_category')}
        result.append(row)
    return result


def _menu(objects,destinations,containers):
    return ([f'MOVE {o["id"]} {p["id"]}' for o in objects for p in destinations]
        +[f'PACK {o["id"]} {c["id"]}' for o in objects if not o['is_container'] for c in containers]+['WAIT','FINISH'])


def _goal_text(task):
    objects=_indexed(task['objects']);places=_indexed(task['locations']);lines=[]
    for container in task['containers']:
        key=container['id'];exact=next(g for g in task['goals'] if g['relation']=='contents_exact' and g['object_id']==key)
        target=next(g['target_id'] for g in task['goals'] if g['relation']=='on' and g['object_id']==key)
        members=', '.join(f'{m} ({objects[m]["name_en"]})' for m in exact['member_ids'])
        lines.append(f'{key}, the {objects[key]["name_en"]}, must contain exactly [{members}] and be on {target} ({places[target]["name_en"]}).')
    for goal in task['goals']:
        if goal['relation']=='on' and not objects[goal['object_id']]['is_container']:
            key,target=goal['object_id'],goal['target_id']
            lines.append(f'{key} ({objects[key]["name_en"]}) must be on {target} ({places[target]["name_en"]}), outside both bins.')
    return task['ultimate_goal_en']+'\n'+'\n'.join(lines)+'\n'+GENERAL_GOAL


def _public(task):
    return dict(episode_id=task['episode_id'],case_id=task['case_id'],title_ko=task['title_ko'],goal=_goal_text(task),
        options=_menu(task['objects'],task['destinations'],task['containers']),
        object_catalog=[{k:o[k] for k in ('id','name_en','name_ko','is_container')} for o in task['objects']],
        location_catalog=[{k:p[k] for k in ('id','name_en','name_ko')} for p in task['destinations']],
        action_grammar=GRAMMAR[:],complexity=dict(physical_objects=12,containers=2,final_predicates=15,
            human_planned_actions=4,initial_rooms=len({o['initial_room'] for o in task['objects']})))


def compile_design(design,source_task,asset_catalog):
    """Compile logical support declarations, never source world poses/handles.

    Existing source destinations are kept in order. A newly declared support or
    goal destination, if in the same52-location registry, is appended in registry
    order. Every object gets every destination; ordinary items get either bin.
    asset_catalog is a direct logical-key→row mapping, not a native episode.
    """
    _need(type(design) is dict and set(design)==DESIGN_KEYS,'Design must use exactly the declared design fields')
    case=str(design['id']);_need(case in SOURCE_TASK_SHA256 and _hash(source_task)==SOURCE_TASK_SHA256[case],
        'Exact pinned Drive source case required; changed source/runtime definitions rejected')
    _need(type(design['id']) in (str,int) and source_task['case_id']==case,'Source case mismatch')
    for name in ('slug','title','ultimate_ko','ultimate_en','context_ko'):
        _need(type(design[name]) is str and bool(design[name].strip()),'Missing design text: '+name)
    items=design['items'];_need(type(items) is list and len(items)==len(set(items))==10,'Exactly ten unique ordinary item IDs')
    for key in items:_id(key)
    bins=_indexed(design['bins']);source_bins=_indexed(source_task['containers'])
    _need(set(bins)==set(source_bins)=={'bin_1','bin_2'} and not set(items)&set(bins),'Two original real open bins, distinct from ordinary items')
    places=_indexed(source_task['locations']);members=[]
    for row in bins.values():
        _need(set(row)=={'id','members','target'} and row['target'] in places,'Malformed bin/unknown target')
        _need(type(row['members']) is list and row['members'],'Each exact-content list must be explicit and nonempty')
        members.extend(row['members'])
    loose=design['loose'];_need(type(loose) is list and all(isinstance(r,(list,tuple)) and len(r)==2 for r in loose),'Loose rows are [item_id,target]')
    ordinary=members+[r[0] for r in loose]
    _need(len(ordinary)==len(set(ordinary))==10 and set(ordinary)==set(items),'Every ordinary item needs exactly one inside/on goal')
    _need(all(target in places for _,target in loose),'Unknown loose target')
    supports=design['initial_supports'];_need(type(supports) is dict and set(items)<=set(supports)<=set(items)|set(bins),'Explicit supports for all ten items only, with optional original bin supports')
    _need(all(value in places for value in supports.values()),'Initial supports must be in the source registry')
    old_objects=_indexed(source_task['objects']);objects=[]
    for key in items:
        _need(key in asset_catalog,'Missing explicit catalog binding: '+key)
        row=asset_catalog[key]
        _need(all(type(row[n]) is str and bool(row[n].strip()) for n in ('name_en','name_ko','asset_binding_id')),'Catalog needs real names/binding ID')
        support=supports[key]
        objects.append(dict(id=key,name_en=row['name_en'],name_ko=row['name_ko'],asset_binding_id=row['asset_binding_id'],
            is_container=False,initial_support=support,initial_room=places[support]['room']))
    for key in source_bins:
        source=old_objects[key];support=source['initial_support']
        _need(key not in supports or supports[key]==support,'Do not alter source bins logical initial supports')
        objects.append(dict(id=key,name_en=source['name_en'],name_ko=source['name_ko'],asset_binding_id=source['asset_id'],
            is_container=True,initial_support=support,initial_room=places[support]['room']))
    registry=_indexed(objects);goals=[]
    def goal(relation,obj,target,group,**extra):
        if relation=='inside':label=f'{registry[obj]["name_ko"]} → {registry[target]["name_ko"]} 안'
        elif relation=='on':label=f'{registry[obj]["name_ko"]} → {places[target]["name_ko"]}'
        elif relation=='contents_exact':label=f'{registry[obj]["name_ko"]}: 지정 물품만 포함'
        else:label='두 주체 모두 빈손'
        goals.append(dict(id=f'g{len(goals)+1:02}',index=len(goals),relation=relation,object_id=obj,target_id=target,
            group_id=group,label_en=f'{obj} {relation} {target}',label_ko=label,**extra))
    for key in source_bins:
        row=bins[key]
        for member in row['members']:goal('inside',member,key,key)
        goal('contents_exact',key,key,key,member_ids=deepcopy(row['members']))
        goal('on',key,row['target'],key)
    for key,target in loose:goal('on',key,target,'loose')
    goal('empty_hands',None,None,'finish')
    needed={o['initial_support'] for o in objects}|{g['target_id'] for g in goals if g['relation']=='on'}
    destinations=deepcopy(source_task['destinations']);present={p['id'] for p in destinations}
    destinations.extend(deepcopy(p) for p in source_task['locations'] if p['id'] in needed-present)
    human=design['human'];_need(type(human) is list and len(human)==4 and all(type(a) is str for a in human),'Exactly four private human action strings')
    private=dict(schema_version=1,suite_id=SUITE_ID,artifact_kind='DESIGN_BLUEPRINT_NOT_NATIVE_EPISODE',
        native_ready=False,seed=None,episode_id=case,case_id=case,scenario_id=case,slug=design['slug'],title_ko=design['title'],
        ultimate_goal_ko=design['ultimate_ko'],ultimate_goal_en=design['ultimate_en'],context_ko=design['context_ko'],
        parent_source=dict(source_case_id=case,manifest_sha256=SOURCE_MANIFEST_SHA256,canonical_task_sha256=SOURCE_TASK_SHA256[case],
            pure_contract_sha256=SOURCE_CONTRACT_SHA256),objects=objects,containers=_container_copies(source_task),
        locations=deepcopy(source_task['locations']),destinations=destinations,goals=goals,goal_count=15,
        human_plan=[dict(id=f'h{i+1}',action=a,skip_if_achieved=True) for i,a in enumerate(human)],
        human_policy=deepcopy(source_task['human_policy']),evaluation=deepcopy(source_task['evaluation']),
        caption_policy=deepcopy(source_task['caption_policy']),geometry_semantics=deepcopy(source_task['geometry_semantics']),
        initial_variation=dict(id='pending_geometry',seed=None,logical_supports_only=True),
        geometry_pending=['new world poses','collision/nonoverlap','reach and support','bin containment/fit','native generation and validation'])
    private['instruction']=_goal_text(private)
    public=_public(private);_validate_pair(private,public)
    return private,public


def _validate_pair(task,public):
    _need(type(task) is dict and set(task)==PRIVATE_KEYS,'No extra runtime, actor, order or inherited native blueprint fields')
    case=task['case_id'];_need(case in SOURCE_TASK_SHA256,'Unknown protocol theme')
    _need(task['suite_id']==SUITE_ID and task['artifact_kind']=='DESIGN_BLUEPRINT_NOT_NATIVE_EPISODE'
        and task['native_ready'] is False and task['seed'] is None,'Blueprint must remain nonnative with no seed')
    _need(task['episode_id']==task['scenario_id']==case,'Logical case identity differs')
    _need(task['parent_source']==dict(source_case_id=case,manifest_sha256=SOURCE_MANIFEST_SHA256,
        canonical_task_sha256=SOURCE_TASK_SHA256[case],pure_contract_sha256=SOURCE_CONTRACT_SHA256),'Source lineage changed')
    _need(task['evaluation']==EVALUATION and task['human_policy']==HUMAN_POLICY
        and task['caption_policy']==CAPTION_POLICY and task['geometry_semantics']==GEOMETRY_SEMANTICS,'Source scoring/human/caption/geometry protocol changed')
    objects=_indexed(task['objects']);containers=_indexed(task['containers']);places=_indexed(task['locations'])
    _need(len(objects)==12 and set(containers)=={'bin_1','bin_2'},'Exactly12 logical objects/two bins')
    _need(_hash(task['locations'])==SOURCE_LOCATIONS_SHA256,'Original scene location metadata changed')
    expected_container=SOURCE_SMALL_CONTAINERS_SHA256 if case=='9503' else SOURCE_CONTAINERS_SHA256
    _need(_hash(task['containers'])==expected_container,'Original open-bin geometry/asset bindings changed')
    for row in objects.values():
        _need(set(row)==OBJECT_KEYS,'Object rows may not inherit source native IDs/handles/poses/dataset flags')
        _need(type(row['is_container']) is bool and row['is_container'] is (row['id'] in containers),'Container capability differs')
        _need(row['initial_support'] in places and row['initial_room']==places[row['initial_support']]['room'],'Unknown support/room')
        _need(all(type(row[k]) is str and row[k] for k in ('name_en','name_ko','asset_binding_id')),'Missing asset labels/binding')
    goals=task['goals'];_need(len(goals)==task['goal_count']==15,'Exactly15 final predicates')
    primary={};exact={};empty=[]
    for index,g in enumerate(goals):
        allowed={'id','index','relation','object_id','target_id','group_id','label_en','label_ko'}
        if g['relation']=='contents_exact':allowed.add('member_ids')
        _need(set(g)==allowed and g['id']==f'g{index+1:02}' and g['index']==index,'Goal shape/actor/order constraint differs')
        relation,obj,target=g['relation'],g['object_id'],g['target_id']
        _need(relation in {'on','inside','contents_exact','empty_hands'},'Only final-state relations')
        if relation=='empty_hands':
            _need(obj is None and target is None,'Empty-hands goal is joint, not assigned');empty.append(g);continue
        _need(obj in objects,'Goal object missing')
        if relation in {'on','inside'}:
            _need(obj not in primary,'Object has duplicate primary final relations');primary[obj]=g
            _need(target in (places if relation=='on' else containers),'Goal destination missing')
            if relation=='inside':_need(obj not in containers,'Cannot PACK a bin')
        else:
            _need(obj==target and obj in containers and obj not in exact,'Exact contents must bind each real bin once')
            _need(type(g['member_ids']) is list and len(g['member_ids'])==len(set(g['member_ids'])),'Duplicate exact contents')
            exact[obj]=g['member_ids']
    _need(set(primary)==set(objects) and len(empty)==1 and set(exact)==set(containers),'Missing/duplicate object, exact-content or release goal')
    for key,members in exact.items():
        _need(set(members)=={g['object_id'] for g in primary.values() if g['relation']=='inside' and g['target_id']==key},'Inside/exact-content mismatch')
        _need(primary[key]['relation']=='on','Every real bin must end on furniture')
        _need(objects[key]['initial_support']=={'bin_1':'table_10','bin_2':'table_32'}[key],'Bin logical source support changed')
        _need(objects[key]['asset_binding_id']==containers[key]['asset_binding_id'],'Bin asset binding inconsistent')
    base_count,base_sha=SOURCE_DESTINATIONS[case];dest=task['destinations'];_indexed(dest)
    _need(_hash(dest[:base_count])==base_sha,'Original full menu destinations changed/masked')
    required={o['initial_support'] for o in objects.values()}|{g['target_id'] for g in primary.values() if g['relation']=='on'}
    base_ids={p['id'] for p in dest[:base_count]}
    expected_additions=[p for p in task['locations'] if p['id'] in required-base_ids]
    _need(dest[base_count:]==expected_additions,'Append only required known source locations, in registry order')
    human=task['human_plan'];_need(len(human)==4,'Exactly four private human priorities')
    menu=_menu(task['objects'],dest,task['containers'])
    for i,row in enumerate(human,1):
        _need(set(row)=={'id','action','skip_if_achieved'} and row['id']==f'h{i}' and row['skip_if_achieved'] is True
            and row['action'] in menu,'Human action shape/capability differs')
    _need(task['initial_variation']==dict(id='pending_geometry',seed=None,logical_supports_only=True),'No native pose/seed inheritance')
    _need(not {'rigid_objs','dataset_sha256','source_goal_flags','initial_position','native_episode','reference_result','statistics'}&set(task),'No inherited native result/layout')
    _need(set(public)==PUBLIC_KEYS,'Public task must use only original public keys; no private metadata')
    _need(public==_public(task) and task['instruction']==public['goal'],'Public projection/menu/goal differs or leaks private data')
    return dict(case_id=case,objects=12,goals=15,human_actions=4,options=len(menu),destinations=len(dest),
        actor_free=True,no_mandatory_precedence=True,public_private_boundary=True,native_ready=False)


def validate_suite(private,public):
    """Validate lists of five paired blueprints/public tasks, never native state."""
    _need(type(private) is list and type(public) is list and len(private)==len(public)==5,'A complete suite contains five paired tasks')
    _need({t['case_id'] for t in private}==set(SOURCE_TASK_SHA256),'Preserve the five source protocol themes/IDs exactly')
    checks=[_validate_pair(task,view) for task,view in zip(private,public)]
    return dict(status='PASS',suite_id=SUITE_ID,cases=checks,native_ready=False,native_episodes_generated=0)
