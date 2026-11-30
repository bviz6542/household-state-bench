"""Full-reference file/source/actual-prerequisite gates; no native imports."""
import gzip
import json
import math
from pathlib import Path,PurePosixPath
import re

from .hygiene_plan import REQUIRED_SOURCES,PHASES,sha
from .hygiene_gestures import validate_motion_rows
from .hygiene_reference import CONTROLS,ROBOT_API_SOURCE_SHA256,HUMAN_API_SOURCE_SHA256
from .hygiene_workflow import ITEMS,POLICIES,PHASES as WORK_PHASES

REFERENCE_SOURCES=REQUIRED_SOURCES+('scripts/run_hygiene_reference.py',
 'src/household_state_bench/hygiene_reference.py','src/household_state_bench/hygiene_reference_plan.py',
 'src/household_state_bench/hygiene_reference_world.py','src/household_state_bench/family_navigation.py',
 'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py',
 'benchmark/scenarios/after_work_hygiene_v1/definition.json',
 'benchmark/scenarios/after_work_hygiene_v1/inference_protocol.json',
 'benchmark/scenarios/after_work_hygiene_v1/private/adaptive_human_policies.json',
 'benchmark/scenarios/after_work_hygiene_v1/checklist.json')
GEOMETRY_FIELDS=('source_episode_id','work_furniture','fixtures','regions','source_item_offsets_m',
 'region_xy_tolerance_m','human_initial_offset_m','robot_initial_offset_m','human_yaw_radians','robot_yaw_radians')
ASSET_IDS=ITEMS+('brush_rest','towel_receiver_fixture','basin_fixture','faucet_fixture','mirror_fixture')


def exact_json(path,digest):
    if not isinstance(digest,str) or not re.fullmatch('[a-f0-9]{64}',digest) or sha(path)!=digest:
        raise ValueError('Exact raw JSON SHA required: '+str(path))
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _xyz(value):
    return isinstance(value,list) and len(value)==3 and all(type(x) in (int,float) and math.isfinite(x) for x in value)


def _numeric_tree(value):
    if type(value) in (int,float) and math.isfinite(value):return (),[value]
    if not isinstance(value,list) or not value:raise ValueError('Finite nonempty restore numeric arrays required')
    children=[_numeric_tree(v) for v in value]
    if len({shape for shape,unused in children})!=1:raise ValueError('Ragged restore arrays')
    return (len(value),)+children[0][0],[v for shape,values in children for v in values]


def validate_reference_controls(layout,plan):
    if layout.get('stage')!='REVIEWED_LAYOUT_CANDIDATE':raise ValueError('Reviewed frozen layout candidate required')
    offsets=layout.get('approach_offsets_m',{})
    if set(offsets)!=set(layout['regions']):raise ValueError('Explicit approaches for every declared region required')
    for value in offsets.values():
        if set(value)!={'0','1'} or not all(_xyz(v) for v in value.values()):
            raise ValueError('Both actor approach offsets must be explicit finite xyz values')
    camera=layout.get('reference_overhead',{})
    if set(camera)!={'eye','target'} or not all(_xyz(v) for v in camera.values()):raise ValueError('Explicit whole-house camera required')
    if math.hypot(camera['eye'][0]-camera['target'][0],camera['eye'][2]-camera['target'][2])<1e-6:
        raise ValueError('Singular vertical bird camera is not allowed')
    target=layout.get('reference_human_work_target',{})
    if set(target)!={'mode','offset_m'} or target['mode']!='observed_human_root_plus_offset' or not _xyz(target['offset_m']):
        raise ValueError('Frozen current-human camera target rule required')
    if plan.get('control_parameters')!=CONTROLS:raise ValueError('Full source-defined control parameters must be frozen exactly')
    if plan.get('observation_condition') not in ('identity_captioned','raw_vision'):
        raise ValueError('Reference exports one static mission/grammar prompt; no dynamic private captions')
    if plan.get('private_policy') not in POLICIES:raise ValueError('Explicit private adaptive human policy required')


def validate_prerequisites(path,expected,*,require_exited=True):
    proof=exact_json(path,expected)
    if proof.get('kind')!='independent_actual_hygiene_prerequisites' or proof.get('status')!='PASS':
        raise ValueError('Actual independent prerequisite PASS required')
    for mode,status in (('layout','LAYOUT_PROBE_PASS'),('gesture_component','GESTURE_COMPONENTS_PASS')):
        row=proof[mode];folder=Path(row['folder'])
        result=exact_json(folder/'result.json',row['result_sha256'])
        freeze=exact_json(folder/'execution_freeze.json',row['freeze_sha256'])
        cleanup=exact_json(folder/'owned_cleanup.json',row['cleanup_sha256'])
        exitproof=exact_json(row['owned_exit'],row['owned_exit_sha256'])
        if result.get('status')!=status or result.get('reference_rollout') is not False or result.get('work_commits')!=0:
            raise ValueError('Wrong prerequisite scope/result')
        pid=freeze.get('pid')
        if type(pid) is not int or pid<=0 or cleanup.get('pid')!=pid or cleanup.get('owned_environment_closed') is not True or cleanup.get('errors'):
            raise ValueError('Owned prerequisite cleanup invalid')
        if (type(exitproof.get('pid')) is not int or exitproof['pid']!=pid or type(exitproof.get('actual_returncode')) is not int or exitproof['actual_returncode']!=0
                or exitproof.get('owned_pid_absent') is not True or exitproof.get('plan_sha256')!=freeze.get('plan_sha256')):
            raise ValueError('Actual prerequisite parent returncode/owned exit/plan link missing')
        if require_exited and Path('/proc').joinpath(str(pid)).exists():raise ValueError('Prior prerequisite PID exists; never restart or signal')
        frames=exact_json(folder/'native_asset_frame_diagnostics.json',row['frame_diagnostics_sha256'])
        if set(frames)!=set(ASSET_IDS):raise ValueError('All eleven actual asset/frame observations required')
        for item in ASSET_IDS:
            if (frames[item].get('status')!='FRAME_BOUND' or frames[item].get('FRAME_BOUND') is not True
                    or frames[item].get('native_authority') is not True or frames[item].get('observation',{}).get('collection_mode')!='LIVE_SDK_CLASS_DESCRIPTOR_BOUND'):
                raise ValueError('Actual live native asset class/frame authority required: '+item)
            if item in ITEMS and frames[item].get('anchor_ready') is not True:
                raise ValueError('Actual checked native tool frame/markers required: '+item)
        if mode=='gesture_component':
            if set(result.get('phases',[]))!=set(PHASES):raise ValueError('All eight actual gesture prerequisites required')
            for phase in PHASES:
                data=exact_json(folder/('gesture_'+phase+'.json'),row['phase_sha256'][phase])
                restore=exact_json(folder/('gesture_'+phase+'_restore.json'),row['restore_sha256'][phase])
                validate_motion_rows(data['rows'],data['declared_tolerance_m'])
                if data.get('trajectory_complete') is not True or restore.get('restore_verified') is not True:
                    raise ValueError('Incomplete actual gesture/restore')
                if data.get('gesture_component_only') is not True or data.get('workflow_committed') is not False:
                    raise ValueError('Gesture prerequisite is not a full-work commit')
                unused_work,tool,held=WORK_PHASES[phase]
                if type(data.get('samples')) is not int or data['samples']!=len(data['rows']) or data['samples']<3:
                    raise ValueError('Actual component sample count differs')
                for index,sample in enumerate(data['rows']):
                    expected_id=frames[tool]['observation']['native_object_id'] if tool else None
                    if sample.get('native_id')!=expected_id or sample.get('same_id_held') is not held:raise ValueError('Component actual tool/grasp ID differs')
                    if type(sample.get('tick')) is not int or type(sample.get('native_time_seconds')) not in (int,float) or not math.isfinite(sample['native_time_seconds']):
                        raise ValueError('Actual component clock/tick missing')
                    if index and (sample['tick']!=data['rows'][index-1]['tick']+1 or abs(sample['native_time_seconds']-data['rows'][index-1]['native_time_seconds']-CONTROLS['native_dt_seconds'])>1e-6):
                        raise ValueError('Actual component clock/tick sequence differs')
                before,after=restore['before'],restore['after']
                if set(before)!=set(after) or set(before)!={'joints','offset','base','articulated_transform'}:raise ValueError('Restore fields incomplete')
                for key in before:
                    shape,a=_numeric_tree(before[key]);other,b=_numeric_tree(after[key])
                    if shape!=other or max(abs(x-y) for x,y in zip(a,b))>1e-5:raise ValueError('Actual numeric pose restore differs')
    return proof


def _seed_receipt(repo,plan):
    value=exact_json(plan['seed_inventory'],plan['seed_inventory_sha256']);seed=plan['seed']
    if (value.get('kind')!='household_state_bench.seed_inventory' or value.get('status')!='UNUSED_SEED_CONFIRMED'
            or type(value.get('candidate_seed')) is not int or value['candidate_seed']!=seed or value.get('inventory_scope')!='local_and_remote_owned_project_records'
            or value.get('remote_inventory_completed') is not True):raise ValueError('Actual local/remote unused-seed receipt required')
    for key in ('consumed_seeds','protected_seeds'):
        rows=value.get(key)
        if not isinstance(rows,list) or any(type(x) is not int for x in rows) or seed in rows:raise ValueError('Consumed/protected or malformed seed receipt')
    evidence=value.get('evidence',{})
    if set(evidence)!={'local','remote'}:raise ValueError('Hash-linked actual local and remote inventories required')
    for row in evidence.values():
        relative=row['path'];parts=PurePosixPath(relative)
        if parts.is_absolute() or '..' in parts.parts or ':' in relative or chr(92) in relative:raise ValueError('Unsafe seed evidence path')
        target=(repo/relative).resolve()
        if not target.is_relative_to(repo) or sha(target)!=row['sha256']:raise ValueError('Actual seed inventory evidence changed')
    return value


def _external_inputs(repo,plan,layout):
    runtime=exact_json(plan['runtime'],plan['runtime_sha256']);pins=plan.get('runtime_file_sha256',{})
    for path,digest in pins.items():
        if sha(path)!=digest:raise ValueError('External native input changed: '+path)
    for key in ('dataset','humanoid_urdf','humanoid_motion'):
        if str(Path(runtime[key]).resolve()) not in pins:raise ValueError('Exact external runtime input not frozen: '+key)
    with gzip.open(runtime['dataset'],'rt',encoding='utf-8') as stream:source=json.load(stream)
    episodes=[r for r in source['episodes'] if str(r.get('episode_id'))==str(layout['source_episode_id'])]
    if len(episodes)!=1:raise ValueError('One exact source scene scaffold required')
    scene=str((Path(runtime['scenes_dir'])/Path(episodes[0]['scene_dataset_config']).name).resolve())
    if scene not in pins:raise ValueError('Exact resolved scene config not frozen')
    manifest=json.loads((repo/'assets/after_work_hygiene_v1.json').read_text(encoding='utf-8'));assets=[]
    for row in manifest['assets']:
        root=repo if row['root']=='repository' else Path(runtime['upstream_handoff_root'])
        for key,digest in (('mesh','mesh_sha256'),('object_config','config_sha256'),('collision_mesh','collision_sha256')):
            if key in row and sha(root/row[key])!=row[digest]:raise ValueError('Declared asset bytes changed: '+row['id'])
        config=(root/row['object_config']).resolve();value=json.loads(config.read_text(encoding='utf-8'));resolved={}
        for field,key,digest in (('render_asset','mesh','mesh_sha256'),('collision_asset','collision_mesh','collision_sha256')):
            key=key if key in row else 'mesh';digest=digest if digest in row else 'mesh_sha256'
            actual=(config.parent/value[field]).resolve();expected=(root/row[key]).resolve()
            if not actual.samefile(expected) or sha(actual)!=row[digest]:raise ValueError('Config-relative native payload mismatch')
            resolved[field]=dict(actual_path=str(actual),sha256=sha(actual))
        assets.append(dict(id=row['id'],actual_config=str(config),config_sha256=sha(config),resolved=resolved))
    return dict(runtime_files=dict(pins),actual_scene_config=scene,assets=assets,native_imports_at_receipt=0)


def validate_plan(repo,path,digest,*,receipts=None):
    repo,path=Path(repo).resolve(),Path(path);p=exact_json(path,digest)
    if p.get('kind')!='hygiene_full_native_reference' or p.get('execution_review_status')!='PASS':raise ValueError('Separate reviewed full-reference plan required')
    if p.get('physical_gpu')!=0 or p.get('gpu_uuid')!='GPU-87736b57-143b-db07-62c0-3ab60b4165d8':raise ValueError('Pro6000 physicalGPU0 only')
    if not set(REFERENCE_SOURCES)<=set(p.get('source_sha256',{})):raise ValueError('Full source closure incomplete')
    for relative,d in p['source_sha256'].items():
        name=PurePosixPath(relative)
        if name.is_absolute() or '..' in name.parts or ':' in relative or chr(92) in relative:raise ValueError('Repository-relative source pins required')
        target=(repo/relative).resolve()
        if not target.is_relative_to(repo) or sha(target)!=d:raise ValueError('Full reference source changed: '+relative)
    if type(p.get('seed')) is not int or p['seed']<0:raise ValueError('Fresh explicit seed required')
    if type(p.get('control_budget')) is not int or p['control_budget']<1:raise ValueError('Explicit resource watchdog required')
    layout=exact_json(p['layout'],p['layout_sha256']);validate_reference_controls(layout,p);_seed_receipt(repo,p)
    output=Path(p['output']).resolve()
    if not output.is_relative_to(repo/'outputs') or output.exists():raise ValueError('Fresh exclusive owned output under repo/outputs required')
    from .native_mesh_frames import validate_descriptor_documents
    api=exact_json(p['mesh_frame_api_metadata'],p['mesh_frame_api_metadata_sha256'])
    launch=exact_json(p['mesh_frame_api_launch'],p['mesh_frame_api_launch_sha256']);validate_descriptor_documents(api,launch)
    if p.get('native_ld_sha256')!=launch['LD_string_sha256']:raise ValueError('Exact native LD environment pin required')
    proof=validate_prerequisites(p['prerequisites'],p['prerequisites_sha256'])
    for mode in ('layout','gesture_component'):
        folder=Path(proof[mode]['folder']);prior=json.loads((folder/'layout.json').read_text(encoding='utf-8'))
        freeze=json.loads((folder/'execution_freeze.json').read_text(encoding='utf-8'))
        prior_source=exact_json(freeze['plan']['layout'],freeze['plan']['layout_sha256'])
        if prior!=prior_source:raise ValueError('Owned parsed layout differs from exact frozen input')
        if any(prior.get(k)!=layout.get(k) for k in GEOMETRY_FIELDS):raise ValueError('Full reference changed inspected geometry')
        for key in ('runtime_sha256','mesh_frame_api_metadata_sha256','mesh_frame_api_launch_sha256'):
            if freeze['plan'][key]!=p[key]:raise ValueError('Full reference changed inspected input binding: '+key)
        for relative in REQUIRED_SOURCES:
            if freeze['plan']['source_sha256'][relative]!=p['source_sha256'][relative]:raise ValueError('Prerequisite shared/source continuity changed: '+relative)
    private=json.loads((repo/'benchmark/scenarios/after_work_hygiene_v1/private/adaptive_human_policies.json').read_text())
    if {r['id']:tuple(r['private_preference']) for r in private['variants']}!=POLICIES:raise ValueError('Private adaptive policy resource differs from runtime')
    required_api=set(ROBOT_API_SOURCE_SHA256.values())|set(HUMAN_API_SOURCE_SHA256.values())
    if not required_api<=set(p.get('native_api_file_sha256',{}).values()):raise ValueError('Selected installed native robot/human API pins incomplete')
    for file,d in p['native_api_file_sha256'].items():
        if sha(file)!=d:raise ValueError('Installed native arm API source changed')
    inputs=_external_inputs(repo,p,layout)
    if receipts is not None:receipts.update(inputs,prerequisites=proof,mesh_frame_api_files={k:dict(path=p[k],sha256=p[k+'_sha256']) for k in ('mesh_frame_api_metadata','mesh_frame_api_launch')})
    return p
