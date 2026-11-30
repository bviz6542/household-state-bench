"""Fail-closed hygiene probe freeze validation; pure file reads only."""
import hashlib
import gzip
import json
from pathlib import Path

PHASES=('toothpaste_dispense','brush_strokes','rinse','cleanser_dispense','face_rub','towel_dry','moisturizer_dispense','lotion_rub')
REQUIRED_SOURCES=('scripts/run_hygiene_probe.py','src/household_state_bench/hygiene_plan.py',
 'src/household_state_bench/__init__.py','src/household_state_bench/hygiene_assets.py',
 'src/household_state_bench/hygiene_native_world.py','src/household_state_bench/hygiene_gestures.py',
 'src/household_state_bench/hygiene_frames.py','src/household_state_bench/native_mesh_frames.py',
 'src/household_state_bench/geometry_inspection.py',
 'src/household_state_bench/hygiene_workflow.py','src/household_state_bench/hygiene_protocol.py',
 'src/household_state_bench/native_runtime_adapter.py','src/household_state_bench/native_family_pose.py',
 'src/household_state_bench/family_visualization.py','assets/after_work_hygiene_v1.json',
 'benchmark/definitions/private_tasks.json')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(repo,path,expected,receipts=None):
    repo,path=Path(repo).resolve(),Path(path).resolve()
    if sha(path)!=expected:raise ValueError('Plan SHA mismatch')
    p=json.loads(path.read_text(encoding='utf-8'))
    if p.get('kind')!='hygiene_single_native_probe' or p.get('review_status')!='PASS':raise ValueError('Reviewed exact plan required')
    if p.get('mode') not in ('layout','gesture_component'):raise ValueError('No implicit full reference')
    if type(p.get('seed')) is not int or p['seed']<0:raise ValueError('New explicit seed required')
    if p.get('physical_gpu')!=0 or p.get('gpu_uuid')!='GPU-87736b57-143b-db07-62c0-3ab60b4165d8':raise ValueError('Pro6000GPU0 binding missing')
    pins=p.get('source_sha256',{})
    if not set(REQUIRED_SOURCES)<=set(pins):raise ValueError('Source closure incomplete')
    for rel,digest in pins.items():
        target=(repo/rel).resolve()
        if not target.is_relative_to(repo) or sha(target)!=digest:raise ValueError('Source mismatch: '+rel)
    for key in ('runtime','layout','seed_inventory'):
        if sha(p[key])!=p[key+'_sha256']:raise ValueError(key+' SHA mismatch')
    # Pin child metadata and actual parent's returncode/owned-exit raw files.
    from .native_mesh_frames import validate_descriptor_documents
    api_docs={}
    for key in ('mesh_frame_api_metadata','mesh_frame_api_launch'):
        if key not in p or sha(p[key])!=p.get(key+'_sha256'):raise ValueError('Exact '+key+' raw-file pin required')
        api_docs[key]=json.loads(Path(p[key]).read_text(encoding='utf-8'))
    validate_descriptor_documents(api_docs['mesh_frame_api_metadata'],api_docs['mesh_frame_api_launch'])
    layout=json.loads(Path(p['layout']).read_text(encoding='utf-8'))
    if layout.get('stage')!='REVIEWED_LAYOUT_CANDIDATE':raise ValueError('Draft layout is not executable')
    seed=json.loads(Path(p['seed_inventory']).read_text(encoding='utf-8'))
    if seed.get('status')!='UNUSED_SEED_CONFIRMED' or seed.get('candidate_seed')!=p['seed']:
        raise ValueError('Actual independent unused-seed proof required')
    if p['seed'] in seed.get('consumed_seeds',[]) or p['seed'] in seed.get('protected_seeds',[]):raise ValueError('Consumed/protected seed')
    if not seed.get('local_scope_completed') or not seed.get('remote_scope_completed'):raise ValueError('Seed inventory scope incomplete')
    if p['mode']=='gesture_component':
        phases=p.get('phases',[])
        if not phases or len(set(phases))!=len(phases) or not set(phases)<=set(PHASES):raise ValueError('Exact distinct component phases required')
    if Path(p['output']).exists():raise FileExistsError('Preserve prior native output')
    runtime=json.loads(Path(p['runtime']).read_text(encoding='utf-8'))
    external=p.get('runtime_file_sha256',{})
    for actual,digest in external.items():
        if sha(actual)!=digest:raise ValueError('Frozen external input bytes changed: '+actual)
    for key in ('dataset','humanoid_urdf','humanoid_motion'):
        actual=str(Path(runtime[key]).resolve())
        if actual not in external or sha(actual)!=external[actual]:
            raise ValueError('External runtime bytes not frozen: '+key)
    with gzip.open(runtime['dataset'],'rt',encoding='utf-8') as stream:dataset=json.load(stream)
    matches=[e for e in dataset['episodes'] if str(e.get('episode_id'))==str(layout['source_episode_id'])]
    if len(matches)!=1:raise ValueError('Exact source scaffold episode missing')
    scene=str((Path(runtime['scenes_dir'])/Path(matches[0]['scene_dataset_config']).name).resolve())
    if scene not in external or sha(scene)!=external[scene]:raise ValueError('Actual scene-config bytes not frozen')
    # Every declared mesh/config/collision is checked before native imports and
    # EnvironmentInterface construction, including external cup payloads.
    manifest=json.loads((repo/'assets/after_work_hygiene_v1.json').read_text(encoding='utf-8'))
    assets=[]
    for row in manifest['assets']:
        base=repo if row['root']=='repository' else Path(runtime['upstream_handoff_root'])
        for key,digest_key in (('mesh','mesh_sha256'),('object_config','config_sha256'),('collision_mesh','collision_sha256')):
            if key not in row:continue
            if digest_key not in row or sha(base/row[key])!=row[digest_key]:
                raise ValueError('Pre-native asset bytes differ: '+row['id']+'/'+key)
        cfg=(base/row['object_config']).resolve()
        declared=json.loads(cfg.read_text(encoding='utf-8'))
        resolved={}
        for field,asset_key,digest_key in (('render_asset','mesh','mesh_sha256'),
                                          ('collision_asset','collision_mesh','collision_sha256')):
            # Most original props intentionally use the render GLB as collision.
            selected=asset_key if asset_key in row else 'mesh'
            selected_digest=digest_key if digest_key in row else 'mesh_sha256'
            configured=(cfg.parent/declared[field]).resolve()
            expected_file=(base/row[selected]).resolve()
            if not configured.samefile(expected_file) or sha(configured)!=row[selected_digest]:
                raise ValueError('Config-resolved asset identity mismatch: '+row['id']+'/'+field)
            resolved[field]=dict(actual_path=str(configured),sha256=sha(configured))
        assets.append(dict(id=row['id'],actual_config=str(cfg),config_sha256=sha(cfg),resolved=resolved))
    if receipts is not None:
        receipts.update(runtime_files=dict(external),actual_scene_config=scene,assets=assets,
                        mesh_frame_api_files={key:dict(path=p[key],sha256=p[key+'_sha256']) for key in api_docs},
                        native_imports_at_receipt=0,scope='Selected hygiene inputs/config-resolved closures, not full-scene dependency closure')
    return p
