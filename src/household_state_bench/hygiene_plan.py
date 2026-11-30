"""Fail-closed hygiene probe freeze validation; pure file reads only."""
import hashlib
import json
from pathlib import Path

PHASES=('toothpaste_dispense','brush_strokes','rinse','cleanser_dispense','face_rub','towel_dry','moisturizer_dispense','lotion_rub')
REQUIRED_SOURCES=('scripts/run_hygiene_probe.py','src/household_state_bench/hygiene_plan.py',
 'src/household_state_bench/__init__.py','src/household_state_bench/hygiene_assets.py',
 'src/household_state_bench/hygiene_native_world.py','src/household_state_bench/hygiene_gestures.py',
 'src/household_state_bench/hygiene_workflow.py','src/household_state_bench/hygiene_protocol.py',
 'src/household_state_bench/native_runtime_adapter.py','src/household_state_bench/native_family_pose.py',
 'src/household_state_bench/family_visualization.py','assets/after_work_hygiene_v1.json',
 'benchmark/definitions/private_tasks.json')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(repo,path,expected):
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
    return p
