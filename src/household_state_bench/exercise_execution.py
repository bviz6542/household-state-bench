"""CPU freeze/verification for explicit single exercise runs; no auto-launch."""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def source_files(repo):
    repo=Path(repo).resolve()
    files=list((repo/'src/household_state_bench').glob('exercise_*.py'))
    files+=list((repo/'scripts').glob('run_exercise_*.py'))
    files+=list((repo/'tests').glob('test_exercise_*.py'))
    files+=[repo/'src/household_state_bench'/x for x in ('native_runtime_adapter.py','native_family_pose.py',
                                                       'family_visualization.py','family_navigation.py')]
    files+=list((repo/'benchmark/scenarios/home_exercise_v1').rglob('*.json'))
    files+=list((repo/'src/household_state_bench/data/scenarios/home_exercise_v1').rglob('*.json'))
    files+=[repo/'assets/home_exercise_v1.json']
    inventory=json.loads((repo/'assets/home_exercise_v1.json').read_text(encoding='utf-8'))
    for row in inventory['assets']:
        files.extend(repo/row[key] for key in ('mesh','object_config','source_record'))
    files+=list((repo/'assets/payloads/home_exercise_v1/motions').glob('*'))
    return sorted(set(p.resolve() for p in files if p.is_file()))


def freeze_plan(repo,runtime,layout,out,seed,mode,*,prerequisite=None,owned_exit=None):
    if type(seed)is not int or seed<0 or mode not in ('prerequisites','reference'):
        raise ValueError('Explicit new nonnegative seed and single mode required')
    repo=Path(repo).resolve()
    from .exercise_native_world import validate_layout
    validate_layout(json.loads(Path(layout).read_text(encoding='utf-8')))
    if Path(out).exists():raise FileExistsError('Never overwrite an earlier run')
    runtime_values=json.loads(Path(runtime).read_text(encoding='utf-8'))
    external=[]
    for key in ('humanoid_urdf','humanoid_motion','dataset'):
        path=runtime_values.get(key)
        if not isinstance(path,str)or not Path(path).is_file():raise ValueError('Explicit native input missing: '+key)
        external.append({'role':key,'path':str(Path(path).resolve()),'sha256':digest(path)})
    plan={'schema_version':1,'task_id':'home_exercise_v1','scope':'new authored scripted native engineering run',
          'seed':seed,'mode':mode,'output':str(Path(out).resolve()),'control_dt':.1,
          'private_policy':'block_first','max_seconds':240.,
          'physical_gpu':0,'gpu_uuid':'GPU-87736b57-143b-db07-62c0-3ab60b4165d8',
          'runtime':{'path':str(Path(runtime).resolve()),'sha256':digest(runtime)},
          'layout':{'path':str(Path(layout).resolve()),'sha256':digest(layout)},
          'source_files':[{'path':p.relative_to(repo).as_posix(),'sha256':digest(p)} for p in source_files(repo)],
          'external_native_inputs':external,
          'native_ready':False,'model_runs':0,'automatic_retry':False,'ROOT_review_required_before_launch':True}
    if mode=='reference':
        if prerequisite is None or owned_exit is None:
            raise ValueError('Reference requires actual six-pose report and actual prior owned-exit proof')
        for name,path in (('prerequisite',prerequisite),('owned_exit',owned_exit)):
            plan[name]={'path':str(Path(path).resolve()),'sha256':digest(path)}
    return plan


def verify_plan(plan,repo):
    if (plan.get('task_id')!='home_exercise_v1' or plan.get('physical_gpu')!=0 or plan.get('control_dt')!=.1 or
            plan.get('gpu_uuid')!='GPU-87736b57-143b-db07-62c0-3ab60b4165d8'):
        raise ValueError('Wrong task/GPU/time protocol')
    if plan.get('mode')not in ('prerequisites','reference')or type(plan.get('seed'))is not int or plan['seed']<0:
        raise ValueError('Invalid native mode or new seed')
    if plan.get('private_policy')not in ('block_first','towel_first','available_first')or \
       type(plan.get('max_seconds'))not in (int,float)or not math.isfinite(plan['max_seconds'])or not 16.8<=plan['max_seconds']<=1800:
        raise ValueError('Freeze explicit private policy and bounded native duration')
    repo=Path(repo).resolve()
    for row in plan['source_files']:
        rel=PurePosixPath(row['path'])
        if rel.is_absolute() or '..'in rel.parts or ':'in row['path'] or '\\'in row['path']:
            raise ValueError('Unsafe source pin path')
        path=repo.joinpath(*rel.parts).resolve()
        if not path.is_relative_to(repo) or digest(path)!=row['sha256']:
            raise ValueError('Frozen source/assets changed: '+row['path'])
    if set(row['path'] for row in plan['source_files'])!={p.relative_to(repo).as_posix() for p in source_files(repo)}:
        raise ValueError('Source inventory changed after freeze')
    for key in ('runtime','layout'):
        if digest(plan[key]['path'])!=plan[key]['sha256']:raise ValueError('Frozen '+key+' changed')
    if {row.get('role')for row in plan.get('external_native_inputs',[])}!={'humanoid_urdf','humanoid_motion','dataset'}:
        raise ValueError('Missing exact native rig/motion/scaffold input pins')
    runtime_values=json.loads(Path(plan['runtime']['path']).read_text(encoding='utf-8'))
    if len(plan['external_native_inputs'])!=3:
        raise ValueError('Exactly three distinct native input roles required')
    for row in plan['external_native_inputs']:
        if Path(runtime_values[row['role']]).resolve()!=Path(row['path']):
            raise ValueError('Current runtime role no longer resolves to its frozen native target: '+row['role'])
        if digest(row['path'])!=row['sha256']:raise ValueError('Native dependency changed: '+row['role'])
    if Path(plan['output']).exists():raise FileExistsError('Earlier run output already exists')
    if plan['mode']=='reference':
        for key in ('prerequisite','owned_exit'):
            if digest(plan[key]['path'])!=plan[key]['sha256']:raise ValueError('Prior evidence link changed')
        report=json.loads(Path(plan['prerequisite']['path']).read_text(encoding='utf-8'))
        exit_proof=json.loads(Path(plan['owned_exit']['path']).read_text(encoding='utf-8'))
        if report.get('status')!='EXERCISE_SIX_POSE_PREREQUISITES_OBSERVED' or \
           report.get('layout_sha256')!=plan['layout']['sha256'] or \
           [r.get('source_index')for r in report.get('frames',[])]!=[0,78,132,186,432,504] or \
           not all(r.get('native_pose_verified')is True for r in report['frames']):
            raise ValueError('Six actual native pose prerequisites/layout do not match')
        expected_code={r['path']:r['sha256']for r in plan['source_files']if r['path'].endswith('.py')}
        expected_external={r['role']:r['sha256']for r in plan['external_native_inputs']}
        if report.get('source_sha256')!=expected_code or report.get('external_native_inputs')!=expected_external or \
           report.get('asset_manifest_sha256')!=digest(repo/'assets/home_exercise_v1.json') or \
           report.get('native_world_before')!=report.get('native_world_after'):
            raise ValueError('Prerequisite source/asset/native input/zero-time scope differs from current plan')
        if exit_proof.get('owned_pid_absent')is not True or exit_proof.get('owned_native_children_absent')is not True or \
           exit_proof.get('prerequisite_report_sha256')!=plan['prerequisite']['sha256']:
            raise ValueError('ROOT must verify actual previous actor/native exit and exact report link')
    return True
