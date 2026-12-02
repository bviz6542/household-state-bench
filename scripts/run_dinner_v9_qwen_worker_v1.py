"""CPU freeze or one native-only full112 Qwen worker under ROOT's group lease.

This worker never starts/reloads a model server, releases the parent's kernel
lease, retries an episode, repairs outputs or modifies preserved references.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlparse

GPU_UUID='GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
MODEL='Qwen/Qwen3.8-27B'
REVISION='1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
PROTOCOL='dinner_full112_qwen27b_v1'
CALIBRATIONS={
    'portion_stance_plan':'30046413e3b461793f6df5e4cf5b1ee1b363b526905844a1577c31e92ac5d1b1',
    'wash_stance_plan':'bbd9f64372db0bbfb35f70fdec8f92d41c134aad64f607455a9072e60bda0bdb'}
ASSET_MANIFEST='a1807445cf2e7ae844a43cbb52b0fb1856e667e877fada1eeb384acdce27b8b9'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_new(p,value):
    with Path(p).open('x',encoding='utf-8')as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def output_from_plan(plan):
    if plan.get('output')!=plan.get('out')or not isinstance(plan.get('output'),str)or not plan['output']:
        raise ValueError('Parent-visible output and native out must be identical')
    return Path(plan['output']).resolve()


def closed_current_terminal(raw, error, owned_environment_closed):
    """A pre-cleanup success cannot certify a failed or still-open episode."""
    return bool(raw and raw.get('success')is True and raw.get('current_terminal')is True
        and error is None and owned_environment_closed is True)


def source_paths(repo):
    """Small code/config pins only; no model weight rehash or environment import."""
    repo=Path(repo)
    paths=set((repo/'src/household_state_bench').rglob('*.py'))
    paths|=set((repo/'src/household_state_bench/data/scenarios/dinner_preparation_v8').rglob('*.json'))
    paths|=set((repo/'benchmark/scenarios/dinner_preparation_v8').rglob('*.json'))
    paths|={repo/'scripts/run_dinner_v9_qwen_worker_v1.py'}
    for directory in('dinner_preparation_v3','family_travel_packing_v1'):
        base=repo/'vendor/prototypes'/directory
        paths|=set(base.rglob('*.py'));paths.add(base/'SOURCE_MANIFEST.json')
    return sorted(paths)


def validate_reference(ref):
    if(ref.get('scenario')!='dinner_preparation_v8'or ref.get('seed')!=104730112
            or ref.get('private_policy')!='private_dinner_priority_03'
            or ref.get('human_motion_profile')!='natural_v9'or ref.get('portion_motion_profile')!='legacy'
            or ref.get('max_native_seconds')!=900.
            or ref.get('timings')!=dict(wash=5.,chop=4.,cook=25.,control_dt=.1)
            or ref.get('v8_mechanics',{}).get('portion_seconds_per_bowl')!=12.):
        raise ValueError('Bind the exact preserved full112 reference definition, not old Dinner')


def freeze(args):
    required=('repo','runtime','assets','out','model_root','seed','portion_stance_plan','wash_stance_plan')
    if any(getattr(args,k,None)is None for k in required):raise ValueError('Freeze requires '+','.join(required))
    repo=Path(args.repo).resolve();out=Path(args.out).resolve()
    if not out.is_relative_to(repo/'outputs')or out.exists():raise ValueError('Fresh output under declared repo outputs required')
    if type(args.seed)is not int or args.seed<0:raise ValueError('Explicit nonnegative fresh seed required; freeze does not reserve it')
    reference=repo/'docs/evidence/dinner_motion_connection_v9/full112/execution_freeze.json'
    ref=read(reference);validate_reference(ref)
    external={}
    for key in('runtime','portion_stance_plan','wash_stance_plan'):
        p=Path(getattr(args,key)).resolve()
        if not p.is_file():raise FileNotFoundError(p)
        h=digest(p)
        if key in CALIBRATIONS and h!=CALIBRATIONS[key]:raise ValueError('Changed full112 calibration: '+key)
        external[key]=dict(path=str(p),sha256=h)
    assets=Path(args.assets).resolve();manifest=assets/'manifest.json'
    if digest(manifest)!=ASSET_MANIFEST:raise ValueError('Retain exact full112 base asset manifest')
    external['asset_manifest']=dict(path=str(manifest),sha256=digest(manifest))
    external['reference_freeze']=dict(path=str(reference),sha256=digest(reference))
    plan=dict(schema='dinner_full112_qwen27b_plan_v1',status='CPU_FROZEN_NOT_EXECUTED',repo=str(repo),out=str(out),output=str(out),
        seed=args.seed,model_root=str(Path(args.model_root).resolve()),model=MODEL,revision=REVISION,
        native_python=read(args.runtime)['native_python'],assets=str(assets),external=external,
        source_sha256={p.relative_to(repo).as_posix():digest(p)for p in source_paths(repo)},
        native_controls=dict(scenario_version='v8',human_motion_profile='natural_v9',portion_motion_profile='legacy',
            private_policy='private_dinner_priority_03',wash_seconds=5.,chop_seconds=4.,cook_seconds=25.,seconds=900.,
            max_decisions=64,setup_only=False,bird_camera='original',stove_closeup_qa=True,
            robot_controller='frozen_qwen27b',protocol_version=PROTOCOL),
        generation=dict(greedy=True,max_tokens=192,thinking=False,hardmask=False,output_repair=False),
        passive_tail='After64 completed choices, no new robot choices; unchanged human/native work continues to current terminal or900native seconds.',
        source_and_motion_limit='Model/input/dispatch/lifecycle hooks are new. Full112 physics/task/motion methods retained; other legal branches can expose unscored runtime errors.',
        no_server_start=True,no_training=True,no_seed_reservation_at_freeze=True)
    p=Path(args.freeze_plan);p.parent.mkdir(parents=True,exist_ok=True);write_new(p,plan)
    print(json.dumps(dict(status=plan['status'],plan=str(p),sha256=digest(p),source_count=len(plan['source_sha256']))))


def process_identity(pid):
    root=Path('/proc')/str(pid);s=(root/'stat').read_text();tail=s[s.rfind(')')+2:].split()
    return dict(pid=int(pid),start_tick=int(tail[19]),argv=[x.decode()for x in(root/'cmdline').read_bytes().split(b'\0')if x],ppid=int(tail[1]))


def verify_group(path,expected,fd):
    import fcntl
    import stat
    if digest(path)!=expected:raise ValueError('Changed ROOT group binding')
    b=read(path)
    if(b.get('schema')!='family_dinner_qwen27b_group_binding_v1'or b.get('gpu_uuid')!=GPU_UUID
            or b.get('model')!=MODEL or b.get('revision')!=REVISION):raise ValueError('Wrong group/model/GPU binding')
    parent=process_identity(os.getppid())
    for name in('pid','start_tick','argv'):
        if parent[name]!=b['parent_identity'][name]:raise ValueError('Native worker is not the exact direct child of ROOT group')
    server=process_identity(b['server_identity']['pid'])
    for name in('pid','start_tick','argv'):
        if server[name]!=b['server_identity'][name]:raise ValueError('Owned model server changed')
    if server['ppid']!=parent['pid']:raise ValueError('Server is not ROOT group owned')
    endpoint=urlparse(b['endpoint'])
    if endpoint.scheme!='http'or endpoint.hostname not in('127.0.0.1','localhost')or endpoint.port is None:
        raise ValueError('Owned loopback endpoint required')
    lock=b['lock'];p=Path(lock['path'])
    if type(fd)is not int or fd<3 or lock['fd']!=fd or p.name!='pro6000_gpu0.lock'or p.parent.name!='operator_records':
        raise ValueError('Exact inherited global GPU0 lock FD required')
    a,named=os.fstat(fd),p.stat()
    if not stat.S_ISREG(a.st_mode)or(a.st_dev,a.st_ino)!=(named.st_dev,named.st_ino)or(a.st_dev,a.st_ino)!=(lock['st_dev'],lock['st_ino']):
        raise ValueError('Inherited FD/kernel inode differs')
    # A second open-file-description must see the parent's existing lock held.
    probe=p.open('a+')
    try:
        try:fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise RuntimeError('Parent lifetime kernel lock is not actually held')
    finally:probe.close()
    return dict(binding_sha256=expected,parent_identity=parent,server_identity=server,endpoint=b['endpoint'],
        group_id=b['group_id'],group_plan_sha256=b['group_plan_sha256'],lock=lock,port=endpoint.port)


def execute(args):
    if os.name!='posix'or os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise RuntimeError('Authorized Pro6000 physical GPU0 only')
    if any(os.environ.get(k)for k in('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE')):raise RuntimeError('Native3.9 must not inherit the model/SYSTEM overlay')
    if digest(args.plan)!=args.plan_sha:raise ValueError('Changed prospective plan')
    p=read(args.plan);repo=Path(p['repo']).resolve();out=output_from_plan(p)
    if p['schema']!='dinner_full112_qwen27b_plan_v1'or p['model']!=MODEL or p['revision']!=REVISION:
        raise ValueError('Wrong frozen task/model plan')
    if Path(sys.executable).resolve()!=Path(p['native_python']).resolve():raise RuntimeError('Use the pinned Native3.9 interpreter')
    if sys.version_info[:2]!=(3,9):raise RuntimeError('Native3.9 required')
    for rel,h in p['source_sha256'].items():
        path=Path(rel)
        if path.is_absolute()or'..'in path.parts or digest(repo/path)!=h:raise ValueError('Changed source pin: '+rel)
    for key,row in p['external'].items():
        if digest(row['path'])!=row['sha256']:raise ValueError('Changed external input: '+key)
    validate_reference(read(p['external']['reference_freeze']['path']))
    proof=verify_group(args.group_binding,args.group_binding_sha,args.parent_lock_fd)
    if not out.is_relative_to(repo/'outputs')or out.exists():raise ValueError('Fresh exclusive declared output required')
    # Seed reservation is a runtime mutation only after source/group/lease gates.
    seeds=Path(proof['lock']['path']).parent/'dinner_seeds';seeds.mkdir(exist_ok=True)
    write_new(seeds/(str(p['seed'])+'.json'),dict(seed=p['seed'],pid=os.getpid(),out=str(out),plan_sha256=args.plan_sha))
    out.mkdir(parents=True,exist_ok=False)
    write_new(out/'group_binding_verification.json',proof)
    snapshot=out/'source_snapshot';snapshot.mkdir()
    for rel in p['source_sha256']:
        target=snapshot/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((repo/rel).read_bytes())
    write_new(out/'execution_freeze.json',dict(plan=p,plan_sha256=args.plan_sha,worker_pid=os.getpid(),
        native_python=sys.executable,group_binding_sha256=args.group_binding_sha,model_requests_at_launch=0))
    controls=dict(p['native_controls'],repo=str(repo),out=str(out),runtime=p['external']['runtime']['path'],assets=p['assets'],
        seed=p['seed'],model_root=p['model_root'],port=proof['port'],
        portion_stance_plan=p['external']['portion_stance_plan']['path'],wash_stance_plan=p['external']['wash_stance_plan']['path'])
    native=argparse.Namespace(**controls);sys.path.insert(0,str(repo/'src'))
    error=None;raw=None
    try:
        from household_state_bench.dinner_v9_qwen import validate_full112_args,protocol
        validate_full112_args(native);write_new(out/'public_protocol.json',protocol())
        from household_state_bench.native_dinner_reference import run
        run(native);raw=read(out/'result.json')
    except BaseException as e:
        error=repr(e)
        write_new(out/'runtime_failure.json',dict(classification='UNSCORED_RUNTIME_INTERRUPTION',error=error,
            task_success_scored=False,no_retry=True))
    finally:
        # Never write finish/ACK after an incomplete request or close another process.
        requests=list((out/'model_inputs').glob('decision_*/inference_request.json'))
        responses=list((out/'model_inputs').glob('decision_*/inference_response.json'))
        errors=list((out/'model_inputs').glob('decision_*/inference_error.json'))
        choices=read(out/'model_decisions.json')if(out/'model_decisions.json').exists()else[]
        closed=read(out/'owned_cleanup.json').get('owned_environment_closed')is True if(out/'owned_cleanup.json').exists()else False
        current=closed_current_terminal(raw,error,closed)
        classification=('UNSCORED_RUNTIME_INTERRUPTION'if error or not closed else
            'CURRENT_TERMINAL_REACHED'if current else'BOUNDED_TASK_INCOMPLETE')
        write_new(out/'end_result.json',dict(classification=classification,model_calls=len(responses),
            dispatched_choices=len(choices),owned_environment_closed=closed,inflight_http=len(requests)>len(responses),
            http_error=bool(errors),error=error,current_terminal=current,
            raw_status=None if raw is None else raw.get('status'),raw_result='result.json'if raw else None,
            max_decisions=64,max_native_seconds=900.,passive_tail_not_model_samples=True,
            model_budget_exhausted=bool(raw and raw.get('model_budget_exhausted')),training_steps=0,
            worker_pid=os.getpid(),parent_lock_never_unlocked=True))
        # Closing our inherited copy leaves ROOT's open-file-description held.
        os.close(args.parent_lock_fd)
    if error:raise RuntimeError(error)
    print(json.dumps(read(out/'end_result.json')))


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--freeze-plan');a.add_argument('--plan');a.add_argument('--plan-sha');a.add_argument('--execute',action='store_true')
    a.add_argument('--group-binding');a.add_argument('--group-binding-sha');a.add_argument('--parent-lock-fd',type=int)
    for k in('repo','runtime','assets','out','model-root','portion-stance-plan','wash-stance-plan'):a.add_argument('--'+k)
    a.add_argument('--seed',type=int);args=a.parse_args()
    if args.freeze_plan:
        if args.execute or args.plan:raise ValueError('Freeze and execute are separate manual operations')
        freeze(args)
    elif args.execute and all(getattr(args,k)is not None for k in('plan','plan_sha','group_binding','group_binding_sha','parent_lock_fd')):
        execute(args)
    else:a.error('Use --freeze-plan, or all of --plan --plan-sha --execute --group-binding --group-binding-sha --parent-lock-fd')


if __name__=='__main__':main()
