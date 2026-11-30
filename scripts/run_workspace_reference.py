"""One explicitly frozen workspace reference, Pro6000 physical GPU0 only.

No downloads, SSH, model requests, retries, automatic native runs or job signals.
ROOT must supply the current unused-seed receipt and coordinate the GPU window.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

UUID='GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
FULL_REVIEW_SOURCES={
    'scripts/run_workspace_reference.py','src/household_state_bench/workspace_native.py',
    'src/household_state_bench/workspace_transport.py','src/household_state_bench/workspace_pose.py',
    'src/household_state_bench/workspace_workflow.py','src/household_state_bench/workspace_inputs.py',
    'src/household_state_bench/native_runtime_adapter.py','src/household_state_bench/native_family_pose.py',
    'src/household_state_bench/family_visualization.py','src/household_state_bench/__init__.py',
    'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py',
    'assets/workspace_relocation_v2.json','benchmark/definitions/private_tasks.json',
    'benchmark/scenarios/workspace_relocation_v2/definition.json',
    'benchmark/scenarios/workspace_relocation_v2/inference_protocol.json',
    'benchmark/scenarios/workspace_relocation_v2/private/human_policies.json',
    'benchmark/scenarios/workspace_relocation_v2/motion_bindings.json'}


def full_reference_gate(path,expected,repo):
    if not path or not expected:raise ValueError('Independent full source+candidate review required before full Env')
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Independent review SHA differs')
    report=json.loads(raw)
    if report.get('status')!='PASS'or report.get('scope')!='workspace_full_reference_source_and_candidate':
        raise ValueError('A component-only review cannot authorize the full reference')
    pins=report.get('source_sha256',{})
    if isinstance(pins,list):pins={r['path']:r['sha256']for r in pins}
    if not isinstance(pins,dict)or not FULL_REVIEW_SOURCES<=set(pins):raise ValueError('Independent review source closure incomplete')
    for relative,digest in pins.items():
        source=(Path(repo)/relative).resolve()
        if not source.is_relative_to(Path(repo).resolve())or hashlib.sha256(source.read_bytes()).hexdigest()!=digest:
            raise ValueError('Reviewed source/candidate changed: '+relative)
    return report


def seed_gate(path,expected,seed,repo):
    path=Path(path).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('Seed receipt SHA differs')
    data=json.loads(path.read_text())
    if (data.get('kind')!='household_state_bench.seed_inventory'or data.get('status')!='UNUSED_SEED_CONFIRMED'
            or data.get('candidate_seed')!=seed or type(data.get('candidate_seed'))is not int
            or data.get('inventory_scope')!='local_and_remote_owned_project_records'
            or data.get('remote_inventory_completed')is not True):raise ValueError('Current global seed inventory required')
    for name in ('consumed_seeds','protected_seeds'):
        values=data.get(name)
        if not isinstance(values,list)or any(type(v)is not int for v in values)or seed in values:raise ValueError('Seed already consumed/protected')
    evidence=data.get('evidence')
    if not isinstance(evidence,dict)or set(evidence)!={'local','remote'}:raise ValueError('Local+remote evidence required')
    for link in evidence.values():
        relative=Path(link['path'])
        if relative.is_absolute()or '..'in relative.parts:raise ValueError('Unsafe inventory evidence')
        source=(Path(repo)/relative).resolve()
        if not source.is_relative_to(Path(repo).resolve())or hashlib.sha256(source.read_bytes()).hexdigest()!=link['sha256']:
            raise ValueError('Inventory evidence differs')
    return data


def pose_method_gate(method,setup_only):
    if method not in ('original','root_heading_once_v1'):raise ValueError('Unknown workspace pose method')
    if method!='original'and not setup_only:
        raise ValueError('Root-heading alignment is paused setup-only; full entry/exit motion is not implemented')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',required=True);p.add_argument('--runtime',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--seed-inventory',required=True)
    p.add_argument('--seed-inventory-sha256',required=True)
    p.add_argument('--source-review');p.add_argument('--source-review-sha256')
    p.add_argument('--private-policy',choices=['prepare_first','available_peripheral','transport_when_free'],default='prepare_first')
    p.add_argument('--setup-only',action='store_true');p.add_argument('--max-seconds',type=float,default=180.)
    p.add_argument('--pose-method',choices=['original','root_heading_once_v1'],default='original')
    args=p.parse_args();repo=Path(args.repo).resolve();out=Path(args.out).resolve()
    pose_method_gate(args.pose_method,args.setup_only)
    if not args.setup_only:
        full_reference_gate(args.source_review,args.source_review_sha256,repo)
    if args.seed<0 or not 0<args.max_seconds<=600:raise ValueError('Invalid bounded run settings')
    if out.exists():raise FileExistsError('Preserve prior output; never replay a consumed attempt')
    seed_gate(args.seed_inventory,args.seed_inventory_sha256,args.seed,repo)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise RuntimeError('Only physical GPU0 may be used')
    if os.environ.get('PYTHONPATH')or os.environ.get('PYTHONHOME'):raise RuntimeError('No system overlay in native process')
    import fcntl
    records=repo/'outputs/operator_records';records.mkdir(parents=True,exist_ok=True)
    lock=(records/'pro6000_gpu0.lock').open('a+')
    # No automatic waiting or retries: parent coordinates a run after family.
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    world=None
    owner=records/'gpu0_current_owner.json'
    try:
        previous=json.loads(owner.read_text())if owner.exists()else {}
        pids=[previous.get(k)for k in ('pid','parent_pid','server_pid','native_pid')]
        for k in ('parent','server','native'):
            v=previous.get(k);pids.append(v.get('pid')if isinstance(v,dict)else v)
        if any(type(pid)is int and pid!=os.getpid()and Path('/proc',str(pid)).exists()for pid in pids):
            raise RuntimeError('Previous informational GPU owner is still live; do not adopt/interrupt it')
        uuid,free=[s.strip()for s in subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')]
        if uuid!=UUID or int(free)<4096:raise RuntimeError('Authorized GPU0 UUID/4GiB admission failed')
        if not args.setup_only:full_reference_gate(args.source_review,args.source_review_sha256,repo)
        seed_dir=records/'workspace_seeds';seed_dir.mkdir(exist_ok=True)
        with (seed_dir/(str(args.seed)+'.json')).open('x')as f:
            json.dump(dict(seed=args.seed,pid=os.getpid(),output=str(out),setup_only=args.setup_only,
                           seed_inventory_sha256=args.seed_inventory_sha256),f)
        owner.write_text(json.dumps(dict(tag='workspace_relocation_v2',pid=os.getpid(),physical_gpu=0,gpu_uuid=UUID,
                                       output=str(out),gpu_lock_held=True)))
        sys.path.insert(0,str(repo/'src'))
        from household_state_bench.workspace_native import WorkspaceWorld
        world=WorkspaceWorld.__new__(WorkspaceWorld)
        try:
            world.__init__(repo,args.runtime,out,args.seed,args.private_policy,args.max_seconds,args.pose_method)
            world.write('execution_freeze.json',dict(seed=args.seed,private_policy=args.private_policy,setup_only=args.setup_only,
                pose_method=args.pose_method,runtime_version=world.runtime_version,pose_transition_implemented=False if args.pose_method!='original'else None,
                gpu_uuid=UUID,physical_gpu=0,gpu_lock_held=True,native_python=sys.version,
                seed_inventory_sha256=args.seed_inventory_sha256,control_dt=.1,max_seconds=args.max_seconds,
                independent_source_review_sha256=args.source_review_sha256 if not args.setup_only else None,
                frozen_before_first_control_tick=world.tick==0,one_laptop_native_ID=True,model_calls=0,training_steps=0))
            if not args.setup_only:(out/'independent_source_review.json').write_bytes(Path(args.source_review).read_bytes())
            if args.setup_only:world.setup_probe()
            else:world.run()
        except BaseException as failure:
            world.error=repr(failure)
            if out.is_dir():(out/'failure.json').write_text(json.dumps(dict(error=repr(failure),pid=os.getpid()),indent=2))
            raise
        finally:
            if hasattr(world,'env'):
                world.close(args.setup_only)
                (out/'owned_cleanup.json').write_text(json.dumps(dict(pid=os.getpid(),owned_environment_closed=True,
                    physical_gpu=0,gpu_lock_held_until_close=True,signals_to_other_processes=0),indent=2))
    finally:
        if owner.exists():
            data=json.loads(owner.read_text())
            if data.get('pid')==os.getpid():owner.write_text(json.dumps(dict(data,status='EXITING',gpu_lock_held=False)))
        fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()


if __name__=='__main__':main()
