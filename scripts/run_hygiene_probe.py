"""One reviewed hygiene layout or gesture component attempt; no model server."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

UUID='GPU-87736b57-143b-db07-62c0-3ab60b4165d8'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',required=True);parser.add_argument('--plan',required=True)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--execute',action='store_true')
    args=parser.parse_args();repo=Path(args.repo).resolve();path=Path(args.plan).resolve()
    sys.path.insert(0,str(repo/'src'))
    from household_state_bench.hygiene_plan import validate
    pre_native_receipts={}
    plan=validate(repo,path,args.plan_sha256,receipts=pre_native_receipts)
    if not args.execute:raise ValueError('Source preflight complete; explicit --execute is required for one actual attempt')
    if os.name!='posix' or os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise RuntimeError('Authorized Pro6000 Linux physical GPU0 only')
    import fcntl
    records=repo/'outputs/operator_records';records.mkdir(parents=True,exist_ok=True)
    lock=(records/'pro6000_gpu0.lock').open('a+')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    world=None;result=None
    try:
        gpu=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
        uuid,free=[x.strip() for x in gpu.strip().split(',')]
        if uuid!=UUID or int(free)<4096:raise RuntimeError('GPU0 UUID/admission failed')
        out=Path(plan['output']).resolve()
        if out.exists():raise FileExistsError('Preserve prior output')
        seeds=records/'hygiene_seeds';seeds.mkdir(exist_ok=True)
        with (seeds/(str(plan['seed'])+'.json')).open('x') as stream:
            json.dump(dict(seed=plan['seed'],pid=os.getpid(),scope=plan['mode'],plan_sha256=args.plan_sha256),stream)
        (records/'gpu0_current_owner.json').write_text(json.dumps(dict(pid=os.getpid(),tag='hygiene_probe',output=str(out),gpu_lock_held=True)))
        sys.path.insert(0,str(repo/'src'))
        from household_state_bench.hygiene_native_world import HygieneWorld
        world=HygieneWorld.__new__(HygieneWorld)
        world.__init__(repo,plan['runtime'],plan['layout'],out,plan['seed'],component=plan['mode']=='gesture_component',
             frozen=dict(plan=plan,plan_sha256=args.plan_sha256,pid=os.getpid(),physical_gpu=0,gpu_uuid=uuid,
                         pre_native_input_receipts=pre_native_receipts))
        world.capture_frame()
        results=[]
        if plan['mode']=='gesture_component':
            from household_state_bench.hygiene_gestures import component_gesture
            for phase in plan['phases']:results.append(component_gesture(world,phase,samples=16,tolerance=.025))
        result=dict(status='LAYOUT_PROBE_PASS' if plan['mode']=='layout' else 'GESTURE_COMPONENTS_PASS',
            reference_rollout=False,work_commits=0,model_runs=0,phases=[r['phase'] for r in results],
            world_time=float(world.sim.get_world_time()),native_ready=False)
    except BaseException as error:
        if world is not None and getattr(world,'out',None) and world.out.is_dir():
            world.write('failure.json',dict(error=repr(error),pid=os.getpid(),reference_rollout=False))
        raise
    finally:
        if world is not None and hasattr(world,'env'):
            receipt=world.close();receipt['pid']=os.getpid();world.write('owned_cleanup.json',receipt)
            if not receipt['owned_environment_closed'] or receipt['errors']:
                world.write('cleanup_failure.json',dict(error='Owned cleanup/evidence failed',cleanup=receipt,pid=os.getpid()))
                if not (world.out/'failure.json').exists():
                    world.write('failure.json',dict(error='Owned cleanup/evidence failed',pid=os.getpid()))
                raise RuntimeError('Owned native Gym cleanup/evidence failed')
            if result is not None:world.write('result.json',result)
        fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()


if __name__=='__main__':main()
