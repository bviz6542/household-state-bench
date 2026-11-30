"""CPU freeze or one ROOT-reviewed Pro6000 GPU0 exercise run. Never auto-retry."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',required=True)
    parser.add_argument('--freeze-plan',help='CPU only: write a new candidate plan; no GPU lock/import/run')
    parser.add_argument('--runtime');parser.add_argument('--layout');parser.add_argument('--out')
    parser.add_argument('--seed',type=int);parser.add_argument('--mode',choices=('prerequisites','reference'))
    parser.add_argument('--prerequisite');parser.add_argument('--owned-exit')
    parser.add_argument('--plan');parser.add_argument('--plan-sha256');parser.add_argument('--cpu-review')
    parser.add_argument('--private-policy',choices=('block_first','towel_first','available_first'),default='block_first')
    parser.add_argument('--max-seconds',type=float,default=240.)
    args=parser.parse_args();root=Path(args.repo).resolve();sys.path.insert(0,str(root/'src'))
    from household_state_bench.exercise_execution import freeze_plan,verify_plan,digest
    if args.freeze_plan:
        if not all((args.runtime,args.layout,args.out,args.mode)) or args.seed is None:
            parser.error('CPU freeze needs runtime,layout,out,new seed,mode')
        plan=freeze_plan(root,args.runtime,args.layout,args.out,args.seed,args.mode,
                         prerequisite=args.prerequisite,owned_exit=args.owned_exit)
        plan.update(private_policy=args.private_policy,max_seconds=args.max_seconds)
        target=Path(args.freeze_plan);target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('x',encoding='utf-8')as stream:json.dump(plan,stream,ensure_ascii=False,indent=2)
        print(json.dumps({'status':'CPU_PLAN_CANDIDATE_ROOT_REVIEW_PENDING','path':str(target),'sha256':digest(target),'native_runs':0}))
        return
    if not all((args.plan,args.plan_sha256,args.cpu_review)):parser.error('Explicit plan SHA and independent CPU review required')
    if digest(args.plan)!=args.plan_sha256:raise ValueError('Exact plan SHA mismatch')
    plan=json.loads(Path(args.plan).read_text(encoding='utf-8'));verify_plan(plan,root)
    review=json.loads(Path(args.cpu_review).read_text(encoding='utf-8'))
    if review.get('status')!='PASS':raise ValueError('Independent CPU/source review must PASS')
    codepins={r['path']:r['sha256']for r in plan['source_files']if r['path'].endswith('.py')}
    if review.get('source_sha256')!=codepins:
        raise ValueError('Independent review must bind the exact full exercise/shared Python source pin map')
    runtime_values=json.loads(Path(plan['runtime']['path']).read_text(encoding='utf-8'))
    expected_interpreter=runtime_values.get('native_python')
    if not isinstance(expected_interpreter,str)or not Path(sys.executable).resolve().samefile(Path(expected_interpreter).resolve()):
        raise RuntimeError('Use the exact native interpreter before importing any native dependency')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0' or os.environ.get('PYTHONPATH')or os.environ.get('PYTHONHOME'):
        raise RuntimeError('Native execution requires only GPU0 and no Python overlay')
    import fcntl
    records=root/'outputs/operator_records';records.mkdir(parents=True,exist_ok=True)
    lock=(records/'pro6000_gpu0.lock').open('a+')
    try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close();raise RuntimeError('GPU0_IN_USE: preserve the current owner; no waiting/retry or process signal')
    world=None;owner=records/'gpu0_current_owner.json'
    try:
        gpu=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
        uuid,free=[x.strip()for x in gpu.strip().split(',')]
        if uuid!=plan['gpu_uuid']or int(free)<4096:raise RuntimeError('Actual Pro6000 GPU0 identity/4GiB admission failed')
        registry=records/'exercise_seeds';registry.mkdir(exist_ok=True)
        with (registry/(str(plan['seed'])+'.json')).open('x',encoding='utf-8')as stream:
            json.dump({'seed':plan['seed'],'pid':os.getpid(),'output':plan['output'],'plan_sha256':args.plan_sha256,
                       'status':'RESERVED_BEFORE_NATIVE_INITIALIZATION'},stream)
        owner.write_text(json.dumps({'pid':os.getpid(),'task':'home_exercise_v1','start_utc_epoch':time.time(),
            'lock_is_authority':True,'plan_sha256':args.plan_sha256,'output':plan['output']},indent=2),encoding='utf-8')
        from household_state_bench.exercise_native_world import ExerciseWorld
        from household_state_bench.exercise_native_reference import ExerciseReference
        world=ExerciseWorld.__new__(ExerciseWorld)
        world.__init__(root,plan['runtime']['path'],plan['layout']['path'],plan['output'],plan['seed'])
        world.write('execution_plan.json',plan)
        world.write('launch_identity.json',{'pid':os.getpid(),'plan_sha256':args.plan_sha256,
            'review_sha256':digest(args.cpu_review),'physical_gpu_uuid':uuid,'kernel_flock_held':True,
            'native_python':sys.version,'model_runs':0,'mode':plan['mode']})
        runner=ExerciseReference(world,private_policy=plan['private_policy'],max_seconds=plan['max_seconds'])
        result=runner.prerequisites()if plan['mode']=='prerequisites'else runner.run()
        world.write('result.json',result)
    except BaseException as error:
        out=Path(plan['output'])
        if out.is_dir():
            (out/'failure.json').write_text(json.dumps({'error':repr(error),'pid':os.getpid(),
                'consumed_or_reserved_seed_preserved':True,'automatic_retry':False},indent=2),encoding='utf-8')
            if world is not None and hasattr(world,'init_audit'):
                (out/'initialization_audit.json').write_text(json.dumps(world.init_audit,indent=2),encoding='utf-8')
        raise
    finally:
        try:
            if world is not None and hasattr(world,'init_audit'):
                reservation=registry/(str(plan['seed'])+'.json')
                row=json.loads(reservation.read_text(encoding='utf-8'))
                row['status']='NATIVE_INITIALIZATION_ATTEMPT_CONSUMED'if world.init_audit.get('environment_constructor_calls',0)else 'PRE_NATIVE_FAILURE_RESERVED_PRESERVED'
                row['initialization_audit']=world.init_audit
                reservation.write_text(json.dumps(row,indent=2),encoding='utf-8')
            if world is not None and hasattr(world,'env'):
                world.close()
                world.write('owned_cleanup.json',{'pid':os.getpid(),'owned_environment_closed':True,
                    'owned_actor_is_still_this_process':True,'actual_pid_absence_requires_ROOT_after_exit':True,
                    'signals_to_other_processes':0})
        finally:
            try:
                if owner.is_file()and json.loads(owner.read_text()).get('pid')==os.getpid():
                    owner.write_text(json.dumps({'task':'home_exercise_v1','pid':os.getpid(),'released':True,
                        'actual_process_absence_not_claimed':True},indent=2),encoding='utf-8')
            finally:fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()


if __name__=='__main__':main()
