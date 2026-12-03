"""One actual V2 Qwen27B episode under the main-only lifetime GPU0 parent.

Uses the full reference's exact native mechanics and measured bed/garment
qualification. A reference, old task or static survey is never a model result.
No automatic retry, output repair, hidden oracle input or training.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

from run_hygiene_v2_reference import validate_files, pin, read, sha, NATIVE, UUID


def main_parent_guard(p,plan_path,plan_sha,fd):
    import fcntl
    base=Path('/home/users/junwoojung/household-state-bench')
    lock=base/'outputs/operator_records/pro6000_gpu0.lock'
    stat=os.stat(lock);inherited=os.fstat(fd)
    if (stat.st_dev,stat.st_ino)!=(inherited.st_dev,inherited.st_ino):
        raise ValueError('Wrong inherited physical GPU0 lock')
    pid=os.getppid();parent_fd=os.stat(Path('/proc',str(pid),'fd',str(fd)))
    if (parent_fd.st_dev,parent_fd.st_ino)!=(stat.st_dev,stat.st_ino):
        raise ValueError('Direct parent does not retain the same lock')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    argv=[v.decode() for v in Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0') if v]
    group_path=Path(argv[argv.index('--plan')+1]).resolve()
    group_sha=argv[argv.index('--plan-sha256')+1]
    if sha(group_path)!=group_sha:raise ValueError('Actual parent group plan changed')
    group=read(group_path);repo=Path(p['repo']).resolve()
    if (str(repo/'scripts/run_main_qwen_task_group_v1.py') not in argv
            or group.get('schema')!='main_qwen27b_single_task_group_v1'
            or group.get('task_id')!='hygiene' or group.get('main_commit')!=p['main_commit']
            or Path(group['worker_plan']).resolve()!=Path(plan_path).resolve()
            or group['worker_plan_sha256']!=plan_sha
            or group['pinned_files'].get(str(Path(plan_path).resolve()))!=plan_sha
            or group['parent_sha256']!=sha(repo/'scripts/run_main_qwen_task_group_v1.py')):
        raise ValueError('Direct actual main parent/child plan identity differs')
    ledger=base/'outputs/operator_records/three_task_seed_reservations'/(str(p['seed'])+'.json')
    deadline=time.monotonic()+10
    while True:
        try:reservation=read(ledger);break
        except (FileNotFoundError,json.JSONDecodeError):
            if time.monotonic()>=deadline:raise ValueError('Actual parent seed reservation was not published')
            time.sleep(.05)
    if (reservation.get('seed')!=p['seed'] or reservation.get('parent_pid')!=pid
            or reservation.get('native_pid')!=os.getpid()
            or reservation.get('main_commit')!=p['main_commit']
            or reservation.get('group_plan_sha256')!=group_sha):
        raise ValueError('Actual owned seed/native/main reservation differs')
    for ref in ('HEAD','refs/heads/main','refs/remotes/origin/main'):
        import subprocess
        actual=subprocess.check_output(['git','-C',str(repo),'rev-parse',ref],text=True).strip()
        if actual!=p['main_commit']:raise ValueError('Worker is not the declared integrated main')
    return dict(pid=pid,argv=argv,lock=str(lock),shared_fd=fd,group_plan_sha256=group_sha,
                main_commit=p['main_commit'],seed_reservation=str(ledger))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan',required=True);ap.add_argument('--plan-sha256',required=True)
    ap.add_argument('--lock-fd',type=int);ap.add_argument('--validate-only',action='store_true')
    a=ap.parse_args();raw=read(a.plan);repo=Path(raw['repo']).resolve()
    if (sys.version_info[:2]!=(3,9) or not __debug__
            or Path(__file__).resolve()!=repo/'scripts/run_hygiene_v2_qwen.py'):
        raise ValueError('Exact nonoptimized Native3.9 main worker required')
    sys.path.insert(0,str(repo/'src'))
    p=validate_files(repo,a.plan,a.plan_sha256,model_mode=True)
    if a.validate_only:
        print(json.dumps(dict(status='V2_QWEN_FILES_PASS_NO_ENV',Env=0,model=0)));return
    if (a.lock_fd is None or Path(sys.executable).resolve()!=NATIVE.resolve()
            or os.environ.get('CUDA_VISIBLE_DEVICES')!='0'
            or any(os.environ.get(k) for k in ('PYTHONHOME','PYTHONPATH','PYTHONUSERBASE'))):
        raise ValueError('Owned GPU0/separate Native3.9 runtime required')
    parent=main_parent_guard(p,a.plan,a.plan_sha256,a.lock_fd)
    from household_state_bench.hygiene_v2_native_scene import EveningCareWorld
    from household_state_bench.hygiene_v2_qwen_driver import EveningCareQwenDriver
    from household_state_bench.hygiene_v2_garment_binding import prepare_native_garment
    from household_state_bench.hygiene_v2_garment_capture import NativeGarmentCapture
    from household_state_bench.hygiene_v2_motions import NativeGarmentRepresentation
    from household_state_bench.hygiene_task_world import numeric_json
    world=EveningCareWorld.__new__(EveningCareWorld);driver=None;capture=None;error=None;started=time.time()
    result=dict(status='INITIALIZING_V2_QWEN',seed=p['seed'],pid=os.getpid(),parent=parent,
        main_commit=p['main_commit'],training_steps=0,model_calls=0,task_success=False,full_reference_completed=False)
    try:
        EveningCareWorld.__init__(world,repo,p,p['output'],geometry_survey_mode=False)
        prepared=prepare_native_garment(world,read(pin(p['garment_binding_config'])))
        garment=NativeGarmentRepresentation(world,prepared.bindings)
        capture=NativeGarmentCapture(world,prepared.bindings,out=world.out/'garment_qa',
            fixed_cameras=p['garment_qa_cameras'],sensor_documents=pin(p['garment_sensor_documents']))
        garment=capture.install_into(garment)
        driver=EveningCareQwenDriver(world,garment=garment);terminal=driver.run()
        result.update(status='V2_QWEN_EPISODE_PENDING_CLEANUP',current_terminal=terminal,
            actual_tick=world.tick,native_time_seconds=float(world.sim.get_world_time()),
            task_success=terminal['current_terminal_verified'])
    except BaseException as failure:
        error=failure;result.update(status='UNSCORED_RUNTIME_INTERRUPTION',error=repr(failure),traceback=traceback.format_exc())
    finally:
        cleanup_errors=[]
        if capture is not None:
            try:capture.close()
            except BaseException as failure:cleanup_errors.append(dict(stage='garment_QA',error=repr(failure)))
        try:cleanup=world.close() if hasattr(world,'env') else dict(owned_environment_closed=False,environment_not_returned=True)
        except BaseException as failure:cleanup=dict(owned_environment_closed=False,error=repr(failure))
        result.update(cleanup=cleanup,additional_cleanup_errors=cleanup_errors,
            owned_environment_closed=cleanup.get('owned_environment_closed') is True,
            model_calls=driver.model_count if driver is not None else 0,
            started_wall_time=started,finished_wall_time=time.time())
        if error is None and result['owned_environment_closed'] and not cleanup.get('errors') and not cleanup_errors:
            result['status']='V2_QWEN_CURRENT_TERMINAL_VERIFIED' if result['task_success'] else 'V2_QWEN_TASK_INCOMPLETE'
        else:result.update(status='UNSCORED_RUNTIME_INTERRUPTION',task_success=False)
        out=Path(p['output']);out.mkdir(parents=True,exist_ok=True)
        (out/'worker_exit.json').write_text(json.dumps(numeric_json(result),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if result['status']=='UNSCORED_RUNTIME_INTERRUPTION':raise RuntimeError(result.get('error','Owned environment/recording cleanup failed')) from error


if __name__=='__main__':main()
