"""One ROOT-frozen complete hygiene reference or current-image Qwen attempt.

Run only as the direct child of the owned three-task execution parent. This
script never starts a model, acquires a second GPU lease, retries or kills jobs.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',required=True);parser.add_argument('--plan',required=True)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--parent-control',required=True)
    parser.add_argument('--parent-lock-fd',type=int,required=True);parser.add_argument('--execute',action='store_true')
    args=parser.parse_args();repo=Path(args.repo).resolve();sys.path.insert(0,str(repo/'src'))
    if not __debug__ or Path(__file__).resolve()!=repo/'scripts/run_hygiene_toothpaste_probe_v1.py':raise ValueError('Exact nonoptimized task-owned child required')
    from household_state_bench.hygiene_task_plan import validate,verify_parent,GPU_UUID
    p,external=validate(repo,args.plan,args.plan_sha256)
    if not args.execute:raise ValueError('ROOT explicit frozen manual execution required')
    if args.parent_lock_fd!=p['parent']['shared_gpu0_fd']:raise ValueError('CLI inherited FD differs from frozen case')
    parent=verify_parent(p,args.parent_control,args.plan,args.plan_sha256)
    uuid,free=[x.strip() for x in subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')]
    if uuid!=GPU_UUID or int(free)<4096:raise RuntimeError('Actual GPU0 UUID / native 4GiB admission failed')
    # Every repository import must resolve to the exact isolated task checkout.
    modules={}
    for relative,digest in p['source_sha256'].items():
        if not relative.startswith('src/household_state_bench/') or not relative.endswith('.py'):continue
        name='household_state_bench' if relative.endswith('/__init__.py') else 'household_state_bench.'+Path(relative).stem
        module=importlib.import_module(name);actual=Path(module.__file__).resolve()
        if actual!=(repo/relative).resolve() or hashlib.sha256(actual.read_bytes()).hexdigest()!=digest:raise RuntimeError('Loaded source differs: '+relative)
        modules[relative]=dict(actual_path=str(actual),sha256=digest)
    from household_state_bench.hygiene_task_world import HygieneTaskWorld,numeric_json,needs_failure_frame
    from household_state_bench.hygiene_toothpaste_prefix_v1 import ToothpasteReleasePrefix
    world=HygieneTaskWorld.__new__(HygieneTaskWorld);driver=None;error=None;cleanup=None;result=None;started=time.time()
    report=dict(kind='hygiene_toothpaste_release_prefix_v1',mode=p['mode'],case_id=p['case_id'],seed=p['seed'],pid=os.getpid(),
        parent=parent,plan_sha256=args.plan_sha256,status='STARTED',model_calls=0,workflow_commits=0,
        profile=p['profile'],clock_profile=p['clock_profile'],FRAME_BOUND=False,physical_contact_or_cleanliness_validated=False,full_reference_completed=False,
        loaded_sources=modules,external_inputs=external)
    try:
        HygieneTaskWorld.__init__(world,repo,p,p['output'])
        driver=ToothpasteReleasePrefix(world);result=driver.run()
        report.update(status='TOOTHPASTE_RELEASE_PREFIX_PENDING_CLEANUP',terminal=result,
            probe_success=result['probe_success'],full_reference_completed=False,model_calls=driver.model_count,workflow_commits=len(world.flow.completed))
    except BaseException as failure:
        error=failure;report.update(status='ERROR',error=repr(failure),traceback=traceback.format_exc(),
            failure_classification='RUNTIME_OR_GEOMETRY_INCOMPLETE_NOT_AUTOMATIC_MODEL_POLICY_FAILURE')
        if hasattr(world,'out') and world.out.exists():
            # A post-step grasp/motion gate can reject AFTER the actual tick
            # advanced but BEFORE its normal capture. Record that sole current
            # interval once; never duplicate a captured tick or conceal a gap.
            if hasattr(world,'env'):
                try:
                    if needs_failure_frame(world.tick,world.frame_count,world.frame_rows):
                        world.capture_frame('RUNTIME FAILED','observed failed native interval; no new work ACK')
                        report['failure_interval_captured_tick']=world.tick
                except BaseException as capture_error:report['failure_interval_capture_error']=repr(capture_error)
            world.write('failure.json',report)
    finally:
        if driver is not None:
            try:driver.preserve_evidence()
            except BaseException as evidence_error:report['partial_evidence_error']=repr(evidence_error)
            report.update(model_calls=driver.model_count,workflow_commits=len(world.flow.completed),tick=world.tick)
        if hasattr(world,'env'):
            try:cleanup=world.close()
            except BaseException as close_error:cleanup=dict(owned_environment_closed=False,error=repr(close_error))
        else:cleanup=dict(owned_environment_closed=False,environment_not_returned=True,initializer_audit=getattr(world,'init_audit',{}))
        report.update(cleanup=cleanup,initialization=getattr(world,'init_audit',{}),finished_wall_time=time.time(),started_wall_time=started)
        if error is None and (not cleanup.get('owned_environment_closed') or cleanup.get('errors')):
            report.update(status='ERROR',cleanup_failure=True);error=RuntimeError('Owned cleanup/video validation failed')
        elif error is None:report['status']='TOOTHPASTE_RELEASE_PREFIX_PASS'
        if hasattr(world,'out') and world.out.exists():
            world.write('owned_cleanup.json',cleanup);world.write('result.json',report)
    if error is not None:raise RuntimeError(report.get('error',repr(error))) from error


if __name__=='__main__':main()
