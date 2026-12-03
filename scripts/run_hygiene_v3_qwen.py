"""One actual explicit H3 Qwen27B episode under the main-only lifetime GPU0 parent.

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

from run_hygiene_v3_reference import validate_files, pin, read, sha, NATIVE, UUID


from run_hygiene_v2_qwen import main_parent_guard


def terminal_outcome(terminal):
    """Do not turn unknown post-completion current state into model failure."""
    from household_state_bench.hygiene_v2_workflow import WORKS
    if (set(terminal.get('completed_works',()))==set(WORKS)
            and terminal.get('current_modeled_wearing',{}).get('status')=='UNVERIFIED'):
        return dict(status='UNSCORED_CURRENT_NATIVE_STATE_UNVERIFIED',task_success=None)
    success=terminal.get('current_terminal_verified') is True
    return dict(status='H3_QWEN_CURRENT_TERMINAL_VERIFIED' if success else 'H3_QWEN_TASK_INCOMPLETE',
                task_success=success)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan',required=True);ap.add_argument('--plan-sha256',required=True)
    ap.add_argument('--lock-fd',type=int);ap.add_argument('--validate-only',action='store_true')
    a=ap.parse_args();raw=read(a.plan);repo=Path(raw['repo']).resolve()
    if (sys.version_info[:2]!=(3,9) or not __debug__
            or Path(__file__).resolve()!=repo/'scripts/run_hygiene_v3_qwen.py'):
        raise ValueError('Exact nonoptimized Native3.9 main worker required')
    sys.path.insert(0,str(repo/'src'))
    p=validate_files(repo,a.plan,a.plan_sha256,model_mode=True)
    if a.validate_only:
        print(json.dumps(dict(status='H3_QWEN_FILES_PASS_NO_ENV',Env=0,model=0)));return
    if (a.lock_fd is None or Path(sys.executable).resolve()!=NATIVE.resolve()
            or os.environ.get('CUDA_VISIBLE_DEVICES')!='0'
            or any(os.environ.get(k) for k in ('PYTHONHOME','PYTHONPATH','PYTHONUSERBASE'))):
        raise ValueError('Owned GPU0/separate Native3.9 runtime required')
    parent=main_parent_guard(p,a.plan,a.plan_sha256,a.lock_fd)
    from household_state_bench.hygiene_v2_native_scene import EveningCareWorld
    from household_state_bench.hygiene_v3_native_driver import EveningCareH3QwenDriver
    from household_state_bench.hygiene_v2_garment_binding import prepare_native_garment
    from household_state_bench.hygiene_v2_garment_capture import NativeGarmentCapture
    from household_state_bench.hygiene_v2_motions import NativeGarmentRepresentation
    from household_state_bench.hygiene_task_world import numeric_json
    world=EveningCareWorld.__new__(EveningCareWorld);driver=None;capture=None;error=None;started=time.time()
    result=dict(status='INITIALIZING_H3_QWEN',seed=p['seed'],pid=os.getpid(),parent=parent,
        main_commit=p['main_commit'],training_steps=0,model_calls=0,task_success=None,full_reference_completed=False,
        source_sha256=p['source_sha256'],
        wearing_state_profile=p['wearing_state_profile'],wearing_state_contract=p['wearing_state_contract'],
        candidate_joint_fit='UNSUPPORTED_PRESERVED',natural_cloth_fit_qualified=False)
    if p.get('bed_rest_profile') is not None:
        result.update(bed_rest_profile=p['bed_rest_profile'],ultimate_rest_goal='BED_EDGE_SEATED_REST')
    try:
        EveningCareWorld.__init__(world,repo,p,p['output'],geometry_survey_mode=False)
        prepared=prepare_native_garment(world,read(pin(p['garment_binding_config'])))
        garment=NativeGarmentRepresentation(world,prepared.bindings)
        capture=NativeGarmentCapture(world,prepared.bindings,out=world.out/'garment_qa',
            fixed_cameras=p['garment_qa_cameras'],sensor_documents=pin(p['garment_sensor_documents']))
        garment=capture.install_into(garment)
        driver=EveningCareH3QwenDriver(world,garment=garment);terminal=driver.run()
        result.update(status='H3_QWEN_EPISODE_PENDING_CLEANUP',current_terminal=terminal,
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
            result.update(terminal_outcome(result['current_terminal']))
        else:result.update(status='UNSCORED_RUNTIME_INTERRUPTION',task_success=None)
        out=Path(p['output']);out.mkdir(parents=True,exist_ok=True)
        (out/'worker_exit.json').write_text(json.dumps(numeric_json(result),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if result['status']=='UNSCORED_RUNTIME_INTERRUPTION':raise RuntimeError(result.get('error','Owned environment/recording cleanup failed')) from error


if __name__=='__main__':main()
