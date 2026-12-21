"""CPU-only H3 identity checks and execution-metadata rebinding.

This module imports no simulator, Torch, model or network client. The actual
H3 validator, world, driver and garment capture are loaded from the qualified
Qwen checkout only by the separately owned Native worker.
"""
import copy
import hashlib
import json
import os
from pathlib import Path

H3_PROFILE='hygiene_v3_kinematic7_current_wearing_v1'
BED_PROFILE='bed_edge_seated_v1'
EXECUTION_KEYS={'output','records','model_endpoint','group_plan_path'}


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require_h3_controls(plan):
    if (plan.get('kind')!='HYGIENE_V3_QWEN27B_EPISODE' or plan.get('mode')!='qwen'
            or plan.get('wearing_state_profile')!=H3_PROFILE
            or plan.get('bed_rest_profile')!=BED_PROFILE
            or plan.get('model_driver_profile')!='hygiene_evening_v2_qwen27b_v1'
            or plan.get('training')is not False or plan.get('physical_gpu')!=0
            or plan.get('output_repair')is not False or plan.get('hardmask')is not False):
        raise ValueError('Exact qualified seated H3 native/model controls required; never H2')
    if (plan.get('model_choice_budget')!=64 or plan.get('max_suffix_tokens')!=192
            or plan.get('model_wait_ticks')!=12):
        raise ValueError('Same original64-choice/192greedy/12-wait-tick condition required')
    if type(plan.get('seed'))is not int or plan['seed']<0:
        raise ValueError('Explicit original world seed required')
    for key in ('reference_qualification','reference_task_plan','reference_visual_review',
                'wearing_state_contract','source_sha256'):
        if not isinstance(plan.get(key),dict)or not plan[key]:
            raise ValueError('Pinned current H3 qualification missing: '+key)


def runtime_plan(old,arm):
    """Only namespace/endpoint metadata changes; no public or task overrides."""
    require_h3_controls(old)
    if (arm.get('task_id')!='hygiene' or arm.get('seed')!=old['seed']
            or arm.get('baseline_main_commit')!=old['main_commit']):
        raise ValueError('Actual H3 Qwen world-seed/source identity differs')
    p=copy.deepcopy(old)
    p.update(output=arm['output'],records=arm['records'],model_endpoint=arm['endpoint'],
             group_plan_path=arm['group_plan_path'])
    if {k for k in set(p)|set(old)if p.get(k)!=old.get(k)}-EXECUTION_KEYS:
        raise ValueError('Only execution metadata may differ from H3 Qwen')
    require_h3_controls(p)
    return p


def require_closed_baseline(group,worker,result,closed):
    require_h3_controls(worker)
    if (group.get('task_id')!='hygiene' or group.get('with_model')is not True
            or Path(group.get('worker','')).name!='run_hygiene_v3_qwen.py'
            or group.get('seed')!=worker['seed'] or group.get('main_commit')!=worker['main_commit']
            or group.get('repo')!=worker['repo'] or group.get('output')!=worker['output']):
        raise ValueError('Actual H3 Qwen group/worker identity required')
    if (closed.get('status')!='OWNED_TASK_CLOSED' or closed.get('native_pid_absent')is not True
            or closed.get('server_pid_absent')is not True or closed.get('cleanup_errors')
            or closed.get('error') or result.get('owned_environment_closed')is not True
            or result.get('cleanup',{}).get('errors') or result.get('additional_cleanup_errors')):
        raise ValueError('Actually closed Qwen group/environment required before Kimi')
    if (result.get('status')not in ('H3_QWEN_CURRENT_TERMINAL_VERIFIED','H3_QWEN_TASK_INCOMPLETE')
            or result.get('seed')!=worker['seed'] or result.get('main_commit')!=worker['main_commit']
            or type(result.get('task_success'))is not bool):
        raise ValueError('Preserve an unscored/error Qwen attempt; do not substitute a completed baseline')


def verify_actual_parent(arm,case_plan,fd):
    """The H3 worker has the same kernel OFD as its actual direct parent."""
    import fcntl
    from run_main_qwen_task_group_v1 import main_checkout
    baseline=read(arm['baseline_worker_plan'])
    main_checkout(Path(baseline['repo']),arm['baseline_main_commit'])
    stat=Path(arm['shared_lock']).stat();ours=os.fstat(fd)
    parent=os.getppid();other=Path('/proc',str(parent),'fd',str(fd)).stat()
    if (stat.st_dev,stat.st_ino)!=(ours.st_dev,ours.st_ino)or(stat.st_dev,stat.st_ino)!=(other.st_dev,other.st_ino):
        raise ValueError('Actual direct parent must retain the same physicalGPU0 lease')
    argv=[s.decode()for s in Path('/proc',str(parent),'cmdline').read_bytes().split(b'\0')if s]
    if arm['operator_parent']not in argv:raise ValueError('Wrong direct parent operator')
    parent_plan=Path(argv[argv.index('--plan')+1]).resolve();expected=argv[argv.index('--plan-sha256')+1]
    if parent_plan!=Path(arm['group_plan_path']).resolve()or sha(parent_plan)!=expected:
        raise ValueError('Actual parent plan/hash differs')
    p=read(parent_plan);rows=p.get('cases',[])
    if (p.get('schema')!='kimi_h3_matched_group_v1' or len(rows)!=1 or rows[0].get('task')!='hygiene'
            or Path(rows[0]['plan']).resolve()!=Path(case_plan).resolve()
            or rows[0]['sha256']!=sha(case_plan)
            or p['operator_source_pins'].get(arm['operator_parent'])!=sha(arm['operator_parent'])):
        raise ValueError('Pinned H3-only parent/child source binding required')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)


def initialize_h3(repo,plan):
    """Reuse exact H3 classes. Caller owns capture/World cleanup even on failure."""
    from household_state_bench.hygiene_v2_native_scene import EveningCareWorld
    from household_state_bench.hygiene_v3_native_driver import EveningCareH3QwenDriver
    from household_state_bench.hygiene_v2_garment_binding import prepare_native_garment
    from household_state_bench.hygiene_v2_garment_capture import NativeGarmentCapture
    from household_state_bench.hygiene_v2_motions import NativeGarmentRepresentation
    # Not used as a one-shot factory: early construction failures must still be
    # cleaned by the caller's finally. Expose constructors, not a hidden Env.
    return EveningCareWorld,EveningCareH3QwenDriver,prepare_native_garment,NativeGarmentCapture,NativeGarmentRepresentation
