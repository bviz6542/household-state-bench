"""One explicit, frozen living-room reference on Pro6000 GPU0. No model startup."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

GPU_UUID = 'GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
SHARED = Path('/home/users/junwoojung/household-state-bench')
CONFIG_SOURCE = 'src/household_state_bench/family_livingroom_config.py'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def publish(path, value):
    path = Path(path)
    temp = path.with_name(path.name+'.tmp.'+str(os.getpid()))
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    os.replace(str(temp), str(path))


def validate(plan_path, expected, visual_pose_probe_only=False, held_table_placement_probe_only=False):
    if visual_pose_probe_only and held_table_placement_probe_only:
        raise ValueError('Choose exactly one explicit probe selection')
    plan_path = Path(plan_path)
    if sha(plan_path) != expected:
        raise ValueError('Exact prospective plan SHA differs')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if plan['schema'] != 'family_livingroom_reference_prospective_v9' or plan['status'] != 'FROZEN_PROSPECTIVE':
        raise ValueError('A new frozen R9 living-room prospective plan is required; preserve old runs')
    wanted_mode = 'visual_pose_probe' if visual_pose_probe_only or held_table_placement_probe_only else 'scripted_reference'
    if plan['mode'] != wanted_mode or plan['model_calls'] != 0 or plan['training'] is not False:
        raise ValueError('This launcher is a native reference only; no model or training')
    root = Path(plan['repo']).resolve()
    allowed_source = SHARED/'outputs/operator_records/family_livingroom_v3'
    allowed_output = SHARED/'outputs/family_livingroom_v3'
    if allowed_source not in root.parents or allowed_output not in Path(plan['output']).resolve().parents:
        raise ValueError('Use isolated living-room source/output namespaces; preserve other task runs')
    for row in plan['source_files']:
        path = (root/row['path']).resolve()
        if root not in path.parents or sha(path) != row['sha256']:
            raise ValueError('Frozen source/data bytes differ: '+row['path'])
    if sum(row['path'] == CONFIG_SOURCE for row in plan['source_files']) != 1:
        raise ValueError('Pin the single authoritative R9 timing module exactly once')
    # Execute the pure config only AFTER its raw bytes passed the source gate.
    spec = importlib.util.spec_from_file_location('livingroom_frozen_timing', root/CONFIG_SOURCE)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    if (plan['timing_profile'] != config.timing_config()
            or plan['pack_seconds'] != config.PACK_SECONDS
            or plan['finish_seconds'] != config.FINISH_SECONDS or plan['physical_gpu'] != 0):
        raise ValueError('Frozen R9 timing profile/physical GPU differ')
    if type(plan['seed']) is not int or plan['seed'] < 0:
        raise ValueError('Invalid fresh seed')
    if held_table_placement_probe_only:
        if (plan.get('probe_selection') != 'HELD_TABLE_PLACEMENT_ONLY'
                or plan.get('execution_scope') != 'HELD_TABLE_PLACEMENT_PREREQUISITE_ONLY'
                or plan.get('fixture_count') != 3 or type(plan['max_seconds']) not in (int,float)
                or not 0 < plan['max_seconds'] <= 45):
            raise ValueError('Held-table probe requires exact selection, three fixtures and at most45 native seconds')
    elif plan.get('probe_selection') is not None:
        raise ValueError('Probe selection requires its dedicated explicit CLI flag')
    elif visual_pose_probe_only:
        if plan.get('execution_scope') != 'POSE_MOTION_PREREQUISITE_ONLY' or not 0 < plan['max_seconds'] <= 180:
            raise ValueError('Short probe requires bounded geometry/motion-only scope')
    elif not config.PACK_SECONDS*12+config.FINISH_SECONDS*4 < plan['max_seconds'] <= 1500:
        raise ValueError('Invalid full-reference native horizon')
    if not plan['asset_files']:
        raise ValueError('Pin the existing asset manifests and actual meshes/configs')
    for row in plan['asset_files']:
        path = Path(row['path']).resolve()
        if SHARED not in path.parents or sha(path) != row['sha256']:
            raise ValueError('Pinned existing asset bytes differ: '+row['path'])
    if not plan['source_files'] or sha(plan['runtime']) != plan['runtime_sha256']:
        raise ValueError('Frozen runtime/source inventory missing or changed')
    if Path(plan['output']).exists():
        raise FileExistsError('Existing raw output must be preserved')
    return plan


def live_owner_pids(owner):
    values = [owner.get(key) for key in ('pid','parent_pid','server_pid','native_pid')]
    values += [owner.get(key, {}).get('pid') if isinstance(owner.get(key), dict) else owner.get(key)
               for key in ('parent','server','native')]
    return [value for value in values if value and int(value) != os.getpid()
            and Path('/proc/'+str(int(value))).exists()]


def execute(plan, plan_sha):
    import fcntl
    if sys.version_info[:2] != (3,9) or os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise RuntimeError('Use the existing native Python3.9 with physical GPU0 only')
    records = SHARED/'outputs/operator_records'
    lock = (records/'pro6000_gpu0.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    owner_path = records/'gpu0_current_owner.json'
    old = json.loads(owner_path.read_text()) if owner_path.exists() else {}
    # No wait, automatic retry, adoption or signal. Fail before Env/seed use.
    if live_owner_pids(old):
        raise RuntimeError('An informational previous owner is still alive')
    gpu = subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free',
                                   '--format=csv,noheader,nounits'], text=True)
    uuid, free = [value.strip() for value in gpu.strip().split(',')]
    if uuid != GPU_UUID or int(free) < 4096:
        raise RuntimeError('Pro6000 physical GPU0 identity/native4GiB admission gate failed')
    registry = records/'family_seeds'
    registry.mkdir(exist_ok=True)
    reservation = registry/(str(plan['seed'])+'.json')
    if reservation.exists():
        raise FileExistsError('A prior globally recorded family seed cannot be replayed')
    out = Path(plan['output'])
    out.parent.mkdir(parents=True, exist_ok=True)
    write_new(reservation, dict(seed=plan['seed'], pid=os.getpid(), output=str(out),
                               prospective_plan_sha256=plan_sha, scope='family_livingroom_v3_once'))
    owner = dict(status='FAMILY_LIVINGROOM_REFERENCE_RUNNING', pid=os.getpid(), physical_gpu=0,
                 gpu_uuid=uuid, output=str(out), updated_at=time.time(), gpu_lock_held=True)
    publish(owner_path, owner)
    root = Path(plan['repo']).resolve()
    sys.path.insert(0, str(root/'src'))
    world = None
    error = None
    try:
        from household_state_bench.native_family_livingroom import FamilyLivingroomWorld, LivingroomReference
        world = FamilyLivingroomWorld.__new__(FamilyLivingroomWorld)
        world.__init__(root, plan['runtime'], out, plan['seed'])
        write_new(out/'prospective_plan_exact.json', plan)
        write_new(out/'execution_gate.json', dict(pid=os.getpid(), physical_gpu=0, gpu_uuid=uuid,
            free_mib_before_env=int(free), seed=plan['seed'], plan_sha256=plan_sha,
            previous_owner=old, kernel_flock_held=True, training=False, model_calls=0,
            mode=plan['mode'], timing_profile=plan['timing_profile'], success_not_inferred_from_mode=True))
        driver = LivingroomReference(world, plan['private_policy'], plan['max_seconds'])
        try:
            if plan['mode'] == 'visual_pose_probe':
                if plan.get('probe_selection') == 'HELD_TABLE_PLACEMENT_ONLY':
                    driver.run_held_table_placement_probe()
                else:
                    driver.run_visual_pose_probe()
            else:
                driver.run()
        finally:
            driver.close()
    except BaseException as failure:
        error = repr(failure)
        if out.is_dir():
            write_new(out/'launcher_failure.json', dict(error=error, pid=os.getpid(), retry=False))
        raise
    finally:
        cleanup_error = None
        initialization = dict(getattr(world, 'init_audit', {})) if world is not None else {}
        if world is not None and hasattr(world, 'env'):
            try:
                world.close()
            except BaseException as failure:
                cleanup_error = repr(failure)
        if out.is_dir():
            # A partially failed constructor may already have created/closed an
            # Env without assigning world.env. Preserve the adapter's actual
            # counters independently of our returned-world close observation.
            write_new(out/'native_initialization_audit.json', dict(
                adapter_initialization_audit=initialization,
                returned_world_has_env=world is not None and hasattr(world, 'env'),
                native_attempt_count_inferred_from_has_env=False))
            write_new(out/'owned_cleanup.json', dict(pid=os.getpid(), environment_close_error=cleanup_error,
                environment_close_called=world is not None and hasattr(world, 'env'),
                error=error, physical_gpu=0, signals_to_other_processes=0))
        publish(owner_path, dict(status='RELEASED' if cleanup_error is None else 'CLEANUP_INCOMPLETE',
            pid=None, last_pid=os.getpid(), output=str(out), cleanup_error=cleanup_error,
            updated_at=time.time(), gpu_lock_held=False))
        # Closing only after the owned environment is closed releases our OFD.
        lock.close()
        if cleanup_error is not None:
            raise RuntimeError('Owned native cleanup failed: '+cleanup_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha', required=True)
    parser.add_argument('--execute', action='store_true')
    probes = parser.add_mutually_exclusive_group()
    probes.add_argument('--visual-pose-probe-only', action='store_true',
                        help='Require a separate frozen geometry/motion probe; no task-success claim')
    probes.add_argument('--held-table-placement-probe-only', action='store_true',
                        help='Require exactly three short held-placement fixtures; no task-success claim')
    args = parser.parse_args()
    plan = validate(args.plan, args.plan_sha, args.visual_pose_probe_only, args.held_table_placement_probe_only)
    if not args.execute:
        print(json.dumps(dict(status='CPU_PLAN_VERIFIED_NO_EXECUTION', seed=plan['seed'])))
        return
    execute(plan, args.plan_sha)


if __name__ == '__main__':
    main()
