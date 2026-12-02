"""Manual model-free motion check; one exclusive GPU0 group, no retry."""
import argparse
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, value):
    Path(p).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main():
    if not __debug__ or sys.flags.optimize != 0:
        raise RuntimeError("Optimized Python disables execution guards")
    a = argparse.ArgumentParser()
    a.add_argument('--plan', required=True)
    a.add_argument('--plan-sha', required=True)
    a.add_argument('--lock-fd', type=int, required=True)
    args = a.parse_args()
    assert sha(args.plan) == args.plan_sha
    p = read(args.plan)
    assert p['schema'] == 'exercise_session_deadlift_motion_probe_v6'
    assert p['training'] is False and p['mode'] == 'deadlift_motion' and p['model_calls_planned'] == 0
    assert sys.version_info[:2] == (3, 9) and __debug__
    assert Path(sys.executable).resolve() == Path(p['native_python']).resolve()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0' and os.environ.get('LD_LIBRARY_PATH') == p['native_lib']
    assert not any(os.environ.get(k) for k in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONOPTIMIZE'))
    root, out, group = (Path(p[k]) for k in ('repo', 'output', 'records'))
    assert not out.exists() and not group.exists()
    for row in p['source_files']:
        assert sha(root / row['path']) == row['sha256'], row['path']
    assert sha(p['motion_cpu_review']['path']) == p['motion_cpu_review']['sha256']
    assert read(p['motion_cpu_review']['path'])['status'] == 'AUTHOR_CPU_MOTION_CONTRACT_PASS_NATIVE_PENDING'
    assert sha(p['operator_peer_review']['path']) == p['operator_peer_review']['sha256']
    assert read(p['operator_peer_review']['path'])['status'] == 'OPERATOR_SOURCE_PEER_REVIEW_PASS_NATIVE_PENDING'
    if args.lock_fd < 0 or Path('/proc/self/fd/'+str(args.lock_fd)).resolve() != Path(p['shared_lock']).resolve():
        raise RuntimeError('Wrong inherited task-group lease descriptor')
    lease = os.fdopen(args.lock_fd, 'a+')
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = read(p['owner']) if Path(p['owner']).exists() else {}
    for key in ('pid', 'parent_pid', 'server_pid', 'native_pid'):
        pid = previous.get(key)
        assert not pid or not Path('/proc', str(int(pid))).exists()
    uuid, free = [x.strip() for x in subprocess.check_output(['nvidia-smi', '-i', '0',
        '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'], text=True).strip().split(',')]
    assert uuid == p['gpu_uuid'] and int(free) >= 4096
    group.mkdir(parents=True, exist_ok=False)
    with Path(p['seed_ledger']).open('x') as f:
        json.dump(dict(seed=p['seed'], pid=os.getpid(), plan_sha256=args.plan_sha), f)
    write(p['owner'], dict(status='EXERCISE_SESSION_V2_MOTION_PROBE', pid=os.getpid(),
        physical_gpu=0, gpu_lock_held=True, output=str(out)))
    sys.path.insert(0, str(root/'src'))
    result = dict(status='MOTION_PROFILE_IMPLEMENTATION_OR_NATIVE_ERROR', seed=p['seed'],
        pid=os.getpid(), plan_sha256=args.plan_sha, model_calls=0, training=False, Env=0,
        full_task=False, actual_new_scenario_layout=False)
    world = trial = None
    try:
        from household_state_bench.native_mesh_frames import verify_loaded_descriptor_binding
        from household_state_bench.exercise_attachment_v2 import InstalledManagersV2
        from household_state_bench.exercise_all_heading_runtime_v9 import ExerciseAllHeadingWorldV9
        from household_state_bench.exercise_session_probe_v5 import ExerciseSessionDeadliftProbeV5
        import habitat_sim
        for name in ('habitat.articulated_agents.mobile_manipulator', 'habitat.articulated_agents.robots.spot_robot',
            'habitat.articulated_agents.manipulator', 'habitat.articulated_agents.articulated_agent_base',
            'habitat.articulated_agents.humanoids.kinematic_humanoid',
            'habitat.articulated_agent_controllers.humanoid_rearrange_controller'):
            importlib.import_module(name)
        binding = verify_loaded_descriptor_binding(read(root/p['descriptor_proof']['metadata']['path']),
            read(root/p['descriptor_proof']['parent_launch']['path']))
        roles = {x['role']: x for x in p['external_files']}
        managers = InstalledManagersV2(roles['grasp_manager'], roles['agent_manager'],
            roles['kinematic_relationship_manager'], diagnostic_path=group/'manager_code_binding.json')
        world = ExerciseAllHeadingWorldV9.__new__(ExerciseAllHeadingWorldV9)
        world.descriptor_binding, world.manager_contract = binding, managers
        world.floor_cover_provenance = p['floor_cover_source']
        world.execution_mode = 'deadlift_motion_v2'
        world.__init__(root, p['runtime']['path'], root/p['layout'], out, p['seed'])
        trial = ExerciseSessionDeadliftProbeV5(world, private_policy='block_first', max_seconds=20.)
        result.update(trial.run_deadlift_probe())
    except BaseException as exc:
        result.update(error=repr(exc), stop_reason='MOTION_OR_IMPLEMENTATION_ERROR')
    finally:
        result['Env'] = getattr(world, 'init_audit', {}).get('environment_constructor_calls', 0)
        result['native_tick'] = getattr(world, 'tick', None)
        if world is not None and hasattr(world, 'sim'):
            result['native_seconds'] = float(world.sim.get_world_time())
        try:
            if world is not None and hasattr(world, 'env'):
                world.close()
                result['environment_closed'] = True
        except BaseException as exc:
            result['cleanup_error'] = repr(exc)
            result['motion_status_before_cleanup_error'] = result['status']
            result.update(status='MOTION_PROFILE_IMPLEMENTATION_OR_NATIVE_ERROR', stop_reason='CLEANUP_ERROR')
        if out.exists():
            write(out/'result.json', result)
        write(group/'native_result.json', result)
        write(p['owner'], dict(status='RELEASED_EXERCISE_SESSION_MOTION_V2', pid=None,
            last_pid=os.getpid(), gpu_lock_held=False, output=str(out), updated_at=time.time()))
        lease.close()
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
