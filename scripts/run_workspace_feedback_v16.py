"""One parent-owned workspace v3 reference/Qwen episode, no launch/retry/model load."""
import argparse
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

SHARED = Path('/home/users/junwoojung/household-state-bench')
TASK = SHARED/'task_worktrees/workspace-useframe-v3-r16-feedback'
GROUP = SHARED/'outputs/operator_records/workspace_useframe_v3_r15'
UUID = 'GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
NATIVE = '/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python'
NATIVE_LIB = '/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/lib'
SELF = 'scripts/run_workspace_feedback_v16.py'
PROFILE = 'benchmark/scenarios/workspace_relocation_v2/useframe_pi_v3_r15.json'
PROTOCOL = 'benchmark/scenarios/workspace_relocation_v2/inference_protocol_useframe_v3_r15.json'
SOURCES = {SELF, 'scripts/run_workspace_useframe_v3_r15.py', 'src/household_state_bench/workspace_feedback_v16.py', *('src/household_state_bench/'+name+'.py' for name in (
    '__init__', 'workspace_useframe_v3_r15', 'workspace_release_after_retract_v5', 'workspace_gait_v8', 'workspace_carry_gait_v15', 'workspace_facing_v9', 'workspace_camera_v10', 'workspace_transitions', 'workspace_transition_state', 'workspace_transition_world',
    'workspace_native', 'workspace_pose', 'workspace_workflow', 'workspace_transport', 'workspace_human_reach_v14', 'workspace_inputs', 'workspace_evidence',
    'native_runtime_adapter', 'native_family_pose', 'family_visualization', 'family_navigation', 'public_scene_qwen', 'family_qwen_policy')),
    'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py'}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path, data): Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def pin(repo, row):
    path = (repo/row['path']).resolve()
    if not path.is_relative_to(repo) or sha(path) != row['sha256']: raise ValueError('Repository pin differs: '+str(path))
    return path


def preflight(repo, plan_path, expected):
    if sha(plan_path) != expected: raise ValueError('Exact ROOT plan SHA required')
    plan = read(plan_path)
    if (plan.get('kind') != 'workspace_feedback_v16_run' or plan.get('status') != 'FROZEN_ROOT_EXECUTION'
            or plan.get('mode') not in ('reference', 'qwen') or type(plan.get('seed')) is not int
            or plan.get('max_native_seconds') != 300 or plan.get('max_decisions') != 64):
        raise ValueError('Frozen one-episode workspace v3 controls required')
    if set(plan['runtime_source_sha256']) != SOURCES: raise ValueError('Exact runtime source closure required')
    for path, digest in {**plan['runtime_source_sha256'], **plan['copy_only_sha256']}.items():
        pin(repo, dict(path=path, sha256=digest))
    if not {PROFILE, PROTOCOL, 'assets/workspace_relocation_v2.json',
            'benchmark/scenarios/workspace_relocation_v2/definition.json',
            'scripts/run_workspace_reference.py'} <= set(plan['copy_only_sha256']):
        raise ValueError('Versioned profile/protocol and original constructor input closure required')
    review = read(pin(repo, plan['source_review']))
    if (review.get('status') != 'ROOT_SOURCE_REVIEWED' or review.get('independent_review') is not False
            or review.get('scope') != 'workspace_feedback_v16_source'
            or review.get('runtime_source_sha256', review.get('source_sha256')) != plan['runtime_source_sha256']):
        raise ValueError('Exact explicitly self-reviewed ROOT source map required')
    if 'copy_only_sha256' in review and review['copy_only_sha256'] != plan['copy_only_sha256']:
        raise ValueError('Reviewed constructor/profile/protocol input pins differ')
    external = {row['role']: row for row in plan['external_files']}
    for role in ('dataset', 'scene_config', 'humanoid_urdf', 'humanoid_motion'):
        if role not in external: raise ValueError('Missing external native input: '+role)
    for row in plan['external_files']:
        if not Path(row['path']).is_absolute() or sha(row['path']) != row['sha256']: raise ValueError('External native input changed')
    runtime_row = plan['runtime']
    if sha(runtime_row['path']) != runtime_row['sha256']: raise ValueError('Runtime input bytes changed')
    runtime = read(runtime_row['path'])
    for role in ('dataset', 'humanoid_urdf', 'humanoid_motion'):
        if Path(runtime[role]).resolve() != Path(external[role]['path']).resolve(): raise ValueError('Runtime/external binding differs')
    with gzip.open(runtime['dataset'], 'rt', encoding='utf-8') as stream: dataset = json.load(stream)
    episodes = [row for row in dataset['episodes'] if str(row.get('episode_id')) == '9502']
    if len(episodes) != 1 or (Path(runtime['scenes_dir'])/Path(episodes[0]['scene_dataset_config']).name).resolve() != Path(external['scene_config']['path']).resolve():
        raise ValueError('Known-house scaffold binding differs')
    legacy_path = repo/'scripts/run_workspace_reference.py'
    spec = importlib.util.spec_from_file_location('workspace_v3_seed_gate', legacy_path)
    legacy = importlib.util.module_from_spec(spec); spec.loader.exec_module(legacy)
    seed_row = plan['seed_inventory']; legacy.seed_gate(pin(repo, seed_row), seed_row['sha256'], plan['seed'], repo)
    baseline=plan['baseline_first_request']
    if not Path(baseline['path']).is_absolute() or sha(baseline['path'])!=baseline['sha256']:raise ValueError('Exact saved R15 first public request required')
    return plan


def valid_task_directory(repo):
    return (repo.parent == SHARED/'task_worktrees'
            and re.fullmatch(re.escape(TASK.name)+r'(?:-[A-Za-z0-9_-]+)?',repo.name) is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'plan', 'plan-sha256', 'parent-control'): parser.add_argument('--'+name, required=True)
    parser.add_argument('--parent-lock-fd', type=int, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(); repo = Path(args.repo).resolve()
    plan = preflight(repo, args.plan, args.plan_sha256)
    record = Path(plan['record_dir']).resolve(); out = Path(plan['output']).resolve()
    operator_root = SHARED/'outputs/operator_records'
    case = plan.get('case_id')
    pinned_task = Path(plan['task_repository']).resolve()
    if (repo != pinned_task or repo.parent != SHARED/'task_worktrees'
            or not valid_task_directory(repo)
            or not isinstance(case, str) or re.fullmatch(r'[A-Za-z0-9_-]+', case) is None
            or not record.is_relative_to(operator_root) or out != repo/'outputs'/case
            or not Path(args.plan).resolve().is_relative_to(operator_root)
            or not Path(args.parent_control).resolve().is_relative_to(operator_root)
            or out.exists() or (record/'worker_result.json').exists()):
        raise ValueError('Fresh exact task/group/output binding required')
    if (not args.execute or not __debug__ or not sys.platform.startswith('linux') or sys.version_info[:2] != (3, 9)
            or Path(sys.executable).resolve() != Path(NATIVE).resolve()
            or os.environ.get('CUDA_VISIBLE_DEVICES') != '0' or os.environ.get('LD_LIBRARY_PATH') != NATIVE_LIB
            or os.environ.get('PYTHONNOUSERSITE') != '1'
            or any(os.environ.get(k) for k in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONOPTIMIZE'))):
        raise RuntimeError('Explicit reviewed native3.9 GPU0 environment required')
    parent = read(args.parent_control)
    if (parent.get('schema') != 'three_task_execution_parent_control_v1'
            or parent.get('pid') != os.getppid() or parent.get('parent_pid') != os.getppid()
            or parent.get('plan_sha256') != args.plan_sha256 or Path(parent['plan_path']).resolve() != Path(args.plan).resolve()
            or parent.get('max_planning_seconds') != 60 or parent.get('max_restore_seconds') != 10
            or parent.get('shared_gpu0_fd') != args.parent_lock_fd or parent.get('inherited_lock_fd') != args.parent_lock_fd
            or Path(parent['shared_lock_path']) != SHARED/'outputs/operator_records/pro6000_gpu0.lock'
            or parent['shared_lock'] != parent['shared_lock_path']
            or plan['parent'] != dict(pid=os.getppid(), shared_gpu0_fd=args.parent_lock_fd,
                shared_lock_path=parent['shared_lock_path'], contract_sha256=parent['contract_sha256'])
            or not Path(parent['heartbeat_path']).resolve().is_relative_to(operator_root)):
        raise RuntimeError('Exact live parent binding and bounded planning/restore watchdog required')
    if parent['actual_command'] != [p.decode() for p in Path('/proc/self/cmdline').read_bytes().split(b'\0') if p]:
        raise RuntimeError('Actual child argv differs from parent binding')
    import fcntl
    actual, expected = os.fstat(args.parent_lock_fd), (SHARED/'outputs/operator_records/pro6000_gpu0.lock').stat()
    if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino): raise RuntimeError('Inherited global GPU0 FD differs')
    fcntl.flock(args.parent_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    local = repo/'outputs/operator_records'; local.mkdir(parents=True, exist_ok=True)
    record.mkdir(parents=True, exist_ok=True)
    world = None; outcome = dict(status='ERROR', pid=os.getpid(), parent_pid=os.getppid(), mode=plan['mode'],
        seed=plan['seed'], plan_sha256=args.plan_sha256, environment_constructor_calls=0, model_calls=0,
        success=False, native_ready=False, owned_environment_closed=False)
    try:
        reservation = plan['seed_reservation']
        if (not Path(reservation['path']).resolve().is_relative_to(operator_root)
                or sha(reservation['path']) != reservation['sha256']):
            raise ValueError('Exact global matched-arm reservation link required')
        reserved = read(reservation['path'])
        if (reserved.get('seed') != plan['seed'] or reserved.get('parent_pid') != os.getppid()
                or reserved.get('contract_sha256') != parent['contract_sha256']
                or case not in reserved.get('allowed_case_ids', [])):
            raise ValueError('Declared matched seed/arm reservation required; no retry')
        ledger = local/'workspace_seeds'; ledger.mkdir(exist_ok=True)
        with (ledger/(case+'.json')).open('x') as stream:
            json.dump(dict(seed=plan['seed'], pid=os.getpid(), parent_pid=os.getppid(), plan_sha256=args.plan_sha256), stream)
        uuid, free = [s.strip() for s in subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'], text=True).strip().split(',')]
        if uuid != UUID or int(free) < 4096: raise RuntimeError('Physical GPU0 UUID/4GiB admission failed')
        sys.path.insert(0, str(repo/'src'))
        from household_state_bench.workspace_feedback_v16 import WorkspaceFeedbackWorld as WorkspaceUseFrameWorld, VERSION
        controls = dict(version=VERSION, status='FROZEN_ROOT_EXECUTION', runtime_sha256=plan['runtime']['sha256'],
            source_sha256={**plan['runtime_source_sha256'], **plan['copy_only_sha256']},
            installed_transition_sources=plan['installed_transition_sources'], heartbeat_path=parent['heartbeat_path'])
        world = WorkspaceUseFrameWorld.__new__(WorkspaceUseFrameWorld)
        world.__init__(repo, plan['runtime']['path'], out, plan['seed'], plan['private_policy'], controls=controls, mode=plan['mode'])
        for relative, digest in controls['source_sha256'].items():
            target = out/'source_snapshot'/relative; target.parent.mkdir(parents=True, exist_ok=True)
            # The unchanged base constructor may already have copied this exact file.
            if target.exists():
                if sha(target) != digest: raise RuntimeError('Constructor source snapshot differs')
            else: shutil.copyfile(repo/relative, target)
        write(out/'execution_freeze.json', dict(plan_sha256=args.plan_sha256, source_sha256=controls['source_sha256'],
            profile=PROFILE, controller=plan['mode'], seed=plan['seed'], private_policy=plan['private_policy'],
            parent_pid=os.getppid(), pid=os.getpid(), native_ready=False, model_calls_at_start=0))
        if plan['mode'] == 'qwen':
            from household_state_bench.public_scene_qwen import PublicSceneQwenClient
            from household_state_bench.workspace_feedback_v16 import FirstInputMatchClient
            baseline = plan['baseline_first_request']
            world.robot_client = FirstInputMatchClient(PublicSceneQwenClient(plan['model_endpoint'], out/'policy_transport', max_tokens=192), baseline['path'], baseline['sha256'], out)
        world.run(); outcome['status'] = 'CURRENT_TERMINAL_REACHED'; outcome['success'] = world.runtime_terminal()
    except BaseException as failure:
        outcome['error'] = repr(failure)
        if world is not None: world.error = repr(failure)
        raise
    finally:
        try:
            if world is not None:
                outcome['environment_constructor_calls'] = getattr(world, 'init_audit', {}).get('environment_constructor_calls', 0)
                outcome['model_calls'] = getattr(world, 'policy_requests', 0) if plan['mode'] == 'qwen' else 0
                outcome['model_responses_received'] = len(getattr(world, 'decisions', [])) if plan['mode'] == 'qwen' else 0
                if hasattr(world, 'env'):
                    outcome['owned_environment_close_attempted'] = True
                    try:
                        world.close(); outcome['owned_environment_closed'] = True
                    except BaseException as cleanup_error:
                        outcome['cleanup_error'] = repr(cleanup_error)
                        # No duplicate close call. The inherited close has its
                        # own finally; missing return is not closure proof.
        finally:
            write(record/'worker_result.json', outcome)
            os.close(args.parent_lock_fd)


if __name__ == '__main__': main()
