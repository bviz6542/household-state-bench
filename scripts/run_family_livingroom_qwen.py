"""One fresh current-family Qwen episode under ROOT's inherited GPU0 group.

No server startup, seed allocation, download, process signal, automatic retry,
environment installation or independent lock ownership is performed here.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import sys

SHARED = Path('/home/users/junwoojung/household-state-bench')
UUID = 'GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
MODEL = 'Qwen/Qwen3.8-27B'
REVISION = '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
R19_PLAN_SHA = '180bde64c444fb3914cdcf690a20080d351bc785c308f99f550655c0dca4fa19'
R19_CONSISTENCY_SHA = '24f4ccf4c3ee0273b897bf7c73e3a1d23eb44fffd08471bfb2634b938b9409db'
REQUIRED_NEW = {
    'scripts/run_family_livingroom_qwen.py',
    'src/household_state_bench/family_livingroom_qwen_evaluation.py',
}
REFERENCE_COMPATIBILITY = {
    'src/household_state_bench/family_visualization.py': dict(
        reference_sha256='69278a28c405e541e58089c6cff182d662ec844e5c99f145b8fac17b398b9552',
        evaluation_sha256='d7ec5c1a805f5cc6c44ec648b0ff781a4c236e684994c29af75d89f66506ba12',
        scope='Only an optional camera_candidate_factory=None argument was added on main. R19 passes no factory; default camera_candidates calls remain the same. Not a new geometry/camera validation.'),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def require(value, message):
    if not value:
        raise ValueError(message)


def pin(path, expected):
    require(isinstance(expected, str) and len(expected) == 64
            and all(c in '0123456789abcdef' for c in expected), 'Exact SHA256 required')
    path = Path(path).resolve()
    require(path.is_file() and sha(path) == expected, 'Pinned file changed: ' + str(path))
    return path


def source_map(rows):
    require(isinstance(rows, list) and rows, 'Explicit source inventory required')
    result = {}
    for row in rows:
        rel = PurePosixPath(row['path'])
        require(not rel.is_absolute() and '..' not in rel.parts and str(rel) == row['path'],
                'Source paths must be normalized relative POSIX paths')
        require(row['path'] not in result, 'Duplicate source pin')
        result[row['path']] = row['sha256']
    return result


def output_namespace(repo, output):
    root, out = Path(repo).resolve(), Path(output).resolve()
    require(SHARED / 'task_worktrees' in root.parents,
            'Use an isolated new source under Pro task_worktrees')
    require(root / 'outputs' in out.parents,
            'Only this isolated task root outputs namespace is allowed')
    require(not out.exists(), 'Preserve existing raw output; no resume or retry')
    return root, out


def validate_plan(path, expected):
    """CPU-only byte/link validation; no module execution or seed use."""
    path = pin(path, expected)
    plan = read(path)
    require(plan.get('schema') == 'family_livingroom_qwen_prospective_v1'
            and plan.get('status') == 'FROZEN_PROSPECTIVE', 'Freeze a new model-evaluation plan')
    require(plan.get('mode') == 'frozen_qwen27b_evaluation' and plan.get('training') is False
            and plan.get('optimizer_steps') == 0, 'Frozen inference only')
    require(plan.get('physical_gpu') == 0 and plan.get('gpu_uuid') == UUID, 'Pro6000 GPU0 only')
    require(plan.get('model') == MODEL and plan.get('revision') == REVISION, 'Pinned27B only')
    require(plan.get('private_policy') == 'private_priority_05', 'Use the R19 private05 condition')
    require(type(plan.get('seed')) is int and plan['seed'] >= 0, 'Fresh integer seed required')
    require(type(plan.get('max_decisions')) is int and plan['max_decisions'] == 64
            and type(plan.get('max_seconds')) in (int, float)
            and math.isfinite(plan['max_seconds']) and 120 <= plan['max_seconds'] <= 1500
            and plan.get('passive_tail') is True, 'Freeze64choices/bounded native time/explicit tail')
    require(type(plan.get('port')) is int and 1024 <= plan['port'] <= 65535,
            'An explicit loopback server port is required')
    root, out = output_namespace(plan['repo'], plan['output'])
    model_root = Path(plan['model_root']).resolve()
    require(model_root == SHARED / 'models/Qwen3.8-27B' / REVISION, 'Use existing pinned local weights')
    reference = read(pin(plan['reference_plan']['path'], plan['reference_plan']['sha256']))
    require(plan['reference_plan']['sha256'] == R19_PLAN_SHA
            and reference.get('private_policy') == 'private_priority_05'
            and reference.get('model_calls') == 0, 'Bind the exact completed R19 reference plan')
    require(plan['max_seconds'] == reference['max_seconds'],
            'Keep the exact R19 native deadline; do not retune it after results')
    consistency = read(pin(plan['reference_consistency']['path'], plan['reference_consistency']['sha256']))
    require(plan['reference_consistency']['sha256'] == R19_CONSISTENCY_SHA
            and consistency.get('status') == 'EVIDENCE_CONSISTENT_CURRENT_TERMINAL_AND_OWNED_CLOSE_PASS',
            'Bind the exact current-terminal/owned-close R19 note, not a global readiness claim')
    sources = source_map(plan['source_files'])
    old_sources = source_map(reference['source_files'])
    require(REQUIRED_NEW <= set(sources), 'Pin both new worker and bridge')
    require(plan.get('reference_source_compatibility') == REFERENCE_COMPATIBILITY,
            'Pin the single reviewed default-preserving shared-camera compatibility difference')
    for rel, digest in old_sources.items():
        exception = REFERENCE_COMPATIBILITY.get(rel)
        require((digest == exception['reference_sha256']
                 and sources.get(rel) == exception['evaluation_sha256']) if exception
                else sources.get(rel) == digest,
                'R19 source/data changed outside the exact reviewed compatibility difference: ' + rel)
    for rel, digest in sources.items():
        current = (root / rel).resolve()
        require(root in current.parents, 'Source escapes isolated root')
        pin(current, digest)
    require(plan['runtime_sha256'] == reference['runtime_sha256'], 'Retain exact reference runtime bytes')
    pin(plan['runtime'], plan['runtime_sha256'])
    require(plan['asset_files'] == reference['asset_files'], 'Keep all reference assets/paths/pins unchanged')
    for row in plan['asset_files']:
        asset = Path(row['path']).resolve()
        require(SHARED in asset.parents, 'Existing local project asset only')
        pin(asset, row['sha256'])
    return plan


def process_identity(pid):
    root = Path('/proc') / str(int(pid))
    tail = (root / 'stat').read_text().rsplit(')', 1)[1].split()
    if tail[0] == 'Z':
        raise ValueError('Bound parent/server is a zombie')
    return dict(pid=int(pid), start_tick=int(tail[19]),
                argv=(root / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0'))


def verify_group(plan, plan_sha, binding_path, binding_sha, inherited_fd):
    """Read-only exact ownership proof; never unlock/alter the inherited OFD."""
    import fcntl
    require(os.name == 'posix' and sys.version_info[:2] == (3, 9)
            and os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'Existing Native3.9/physicalGPU0 only')
    binding = read(pin(binding_path, binding_sha))
    require(binding.get('schema') == 'family_dinner_qwen27b_group_binding_v1'
            and binding.get('gpu_uuid') == UUID and binding.get('model') == MODEL
            and binding.get('revision') == REVISION, 'Exact shared inference group required')
    require(isinstance(binding.get('group_id'), str) and binding['group_id']
            and isinstance(binding.get('group_plan_sha256'), str)
            and len(binding['group_plan_sha256']) == 64, 'Bound ROOT group/plan required')
    require(binding.get('endpoint') == 'http://127.0.0.1:' + str(plan['port']), 'Bound loopback endpoint differs')
    parent = binding['parent_identity']
    server = binding['server_identity']
    require(os.getppid() == parent['pid'] and process_identity(parent['pid']) == parent,
            'Direct owned parent PID/start-tick/argv differs')
    require(process_identity(server['pid']) == server, 'Bound owned model-server identity differs')
    # Optional per-worker field is accepted only when it equals the exact plan.
    if 'episode_plan_sha256' in binding:
        require(binding['episode_plan_sha256'] == plan_sha, 'Group episode plan differs')
    canonical = SHARED / 'outputs/operator_records/pro6000_gpu0.lock'
    locked = binding['lock']
    require(Path(locked['path']).resolve() == canonical and type(inherited_fd) is int
            and inherited_fd == locked['fd'], 'Inherited group lock path/FD differs')
    actual, held = canonical.stat(), os.fstat(inherited_fd)
    require((actual.st_dev, actual.st_ino) == (held.st_dev, held.st_ino)
            == (locked['st_dev'], locked['st_ino']), 'Inherited lock dev/inode differs')
    # A distinct open description must be blocked. Do not call flock on the
    # inherited description (including LOCK_UN) or change its lifetime.
    probe = canonical.open('a+')
    try:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            blocked = True
        else:
            blocked = False
        require(blocked, 'Parent lifetime lock is not held')
    finally:
        probe.close()
    return dict(schema='family_livingroom_inherited_group_verification_v1',
        parent_identity=parent, server_identity=server, physical_gpu=0, gpu_uuid=UUID,
        group_id=binding['group_id'], group_plan_sha256=binding['group_plan_sha256'],
        plan_sha256=plan_sha, binding_sha256=binding_sha,
        inherited_fd_unchanged=True, separate_lock_probe_blocked=True)


def execute(plan, plan_sha, binding_path, binding_sha, inherited_fd):
    proof = verify_group(plan, plan_sha, binding_path, binding_sha, inherited_fd)
    root, out = Path(plan['repo']).resolve(), Path(plan['output']).resolve()
    sys.path.insert(0, str(root / 'src'))
    world = driver = client = None
    error = close_error = None
    def interrupted(signum, frame):
        raise InterruptedError('Owned family worker received signal ' + str(signum))
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        from household_state_bench.family_livingroom_qwen_evaluation import RecordedLivingroomQwen, native_driver_class
        from household_state_bench.native_family_livingroom import FamilyLivingroomWorld
        # HTTP model/source check precedes any new native environment.
        client = RecordedLivingroomQwen(plan['port'], model_root=plan['model_root'], timeout=180.0)
        world = FamilyLivingroomWorld.__new__(FamilyLivingroomWorld)
        world.__init__(root, plan['runtime'], out, plan['seed'])
        write_new(out / 'qwen_evaluation_plan_exact.json', plan)
        write_new(out / 'inherited_group_verification.json', proof)
        snapshot = out / 'evaluation_source_snapshot'
        snapshot.mkdir()
        for rel in sorted(REQUIRED_NEW):
            target = snapshot / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / rel, target)
        driver = native_driver_class()(world, plan['private_policy'], plan['max_seconds'], client,
            max_decisions=plan['max_decisions'], passive_tail=plan['passive_tail'])
        driver.run()
    except BaseException as failure:
        error = repr(failure)
        if out.is_dir():
            write_new(out / 'worker_failure.json', dict(
                classification='UNSCORED_RUNTIME_OR_INFRASTRUCTURE_INTERRUPTION',
                error=error, retry=False, no_inflight_finish_sent=True,
                model_or_native_restarted=False, training=False))
        raise
    finally:
        if driver is not None:
            try:
                driver.close()
            except BaseException as failure:
                close_error = repr(failure)
        environment_closed = False
        if world is not None and hasattr(world, 'env'):
            try:
                world.close()
                environment_closed = True
            except BaseException as failure:
                close_error = (close_error or '') + repr(failure)
        if out.is_dir():
            write_new(out / 'qwen_owned_cleanup.json', dict(pid=os.getpid(),
                owned_environment_close_returned=environment_closed,
                adapter_initialization_audit=dict(getattr(world, 'init_audit', {})) if world is not None else {},
                error=error, cleanup_error=close_error, other_process_signals=0,
                parent_retains_group_lock=True, model_server_close_responsibility='ROOT parent',
                worker_process_exit_requires_parent_observation=True))
            evaluation = read(out / 'evaluation_result.json') if (out / 'evaluation_result.json').is_file() else {}
            final_error = error or close_error or getattr(driver, 'error', None)
            write_new(out / 'end_result.json', dict(
                schema='family_livingroom_qwen_end_result_v1',
                classification=('UNSCORED_RUNTIME_INTERRUPTION' if final_error
                    else evaluation.get('classification', 'UNSCORED_MISSING_EVALUATION_RESULT')),
                model_calls=(client.completed_generation_http_responses if client is not None else 0),
                model_requests_attempted=(driver.model_requests if driver is not None else 0),
                owned_environment_closed=environment_closed,
                inflight_http=(client.http_inflight if client is not None else None),
                http_error=(client.http_error if client is not None else None),
                error=final_error,
                current_terminal=evaluation.get('success') is True and not final_error,
                passive_tail_started_tick=evaluation.get('passive_tail_started_tick'),
                completion_after_model_budget=evaluation.get('completion_after_model_budget', False),
                worker_pid=os.getpid(), worker_exit_requires_parent_observation=True,
                native_ready=False, training=False, optimizer_steps=0))
        if close_error is not None:
            raise RuntimeError('Owned native/driver cleanup failed: ' + close_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha', required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--group-binding')
    parser.add_argument('--group-binding-sha')
    parser.add_argument('--parent-lock-fd', type=int)
    args = parser.parse_args()
    plan = validate_plan(args.plan, args.plan_sha)
    if not args.execute:
        print(json.dumps(dict(status='CPU_PLAN_VERIFIED_NO_EXECUTION', seed=plan['seed'],
            model_calls=0, native_environment_calls=0)))
        return
    if args.group_binding is None or args.group_binding_sha is None or args.parent_lock_fd is None:
        parser.error('Execution requires the exact ROOT inherited group binding and lock FD')
    execute(plan, args.plan_sha, args.group_binding, args.group_binding_sha, args.parent_lock_fd)


if __name__ == '__main__':
    main()
