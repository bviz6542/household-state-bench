"""One manual corrected Dinner-only Qwen27B group; preserve prior closed attempts."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

BASE = '/home/users/junwoojung/household-state-bench'
MODEL = 'Qwen/Qwen3.8-27B'
REVISION = '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
GPU = 'GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
MODEL_PYTHON = BASE + '/external/runtime_envs/qwen27b_pro6000_v1/bin/python'
MODEL_ROOT = BASE + '/models/Qwen3.8-27B/' + REVISION
NATIVE_PYTHON = '/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python'
NATIVE_LIB = '/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/lib'
EGL = '/usr/share/glvnd/egl_vendor.d/10_nvidia.json'
LOCK = BASE + '/outputs/operator_records/pro6000_gpu0.lock'
OWNER = BASE + '/outputs/operator_records/gpu0_current_owner.json'
NORMAL_CLOSED = {
    'SUCCESS', 'COMPLETED_SUCCESS', 'CURRENT_TERMINAL_VERIFIED', 'TASK_COMPLETE', 'TASK_INCOMPLETE',
    'CURRENT_TERMINAL_REACHED', 'BOUNDED_TASK_INCOMPLETE',
    'MODEL_BUDGET_INCOMPLETE', 'MODEL_CHOICE_BUDGET', 'DECISION_LIMIT',
    'NATIVE_DEADLINE_INCOMPLETE', 'NATIVE_DEADLINE_REACHED', 'DEADLINE',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value, *, fresh=False):
    path = Path(path)
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if fresh:
        with path.open('x', encoding='utf-8') as stream:
            stream.write(data)
    else:
        temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
        temporary.write_text(data, encoding='utf-8')
        os.replace(temporary, path)


def under(path, root):
    p, r = PurePosixPath(path), PurePosixPath(root)
    return p.is_absolute() and '..' not in p.parts and p != r and r in p.parents


def validate_shape(plan):
    require(plan['schema'] == 'dinner_latest_qwen27b_group_plan_v2', 'Wrong group schema')
    require(isinstance(plan['group_id'], str) and plan['group_id'], 'Missing group identity')
    require(plan['training'] is False, 'Inference only')
    require(under(plan['records'], BASE + '/outputs/operator_records'), 'Fresh operator records scope')
    gpu, model, native = plan['gpu'], plan['model'], plan['native']
    require(gpu == dict(physical_gpu=0, uuid=GPU, lock_path=LOCK, owner_path=OWNER), 'Fixed GPU0 lease contract')
    require(model['id'] == MODEL and model['revision'] == REVISION, 'Pinned original27B only')
    require(model['root'] == MODEL_ROOT and model['python'] == MODEL_PYTHON, 'Existing dedicated model resources')
    require(type(model['port']) is int and 1024 <= model['port'] <= 65535, 'Loopback port required')
    require(model['server_script'] == model['server_repo'] + '/scripts/serve_family_qwen.py', 'Unchanged freeform server only')
    require(native == dict(python=NATIVE_PYTHON, lib=NATIVE_LIB, egl_vendor=EGL), 'Separate native3.9 contract')
    require([t['task_id'] for t in plan['tasks']] == ['dinner'], 'Exactly one NEW Dinner case; never replay Family')
    require(len({t['seed'] for t in plan['tasks']}) == 1, 'One fresh Dinner seed')
    require(len({t['output'] for t in plan['tasks']}) == 1, 'One fresh Dinner output required')
    require(isinstance(plan['pinned_files'], dict) and plan['pinned_files'], 'Frozen source/asset-reference closure required')
    for path, digest in plan['pinned_files'].items():
        require(PurePosixPath(path).is_absolute() and '..' not in PurePosixPath(path).parts,
            'Absolute canonical execution-input paths required')
        require(isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest),
            'Exact input SHA256 required')
    for task in plan['tasks']:
        require(type(task['seed']) is int and task['seed'] >= 0, 'Declared integer seed required')
        require(under(task['repo'], BASE + '/task_worktrees'), 'Dedicated task source root required')
        require(under(task['worker'], task['repo'] + '/scripts'), 'Task-owned worker required')
        require(under(task['output'], task['repo'] + '/outputs'), 'Task-owned fresh output required')
        require(under(task['result_path'], task['output']), 'Raw result must remain in task output')
        require(task['seed_reservation_path'] == BASE + '/outputs/operator_records/three_task_seed_reservations/' + str(task['seed']) + '.json', 'Global seed receipt path required')
        require(plan['pinned_files'].get(task['plan_path']) == task['plan_sha256'], 'Child plan bytes must be frozen')
        require(task['worker'] in plan['pinned_files'], 'Child worker source must be frozen')
    require(plan['helpers']['path'] in plan['pinned_files'], 'Reviewed owned-process helpers required')
    require(model['server_script'] in plan['pinned_files'], 'Server source must be frozen')
    require(model['download_receipt'] in plan['pinned_files'] and model['runtime_receipt'] in plan['pinned_files'],
        'Existing small resource receipts must be frozen')
    require(plan.get('seed_inventory_receipts') and all(p in plan['pinned_files'] for p in plan['seed_inventory_receipts']),
        'ROOT scoped seed-inventory evidence must be frozen; no universe claim')


def verify_prior_closed(plan):
    prior = plan['prior_closed_group']
    for key in ('group_path', 'dinner_end_path', 'binding_path'):
        require(prior[key] in plan['pinned_files'], 'Prior exact closed evidence must be pinned')
    group = read(prior['group_path'])
    require(group['status'] == 'GROUP_STOPPED' and group['cleanup_errors'] == []
        and group['server_pid_absent'] is True and group['native_pid_absent'] is True,
        'Prior whole group must be actually closed, never interrupt or adopt it')
    require([r['task'] for r in group['cases']] == ['family', 'dinner'], 'Prior two attempts must remain accounted')
    row = group['cases'][1]; end = read(prior['dinner_end_path'])
    require(row['raw_result_path'] == prior['dinner_end_path']
        and row['raw_result_sha256'] == sha(prior['dinner_end_path']), 'Prior Dinner raw link differs')
    require(row['classification'] == end['classification'] == 'UNSCORED_RUNTIME_INTERRUPTION'
        and row['model_calls'] == end['model_calls'] == 0 and end['dispatched_choices'] == 0,
        'This new corrected attempt follows only the preserved pre-query input-boundary error')
    require(end['owned_environment_closed'] is True and end['inflight_http'] is False
        and end['http_error'] is False and end['error'] == "ValueError('Three finite native coordinates required')",
        'Different prior failure requires a separate protocol')
    require(prior['binding_path'] == str(Path(prior['group_path']).parent/'group_binding.json'), 'Prior binding namespace differs')
    old = read(prior['binding_path'])
    identities = [old['parent_identity'], old['server_identity']] + [r['native_identity'] for r in group['cases']]
    for identity in identities:
        require(not Path('/proc', str(identity['pid'])).exists(), 'Prior original PID remains; do not signal or adopt')


def verify_inputs(plan):
    validate_shape(plan)
    require(sha(__file__) == plan['operator_sha256'], 'Parent source changed')
    for path, digest in plan['pinned_files'].items():
        require(not under(path, MODEL_ROOT), 'Do not rehash the verified model payload')
        require(sha(path) == digest, 'Frozen execution input changed: ' + path)
    verify_prior_closed(plan)
    require(sha(plan['helpers']['path']) == plan['helpers']['sha256'], 'Owned-process helpers changed')
    for task in plan['tasks']:
        child = read(task['plan_path'])
        require(child['seed'] == task['seed'] and child['output'] == task['output'], 'Child seed/output binding mismatch')
        require(not Path(task['output']).exists(), 'Preserve previous task output')
        require(not Path(task['seed_reservation_path']).exists(), 'Do not reuse a reserved seed')
    receipt = read(plan['model']['download_receipt'])
    runtime = read(plan['model']['runtime_receipt'])
    require(receipt['status'] == 'DOWNLOAD_VERIFIED' and receipt['revision'] == REVISION and receipt['target'] == MODEL_ROOT, 'Existing model verification receipt required')
    require(runtime['status'] == 'ISOLATED_RUNTIME_CPU_IMPORT_PASS' and runtime['python'] == MODEL_PYTHON, 'Existing dedicated runtime verification required')
    require(len(receipt['files']) == 32, 'Expected verified32-file inventory')
    for row in receipt['files']:
        path = PurePosixPath(row['path'])
        require(not path.is_absolute() and '..' not in path.parts, 'Model inventory path escapes root')
        file = Path(MODEL_ROOT) / row['path']
        require(file.is_file() and file.stat().st_size == row['bytes'], 'Model file presence/size changed')


def lease_record(fd, path):
    require(type(fd) is int and fd >= 3, 'Inherited lease FD required')
    actual, named = os.fstat(fd), os.stat(path)
    require((actual.st_dev, actual.st_ino) == (named.st_dev, named.st_ino), 'Lease FD/path differs')
    return dict(path=str(path), fd=fd, st_dev=actual.st_dev, st_ino=actual.st_ino)


def validate_identity(identity):
    require(isinstance(identity, dict), 'Exact owned process identity required')
    require(set(identity) == {'pid', 'start_tick', 'argv'}, 'PID/start-tick/argv identity required')
    require(type(identity['pid']) is int and identity['pid'] > 0 and type(identity['start_tick']) is int and identity['start_tick'] >= 0, 'Invalid process identity')
    require(isinstance(identity['argv'], list) and identity['argv'] and all(isinstance(v, str) and v for v in identity['argv']), 'Exact executed argv required')


def make_binding(plan, digest, parent, server, lease):
    validate_identity(parent); validate_identity(server)
    require(parent['pid'] != server['pid'], 'Distinct parent/server processes required')
    require(isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), 'Exact group-plan digest required')
    require(lease['path'] == LOCK and type(lease['fd']) is int and lease['fd'] >= 3, 'Fixed shared lease required')
    return dict(schema='family_dinner_qwen27b_group_binding_v1', group_id=plan['group_id'],
        group_plan_sha256=digest, endpoint='http://127.0.0.1:' + str(plan['model']['port']),
        parent_identity=parent, server_identity=server, gpu_uuid=GPU, model=MODEL,
        revision=REVISION, lock=lease)


def child_command(plan, task, binding_path, binding_sha, fd):
    return [plan['native']['python'], '-B', task['worker'], '--plan', task['plan_path'],
        '--plan-sha', task['plan_sha256'], '--execute', '--group-binding', str(binding_path),
        '--group-binding-sha', binding_sha, '--parent-lock-fd', str(fd)]


def model_environment():
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONOPTIMIZE', 'LD_LIBRARY_PATH'):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES='0', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    return env


def health_check(plan, identity):
    with urlopen('http://127.0.0.1:%d/health' % plan['model']['port'], timeout=3) as response:
        health = json.load(response)
    require(health['status'] == 'MODEL_READY' and health['pid'] == identity['pid'], 'Health must belong to owned server')
    require(health['gpu_uuid'] == GPU and health['physical_gpu'] == 0 and health['model'] == MODEL and health['revision'] == REVISION, 'Owned pinned GPU0 model required')
    require(health['model_root'] == MODEL_ROOT and health['training'] is False and health['optimizer_steps'] == 0 and health['trainable_parameters'] == 0, 'Unmodified inference-only model required')
    require(type(health['counts']['requests']) is int and type(health['counts']['errors']) is int, 'Auditable server counters required')
    return health


def may_continue(result, *, child_absent, requests_before, health):
    if not (child_absent and result.get('owned_environment_closed') is True
            and result.get('inflight_http') is False and result.get('http_error') is False):
        return False
    calls = result.get('model_calls')
    if type(calls) is not int or calls < 0 or health['counts']['errors'] != 0:
        return False
    if health['counts']['requests'] - requests_before != calls:
        return False  # Unknown/late/in-flight HTTP boundary: never launch next task.
    kind = result.get('classification')
    if kind == 'UNSCORED_RUNTIME_INTERRUPTION':
        error = result.get('error')
        return calls > 0 and isinstance(error, str) and bool(error.strip())
    return kind in NORMAL_CLOSED and result.get('error') is None


def gpu_gate(minimum):
    raw = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=uuid,memory.free',
        '--format=csv,noheader,nounits'], text=True)
    uuid, free = [v.strip() for v in raw.strip().split(',')]
    require(uuid == GPU and int(free) >= minimum, 'Pinned GPU0 admission failed')
    return dict(uuid=uuid, free_mib=int(free), minimum_mib=minimum, observed_unix=time.time())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True); parser.add_argument('--plan-sha', required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    require(args.execute and sys.platform.startswith('linux') and __debug__, 'Explicit Linux manual execution only')
    require(sha(args.plan) == args.plan_sha, 'Group-plan bytes changed')
    plan = read(args.plan); verify_inputs(plan)
    records = Path(plan['records']); records.mkdir(parents=True, exist_ok=False)
    write(records/'launch.json', dict(manual_once=True, automatic_retry=False,
        group_plan_sha256=args.plan_sha, parent_pid=os.getpid(), argv=sys.argv,
        created_unix=time.time(), model_calls_at_launch=0), fresh=True)
    spec = importlib.util.spec_from_file_location('owned_helpers', plan['helpers']['path'])
    owned = importlib.util.module_from_spec(spec); spec.loader.exec_module(owned)
    import fcntl
    lock = Path(LOCK).open('a+')
    server = native = None; server_id = native_id = None; acquired = False
    rows = []; attempted = []; error = None; cleanup_errors = []; binding = None
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        acquired = True
        lease = lease_record(lock.fileno(), LOCK)
        previous = read(OWNER) if Path(OWNER).exists() else {}
        for key in ('pid', 'parent_pid', 'server_pid', 'native_pid', 'parent', 'server', 'native'):
            value = previous.get(key); value = value.get('pid') if isinstance(value, dict) else value
            if type(value) is int and value != os.getpid():
                require(not Path('/proc', str(value)).exists(), 'Previous recorded owner PID remains; never adopt or signal')
        parent = owned.process(os.getpid()); validate_identity(parent)
        admission = gpu_gate(60000)
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', plan['model']['port']))
        write(records/'model_admission.json', admission, fresh=True)
        command = [MODEL_PYTHON, '-B', plan['model']['server_script'], '--repo', plan['model']['server_repo'],
            '--model-root', MODEL_ROOT, '--port', str(plan['model']['port']),
            '--startup-record', str(records/'server_startup.json')]
        with (records/'server.log').open('xb') as log:
            server = subprocess.Popen(command, cwd=plan['model']['server_repo'], env=model_environment(),
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                pass_fds=(lock.fileno(),), start_new_session=True)
        server_id = owned.wait_child_identity(server, command)
        write(records/'server_launch.json', server_id, fresh=True)
        write(OWNER, dict(status='DINNER_V2_MODEL_LOADING', pid=os.getpid(), parent=parent,
            server=server_id, native=None, physical_gpu=0, gpu_uuid=GPU, gpu_lock_held=True))
        deadline = time.monotonic() + 600
        while True:
            require(server.poll() is None, 'Owned model exited during load')
            require(time.monotonic() < deadline, 'Owned model startup timed out; no reload')
            try:
                health = health_check(plan, server_id)
                break
            except OSError:
                time.sleep(.5)
        require(health['counts'] == dict(requests=0, errors=0), 'New owned server must have zero requests/errors')
        write(records/'server_health_ready.json', health, fresh=True)
        binding = make_binding(plan, args.plan_sha, parent, server_id, lease)
        binding_path = records/'group_binding.json'; write(binding_path, binding, fresh=True)
        binding_sha = sha(binding_path)
        for task in plan['tasks']:
            # Recheck immutable sources, but never mutate the frozen child plan.
            for path, digest in plan['pinned_files'].items():
                require(sha(path) == digest, 'Frozen source/input changed before task: ' + path)
            require(server.poll() is None and owned.process(server.pid) == server_id, 'Original owned server identity changed')
            before = health_check(plan, server_id)
            require(before['counts']['errors'] == 0, 'Previous model error forbids another task')
            admission = gpu_gate(4096)
            require(not Path(task['output']).exists(), 'Preserve previous task output')
            require(not Path(task['seed_reservation_path']).exists(), 'Never replay a reserved seed')
            command = child_command(plan, task, binding_path, binding_sha, lock.fileno())
            env = model_environment(); env.update(LD_LIBRARY_PATH=NATIVE_LIB, __EGL_VENDOR_LIBRARY_FILENAMES=EGL)
            write(OWNER, dict(status='DINNER_V2_NATIVE_' + task['task_id'], pid=os.getpid(),
                parent=parent, server=server_id, native=None, physical_gpu=0, gpu_uuid=GPU,
                gpu_lock_held=True, task=task['task_id']))
            with (records/(task['task_id'] + '_native.log')).open('xb') as log:
                native = subprocess.Popen(command, cwd=task['repo'], env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),), start_new_session=True)
            attempted.append(task['task_id'])
            write(records/(task['task_id'] + '_popen.json'), dict(pid=native.pid, argv=command,
                task=task['task_id'], seed=task['seed'], created_unix=time.time()), fresh=True)
            # Reservation is published only after an actual one-shot Popen.
            reservation = Path(task['seed_reservation_path']); reservation.parent.mkdir(parents=True, exist_ok=True)
            write(reservation, dict(seed=task['seed'], group_id=plan['group_id'], task=task['task_id'],
                parent_pid=os.getpid(), native_pid=native.pid, group_plan_sha256=args.plan_sha), fresh=True)
            native_id = owned.wait_child_identity(native, command)
            write(records/(task['task_id'] + '_native_launch.json'), dict(identity=native_id,
                admission=admission, plan_path=task['plan_path'], plan_sha256=task['plan_sha256']), fresh=True)
            write(OWNER, dict(status='DINNER_V2_NATIVE_' + task['task_id'], pid=os.getpid(),
                parent=parent, server=server_id, native=native_id, physical_gpu=0, gpu_uuid=GPU,
                gpu_lock_held=True, task=task['task_id']))
            # No arbitrary native watchdog or automatic kill/retry of a healthy worker.
            code = native.wait()
            result = read(task['result_path']) if Path(task['result_path']).exists() else {}
            absent = owned.process(native.pid) is None
            health = health_check(plan, server_id)
            safe = may_continue(result, child_absent=absent,
                requests_before=before['counts']['requests'], health=health)
            row = dict(task=task['task_id'], seed=task['seed'], returncode=code, native_identity=native_id,
                native_pid_absent=absent, raw_result_path=task['result_path'], raw_result_sha256=
                sha(task['result_path']) if result else None, classification=result.get('classification'),
                model_calls=result.get('model_calls'), healthy_http_boundary=safe)
            rows.append(row); write(records/(task['task_id'] + '_closed.json'), row, fresh=True)
            native = native_id = None
            write(records/'progress.json', dict(closed_cases=rows, current_task=None, server=server_id))
            if not safe:
                raise RuntimeError('Preserve task outcome; unverified HTTP/closure/outcome boundary forbids next task')
    except BaseException as exc:
        error = repr(exc)
    finally:
        if native is not None:
            # Even on a parent failure, retain the lease until this owned child exits.
            try:
                native.wait()
            except BaseException as exc:
                cleanup_errors.append(dict(role='native', identity=native_id, error=repr(exc)))
        if server is not None:
            try:
                require(native is None or native.poll() is not None, 'Native still live; do not stop its server')
                owned.stop_owned(server, server_id)  # Only this created, exactly matching owned server.
            except BaseException as exc:
                cleanup_errors.append(dict(role='server', identity=server_id, error=repr(exc)))
        summary = dict(status='DECLARED_CASES_ACCOUNTED' if not error and len(rows) == 1 else 'GROUP_STOPPED',
            error=error, cases=rows, attempted=attempted,
            not_attempted=[t['task_id'] for t in plan['tasks'] if t['task_id'] not in attempted],
            attempted_without_closed_summary=[t for t in attempted if t not in {r['task'] for r in rows}],
            cleanup_errors=cleanup_errors, server_identity=server_id,
            server_pid_absent=server is None or server.poll() is not None,
            native_pid_absent=native is None or native.poll() is not None,
            training=False, optimizer_steps=0, closed_unix=time.time())
        write(records/'group_result.json', summary, fresh=True)
        if acquired:
            write(OWNER, dict(status='RELEASED_DINNER_V2' if not cleanup_errors else 'CLEANUP_INCOMPLETE',
                pid=None if not cleanup_errors else os.getpid(), server=None if not cleanup_errors else server_id,
                native=None if not cleanup_errors else native_id, last_parent_pid=os.getpid(),
                physical_gpu=0, gpu_uuid=GPU, gpu_lock_held=bool(cleanup_errors), records=str(records)))
        lock.close()  # Never LOCK_UN: owned children inherit the same OFD.
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if summary['status'] == 'DECLARED_CASES_ACCOUNTED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
