"""One manual Qwen27B task from a clean, explicitly pinned main checkout.

The parent owns the selected GPU flock through model/native closure (default0). No model downloads,
training, task retries, external server adoption, or arbitrary process signals.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePath, PurePosixPath
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

BASE = Path('/home/users/junwoojung/household-state-bench')
GPU = 'GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
MODEL = 'Qwen/Qwen3.8-27B'
REVISION = '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
MODEL_ROOT = BASE / 'models/Qwen3.8-27B' / REVISION
MODEL_PYTHON = BASE / 'external/runtime_envs/qwen27b_pro6000_v1/bin/python'
NATIVE_PYTHON = Path('/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python')
NATIVE_LIB = str(NATIVE_PYTHON.parent.parent / 'lib')
LOCK = BASE / 'outputs/operator_records/pro6000_gpu0.lock'
OWNER = BASE / 'outputs/operator_records/gpu0_current_owner.json'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value, fresh=False):
    path = Path(path)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if fresh:
        with path.open('x', encoding='utf-8') as stream:
            stream.write(text)
    else:
        tmp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
        tmp.write_text(text, encoding='utf-8')
        os.replace(tmp, path)


def within(path, parent):
    # Python3.10 otherwise converts a WindowsPath's native backslashes into
    # literal POSIX filename characters. Only typed internal Path arguments
    # use their explicit POSIX rendering; raw strings keep strict POSIX rules.
    path = PurePosixPath(path.as_posix() if isinstance(path, PurePath) else path)
    parent = PurePosixPath(parent.as_posix() if isinstance(parent, PurePath) else parent)
    return path.is_absolute() and '..' not in path.parts and path != parent and parent in path.parents


def main_checkout(repo, expected):
    repo = Path(repo)
    require(within(repo, BASE / 'task_worktrees'), 'Dedicated main source checkout required')
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()
    require(len(expected) == 40 and all(c in '0123456789abcdef' for c in expected), 'Exact main commit required')
    require(git('rev-parse', 'HEAD') == expected, 'Executed main commit changed')
    require(git('rev-parse', 'refs/heads/main') == expected, 'Local main does not identify execution commit')
    require(git('rev-parse', 'refs/remotes/origin/main') == expected, 'Published-main mirror differs')
    require(git('symbolic-ref', '--short', 'HEAD') == 'main', 'Run from main, not an unmerged branch')
    require(not git('status', '--porcelain=v1', '--untracked-files=no'), 'Tracked main sources are dirty')
    return dict(commit=expected, tree=git('rev-parse', 'HEAD^{tree}'), tracked_clean=True, branch='main')


def gpu_profile_module():
    path = Path(__file__).resolve().parents[1] / 'src/household_state_bench/pro6000_gpu_profile_v1.py'
    spec = importlib.util.spec_from_file_location('main_gpu_profile', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gpu_profile(name=None):
    return None if name is None else gpu_profile_module().selected_profile(name)


def validate_gpu_route(p, child):
    route = gpu_profile(p.get('gpu_profile'))
    require(child.get('gpu_profile') == p.get('gpu_profile'), 'Parent/child GPU profiles differ')
    if route is None:
        require(p.get('gpu_uuid', GPU) == GPU and child.get('gpu_uuid', GPU) == GPU,
                'A nondefault UUID requires its explicit GPU2 profile; no GPU0 fallback')
    if route is not None:
        require(p['task_id'] == 'exercise' and child['schema'] == 'exercise_session_native_v5',
                'Temporary GPU2 override is Exercise-only')
        require(p['gpu_uuid'] == route['gpu_uuid'] == child['gpu_uuid'], 'Pinned GPU2 UUID mismatch')
        require(child['shared_lock'] == route['lock'], 'GPU2 child must inherit the GPU2 lock')
        helper = str(Path(p['repo']) / 'src/household_state_bench/pro6000_gpu_profile_v1.py')
        require(helper in p['pinned_files'], 'GPU2 profile source is not pinned')
        proof = p['gpu2_mapping_proof']
        require(proof == child['gpu2_mapping_proof'] and proof['path'] in p['pinned_files'],
                'Parent/child GPU2 mapping proof differs or is not pinned')
        gpu_profile_module().verified_mapping_proof(proof['path'], proof['sha256'])
    return route


def model_environment(native=False, route=None, mapping_proof=None):
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONOPTIMIZE', 'LD_LIBRARY_PATH'):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES='0', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    for key in ('HSB_PRO6000_GPU_PROFILE', 'HSB_GPU2_MAPPING_PROOF', 'HSB_GPU2_MAPPING_SHA256'):
        env.pop(key, None)
    if route is not None:
        env.update(CUDA_VISIBLE_DEVICES=route['gpu_uuid'], HSB_PRO6000_GPU_PROFILE=route['name'])
    if native and route is not None:
        require(mapping_proof is not None, 'GPU2 Native requires its frozen driver mapping proof')
        env.update(HSB_GPU2_MAPPING_PROOF=mapping_proof['path'], HSB_GPU2_MAPPING_SHA256=mapping_proof['sha256'])
    if native:
        env.update(LD_LIBRARY_PATH=NATIVE_LIB,
                   __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/10_nvidia.json')
    return env


def gpu_gate(minimum, route=None):
    index, expected_uuid = (0, GPU) if route is None else (route['physical_gpu'], route['gpu_uuid'])
    raw = subprocess.check_output(['nvidia-smi', '-i', str(index), '--query-gpu=uuid,memory.free',
                                   '--format=csv,noheader,nounits'], text=True)
    uuid, free = [v.strip() for v in raw.strip().split(',')]
    require(uuid == expected_uuid and int(free) >= minimum, 'Fixed GPU0 admission failed' if route is None else 'Fixed GPU2 admission failed')
    return dict(uuid=uuid, free_mib=int(free), minimum_mib=minimum, unix=time.time())


def health_check(port, identity, route=None):
    with urlopen('http://127.0.0.1:%d/health' % port, timeout=3) as response:
        h = json.load(response)
    require(h['status'] == 'MODEL_READY' and h['pid'] == identity['pid'], 'Health is not our owned model')
    index, expected_uuid = (0, GPU) if route is None else (route['physical_gpu'], route['gpu_uuid'])
    require(h['gpu_uuid'] == expected_uuid and h['physical_gpu'] == index and h['model'] == MODEL
            and h['revision'] == REVISION and h['model_root'] == str(MODEL_ROOT), 'Different model/device')
    if route is not None:
        require(h['gpu_profile'] == route['name'] and h['cuda_visible_devices'] == route['gpu_uuid']
                and h['actual_torch_gpu']['gpu_uuid'] == route['gpu_uuid']
                and h['actual_torch_gpu']['torch_logical_device'] == 0, 'GPU2 actual Torch UUID evidence differs')
    require(h['training'] is False and h['optimizer_steps'] == 0 and h['trainable_parameters'] == 0,
            'Original inference-only model required')
    return h


def validate_plan(p):
    require(p['schema'] == 'main_qwen27b_single_task_group_v1' and p['training'] is False, 'Wrong inference schema')
    require(type(p['with_model']) is bool, 'Declare model or native-only execution explicitly')
    repo = Path(p['repo'])
    require(p['task_id'] in ('workspace', 'exercise', 'hygiene', 'family', 'dinner'), 'Unknown declared task')
    require(type(p['seed']) is int and p['seed'] >= 0, 'Integer seed required')
    require(type(p['port']) is int and 1024 <= p['port'] <= 65535, 'Loopback port required')
    for name in ('records',):
        require(within(p[name], BASE / 'outputs/operator_records'), 'Fresh record namespace required')
    require(within(p['output'], repo / 'outputs'), 'Fresh task-owned output required')
    require(within(p['worker'], repo / 'scripts'), 'Main worker path required')
    require(p['worker'] in p['pinned_files'] and p['worker_plan'] in p['pinned_files'], 'Worker/plan not frozen')
    require(p['parent_sha256'] == sha(__file__), 'Parent source changed')
    for path, digest in p['pinned_files'].items():
        require(not within(path, MODEL_ROOT), 'Do not repeat model-payload hashing')
        require(sha(path) == digest, 'Pinned source/evidence changed: ' + path)
    child = read(p['worker_plan'])
    validate_gpu_route(p, child)
    for key in ('repo', 'output', 'seed', 'main_commit'):
        require(child[key] == p[key], 'Child/group mismatch: ' + key)
    endpoint = 'http://127.0.0.1:' + str(p['port']) if p['with_model'] else ''
    require(child['model_endpoint'] == endpoint, 'Child endpoint differs')
    if not p['with_model']:
        require(child['model_calls_planned'] == 0, 'Native-only prerequisite must not query a model')
    require(p['worker_plan_sha256'] == sha(p['worker_plan']), 'Child plan SHA differs')
    require(not Path(p['records']).exists() and not Path(p['output']).exists(), 'Preserve existing results')
    ledger = BASE / 'outputs/operator_records/three_task_seed_reservations' / (str(p['seed']) + '.json')
    require(not ledger.exists(), 'Seed already reserved')
    inventory = read(p['seed_inventory'])
    require(inventory['seed'] == p['seed'] and inventory['matches'] == []
            and inventory['read_errors'] == [], 'Scoped seed inventory has a collision/error')
    download, runtime = read(p['download_verification']), read(p['runtime_verification'])
    require(download['status'] == 'DOWNLOAD_VERIFIED' and download['revision'] == REVISION
            and download['target'] == str(MODEL_ROOT) and len(download['files']) == 32, 'Pinned verified model receipt required')
    require(runtime['status'] == 'ISOLATED_RUNTIME_CPU_IMPORT_PASS'
            and runtime['python'] == str(MODEL_PYTHON), 'Dedicated runtime receipt required')
    for row in download['files']:
        relative = Path(row['path'])
        require(not relative.is_absolute() and '..' not in relative.parts, 'Invalid resource inventory')
        f = MODEL_ROOT / relative
        require(f.is_file() and f.stat().st_size == row['bytes'], 'Verified resource missing/size changed')
    return main_checkout(repo, p['main_commit']), ledger


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan', required=True)
    ap.add_argument('--plan-sha256', required=True)
    ap.add_argument('--execute', action='store_true')
    a = ap.parse_args(argv)
    require(a.execute and sys.platform.startswith('linux') and __debug__, 'Manual Linux execution only')
    require(sha(a.plan) == a.plan_sha256, 'Group-plan bytes changed')
    p = read(a.plan)
    source, ledger = validate_plan(p)
    repo, records = Path(p['repo']), Path(p['records'])
    route = gpu_profile(p.get('gpu_profile'))
    gpu_index, gpu_uuid = (0, GPU) if route is None else (route['physical_gpu'], route['gpu_uuid'])
    lock_path, owner_path = (LOCK, OWNER) if route is None else (Path(route['lock']), Path(route['owner']))
    records.mkdir(parents=True, exist_ok=False)
    write(records / 'launch.json', dict(parent_pid=os.getpid(), plan_sha256=a.plan_sha256,
          source=source, manual_once=True, automatic_retry=False, unix=time.time()), fresh=True)
    spec = importlib.util.spec_from_file_location('main_owned_helpers', repo / 'scripts/run_family_qwen_pilot.py')
    owned = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(owned)
    import fcntl
    lock = lock_path.open('a+')
    server = native = server_id = native_id = None
    acquired = False
    error = None
    cleanup = []
    end = {}
    code = None
    final_health = None
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        acquired = True
        prior = read(owner_path) if owner_path.is_file() else {}
        for key in ('pid', 'parent_pid', 'server_pid', 'native_pid', 'parent', 'server', 'native'):
            identity = prior.get(key)
            pid = identity.get('pid') if isinstance(identity, dict) else identity
            require(type(pid) is not int or pid == os.getpid() or owned.process(pid) is None,
                    'Prior recorded owner remains live; never signal/adopt')
        parent = owned.process(os.getpid())
        if p['with_model']:
            write(records / 'model_admission.json', gpu_gate(60000, route), fresh=True)
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', p['port']))
            cmd = [str(MODEL_PYTHON), '-B', str(repo / 'scripts/serve_family_qwen.py'), '--repo', str(repo),
                   '--model-root', str(MODEL_ROOT), '--port', str(p['port']),
                   '--startup-record', str(records / 'server_startup.json')]
            if route is not None:
                cmd += ['--gpu-profile', route['name']]
            with (records / 'server.log').open('xb') as log:
                server = subprocess.Popen(cmd, cwd=repo, env=model_environment(route=route), stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),), start_new_session=True)
            server_id = owned.wait_child_identity(server, cmd)
            write(records / 'server_launch.json', server_id, fresh=True)
            write(owner_path, dict(status='MAIN_QWEN_MODEL_LOADING', parent=parent, server=server_id,
                             native=None, gpu_lock_held=True, physical_gpu=gpu_index, gpu_uuid=gpu_uuid, records=str(records)))
            deadline = time.monotonic() + 600
            while True:
                require(server.poll() is None and time.monotonic() < deadline, 'Owned model load failed/timed out; no reload')
                try:
                    h = health_check(p['port'], server_id, route)
                    break
                except OSError:
                    time.sleep(.5)
            require(h['counts'] == dict(requests=0, errors=0), 'Fresh owned server counters differ')
            write(records / 'server_ready.json', h, fresh=True)
        else:
            write(records / 'native_only.json', dict(model_constructor_calls=0, model_queries=0,
                  training=False, source=source), fresh=True)
        main_checkout(repo, p['main_commit'])
        write(records / 'native_admission.json', gpu_gate(4096, route), fresh=True)
        require(not ledger.exists() and not Path(p['output']).exists(), 'Preserve prior seed/output')
        cmd = [str(NATIVE_PYTHON), '-B', p['worker'], '--plan', p['worker_plan'],
               '--plan-sha256', p['worker_plan_sha256'], '--lock-fd', str(lock.fileno())]
        with (records / 'native.log').open('xb') as log:
            native = subprocess.Popen(cmd, cwd=repo, env=model_environment(native=True, route=route, mapping_proof=p.get('gpu2_mapping_proof')), stdin=subprocess.DEVNULL,
                                      stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),), start_new_session=True)
        ledger.parent.mkdir(parents=True, exist_ok=True)
        write(ledger, dict(seed=p['seed'], task=p['task_id'], main_commit=p['main_commit'],
                          group_plan_sha256=a.plan_sha256, parent_pid=os.getpid(), native_pid=native.pid), fresh=True)
        native_id = owned.wait_child_identity(native, cmd)
        write(records / 'native_launch.json', native_id, fresh=True)
        write(owner_path, dict(status='MAIN_QWEN_NATIVE_' + p['task_id'], parent=parent, server=server_id,
                         native=native_id, gpu_lock_held=True, physical_gpu=gpu_index, gpu_uuid=gpu_uuid, records=str(records)))
        code = native.wait()  # Do not kill/retry a healthy native worker.
        require(owned.process(native.pid) is None, 'Owned native remains live')
        end = read(p['worker_exit']) if Path(p['worker_exit']).is_file() else {}
        final_health = health_check(p['port'], server_id, route) if server is not None else None
        require(end.get('owned_environment_closed') is True, 'Native closure evidence missing')
        require(final_health is None or final_health['counts']['errors'] == 0, 'Owned model HTTP error; preserve interruption')
        write(records / 'native_closed.json', dict(returncode=code, exit=end, health=final_health,
                                                  native_pid_absent=True), fresh=True)
    except BaseException as exc:
        error = repr(exc)
    finally:
        if native is not None and native.poll() is None:
            try:
                native.wait()  # Keep the lease until the created child actually closes.
            except BaseException as exc:
                cleanup.append(dict(role='native_wait', error=repr(exc)))
        if server is not None:
            try:
                require(native is None or native.poll() is not None, 'Native alive; retain its server')
                owned.stop_owned(server, server_id)
            except BaseException as exc:
                cleanup.append(dict(role='server', error=repr(exc)))
        summary = dict(status='OWNED_TASK_CLOSED' if not error and code == 0 else 'OWNED_TASK_INTERRUPTED',
                       error=error, native_returncode=code, native_exit=end, server_health=final_health,
                       parent_pid=os.getpid(), server_identity=server_id, native_identity=native_id,
                       server_pid_absent=server is None or server.poll() is not None,
                       native_pid_absent=native is None or native.poll() is not None, cleanup_errors=cleanup,
                       task=p['task_id'], seed=p['seed'], source=source, training=False, optimizer_steps=0,
                       task_success_not_inferred_from_process_exit=True, closed_unix=time.time())
        if route is not None:
            summary.update(physical_gpu=gpu_index, gpu_uuid=gpu_uuid, gpu_profile=route['name'],
                           gpu2_mapping_proof=p['gpu2_mapping_proof'], torch_logical_device=0)
        write(records / 'group_result.json', summary, fresh=True)
        if acquired:
            write(owner_path, dict(status='RELEASED_MAIN_QWEN' if not cleanup else 'CLEANUP_INCOMPLETE',
                             pid=None if not cleanup else os.getpid(), last_parent_pid=os.getpid(),
                             records=str(records), gpu_lock_held=bool(cleanup), physical_gpu=gpu_index, gpu_uuid=gpu_uuid))
        lock.close()  # No LOCK_UN; owned children inherit the same open-file description.
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if summary['status'] == 'OWNED_TASK_CLOSED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
