"""One fixed-seed executor repair prefix, then one conditional fresh Qwen27B pilot.

No task generation, downloads, training, retries or adoption of other processes.
The parent, owned model server and native children share one kernel-lock OFD.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

R = Path('/home/users/junwoojung/household-state-bench')
NATIVE = '/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python'
MODEL_PYTHON = '/home/users/junwoojung/hri-proactive-poc-20261126/.venv/bin/python'
LIB = '/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/lib'
UUID = 'GPU-87736b57-143b-db07-62c0-3ab60b4165d8'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, v, fresh=False):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x' if fresh else 'w', encoding='utf-8') as f:
        json.dump(v, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def exact_files(rows):
    for path, value in rows.items():
        assert sha(path) == value, ('Pinned execution input changed', path)


def native_environment():
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONOPTIMIZE'):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES='0', LD_LIBRARY_PATH=LIB, PYTHONNOUSERSITE='1',
               PYTHONDONTWRITEBYTECODE='1', __EGL_VENDOR_LIBRARY_FILENAMES=
               '/usr/share/glvnd/egl_vendor.d/10_nvidia.json')
    return env


def repair_group_gate(m):
    assert m.get('repair_group_v1') is True and m.get('training') is False
    assert m.get('task_count') == 1 and m.get('case_count') == 2 and len(m['cases']) == 2
    assert [c['mode'] for c in m['cases']] == ['reference','qwen']
    assert all(c['task']=='hygiene' for c in m['cases'])
    assert len({c['seed'] for c in m['cases']}) == 2 and m['require_root_reference_visual_QA'] is False
    old=read(m['reference_plan']['path'])
    assert sha(m['reference_plan']['path']) == m['reference_plan']['sha256']
    proposal=read(m['seed_candidate_proposal']['path'])
    assert sha(m['seed_candidate_proposal']['path']) == m['seed_candidate_proposal']['sha256']
    prefix,model=[read(c['plan_template']) for c in m['cases']]
    changed={'src/household_state_bench/'+name:value for name,value in proposal['candidate_sha256'].items()}
    assert set(changed)=={'src/household_state_bench/hygiene_robot_ik.py','src/household_state_bench/hygiene_task_driver.py','src/household_state_bench/hygiene_task_world.py'}
    for p in (prefix,model):
        assert p['motor_profile']=='hygiene_oral_source_seed_candidate_v23'
        assert p['robot_oral_source_seed_v1']==proposal['robot_oral_source_seed_v1']
        for key in ('profile','clock_profile','human_reach_profile','camera_profile','private_policy','control_budget','observation_condition'):
            assert p[key]==old[key],('Task factor changed',key)
        assert p['source_sha256'].items()>=changed.items()
        for name,digest in old['source_sha256'].items():
            if name not in changed:assert p['source_sha256'][name]==digest,('Unrelated runtime changed',name)
    assert prefix['source_sha256']==model['source_sha256']
    assert set(prefix['source_sha256'])==set(old['source_sha256'])|{'scripts/run_hygiene_toothpaste_probe_v1.py','src/household_state_bench/hygiene_toothpaste_prefix_v1.py'}
    assert prefix['execution_scope']=='ONE_LITERAL_TOOTHPASTE_RELEASE_PREFIX'
    assert model['mode']=='qwen' and model['model_choice_budget']==64
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    assert args.execute and __debug__ and sys.platform.startswith('linux')
    assert sha(args.manifest) == args.manifest_sha256
    m = read(args.manifest)
    assert m['status'] == 'FROZEN_PROSPECTIVE' and m['physical_gpu'] == 0 and m['gpu_uuid'] == UUID
    assert m['parent_source_sha256'] == sha(__file__)
    repair_group_gate(m)
    tasks = ['hygiene']
    count = 1
    exact_files(m['pinned_files'])
    out = Path(m['output']).resolve()
    assert out.is_relative_to(R/'outputs') and not out.exists()
    out.mkdir()
    write(out/'manifest.json', m, fresh=True)
    import fcntl
    lock_path = R/'outputs/operator_records/pro6000_gpu0.lock'
    lock = lock_path.open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX)
    # Reuse only the existing reviewed process-identity/owned-cleanup helpers.
    sys.path.insert(0, str(Path(m['model_server_repo'])/'scripts'))
    import run_family_qwen_pilot as owned
    owner_path = R/'outputs/operator_records/gpu0_current_owner.json'
    previous = read(owner_path)
    for key in ('pid', 'parent_pid', 'server_pid', 'native_pid', 'parent', 'server', 'native'):
        value = previous.get(key)
        value = value.get('pid') if isinstance(value, dict) else value
        assert type(value) is not int or owned.process(value) is None, ('Previous owner still live', key)
    parent = owned.process(os.getpid())
    uuid, free = [x.strip() for x in subprocess.check_output(['nvidia-smi', '-i', '0',
        '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'], text=True).strip().split(',')]
    assert uuid == UUID and int(free) >= 4096
    server = native = None
    server_id = native_id = None
    health = {}
    rows = []
    error = None

    def owner(status):
        write(owner_path, dict(tag=m['tag'], status=status, pid=os.getpid(), parent=parent,
            server=server_id, native=native_id, physical_gpu=0, gpu_uuid=UUID,
            output=str(out), gpu_lock_held=True, updated_unix=time.time()))

    try:
        owner('OWNED_LITERAL_REPAIR_PREFIX_AND_CONDITIONAL_QWEN')
        for case in m['cases']:
            exact_files(m['pinned_files'])
            if case['mode']=='qwen':
                prefix=rows[0] if rows else {}
                proof=read(prefix['result_path']) if prefix.get('success') is True and prefix.get('returncode')==0 and prefix.get('pid_absent') else {}
                if not (proof.get('status')=='TOOTHPASTE_RELEASE_PREFIX_PASS' and proof.get('probe_success') is True
                        and proof.get('cleanup',{}).get('owned_environment_closed') is True and not proof.get('cleanup',{}).get('errors')):
                    rows.append(dict(task='hygiene',case_id=case['case_id'],mode='qwen',seed=case['seed'],
                        status='NOT_ATTEMPTED_PREFIX_NOT_VERIFIED',success=None,model_calls=0,seed_consumed=False))
                    write(out/'progress.json',dict(cases=rows,active=None))
                    continue
                write(out/'closed_prefix_gate.json',dict(result_sha256=sha(prefix['result_path']),
                    actual_native_pid_absent=True,owned_environment_closed=True,current_same_ID_release_verified=True),fresh=True)
            seed=case['seed']
            target=R/'outputs/operator_records/three_task_seed_reservations'/(str(seed)+'.json')
            write(target,dict(seed=seed,parent_pid=os.getpid(),contract_sha256=args.manifest_sha256,
                allowed_case_ids=[case['case_id']]),fresh=True)
            reservation=dict(path=str(target),sha256=sha(target))
            if case['mode'] == 'qwen' and m.get('require_root_reference_visual_QA'):
                proof_path = out/'reference_visual_QA.json'
                owner('WAITING_ROOT_REFERENCE_VISUAL_QA')
                deadline = time.monotonic()+600
                while not proof_path.exists():
                    assert time.monotonic()<deadline, 'Reference visual QA not provided within10min'
                    time.sleep(.5)
                proof=read(proof_path)
                reference=next(c for c in m['cases'] if c['task']==case['task'] and c['mode']=='reference')
                video=Path(reference['repo'])/'outputs'/reference['case_id']/'workspace_reference.mp4'
                assert proof['status']=='ROOT_REFERENCE_VISUAL_QA_PASS'
                assert proof['reference_case_id']==reference['case_id'] and proof['video_sha256']==sha(video)
                write(out/'reference_visual_QA_used.json',dict(proof=proof,proof_sha256=sha(proof_path)),fresh=True)
            if case['mode'] == 'qwen' and server is None:
                assert int(subprocess.check_output(['nvidia-smi', '-i', '0',
                    '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip()) >= 60000
                with socket.socket() as probe:
                    assert probe.connect_ex(('127.0.0.1', m['port'])) != 0, 'Never adopt another server'
                env = os.environ.copy()
                for key in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'LD_LIBRARY_PATH', 'PYTHONOPTIMIZE'):
                    env.pop(key, None)
                env.update(CUDA_VISIBLE_DEVICES='0', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
                           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
                command = [MODEL_PYTHON, str(Path(m['model_server_repo'])/'scripts/serve_family_qwen.py'),
                    '--repo', m['model_server_repo'], '--model-root', m['model_root'], '--port', str(m['port']),
                    '--startup-record', str(out/'server_startup.json')]
                with (out/'server.log').open('xb') as log:
                    server = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),), start_new_session=True)
                server_id = owned.wait_child_identity(server, command)
                owner('MODEL_LOADING')
                deadline = time.monotonic()+300
                while health.get('status') != 'MODEL_READY':
                    assert server.poll() is None and time.monotonic() < deadline
                    try:
                        with urlopen('http://127.0.0.1:%d/health' % m['port'], timeout=2) as response:
                            health = json.load(response)
                    except OSError:
                        time.sleep(.5)
                assert health['pid'] == server.pid and health['revision'] == m['model_revision']
                assert health['gpu_uuid'] == UUID and health['trainable_parameters'] == 0
                write(out/'server_health.json', health, fresh=True)
            operator = Path(case['operator_dir'])
            operator.mkdir(parents=True, exist_ok=False)
            plan = copy.deepcopy(read(case['plan_template']))
            assert plan['mode'] == case['mode'] and plan['case_id'] == case['case_id'] and plan['seed'] == case['seed']
            assert not Path(plan['output']).exists()
            plan['parent'] = dict(pid=os.getpid(), shared_gpu0_fd=lock.fileno(),
                shared_lock_path=str(lock_path), contract_sha256=args.manifest_sha256)
            plan['seed_reservation'] = reservation
            plan['model_endpoint'] = 'http://127.0.0.1:%d' % m['port']
            if 'contract' in plan:
                plan['contract'] = dict(path=str(Path(args.manifest).resolve()), sha256=args.manifest_sha256)
            plan_path = operator/'plan.json'
            write(plan_path, plan, fresh=True)
            plan_sha = sha(plan_path)
            if case.get('global_case_reservation'):
                target = Path(case['global_case_reservation']).resolve()
                assert target.is_relative_to(R/'outputs/operator_records')
                write(target, dict(seed=case['seed'], case_id=case['case_id'],
                    parent_pid=os.getpid(), plan_sha256=plan_sha), fresh=True)
            replacements = {'{plan}': str(plan_path), '{plan_sha256}': plan_sha,
                '{parent_control}': str(operator/'parent_control.json'), '{parent_fd}': str(lock.fileno())}
            command = [replacements.get(x, x) for x in case['command']]
            assert command[0] == NATIVE and command[-1] == '--execute'
            control = dict(schema='three_task_execution_parent_control_v1', status='RUNNING_CHILD',
                tag=m['tag'], case_id=case['case_id'], child_source_sha256=sha(command[1]), pid=os.getpid(),
                parent_pid=os.getpid(), shared_gpu0_fd=lock.fileno(), inherited_lock_fd=lock.fileno(),
                shared_lock_path=str(lock_path), shared_lock=str(lock_path), plan_sha256=plan_sha,
                plan_path=str(plan_path), contract_sha256=args.manifest_sha256,
                heartbeat_path=str(operator/'heartbeat.json'), max_planning_seconds=60,
                max_restore_seconds=10, actual_command=command)
            write(operator/'parent_control.json', control, fresh=True)
            started = time.monotonic()
            with (operator/'native.log').open('xb') as log:
                native = subprocess.Popen(command, cwd=case['repo'], env=native_environment(),
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=(lock.fileno(),), start_new_session=True)
            native_id = owned.wait_child_identity(native, command)
            owner('RUNNING_'+case['case_id'])
            write(out/'progress.json', dict(cases=rows, active=case['case_id'], native=native_id))
            while native.poll() is None:
                assert time.monotonic()-started < m.get('case_wall_limit_seconds', 1800)
                heartbeat = operator/'heartbeat.json'
                if heartbeat.exists():
                    try:
                        h = read(heartbeat)
                    except json.JSONDecodeError:
                        assert time.time()-heartbeat.stat().st_mtime < 1, 'Incomplete heartbeat persisted'
                        time.sleep(.05)
                        continue
                    if h.get('phase') in ('PLANNING', 'RESTORING'):
                        assert h.get('pid') == native.pid
                        limit = 70 if h['phase'] == 'PLANNING' else 10
                        assert time.time()-h['started_unix'] <= limit, 'Owned planning/restoration watchdog'
                time.sleep(.2)
            native.wait()
            result_path = Path(case.get('result_path', str(Path(plan['output'])/'result.json')))
            result = read(result_path) if result_path.exists() else {}
            detail_path = Path(case.get('detail_result_path', str(result_path)))
            detail = read(detail_path) if detail_path.exists() else {}
            success_key = case.get('success_key', 'success')
            row = dict(task=case['task'], mode=case['mode'], case_id=case['case_id'],
                seed=case['seed'], output=plan['output'], returncode=native.returncode,
                pid=native.pid, pid_absent=owned.process(native.pid) is None,
                status=result.get('status', detail.get('status',
                    'RESULT_RECEIPT_WRITTEN' if result_path.exists() else 'CHILD_EXITED_WITHOUT_RESULT')),
                success=result.get(success_key), success_criterion=success_key,
                result_path=str(result_path), independent_video_audit='PENDING',
                model_calls=result.get('model_calls', detail.get('model_calls')),
                wall_seconds=time.monotonic()-started)
            rows.append(row)
            write(operator/'parent_exit.json', row, fresh=True)
            native = native_id = None
            owner('FINISHED_'+case['case_id'])
            write(out/'progress.json', dict(cases=rows, active=None))
    except BaseException as failure:
        error = repr(failure)
    finally:
        cleanup = []
        retained = {}
        for role, child, identity in (('native', native, native_id), ('server', server, server_id)):
            try:
                owned.stop_owned(child, identity)
            except BaseException as failure:
                cleanup.append(dict(role=role, identity=identity, error=repr(failure)))
                retained[role] = identity
        if cleanup:
            error = (error+'; ' if error else '')+'Owned cleanup failed: '+repr(cleanup)
        write(out/'summary.json', dict(status='TRIALS_ACCOUNTED' if error is None and len(rows) == len(m['cases']) else 'ERROR',
            error=error, cases=rows, cleanup_errors=cleanup, training=False, optimizer_steps=0), fresh=True)
        write(owner_path, dict(tag=m['tag'], status='RELEASED' if not cleanup else 'CLEANUP_INCOMPLETE',
            pid=None if not cleanup else os.getpid(), parent=parent if cleanup else None,
            server=retained.get('server'), native=retained.get('native'), last_parent=parent, output=str(out),
            cleanup_errors=cleanup, physical_gpu=0))
        lock.close()  # No LOCK_UN on the shared OFD inherited by owned children.
    if error:
        raise RuntimeError(error)


if __name__ == '__main__':
    main()
