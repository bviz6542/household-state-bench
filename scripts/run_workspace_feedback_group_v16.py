"""One workspace single-factor feedback diagnostic; preserved R15 baseline is not rerun.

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


def model_only_schema(m):
    assert m.get('single_model_only')is True and m.get('task_count')==1 and m.get('case_count')==1
    assert len(m['cases'])==1 and m['cases'][0]['task']=='workspace'and m['cases'][0]['mode']=='qwen'
    assert m.get('require_root_reference_visual_QA')is False
    for key in ('reference_reuse_proof','reference_visual_QA','carry_path_result','carry_path_plan','baseline_execution_plan','baseline_result','baseline_worker_exit','baseline_first_request','condition_plan'):
        assert set(m[key])=={'path','sha256'} and m['pinned_files'][m[key]['path']]==m[key]['sha256']


def model_only_gate(m):
    model_only_schema(m)
    def pinned(key):
        row=m[key];assert sha(row['path'])==row['sha256'];return read(row['path'])
    ref=pinned('reference_reuse_proof');qa=pinned('reference_visual_QA');result=pinned('carry_path_result');p=pinned('carry_path_plan')
    assert ref['status']=='CLOSED_REFERENCE_REUSED_UNAFFECTED_TRANSPORT_BRANCH'and ref['reference_success']and ref['reference_human_transport_reaches']==0
    assert qa['status']=='ROOT_REFERENCE_VISUAL_QA_PASS'and qa['video_sha256']==ref['reference_video_sha256']
    assert result['status']=='SINGLE_CARRY_GAIT_PATH_PASS'and result['new_fit_passed']and result['owned_environment_closed']and not result.get('error')
    assert result['native_steps']==result['model_calls']==0 
    assert max(result['restored_start_errors'].values())<=1e-5 and result['restored_F_error']<=1e-5 and result['restored_q_error']<=1e-5
    limits=dict(root_translation=.12,root_rotation=.15,joint_rotation=.20,EE=.08,foot=.12)
    assert all(result['new_maxima'][key]<=bound+1e-5 for key,bound in limits.items())
    source=p['source_contract'];assert sha(source['path'])==source['sha256'];tested=read(source['path']);case=read(m['cases'][0]['plan_template'])
    baseline=pinned('baseline_execution_plan');outcome=pinned('baseline_result');exit_record=pinned('baseline_worker_exit');condition=pinned('condition_plan')
    assert exit_record['owned_environment_closed'] and not Path('/proc/'+str(exit_record['pid'])).exists()
    assert outcome['model_calls']==outcome['model_responses_received']==53
    assert outcome['error']=="TimeoutError('Native deadline reserve unavailable; no ACK or snap-to-finish')"
    assert condition['condition']=='already_at_requested_destination_feedback_v1' and condition['factor_count']==1
    assert case['baseline_first_request']==m['baseline_first_request']
    for key in ('runtime_source_sha256','copy_only_sha256','runtime','private_policy','max_native_seconds','max_decisions'):
        assert tested[key]==baseline[key],('Original tested primitive source differs',key)
    additions={'scripts/run_workspace_feedback_v16.py','src/household_state_bench/workspace_feedback_v16.py'}
    assert set(case['runtime_source_sha256'])==set(baseline['runtime_source_sha256'])|additions
    assert all(case['runtime_source_sha256'][k]==v for k,v in baseline['runtime_source_sha256'].items())
    for key in ('copy_only_sha256','runtime','private_policy','max_native_seconds','max_decisions'):
        assert case[key]==baseline[key],('Single-factor control differs',key)
    assert case['seed']!=baseline['seed'] and p['seed']!=case['seed'] and case['seed']==m['cases'][0]['seed']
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
    model_only_gate(m)
    tasks = ['workspace']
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
        owner('OWNED_REUSED_REFERENCE_AND_SINGLE_QWEN_GROUP')
        reservations = {}
        for task in tasks:
            pair = [c for c in m['cases'] if c['task'] == task]
            seed = pair[0]['seed']
            target = R/'outputs/operator_records/three_task_seed_reservations'/(str(seed)+'.json')
            write(target, dict(seed=seed, parent_pid=os.getpid(),
                contract_sha256=args.manifest_sha256, allowed_case_ids=[c['case_id'] for c in pair]), fresh=True)
            reservations[task] = dict(path=str(target), sha256=sha(target))
        for case in m['cases']:
            exact_files(m['pinned_files'])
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
            plan['seed_reservation'] = reservations[case['task']]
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
