"""Explicit V21 child of the existing clean-main original27B parent.

No parent/server, plan writer, seed allocation, native retry or public-input
variant is implemented here. CPU validation is reusable before parent launch;
the actual parent still loads its model before running a child's own guards.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

import run_family_livingroom_qwen as legacy
import run_main_qwen_task_group_v1 as group

SHARED = group.BASE
VERSION = 'family_livingroom_current_work_pipeline_v21'
SCHEDULER = 'CURRENT_WORK_PIPELINE_AND_REAL_STANDBY_V21_ROBOT_PROMOTION_PREFERENCE'
REFERENCE_PINS = dict(
    plan='1127b15c6ac25ae4e1c34cdf3b6cac7715b182e746ee428b095c20d84130e5ce',
    result='d30ea1cbf67fd8dca6dd75e55cfdc486820e43ab5e475f85d6d26a4ade170e1b',
    completion='b6c064a8f31aca19a7b92b3fc0f4aff711d39aae8d5d3f4e8944688d3682cc99')
REQUIRED = {
    'scripts/run_family_livingroom_qwen_v21.py',
    'scripts/run_family_livingroom_qwen.py',
    'scripts/run_main_qwen_task_group_v1.py',
    'scripts/run_family_qwen_pilot.py', 'scripts/serve_family_qwen.py',
    'src/household_state_bench/family_livingroom_qwen_evaluation.py',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_controls(plan):
    """Version/budget/public interface checks without native or model imports."""
    require(plan.get('schema') == 'family_livingroom_main_qwen_v21_plan_v1'
            and plan.get('runtime_version') == VERSION, 'Explicit V21 model plan required')
    controls = plan.get('controls', {})
    require(controls.get('version') == VERSION and controls.get('scheduler_profile') == SCHEDULER,
            'Mixed Family scheduler/plan versions')
    require(plan.get('private_policy') == 'private_priority_05'
            and type(plan.get('seed')) is int and plan['seed'] >= 0,
            'Preserve private05; declare a fresh integer seed')
    require(type(plan.get('max_decisions')) is int and plan['max_decisions'] == 64
            and type(plan.get('max_native_seconds')) in (int, float)
            and plan['max_native_seconds'] == 1200 and plan.get('passive_tail') is True,
            'Preserve64 choices/1200 native seconds/declared passive tail')
    generation = plan.get('generation')
    require(generation == dict(greedy=True, max_tokens=192, thinking=False,
            hardmask=False, output_repair=False)
            and all(type(generation[k]) is bool for k in ('greedy', 'thinking', 'hardmask', 'output_repair'))
            and type(generation['max_tokens']) is int, 'Preserve original greedy192 interface')
    port = plan.get('port')
    require(type(port) is int and 1024 <= port <= 65535
            and plan.get('model_endpoint') == 'http://127.0.0.1:' + str(port),
            'Exact loopback model endpoint required')
    require(plan.get('model') == group.MODEL and plan.get('revision') == group.REVISION
            and plan.get('model_root') == str(group.MODEL_ROOT), 'Existing original pinned27B only')
    require(plan.get('training') is False and type(plan.get('optimizer_steps')) is int
            and plan['optimizer_steps'] == 0,
            'Inference only; no training')


def reference_source_contract(plan, reference, repo):
    """The completed V21's32 nonasset files stay exact, without exceptions."""
    expected = {x['path']: x['sha256'] for x in reference['source_files']
                if not x['path'].startswith('assets/')}
    require(len(expected) == 32 and sum(x.endswith('.py') for x in expected) == 20,
            'Exact V21 nonasset source inventory required')
    sources = plan['controls']['source_sha256']
    require(REQUIRED <= set(sources), 'Pin V21 worker, unchanged helpers, server and bridge')
    normalized = legacy.source_map([dict(path=k, sha256=v) for k, v in sources.items()])
    for rel, digest in expected.items():
        require(normalized.get(rel) == digest, 'V21 reference source changed: ' + rel)
    for rel, digest in normalized.items():
        path = (repo / rel).resolve()
        require(repo in path.parents, 'Nonasset execution source escapes main checkout')
        legacy.pin(path, digest)
    return expected


def validate_plan(path, expected_sha):
    """CPU-only validation; ROOT may call this before loading the parent model."""
    path = legacy.pin(path, expected_sha)
    plan = legacy.read(path)
    validate_controls(plan)
    repo = Path(plan['repo']).resolve()
    group.main_checkout(repo, plan['main_commit'])
    require(plan['controls'].get('main_commit') == plan['main_commit'], 'Control/main mismatch')
    require(group.within(plan['output'], repo / 'outputs')
            and group.within(plan['worker_exit'], SHARED / 'outputs/operator_records'),
            'Fresh task output/operator exit namespaces required')
    require(not Path(plan['output']).exists() and not Path(plan['worker_exit']).exists(),
            'Preserve prior output/exit; no resume or retry')
    saved = {}
    for name, digest in REFERENCE_PINS.items():
        row = plan['reference'][name]
        require(row['sha256'] == digest, 'Exact completed V21 reference required: ' + name)
        saved[name] = legacy.read(legacy.pin(row['path'], digest))
    reference, result, closed = saved['plan'], saved['result'], saved['completion']
    require(reference['source_commit'] == closed['source_commit']
            == 'd61fe052a6b78107446c834ad24f955d584d7939'
            and reference['seed'] == closed['seed'] == 106080003
            and reference['private_policy'] == plan['private_policy']
            and reference['pack_seconds'] == 5 and reference['finish_seconds'] == 2
            and reference['max_seconds'] == plan['max_native_seconds'], 'V21 reference identity differs')
    require(reference['model_calls'] == closed['model_calls'] == 0
            and closed['status'] == 'REFERENCE_COMPLETE_OWNED_CLOSED_PID_ABSENT'
            and closed['pid_absent'] is True and closed['all_terminal_native_checks'] is True
            and result['private_progress']['complete'] is True and result['pending_jobs'] == {},
            'Reference current goal and separate actual owned closure required')
    reference_source_contract(plan, reference, repo)
    require(plan['runtime'] == reference['runtime']
            and plan['controls']['runtime_sha256'] == reference['runtime_sha256'],
            'Preserve actual reference runtime')
    legacy.pin(plan['runtime'], reference['runtime_sha256'])
    for row in reference['installed_sdk_source_pins']:
        legacy.pin(row['path'], row['sha256'])
    # Assets remain the exact canonical reference assets, not a hidden new layout.
    for row in reference['asset_files']:
        asset = Path(row['path']).resolve()
        require(SHARED in asset.parents, 'Existing project asset only')
        legacy.pin(asset, row['sha256'])
    for row in reference['source_files']:
        if row['path'].startswith('assets/'):
            current = (repo / row['path']).resolve()
            require(repo in current.parents or current == (SHARED / row['path']).resolve(),
                    'Only main-owned or canonical unchanged asset paths are allowed')
            legacy.pin(current, row['sha256'])
    return plan


def argument(argv, key):
    require(argv.count(key) == 1 and argv.index(key) + 1 < len(argv), 'Exact parent argument required: ' + key)
    return argv[argv.index(key) + 1]


def inherited_group(plan, plan_path, plan_sha, lock_fd):
    """Use the main parent's actual ledger/identities and lifetime flock."""
    import fcntl
    ledger = SHARED / 'outputs/operator_records/three_task_seed_reservations' / (str(plan['seed']) + '.json')
    end = time.monotonic() + 10
    while True:
        try:
            row = legacy.read(ledger)
            break
        except (FileNotFoundError, json.JSONDecodeError):
            require(Path('/proc/' + str(os.getppid())).exists() and time.monotonic() < end,
                    'Live parent seed reservation missing')
            time.sleep(.02)
    require(row.get('seed') == plan['seed'] and row.get('task') == 'family'
            and row.get('parent_pid') == os.getppid() and row.get('native_pid') == os.getpid()
            and row.get('main_commit') == plan['main_commit'], 'Actual owned seed/parent/native/main differs')
    parent = legacy.process_identity(os.getppid())
    require(str(Path(plan['repo']) / 'scripts/run_main_qwen_task_group_v1.py') in parent['argv']
            and '--execute' in parent['argv'], 'Direct main-parent process required')
    group_path = argument(parent['argv'], '--plan')
    group_sha = argument(parent['argv'], '--plan-sha256')
    require(group_sha == row['group_plan_sha256'], 'Actual parent/seed group SHA differs')
    p = legacy.read(legacy.pin(group_path, group_sha))
    require(p['schema'] == 'main_qwen27b_single_task_group_v1' and p['with_model'] is True
            and p['task_id'] == 'family' and p['main_commit'] == plan['main_commit']
            and p['worker'] == str(Path(plan['repo']) / 'scripts/run_family_livingroom_qwen_v21.py')
            and Path(p['worker_plan']).resolve() == Path(plan_path).resolve()
            and p['worker_plan_sha256'] == plan_sha and p['worker_exit'] == plan['worker_exit']
            and p['repo'] == plan['repo'] and p['output'] == plan['output'] and p['seed'] == plan['seed']
            and p['port'] == plan['port'] and p['training'] is False, 'Parent/child task binding differs')
    records = Path(p['records'])
    require(group.within(records, SHARED / 'outputs/operator_records'), 'Owned parent records required')
    launch = legacy.read(records / 'launch.json')
    require(launch['parent_pid'] == parent['pid'] and launch['plan_sha256'] == group_sha
            and launch['source']['commit'] == plan['main_commit'], 'Actual launch/source binding differs')
    server = legacy.read(records / 'server_launch.json')
    require(legacy.process_identity(server['pid']) == server
            and str(Path(plan['repo']) / 'scripts/serve_family_qwen.py') in server['argv']
            and argument(server['argv'], '--port') == str(plan['port'])
            and argument(server['argv'], '--repo') == plan['repo']
            and argument(server['argv'], '--model-root') == plan['model_root'],
            'Actual owned model PID/start/argv differs')
    canonical = SHARED / 'outputs/operator_records/pro6000_gpu0.lock'
    actual, held = canonical.stat(), os.fstat(lock_fd)
    require((actual.st_dev, actual.st_ino) == (held.st_dev, held.st_ino), 'Inherited GPU0 lock differs')
    # Probe a distinct open description; never unlock or reassign inherited OFD.
    with canonical.open('a+') as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            blocked = True
        else:
            blocked = False
        require(blocked, 'Parent lifetime lock is not held')
    return dict(parent_identity=parent, server_identity=server, seed_ledger_sha256=legacy.sha(ledger),
                group_plan_sha256=group_sha, inherited_fd_unchanged=True, separate_probe_blocked=True)


def runtime_types():
    """Lazy native binding after all actual CPU/ownership/admission gates."""
    from household_state_bench.family_livingroom_qwen_evaluation import RecordedLivingroomQwen, native_driver_class
    from household_state_bench.native_family_livingroom import FamilyLivingroomWorld, SCHEDULER_PROFILE
    require(SCHEDULER_PROFILE == SCHEDULER, 'Actual V21 native scheduler binding differs')
    return FamilyLivingroomWorld, native_driver_class(version='v21'), RecordedLivingroomQwen


def execute_episode(plan, proof):
    """Reuse existing public client, actual world/driver and owned-close boundary."""
    world = driver = client = None
    error = cleanup_error = None
    out = Path(plan['output'])
    result = dict(status='UNSCORED_RUNTIME_INTERRUPTION', runtime_version=VERSION,
                  pid=os.getpid(), parent_pid=os.getppid(), seed=plan['seed'], main_commit=plan['main_commit'],
                  owned_environment_closed=False, training=False, optimizer_steps=0, model_calls=0)
    try:
        World, Driver, Client = runtime_types()
        world = World.__new__(World)
        client = Client(plan['port'], model_root=plan['model_root'], timeout=180.)
        world.__init__(Path(plan['repo']), plan['runtime'], out, plan['seed'])
        legacy.write_new(out / 'qwen_evaluation_plan_exact.json', plan)
        legacy.write_new(out / 'inherited_main_group_verification.json', proof)
        driver = Driver(world, plan['private_policy'], plan['max_native_seconds'], client,
                        max_decisions=plan['max_decisions'], passive_tail=plan['passive_tail'])
        driver.run()
    except BaseException as failure:
        error = repr(failure)
        traceback.print_exc()
    finally:
        if driver is not None:
            try:
                driver.close()
            except BaseException as failure:
                cleanup_error = repr(failure)
        if hasattr(world, 'env'):
            try:
                world.close()
                result['owned_environment_closed'] = True
            except BaseException as failure:
                cleanup_error = (cleanup_error or '') + repr(failure)
        evaluation = legacy.read(out / 'evaluation_result.json') if (out / 'evaluation_result.json').is_file() else {}
        final_error = error or cleanup_error or getattr(driver, 'error', None)
        result.update(status='UNSCORED_RUNTIME_INTERRUPTION' if final_error else
                      evaluation.get('classification', 'UNSCORED_MISSING_EVALUATION_RESULT'),
                      current_terminal=evaluation.get('success') is True and not final_error,
                      error=final_error, cleanup_error=cleanup_error,
                      model_calls=getattr(client, 'completed_generation_http_responses', 0),
                      model_requests_attempted=getattr(driver, 'model_requests', 0),
                      inflight_http=getattr(client, 'http_inflight', None),
                      http_error=getattr(client, 'http_error', None),
                      passive_tail_started_tick=evaluation.get('passive_tail_started_tick'),
                      completion_after_model_budget=evaluation.get('completion_after_model_budget', False),
                      parent_retains_group_lock=True, actual_process_exit_requires_parent_observation=True)
        # Operator record exists even if native construction failed before out.
        legacy.write_new(Path(plan['worker_exit']), result)
    if final_error or not result['owned_environment_closed']:
        raise RuntimeError(final_error or 'Owned native closure missing')
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan', required=True)
    ap.add_argument('--plan-sha256', required=True)
    ap.add_argument('--lock-fd', required=True, type=int)
    args = ap.parse_args(argv)
    plan = validate_plan(args.plan, args.plan_sha256)
    native = group.NATIVE_PYTHON
    require(__debug__ and sys.platform.startswith('linux') and sys.version_info[:2] == (3, 9)
            and Path(sys.executable).resolve() == native.resolve(), 'Exact Native3.9 interpreter required')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '0' and os.environ.get('PYTHONNOUSERSITE') == '1'
            and os.environ.get('LD_LIBRARY_PATH') == str(native.parent.parent / 'lib')
            and not any(os.environ.get(k) for k in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONOPTIMIZE')),
            'Clean Native3.9/physicalGPU0 environment required')
    proof = inherited_group(plan, args.plan, args.plan_sha256, args.lock_fd)
    proof['native_admission'] = group.gpu_gate(4096)
    sys.path.insert(0, str(Path(plan['repo']) / 'src'))
    return execute_episode(plan, proof)


if __name__ == '__main__':
    main()
