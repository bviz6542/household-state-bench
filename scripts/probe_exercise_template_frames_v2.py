"""One-shot original exercise-template frame observation, with live SDK binding.

This successor does not change the strict v1 helper or its failed evidence.
Four original templates are imported sequentially without pose, COM, scale,
motion-type, actor or world-step changes. Stop at the first non-FRAME_BOUND
measurement. Unique bounds candidates remain diagnostics, never action targets.
ROOT must independently review and freeze a fresh plan before manual execution.
"""
import argparse
import gzip
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import time


UUID = 'GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
ORDER = ['barbell', 'yoga_block', 'yoga_mat', 'hand_towel']
METADATA_SHA = '2df58b6957c9fe7f1a2670cd39256ab25900b781ef54ae0f3c2fb45b070c5f61'
PARENT_LAUNCH_SHA = '7c1c84f7081027e29d07d3739b789b0856c7c224fb361b89fb296571f9e99a21'
PYTHON_CLOSURE = {
    'scripts/probe_exercise_template_frames_v2.py',
    'src/household_state_bench/__init__.py',
    'src/household_state_bench/native_runtime_adapter.py',
    'src/household_state_bench/native_mesh_frames.py',
    'src/household_state_bench/geometry_inspection.py',
}
POLICY = 'STOP_FIRST_NON_FRAME_BOUND_NO_RETRY_OR_ALTERNATE'
REVIEW_SCOPE = 'exercise_origin_template_frames_v2_source_and_input_gates'
CONSUMED_V1_SEEDS = {104700000}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + '\n', encoding='utf-8')


def pinned_relative(repo, row):
    name = row['path']
    rel = PurePosixPath(name)
    if rel.is_absolute() or '..' in rel.parts or ':' in name or '\\' in name:
        raise ValueError('Unsafe repository-relative pin')
    path = repo.joinpath(*rel.parts).resolve()
    if not path.is_relative_to(repo) or sha(path) != row['sha256']:
        raise ValueError('Pinned bytes changed: ' + name)
    return path


def external_pin(row):
    path = Path(row['path'])
    if not path.is_absolute() or path != path.resolve():
        raise ValueError('External target must retain its canonical absolute path')
    if sha(path) != row['sha256']:
        raise ValueError('Pinned external bytes changed')
    return path


def preflight(repo, plan_path, plan_sha):
    """Read-only gates; no native imports, output, seed reservation or freeze."""
    if sha(plan_path) != plan_sha:
        raise ValueError('Exact prospective plan SHA required')
    p = read(plan_path)
    if (p.get('kind') != 'exercise_origin_template_frames_v2' or
            p.get('template_order') != ORDER or p.get('stop_policy') != POLICY or
            p.get('source_episode_id') != '9502' or p.get('physical_gpu') != 0 or
            p.get('gpu_uuid') != UUID or type(p.get('seed')) is not int or
            p['seed'] < 0 or p['seed'] in CONSUMED_V1_SEEDS):
        raise ValueError('Wrong bounded origin-template protocol')
    out = Path(p['output']).resolve()
    if not out.is_relative_to(repo / 'outputs') or out.exists():
        raise ValueError('Fresh owned output required')
    control = Path(p['gpu_control_root'])
    if (not control.is_absolute() or control != control.resolve() or
            repo not in (control, control / 'task_worktrees/exercise-reference')):
        raise ValueError('Shared GPU control root/task-root binding differs')
    files = p['source_files']
    pins = {r['path']: r['sha256'] for r in files}
    if len(pins) != len(files) or {n for n in pins if n.endswith('.py')} != PYTHON_CLOSURE:
        raise ValueError('Exact five-file executed repository Python closure required')
    for row in files:
        pinned_relative(repo, row)
    if 'assets/home_exercise_v1.json' not in pins:
        raise ValueError('Original inventory pin required')
    inv = read(repo / 'assets/home_exercise_v1.json')
    rows = {r['id']: r for r in inv['assets']}
    if len(rows) != len(inv['assets']) or set(rows) != set(ORDER):
        raise ValueError('Retained barbell/block/mat/towel templates required')
    for row in rows.values():
        for key, digest in (('mesh', 'mesh_sha256'), ('object_config', 'config_sha256')):
            if pins.get(row[key]) != row[digest]:
                raise ValueError('Original asset payload missing or different')
        if row['source_record'] not in pins:
            raise ValueError('Original attribution/source-record pin required')
        config_path = repo / row['object_config']
        config = read(config_path)
        for field in ('render_asset', 'collision_asset'):
            if (config_path.parent / config[field]).resolve() != (repo / row['mesh']).resolve():
                raise ValueError('Original config render/collision dependency differs')
    proof = p['descriptor_proof']
    if set(proof) != {'metadata', 'parent_launch'}:
        raise ValueError('Exact descriptor metadata and actual parent launch required')
    if (proof['metadata']['sha256'] != METADATA_SHA or
            proof['parent_launch']['sha256'] != PARENT_LAUNCH_SHA):
        raise ValueError('Actual descriptor evidence raw SHA differs')
    for row in proof.values():
        pinned_relative(repo, row)
    review = read(pinned_relative(repo, p['independent_review']))
    if (review.get('status') != 'PASS' or review.get('scope') != REVIEW_SCOPE or
            review.get('source_sha256') != {n: pins[n] for n in PYTHON_CLOSURE}):
        raise ValueError('Exact independent source review required')
    external = p['external_files']
    if len(external) != 4 or {r['role'] for r in external} != {
            'dataset', 'humanoid_urdf', 'humanoid_motion', 'scene_config'}:
        raise ValueError('Four distinct original native input roles required')
    expected = {r['role']: str(external_pin(r)) for r in external}
    runtime_path = external_pin(p['runtime'])
    runtime = read(runtime_path)
    if any(str(Path(runtime[k]).resolve()) != expected[k]
           for k in ('dataset', 'humanoid_urdf', 'humanoid_motion')):
        raise ValueError('Runtime target differs from original pinned input')
    with gzip.open(runtime['dataset'], 'rt', encoding='utf-8') as stream:
        source = json.load(stream)
    matches = [e for e in source['episodes'] if str(e.get('episode_id')) == '9502']
    if len(matches) != 1:
        raise ValueError('One unchanged source house episode required')
    scene = (Path(runtime['scenes_dir']) / Path(matches[0]['scene_dataset_config']).name).resolve()
    if str(scene) != expected['scene_config']:
        raise ValueError('Scene configuration binding differs')
    inventory = read(pinned_relative(repo, p['seed_inventory']))
    if (inventory.get('kind') != 'household_state_bench.seed_inventory' or
            inventory.get('status') != 'UNUSED_SEED_CONFIRMED' or
            type(inventory.get('candidate_seed')) is not int or
            inventory['candidate_seed'] != p['seed'] or
            inventory.get('remote_inventory_completed') is not True or
            inventory.get('inventory_scope') != 'local_and_remote_owned_project_records'):
        raise ValueError('Current owned local+remote unused-seed evidence required')
    for name in ('consumed_seeds', 'protected_seeds'):
        values = inventory.get(name)
        if not isinstance(values, list) or any(type(x) is not int for x in values) or p['seed'] in values:
            raise ValueError('Consumed or protected seed')
    if set(inventory.get('evidence', {})) != {'local', 'remote'}:
        raise ValueError('Both raw seed evidence links required')
    for row in inventory['evidence'].values():
        pinned_relative(repo, row)
    return p, runtime, source, rows, out, control


def attributes(attr):
    """Read original loaded metadata; never override template attributes."""
    result = {}
    for field in ('handle', 'scale', 'com', 'com_is_set', 'compute_COM_from_shape',
                  'orient_up', 'orient_front', 'margin', 'mass',
                  'render_asset_handle', 'collision_asset_handle'):
        value = getattr(attr, field, None)
        if value is None or isinstance(value, (str, bool, int, float)):
            result[field] = value
        else:
            result[field] = [float(x) for x in value]
    return result


def class_metadata(cls):
    """Actual class identity strings, not a namespace-based authority grant."""
    return dict(module=cls.__module__, qualname=cls.__qualname__,
                mro=[base.__module__ + '.' + base.__qualname__ for base in cls.__mro__])


def exported_object_types(modules):
    rows = {}
    for module in modules:
        names = {}
        for name, value in vars(module).items():
            if name.startswith('Managed') and 'Object' in name and isinstance(value, type):
                names[name] = class_metadata(value)
        rows[module.__name__] = names
    return rows


def loaded_repository_module(module, repo, relative, pins):
    path = Path(inspect.getattr_static(module, '__file__')).resolve()
    expected = (repo / relative).resolve()
    if path != expected or sha(path) != pins[relative]:
        raise RuntimeError('Executed repository module binding changed: ' + relative)
    return dict(path=relative, actual_loaded_path=str(path), sha256=sha(path))


def measure_templates(sim, rows, repo, out, binding, frames, report):
    """One original import at a time; stop after saving first unsupported raw."""
    tm, rom = sim.get_object_template_manager(), sim.get_rigid_object_manager()
    for key in ORDER:
        row = report['templates'][key]
        ids = tm.load_configs(str(repo / rows[key]['object_config']), True)
        if len(ids) != 1:
            raise RuntimeError('Exactly one original template required: ' + key)
        attr = tm.get_template_by_id(ids[0])
        row.update(status='TEMPLATE_LOADED', template_attributes_before=attributes(attr))
        obj = rom.add_object_by_template_id(ids[0])
        if obj is None:
            raise RuntimeError('Original template import failed: ' + key)
        report['attempted_templates'].append(key)
        row.update(status='OBSERVING', removed=False,
                   actual_native_object_class=class_metadata(type(obj)))
        try:
            # Save ABI identity before the production classifier can reject it.
            write(out / 'result.partial.json', report)
            row['native_object_id'] = int(obj.object_id)
            result = frames.measure_native_mesh_frame(
                obj, (repo / rows[key]['mesh']).read_bytes(), anchors=None,
                template_attributes=row['template_attributes_before'], descriptor_binding=binding)
            row['measurement'] = dict(result)
            row['live_frame_capability'] = bool(frames.is_live_frame_binding(result))
            row['template_attributes_after'] = attributes(attr)
            if row['template_attributes_before'] != row['template_attributes_after']:
                raise RuntimeError('Read-only import changed loaded template metadata')
            accepted = (row['live_frame_capability'] and result.get('status') == 'FRAME_BOUND'
                        and result.get('FRAME_BOUND') is True and result.get('native_authority') is True)
            # No hand/grip marker is authored in this raw frame-only probe.
            # Even FRAME_BOUND is not exercise, support or contact readiness.
            if result.get('anchor_ready') is not False:
                raise RuntimeError('Unexpected anchor authority without declared anchors')
            row['status'] = 'FRAME_BOUND' if accepted else 'UNSUPPORTED_FRAME_BINDING'
        finally:
            rom.remove_object_by_id(obj.object_id)
            row['removed'] = True
            write(out / 'result.partial.json', report)
        if row['status'] != 'FRAME_BOUND':
            report.update(status='UNSUPPORTED_FRAME_BINDING', stopped_at=key)
            return
    report['status'] = 'FOUR_ORIGINAL_TEMPLATE_FRAMES_BOUND'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    p, runtime, source, rows, out, control = preflight(repo, args.plan, args.plan_sha256)
    if Path(__file__).resolve() != repo / 'scripts/probe_exercise_template_frames_v2.py':
        raise RuntimeError('Execute the exact pinned task-root script')
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '0' or
            any(os.environ.get(k) for k in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE')) or
            sys.version_info[:2] != (3, 9) or
            Path(sys.executable).resolve() != Path(runtime['native_python']).resolve()):
        raise RuntimeError('Exact native3.9/GPU0 and no Python overlay required')
    import fcntl
    records = control / 'outputs/operator_records'
    records.mkdir(parents=True, exist_ok=True)
    with (records / 'pro6000_gpu0.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Repeat exact controls after acquiring the common lock, before reserve.
        repeated = preflight(repo, args.plan, args.plan_sha256)
        if repeated != (p, runtime, source, rows, out, control):
            raise RuntimeError('Frozen controls changed before lock acquisition')
        owner_path = records / 'gpu0_current_owner.json'
        old = read(owner_path) if owner_path.exists() else {}
        for key in ('pid', 'parent_pid', 'server_pid', 'native_pid', 'parent', 'server', 'native'):
            value = old.get(key)
            pid = value.get('pid') if isinstance(value, dict) else value
            if type(pid) is int and pid != os.getpid() and Path('/proc', str(pid)).exists():
                raise RuntimeError('Previous owned GPU group still live')
        uuid, free = [x.strip() for x in subprocess.check_output(
            ['nvidia-smi', '-i', '0', '--query-gpu=uuid,memory.free',
             '--format=csv,noheader,nounits'], text=True).strip().split(',')]
        if uuid != UUID or int(free) < 4096:
            raise RuntimeError('Exact physicalGPU0 UUID/4GiB admission failed')
        seed_dir = records / 'exercise_template_seeds'
        seed_dir.mkdir(exist_ok=True)
        with (seed_dir / (str(p['seed']) + '.json')).open('x', encoding='utf-8') as f:
            json.dump(dict(seed=p['seed'], pid=os.getpid(), output=str(out),
                plan_sha256=args.plan_sha256,
                status='RESERVED_BEFORE_IMPORT_NOT_PROOF_OF_ENV_INITIALIZATION'), f)
        out.mkdir(exist_ok=False)
        write(owner_path, dict(tag='exercise_origin_template_frames_v2', pid=os.getpid(),
                              physical_gpu=0, output=str(out), gpu_lock_held=True))
        report = dict(status='STARTED', pid=os.getpid(), started_unix=time.time(), seed=p['seed'],
            plan_sha256=args.plan_sha256, initialization={}, attempted_templates=[],
            templates={key: dict(status='NOT_ATTEMPTED') for key in ORDER},
            stop_policy=POLICY, explicit_steps=0, grasp_or_motor_commands=0, model_calls=0,
            pose_COM_scale_or_motion_type_edits=0, task_layout_validated=False,
            anchors_authored=False, native_ready=False, owned_environment_closed=False)
        env = None
        try:
            shutil.copyfile(args.plan, out / 'plan.json')
            for row in p['source_files']:
                dst = out / 'source_snapshot' / row['path']
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(repo / row['path'], dst)
            for key, row in p['descriptor_proof'].items():
                shutil.copyfile(pinned_relative(repo, row), out / (key + '.json'))
            sys.path.insert(0, str(repo / 'src'))
            from household_state_bench import native_mesh_frames as frames
            pins = {r['path']: r['sha256'] for r in p['source_files']}
            report['loaded_repository_sources'] = [loaded_repository_module(
                sys.modules[name], repo, relative, pins) for name, relative in (
                    ('household_state_bench', 'src/household_state_bench/__init__.py'),
                    ('household_state_bench.native_mesh_frames', 'src/household_state_bench/native_mesh_frames.py'),
                    ('household_state_bench.geometry_inspection', 'src/household_state_bench/geometry_inspection.py'))]
            frames.validate_descriptor_documents(read(out / 'metadata.json'), read(out / 'parent_launch.json'))
            report['error_stage'] = 'PRE_ENV_ACTUAL_SDK_DESCRIPTOR_BINDING'
            modules = [importlib.import_module(name) for name in frames.MODULES]
            report['actual_sdk_exported_object_types'] = exported_object_types(modules)
            write(out / 'result.partial.json', report)
            binding = frames.verify_loaded_descriptor_binding(read(out / 'metadata.json'), read(out / 'parent_launch.json'))
            report['descriptor_binding'] = dict(records=binding.records, actual_parent_links=binding.proof_links,
                metadata_sha256=METADATA_SHA, actual_parent_launch_sha256=PARENT_LAUNCH_SHA)
            from household_state_bench.native_runtime_adapter import (
                build_scene_survey_dataset, write_survey_dataset, initialize_native_scene)
            report['loaded_repository_sources'].append(loaded_repository_module(
                sys.modules['household_state_bench.native_runtime_adapter'], repo,
                'src/household_state_bench/native_runtime_adapter.py', pins))
            episode = 'survey_exercise_frames_v2_' + str(p['seed'])
            dataset = out / 'empty_scene.json.gz'
            write_survey_dataset(dataset, build_scene_survey_dataset(source, '9502', episode))
            runtime = dict(runtime, output=str(out), object_template_dirs=[])
            write(out / 'runtime_paths.json', runtime)
            report['error_stage'] = 'ENV_INITIALIZATION'
            env, _, _ = initialize_native_scene(runtime, dataset, episode, p['seed'], out,
                                               initialization_audit=report['initialization'])
            report['native_world_before'] = float(env.sim.get_world_time())
            report['error_stage'] = 'ORIGINAL_TEMPLATE_OBSERVATION'
            measure_templates(env.sim, rows, repo, out, binding, frames, report)
        except BaseException as error:
            report.update(status='DIAGNOSTIC_ERROR', error=repr(error))
            raise
        finally:
            try:
                if env is not None:
                    try:
                        report['native_world_after'] = float(env.sim.get_world_time())
                        if report['native_world_after'] != report.get('native_world_before'):
                            report.update(status='DIAGNOSTIC_ERROR', clock_error='World time advanced during read-only observation')
                    except BaseException as error:
                        report.update(status='DIAGNOSTIC_ERROR', clock_error=repr(error))
                    finally:
                        try:
                            env.env.close()
                            report['owned_environment_closed'] = True
                        except BaseException as error:
                            report.update(status='DIAGNOSTIC_ERROR', cleanup_error=repr(error))
                            raise
            finally:
                report['finished_unix'] = time.time()
                write(out / 'result.json', report)
                write(owner_path, dict(tag='exercise_origin_template_frames_v2', status='EXITING',
                    pid=os.getpid(), physical_gpu=0, output=str(out), gpu_lock_held=False))
        if report['status'] == 'DIAGNOSTIC_ERROR':
            raise RuntimeError('Read-only origin probe failed; preserve raw result')
        # The shared lock is released only after owned Env cleanup. ROOT must
        # separately preserve actual parent returncode and owned-PID exit proof.


if __name__ == '__main__':
    main()
