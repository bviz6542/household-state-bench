"""One explicit origin-template measurement before authoring an exercise layout.

This is not an exercise rollout. It imports the retained four templates once
each, sequentially, and records their actual mesh-to-body transforms. No object
poses, agents, physics steps, grasp managers or model policies are dispatched.
Use the native3.9 interpreter after independent source/plan review and GPU
coordination. A source-only up/front guess must not replace these measurements.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import time


UUID = 'GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
ORDER = ['barbell', 'yoga_block', 'yoga_mat', 'hand_towel']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                   allow_nan=False) + '\n', encoding='utf-8')


def pinned_relative(repo, row):
    rel = PurePosixPath(row['path'])
    if rel.is_absolute() or '..' in rel.parts or ':' in row['path'] or '\\' in row['path']:
        raise ValueError('Unsafe source path')
    path = repo.joinpath(*rel.parts).resolve()
    if not path.is_relative_to(repo) or sha(path) != row['sha256']:
        raise ValueError('Source/payload bytes changed: ' + row['path'])
    return path


def preflight(repo, plan_path, plan_sha):
    if sha(plan_path) != plan_sha:
        raise ValueError('Exact prospective plan SHA required')
    p = read(plan_path)
    if (p.get('kind') != 'exercise_origin_template_frames_v1' or
            p.get('template_order') != ORDER or p.get('source_episode_id') != '9502' or
            p.get('physical_gpu') != 0 or p.get('gpu_uuid') != UUID or
            type(p.get('seed')) is not int or p['seed'] < 0):
        raise ValueError('Wrong bounded probe protocol')
    out = Path(p['output']).resolve()
    if not out.is_relative_to(repo / 'outputs') or out.exists():
        raise ValueError('Fresh output inside the owned repository required')
    files = p['source_files']
    if len({r['path'] for r in files}) != len(files):
        raise ValueError('Duplicate source pins')
    for row in files:
        pinned_relative(repo, row)
    required = {'scripts/probe_exercise_template_frames.py',
                'src/household_state_bench/__init__.py',
                'src/household_state_bench/exercise_native_world.py',
                'src/household_state_bench/exercise_motion.py',
                'src/household_state_bench/exercise_recording.py',
                'src/household_state_bench/native_runtime_adapter.py',
                'assets/home_exercise_v1.json'}
    if not required.issubset({r['path'] for r in files}):
        raise ValueError('Missing explicit probe source closure')
    if (len(p['external_files']) != 4 or
            {r['role'] for r in p['external_files']} != {'dataset', 'humanoid_urdf', 'humanoid_motion', 'scene_config'}):
        raise ValueError('Exactly four distinct native input roles required')
    for row in p['external_files']:
        saved = Path(row['path'])
        if not saved.is_absolute() or saved != saved.resolve():
            raise ValueError('Saved external target must remain its absolute canonical path')
        if sha(row['path']) != row['sha256']:
            raise ValueError('External input changed: ' + row['role'])
    if sha(p['runtime']['path']) != p['runtime']['sha256']:
        raise ValueError('Runtime paths changed')
    runtime = read(p['runtime']['path'])
    # Never re-resolve the saved target into a new authority: a shared symlink
    # retarget must fail even when the new file contains identical bytes.
    expected = {r['role']: str(Path(r['path'])) for r in p['external_files']}
    if any(str(Path(runtime[k]).resolve()) != expected[k]
           for k in ('dataset', 'humanoid_urdf', 'humanoid_motion')):
        raise ValueError('Runtime/pinned input binding differs')
    with gzip.open(runtime['dataset'], 'rt', encoding='utf-8') as stream:
        source = json.load(stream)
    matches = [e for e in source['episodes'] if str(e.get('episode_id')) == '9502']
    if len(matches) != 1:
        raise ValueError('One unchanged source house episode required')
    scene = (Path(runtime['scenes_dir']) / Path(matches[0]['scene_dataset_config']).name).resolve()
    if str(scene) != expected['scene_config']:
        raise ValueError('Scene input binding differs')
    inv = read(repo / 'assets/home_exercise_v1.json')
    rows = {r['id']: r for r in inv['assets']}
    if set(rows) != set(ORDER):
        raise ValueError('Retained four templates required')
    pinned = {r['path']: r['sha256'] for r in files}
    for row in rows.values():
        for key, digest in [('mesh', 'mesh_sha256'), ('object_config', 'config_sha256')]:
            if pinned.get(row[key]) != row[digest]:
                raise ValueError('Asset payload omitted or differs from inventory')
    review = pinned_relative(repo, p['independent_review'])
    r = read(review)
    if r.get('status') != 'PASS' or r.get('source_sha256') != {
            x['path']: x['sha256'] for x in files if x['path'].endswith('.py')}:
        raise ValueError('Independent exact-code review required')
    inventory = read(pinned_relative(repo, p['seed_inventory']))
    if (inventory.get('kind') != 'household_state_bench.seed_inventory' or
            inventory.get('status') != 'UNUSED_SEED_CONFIRMED' or
            inventory.get('candidate_seed') != p['seed'] or
            inventory.get('remote_inventory_completed') is not True or
            inventory.get('inventory_scope') != 'local_and_remote_owned_project_records'):
        raise ValueError('Current owned local/remote unused-seed evidence required')
    for name in ('consumed_seeds', 'protected_seeds'):
        values = inventory.get(name)
        if not isinstance(values, list) or any(type(v) is not int for v in values) or p['seed'] in values:
            raise ValueError('Seed consumed or protected')
    if set(inventory.get('evidence', {})) != {'local', 'remote'}:
        raise ValueError('Both inventory evidence links required')
    for row in inventory['evidence'].values():
        pinned_relative(repo, row)
    return p, runtime, source, rows, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    p, runtime, source, rows, out = preflight(repo, args.plan, args.plan_sha256)
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '0' or
            os.environ.get('PYTHONPATH') or os.environ.get('PYTHONHOME') or
            sys.version_info[:2] != (3, 9) or
            Path(sys.executable).resolve() != Path(runtime['native_python']).resolve()):
        raise RuntimeError('Exact native3.9 with physicalGPU0 and no Python overlay required')
    import fcntl
    records = repo / 'outputs/operator_records'
    records.mkdir(parents=True, exist_ok=True)
    with (records / 'pro6000_gpu0.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner_path = records / 'gpu0_current_owner.json'
        old = read(owner_path) if owner_path.exists() else {}
        pids = [old.get(key) for key in ('pid', 'parent_pid', 'server_pid', 'native_pid')]
        for key in ('parent', 'server', 'native'):
            value = old.get(key)
            pids.append(value.get('pid') if isinstance(value, dict) else value)
        for pid in pids:
            if type(pid) is int and pid != os.getpid() and Path('/proc', str(pid)).exists():
                raise RuntimeError('Previous owned GPU group still live')
        uuid, free = [s.strip() for s in subprocess.check_output(
            ['nvidia-smi', '-i', '0', '--query-gpu=uuid,memory.free',
             '--format=csv,noheader,nounits'], text=True).strip().split(',')]
        if uuid != UUID or int(free) < 4096:
            raise RuntimeError('PhysicalGPU0 UUID/4GiB gate failed')
        seed_dir = records / 'exercise_template_seeds'
        seed_dir.mkdir(exist_ok=True)
        with (seed_dir / (str(p['seed']) + '.json')).open('x', encoding='utf-8') as f:
            json.dump(dict(seed=p['seed'], pid=os.getpid(), output=str(out), plan_sha256=args.plan_sha256), f)
        out.mkdir(exist_ok=False)
        write(owner_path, dict(tag='exercise_origin_template_frames_v1', pid=os.getpid(),
                              physical_gpu=0, gpu_uuid=UUID, output=str(out), gpu_lock_held=True))
        report = dict(status='STARTED', pid=os.getpid(), started_unix=time.time(), seed=p['seed'],
                      plan_sha256=args.plan_sha256, templates={}, initialization={},
                      explicit_steps=0, grasp_or_motor_commands=0, model_calls=0,
                      task_layout_validated=False, native_ready=False)
        env = None
        try:
            shutil.copyfile(args.plan, out / 'plan.json')
            for row in p['source_files']:
                dst = out / 'source_snapshot' / row['path']
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(repo / row['path'], dst)
            sys.path.insert(0, str(repo / 'src'))
            from household_state_bench.native_runtime_adapter import (
                build_scene_survey_dataset, write_survey_dataset, initialize_native_scene)
            from household_state_bench.exercise_native_world import ExerciseWorld
            episode = 'survey_exercise_frames_' + str(p['seed'])
            dataset = out / 'empty_scene.json.gz'
            write_survey_dataset(dataset, build_scene_survey_dataset(source, '9502', episode))
            runtime = dict(runtime, output=str(out), object_template_dirs=[])
            env, _, _ = initialize_native_scene(runtime, dataset, episode, p['seed'], out,
                                               initialization_audit=report['initialization'])
            import numpy as np
            import magnum as mn
            import habitat_sim as hs
            w = ExerciseWorld.__new__(ExerciseWorld)
            w.np, w.mn, w.hs, w.repo, w.out = np, mn, hs, repo, out
            w.sim = env.sim
            w.items, w.template_metadata, w.frame_diagnostics = {}, {}, {}
            tm, rom = w.sim.get_object_template_manager(), w.sim.get_rigid_object_manager()
            report['native_world_before'] = float(w.sim.get_world_time())
            for key in ORDER:
                ids = tm.load_configs(str(repo / rows[key]['object_config']), True)
                if len(ids) != 1:
                    raise RuntimeError('Exactly one original template required: ' + key)
                attr = tm.get_template_by_id(ids[0])
                w.template_metadata[key] = dict(handle=attr.handle, scale=list(attr.scale),
                    com=list(attr.com), orient_up=list(attr.orient_up), orient_front=list(attr.orient_front),
                    margin=float(attr.margin), compute_COM_from_shape=bool(attr.compute_COM_from_shape))
                obj = rom.add_object_by_template_id(ids[0])
                if obj is None:
                    raise RuntimeError('Original template import failed: ' + key)
                w.items[key] = obj
                try:
                    result = w.calibrate_mesh_frame(key)
                    result['body_transform_rows'] = w.matrix_rows(obj.transformation)
                    report['templates'][key] = result
                    write(out / 'result.partial.json', report)
                finally:
                    rom.remove_object_by_id(obj.object_id)
                    del w.items[key]
            report['native_world_after'] = float(w.sim.get_world_time())
            if report['native_world_after'] != report['native_world_before']:
                raise RuntimeError('Origin measurement unexpectedly advanced native world time')
            report['status'] = 'FOUR_ORIGIN_TEMPLATE_FRAMES_OBSERVED'
        except BaseException as exc:
            report.update(status='DIAGNOSTIC_ERROR', error=repr(exc))
            raise
        finally:
            try:
                if env is not None:
                    try:
                        env.env.close()
                        report['owned_environment_closed'] = True
                    except BaseException as close_error:
                        report.update(status='DIAGNOSTIC_ERROR', cleanup_error=repr(close_error),
                                      owned_environment_closed=False)
                        raise
            finally:
                report['finished_unix'] = time.time()
                write(out / 'result.json', report)
                write(owner_path, dict(tag='exercise_origin_template_frames_v1', status='EXITING',
                    pid=os.getpid(), physical_gpu=0, output=str(out), gpu_lock_held=False))
        # The context releases the lock after the owned environment closes.


if __name__ == '__main__':
    main()
