"""ROOT reviewed single reference/Qwen exercise run; no launch/retry at import."""
import argparse
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import time

SHARED = Path('/home/users/junwoojung/household-state-bench')
TASK = SHARED/'task_worktrees/exercise-reference-v2-r4'
GROUP = SHARED/'outputs/operator_records/exercise_reference_v2'
SELF = 'scripts/run_exercise_reference_v2.py'
UUID = 'GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
NATIVE = '/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python'
NATIVE_LIB = '/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/lib'
SOURCES = {SELF, *('src/household_state_bench/'+name for name in (
    '__init__.py', 'exercise_reference_v2.py', 'exercise_world_v2.py', 'exercise_recording_v2.py', 'exercise_workflow_v2.py', 'exercise_attachment_v2.py', 'exercise_operational_prerequisite_v1.py', 'exercise_native_world.py', 'public_scene_qwen.py', 'family_qwen_policy.py',
    'exercise_native_reference.py', 'exercise_motion.py', 'exercise_recording.py',
    'exercise_workflow.py', 'native_runtime_adapter.py', 'native_family_pose.py',
    'family_visualization.py', 'family_navigation.py', 'geometry_inspection.py',
    'native_mesh_frames.py', 'native_visual_candidate_v1.py')),
    'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py'}
ROLES = {'dataset', 'scene_config', 'humanoid_urdf', 'humanoid_motion', 'grasp_manager',
         'agent_manager', 'kinematic_relationship_manager', 'mobile_manipulator', 'spot_robot', 'manipulator',
         'articulated_agent_base', 'kinematic_humanoid', 'humanoid_controller'}
GRASP_SHA = '8c42536450fef1aefc4e8f6b816eaa4e8ccfd923bc1df1d73bc08daf4dbfcb0b'
AGENTS_SHA = '0bb334978626c8d206149bbd54e02a68a920e2c61c15182eb5f45006439f2e00'
KRM_SHA = 'd5b7af86a6a025502450c6ce57f6a3487bdd3d5cc1541df2e42395883e12a163'
MODULE_ROLES = {
    'mobile_manipulator':'habitat.articulated_agents.mobile_manipulator',
    'spot_robot':'habitat.articulated_agents.robots.spot_robot',
    'manipulator':'habitat.articulated_agents.manipulator',
    'articulated_agent_base':'habitat.articulated_agents.articulated_agent_base',
    'kinematic_humanoid':'habitat.articulated_agents.humanoids.kinematic_humanoid',
    'humanoid_controller':'habitat.articulated_agent_controllers.humanoid_rearrange_controller',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def record_initialization_attempt(outcome, world):
    """Constructor attempt count is independent of owned Env assignment/close."""
    if world is not None:
        audit = getattr(world, 'init_audit', {})
        outcome['Env'] = audit.get('environment_constructor_calls', 0)
        outcome['initialization_audit'] = dict(audit)
        outcome['owned_environment_attribute_assigned'] = hasattr(world, 'env')
        outcome['Env_counter_semantics'] = 'Attempted Gym constructor calls, not completed initialization proof'


def repository_pin(repo, row):
    relative = PurePosixPath(row['path'])
    if relative.is_absolute() or '..' in relative.parts or ':' in row['path'] or '\\' in row['path']:
        raise ValueError('Unsafe source pin')
    path = repo.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(repo) or sha(path) != row['sha256']:
        raise ValueError('Repository pin changed: '+row['path'])
    return path


def external_pin(row):
    path = Path(row['path'])
    if not path.is_absolute() or path != path.resolve() or sha(path) != row['sha256']:
        raise ValueError('Exact external file differs')
    return path


def preflight(repo, path, expected):
    if sha(path) != expected:
        raise ValueError('Exact plan bytes required')
    plan = read(path)
    if plan.get('status') != 'FROZEN_PROSPECTIVE' or plan.get('kind') != 'exercise_reference_v2':
        raise ValueError('No reviewed frozen exercise plan; DRAFT cannot execute')
    case=plan.get('case_id')
    if not isinstance(case,str) or not case or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in case):
        raise ValueError('One safe prospectively pinned case_id required')
    if repo != TASK or plan.get('repo') != str(TASK) or plan.get('output') != str(TASK/'outputs'/case):
        raise ValueError('Exact isolated task/output/case required')
    if plan.get('physical_gpu') != 0 or plan.get('gpu_uuid') != UUID or type(plan.get('seed')) is not int or plan['seed'] < 0:
        raise ValueError('Exact GPU0 and fresh declared seed required')
    if plan.get('mode') not in ('reference','qwen'): raise ValueError('Explicit reference/qwen mode required')
    if plan.get('clock_profile') != 'exercise_requested_0p1_measured_native_elapsed_v3':
        raise ValueError('Explicit r3 measured-native-clock profile required')
    if plan.get('floor_support_profile') != 'exercise_exact_rug_per_zone_floor_v4':
        raise ValueError('Explicit exact-rug per-zone floor profile required')
    floor_proof = plan.get('floor_cover_source', {})
    expected_floor_proof = {
        'scene_instance':'a4933b2f8873bfbcd73b5b57f42154e0ee722042ada63bd01a8dcdb2cfed93ed',
        'object_config':'2a0ed9836b74d4fed5bc8eb3da892e6258836ccf098a53723530a250570638cc',
        'metadata':'3686aac1c1219a502a446fbd6aa64bb5cf9a8830732e79fbd9db4b2c83ce0bf7'}
    if set(floor_proof) != set(expected_floor_proof):
        raise ValueError('Exact scene/config/category floor-cover source proof required')
    for name,digest in expected_floor_proof.items():
        if floor_proof[name].get('sha256') != digest:
            raise ValueError('Floor-cover source identity differs: '+name)
        external_pin(floor_proof[name])
    out = Path(plan['output'])
    if out.exists() or (GROUP/plan['case_id']/'native_child').exists():
        raise FileExistsError('Preserve an existing attempt')
    files = plan['source_files']
    pins = {row['path']:row['sha256'] for row in files}
    if len(pins) != len(files) or {name for name in pins if name.endswith('.py')} != SOURCES:
        raise ValueError('Exact executed Python closure required')
    for row in files:
        repository_pin(repo, row)
    copy_candidates = set((repo/'src/household_state_bench').glob('exercise_*.py'))
    copy_candidates.update((repo/'scripts').glob('run_exercise_*.py'))
    copy_candidates.update((repo/'benchmark/scenarios/home_exercise_v1').rglob('*.json'))
    copy_only = {file.relative_to(repo).as_posix() for file in copy_candidates} - set(pins)
    copies = plan['constructor_copy_only_sha256']
    if set(copies) != copy_only:
        raise ValueError('Old constructor snapshot-only input closure differs')
    for name, digest in copies.items():
        repository_pin(repo, dict(path=name, sha256=digest))
    review = read(repository_pin(repo, plan['source_review']))
    if review.get('status') != 'PASS' or review.get('scope') != 'exercise_reference_v2_source' or review.get('source_sha256') != {name:pins[name] for name in SOURCES}:
        raise ValueError('Independent component source review required')
    layout_path = repository_pin(repo, plan['layout'])
    layout_review = read(repository_pin(repo, plan['layout_review']))
    if layout_review.get('status') != 'PASS' or layout_review.get('layout_sha256') != plan['layout']['sha256']:
        raise ValueError('Single exact reviewed layout missing')
    candidate_review = read(repository_pin(repo, plan['candidate_review']))
    if plan['candidate_review']['sha256'] != '33e46295b3d5c323f32828cf83150fa918cb746eae6c29dfc75026d5888e1c33' or candidate_review.get('status') != 'PASS':
        raise ValueError('Independent provisional helper review missing')
    candidate_pins = candidate_review.get('runtime_source_closure_sha256', candidate_review.get('source_sha256'))
    expected_candidate_files = {'src/household_state_bench/'+name for name in (
        '__init__.py', 'native_mesh_frames.py', 'geometry_inspection.py', 'native_visual_candidate_v1.py')}
    if not isinstance(candidate_pins, dict) or set(candidate_pins) != expected_candidate_files or any(pins.get(name) != digest for name, digest in candidate_pins.items()):
        raise ValueError('Provisional helper review closure differs')
    inventory = read(repo/'assets/home_exercise_v1.json')
    if pins.get('assets/home_exercise_v1.json') != 'fdf0da2653593e85ca236717ebbf8cbdccb8b541f3c5dac051187e95dffecb57' or {row['id'] for row in inventory['assets']} != {'barbell', 'yoga_block', 'yoga_mat', 'hand_towel'}:
        raise ValueError('Four original props required')
    for row in inventory['assets']:
        for field, digest in (('mesh', 'mesh_sha256'), ('object_config', 'config_sha256')):
            if pins.get(row[field]) != row[digest]:
                raise ValueError('Original payload not pinned')
        if row['source_record'] not in pins:
            raise ValueError('Original source/license record missing')
        config = read(repo/row['object_config'])
        if any((repo/row['object_config']).parent.joinpath(config[key]).resolve() != (repo/row['mesh']).resolve() for key in ('render_asset', 'collision_asset')):
            raise ValueError('Original config dependency differs')
    motion = inventory['motion']
    if motion['sha256'] != 'e33ff74a85830b93988446937391e1fc4edddd1e2c82f63efada82736ef722e3' or pins.get(motion['path']) != motion['sha256']:
        raise ValueError('Original505-frame resource must remain pinned')
    external = plan['external_files']
    if len(external) != len(ROLES) or {row['role'] for row in external} != ROLES:
        raise ValueError('Exact external dataset/rig/manager/actor source closure required')
    role = {row['role']:row for row in external}
    for row in external:
        external_pin(row)
    if role['grasp_manager']['sha256'] != GRASP_SHA or role['agent_manager']['sha256'] != AGENTS_SHA or role['kinematic_relationship_manager']['sha256'] != KRM_SHA:
        raise ValueError('Installed manager contract differs')
    runtime_path = external_pin(plan['runtime'])
    runtime = read(runtime_path)
    if any(Path(runtime[key]).resolve() != Path(role[key]['path']) for key in ('dataset', 'humanoid_urdf', 'humanoid_motion')):
        raise ValueError('Runtime original inputs differ')
    with gzip.open(runtime['dataset'], 'rt', encoding='utf-8') as stream:
        episodes = json.load(stream)['episodes']
    source = [row for row in episodes if str(row.get('episode_id')) == '9502']
    if len(source) != 1 or (Path(runtime['scenes_dir'])/Path(source[0]['scene_dataset_config']).name).resolve() != Path(role['scene_config']['path']):
        raise ValueError('Exact known-house scaffold binding differs')
    proof = plan['descriptor_proof']
    if set(proof) != {'metadata', 'parent_launch'} or proof['metadata']['sha256'] != '2df58b6957c9fe7f1a2670cd39256ab25900b781ef54ae0f3c2fb45b070c5f61' or proof['parent_launch']['sha256'] != '7c1c84f7081027e29d07d3739b789b0856c7c224fb361b89fb296571f9e99a21':
        raise ValueError('Exact preserved descriptor evidence required')
    for row in proof.values():
        repository_pin(repo, row)
    receipt = read(repository_pin(repo, plan['seed_inventory']))
    if receipt.get('kind') != 'household_state_bench.seed_inventory' or receipt.get('status') != 'UNUSED_SEED_CONFIRMED' or type(receipt.get('candidate_seed')) is not int or receipt['candidate_seed'] != plan['seed'] or receipt.get('remote_inventory_completed') is not True or receipt.get('inventory_scope') != 'local_and_remote_owned_project_records':
        raise ValueError('Current global unused-seed proof required')
    for name in ('consumed_seeds', 'protected_seeds'):
        if not isinstance(receipt.get(name), list) or any(type(n) is not int for n in receipt[name]) or plan['seed'] in receipt[name]:
            raise ValueError('Consumed/protected seed or malformed inventory')
    if set(receipt.get('evidence', {})) != {'local', 'remote'}:
        raise ValueError('Both raw inventory links required')
    for row in receipt['evidence'].values():
        repository_pin(repo, row)
    return plan, runtime_path, layout_path, role


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--parent-control', required=True)
    parser.add_argument('--parent-lock-fd', type=int, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    plan, runtime, layout, roles = preflight(repo, args.plan, args.plan_sha256)
    if not args.execute or not __debug__ or not sys.platform.startswith('linux') or tuple(sys.version_info[:2]) != (3, 9):
        raise RuntimeError('Explicit reviewed Linux native3.9 execution required')
    parent = read(args.parent_control)
    control_path=Path(args.parent_control).resolve()
    declared=plan.get('parent',{})
    if (declared.get('pid')!=os.getppid() or declared.get('shared_gpu0_fd')!=args.parent_lock_fd
            or declared.get('shared_lock_path')!=str(SHARED/'outputs/operator_records/pro6000_gpu0.lock')
            or not isinstance(declared.get('contract_sha256'),str) or len(declared['contract_sha256'])!=64
            or parent.get('contract_sha256')!=declared['contract_sha256']):
        raise RuntimeError('Frozen owning-parent contract/FD binding differs')
    if (not control_path.is_relative_to(SHARED/'outputs/operator_records') or parent.get('status')!='RUNNING_CHILD'
            or parent.get('pid',parent.get('parent_pid'))!=os.getppid() or parent.get('plan_sha256')!=args.plan_sha256
            or parent.get('case_id')!=plan['case_id'] or parent.get('child_source_sha256')!=sha(__file__)
            or parent.get('shared_gpu0_fd',parent.get('inherited_lock_fd'))!=args.parent_lock_fd
            or parent.get('shared_lock_path',parent.get('shared_lock'))!=str(SHARED/'outputs/operator_records/pro6000_gpu0.lock')):
        raise RuntimeError('Exact live parent/case/source/sharedFD control required')
    if Path(sys.executable).resolve() != Path(NATIVE).resolve() or os.environ.get('CUDA_VISIBLE_DEVICES') != '0' or os.environ.get('LD_LIBRARY_PATH') != NATIVE_LIB or os.environ.get('PYTHONNOUSERSITE') != '1' or any(os.environ.get(key) for key in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONOPTIMIZE')):
        raise RuntimeError('Native GPU0 without overlay required')
    import fcntl
    a, b = os.fstat(args.parent_lock_fd), (SHARED/'outputs/operator_records/pro6000_gpu0.lock').stat()
    if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
        raise RuntimeError('Inherited shared lock differs')
    fcntl.flock(args.parent_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    records = GROUP/plan['case_id']/'native_child'; records.mkdir(parents=True, exist_ok=False)
    local = repo/'outputs/operator_records'; local.mkdir(parents=True, exist_ok=True)
    lock = (local/'pro6000_gpu0.lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    world = trial = None
    error = None
    outcome = dict(status='ERROR', pid=os.getpid(), parent_pid=os.getppid(), seed=plan['seed'],
        plan_sha256=args.plan_sha256, Env=0, model_calls=0, workflow_commits=0,
        manager_binding_version='task_code_semantics_v2',
        FRAME_BOUND=False, anchor_ready=False, native_ready=False, full_reference=False, mode=plan['mode'], case_id=plan['case_id'])
    try:
        reserved = read(SHARED/'outputs/operator_records/exercise_seeds'/(str(plan['seed'])+'_'+plan['case_id']+'.json'))
        if reserved.get('seed') != plan['seed'] or reserved.get('parent_pid') != os.getppid() or reserved.get('plan_sha256') != args.plan_sha256:
            raise RuntimeError('Exclusive global parent seed reservation missing')
        ledger = local/'exercise_seeds'; ledger.mkdir(exist_ok=True)
        with (ledger/(str(plan['seed'])+'_'+plan['case_id']+'.json')).open('x') as stream:
            json.dump(dict(seed=plan['seed'], pid=os.getpid(), parent_pid=os.getppid(), plan_sha256=args.plan_sha256,
                           status='RESERVED_BEFORE_ENV_NOT_INITIALIZATION_PROOF'), stream)
        uuid, free = [part.strip() for part in subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'], text=True).strip().split(',')]
        if uuid != UUID or int(free) < 4096:
            raise RuntimeError('GPU0 UUID/4GiB admission failed')
        snapshots = records/'source_snapshot'; snapshots.mkdir()
        for row in plan['source_files']:
            source = repository_pin(repo, row); target = snapshots/row['path']
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
        for name, digest in plan['constructor_copy_only_sha256'].items():
            source = repository_pin(repo, dict(path=name, sha256=digest)); target = snapshots/name
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
        write(records/'frozen_plan.json', plan)
        sys.path.insert(0, str(repo/'src'))
        from household_state_bench.native_mesh_frames import verify_loaded_descriptor_binding
        from household_state_bench.exercise_attachment_v2 import InstalledManagersV2
        from household_state_bench.exercise_world_v2 import ExerciseWorldV2
        from household_state_bench.exercise_reference_v2 import ExerciseReferenceV2
        loaded_api = {}
        for role, name in MODULE_ROLES.items():
            module = importlib.import_module(name)
            actual_path = Path(module.__file__).resolve()
            if actual_path != Path(roles[role]['path']).resolve() or sha(actual_path) != roles[role]['sha256']:
                raise RuntimeError('Loaded actor API source differs: '+role)
            loaded_api[role] = dict(module=name, path=str(actual_path), sha256=sha(actual_path))
        write(records/'loaded_actor_API.json', loaded_api)
        proof = plan['descriptor_proof']
        binding = verify_loaded_descriptor_binding(read(repo/proof['metadata']['path']), read(repo/proof['parent_launch']['path']))
        managers = InstalledManagersV2(roles['grasp_manager'], roles['agent_manager'], roles['kinematic_relationship_manager'],
            diagnostic_path=records/'installed_manager_code_comparison.json')
        write(records/'installed_manager_source_binding.json', managers.report)
        world = ExerciseWorldV2.__new__(ExerciseWorldV2)
        world.descriptor_binding=binding; world.execution_mode=plan['mode']; world.manager_contract=managers
        world.floor_cover_provenance=plan['floor_cover_source']
        world.__init__(repo, runtime, layout, Path(plan['output']), plan['seed'])
        outcome['Env'] = world.init_audit.get('environment_constructor_calls', 0)
        expected_actors = (
            sys.modules['habitat.articulated_agents.robots.spot_robot'].SpotRobot,
            sys.modules['habitat.articulated_agents.humanoids.kinematic_humanoid'].KinematicHumanoid)
        if any(type(world.actor(uid)) is not expected for uid, expected in enumerate(expected_actors)):
            raise RuntimeError('Named robot/human actual classes differ from the loaded pinned sources')
        write(records/'actual_all_manager_slots.json', [dict(uid=uid, slot=slot,
            class_module=type(manager).__module__, class_name=type(manager).__qualname__,
            ee_index=manager.ee_index, is_grasped=bool(manager.is_grasped), snap_idx=manager.snap_idx,
            marker=manager.snapped_marker_id) for uid, slot, manager in managers.slots(world.sim)])
        trial = ExerciseReferenceV2(world, private_policy=plan.get('private_policy','block_first'), max_seconds=plan.get('max_seconds',240))
        trial.robot_policy=plan['mode']
        if plan['mode']=='qwen':
            from household_state_bench.public_scene_qwen import PublicSceneQwenClient
            trial.qwen_client=PublicSceneQwenClient(plan['model_endpoint'],world.out/'qwen_model',max_tokens=192)
        outcome.update(trial.run())
        outcome['model_runs']=int(plan['mode']=='qwen');outcome['full_reference']=True
        outcome['FRAME_BOUND']=False;outcome['anchor_ready']=False;outcome['semantic_grip_validated']=False
        outcome['physical_contact_validated']=False
        outcome['model_calls']=0 if trial.qwen_client is None else trial.qwen_client.count
    except BaseException as caught:
        error = caught
        outcome.update(status='ERROR', error=repr(caught))
        if trial is not None:
            outcome['model_calls']=0 if trial.qwen_client is None else trial.qwen_client.count
        elif world is not None and hasattr(world,'sim') and hasattr(world,'capture_native'):
            try:
                from household_state_bench.exercise_recording_v2 import ExerciseRecorderV2
                protocol=read(repo/'benchmark/scenarios/home_exercise_v1/inference_protocol.json')
                recorder=ExerciseRecorderV2(world,protocol)
                try:
                    recorder.capture(robot_action='INITIALIZATION_ERROR',human_action='CURRENT',current_objects=[dict(id=k,position=list(o.translation),held_by=None) for k,o in world.items.items() if k!='yoga_mat'])
                finally: recorder.close()
                outcome['failure_clip_only']=True;outcome['complete_task_video']=False
            except BaseException as capture_error: outcome['failure_capture_error']=repr(capture_error)
    finally:
        try:
            try:
                if world is not None and hasattr(world,'sim'):
                    for uid,slot,manager in managers.slots(world.sim):
                        if manager.is_grasped and manager.snap_idx in [int(o.object_id) for o in world.items.values()]:
                            manager.desnap(force=True)
            finally:
                try:
                    if trial is not None and trial.recorder is not None:
                        trial.recorder.close()
                finally:
                    if trial is not None:
                        world.write('final_runtime_state.json', dict(tick=world.tick, FRAME_BOUND=False, semantic_grip=False, native_ready=False))
        except BaseException as caught:
            outcome.update(status='ERROR', cleanup_error=repr(caught))
            error = error or caught
        finally:
            try:
                record_initialization_attempt(outcome, world)
                if world is not None and hasattr(world, 'env'):
                    world.env.env.close()
                    outcome['owned_environment_closed'] = True
            except BaseException as caught:
                outcome.update(status='ERROR', close_error=repr(caught))
                error = error or caught
            finally:
                outcome['finished_unix'] = time.time()
                if world is not None and hasattr(world, 'tick'):
                    outcome['actual_native_steps'] = world.tick
                if world is not None and hasattr(world, 'component_static_failure_write_error'):
                    outcome['static_failure_record_error'] = world.component_static_failure_write_error
                write(records/'result.json', outcome)
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN); lock.close()
                os.close(args.parent_lock_fd)  # Shared inherited OFD is never LOCK_UN.
    if error is not None:
        raise error
    print(outcome['status'])


if __name__ == '__main__':
    main()
