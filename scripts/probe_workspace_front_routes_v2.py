"""ROOT-controlled five fixed-frontpoint measurements; never a workspace run.

Imports native SDKs only inside the explicit CLI. The unchanged WorkspaceWorld
constructor creates the frozen layout and navmesh, including its two original
initial actor placements. The measured phase never moves an actor, fits a pose,
steps time, commits work, searches alternatives, or requests a model.
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys

SHARED = Path('/home/users/junwoojung/household-state-bench')
TASK = SHARED/'task_worktrees/workspace-front-routes-v2'
GROUP = SHARED/'outputs/operator_records/workspace_front_routes_v2'
UUID = 'GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
ORDER = ('prepare_laptop', 'install_keyboard', 'install_mouse', 'configure_laptop', 'typing')
TOLERANCE_M = .04
SELF = 'scripts/probe_workspace_front_routes_v2.py'
COPY_ONLY = {'src/household_state_bench/workspace_evidence.py',
             'src/household_state_bench/family_navigation.py', 'scripts/run_workspace_audit.py'}
SETTINGS = ('agent_height', 'agent_max_climb', 'agent_max_slope', 'agent_radius',
            'cell_height', 'cell_size', 'detail_sample_dist', 'detail_sample_max_error',
            'edge_max_error', 'edge_max_len', 'filter_ledge_spans',
            'filter_low_hanging_obstacles', 'filter_walkable_low_height_spans',
            'include_static_objects', 'region_merge_size', 'region_min_size', 'verts_per_poly')
EXTERNAL_ROLES = {'dataset', 'scene_dataset_config', 'humanoid_urdf', 'humanoid_motion',
                  'installed_humanoid_source_only', 'installed_reach_controller_source_only',
                  'mobile_manipulator', 'spot_robot', 'manipulator', 'articulated_agent_base'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def raw_number(value):
    value = float(value)
    return value if math.isfinite(value) else 'NaN' if math.isnan(value) else '+Infinity' if value > 0 else '-Infinity'


def point_record(values):
    values = [float(v) for v in values]
    if len(values) != 3:
        raise ValueError('Exactly three coordinates required')
    finite = [math.isfinite(v) for v in values]
    return dict(raw_xyz=[raw_number(v) for v in values], finite_xyz=finite,
                all_finite=all(finite), minimum=min(values) if all(finite) else None,
                maximum=max(values) if all(finite) else None)


def snap_gate(desired, snapped):
    d, s = point_record(desired), point_record(snapped)
    error = math.hypot(float(snapped[0])-float(desired[0]), float(snapped[2])-float(desired[2])) if d['all_finite'] and s['all_finite'] else None
    return dict(desired=d, snapped=s, xz_error_m=error, tolerance_m=TOLERANCE_M,
                gate_pass=error is not None and error <= TOLERANCE_M)


def declared_front(world, kind):
    # Literal duplicate of the unchanged route geometry, without route side effects.
    target = [float(v) for v in world.focus(kind, hypothetical=True)]
    station = min(world.centers, key=lambda k: math.hypot(target[0]-float(world.centers[k][0]),
                                                        target[2]-float(world.centers[k][2])))
    if float(world.transport_candidate['front_approach_dz_m']) != .625:
        raise ValueError('Original declared front offset changed')
    return target, station, [target[0], .18, float(world.centers[station][2])+.625]


def inspect_five(world, emit):
    """Fixed start, fixed order, one endpoint snap each; preserve all negatives."""
    pf = world.sim.pathfinder
    start = [float(v) for v in world.actor(1).base_pos]
    start_snap = [float(v) for v in pf.snap_point(world.mn.Vector3(start))]
    common = dict(actor='human', current_start=point_record(start),
                  fixed_start_snap=point_record(start_snap),
                  start_snap_calls=1, endpoint_snap_calls=0)
    rows = []
    for kind in ORDER:
        target, station, desired = declared_front(world, kind)
        row = dict(order=len(rows)+1, kind=kind, station=station, target=target,
                   path_status='NOT_ATTEMPTED', path_found=None, path_points=None,
                   geodesic_distance=None)
        # Save attempted desired before the native query; exceptions stay evidence.
        row['desired_before_call'] = point_record(desired)
        rows.append(row)
        emit(dict(common, rows=rows))
        snapped = [float(v) for v in pf.snap_point(world.mn.Vector3(desired))]
        common['endpoint_snap_calls'] += 1
        row.update(snap_gate(desired, snapped))
        emit(dict(common, rows=rows))  # Gate outcome is durable before any rejection.
        if not row['gate_pass']:
            row['path_status'] = 'NOT_ATTEMPTED_FRONT_SNAP_GATE'
        elif not common['current_start']['all_finite'] or not common['fixed_start_snap']['all_finite']:
            row['path_status'] = 'NOT_ATTEMPTED_NONFINITE_START'
        else:
            path = world.hs.ShortestPath()
            path.requested_start = world.mn.Vector3(start_snap)
            path.requested_end = world.mn.Vector3(snapped)
            row['requested_start'] = point_record(start_snap)
            row['requested_end'] = point_record(snapped)
            row['path_status'] = 'CALLING_FIND_PATH'
            emit(dict(common, rows=rows))
            row['path_found'] = bool(pf.find_path(path))
            row['path_status'] = 'PATH_FOUND' if row['path_found'] else 'NO_PATH'
            row['geodesic_distance'] = raw_number(path.geodesic_distance)
            row['path_points'] = [point_record(p) for p in path.points]
        emit(dict(common, rows=rows))
    return dict(common, rows=rows, all_five_pass=all(r.get('gate_pass') and r['path_found'] for r in rows))


def actor_state(world, uid):
    """Snapshot the two pinned actor roles without inventing a robot offset.

    The installed KinematicHumanoid owns offset_transform; SpotRobot does not.
    Human offset is mandatory. Robot root/base/joints/grasp remain mandatory.
    This only reads paused state and is not a controller or API fallback.
    """
    if uid not in (0, 1):
        raise ValueError('Only the two frozen WorkspaceWorld actor roles exist')
    a = world.actor(uid)
    manager = world.grasp(uid)
    result = dict(actor_role='SPOT_ROBOT' if uid == 0 else 'KINEMATIC_HUMANOID',
        actor_class=type(a).__module__ + '.' + type(a).__qualname__,
        joints=[float(v) for v in a.sim_obj.joint_positions],
        native_root=world.np.asarray(a.sim_obj.transformation).tolist(),
        base=world.np.asarray(a.base_transformation).tolist(),
        grasped=bool(manager.is_grasped),
        snap_idx=int(manager.snap_idx) if manager.snap_idx is not None else None)
    if uid == 1:
        result['offset'] = world.np.asarray(a.offset_transform).tolist()
        result['offset_applicability'] = 'REQUIRED_KINEMATIC_HUMANOID_OFFSET'
    else:
        result['offset'] = None
        result['offset_applicability'] = 'NOT_APPLICABLE_TO_PINNED_SPOT_ROBOT_ROLE'
    return result


def world_state(world):
    def transform(obj):
        return [[float(v) for v in row] for row in world.np.asarray(obj.transformation)]
    named = dict(world.desks, **world.items, **world.context)
    named['workspace_chair'] = world.chair
    for name in ('table_10', 'table_32', 'chair_33', 'chair_34', 'chair_35', 'chair_36'):
        named['hidden_original_'+name] = world.rom.get_object_by_handle(world.furniture[name]['handles'][0])
    actors = {str(uid): actor_state(world, uid) for uid in (0, 1)}
    return dict(native_time=float(world.sim.get_world_time()), tick=int(world.tick),
                objects={k:dict(native_id=int(o.object_id), transform=transform(o)) for k, o in named.items()},
                actors=actors, workflow=world.flow.snapshot(), events=world.events,
                work_samples=world.work_samples, pose_records=world.pose_records,
                jobs=world.jobs, frames=world.frames)


def require_invariant(before, after):
    # Normalize copies so mutable buffers cannot conceal a query-phase mutation.
    if before != after:
        raise RuntimeError('Read-only route queries changed native world/actors/workflow')


def is_c_backed_descriptor(descriptor):
    """Reject Python replacements; exact installed module bytes remain required."""
    name = type(descriptor).__name__
    if name in ('method_descriptor', 'wrapper_descriptor', 'getset_descriptor',
                'member_descriptor', 'instancemethod'):
        return not hasattr(descriptor, '__code__') and not hasattr(getattr(descriptor, '__func__', None), '__code__')
    if isinstance(descriptor, property):
        return descriptor.fget is not None and not hasattr(descriptor.fget, '__code__')
    return False


def sdk_preflight(expected):
    """Explicit native import, descriptor/file evidence, zero Env constructors."""
    report = dict(status='UNSUPPORTED_PRE_ENV', environment_constructor_calls=0,
                  actual_files=[], descriptors=[], errors=[])
    try:
        import habitat_sim as hs
        cls = hs.nav.PathFinder
        classes = {'PathFinder': cls, 'ShortestPath': hs.ShortestPath,
                   'NavMeshSettings': hs.NavMeshSettings}
        report['actual_classes'] = {k:dict(module=v.__module__, qualname=v.__qualname__,
            mro=[c.__module__+'.'+c.__qualname__ for c in v.__mro__]) for k, v in classes.items()}
        modules = {hs.__name__, hs.nav.__name__} | {c.__module__ for c in classes.values()}
        if set(expected) != modules:
            report['errors'].append('Exact SDK module pin set differs')
        for module in sorted(modules):
            loaded = sys.modules[module]
            p = Path(loaded.__file__).resolve()
            actual = dict(module=module, path=str(p), sha256=sha(p), size_bytes=p.stat().st_size)
            report['actual_files'].append(actual)
            pin = expected.get(module, {})
            if pin.get('path') != str(p) or pin.get('sha256') != actual['sha256']:
                report['errors'].append('SDK exact file differs: '+module)
        required = {'PathFinder': ('snap_point', 'find_path', 'save_nav_mesh'),
                    'ShortestPath': ('requested_start', 'requested_end', 'points', 'geodesic_distance')}
        for name, attrs in required.items():
            for attr in attrs:
                descriptor = inspect.getattr_static(classes[name], attr)
                report['descriptors'].append(dict(owner=name, attribute=attr,
                    descriptor_type=type(descriptor).__module__+'.'+type(descriptor).__qualname__,
                    descriptor_doc=getattr(descriptor, '__doc__', None),
                    c_backed_descriptor=is_c_backed_descriptor(descriptor)))
                if not is_c_backed_descriptor(descriptor):
                    raise TypeError('Required descriptor is not C-backed: '+name+'.'+attr)
        # Latest docs expose this property, but its absence is not a new gate on
        # the older SDK. Never try another API or pretend defaults were measured.
        try:
            descriptor = inspect.getattr_static(cls, 'nav_mesh_settings')
            report['optional_settings_property'] = dict(status='EXPOSED',
                descriptor_type=type(descriptor).__module__+'.'+type(descriptor).__qualname__)
        except AttributeError:
            report['optional_settings_property'] = dict(status='NOT_EXPOSED')
        if not report['errors']:
            report['status'] = 'SDK_DESCRIPTORS_AND_EXACT_FILES_PASS_NO_ENV'
    except Exception as error:
        report['errors'].append(repr(error))
    return report


def legacy_runner(repo):
    spec = importlib.util.spec_from_file_location('unchanged_workspace_runner', repo/'scripts/run_workspace_reference.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_plan(plan, repo, plan_sha):
    if plan.get('kind') != 'workspace_front_routes_probe_v2' or plan.get('status') != 'FROZEN_PROSPECTIVE':
        raise ValueError('ROOT frozen plan required')
    if repo != TASK or Path(plan['repo']).resolve() != repo:
        raise ValueError('Only the isolated owned task root is allowed')
    if type(plan.get('seed')) is not int or plan['seed'] < 0:
        raise ValueError('Exact fresh seed required')
    if Path(plan['output']).resolve() != repo/'outputs/workspace_front_routes_v2':
        raise ValueError('Unexpected output')
    if Path(plan['record_dir']).resolve() != GROUP/'native_child':
        raise ValueError('Unexpected child record directory')
    old = legacy_runner(repo)
    source_review = plan['workspace_source_review']
    old.full_reference_gate(source_review['path'], source_review['sha256'], repo)
    pins = plan['source_sha256']
    if set(pins) != old.FULL_REVIEW_SOURCES | {SELF}:
        raise ValueError('Exactly unchanged17 plus this child required')
    review = plan['probe_source_review']
    if sha(review['path']) != review['sha256']:
        raise ValueError('Probe review bytes differ')
    reviewed = load(review['path'])
    if reviewed.get('status') != 'PASS' or reviewed.get('scope') != 'workspace_front_routes_source_only' or reviewed.get('source_sha256') != pins:
        raise ValueError('Independent probe source review required')
    for rel, digest in pins.items():
        p = (repo/rel).resolve()
        if not p.is_relative_to(repo) or sha(p) != digest:
            raise ValueError('Exact source changed: '+rel)
    copies = plan['constructor_snapshot_only_sha256']
    if set(copies) != COPY_ONLY:
        raise ValueError('Constructor copy-only input closure differs')
    for rel, digest in copies.items():
        if sha(repo/rel) != digest:
            raise ValueError('Constructor snapshot input differs: '+rel)
    if sha(plan['runtime']['path']) != plan['runtime']['sha256']:
        raise ValueError('Runtime bytes differ')
    external = plan['required_external_exact_bytes']
    if {row['role'] for row in external} != EXTERNAL_ROLES or len(external) != len(EXTERNAL_ROLES):
        raise ValueError('Exact ten external source/data pins required')
    for row in external:
        if sha(row['path']) != row['sha256']:
            raise ValueError('External exact file differs: '+row['role'])
    seed = plan['seed_inventory']
    old.seed_gate(seed['path'], seed['sha256'], plan['seed'], repo)
    reserved = load(SHARED/'outputs/operator_records/workspace_seeds'/(str(plan['seed'])+'.json'))
    if reserved.get('seed') != plan['seed'] or reserved.get('parent_pid') != os.getppid() or reserved.get('plan_sha256') != plan_sha:
        raise ValueError('Parent global exclusive seed reservation required')
    return old


def initialize_unchanged_world(world, repo, runtime, out, seed, outcome):
    outcome['workspace_constructor_calls'] = 1
    outcome['constructor_initial_actor_placements'] = 'CONSTRUCTOR_IN_PROGRESS_PLACEMENTS_UNCONFIRMED'
    try:
        world.__init__(repo, runtime, out, seed, 'prepare_first', 180., 'original')
    except BaseException:
        # The constructor may already have placed actors before a later failure.
        outcome['constructor_initial_actor_placements'] = 'UNKNOWN_CONSTRUCTOR_DID_NOT_RETURN'
        raise
    outcome['constructor_initial_actor_placements'] = 'SOURCE_CONSTRUCTOR_PATH_COMPLETED_INITIAL_PLACEMENTS_OCCURRED'


def main():
    if not __debug__:
        raise RuntimeError('Optimized execution is forbidden')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--parent-control', required=True)
    parser.add_argument('--parent-lock-fd', type=int, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if Path(args.plan).resolve() != GROUP/'prospective_plan.json' or sha(args.plan) != args.plan_sha256:
        raise ValueError('Exact ROOT plan path/hash required')
    plan = load(args.plan)
    verify_plan(plan, repo, args.plan_sha256)
    parent = load(args.parent_control)
    if (Path(args.parent_control).resolve() != GROUP/'parent_control.json' or parent.get('parent_pid') != os.getppid()
            or parent.get('plan_sha256') != args.plan_sha256 or parent.get('status') != 'RUNNING_CHILD'
            or parent.get('child_source_sha256') != sha(__file__)):
        raise ValueError('Exact live parent control required')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0' or any(os.environ.get(k) for k in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONOPTIMIZE')):
        raise RuntimeError('Physical GPU0 native environment without overlay required')
    import fcntl
    shared_lock = SHARED/'outputs/operator_records/pro6000_gpu0.lock'
    a, b = os.fstat(args.parent_lock_fd), shared_lock.stat()
    if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
        raise RuntimeError('Inherited FD is not the shared global GPU lock')
    fcntl.flock(args.parent_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    local_dir = repo/'outputs/operator_records'
    local_dir.mkdir(parents=True, exist_ok=True)
    lock = (local_dir/'pro6000_gpu0.lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    world = None
    records = Path(plan['record_dir'])
    records.mkdir(parents=True, exist_ok=False)
    outcome = dict(status='ERROR', plan_sha256=args.plan_sha256, pid=os.getpid(), parent_pid=os.getppid(),
                   workspace_constructor_calls=0, environment_constructor_calls=0,
                   model_calls=0, query_phase_explicit_step_calls=0, pose_fits=0,
                   constructor_initial_actor_placements='NOT_REACHED',
                   authority='ROUTE_GEOMETRY_DIAGNOSTIC_ONLY_NOT_TASK_OR_POSE_SUCCESS', native_ready=False,
                   old_world_result_scope='WorkspaceWorld.close writes SETUP_ONLY bookkeeping; this diagnostic result alone describes the route measurements, never task success.')
    try:
        out = Path(plan['output'])
        if out.exists():
            raise FileExistsError('Preserve old output; no replay')
        uuid, free = [v.strip() for v in subprocess.check_output(['nvidia-smi', '-i', '0',
            '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'], text=True).strip().split(',')]
        if uuid != UUID or int(free) < 4096:
            raise RuntimeError('Physical GPU0 UUID/4GiB admission failed')
        # Exclusive task ledger complements the parent's exclusive global ledger.
        seeds = local_dir/'workspace_seeds'; seeds.mkdir(exist_ok=True)
        with (seeds/(str(plan['seed'])+'.json')).open('x') as stream:
            json.dump(dict(seed=plan['seed'], pid=os.getpid(), parent_pid=os.getppid(),
                           plan_sha256=args.plan_sha256, status='RESERVED_BEFORE_ENV_NOT_INIT_PROOF'), stream)
        sdk = sdk_preflight(plan['native_sdk_files'])
        write(records/'sdk_preflight.json', sdk)
        if sdk['status'] != 'SDK_DESCRIPTORS_AND_EXACT_FILES_PASS_NO_ENV':
            outcome['status'] = 'UNSUPPORTED_PRE_ENV'
            raise RuntimeError('Required exact SDK descriptors/files unavailable before Env')
        sys.path.insert(0, str(repo/'src'))
        from household_state_bench.workspace_native import WorkspaceWorld
        world = WorkspaceWorld.__new__(WorkspaceWorld)
        initialize_unchanged_world(world, repo, plan['runtime']['path'], out, plan['seed'], outcome)
        before = json.loads(json.dumps(world_state(world), allow_nan=False))
        write(records/'before.json', before)
        pf = world.sim.pathfinder
        import habitat_sim as hs
        if not isinstance(pf, hs.nav.PathFinder):
            raise RuntimeError('Runtime PathFinder is not the preflight measured SDK class')
        overrides = dict(agent_radius=.25, agent_height=1.5, agent_max_climb=.20, include_static_objects=True)
        settings_record = dict(source_declared_constructor_overrides=overrides,
            constructor_source_sha256=plan['source_sha256']['src/household_state_bench/workspace_native.py'],
            complete_runtime_settings_reconstruction_claimed=False, actual_fields={}, override_disagreements=[])
        if sdk['optional_settings_property']['status'] == 'EXPOSED':
            try:
                settings = pf.nav_mesh_settings
                settings_record['runtime_property_status'] = 'EXPOSED' if settings is not None else 'EXPOSED_BUT_NONE'
            except Exception as error:
                settings = None
                settings_record.update(runtime_property_status='READ_ERROR', error=repr(error))
            if settings is not None:
                for key in SETTINGS:
                    try:
                        inspect.getattr_static(type(settings), key)
                    except AttributeError:
                        settings_record['actual_fields'][key] = dict(status='NOT_EXPOSED')
                        continue
                    try:
                        value = getattr(settings, key)
                        settings_record['actual_fields'][key] = dict(status='MEASURED', value=raw_number(value) if type(value) is not bool else value)
                    except Exception as error:
                        settings_record['actual_fields'][key] = dict(status='READ_ERROR', error=repr(error))
                for key, expected in overrides.items():
                    row = settings_record['actual_fields'][key]
                    if row['status'] == 'MEASURED' and (row['value'] != expected if type(expected) is bool
                            else not isinstance(row['value'], (int, float)) or abs(row['value']-expected) > 1e-6):
                        settings_record['override_disagreements'].append(key)
        else:
            settings_record['runtime_property_status'] = 'NOT_EXPOSED'
        write(records/'navmesh_settings.json', settings_record)
        mesh = records/'recomputed_layout.navmesh'
        saved = bool(pf.save_nav_mesh(str(mesh)))  # Exactly one export; no alternate API.
        write(records/'navmesh_export.json', dict(save_calls=1, returned=saved,
            path=str(mesh), sha256=sha(mesh) if mesh.is_file() else None,
            size_bytes=mesh.stat().st_size if mesh.is_file() else None))
        if not saved or not mesh.is_file():
            raise RuntimeError('Exact custom-layout navmesh export failed')
        measurements = inspect_five(world, lambda value: write(records/'routes.json', value))
        outcome['status'] = 'COMPLETE_ALL_FIVE_POINTS_PASS' if measurements['all_five_pass'] else 'COMPLETE_WITH_BLOCKED_POINTS'
        outcome['geometry_result'] = outcome['status']
        outcome['task_success'] = False
        if settings_record['override_disagreements']:
            outcome['status'] = 'ERROR'
            raise RuntimeError('Exposed settings disagree with fixed constructor overrides; all five raw queries preserved')
    except BaseException as error:
        outcome['error'] = repr(error)
        if world is not None:
            world.error = repr(error)
        raise
    finally:
        try:
            try:
                if world is not None:
                    outcome['environment_constructor_calls'] = getattr(world, 'init_audit', {}).get('environment_constructor_calls', 0)
                if world is not None and hasattr(world, 'sim'):
                    after = json.loads(json.dumps(world_state(world), allow_nan=False))
                    write(records/'after.json', after)
                    if 'before' in locals():
                        outcome['query_phase_unchanged'] = before == after
                        require_invariant(before, after)
            except BaseException as error:
                outcome.update(status='ERROR', invariant_or_partial_snapshot_error=repr(error))
                raise
            finally:
                # Snapshot/invariance failures must never skip owned environment close.
                if world is not None and hasattr(world, 'env'):
                    try:
                        world.close(setup_only=True)
                        outcome['owned_environment_closed'] = True
                    except BaseException as error:
                        outcome.update(status='ERROR', close_error=repr(error))
                        raise
                    finally:
                        # WorkspaceWorld.close closes env.env in its own finally.
                        outcome['close_attempted'] = True
        finally:
            write(records/'result.json', outcome)
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN); lock.close()
            # Never LOCK_UN the inherited shared OFD; parent also owns it.
            os.close(args.parent_lock_fd)


if __name__ == '__main__':
    main()
