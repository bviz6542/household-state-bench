"""DRAFT one-file PathFinder reader, never a scene or workspace execution.

A separately reviewed ROOT parent and fixed-file plan are required. Official
API documentation is a design reference, not installed-method evidence. Native
SDK imports and the one reader operation occur only inside the explicit CLI.
"""
import argparse
import hashlib
import inspect
import json
import math
import numbers
import os
from pathlib import Path
import sys
import time

SHARED = Path('/home/users/junwoojung/household-state-bench')
TASK = SHARED/'task_worktrees/workspace-navmesh-reader-v1'
GROUP = SHARED/'outputs/operator_records/workspace_navmesh_reader_v1'
OUT = TASK/'outputs/workspace_navmesh_reader_v1'
SELF = 'scripts/read_workspace_saved_navmesh_geometry_v1.py'
INPUT = SHARED/'outputs/operator_records/workspace_front_routes_v2/native_child/recomputed_layout.navmesh'
INPUT_SHA = '62bdf24b644cd40e9be655d362353760e1319081d0dfd09ce728af9ce80f727f'
INPUT_BYTES = 26484
NATIVE = '/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python'
NATIVE_LIB = '/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/lib'
UUID = 'GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
SDK_BASE = '/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/lib/python3.9/site-packages/habitat_sim-0.3.3-py3.9-linux-x86_64.egg/habitat_sim/'
SDK_FILES = {
    'habitat_sim': dict(path=SDK_BASE+'__init__.py', sha256='f014ad277154612c4cb47b1fa814a6fcd23e1012f143e8c2e9aafe3f4042441c'),
    'habitat_sim.nav': dict(path=SDK_BASE+'nav/__init__.py', sha256='6d82519a113f6df8bd1cb31ef97d594b13d462e0de242871bd4884f56459a359'),
    'habitat_sim._ext.habitat_sim_bindings': dict(path=SDK_BASE+'_ext/habitat_sim_bindings.cpython-39-x86_64-linux-gnu.so', sha256='169ff2913f007a2100ba12c68403e5b7c7045c384ff9eb844d3e25c68cf4b585'),
}
METHODS = ('__init__', 'load_nav_mesh', 'build_navmesh_vertices', 'build_navmesh_vertex_indices')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def require_frozen(plan):
    if plan.get('kind') != 'workspace_saved_navmesh_geometry_v1' or plan.get('status') != 'FROZEN_PROSPECTIVE':
        raise ValueError('Separate reviewed fixed-file plan required; DRAFT cannot execute')
    if 'seed' not in plan or plan['seed'] is not None:
        raise ValueError('This reader has no episode or RNG seed')


def geometry_packet(vertices, indices):
    """Copy exact geometry; reject malformed data without repair or sampling."""
    points = []
    for vertex in vertices:
        row = list(vertex)
        if len(row) != 3 or any(isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(float(v)) for v in row):
            raise ValueError('Three finite numeric coordinates per vertex required')
        points.append([float(v) for v in row])
    if not points:
        raise ValueError('No triangulated navmesh vertices')
    triangles = []
    for value in indices:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or not 0 <= int(value) < len(points):
            raise ValueError('Integer triangle index outside actual vertex array')
        triangles.append(int(value))
    if not triangles or len(triangles) % 3:
        raise ValueError('Nonempty complete triangle index triples required')
    return dict(vertices=points, indices=triangles, vertex_count=len(points),
                triangle_count=len(triangles)//3,
                bounds_min=[min(p[i] for p in points) for i in range(3)],
                bounds_max=[max(p[i] for p in points) for i in range(3)],
                islands='ALL_DEFAULT_MINUS_ONE', source_coordinates_preserved=True,
                geometry_repair_or_resampling=False)


def pinned_document(link, expected_path):
    if link.get('path') != str(expected_path) or sha(expected_path) != link.get('sha256'):
        raise ValueError('Exact reviewed document path/bytes required')
    return load(expected_path)


def preflight(plan_path, digest):
    if Path(__file__).resolve().parents[1] != TASK or Path(plan_path).resolve() != GROUP/'prospective_plan.json' or sha(plan_path) != digest:
        raise ValueError('Exact isolated reader root and plan required')
    plan = load(plan_path)
    require_frozen(plan)
    if plan.get('input') != dict(path=str(INPUT), sha256=INPUT_SHA, size_bytes=INPUT_BYTES) or plan.get('output') != str(OUT):
        raise ValueError('Only the one preserved navmesh and fresh reader output allowed')
    if plan.get('native_sdk_files') != SDK_FILES or plan.get('source_sha256') != {SELF: sha(__file__)}:
        raise ValueError('Exact single-source/installedSDK3 closure required')
    review = pinned_document(plan['source_review'], GROUP/'source_review.json')
    if review.get('status') != 'PASS' or review.get('scope') != 'workspace_saved_navmesh_geometry_source_only' or review.get('source_sha256') != plan['source_sha256']:
        raise ValueError('Independent exact reader source approval missing')
    for value in plan['parent_controls'].values():
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Reviewed parent/contract byte pins required')
    if set(plan['parent_controls']) != {'operator_sha256', 'contract_sha256'}:
        raise ValueError('Explicit parent source/contract pins required')
    if OUT.exists() or INPUT.stat().st_size != INPUT_BYTES or sha(INPUT) != INPUT_SHA:
        raise ValueError('Preserve old output/input; no alternate navmesh or retry')
    for row in SDK_FILES.values():
        if sha(row['path']) != row['sha256']:
            raise ValueError('Installed SDK file differs before import')
    return plan


def sdk_class(report):
    """Source-only authoring cannot call this: actual native proof is future."""
    import habitat_sim as hs
    cls = hs.nav.PathFinder
    extension = sys.modules.get('habitat_sim._ext.habitat_sim_bindings')
    if extension is None or cls is not extension.PathFinder or cls.__module__ != extension.__name__ or cls.__qualname__ != 'PathFinder':
        raise RuntimeError('Actual SDK-owned PathFinder class unavailable')
    report['actual_class'] = dict(module=cls.__module__, qualname=cls.__qualname__,
        mro=[c.__module__+'.'+c.__qualname__ for c in cls.__mro__])
    for name, pin in SDK_FILES.items():
        module = sys.modules.get(name)
        path = Path(module.__file__).resolve() if module is not None else None
        row = dict(module=name, path=None if path is None else str(path), sha256=None if path is None else sha(path))
        report['actual_files'].append(row)
        if row['path'] != pin['path'] or row['sha256'] != pin['sha256']:
            raise RuntimeError('Loaded SDK exact file differs: '+name)
    for name in METHODS:
        descriptor = inspect.getattr_static(cls, name)
        c_backed = type(descriptor).__name__ in ('instancemethod', 'method_descriptor', 'wrapper_descriptor') and not hasattr(descriptor, '__code__') and not hasattr(getattr(descriptor, '__func__', None), '__code__')
        report['descriptors'].append(dict(method=name, type=type(descriptor).__module__+'.'+type(descriptor).__qualname__,
            doc=getattr(descriptor, '__doc__', None), c_backed=c_backed))
        if not c_backed:
            raise RuntimeError('Missing genuine installed reader descriptor: '+name)
    report['status'] = 'EXACT_LOADED_FILES_CLASS_AND_REQUIRED_DESCRIPTORS_PASS'
    return cls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--parent-control', required=True)
    parser.add_argument('--parent-lock-fd', type=int, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute or not __debug__ or not sys.platform.startswith('linux') or tuple(sys.version_info[:2]) != (3, 9):
        raise RuntimeError('Explicit reviewed Linux native3.9 reader required')
    if Path(sys.executable).resolve() != Path(NATIVE).resolve() or os.environ.get('CUDA_VISIBLE_DEVICES') != '0' or os.environ.get('LD_LIBRARY_PATH') != NATIVE_LIB or os.environ.get('PYTHONNOUSERSITE') != '1' or any(os.environ.get(k) for k in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONOPTIMIZE')):
        raise RuntimeError('Native environment without overlays required')
    plan = preflight(args.plan, args.plan_sha256)
    parent = load(args.parent_control)
    resource = parent.get('resource_gate', {})
    if (Path(args.parent_control).resolve() != GROUP/'parent_control.json' or parent.get('status') != 'RUNNING_CHILD'
            or parent.get('parent_pid') != os.getppid() or parent.get('plan_sha256') != args.plan_sha256
            or parent.get('child_source_sha256') != sha(__file__) or parent.get('parent_controls') != plan['parent_controls']
            or resource.get('gpu_uuid') != UUID or type(resource.get('free_MiB')) is not int or resource['free_MiB'] < 4096
            or resource.get('matching_owned_jobs') != []):
        raise RuntimeError('Live reviewed parent with actual UUID/owner/resource gate required')
    import fcntl
    lock_path = SHARED/'outputs/operator_records/pro6000_gpu0.lock'
    inherited, current = os.fstat(args.parent_lock_fd), lock_path.stat()
    if (inherited.st_dev, inherited.st_ino) != (current.st_dev, current.st_ino):
        raise RuntimeError('Inherited global lease FD differs')
    fcntl.flock(args.parent_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    OUT.mkdir(parents=True, exist_ok=False)
    result = dict(status='ERROR', pid=os.getpid(), parent_pid=os.getppid(), plan_sha256=args.plan_sha256,
        input_before=None, input_after=None,
        pathfinder_constructor_attempts=0, pathfinder_constructor_returned=False,
        load_calls=0, vertices_calls=0, indices_calls=0, explicit_RNG_seed_calls=0,
        Env_Simulator_renderer_scene_constructor_calls=0, snap_path_search_or_step_calls=0,
        model_calls=0, native_ready=False, task_success=False,
        authority='SAVED_NAVMESH_GEOMETRY_ONLY_NOT_FAILURE_CAUSE_OR_NEW_SCENE_EVIDENCE')
    sdk = dict(status='UNSUPPORTED_SDK', actual_files=[], descriptors=[])
    finder = failure = None
    try:
        result['input_before'] = dict(sha256=sha(INPUT), size_bytes=INPUT.stat().st_size)
        if result['input_before'] != dict(sha256=INPUT_SHA, size_bytes=INPUT_BYTES):
            raise RuntimeError('Input changed after admission and before SDK import')
        cls = sdk_class(sdk)
        write_new(OUT/'sdk_reader_contract.json', sdk)
        result['pathfinder_constructor_attempts'] = 1
        finder = cls()
        result['pathfinder_constructor_returned'] = True
        result['load_calls'] = 1
        if finder.load_nav_mesh(str(INPUT)) is not True:
            raise RuntimeError('One fixed navmesh load failed; no alternate file')
        result['vertices_calls'] = 1
        vertices = finder.build_navmesh_vertices()
        result['indices_calls'] = 1
        indices = finder.build_navmesh_vertex_indices()
        geometry = geometry_packet(vertices, indices)
        geometry.update(input=plan['input'], plan_sha256=args.plan_sha256, native_ready=False,
                        authority='Stored triangulation only; no new query/radius/scene reconstruction')
        write_new(OUT/'navmesh_geometry.json', geometry)
        result.update(status='SAVED_NAVMESH_GEOMETRY_READ', vertex_count=geometry['vertex_count'],
                      triangle_count=geometry['triangle_count'])
    except BaseException as error:
        result['error'] = repr(error)
        sdk['error'] = repr(error)
        failure = error
    finally:
        finder = None  # No undocumented close/renderer call; owned process exit is separate proof.
        try:
            result['input_after'] = dict(sha256=sha(INPUT), size_bytes=INPUT.stat().st_size)
            result['input_bytes_unchanged'] = result['input_after'] == result['input_before'] == dict(sha256=INPUT_SHA, size_bytes=INPUT_BYTES)
            if not result['input_bytes_unchanged']:
                result['status'] = 'ERROR_INPUT_CHANGED'
                failure = failure or RuntimeError('Fixed input bytes changed during the reader')
        except BaseException as error:
            result.update(status='ERROR_INPUT_AFTER_UNAVAILABLE', input_after_error=repr(error))
            failure = failure or error
        try:
            if not (OUT/'sdk_reader_contract.json').exists():
                write_new(OUT/'sdk_reader_contract.json', sdk)
            result['finished_unix'] = time.time()
            write_new(OUT/'result.json', result)
        finally:
            os.close(args.parent_lock_fd)  # Close only; the parent retains the same shared OFD.
    if failure is not None:
        raise failure


if __name__ == '__main__':
    main()
