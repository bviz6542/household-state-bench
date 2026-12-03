"""One explicit main-bound V5 Qwen worker; model ownership belongs to parent."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

SHARED = Path('/home/users/junwoojung/household-state-bench')
UUID = 'GPU-87736b57-143b-db07-62c0-3ab60b4165d8'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_main(repo, commit):
    """Untracked external assets/output are allowed; tracked edits never are."""
    def git(*argv):
        return subprocess.check_output(['git', '-C', str(repo), *argv], text=True).strip()
    if not isinstance(commit, str) or len(commit) != 40:
        raise ValueError('Exact main commit required')
    if git('rev-parse', 'HEAD') != commit or git('rev-parse', 'refs/remotes/origin/main') != commit:
        raise ValueError('Execution must be the exact synchronized main commit')
    if git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Tracked execution tree is dirty')


def seed_binding(plan, timeout=10.):
    """Parent publishes fresh reservation after Popen; no Env before it matches."""
    path = SHARED/'outputs/operator_records/three_task_seed_reservations'/(str(plan['seed'])+'.json')
    end = time.monotonic()+timeout
    while True:
        try:
            row = json.loads(path.read_text(encoding='utf-8'))
            break
        except (FileNotFoundError, json.JSONDecodeError):
            if not Path('/proc/'+str(os.getppid())).exists() or time.monotonic() >= end:
                raise RuntimeError('Live parent seed reservation missing')
            time.sleep(.02)
    if (row.get('seed') != plan['seed'] or row.get('task') != 'workspace'
            or row.get('parent_pid') != os.getppid() or row.get('native_pid') != os.getpid()
            or row.get('main_commit') != plan['main_commit']
            or not isinstance(row.get('group_plan_sha256'),str) or len(row['group_plan_sha256']) != 64):
        raise RuntimeError('Actual owned seed/parent/native/main binding differs')
    return dict(path=str(path), sha256=sha(path), parent_pid=os.getppid(), native_pid=os.getpid())


def world_type(variant='v5', reference=False):
    """Fixed opt-in binding; the historical V5 entry point stays V5."""
    if variant=='v5':
        from household_state_bench.workspace_qwen_v5 import QwenWorkspaceV5World
        return QwenWorkspaceV5World
    if variant=='v6':
        from household_state_bench.workspace_qwen_v6 import QwenWorkspaceV6World
        return QwenWorkspaceV6World
    if variant=='v7':
        if reference:
            from household_state_bench.workspace_dock_route_v7 import DockRouteReferenceWorld
            return DockRouteReferenceWorld
        from household_state_bench.workspace_qwen_v7 import QwenWorkspaceV7World
        return QwenWorkspaceV7World
    raise ValueError('Unknown explicit workspace variant')


def validate_variant(plan,variant):
    if variant not in ('v5','v6','v7'):
        raise ValueError('Unknown explicit workspace variant')
    if variant=='v6'and(plan.get('runtime_version')!='workspace_interdependent_anatomical_v6'
            or plan['controls'].get('version')!='workspace_interdependent_anatomical_v6'):
        raise ValueError('Explicit V6 world/plan binding required')
    if variant=='v7'and(plan.get('runtime_version')!='workspace_human_dock_route_v7b'
            or plan['controls'].get('version')!='workspace_human_dock_route_v7b'):
        raise ValueError('Explicit V7 world/plan binding required')
    if variant=='v5'and(plan.get('runtime_version','workspace_natural_carry_v5')!='workspace_natural_carry_v5'
            or plan.get('controls',{}).get('version')in('workspace_interdependent_anatomical_v6','workspace_human_dock_route_v7','workspace_human_dock_route_v7b')):
        raise ValueError('V5 entry cannot execute a V6 plan')


def main(*,variant='v5'):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan', required=True)
    ap.add_argument('--plan-sha256', required=True)
    ap.add_argument('--lock-fd', type=int, required=True)
    args = ap.parse_args()
    if sha(args.plan) != args.plan_sha256:
        raise ValueError('Frozen plan SHA differs')
    plan = json.loads(Path(args.plan).read_text(encoding='utf-8'))
    validate_variant(plan,variant)
    repo = Path(plan['repo']).resolve()
    if repo.parent != SHARED/'task_worktrees':
        raise ValueError('Exact execution repository must be in task_worktrees')
    check_main(repo, plan['main_commit'])
    if not (__debug__ and sys.platform.startswith('linux') and sys.version_info[:2] == (3, 9)):
        raise RuntimeError('Explicit Native3.9 required')
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '0'
            or any(os.environ.get(k) for k in ('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','PYTHONOPTIMIZE'))):
        raise RuntimeError('Clean Native3.9 GPU0 environment required')
    native = Path('/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python')
    if (Path(sys.executable).resolve() != native.resolve()
            or os.environ.get('LD_LIBRARY_PATH') != str(native.parent.parent/'lib')
            or os.environ.get('PYTHONNOUSERSITE') != '1'):
        raise RuntimeError('Pinned Native3.9 interpreter/libraries required')
    if plan.get('max_native_seconds') != 300 or plan.get('max_decisions') != 64:
        raise ValueError('Frozen '+variant.upper()+' 300-native-second/64-choice pilot required')
    import fcntl
    actual, expected = os.fstat(args.lock_fd), (SHARED/'outputs/operator_records/pro6000_gpu0.lock').stat()
    if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
        raise RuntimeError('Inherited GPU0 lock differs')
    fcntl.flock(args.lock_fd, fcntl.LOCK_EX|fcntl.LOCK_NB)
    uuid, free = map(str.strip, subprocess.check_output(['nvidia-smi','-i','0',
        '--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'], text=True).strip().split(','))
    if uuid != UUID or int(free) < 4096:
        raise RuntimeError('Physical GPU0 native admission failed')
    if sha(plan['runtime']) != plan['controls']['runtime_sha256']:
        raise ValueError('Runtime input differs')
    if plan['controls']['main_commit'] != plan['main_commit']:
        raise ValueError('World source provenance differs')
    for relative, digest in plan['controls']['source_sha256'].items():
        path = (repo/relative).resolve()
        if not path.is_relative_to(repo) or sha(path) != digest:
            raise ValueError('Frozen source differs: '+relative)
    if Path(plan['output']).exists() or Path(plan['worker_exit']).exists():
        raise ValueError('Fresh output and exit record required; no retry')
    if not Path(plan['output']).resolve().is_relative_to(repo/'outputs'):
        raise ValueError('Task-owned output required')
    if not Path(plan['worker_exit']).resolve().is_relative_to(SHARED/'outputs/operator_records'):
        raise ValueError('Operator-owned worker-exit record required')
    reservation = seed_binding(plan)
    sys.path.insert(0, str(repo/'src'))
    if variant in ('v6','v7'):
        # Same preserved native source paths used by the completed V6 reference.
        for relative in ('vendor/prototypes/family_travel_packing_v1/source',
                         'vendor/prototypes/dinner_preparation_v3/source'):
            sys.path.insert(0,str(repo/relative))
    from household_state_bench.workspace_transition_world import API_PINS
    installed = plan['controls']['installed_transition_sources']
    if set(installed) != set(API_PINS) or any(sha(installed[key]) != value for key,value in API_PINS.items()):
        raise ValueError('Pinned installed native controller sources differ')
    from household_state_bench.public_scene_qwen import PublicSceneQwenClient
    reference = variant=='v7' and plan.get('model_calls_planned')==0
    if reference and plan['model_endpoint']!='':
        raise ValueError('Reference must not attach a model endpoint')
    World=world_type(variant, reference=reference)
    world = World.__new__(World)
    outcome = dict(status='UNSCORED_RUNTIME_INTERRUPTION', pid=os.getpid(),
        parent_pid=os.getppid(), seed=plan['seed'], main_commit=plan['main_commit'],
        seed_reservation=reservation,
        model_calls=0, model_responses_received=0, owned_environment_closed=False,
        training=False, optimizer_steps=0)
    error = None
    try:
        world.__init__(repo, plan['runtime'], plan['output'], plan['seed'],
            plan.get('private_policy','prepare_first'), controls=plan['controls'])
        if not reference:
            world.robot_client = PublicSceneQwenClient(plan['model_endpoint'], world.out/'policy_transport', max_tokens=192)
        else:
            # The existing paused helper checks this NEW Dock endpoint chain
            # and restores the complete scene/controller state before motors.
            from run_workspace_interdependent_v6 import component
            title=world.VIEWER_TITLE
            try:
                component(world,'usb_dock')
            finally:
                world.VIEWER_TITLE=title
        world.run()
        if reference:
            from household_state_bench.workspace_dock_route_v7 import require_human_dock_coverage
            require_human_dock_coverage(world)
        outcome.update(status='TASK_COMPLETE' if world.runtime_terminal() else 'TASK_INCOMPLETE',
            success=world.runtime_terminal())
    except BaseException as failure:
        error = repr(failure)
        outcome['error'] = error
        world.error = error
        traceback.print_exc()
    finally:
        outcome.update(model_calls=getattr(world,'policy_requests',0),
            model_responses_received=len(getattr(world,'decisions',[])))
        if hasattr(world, 'env'):
            try:
                world.close()
                outcome['owned_environment_closed'] = True
            except BaseException as failure:
                outcome['cleanup_error'] = repr(failure)
                traceback.print_exc()
        target = Path(plan['worker_exit'])
        with target.open('x', encoding='utf-8') as stream:
            json.dump(outcome, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
    if error or not outcome['owned_environment_closed']:
        raise RuntimeError(error or 'Owned native closure missing')


if __name__ == '__main__':
    main()
