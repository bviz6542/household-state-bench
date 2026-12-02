"""Small exact-input gate for the new care-task runtime, not the old strict probe."""
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys

from .hygiene_reference_plan import REFERENCE_SOURCES, _external_inputs
from .hygiene_provisional_layout import DATA_FILES, META_SHA, LAUNCH_SHA, PREDICATE_SHA
from .hygiene_workflow import POLICIES
from .hygiene_task_driver import MOTOR_PROFILE
from .hygiene_task_world import CLOCK_PROFILE,CAMERA_PROFILE
from .hygiene_human_reach_v5 import HUMAN_REACH_PROFILE

GPU_UUID='GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
PROFILE='hygiene_task_geometry_hypothesis_v1'
SOURCES=set(REFERENCE_SOURCES)|DATA_FILES|{
 'src/household_state_bench/hygiene_spatial_access_v1.py','src/household_state_bench/hygiene_access_prefix_v1.py','scripts/run_hygiene_access_probe_v1.py',
 'scripts/run_hygiene_task_v1.py','src/household_state_bench/hygiene_task_world.py',
 'src/household_state_bench/hygiene_task_driver.py','src/household_state_bench/hygiene_task_plan.py',
 'src/household_state_bench/hygiene_provisional_layout.py','src/household_state_bench/native_visual_candidate_v1.py',
 'src/household_state_bench/hygiene_control_pose.py',
 'src/household_state_bench/hygiene_standing_care.py',
 'src/household_state_bench/hygiene_robot_ik.py',
 'src/household_state_bench/hygiene_human_reach_v5.py','src/household_state_bench/hygiene_task_visuals.py','src/household_state_bench/hygiene_actor_routes.py','src/household_state_bench/workspace_transitions.py',
 'src/household_state_bench/public_scene_qwen.py','src/household_state_bench/family_qwen_policy.py'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def pinned(row):
    if not isinstance(row,dict) or set(row)!={'path','sha256'} or sha(row['path'])!=row['sha256']:raise ValueError('Exact path/raw SHA required')
    return read(row['path'])


def validate(repo,plan_path,digest):
    repo=Path(repo).resolve()
    if sha(plan_path)!=digest:raise ValueError('Frozen case-plan raw SHA differs')
    p=read(plan_path)
    if p.get('kind')!='hygiene_task_runtime_v1' or p.get('profile')!=PROFILE:raise ValueError('Explicit new task-local runtime profile required')
    if p.get('motor_profile')!=MOTOR_PROFILE:raise ValueError('Explicit current-actor-aware motor profile required')
    if p.get('clock_profile')!=CLOCK_PROFILE:raise ValueError('Explicit measured-native-interval v3 clock profile required')
    if p.get('human_reach_profile')!=HUMAN_REACH_PROFILE:raise ValueError('Explicit native authored reach seed and transition envelope v5 required')
    if p.get('camera_profile')!=CAMERA_PROFILE:raise ValueError('Both arms require explicit current-geometry camera selection v4')
    if p.get('mode') not in ('reference','qwen') or p.get('physical_gpu')!=0 or p.get('gpu_uuid')!=GPU_UUID:raise ValueError('Mode / physical GPU0 UUID differs')
    if p.get('private_policy') not in POLICIES or p.get('observation_condition') not in ('identity_captioned','raw_vision'):raise ValueError('Frozen human policy/current-only observation condition required')
    for key in ('seed','control_budget','model_choice_budget'):
        if type(p.get(key)) is not int or p[key]< (0 if key=='seed' else 1):raise ValueError('Explicit nonnegative seed and positive resource budgets required')
    if p['control_budget']>12000 or p['model_choice_budget']>128:raise ValueError('Resource budget exceeds source cap')
    if p['mode']=='qwen' and not isinstance(p.get('model_endpoint'),str):raise ValueError('Owned local model endpoint required')
    pins=p.get('source_sha256',{})
    if not SOURCES<=set(pins):raise ValueError('Complete care-task source/data closure missing: '+str(sorted(SOURCES-set(pins))))
    for rel,d in pins.items():
        part=PurePosixPath(rel)
        if part.is_absolute() or '..' in part.parts or ':' in rel or chr(92) in rel:raise ValueError('Repository-relative source path required')
        path=(repo/rel).resolve()
        if not path.is_relative_to(repo) or sha(path)!=d:raise ValueError('Exact source bytes differ: '+rel)
    runtime=pinned(p['runtime']);layout=pinned(p['layout'])
    if Path(p['layout']['path']).resolve()!=repo/'benchmark/scenarios/after_work_hygiene_v1/layout_candidate_v2.json' or layout.get('candidate_id')!='hygiene_source_fixture_mounts_v2':raise ValueError('Original candidatev2 required without stage relabelling')
    if p['layout']['sha256']!=pins['benchmark/scenarios/after_work_hygiene_v1/layout_candidate_v2.json']:raise ValueError('Frozen source layout/raw layout differ')
    for key,expected in (('metadata',META_SHA),('parent_launch',LAUNCH_SHA)):
        pinned(p['descriptor_proof'][key])
        if p['descriptor_proof'][key]['sha256']!=expected:raise ValueError('Existing exact SDK descriptor source evidence differs')
    if p['predicate_source']['sha256']!=PREDICATE_SHA or sha(p['predicate_source']['path'])!=PREDICATE_SHA:raise ValueError('Literal support predicate source differs')
    # Reuse only the old pure external file/asset validation, never its strict
    # layout/FRAME_BOUND/gesture-PASS authority.
    old=dict(p,runtime=p['runtime']['path'],runtime_sha256=p['runtime']['sha256'])
    external=_external_inputs(repo,old,layout)
    out=Path(p['output']).resolve()
    if not isinstance(p.get('case_id'),str) or not p['case_id'] or Path(p['case_id']).name!=p['case_id'] or p['case_id'] in ('.','..'):raise ValueError('One literal case-directory name required')
    if out!=repo/'outputs'/p['case_id'] or out.exists():raise FileExistsError('Fresh exclusively owned task outputs/case_id required')
    parent=p.get('parent',{})
    if type(parent.get('pid')) is not int or parent['pid']<=1 or type(parent.get('shared_gpu0_fd')) is not int or parent['shared_gpu0_fd']<3:raise ValueError('ROOT live parent PID and inherited OFD required')
    if sha(p['contract']['path'])!=parent.get('contract_sha256') or p['contract']['sha256']!=parent['contract_sha256']:raise ValueError('Exact ROOT main-manifest contract required')
    return p,external


def verify_parent(p,control_path,plan_path,plan_sha):
    """Use ROOT's already held OFD. Never release its kernel lock."""
    if os.name!='posix' or os.environ.get('CUDA_VISIBLE_DEVICES')!='0' or any(os.environ.get(k) for k in ('PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE')):raise RuntimeError('Linux native physicalGPU0, no Python overlays/optimization')
    parent=p['parent'];c=read(control_path);pid=parent['pid'];fd=parent['shared_gpu0_fd'];lock=Path(parent['shared_lock_path']).resolve()
    shared=Path(p['control_repository']).resolve();expected=shared/'outputs/operator_records/pro6000_gpu0.lock'
    if lock!=expected or not Path(control_path).resolve().is_relative_to(shared/'outputs/operator_records'):raise ValueError('ROOT shared control/lock namespace required')
    if os.getppid()!=pid or not Path('/proc',str(pid)).exists():raise RuntimeError('Actual ROOT parent not live/direct')
    if c.get('pid',c.get('parent_pid'))!=pid or c.get('shared_gpu0_fd',c.get('inherited_lock_fd'))!=fd or Path(c.get('shared_lock_path',c.get('shared_lock',''))).resolve()!=lock:raise RuntimeError('Actual parent PID/inherited descriptor differs')
    if c.get('plan_sha256')!=plan_sha or Path(c.get('plan_path','')).resolve()!=Path(plan_path).resolve() or c.get('contract_sha256')!=parent['contract_sha256']:raise RuntimeError('Actual parent control plan/manifest link differs')
    command=[sys.executable]+sys.argv
    if c.get('actual_command')!=command:raise RuntimeError('Actual native argv differs from ROOT control')
    actual=os.fstat(fd);named=lock.stat()
    if (actual.st_dev,actual.st_ino)!=(named.st_dev,named.st_ino):raise RuntimeError('Inherited FD does not identify exact shared kernel lock')
    import fcntl
    with lock.open('a+') as check:
        try:fcntl.flock(check.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise RuntimeError('Shared lease was not already held by ROOT')
    # A nonblocking acquire on ROOT's inherited same OFD succeeds. It cannot
    # acquire a competing lease; leave this inherited lease held on exit.
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return dict(parent_pid=pid,inherited_fd=fd,shared_lock_path=str(lock),same_inode=True,parent_lease_already_held=True,child_unlocks_shared=False)
