"""One explicitly frozen, model-free V2 initial-scene survey on Pro6000 GPU0.

This entry never starts care, transportation, a model, a retry or a download.
It cannot claim a reference/task PASS. The parent owns the lifetime GPU flock.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

UUID='GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
NATIVE=Path('/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python')


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pinned(row):
    p=Path(row['path']).resolve()
    if not p.is_file() or sha(p)!=row['sha256']:raise ValueError('Pinned file changed: '+str(p))
    return p


def validate_files(repo,path,digest):
    if sha(path)!=digest:raise ValueError('Exact frozen scene plan required')
    p=read(path)
    if p['kind']!='HYGIENE_V2_GEOMETRY_SURVEY_ONLY' or p['scope']!='INITIAL_SCENE_AND_BED_GEOMETRY_NO_WORK':
        raise ValueError('This entry is only a new static scene survey')
    if p['physical_gpu']!=0 or p['gpu_uuid']!=UUID or p['mode']!='component' or p['training'] is not False:
        raise ValueError('Only model-free GPU0 authoring scope allowed')
    if p['geometry_survey_mode'] is not True:raise ValueError('No care/full-run fallback')
    output=Path(p['output']).resolve()
    if not output.is_relative_to(repo/'outputs') or output.exists():raise ValueError('Fresh task-owned output required')
    if type(p['seed']) is not int or p['seed']<0:raise ValueError('Explicit nonnegative seed required')
    for rel,d in p['source_sha256'].items():
        q=(repo/rel).resolve()
        if not q.is_relative_to(repo) or sha(q)!=d:raise ValueError('Source closure mismatch: '+rel)
    required=('src/household_state_bench/hygiene_v2_native_scene.py',
              'src/household_state_bench/hygiene_v2_layout.py',
              'src/household_state_bench/hygiene_v2_protocol.py',
              'scripts/run_hygiene_v2_scene_probe.py')
    if not all(x in p['source_sha256'] for x in required):raise ValueError('New V2 source closure incomplete')
    for key in ('runtime','layout','asset_inventory','object_locations','predicate_source'):
        pinned(p[key])
    for row in p['descriptor_proof'].values():pinned(row)
    for row in p['asset_files']:pinned(row)
    diagnostic=p.get('navigation_diagnostic_controls')
    if diagnostic is not None:
        c=read(pinned(diagnostic));pinned(c['bed_geometry_proof'])
        if c.get('status')!='REVIEWED_EXPLICIT_AUTHORING_INPUTS_NATIVE_FIT_PENDING':
            raise ValueError('Exact prior explicit reviewed authoring controls required')
        for rel in ('src/household_state_bench/hygiene_v2_navigation_diagnostic.py',
                    'src/household_state_bench/native_scene_identity.py'):
            if rel not in p['source_sha256']:raise ValueError('Read-only diagnostic source closure incomplete')
    return p


def parent_guard(p,control_path,fd,plan_path,plan_sha):
    import fcntl
    c=read(control_path);parent=p['parent'];pid=os.getppid()
    if type(parent['pid']) is not int or parent['pid']!=pid or c['parent_pid']!=pid:
        raise ValueError('Actual direct owned parent required')
    argv=Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0')
    argv=[x.decode() for x in argv if x]
    stat=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
    if argv!=parent['argv'] or int(stat[19])!=parent['start_tick']:
        raise ValueError('Actual parent command/start identity changed')
    if c['plan_sha256']!=plan_sha or Path(c['plan_path']).resolve()!=Path(plan_path).resolve():
        raise ValueError('Parent control differs from actual plan')
    if fd!=parent['shared_gpu0_fd'] or c['shared_gpu0_fd']!=fd:raise ValueError('Inherited FD differs')
    expected=Path(parent['shared_lock_path']).resolve();a=os.stat(expected);b=os.fstat(fd)
    if (a.st_dev,a.st_ino)!=(b.st_dev,b.st_ino):raise ValueError('Wrong inherited kernel lock')
    parent_fd=Path('/proc',str(pid),'fd',str(fd))
    if os.stat(parent_fd).st_ino!=b.st_ino:raise ValueError('Parent no longer owns the same lock')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)  # Reentrant inherited OFD, never unlock it here.
    reservation=pinned(p['seed_reservation']);r=read(reservation)
    if r['seed']!=p['seed'] or r['parent_pid']!=pid or r['case_id']!=p['case_id']:
        raise ValueError('Actual fresh seed reservation differs')
    return dict(pid=pid,shared_fd=fd,lock=str(expected),plan_sha256=plan_sha)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',required=True);parser.add_argument('--plan',required=True)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--parent-control')
    parser.add_argument('--parent-lock-fd',type=int);parser.add_argument('--validate-only',action='store_true')
    parser.add_argument('--execute',action='store_true');a=parser.parse_args()
    repo=Path(a.repo).resolve()
    if sys.version_info[:2]!=(3,9) or not __debug__ or Path(__file__).resolve()!=repo/'scripts/run_hygiene_v2_scene_probe.py':
        raise ValueError('Exact nonoptimized Native3.9 entry required')
    p=validate_files(repo,a.plan,a.plan_sha256)
    if a.validate_only:
        if a.execute:raise ValueError('File check cannot execute')
        print(json.dumps(dict(status='NATIVE39_V2_FILES_PASS_NO_ENV',pid=os.getpid(),source_count=len(p['source_sha256']),
            asset_file_count=len(p['asset_files']),Env=0,model=0,plan_sha256=a.plan_sha256)))
        return
    if not a.execute or not a.parent_control or a.parent_lock_fd is None:raise ValueError('Owned explicit execution only')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0' or any(os.environ.get(k) for k in ('PYTHONHOME','PYTHONPATH','PYTHONUSERBASE')):
        raise ValueError('Native interpreter must be separate from model/system overlays')
    if Path(sys.executable).resolve()!=NATIVE.resolve():raise ValueError('Wrong actual native interpreter')
    parent=parent_guard(p,a.parent_control,a.parent_lock_fd,a.plan,a.plan_sha256)
    uuid,free=[x.strip() for x in subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free',
        '--format=csv,noheader,nounits'],text=True).strip().split(',')]
    if uuid!=UUID or int(free)<4096:raise RuntimeError('Actual GPU0 UUID/native admission failed')
    sys.path.insert(0,str(repo/'src'))
    from household_state_bench.hygiene_v2_native_scene import EveningCareWorld
    world=EveningCareWorld.__new__(EveningCareWorld);error=None;cleanup=None;started=time.time()
    result=dict(kind=p['kind'],case_id=p['case_id'],seed=p['seed'],pid=os.getpid(),parent=parent,
        status='INITIALIZING_NEW_V2_SCENE',full_task_success=False,full_reference_completed=False,
        model_calls=0,transport_commands=0,care_commands=0,training_steps=0,source_sha256=p['source_sha256'])
    try:
        EveningCareWorld.__init__(world,repo,p,p['output'],geometry_survey_mode=True)
        if p.get('navigation_diagnostic_controls') is not None:
            from household_state_bench.hygiene_v2_navigation_diagnostic import (
                declared_floor_requests,query_declared_floor_requests)
            from household_state_bench.hygiene_v2_native_scene import reviewed_bed_evidence
            from household_state_bench.native_scene_identity import capture_native_scene_identity
            c=read(pinned(p['navigation_diagnostic_controls']))
            bed=reviewed_bed_evidence(world.bed_raw,read(pinned(c['bed_geometry_proof'])))
            requests=declared_floor_requests(world.layout,world.resolved_layout['regions'],
                world.fixture_plan,world.furniture_evidence,bed,c['spatial_standby_floor_world_m'])
            diagnostic=query_declared_floor_requests(world.sim,world.mn.Vector3,requests,
                {uid:list(world.actor(uid).base_pos) for uid in (0,1)},tick=world.tick)
            world.write('declared_floor_diagnostic.json',diagnostic)
            world.write('native_scene_identity.json',capture_native_scene_identity(world.sim,world.mn,world.np,
                actor_objects={uid:world.actor(uid).sim_obj for uid in (0,1)},requested_ids=(237,),tick=world.tick))
            result['navigation_diagnostic_status']=diagnostic['status']
            result['navigation_request_count']=len(requests)
        result.update(status='SCENE_SURVEY_RECORDED_BED_REVIEW_REQUIRED',geometry=world.geometry_report,
            initialization_status=world.initialization_status,actual_tick=world.tick)
        if world.tick!=0:raise RuntimeError('Static survey unexpectedly stepped the native simulator')
    except BaseException as failure:
        error=failure;result.update(status='SCENE_SURVEY_ERROR_NOT_MODEL_FAILURE',error=repr(failure),traceback=traceback.format_exc())
    finally:
        if hasattr(world,'env'):
            try:cleanup=world.close()
            except BaseException as failure:cleanup=dict(owned_environment_closed=False,error=repr(failure))
        else:cleanup=dict(owned_environment_closed=False,environment_not_returned=True)
        result.update(cleanup=cleanup,started_wall_time=started,finished_wall_time=time.time(),
            initialization=getattr(world,'init_audit',{}))
        out=Path(p['output'])
        if out.exists():
            from household_state_bench.hygiene_task_world import numeric_json
            (out/'result.json').write_text(json.dumps(numeric_json(result),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if error is not None:raise RuntimeError(result['error']) from error
    if not cleanup.get('owned_environment_closed') or cleanup.get('errors'):raise RuntimeError('Owned environment/recording cleanup incomplete')


if __name__=='__main__':main()
