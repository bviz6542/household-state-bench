"""One owned, frozen, complete V2 scripted native reference. Never loads a VLM.

The separate parent owns GPU0 for this entire process. Missing actual bed,
garment, motion or physical acknowledgement evidence stops with raw partial
video preserved. A CPU gate or this entry's existence is not reference success.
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

NATIVE=Path('/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python')
UUID='GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))

def pin(row):
    p=Path(row['path']).resolve()
    if not p.is_file() or sha(p)!=row['sha256']:raise ValueError('Frozen file changed: '+str(p))
    return p

def validate_files(repo,path,digest,*,model_mode=False):
    if sha(path)!=digest:raise ValueError('Exact frozen reference plan required')
    p=read(path)
    mode='qwen' if model_mode else 'reference'
    kind='HYGIENE_V2_QWEN27B_EPISODE' if model_mode else 'HYGIENE_V2_FULL_SCRIPTED_REFERENCE'
    if (p.get('kind')!=kind or p.get('mode')!=mode
            or p.get('geometry_survey_mode') is not False or p.get('training') is not False
            or p.get('physical_gpu')!=0 or p.get('gpu_uuid')!=UUID):
        raise ValueError('Exact declared V2 reference/model scope on physical GPU0 required')
    output=Path(p['output']).resolve()
    if not output.is_relative_to(repo/'outputs') or output.exists():raise ValueError('Fresh owned output required')
    if type(p.get('seed')) is not int or p['seed']<0:raise ValueError('Explicit nonnegative seed required')
    required=('hygiene_v2_native_scene','hygiene_v2_native_driver','hygiene_v2_workflow',
              'hygiene_v2_motions','hygiene_v2_spatial_access','hygiene_v2_private_policy',
              'hygiene_v2_garment_binding','hygiene_v2_garment_capture','hygiene_v2_garment_evidence',
              'hygiene_v2_layout','hygiene_v2_protocol')
    for rel,d in p['source_sha256'].items():
        q=(repo/rel).resolve()
        if not q.is_relative_to(repo) or sha(q)!=d:raise ValueError('Source closure differs: '+rel)
    required_paths=tuple('src/household_state_bench/'+x+'.py' for x in required)+(
        'scripts/run_hygiene_v2_reference.py','scripts/run_hygiene_v2_scene_probe.py')
    if not all(x in p['source_sha256'] for x in required_paths):
        raise ValueError('Complete V2 source closure required')
    if model_mode:
        for rel in ('scripts/run_hygiene_v2_qwen.py','src/household_state_bench/hygiene_v2_qwen_driver.py',
                    'src/household_state_bench/public_scene_qwen.py'):
            if rel not in p['source_sha256']:raise ValueError('Qwen source closure incomplete: '+rel)
        qualification=read(pin(p['reference_qualification']))
        if (qualification.get('full_reference_completed') is not True
                or qualification.get('model_calls')!=0
                or qualification.get('status')!='V2_CURRENT_TERMINAL_AND_OWNED_ENV_CLOSE_VERIFIED'
                or qualification.get('cleanup',{}).get('owned_environment_closed') is not True
                or qualification.get('cleanup',{}).get('errors')):
            raise ValueError('Actual complete closed V2 reference qualification required')
        qualified_plan=read(pin(p['reference_task_plan']))
        if qualified_plan.get('mode')!='reference' or qualified_plan.get('output')!=str(Path(p['reference_qualification']['path']).resolve().parent):
            raise ValueError('Reference plan does not belong to the pinned actual reference result')
        for key in ('profile','native_driver_profile','private_policy','phase_sample_counts',
                    'spatial_standby_floor_world_m','overhead','actor_initial_yaw_radians',
                    'observation_condition','runtime','layout','asset_inventory','object_locations',
                    'predicate_source','descriptor_proof','asset_files','bed_geometry_proof',
                    'garment_binding_config','garment_sensor_documents','garment_qa_cameras','bed_rest_profile'):
            if qualified_plan.get(key)!=p.get(key):
                raise ValueError('Qualified reference and Qwen task/native setup differ: '+key)
        qualified_sources=qualification.get('source_sha256',{})
        if qualified_sources!=qualified_plan.get('source_sha256'):
            raise ValueError('Reference result source hashes differ from its actual task plan')
        for rel,digest in qualified_sources.items():
            if p['source_sha256'].get(rel)!=digest:
                raise ValueError('Reference and Qwen native mechanics differ: '+rel)
    for k in ('runtime','layout','asset_inventory','object_locations','predicate_source',
              'bed_geometry_proof','garment_binding_config','garment_sensor_documents'):
        pin(p[k])
    for row in list(p['descriptor_proof'].values())+p['asset_files']:pin(row)
    if not p.get('source_reviews'):raise ValueError('Exact independent source reviews required')
    for row in p['source_reviews']:
        a=read(pin(row))
        if not str(a.get('status','')).startswith('PASS'):raise ValueError('Source review not PASS')
    from household_state_bench.hygiene_v2_native_scene import validate_scene_inputs
    from household_state_bench.hygiene_v2_native_driver import validate_driver_plan
    validate_scene_inputs(repo,p,False);validate_driver_plan(p,model_mode=model_mode)
    return p

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','plan','plan-sha256'):ap.add_argument('--'+k,required=True)
    ap.add_argument('--parent-control');ap.add_argument('--parent-lock-fd',type=int)
    ap.add_argument('--execute',action='store_true');ap.add_argument('--validate-only',action='store_true');a=ap.parse_args()
    repo=Path(a.repo).resolve()
    if (sys.version_info[:2]!=(3,9) or not __debug__
            or Path(__file__).resolve()!=repo/'scripts/run_hygiene_v2_reference.py'):
        raise ValueError('Exact nonoptimized Native3.9 source required')
    sys.path.insert(0,str(repo/'src'));p=validate_files(repo,a.plan,a.plan_sha256)
    if a.validate_only:
        if a.execute:raise ValueError('File-only gate cannot execute')
        print(json.dumps(dict(status='V2_REFERENCE_FILES_PASS_NO_ENV',source_files=len(p['source_sha256']),Env=0,model=0)))
        return
    if not a.execute or not a.parent_control or a.parent_lock_fd is None:raise ValueError('Actual owned parent required')
    if (os.environ.get('CUDA_VISIBLE_DEVICES')!='0' or Path(sys.executable).resolve()!=NATIVE.resolve()
            or any(os.environ.get(k) for k in ('PYTHONHOME','PYTHONPATH','PYTHONUSERBASE'))):
        raise ValueError('Separate actual Native3.9 runtime on GPU0 required')
    from run_hygiene_v2_scene_probe import parent_guard
    actual_parent=parent_guard(p,a.parent_control,a.parent_lock_fd,a.plan,a.plan_sha256)
    uuid,free=[v.strip() for v in subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free',
            '--format=csv,noheader,nounits'],text=True).strip().split(',')]
    if uuid!=UUID or int(free)<4096:raise RuntimeError('GPU0 native admission failed')
    from household_state_bench.hygiene_v2_native_scene import EveningCareWorld
    from household_state_bench.hygiene_v2_native_driver import EveningCareNativeDriver
    from household_state_bench.hygiene_v2_garment_binding import prepare_native_garment
    from household_state_bench.hygiene_v2_garment_capture import NativeGarmentCapture
    from household_state_bench.hygiene_v2_motions import NativeGarmentRepresentation
    from household_state_bench.hygiene_task_world import numeric_json
    world=EveningCareWorld.__new__(EveningCareWorld);capture=None;started=time.time();error=None
    result=dict(status='INITIALIZING_FULL_V2_REFERENCE',seed=p['seed'],pid=os.getpid(),parent=actual_parent,
                model_calls=0,training_steps=0,full_reference_completed=False,source_sha256=p['source_sha256'])
    try:
        EveningCareWorld.__init__(world,repo,p,p['output'],geometry_survey_mode=False)
        prepared=prepare_native_garment(world,read(pin(p['garment_binding_config'])))
        garment=NativeGarmentRepresentation(world,prepared.bindings)
        capture=NativeGarmentCapture(world,prepared.bindings,out=world.out/'garment_qa',
            fixed_cameras=p['garment_qa_cameras'],sensor_documents=pin(p['garment_sensor_documents']))
        garment=capture.install_into(garment)
        driver=EveningCareNativeDriver(world,garment=garment)
        terminal=driver.run()
        result.update(status='CURRENT_TERMINAL_PENDING_OWNED_CLEANUP',current_terminal=terminal,
            actual_tick=world.tick,native_time_seconds=float(world.sim.get_world_time()))
    except BaseException as failure:
        error=failure;result.update(status='V2_REFERENCE_BLOCKED_OR_EXECUTION_ERROR_NOT_MODEL_RESULT',
            error=repr(failure),traceback=traceback.format_exc(),actual_tick=getattr(world,'tick',None))
    finally:
        cleanup_errors=[]
        if capture is not None:
            try:capture.close()
            except BaseException as failure:cleanup_errors.append(dict(stage='owned_QA_cameras',error=repr(failure)))
        try:
            cleanup=world.close() if hasattr(world,'env') else dict(owned_environment_closed=False,environment_not_returned=True)
        except BaseException as failure:cleanup=dict(owned_environment_closed=False,error=repr(failure))
        result.update(cleanup=cleanup,additional_cleanup_errors=cleanup_errors,initialization=getattr(world,'init_audit',{}),
            started_wall_time=started,finished_wall_time=time.time())
        complete=bool(error is None and cleanup.get('owned_environment_closed') is True
            and not cleanup.get('errors') and not cleanup_errors and world.current_terminal_verified is True)
        result['full_reference_completed']=complete
        if complete:result['status']='V2_CURRENT_TERMINAL_AND_OWNED_ENV_CLOSE_VERIFIED'
        out=Path(p['output'])
        if out.exists():(out/'result.json').write_text(json.dumps(numeric_json(result),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if error is not None:raise RuntimeError(result['error']) from error
    if not result['full_reference_completed']:raise RuntimeError('Current completion/recording/owned cleanup not verified')

if __name__=='__main__':main()
