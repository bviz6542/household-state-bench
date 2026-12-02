"""Root-operated single exercise reference; frozen bytes, GPU0 lease, no model."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SHARED=Path('/home/users/junwoojung/household-state-bench')
UUID='GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
NATIVE=Path('/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python')
LIB=str(NATIVE.parent.parent/'lib')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def publish(path,value):
    p=Path(path);tmp=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
    write(tmp,value);os.replace(str(tmp),str(p))

def acquire_one_gpu_lease(lock,mode,fcntl_module):
    if mode not in ('NONBLOCK','BLOCKING_KERNEL_ONCE'):raise ValueError('Unknown one-shot lease mode')
    flags=fcntl_module.LOCK_EX
    if mode=='NONBLOCK':flags|=fcntl_module.LOCK_NB
    # Exactly one kernel call. No owner polling, retry, resampling or signals.
    fcntl_module.flock(lock,flags)


def validate(path,digest):
    if sha(path)!=digest:raise ValueError('Exact frozen plan required')
    p=read(path);root=Path(p['repo']).resolve();out=Path(p['output']).resolve()
    if p['schema']!='exercise_reference_root_v5' or p['status']!='FROZEN_PROSPECTIVE' or p['mode']!='reference' or p['model_calls']!=0 or p['training'] is not False:raise ValueError('Frozen reference-only plan required')
    if (SHARED/'task_worktrees') not in root.parents or root not in out.parents or out.exists():raise ValueError('Fresh isolated task output required')
    if type(p['seed']) is not int or p['seed']<0 or p['physical_gpu']!=0 or p['gpu_uuid']!=UUID:raise ValueError('Fresh nonnegative seed and physical GPU0 required')
    if not 30<=p['max_seconds']<=600:raise ValueError('Bounded full-reference horizon required')
    paths=set()
    for row in p['source_files']:
        rel=Path(row['path']);q=(root/rel).resolve()
        if rel.is_absolute() or '..' in rel.parts or root not in q.parents or row['path'] in paths or sha(q)!=row['sha256']:raise ValueError('Changed or unsafe source pin '+row['path'])
        paths.add(row['path'])
    for name in ('scripts/run_exercise_reference_v5.py','src/household_state_bench/exercise_reference_v2.py','src/household_state_bench/exercise_world_v2.py',p['layout']):
        if name not in paths:raise ValueError('Required source/layout not pinned')
    roles={'dataset','scene_config','humanoid_urdf','humanoid_motion','grasp_manager','agent_manager','kinematic_relationship_manager','mobile_manipulator','spot_robot','manipulator','articulated_agent_base','kinematic_humanoid','humanoid_controller'}
    if {r['role'] for r in p['external_files']}!=roles or len(p['external_files'])!=len(roles):raise ValueError('Complete installed native API/data closure required')
    if p['private_policy'] not in ('block_first','towel_first','available_first'):raise ValueError('Unknown private policy')
    if p.get('lease_mode','NONBLOCK') not in ('NONBLOCK','BLOCKING_KERNEL_ONCE'):raise ValueError('Unknown one-shot lease mode')
    for row in p['descriptor_proof'].values():
        if row['path'] not in paths or sha(root/row['path'])!=row['sha256']:raise ValueError('Descriptor evidence must be pinned')
    for row in p['external_files']+[p['runtime']]+list(p['floor_cover_source'].values()):
        if not Path(row['path']).is_absolute() or sha(row['path'])!=row['sha256']:raise ValueError('Changed external runtime input')
    return p

def execute(p,digest):
    import fcntl
    if (sys.version_info[:2]!=(3,9) or Path(sys.executable).resolve()!=NATIVE.resolve()
            or os.environ.get('CUDA_VISIBLE_DEVICES')!='0' or os.environ.get('LD_LIBRARY_PATH')!=LIB
            or any(os.environ.get(k) for k in ('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','PYTHONOPTIMIZE'))):raise RuntimeError('Existing native3.9/GPU0 environment required')
    records=SHARED/'outputs/operator_records';lock=(records/'pro6000_gpu0.lock').open('a+')
    wait=p.get('lease_mode','NONBLOCK')=='BLOCKING_KERNEL_ONCE'
    print(json.dumps(dict(stage='WAITING_FOR_ONE_KERNEL_GPU0_LEASE' if wait else 'REQUESTING_GPU0_LEASE',
        pid=os.getpid(),Env=0,model_calls=0,seed_reserved=False)),flush=True)
    acquire_one_gpu_lease(lock,p.get('lease_mode','NONBLOCK'),fcntl)
    owner=records/'gpu0_current_owner.json';old=read(owner) if owner.exists() else {}
    for k in ('pid','parent_pid','server_pid','native_pid'):
        pid=old.get(k)
        if pid and int(pid)!=os.getpid() and Path('/proc/'+str(int(pid))).exists():raise RuntimeError('Healthy GPU owner exists')
    uuid,free=[x.strip() for x in subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')]
    if uuid!=UUID or int(free)<4096:raise RuntimeError('GPU0/native4GiB admission failed')
    ledger=records/'exercise_seeds';ledger.mkdir(exist_ok=True)
    if list(ledger.glob(str(p['seed'])+'*.json')):raise FileExistsError('Consumed/reserved exercise seed')
    group=records/'exercise_reference_v5'/p['case_id'];group.mkdir(parents=True,exist_ok=False)
    write(ledger/(str(p['seed'])+'.json'),dict(seed=p['seed'],pid=os.getpid(),plan_sha256=digest,output=p['output']))
    publish(owner,dict(status='EXERCISE_REFERENCE_RUNNING',pid=os.getpid(),output=p['output'],physical_gpu=0,gpu_lock_held=True))
    root=Path(p['repo']);sys.path.insert(0,str(root/'src'));world=trial=None
    result=dict(status='ERROR',pid=os.getpid(),seed=p['seed'],plan_sha256=digest,model_calls=0,training=False,Env=0,full_reference=False)
    try:
        from household_state_bench.native_mesh_frames import verify_loaded_descriptor_binding
        from household_state_bench.exercise_attachment_v2 import InstalledManagersV2
        from household_state_bench.exercise_world_v2 import ExerciseWorldV2
        from household_state_bench.exercise_reference_v2 import ExerciseReferenceV2
        roles={r['role']:r for r in p['external_files']}
        import habitat_sim
        import magnum
        import numpy
        loaded={}
        for role,name in {
            'mobile_manipulator':'habitat.articulated_agents.mobile_manipulator',
            'spot_robot':'habitat.articulated_agents.robots.spot_robot',
            'manipulator':'habitat.articulated_agents.manipulator',
            'articulated_agent_base':'habitat.articulated_agents.articulated_agent_base',
            'kinematic_humanoid':'habitat.articulated_agents.humanoids.kinematic_humanoid',
            'humanoid_controller':'habitat.articulated_agent_controllers.humanoid_rearrange_controller',
        }.items():
            module=importlib.import_module(name);path=Path(module.__file__).resolve()
            if path!=Path(roles[role]['path']).resolve() or sha(path)!=roles[role]['sha256']:raise RuntimeError('Loaded native API differs: '+role)
            loaded[role]=dict(module=name,path=str(path),sha256=sha(path))
        write(group/'actual_loaded_actor_API.json',loaded)
        binding=verify_loaded_descriptor_binding(read(root/p['descriptor_proof']['metadata']['path']),read(root/p['descriptor_proof']['parent_launch']['path']))
        managers=InstalledManagersV2(roles['grasp_manager'],roles['agent_manager'],roles['kinematic_relationship_manager'],diagnostic_path=group/'manager_code_binding.json')
        world=ExerciseWorldV2.__new__(ExerciseWorldV2);world.descriptor_binding=binding;world.manager_contract=managers;world.execution_mode='reference';world.floor_cover_provenance=p['floor_cover_source']
        world.__init__(root,p['runtime']['path'],root/p['layout'],Path(p['output']),p['seed'])
        result['Env']=world.init_audit.get('environment_constructor_calls',0)
        write(group/'execution_gate.json',dict(gpu_uuid=uuid,free_mib_before_env=int(free),previous_owner=old,flock_held=True,plan=p))
        trial=ExerciseReferenceV2(world,private_policy=p['private_policy'],max_seconds=p['max_seconds'])
        trial.prerequisites()
        result.update(trial.run());result['full_reference']=True
    except BaseException as error:
        result.update(status='ERROR',error=repr(error))
        raise
    finally:
        result['Env']=getattr(world,'init_audit',{}).get('environment_constructor_calls',0)
        result['initialization_audit']=dict(getattr(world,'init_audit',{}))
        result['native_tick']=getattr(world,'tick',None)
        if world is not None and hasattr(world,'sim'):result['native_seconds']=float(world.sim.get_world_time())
        try:
            if world is not None and hasattr(world,'env'):world.close();result['environment_closed']=True
        except BaseException as error:result.update(status='ERROR',cleanup_error=repr(error))
        if world is not None and getattr(world,'out',Path('/nonexistent')).exists():
            write(world.out/'result.json',result)
        write(group/'result.json',result)
        no_env=result['Env']==0 and not hasattr(world,'env')
        publish(owner,dict(status='RELEASED' if result.get('environment_closed') or no_env else 'CLEANUP_CHECK_REQUIRED',pid=None,last_pid=os.getpid(),output=p['output'],gpu_lock_held=False,environment_never_constructed=no_env,updated_at=time.time()))
        lock.close()

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--plan',required=True);a.add_argument('--plan-sha',required=True);a.add_argument('--execute',action='store_true');v=a.parse_args()
    p=validate(v.plan,v.plan_sha)
    if not v.execute:print(json.dumps(dict(status='CPU_VALIDATED_NO_ENV',seed=p['seed'])));return
    execute(p,v.plan_sha)
if __name__=='__main__':main()
