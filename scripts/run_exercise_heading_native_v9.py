"""Fixed original-init low-source supply with explicit SDK rigid heading."""
import argparse
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
    a=argparse.ArgumentParser();a.add_argument('--plan',required=True);a.add_argument('--plan-sha',required=True)
    a.add_argument('--parent-lock-fd',type=int);a.add_argument('--parent-pid',type=int)
    v=a.parse_args();assert sha(v.plan)==v.plan_sha;p=read(v.plan)
    root=Path(p['repo']);out=Path(p['output']);group=Path(p['records']);probe=p['mode']=='workstation_probe'
    assert p['mode']in('workstation_probe','qwen') and p['repair_condition']=='all_human_rigid_heading_v9'
    assert not out.exists() and sys.version_info[:2]==(3,9) and __debug__
    assert Path(sys.executable).resolve()==Path(p['native_python']).resolve()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and os.environ.get('LD_LIBRARY_PATH')==p['native_lib']
    assert not any(os.environ.get(k)for k in ('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','PYTHONOPTIMIZE'))
    for row in p['source_files']:assert sha(root/row['path'])==row['sha256'],row['path']
    lease=None
    if probe:
        assert v.parent_lock_fd is None and v.parent_pid is None
        group.mkdir(parents=True,exist_ok=False)
        lease=Path(p['shared_lock']).open('a+');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=read(p['owner'])if Path(p['owner']).exists()else{}
        for key in ('pid','parent_pid','server_pid','native_pid'):
            pid=previous.get(key)
            assert not pid or int(pid)==os.getpid()or not Path('/proc',str(int(pid))).exists()
        uuid,free=[s.strip()for s in subprocess.check_output(['nvidia-smi','-i','0',
            '--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')]
        assert uuid==p['gpu_uuid'] and int(free)>=4096
        ledger=Path(p['seed_ledger']);ledger.parent.mkdir(parents=True,exist_ok=True)
        with ledger.open('x')as f:json.dump(dict(seed=p['seed'],pid=os.getpid(),plan_sha256=v.plan_sha,kind='source_probe'),f)
        write(p['owner'],dict(status='EXERCISE_ALL_HEADING_V9_PROBE',pid=os.getpid(),physical_gpu=0,
                             gpu_lock_held=True,output=p['output']))
    else:
        assert os.getppid()==v.parent_pid and v.parent_lock_fd is not None
        st=os.fstat(v.parent_lock_fd);lock=Path(p['shared_lock']).stat()
        assert (st.st_dev,st.st_ino)==(lock.st_dev,lock.st_ino)
        fcntl.flock(v.parent_lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.path.insert(0,str(root/'src'))
    from household_state_bench.native_mesh_frames import verify_loaded_descriptor_binding
    from household_state_bench.exercise_attachment_v2 import InstalledManagersV2
    from household_state_bench.exercise_all_heading_runtime_v9 import ExerciseAllHeadingWorldV9,ExerciseAllHeadingRuntimeV9
    from household_state_bench.exercise_grammar_client_v7 import ExerciseGrammarQwenClientV7
    world=trial=None;result=dict(status='INFRASTRUCTURE_OR_IMPLEMENTATION_ERROR',seed=p['seed'],
        pid=os.getpid(),plan_sha256=v.plan_sha,model_calls=0,Env=0,training=False,
        repair_condition='all_human_rigid_heading_v9',full_task=False)
    try:
        roles={r['role']:r for r in p['external_files']}
        import habitat_sim
        import magnum
        import numpy
        for name in ('habitat.articulated_agents.mobile_manipulator','habitat.articulated_agents.robots.spot_robot',
                     'habitat.articulated_agents.manipulator','habitat.articulated_agents.articulated_agent_base',
                     'habitat.articulated_agents.humanoids.kinematic_humanoid',
                     'habitat.articulated_agent_controllers.humanoid_rearrange_controller'):
            importlib.import_module(name)
        binding=verify_loaded_descriptor_binding(read(root/p['descriptor_proof']['metadata']['path']),
            read(root/p['descriptor_proof']['parent_launch']['path']))
        managers=InstalledManagersV2(roles['grasp_manager'],roles['agent_manager'],roles['kinematic_relationship_manager'],
            diagnostic_path=group/'manager_code_binding.json')
        world=ExerciseAllHeadingWorldV9.__new__(ExerciseAllHeadingWorldV9);world.descriptor_binding=binding
        world.manager_contract=managers;world.execution_mode='workstation_heading_probe'if probe else'qwen'
        world.floor_cover_provenance=p['floor_cover_source']
        world.__init__(root,p['runtime']['path'],root/p['layout'],out,p['seed'])
        trial=ExerciseAllHeadingRuntimeV9(world,private_policy=p['private_policy'],max_seconds=p['max_seconds'])
        trial.prerequisites()
        if probe:result.update(trial.run_workstation_heading_probe(max_ticks=600))
        else:
            trial.robot_policy='qwen';trial.qwen_client=ExerciseGrammarQwenClientV7(p['model_endpoint'],out/'qwen_model',max_tokens=192,
                grammar_contract=read(root/p['grammar_contract']['path']))
            result.update(trial.run());result.update(full_task=result['native_current_terminal_pass'],hardmask=True,
                hardmask_scope='STATIC_TOKEN_GRAMMAR_ALL_SIX_NOT_CURRENT_CORRECTNESS',
                state_dependent_action_mask=False,decoding_condition=p['decoding_condition'])
    except BaseException as exc:
        result.update(error=repr(exc),stop_reason='RUNTIME_ERROR')
        last=out/'human_supply_last_fit.json'
        if probe and last.exists()and read(last)['audit']['native_pose_verified']is False:
            result.update(status='HUMAN_SUPPLY_PREREQUISITE_UNSUPPORTED',stop_reason='ORIGINAL_STRICT_FIT_REJECTION')
    finally:
        result['Env']=getattr(world,'init_audit',{}).get('environment_constructor_calls',0)
        result['model_calls']=trial.qwen_client.count if trial is not None and trial.qwen_client is not None else 0
        result['native_tick']=getattr(world,'tick',None)
        if world is not None and hasattr(world,'sim'):result['native_seconds']=float(world.sim.get_world_time())
        try:
            if world is not None and hasattr(world,'env'):world.close();result['environment_closed']=True
        except BaseException as exc:result.update(cleanup_error=repr(exc),status='INFRASTRUCTURE_OR_IMPLEMENTATION_ERROR')
        if out.exists():write(out/'result.json',result)
        write(group/'native_result.json',result)
        if probe:
            write(p['owner'],dict(status='RELEASED_EXERCISE_HEADING_V9_PROBE',pid=None,last_pid=os.getpid(),
                gpu_lock_held=False,output=p['output'],updated_at=time.time()))
            lease.close()
        print(json.dumps(result),flush=True)
    return 0 if result.get('environment_closed') else 1

if __name__=='__main__':sys.exit(main())
