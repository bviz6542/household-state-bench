"""Native3.9 child under the one owning model/native GPU0 parent."""
import argparse
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
    a=argparse.ArgumentParser();a.add_argument('--plan',required=True);a.add_argument('--plan-sha',required=True)
    a.add_argument('--parent-lock-fd',type=int,required=True);a.add_argument('--parent-pid',type=int,required=True)
    v=a.parse_args();assert sha(v.plan)==v.plan_sha;p=read(v.plan)
    root=Path(p['repo']);out=Path(p['output']);group=Path(p['records'])
    assert not out.exists() and sys.version_info[:2]==(3,9) and os.getppid()==v.parent_pid
    assert Path(sys.executable).resolve()==Path(p['native_python']).resolve()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    assert not any(os.environ.get(k)for k in ('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','PYTHONOPTIMIZE'))
    st=os.fstat(v.parent_lock_fd);lock=Path(p['shared_lock']).stat()
    assert (st.st_dev,st.st_ino)==(lock.st_dev,lock.st_ino)
    fcntl.flock(v.parent_lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for row in p['source_files']:assert sha(root/row['path'])==row['sha256'],row['path']
    sys.path.insert(0,str(root/'src'))
    from household_state_bench.native_mesh_frames import verify_loaded_descriptor_binding
    from household_state_bench.exercise_attachment_v2 import InstalledManagersV2
    from household_state_bench.exercise_world_v2 import ExerciseWorldV2
    from household_state_bench.exercise_qwen_pilot_v1 import ExerciseQwenPilotV1
    from household_state_bench.public_scene_qwen import PublicSceneQwenClient
    world=trial=None;result=dict(status='INFRASTRUCTURE_OR_IMPLEMENTATION_ERROR',seed=p['seed'],
        pid=os.getpid(),plan_sha256=v.plan_sha,model_calls=0,Env=0,training=False)
    try:
        roles={r['role']:r for r in p['external_files']}
        # R28 verified descriptor binding expects actual native modules loaded first.
        import habitat_sim
        import magnum
        import numpy
        for name in ('habitat.articulated_agents.mobile_manipulator',
                     'habitat.articulated_agents.robots.spot_robot',
                     'habitat.articulated_agents.manipulator',
                     'habitat.articulated_agents.articulated_agent_base',
                     'habitat.articulated_agents.humanoids.kinematic_humanoid',
                     'habitat.articulated_agent_controllers.humanoid_rearrange_controller'):
            importlib.import_module(name)
        binding=verify_loaded_descriptor_binding(read(root/p['descriptor_proof']['metadata']['path']),
            read(root/p['descriptor_proof']['parent_launch']['path']))
        managers=InstalledManagersV2(roles['grasp_manager'],roles['agent_manager'],roles['kinematic_relationship_manager'],
            diagnostic_path=group/'manager_code_binding.json')
        world=ExerciseWorldV2.__new__(ExerciseWorldV2);world.descriptor_binding=binding
        world.manager_contract=managers;world.execution_mode='qwen';world.floor_cover_provenance=p['floor_cover_source']
        world.__init__(root,p['runtime']['path'],root/p['layout'],out,p['seed'])
        result['Env']=world.init_audit.get('environment_constructor_calls',0)
        trial=ExerciseQwenPilotV1(world,private_policy=p['private_policy'],max_seconds=p['max_seconds'])
        trial.robot_policy='qwen';trial.qwen_client=PublicSceneQwenClient(p['model_endpoint'],out/'qwen_model',max_tokens=192)
        trial.prerequisites()
        result.update(trial.run())
    except BaseException as exc:
        result.update(error=repr(exc),stop_reason='RUNTIME_ERROR')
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
        print(json.dumps(result),flush=True)
    return 0 if result.get('environment_closed') else 1

if __name__=='__main__':sys.exit(main())
