"""One matched Kimi arm using the exact closed Qwen task's native classes.

The new operator owns model/seed metadata and the process/lease boundary.
Native task source, prompt builders, parsers and physical controls are reused
from the immutable baseline checkout, rather than copied into a newer task.
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    with Path(p).open('x',encoding='utf-8')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan',required=True);ap.add_argument('--plan-sha256',required=True)
    ap.add_argument('--lock-fd',required=True,type=int);a=ap.parse_args()
    assert sha(a.plan)==a.plan_sha256 and sys.version_info[:2]==(3,9) and __debug__
    p=read(a.plan);case=p['task_id'];old=read(p['baseline_worker_plan'])
    repo,out,records=Path(old['repo']),Path(p['output']),Path(p['records'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    assert all(not os.environ.get(k)for k in ('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','PYTHONOPTIMIZE',
        'HSB_PRO6000_GPU_PROFILE','HSB_GPU2_MAPPING_PROOF','HSB_GPU2_MAPPING_SHA256'))
    assert Path(sys.executable).resolve()==Path(p['native_python']).resolve()
    assert int(p['seed'])==old['seed'] and not out.exists()
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==old['main_commit']
    assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain=v1','--untracked-files=no'],text=True).strip()
    import fcntl
    actual,named=os.fstat(a.lock_fd),Path(p['shared_lock']).stat()
    assert (actual.st_dev,actual.st_ino)==(named.st_dev,named.st_ino)
    with Path(p['shared_lock']).open('a+')as probe:
        try:fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise RuntimeError('Parent lifetime lease is not held')
    for path,expected in p['pinned_files'].items():assert sha(path)==expected,path
    deadline=time.monotonic()+10
    while True:
        try:reservation=read(p['seed_ledger']);break
        except (FileNotFoundError,json.JSONDecodeError):
            assert Path('/proc/'+str(os.getppid())).exists() and time.monotonic()<deadline
            time.sleep(.02)
    assert reservation['parent_pid']==os.getppid() and reservation['native_pid']==os.getpid()
    assert reservation['seed']==p['seed'] and reservation['model_arm']=='kimi'
    assert reservation['baseline_group_sha256']==p['baseline_group_sha256']
    baseline=read(p['baseline_group_result'])
    assert baseline['status']=='OWNED_TASK_CLOSED' and baseline['native_pid_absent'] and baseline['server_pid_absent']
    assert not baseline['cleanup_errors']
    sys.path[:0]=[str(repo/'scripts'),str(repo/'src')]
    for rel in ('vendor/prototypes/family_travel_packing_v1/source','vendor/prototypes/dinner_preparation_v3/source'):
        sys.path.insert(0,str(repo/rel))
    spec=importlib.util.spec_from_file_location('frozen_kimi_transport',p['transport_binding'])
    transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
    binding=transport.bind_transport(p['model_root'],receipt=p['download_verification'],expected_port=p['port'])
    world=trial=client=capture=None;error=None;cleanup=[];h3_outcome=None
    result=dict(schema='matched_model_arm_native_result_v1',model=transport.MODEL,revision=transport.REVISION,
        task_id=case,seed=p['seed'],baseline_main_commit=old['main_commit'],model_calls=0,
        status='UNSCORED_RUNTIME_INTERRUPTION',task_success=None,training=False,optimizer_steps=0,
        physical_gpu=0,baseline_physical_gpu=p['baseline_physical_gpu'],
        matched_arm_not_retry=True,legacy_qwen_filenames_are_not_model_identity=True,
        owned_environment_closed=False,native_pid=os.getpid(),started_unix=time.time())
    try:
        if case=='workspace':
            from household_state_bench.workspace_qwen_v7 import QwenWorkspaceV7World
            world=QwenWorkspaceV7World.__new__(QwenWorkspaceV7World)
            world.__init__(repo,old['runtime'],str(out),p['seed'],old['private_policy'],controls=old['controls'])
            from household_state_bench.public_scene_qwen import PublicSceneQwenClient
            client=PublicSceneQwenClient(p['endpoint'],out/'policy_transport',max_tokens=192)
            world.robot_client=client;world.run()
            result['task_success']=bool(world.runtime_terminal())
        elif case=='family':
            from household_state_bench.family_livingroom_qwen_evaluation import RecordedLivingroomQwen,native_driver_class
            from household_state_bench.native_family_livingroom import FamilyLivingroomWorld
            world=FamilyLivingroomWorld.__new__(FamilyLivingroomWorld)
            client=RecordedLivingroomQwen(p['port'],model_root=p['model_root'],timeout=1200.)
            world.__init__(repo,old['runtime'],out,p['seed'])
            trial=native_driver_class(version='v21')(world,old['private_policy'],old['max_native_seconds'],client,
                max_decisions=old['max_decisions'],passive_tail=old['passive_tail'])
            trial.run()
        elif case=='exercise':
            from household_state_bench.native_mesh_frames import verify_loaded_descriptor_binding
            from household_state_bench.exercise_attachment_v2 import InstalledManagersV2
            from household_state_bench.exercise_session_world_v4 import ExerciseSessionWorldV4
            from household_state_bench.exercise_session_water_upright_v14 import ExerciseSessionQwenV14
            from household_state_bench.public_scene_qwen import PublicSceneQwenClient
            for name in ('habitat.articulated_agents.mobile_manipulator','habitat.articulated_agents.robots.spot_robot',
                'habitat.articulated_agents.manipulator','habitat.articulated_agents.articulated_agent_base',
                'habitat.articulated_agents.humanoids.kinematic_humanoid',
                'habitat.articulated_agent_controllers.humanoid_rearrange_controller'):
                importlib.import_module(name)
            descriptor=verify_loaded_descriptor_binding(read(repo/old['descriptor_proof']['metadata']['path']),
                read(repo/old['descriptor_proof']['parent_launch']['path']))
            roles={r['role']:r for r in old['external_files']}
            managers=InstalledManagersV2(roles['grasp_manager'],roles['agent_manager'],roles['kinematic_relationship_manager'],
                diagnostic_path=records/'manager_code_binding.json')
            world=ExerciseSessionWorldV4.__new__(ExerciseSessionWorldV4)
            world.descriptor_binding,world.manager_contract=descriptor,managers
            world.floor_cover_provenance,world.execution_mode=old['floor_cover_source'],'qwen'
            world.__init__(repo,old['runtime']['path'],repo/old['layout'],out,p['seed'])
            result['setup_gate']=world.validate_session_setup()
            client=PublicSceneQwenClient(p['endpoint'],out/'qwen_model',max_tokens=192)
            trial=ExerciseSessionQwenV14(world,client,private_policy=old['private_policy'],
                max_seconds=old['max_native_seconds'],max_choices=old['max_choices'])
            result['native_task_result']=trial.run_session()
            result['task_success']=result['native_task_result'].get('current_native_terminal_pass')
        elif case=='dinner':
            # The legacy controller selector chooses the exact V11 dispatch path;
            # all actual model clients have already been bound to Kimi above.
            args=argparse.Namespace(**dict(old['native_controls'],repo=str(repo),out=str(out),
                runtime=old['external']['runtime']['path'],assets=old['assets'],seed=p['seed'],
                model_root=p['model_root'],port=p['port'],
                portion_stance_plan=old['external']['portion_stance_plan']['path'],
                wash_stance_plan=old['external']['wash_stance_plan']['path']))
            from household_state_bench.dinner_v11_protocol import validate_args
            validate_args(args)
            from household_state_bench.native_dinner_reference import run
            out.mkdir(parents=True,exist_ok=False);run(args)
            raw=read(out/'result.json');result['native_task_result']=raw
            helper=importlib.import_module('run_dinner_v9_qwen_worker_v1')
            closed=read(out/'owned_cleanup.json')['owned_environment_closed']is True
            result['task_success']=bool(helper.closed_current_terminal(raw,None,closed))
            result['owned_environment_closed']=closed
        elif case=='hygiene':
            spec=importlib.util.spec_from_file_location('matched_h3_operator',p['h3_operator_module'])
            h3=importlib.util.module_from_spec(spec);spec.loader.exec_module(h3)
            h3.verify_actual_parent(p,a.plan,a.lock_fd)
            native_plan=h3.runtime_plan(old,p)
            h3_plan_path=records/'h3_native_plan.json';save(h3_plan_path,native_plan)
            from run_hygiene_v3_reference import validate_files,pin
            validate_files(repo,h3_plan_path,sha(h3_plan_path),model_mode=True)
            World,Driver,prepare,Capture,Representation=h3.initialize_h3(repo,native_plan)
            world=World.__new__(World)
            World.__init__(world,repo,native_plan,out,geometry_survey_mode=False)
            prepared=prepare(world,read(pin(native_plan['garment_binding_config'])))
            garment=Representation(world,prepared.bindings)
            capture=Capture(world,prepared.bindings,out=world.out/'garment_qa',
                fixed_cameras=native_plan['garment_qa_cameras'],
                sensor_documents=pin(native_plan['garment_sensor_documents']))
            garment=capture.install_into(garment)
            trial=Driver(world,garment=garment);client=trial.client
            terminal=trial.run();result['native_task_result']=terminal
            from run_hygiene_v3_qwen import terminal_outcome
            h3_outcome=terminal_outcome(terminal);result['task_success']=h3_outcome['task_success']
            result.update(h3_original_outcome=h3_outcome,bed_rest_profile=native_plan['bed_rest_profile'],
                wearing_state_profile=native_plan['wearing_state_profile'],
                h3_native_plan_sha256=sha(h3_plan_path),public_driver_and_predicates_unchanged=True)
        else:raise ValueError('Unsupported explicit matched task')
    except BaseException as failure:
        error=repr(failure);traceback.print_exc()
    finally:
        if capture is not None:
            try:capture.close()
            except BaseException as e:cleanup.append('garment_QA: '+repr(e))
        if case=='dinner' and (out/'owned_cleanup.json').exists():
            # The actor owns its Env inside run(...). Its finally writes this
            # receipt on both success and exception; the operator must read it
            # on the exception path too, rather than falsely leaving closure
            # unproved and preventing the next independent arm from starting.
            try:
                actor_cleanup=read(out/'owned_cleanup.json')
                result['owned_environment_closed']=actor_cleanup.get('owned_environment_closed')is True
                result['actor_cleanup_receipt']=actor_cleanup
            except BaseException as e:cleanup.append('actor_cleanup_readback: '+repr(e))
        if case=='family' and trial is not None:
            try:trial.close()
            except BaseException as e:cleanup.append(repr(e))
        if world is not None and hasattr(world,'sim'):
            if case=='hygiene':
                try:
                    result['native_seconds']=float(world.sim.get_world_time())
                    result['native_tick']=getattr(world,'tick',None)
                except BaseException as e:cleanup.append('native_clock_readback: '+repr(e))
            else:
                result['native_seconds']=float(world.sim.get_world_time())
                result['native_tick']=getattr(world,'tick',None)
        if world is not None and hasattr(world,'env'):
            try:
                closed=world.close()
                if case=='hygiene':
                    result['actor_cleanup_receipt']=closed
                    result['owned_environment_closed']=closed.get('owned_environment_closed')is True
                    cleanup.extend('native_cleanup: '+str(e)for e in closed.get('errors',[]))
                else:result['owned_environment_closed']=True
            except BaseException as e:cleanup.append(repr(e))
        if case=='family' and (out/'evaluation_result.json').exists():
            raw=read(out/'evaluation_result.json');result['native_task_result']=raw
            result['task_success']=raw.get('success') is True
        if client is not None:
            result['model_calls']=getattr(client,'count',getattr(client,'completed_generation_http_responses',0))
            result['http_inflight']=getattr(client,'http_inflight',False)
            result['http_error']=getattr(client,'http_error',False)
        elif case=='dinner' and (out/'model_decisions.json').exists():
            result['model_calls']=len(read(out/'model_decisions.json'))
        error=error or getattr(trial,'error',None)
        result.update(error=error,cleanup_errors=cleanup,closed_unix=time.time())
        if error or cleanup or not result['owned_environment_closed']:
            result['task_success']=None
        elif case=='hygiene'and h3_outcome and h3_outcome['task_success']is None:
            result['status']=h3_outcome['status']
        else:result['status']='TASK_SUCCESS'if result['task_success']is True else'TASK_INCOMPLETE'
        save(records/'transport_binding.json',binding)
        save(records/'native_result.json',result)
        if out.exists():
            save(out/'actual_model_comparison_result.json',result)
            save(out/'matched_model_arm_plan.json',p)
            save(out/'model_transport_binding.json',binding)
        print(json.dumps(dict(task=case,status=result['status'],success=result['task_success'],
            model_calls=result['model_calls'],closed=result['owned_environment_closed'])),flush=True)
    return 0 if result['status']!='UNSCORED_RUNTIME_INTERRUPTION' else 1


if __name__=='__main__':sys.exit(main())
