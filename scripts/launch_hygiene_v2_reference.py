"""Manually invoked parent for one frozen model-free complete V2 scripted reference."""
from pathlib import Path
import argparse,copy,fcntl,hashlib,importlib.util,json,os,subprocess,sys,time

S=Path('/home/users/junwoojung/household-state-bench')
LOCK=S/'outputs/operator_records/pro6000_gpu0.lock'
OWNER=S/'outputs/operator_records/gpu0_current_owner.json'
NATIVE='/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python'
UUID='GPU-87736b57-143b-db07-62c0-3ab60b4165d8'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,a):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(a,f,ensure_ascii=False,indent=2);f.write('\n')


def main():
    if not __debug__:
        raise ValueError('Nonoptimized parent execution is mandatory')
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True)
    ap.add_argument('--manifest-sha256',required=True);ap.add_argument('--execute',action='store_true');a=ap.parse_args()
    assert a.execute and sha(a.manifest)==a.manifest_sha256
    m=read(a.manifest);assert m['kind']=='ONE_HYGIENE_V2_SCRIPTED_REFERENCE' and m['model_calls']==0 and m['training'] is False
    assert sha(__file__)==m['parent_source_sha256'] and m['gpu_uuid']==UUID and m['physical_gpu']==0
    for path,d in m['pinned_files'].items():assert sha(path)==d,('File changed',path)
    for p in m['source_reviews']:
        r=read(p['path']);assert sha(p['path'])==p['sha256'] and r['status']=='PASS',('Review not PASS',p['path'])
    output_root=(S/'outputs').resolve();control_root=Path(a.manifest).resolve().parent
    assert Path(__file__).resolve()==control_root/'launch_hygiene_v2_reference.py'
    assert control_root.is_relative_to((S/'outputs/operator_records').resolve())
    out=Path(m['output']).resolve();assert out.is_relative_to(output_root) and not out.exists()
    case=m['case'];template=read(case['plan_template']);assert template['geometry_survey_mode'] is False
    repo=Path(case['repo']).resolve();control=Path(case['operator_dir']).resolve()
    assert repo.is_relative_to((S/'task_worktrees').resolve())
    assert control.is_relative_to(control_root) and control!=control_root and not control.exists()
    native_output=Path(template['output']).resolve()
    assert native_output.is_relative_to(repo/'outputs') and not native_output.exists() and template['mode']=='reference'
    helper=Path(m['owned_helper']);assert sha(helper)==m['owned_helper_sha256']
    spec=importlib.util.spec_from_file_location('hygiene_v2_owned',helper);owned=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=owned;spec.loader.exec_module(owned)
    lock=LOCK.open('a+b');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=read(OWNER)
    for key in ('pid','parent_pid','native_pid','server_pid','parent','native','server'):
        v=previous.get(key);v=v.get('pid') if isinstance(v,dict) else v
        assert type(v) is not int or owned.process(v) is None,('Previous owner still live',key,v)
    uuid,free=[x.strip() for x in subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')]
    assert uuid==UUID and int(free)>=4096
    parent=owned.process(os.getpid());assert parent
    out.mkdir(parents=True,exist_ok=False);child=None;identity=None;error=None;result={};cleanup=[]
    def owner(status):
        OWNER.write_text(json.dumps(dict(tag=m['tag'],status=status,pid=os.getpid(),parent=parent,native=identity,
            server=None,gpu_lock_held=True,physical_gpu=0,gpu_uuid=UUID,output=str(out),updated_unix=time.time()),indent=2)+'\n')
    try:
        owner('OWNED_HYGIENE_V2_FULL_SCRIPTED_REFERENCE')
        seed=S/'outputs/operator_records/three_task_seed_reservations'/(str(template['seed'])+'.json')
        write(seed,dict(seed=template['seed'],case_id=template['case_id'],parent_pid=os.getpid(),manifest_sha256=a.manifest_sha256))
        p=copy.deepcopy(template);p['parent']=dict(pid=parent['pid'],start_tick=parent['start_tick'],argv=parent['argv'],
            shared_gpu0_fd=lock.fileno(),shared_lock_path=str(LOCK))
        p['seed_reservation']=dict(path=str(seed),sha256=sha(seed))
        control.mkdir(parents=True,exist_ok=False)
        plan=control/'plan.json';write(plan,p);plan_sha=sha(plan)
        command=[NATIVE,str(Path(case['repo'])/'scripts/run_hygiene_v2_reference.py'),'--repo',case['repo'],
            '--plan',str(plan),'--plan-sha256',plan_sha,'--parent-control',str(control/'parent_control.json'),
            '--parent-lock-fd',str(lock.fileno()),'--execute']
        write(control/'parent_control.json',dict(parent_pid=os.getpid(),plan_path=str(plan),plan_sha256=plan_sha,
            shared_gpu0_fd=lock.fileno(),actual_command=command,source_manifest_sha256=a.manifest_sha256))
        env=os.environ.copy()
        for k in ('PYTHONHOME','PYTHONPATH','PYTHONUSERBASE','PYTHONOPTIMIZE','LD_LIBRARY_PATH'):env.pop(k,None)
        env.update(CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1',LD_LIBRARY_PATH='/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/lib')
        with (control/'native.log').open('xb') as log:
            child=subprocess.Popen(command,cwd=case['repo'],env=env,stdin=subprocess.DEVNULL,stdout=log,
                stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),),start_new_session=True)
        identity=owned.wait_child_identity(child,command);owner('RUNNING_HYGIENE_V2_FULL_SCRIPTED_REFERENCE')
        write(out/'native_launch.json',dict(identity=identity,command=command,actual_launch_unix=time.time(),
            seed=template['seed'],plan_sha256=plan_sha))
        deadline=time.monotonic()+m['wall_limit_seconds']
        while child.poll() is None:
            assert time.monotonic()<deadline,'Owned reference wall limit'
            time.sleep(.25)
        child.wait();result_path=Path(p['output'])/'result.json'
        result=read(result_path) if result_path.exists() else {}
        write(control/'parent_exit.json',dict(returncode=child.returncode,identity=identity,pid_absent=owned.process(child.pid) is None,
            result_status=result.get('status'),result_sha256=sha(result_path) if result_path.exists() else None))
        if child.returncode!=0:raise RuntimeError('V2 scripted reference child exited nonzero: '+str(child.returncode))
        assert result.get('status')=='V2_CURRENT_TERMINAL_AND_OWNED_ENV_CLOSE_VERIFIED'
        assert result['cleanup']['owned_environment_closed'] and not result['cleanup'].get('errors')
        assert result['full_reference_completed'] is True and result['current_terminal']['current_terminal_verified'] is True
        assert result['model_calls']==result['training_steps']==0
    except BaseException as failure:error=repr(failure)
    finally:
        try:owned.stop_owned(child,identity)
        except BaseException as failure:cleanup.append(repr(failure))
        write(out/'summary.json',dict(status='SCRIPTED_REFERENCE_AND_OWNED_CLOSE_VERIFIED' if error is None and not cleanup else 'BLOCKED_OR_EXECUTION_ERROR_NOT_MODEL_RESULT',
            error=error,owned_cleanup_errors=cleanup,parent=parent,native=identity,raw_result_status=result.get('status'),
            full_task_success=error is None and not cleanup and result.get('full_reference_completed') is True,
            full_reference_completed=result.get('full_reference_completed') is True,model_calls=0,training_steps=0))
        OWNER.write_text(json.dumps(dict(tag=m['tag'],status='RELEASED' if not cleanup else 'CLEANUP_INCOMPLETE',
            pid=None if not cleanup else os.getpid(),parent=None if not cleanup else parent,
            native=None if not cleanup else identity,server=None,last_parent=parent,physical_gpu=0,
            gpu_lock_held=bool(cleanup),output=str(out),cleanup_errors=cleanup,updated_unix=time.time()),indent=2)+'\n')
        lock.close()
    if error or cleanup:raise RuntimeError(str(error or cleanup))


if __name__=='__main__':main()
