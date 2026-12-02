"""Manual one-shot GPU0 flock owner; no retry or model/other-job signals."""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path

S=Path('/home/users/junwoojung/household-state-bench')
UUID='GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
NATIVE='/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plan',required=True);ap.add_argument('--plan-sha256',required=True);a=ap.parse_args()
    assert __debug__ and sys.platform.startswith('linux')
    p=Path(a.plan);assert hashlib.sha256(p.read_bytes()).hexdigest()==a.plan_sha256
    plan=json.loads(p.read_text());record=Path(plan['record']);assert record.is_relative_to(S/'outputs/operator_records')
    assert not Path(plan['output']).exists()and not (record/'launch.json').exists()
    for relative,digest in plan['controls']['source_sha256'].items():assert hashlib.sha256((Path(plan['repo'])/relative).read_bytes()).hexdigest()==digest,relative
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==plan['parent_sha256']
    if plan['kind']=='reference':
        proof=plan['pose_prerequisite'];q=Path(proof['path'])
        assert hashlib.sha256(q.read_bytes()).hexdigest()==proof['sha256']
        result=json.loads(q.read_text())
        assert result['status']=='THREE_SEATED_POSES_PASS'and result['restored']and result['native_steps']==0
        assert {x['kind']for x in result['rows']}=={'save_session','connect_dock','resume_work'}
        assert all(x['audit']['packing_work_pose_fit']for x in result['rows'])
        proof=plan['route_prerequisite'];q=Path(proof['path']);assert hashlib.sha256(q.read_bytes()).hexdigest()==proof['sha256']
        routes=json.loads(q.read_text());assert routes['status']=='READ_ONLY_ROUTE_PROBE_COMPLETE'
        needed={(1,'laptop'),(0,'laptop'),(0,'keyboard'),(0,'mouse'),(0,'usb_dock'),(0,'usb_cable')}
        assert all(x['supported']for x in routes['rows']if(x['uid'],x['item'])in needed)
    lock=(S/'outputs/operator_records/pro6000_gpu0.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.path.insert(0,str(S/'task_worktrees/exercise-reference-v2-r3/scripts'));import run_family_qwen_pilot as owned
    owner_path=S/'outputs/operator_records/gpu0_current_owner.json';prior=json.loads(owner_path.read_text())
    for k in('pid','parent_pid','server_pid','native_pid','parent','server','native'):
        value=prior.get(k);value=value.get('pid')if isinstance(value,dict)else value
        assert type(value)is not int or owned.process(value)is None,('Previous owner live',k)
    uuid,free=map(str.strip,subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(','))
    assert uuid==UUID and int(free)>=4096
    record.mkdir(parents=True,exist_ok=True)
    ledger=S/'outputs/operator_records/workspace_seated_seeds';ledger.mkdir(exist_ok=True)
    with (ledger/(str(plan['seed'])+'.json')).open('x')as f:json.dump(dict(plan_sha256=a.plan_sha256,kind=plan['kind']),f)
    parent=owned.process(os.getpid());child=None;identity=None;cleanup=[];code=None
    env=os.environ.copy()
    for k in('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','PYTHONOPTIMIZE'):env.pop(k,None)
    env.update(CUDA_VISIBLE_DEVICES='0',LD_LIBRARY_PATH='/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/lib',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',__EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/10_nvidia.json')
    command=[NATIVE,str(Path(plan['repo'])/'scripts/run_workspace_natural_carry_v5.py'),'--plan',str(p),'--plan-sha256',a.plan_sha256,'--lock-fd',str(lock.fileno())]
    try:
        with (record/'native.log').open('xb')as log:child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,pass_fds=(lock.fileno(),),start_new_session=True)
        identity=owned.wait_child_identity(child,command)
        launch=dict(parent=parent,native=identity,plan_sha256=a.plan_sha256,kind=plan['kind'],seed=plan['seed'],registered_unix=time.time(),physical_gpu=0,gpu_uuid=UUID)
        (record/'launch.json').write_text(json.dumps(launch,indent=2)+'\n')
        owner_path.write_text(json.dumps(dict(status='WORKSPACE_SEATED_V4',pid=os.getpid(),parent=parent,native=identity,gpu_lock_held=True,output=plan['output']))+'\n')
        code=child.wait(timeout=1800)
    finally:
        try:owned.stop_owned(child,identity)
        except BaseException as error:cleanup.append(repr(error))
        (record/'owned_exit.json').write_text(json.dumps(dict(parent=parent,native=identity,native_absent=identity is None or owned.process(identity['pid'])is None,returncode=code,cleanup_errors=cleanup))+'\n')
        owner_path.write_text(json.dumps(dict(status='RELEASED_WORKSPACE_V4'if not cleanup else'CLEANUP_INCOMPLETE',pid=None if not cleanup else os.getpid(),last_parent=parent,gpu_lock_held=bool(cleanup)))+'\n')
        lock.close()
    if code!=0 or cleanup:raise RuntimeError('Owned native reference/probe failed; preserve raw, no automatic retry')


if __name__=='__main__':main()
