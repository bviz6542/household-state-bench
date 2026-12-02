"""One manual parent holding GPU0 flock over its owned model and native child."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p);tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)

def main():
    a=argparse.ArgumentParser();a.add_argument('--plan',required=True);a.add_argument('--plan-sha',required=True)
    v=a.parse_args();assert sha(v.plan)==v.plan_sha;p=read(v.plan);root=Path(p['repo']);out=Path(p['records'])
    assert p['schema']=='exercise_static_grammar_pilot_v7' and p['training'] is False
    assert p['physical_gpu']==0 and p['max_choices']==48 and p['max_seconds']==240
    assert not out.exists() and not Path(p['output']).exists()
    for row in p['source_files']:assert sha(root/row['path'])==row['sha256'],row['path']
    assert sha(p['reference_review']['path'])==p['reference_review']['sha256']
    review=read(p['reference_review']['path']);assert review['frames']==564 and review['status']=='ROOT_FULL_REFERENCE_RAW_CONSISTENCY_PASS'
    out.mkdir(parents=True)
    write(out/'progress.json',dict(stage='WAITING_KERNEL_LEASE',parent_pid=os.getpid(),model_calls=0,Env=0))
    lease=Path(p['shared_lock']).open('a+');fcntl.flock(lease,fcntl.LOCK_EX)
    owner=Path(p['owner']);old=read(owner)if owner.exists()else{}
    for key in ('pid','parent_pid','server_pid','native_pid'):
        pid=old.get(key)
        if pid and int(pid)!=os.getpid() and Path('/proc',str(int(pid))).exists():raise RuntimeError('Previous healthy owner remains')
    uuid,free=[s.strip()for s in subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')]
    assert uuid==p['gpu_uuid'] and int(free)>=60000
    model=read(p['download_receipt']);runtime=read(p['runtime_receipt'])
    assert model['status']=='DOWNLOAD_VERIFIED' and runtime['status']=='ISOLATED_RUNTIME_CPU_IMPORT_PASS'
    assert model['revision']=='1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
    assert model['target']==p['model_root'] and runtime['python']==p['model_python']
    # Reuse completed SHA verification; only manifest file presence/sizes, no 55GB rehash.
    for row in model['files']:
        path=Path(p['model_root'])/row['path'];assert path.is_file() and path.stat().st_size==row['bytes']
    ledger=Path(p['seed_ledger']);ledger.parent.mkdir(parents=True,exist_ok=True)
    with ledger.open('x')as f:json.dump(dict(seed=p['seed'],parent_pid=os.getpid(),plan_sha256=v.plan_sha),f)
    spec=importlib.util.spec_from_file_location('owned_model_process_tools',root/'scripts/run_family_qwen_pilot.py')
    process_tools=importlib.util.module_from_spec(spec);spec.loader.exec_module(process_tools)
    env=os.environ.copy()
    for key in ('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','PYTHONOPTIMIZE','LD_LIBRARY_PATH'):env.pop(key,None)
    env.update(CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
               HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    server=native=None;identity=None;result=dict(status='PARENT_ERROR',pid=os.getpid(),plan_sha256=v.plan_sha)
    try:
        with socket.socket()as s:s.bind(('127.0.0.1',p['port']))
        command=[p['model_python'],str(root/'scripts/serve_exercise_static_grammar_v7.py'),'--repo',str(root),
            '--model-root',p['model_root'],'--port',str(p['port']),'--startup-record',str(out/'server_startup.json'),'--grammar-contract',str(root/p['grammar_contract']['path'])]
        serverlog=(out/'server.log').open('x')
        server=subprocess.Popen(command,env=env,cwd=root,stdout=serverlog,stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),))
        identity=process_tools.wait_child_identity(server,command)
        write(out/'server_launch.json',identity)
        write(owner,dict(status='EXERCISE_QWEN_MODEL_LOADING',pid=os.getpid(),server_pid=server.pid,
            physical_gpu=0,gpu_lock_held=True,output=p['output']))
        deadline=time.monotonic()+600
        while not (out/'server_startup.json').exists():
            if server.poll()is not None:raise RuntimeError('Owned model server exited during load')
            if time.monotonic()>deadline:raise TimeoutError('Model load exceeded600wallseconds')
            time.sleep(1)
        with urlopen('http://127.0.0.1:%d/health'%p['port'],timeout=10)as r:health=json.load(r)
        assert health['status']=='MODEL_READY' and health['model']== 'Qwen/Qwen3.8-27B'
        assert health['decoding_condition']==p['decoding_condition']
        write(out/'model_health.json',health)
        nativeenv=env.copy();nativeenv['LD_LIBRARY_PATH']=p['native_lib']
        nativeenv['__EGL_VENDOR_LIBRARY_FILENAMES']=p['egl_vendor']
        command=[p['native_python'],str(root/p.get('native_script','scripts/run_exercise_qwen_native_v1.py')),
            '--plan',v.plan,'--plan-sha',v.plan_sha,'--parent-lock-fd',str(lease.fileno()),'--parent-pid',str(os.getpid())]
        native=subprocess.Popen(command,env=nativeenv,cwd=root,stdout=(out/'native.log').open('x'),
                                stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),))
        write(out/'native_launch.json',dict(pid=native.pid,argv=command,created_unix=time.time()))
        write(owner,dict(status='EXERCISE_QWEN_CLOSED_LOOP',pid=os.getpid(),server_pid=server.pid,
            native_pid=native.pid,physical_gpu=0,gpu_lock_held=True,output=p['output']))
        write(out/'progress.json',dict(stage='NATIVE_CLOSED_LOOP',parent_pid=os.getpid(),native_pid=native.pid,server_pid=server.pid))
        code=native.wait()
        result.update(status='OWNED_NATIVE_EXIT',native_returncode=code,native_result=read(out/'native_result.json'),
                      native_pid_absent=not Path('/proc',str(native.pid)).exists())
    except BaseException as exc:result.update(error=repr(exc))
    finally:
        if native is not None and native.poll()is None:
            # Do not release a group while an owned native simulation remains alive.
            native.wait()
        if server is not None:process_tools.stop_owned(server,identity)
        result.update(server_pid_absent=server is None or server.poll()is not None,closed_unix=time.time())
        write(out/'parent_result.json',result)
        write(owner,dict(status='RELEASED_EXERCISE_QWEN',pid=None,last_pid=os.getpid(),gpu_lock_held=False,
                         output=p['output'],updated_at=time.time()))
        lease.close()
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
