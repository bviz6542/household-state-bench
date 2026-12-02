"""Exact saved RGB/history feedback probe; model inference only, no simulator.

Only counterfactual feedback requests are generated. Original baseline outputs
are read from saved R15 records, never regenerated. No closed-loop outcome is
measured by these independent saved-context queries.
"""
from pathlib import Path
import argparse,hashlib,json,os,socket,subprocess,sys,time
from urllib.request import Request,urlopen
S=Path('/home/users/junwoojung/household-state-bench')
UUID='GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
MODEL_PYTHON='/home/users/junwoojung/hri-proactive-poc-20261126/.venv/bin/python'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8')as f:json.dump(x,f,ensure_ascii=False,indent=2);f.write('\n')

def request_control(baseline,current):
    """Images, static prefix, controls and recorded-history fields stay exact."""
    a=json.loads(json.dumps(baseline));b=json.loads(json.dumps(current))
    ta=a['messages'][0]['content'][-1].pop('text');tb=b['messages'][0]['content'][-1].pop('text')
    assert a==b and len(a['messages'][0]['content'])==4
    marker='Own previous actions and execution feedback (last eight):\n'
    pa,ha=ta.split(marker);pb,hb=tb.split(marker);assert pa==pb
    old,new=json.loads(ha),json.loads(hb);assert len(old)==len(new)<=8
    changed=0
    for x,y in zip(old,new):
        u=dict(x);v=dict(y);xd=u.pop('detail',None);yd=v.pop('detail',None);assert u==v
        if xd!=yd:
            assert xd=='Current precondition rejected; literal actual WAIT: Transport precondition not met'
            assert yd.startswith('Current precondition rejected; literal actual WAIT: ALREADY_AT_REQUESTED_DESTINATION: ')
            assert 'no transport was performed.'in yd and 'MOVE 'not in yd
            changed+=1
    assert changed>0 and baseline!=current
    return changed

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plan',required=True);ap.add_argument('--plan-sha256',required=True);ap.add_argument('--execute',action='store_true');args=ap.parse_args()
    assert args.execute and __debug__ and sys.platform.startswith('linux')
    assert sha(args.plan)==args.plan_sha256;p=read(args.plan)
    assert p['kind']=='workspace_saved_feedback_v17'and p['native_episodes']==0 and len(p['cases'])==6
    assert sha(__file__)==p['operator_sha256']and p['training_steps']==0
    for path,h in p['pinned_files'].items():assert sha(path)==h,path
    for case in p['cases']:assert request_control(read(case['baseline_request']),read(case['new_request']))==case['changed_feedback_rows']
    out=Path(p['output']);assert out.is_relative_to(S/'outputs')and not out.exists()
    import fcntl
    lock=(S/'outputs/operator_records/pro6000_gpu0.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    sys.path.insert(0,str(Path(p['model_server_repo'])/'scripts'));import run_family_qwen_pilot as owned
    owner_path=S/'outputs/operator_records/gpu0_current_owner.json';prior=read(owner_path)
    for key in('pid','parent_pid','server_pid','native_pid','parent','server','native'):
        value=prior.get(key);value=value.get('pid')if isinstance(value,dict)else value
        assert type(value)is not int or owned.process(value)is None,('Previous owner still live',key)
    uuid,free=map(str.strip,subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(','))
    assert uuid==UUID and int(free)>=60000
    with socket.socket()as port:assert port.connect_ex(('127.0.0.1',p['port']))!=0
    out.mkdir();parent=owned.process(os.getpid());server=server_id=None;records=[];error=None;cleanup=[]
    def owner(status):
        row=dict(tag=p['case_id'],status=status,pid=os.getpid(),parent=parent,server=server_id,native=None,physical_gpu=0,gpu_lock_held=True,output=str(out),updated_unix=time.time())
        temp=owner_path.with_suffix('.tmp');temp.write_text(json.dumps(row)+'\n');temp.replace(owner_path)
    try:
        owner('MODEL_ONLY_SAVED_CONTEXT_PROBE')
        seed=S/'outputs/operator_records/workspace_saved_probe_seeds'/(str(p['order_seed'])+'.json')
        save(seed,dict(case_id=p['case_id'],parent=parent,plan_sha256=args.plan_sha256,seed_role='CPU request ordering only; no environment or training seed'))
        save(out/'plan.json',p)
        env=os.environ.copy()
        for key in('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','LD_LIBRARY_PATH','PYTHONOPTIMIZE'):env.pop(key,None)
        env.update(CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        command=[MODEL_PYTHON,str(Path(p['model_server_repo'])/'scripts/serve_family_qwen.py'),'--repo',p['model_server_repo'],'--model-root',p['model_root'],'--port',str(p['port']),'--startup-record',str(out/'server_startup.json')]
        with(out/'server.log').open('xb')as log:server=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),),start_new_session=True)
        server_id=owned.wait_child_identity(server,command);owner('MODEL_LOADING');health={};deadline=time.monotonic()+300
        while health.get('status')!='MODEL_READY':
            assert server.poll()is None and time.monotonic()<deadline
            try:
                with urlopen('http://127.0.0.1:%d/health'%p['port'],timeout=2)as f:health=json.load(f)
            except OSError:time.sleep(.5)
        assert health['pid']==server.pid and health['revision']==p['model_revision']and health['gpu_uuid']==UUID and health['trainable_parameters']==0
        save(out/'server_health.json',health);owner('GENERATING_SIX_COUNTERFACTUAL_REQUESTS')
        for case in p['cases']:
            folder=out/'cases'/case['case_id'];payload=read(case['new_request']);save(folder/'request.json',payload);started=time.time()
            body=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode('utf-8')
            with urlopen(Request('http://127.0.0.1:%d/v1/chat/completions'%p['port'],data=body,headers={'Content-Type':'application/json'}),timeout=1200)as f:raw=f.read()
            (folder/'response_bytes.json').write_bytes(raw);response=json.loads(raw);text=response['choices'][0]['message']['content'];assert isinstance(text,str)
            baseline=read(case['baseline_response']);oldtext=baseline['choices'][0]['message']['content']
            record=dict(case_id=case['case_id'],source_decision_index=case['source_decision_index'],source_native_seconds=case['source_native_seconds'],target_item=case['target_item'],raw_response=text,baseline_raw_response=oldtext,strict_action=text.strip()if text.strip()in p['grammar']else None,baseline_strict_action=oldtext.strip()if oldtext.strip()in p['grammar']else None,changed_feedback_rows=case['changed_feedback_rows'],wall_seconds=time.time()-started,new_native=0,output_repaired=False,hardmask=False)
            records.append(record);save(folder/'record.json',record)
            progress=out/'progress.json';tmp=out/'progress.tmp';tmp.write_text(json.dumps(dict(actual_responses=len(records),total=6,native_episodes=0))+'\n');tmp.replace(progress)
    except BaseException as failure:error=repr(failure)
    finally:
        try:owned.stop_owned(server,server_id)
        except BaseException as failure:cleanup.append(dict(role='server',error=repr(failure),identity=server_id))
        save(out/'summary.json',dict(status='COMPLETE'if error is None and len(records)==6 and not cleanup else'ERROR',error=error,records=records,actual_responses=len(records),native_episodes=0,training_steps=0,cleanup_errors=cleanup,server=server_id,parent=parent,independent_peer_review=False,scope='Six saved-context counterfactual responses, not a new cooperative rollout/outcome. Baseline responses were not regenerated.'))
        owner_path.write_text(json.dumps(dict(tag=p['case_id'],status='RELEASED'if not cleanup else'CLEANUP_INCOMPLETE',pid=None if not cleanup else os.getpid(),server=None if not cleanup else server_id,native=None,last_parent=parent,physical_gpu=0,gpu_lock_held=False if not cleanup else True,output=str(out),cleanup_errors=cleanup))+'\n')
        lock.close()
    if error:raise RuntimeError(error)

if __name__=='__main__':main()
