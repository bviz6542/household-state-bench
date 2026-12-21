"""Prepare/execute one owned original-Kimi four-task comparison batch on GPU0.

Fresh matched-model arms have their own immutable condition ledger. Existing
Qwen seed reservations and outputs are never reused as writable reservations.
One public-input retry is allowed. The original task and weights stay fixed.
"""
import argparse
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

BASE=Path(os.environ['HSB_ROOT']).resolve()
RECORDS=BASE/'outputs/operator_records'
JOB=RECORDS/os.environ.get('HSB_RECHECK_JOB','kimi_guard_20261221_v1')
MODEL=BASE/'models/Kimi-VL-A3B-Instruct/398eede0903cd983a2bfa0cc634e9ac1d843f375'
PYTHON=BASE/'external/runtime_envs/kimi_vl_pro6000_v1/bin/python'
NATIVE=Path(os.environ['HSB_NATIVE_PYTHON'])
LOCK=RECORDS/'pro6000_gpu0.lock';OWNER=RECORDS/'gpu0_current_owner.json'
UUID=os.environ['HSB_GPU0_UUID']
BASELINES=dict(workspace='workspace_v7b_qwen27b_v1_control/group_plan.json',
    exercise='exercise_complete_v14_gpu2_qwen_s107360001_control/group_plan.json',
    dinner='dinner_v11_main_full_horizon_s115710003_control/group_plan_v1.json',
    family='family_v21_main_qwen27b_v1_control/group_plan.json')


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v,fresh=False):
    p=Path(p)
    if fresh:
        with p.open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
    else:
        tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()))
        tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)


def environment(native=False):
    env=os.environ.copy()
    for k in ('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','PYTHONOPTIMIZE','LD_LIBRARY_PATH',
              'HSB_PRO6000_GPU_PROFILE','HSB_GPU2_MAPPING_PROOF','HSB_GPU2_MAPPING_SHA256'):
        env.pop(k,None)
    env.update(CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    if native:env.update(LD_LIBRARY_PATH=str(NATIVE.parent.parent/'lib'),
        __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/10_nvidia.json')
    return env


def load_owned(path):
    s=importlib.util.spec_from_file_location('exact_owned_process_helpers',path)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def gpu_gate(minimum):
    uuid,free=map(str.strip,subprocess.check_output(['nvidia-smi','-i','0',
        '--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(','))
    if uuid!=UUID or int(free)<minimum:raise RuntimeError('GPU0 UUID/free-memory admission failed')
    return dict(uuid=uuid,free_mib=int(free),minimum_mib=minimum,unix=time.time())


def prepare(operator):
    assert JOB.is_dir() and not (JOB/'batch_plan.json').exists()
    download=RECORDS/'kimi_vl_a3b_download_v1/verification.json'
    runtime=RECORDS/'kimi_comparison_20261204_v1/runtime_CPU_verification.json'
    assert read(runtime)['status']=='ISOLATED_KIMI_CPU_IMPORT_PASS'
    d=read(download);assert d['status']=='DOWNLOAD_VERIFIED' and d['target']==str(MODEL)
    for row in d['files']:
        f=MODEL/row['path'];assert f.is_file() and f.stat().st_size==row['bytes']
        if f.suffix in ('.py','.json','.jinja'):assert sha(f)==row['sha256']
    source_paths=[operator/'scripts'/n for n in ('serve_kimi_comparison_v1.py',
        'run_kimi_comparison_native_v1.py','run_kimi_comparison_group_v1.py')]
    binding=operator/'src/household_state_bench/kimi_comparison_transport_v1.py'
    source_paths.extend([binding,operator/'scripts/kimi_guard_v2.py'])
    source_pins={str(p):sha(p)for p in source_paths}
    cases=[]
    for case in os.environ.get('HSB_CASES','exercise,family,workspace,dinner').split(','):
        path=BASELINES[case]
        gp=RECORDS/path;g=read(gp);wp=Path(g['worker_plan']);w=read(wp)
        closed=Path(g['records'])/'group_result.json';c=read(closed)
        assert c['status']=='OWNED_TASK_CLOSED' and c['native_pid_absent'] and c['server_pid_absent'] and not c['cleanup_errors']
        assert subprocess.check_output(['git','-C',g['repo'],'rev-parse','HEAD'],text=True).strip()==g['main_commit']
        for p,h in g['pinned_files'].items():assert sha(p)==h,p
        records=JOB/(case+'_arm1');out=Path(g['repo'])/'outputs'/(JOB.name+'_'+case+'_s'+str(w['seed']))
        ledger=RECORDS/'matched_model_arm_seed_reservations'/JOB.name/(case+'_kimi_s'+str(w['seed'])+'.json')
        assert not records.exists() and not out.exists() and not ledger.exists()
        pins=dict(g['pinned_files']);pins.update(source_pins)
        for p in (gp,wp,closed,download,runtime):pins[str(p)]=sha(p)
        p=dict(schema='kimi_matched_native_arm_v1',task_id=case,baseline_group_plan=str(gp),
            baseline_group_sha256=sha(gp),baseline_worker_plan=str(wp),baseline_group_result=str(closed),
            baseline_main_commit=g['main_commit'],baseline_physical_gpu=2 if case=='exercise'else 0,
            baseline_output=g['output'],seed=w['seed'],matched_arm_not_retry=True,
            seed_ledger=str(ledger),physical_gpu=0,shared_lock=str(LOCK),
            output=str(out),records=str(records),native_python=str(NATIVE),port=19271,
            endpoint='http://127.0.0.1:19271',model_root=str(MODEL),download_verification=str(download),
            transport_binding=str(binding),pinned_files=pins,
            comparison_controls='Exact original task source/layout/policy/seed/cameras/public text/own8/budget, guard_v2 max48 greedy and one format/rejection requery; original model-specific processor retained.',
            hardware_caveat='Exercise baseline usedGPU2; Kimi physicalGPU0 as user requires. Compare initial actual observations rather than assuming pixel equality.')
        target=JOB/(case+'_plan.json');save(target,p,fresh=True)
        cases.append(dict(task=case,plan=str(target),sha256=sha(target)))
    plan=dict(schema='kimi_original_four_task_batch_v1',training=False,operator_source_pins=source_pins,
        cases=cases,port=19271,model_root=str(MODEL),model_python=str(PYTHON),native_python=str(NATIVE),
        owned_helper=str(Path(read(RECORDS/BASELINES['workspace'])['repo'])/'scripts/run_family_qwen_pilot.py'),
        request_helper=str(Path(read(RECORDS/BASELINES['workspace'])['repo'])/'scripts/serve_family_qwen.py'),
        server=str(source_paths[0]),worker=str(source_paths[1]),records=str(JOB/'batch_group'),
        revision='398eede0903cd983a2bfa0cc634e9ac1d843f375',
        no_automatic_retries=True,pending_hygiene='Requires latest qualified H3 Qwen baseline; not silently replaced by an old task.')
    save(JOB/'batch_plan.json',plan,fresh=True)
    save(JOB/'CPU_preparation.json',dict(status='PREPARED_NOT_EXECUTED',batch_plan_sha256=sha(JOB/'batch_plan.json'),
        task_ids=[r['task']for r in cases],native=0,model=0,GPU=0),fresh=True)
    print('CPU_BATCH_PREPARED '+sha(JOB/'batch_plan.json'))


def execute(path,expected,wait_seconds):
    assert sha(path)==expected
    p=read(path);records=Path(p['records']);records.mkdir(exist_ok=False)
    for f,h in p['operator_source_pins'].items():assert sha(f)==h
    owned=load_owned(p['owned_helper'])
    import fcntl
    lock=LOCK.open('a+');deadline=time.monotonic()+wait_seconds
    save(records/'launch.json',dict(pid=os.getpid(),manual_batch=True,automatic_retry=False,
        status='WAITING_FOR_EXISTING_GPU0_OWNER',started_unix=time.time(),plan_sha256=expected),fresh=True)
    acquired=False;server=native=server_id=native_id=None;errors=[];completed=[]
    try:
        while not acquired:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);acquired=True
            except BlockingIOError:
                if time.monotonic()>=deadline:raise RuntimeError('Existing GPU0 owner still active; no model/native/seed started')
                time.sleep(5)
        prior=read(OWNER)if OWNER.exists()else{}
        # A prior owner may be publishing its final receipt after its child exits.
        for k in ('pid','parent_pid','native_pid','server_pid','parent','server','native'):
            v=prior.get(k);pid=v.get('pid')if isinstance(v,dict)else v
            if type(pid)is int and pid!=os.getpid() and owned.process(pid)is not None:
                raise RuntimeError('Prior owner identity remains live; never signal/adopt it')
        admission=gpu_gate(42000);save(records/'admission.json',admission,fresh=True)
        with socket.socket()as s:s.bind(('127.0.0.1',p['port']))
        parent_id=owned.process(os.getpid())
        cmd=[p['model_python'],'-B',p['server'],'--model-root',p['model_root'],'--port',str(p['port']),
            '--startup-record',str(records/'server_startup.json'),'--request-helper',p['request_helper']]
        with (records/'server.log').open('xb')as log:
            server=subprocess.Popen(cmd,env=environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                pass_fds=(lock.fileno(),),start_new_session=True)
        server_id=owned.wait_child_identity(server,cmd)
        save(records/'server_launch.json',server_id,fresh=True)
        save(OWNER,dict(status='KIMI_COMPARISON_MODEL_LOADING',parent=parent_id,server=server_id,native=None,
            physical_gpu=0,gpu_uuid=UUID,gpu_lock_held=True,records=str(records)))
        end=time.monotonic()+900
        while True:
            assert server.poll()is None and time.monotonic()<end,'Kimi model load failed; no reload'
            try:
                with urlopen('http://127.0.0.1:'+str(p['port'])+'/health',timeout=3)as f:health=json.load(f)
                break
            except OSError:time.sleep(.5)
        assert health['pid']==server.pid and health['model']=='moonshotai/Kimi-VL-A3B-Instruct'
        assert health['revision']==p['revision'] and health['physical_gpu']==0 and not health['training']
        assert health['counts']==dict(requests=0,errors=0)
        save(records/'server_ready.json',health,fresh=True)
        for row in p['cases']:
            assert sha(row['plan'])==row['sha256'];case=read(row['plan'])
            for f,h in case['pinned_files'].items():assert sha(f)==h,f
            cr=Path(case['records']);cr.mkdir(exist_ok=False)
            gpu_gate(4096)
            assert not Path(case['output']).exists() and not Path(case['seed_ledger']).exists()
            cmd=[p['native_python'],'-B',p['worker'],'--plan',row['plan'],'--plan-sha256',row['sha256'],
                 '--lock-fd',str(lock.fileno())]
            with (cr/'native.log').open('xb')as log:
                native=subprocess.Popen(cmd,env=environment(native=True),cwd=read(case['baseline_worker_plan'])['repo'],
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),),start_new_session=True)
            ledger=Path(case['seed_ledger']);ledger.parent.mkdir(parents=True,exist_ok=True)
            save(ledger,dict(seed=case['seed'],task=case['task_id'],model_arm='kimi',
                matched_model_arm_not_retry=True,baseline_group_sha256=case['baseline_group_sha256'],
                parent_pid=os.getpid(),native_pid=native.pid,plan_sha256=row['sha256'],unix=time.time()),fresh=True)
            native_id=owned.wait_child_identity(native,cmd)
            save(cr/'native_launch.json',native_id,fresh=True)
            save(OWNER,dict(status='KIMI_COMPARISON_NATIVE_'+row['task'],parent=parent_id,server=server_id,
                native=native_id,physical_gpu=0,gpu_uuid=UUID,gpu_lock_held=True,records=str(records)))
            code=native.wait()
            assert owned.process(native.pid)is None
            outcome=read(cr/'native_result.json')if(cr/'native_result.json').exists()else{}
            with urlopen('http://127.0.0.1:'+str(p['port'])+'/health',timeout=3)as f:health=json.load(f)
            complete=dict(task=row['task'],returncode=code,native_pid_absent=True,result=outcome,server_health=health)
            save(cr/'group_result.json',complete,fresh=True);completed.append(complete)
            save(records/'progress.json',dict(completed_tasks=completed,status='RUNNING',unix=time.time()))
            assert outcome.get('owned_environment_closed')is True,'Native closure not proved; preserve interruption'
            assert not outcome.get('http_inflight') and not outcome.get('http_error')
            assert health['counts']['errors']==0,'Model HTTP error; stop rather than retry'
            # An actually closed task/physical error is preserved separately;
            # it is never retried or counted as a model task failure.
    except BaseException as error:
        errors.append(repr(error))
        import traceback;traceback.print_exc()
    finally:
        if native is not None and native.poll()is None:native.wait()
        if server is not None:
            try:owned.stop_owned(server,server_id)
            except BaseException as error:errors.append('OWNED_SERVER_CLEANUP '+repr(error))
        summary=dict(status='BATCH_CLOSED'if not errors else'BATCH_INTERRUPTED',errors=errors,
            completed_tasks=completed,server_pid_absent=server is None or server.poll()is not None,
            native_pid_absent=native is None or native.poll()is not None,closed_unix=time.time(),
            physical_gpu=0,training=False,automatic_retries=0,plan_sha256=expected)
        save(records/'batch_result.json',summary,fresh=True)
        if acquired:
            absent=summary['server_pid_absent'] and summary['native_pid_absent']
            save(OWNER,dict(status='RELEASED_KIMI_COMPARISON'if absent else'CLEANUP_INCOMPLETE',
                pid=None if absent else os.getpid(),gpu_lock_held=not absent,
                server=server_id,native=native_id,last_parent_pid=os.getpid(),
                records=str(records),physical_gpu=0,gpu_uuid=UUID))
        lock.close()
    print(json.dumps(dict(status=summary['status'],completed=len(completed),errors=errors)),flush=True)
    return 0 if not errors else 1


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepare',action='store_true');ap.add_argument('--operator-root')
    ap.add_argument('--plan');ap.add_argument('--plan-sha256');ap.add_argument('--execute',action='store_true')
    ap.add_argument('--wait-seconds',type=int,default=21600);a=ap.parse_args()
    if a.prepare:
        assert not a.execute;prepare(Path(a.operator_root))
    else:
        assert a.execute and sys.platform.startswith('linux') and __debug__
        sys.exit(execute(a.plan,a.plan_sha256,a.wait_seconds))
