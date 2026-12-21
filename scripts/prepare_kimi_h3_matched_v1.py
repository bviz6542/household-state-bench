"""CPU-freeze one NEW H3 Kimi arm only after actual qualified Qwen closure.

No simulator/model/GPU admission or seed reservation. --prepare is not execute.
The old four-arm namespace and all existing ledgers are immutable.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import os
import subprocess
import sys

BASE=Path(os.environ['HSB_ROOT']).resolve()
MODEL=BASE/'models/Kimi-VL-A3B-Instruct/398eede0903cd983a2bfa0cc634e9ac1d843f375'


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    with Path(p).open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def module(path,name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline-group-plan',required=True);ap.add_argument('--operator-root',required=True)
    ap.add_argument('--run-id',required=True);ap.add_argument('--port',type=int,default=19271);a=ap.parse_args()
    if not a.run_id.startswith('kimi_h3_')or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-'for c in a.run_id):
        raise ValueError('Explicit new H3-only namespace required')
    if not 1024<=a.port<=65535:raise ValueError('Bounded loopback port required')
    op=Path(a.operator_root).resolve();gp=Path(a.baseline_group_plan).resolve();g=read(gp)
    wp=Path(g['worker_plan']);w=read(wp);repo=Path(w['repo']);result_path=Path(g['worker_exit'])
    closed_path=Path(g['records'])/'group_result.json';result=read(result_path);closed=read(closed_path)
    h3file=op/'src/household_state_bench/kimi_h3_matched_v1.py';h3=module(h3file,'h3_cpu_contract')
    h3.require_closed_baseline(g,w,result,closed)
    actual_pids=[result.get('pid'),closed.get('parent_pid')]
    for key in ('server_identity','native_identity'):
        actual_pids.append(closed.get(key,{}).get('pid'))
    if any(type(pid)is not int or Path('/proc',str(pid)).exists()for pid in actual_pids):
        raise ValueError('Actual Qwen parent/server/Native must all have exited')
    helper=module(repo/'scripts/run_main_qwen_task_group_v1.py','qwen_cpu_validator')
    helper.main_checkout(repo,g['main_commit'])
    if sha(wp)!=g['worker_plan_sha256']:raise ValueError('Baseline worker changed')
    for path,digest in g['pinned_files'].items():
        if sha(path)!=digest:raise ValueError('Baseline pinned file changed: '+path)
    job=BASE/'outputs/operator_records'/a.run_id
    output=repo/'outputs'/a.run_id;records=job/'hygiene_arm1'
    ledger=BASE/'outputs/operator_records/matched_model_arm_seed_reservations'/a.run_id/('hygiene_kimi_s'+str(w['seed'])+'.json')
    if any(p.exists()for p in(job,output,ledger)):raise ValueError('Preserve existing namespace/attempt; no retry')
    download=BASE/'outputs/operator_records/kimi_vl_a3b_download_v1/verification.json'
    runtime=BASE/'outputs/operator_records/kimi_comparison_20261204_v1/runtime_CPU_verification.json'
    if read(download).get('status')!='DOWNLOAD_VERIFIED'or read(runtime).get('status')!='ISOLATED_KIMI_CPU_IMPORT_PASS':
        raise ValueError('Existing original Kimi download/isolated CPU runtime required')
    source_files=[op/'scripts'/name for name in ('serve_kimi_comparison_v1.py',
        'run_kimi_comparison_native_v1.py','run_kimi_comparison_group_v1.py','prepare_kimi_h3_matched_v1.py')]
    source_files.extend([h3file,op/'src/household_state_bench/kimi_comparison_transport_v1.py'])
    source_files.append(op/"scripts/kimi_guard_v2.py")
    operator_pins={str(p):sha(p)for p in source_files}
    job.mkdir(exist_ok=False);case_path=job/'hygiene_plan.json';batch_path=job/'batch_plan.json'
    pins=dict(g['pinned_files']);pins.update(operator_pins)
    for p in(gp,wp,result_path,closed_path,download,runtime):pins[str(p)]=sha(p)
    arm=dict(schema='kimi_matched_h3_native_arm_v1',task_id='hygiene',
        baseline_group_plan=str(gp),baseline_group_sha256=sha(gp),baseline_worker_plan=str(wp),
        baseline_group_result=str(closed_path),baseline_main_commit=g['main_commit'],baseline_physical_gpu=0,
        baseline_output=g['output'],seed=w['seed'],matched_arm_not_retry=True,seed_ledger=str(ledger),
        physical_gpu=0,shared_lock=str(BASE/'outputs/operator_records/pro6000_gpu0.lock'),
        output=str(output),records=str(records),native_python=os.environ['HSB_NATIVE_PYTHON'],
        port=a.port,endpoint='http://127.0.0.1:'+str(a.port),model_root=str(MODEL),
        download_verification=str(download),transport_binding=str(op/'src/household_state_bench/kimi_comparison_transport_v1.py'),
        h3_operator_module=str(h3file),group_plan_path=str(batch_path),operator_parent=str(source_files[2]),
        pinned_files=pins,comparison_controls='Actual closed H3 Qwen task/seed/policy/3PNGs/public text/own8/grammar/64choices; Kimi guard_v2 max48 greedy, one requery.')
    h3.runtime_plan(w,arm)  # metadata-only construction; no output/Env/model yet
    save(case_path,arm)
    batch=dict(schema='kimi_h3_matched_group_v1',training=False,operator_source_pins=operator_pins,
        cases=[dict(task='hygiene',plan=str(case_path),sha256=sha(case_path))],port=a.port,
        model_root=str(MODEL),model_python=str(BASE/'external/runtime_envs/kimi_vl_pro6000_v1/bin/python'),
        native_python=arm['native_python'],owned_helper=str(repo/'scripts/run_family_qwen_pilot.py'),
        request_helper=str(repo/'scripts/serve_family_qwen.py'),server=str(source_files[0]),worker=str(source_files[1]),
        records=str(job/'batch_group'),revision='398eede0903cd983a2bfa0cc634e9ac1d843f375',
        no_automatic_retries=True,old_four_cases_not_rerun=True,exactly_one_H3_case=True)
    save(batch_path,batch)
    save(job/'CPU_preparation.json',dict(status='H3_KIMI_CPU_FROZEN_NOT_EXECUTED',
        batch_plan_sha256=sha(batch_path),seed=w['seed'],seed_reserved=False,Env=0,model=0,GPU=0,
        operator_review_and_Native39_validate_still_required=True,
        manual_execute_only=['/usr/bin/python3','-B',str(source_files[2]),'--plan',str(batch_path),
                             '--plan-sha256',sha(batch_path),'--execute','--wait-seconds','0']))
    print(json.dumps(dict(status='CPU_PREPARED_NO_EXECUTION',plan=str(batch_path),sha256=sha(batch_path))))


if __name__=='__main__':main()
