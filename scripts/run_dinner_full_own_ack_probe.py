"""Two immutable full-own-ACK counterfactual action queries; PROBE_ONLY.

No native episode, seed, action dispatch, acceptance score, model training,
download, installation, request retry or output repair. The small supervisor
reuses reviewed identity/health/runtime/flock-cleanup helpers without changing
or monkeypatching the original fixed-four/32-token surface controller.
"""
import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request
from urllib.error import HTTPError

ROOT=Path(__file__).resolve().parents[1]
PORT=8851
CASE_IDS=['case01','case02']
PREFIX_COUNTS=[51,63]
SOURCE_FILES={'scripts/run_dinner_full_own_ack_probe.py','scripts/run_dinner_surface_probe.py',
    'scripts/run_dinner_qwen_pilot.py','scripts/run_family_qwen_pilot.py','scripts/serve_family_qwen.py',
    'src/household_state_bench/__init__.py','src/household_state_bench/dinner_full_own_ack_probe.py',
    'src/household_state_bench/dinner_surface_probe.py',
    'src/household_state_bench/dinner_native_crop_input.py','src/household_state_bench/dinner_composite_input.py',
    'src/household_state_bench/dinner_model_input.py','src/household_state_bench/dinner_qwen_policy.py',
    'src/household_state_bench/family_qwen_policy.py','src/household_state_bench/family_visualization.py'}
SOURCE_FILES.update(base+'/scenarios/dinner_preparation_v4/inference_protocol_'+v+'.json'
    for base in('benchmark','src/household_state_bench/data')for v in('v2','v3'))
GENERATION=dict(temperature=0,top_p=1,repetition_penalty=1,enable_thinking=False,max_tokens=192,
    exact_image_count=3,required_image_groups=3,queries_per_case=1,retries=0,output_repairs=0)
CONDITION_SCOPES={
    'full_own_ack_v1':'Two selected late-frame full-own-ACK action strings only; no acceptance, helpfulness, task-success, mental-state or generalization score.',
    'ack_semantics_v1':'Two selected late-frame last-eight-ACK action strings with a factual ACK-semantics clarifier only; no acceptance, helpfulness, task-success, mental-state or generalization score.'}


def require(ok,message):
    if not ok:raise RuntimeError(message)


def condition_scope(condition_name='full_own_ack_v1'):
    require(isinstance(condition_name,str)and condition_name in CONDITION_SCOPES,'Unknown counterfactual probe condition')
    return CONDITION_SCOPES[condition_name]


def load_shared():
    spec=importlib.util.spec_from_file_location('unchanged_full_ack_probe_runtime_helpers',ROOT/'scripts/run_dinner_surface_probe.py')
    shared=importlib.util.module_from_spec(spec);spec.loader.exec_module(shared);return shared


def request_bytes(payload):return json.dumps(payload,ensure_ascii=False,allow_nan=False).encode('utf-8')


def source_gate(repo,pins,shared):
    require(isinstance(pins,dict)and SOURCE_FILES<=set(pins),'Full-own-ACK builder/helper/server/protocol closure must be source-pinned')
    shared.source_gate(repo,pins)


def prepare_inputs(config,probe,helper,repo=ROOT,shared=None):
    shared=shared or load_shared();repo=Path(repo).resolve()
    draft=shared.pin(config['draft_plan'],config['draft_plan_sha256']);plan=shared.read(draft)
    require(plan.get('schema')=='dinner_full_own_ack_counterfactual_probe_plan_v1'
        and plan.get('status')=='DRAFT_PENDING_COMPLETE_ORIGINAL_SOURCE_BINDING'
        and plan.get('condition')=='PROBE_ONLY_FULL_PREQUERY_OWN_ACK_PREFIX'
        and plan.get('generation')==GENERATION,'Immutable original full-own-ACK draft/192-token contract required')
    require(plan.get('model')==dict(repo_id=helper.MODEL,revision=helper.REVISION,served_model=probe.SERVED_MODEL),'Pinned checkpoint changed')
    manifest_path=shared.pin(config['frozen_manifest'],config['frozen_manifest_sha256']);manifest=shared.read(manifest_path)
    require(manifest.get('schema')=='dinner_full_own_ack_probe_frozen_v1'and manifest.get('status')=='FROZEN_BEFORE_QUERY'
        and manifest.get('draft_plan_sha256')==config['draft_plan_sha256'],'Separate completed prequery source manifest required')
    cases=manifest.get('cases',[]);require(len(cases)==2 and[r.get('case_id')for r in cases]==CASE_IDS,'Exactly two fixed source cases required')
    frozen={str(p):shared.sha(p)for p in(draft,manifest_path)};prepared=[]
    for case,count in zip(cases,PREFIX_COUNTS):
        sample=Path(case['sample_dir']);sample=(sample if sample.is_absolute()else repo/sample).resolve()
        require(sample.is_relative_to(repo/'outputs'),'Original source packet must be contained under outputs')
        payload,binding=probe.build_probe_request(sample)
        require(binding.get('probe_only')is True and binding.get('max_tokens')==192
            and binding.get('static_action_count')==12,'Only full-prefix counterfactual action requests allowed')
        require(binding['source_files']==case['source_files']and len(binding['source_files'])==17,'Exact full 17-file original packet binding required')
        for name,expected in binding['source_files'].items():
            path=shared.pin(sample/name,expected);require(path.is_relative_to(sample),'Source packet escapes its directory');frozen[str(path)]=expected
        for field in('metadata_sha256','original_request_sha256','original_response_sha256','image_sha256','own_ack_prefix_sha256'):
            require(binding[field]==case[field],'Frozen source field differs: '+field)
        require(binding.get('own_ack_prefix_count')==binding.get('full_window_count')==case['own_ack_prefix_count']==count
            and binding.get('original_window_count')==8,'Use only the complete original 51/63-row prequery own prefixes')
        images=shared.payload_images(payload)
        require([r['sha256']for r in images]==case['image_sha256'],'Three original wire-image hashes differ')
        raw=request_bytes(payload)
        import hashlib
        require(hashlib.sha256(raw).hexdigest()==case['counterfactual_request_sha256'],'Frozen counterfactual request bytes changed')
        original=shared.read(sample/'inference_response.json')
        prepared.append(dict(case_id=case['case_id'],payload=payload,request_raw=raw,images=images,input_binding=binding,
            original_prompt_token_count=len(original['prompt_token_ids']),
            original_completion_token_count=len(original['choices'][0]['token_ids'])))
    return dict(prepared=prepared,frozen=frozen)


def freeze_requests(inputs,out,shared):
    """Persist and bind BOTH exact future HTTP bodies before model startup."""
    for case in inputs['prepared']:
        folder=Path(out)/case['case_id'];folder.mkdir(exist_ok=False)
        request=folder/'inference_request.json';request.write_bytes(case['request_raw'])
        shared.write_new(folder/'input_binding.json',case['input_binding'])
        for path in(request,folder/'input_binding.json'):inputs['frozen'][str(path.resolve())]=shared.sha(path)


def response_text(response,images):
    require(response.get('model')=='qwen3.8-27b'and len(response.get('choices',[]))==1,'Unexpected model/completion count')
    choice=response['choices'][0];message=choice['message'];tokens=response.get('prompt_token_ids');suffix=choice.get('token_ids')
    require(isinstance(message.get('content'),str)and not message.get('reasoning')and not message.get('reasoning_content'),'Unexpected thinking/non-text answer')
    require(isinstance(tokens,list)and tokens and all(type(t)is int for t in tokens)
        and isinstance(suffix,list)and 0<len(suffix)<=192 and all(type(t)is int for t in suffix),'Actual prompt/completion token IDs within192 required')
    groups=sum(t==248056 and(i==0 or tokens[i-1]!=248056)for i,t in enumerate(tokens));pm=response.get('processor_metadata',{})
    require(groups==3 and len(pm.get('image_grid_thw',[]))==3 and pm.get('images')==images,'Actual three-image processor identity/group mismatch')
    return message['content'],dict(image_groups=groups,prompt_token_count=len(tokens),completion_token_count=len(suffix),finish_reason=choice.get('finish_reason'))


def http_query(raw,timeout):
    request=urllib.request.Request('http://127.0.0.1:%d/v1/chat/completions'%PORT,data=raw,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=timeout)as response:return response.read()


def verify_owned_server(server,identity,helper):
    if server is None:return
    require(server.poll()is None,'Owned server exited; never query or adopt a replacement endpoint')
    require(identity is not None and helper.process(server.pid)==identity,'Exact owned server PID/start-tick/argv changed')


def run_queries(prepared,out,query,parse,before_query,shared,rows=None):
    if rows is None:rows=[]
    for case in prepared:
        before_query();folder=Path(out)/case['case_id'];path=folder/'inference_request.json';raw=path.read_bytes()
        require(raw==case['request_raw'],'Pre-frozen request differs; never reconstruct or repair it')
        row=dict(case_id=case['case_id'],model_requests=1,request_sha256=shared.sha(path),images=case['images'],
            original_prompt_token_count=case['original_prompt_token_count'],original_completion_token_count=case['original_completion_token_count'],
            own_ack_prefix_count=case['input_binding']['own_ack_prefix_count'],original_window_count=8,
            probe_only=True,native_action_dispatched=False,task_trial=False,output_repaired=False,
            native_preconditions_scored=False,helpfulness_scored=False,task_success_scored=False)
        started=time.monotonic()
        try:
            response_raw=query(raw);require(isinstance(response_raw,bytes),'Preserve exact HTTP response bytes')
            (folder/'inference_response.json').write_bytes(response_raw)
            before_query()  # Verify the SAME live owner again before accepting its reply.
            response=json.loads(response_raw.decode('utf-8'))
            text,metadata=response_text(response,case['images']);row.update(raw_text=text,**metadata)
            try:
                action=parse(text);row.update(format_status='VALID_ACTION',parsed_action=action,action_pattern=action['verb'])
            except(ValueError,TypeError,KeyError)as failure:row.update(format_status='FORMAT_ERROR',format_error=str(failure))
            row['status']='RESPONSE_RECEIVED'
        except Exception as failure:
            row.update(status='INFERENCE_ERROR',error=repr(failure))
            if isinstance(failure,HTTPError):(folder/'http_error_body.bin').write_bytes(failure.read())
        row['wall_seconds']=time.monotonic()-started;shared.write_new(folder/'answer_record.json',row);rows.append(row)
    return rows


def run_group(config,base,inputs,out,dinner,helper,probe,shared,condition_name='full_own_ack_v1'):
    """Model-only lifetime; fixed-four/32-token old run_group is NOT invoked."""
    scope=condition_scope(condition_name)
    import fcntl
    records=helper.BASE/'outputs/operator_records';records.mkdir(parents=True,exist_ok=True)
    lock=(records/'pro6000_gpu0.lock').open('a+');owner=records/'gpu0_current_owner.json'
    deadline=time.monotonic()+config['readiness_timeout_seconds']
    while True:
        try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            require(time.monotonic()<deadline,'Shared GPU0 lock wait timed out');time.sleep(2);continue
        old=helper.read(owner);pids=[old.get(k)for k in('pid','parent_pid','server_pid','native_pid')]
        pids += [(old.get(k)or{}).get('pid')if isinstance(old.get(k),dict)else old.get(k)for k in('parent','server','native')]
        if any(p and p!=os.getpid()and helper.process(p)is not None for p in pids):
            fcntl.flock(lock.fileno(),fcntl.LOCK_UN);require(time.monotonic()<deadline,'Previous informational owner still live');time.sleep(2);continue
        break
    server=server_id=None;error=None;rows=[];parent=helper.process(os.getpid())
    def publish(status):
        row=dict(status=status,tag=config['tag'],pid=os.getpid(),parent=parent,server=server_id,
            server_pid=server.pid if server else None,native=None,physical_gpu=0,gpu_uuid=helper.UUID,
            output=str(out),condition=condition_name,gpu_lock_held=True,counterfactual_action_queries=len(rows),task_trials=0,updated_at=time.time())
        helper.publish(owner,row);helper.publish(out/'controller_state.json',row)
    try:
        shared.write_new(out/'gpu0_owner_before.json',old);require(parent is not None,'Actual controller identity missing')
        source_gate(helper.BASE,config['source_pins'],shared)
        gpu=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
        uuid,free=[x.strip()for x in gpu.strip().split(',')];require(uuid==helper.UUID and int(free)>=60000,'Pinned GPU0/free>=60000MiB required')
        compute=subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True)
        shared.write_new(out/'gpu0_admission.json',dict(gpu=gpu,compute_inventory=compute,unrelated_compute_jobs_are_not_an_idle_only_block=True))
        with socket.socket()as s:require(s.connect_ex(('127.0.0.1',PORT))!=0,'Port8851 already owned; never adopt')
        frozen=dict(inputs['frozen'])
        for path in(base['runtime_verification'],base['download_verification'],out/'controller_config.json',config['base_config']):frozen[str(Path(path).resolve())]=shared.sha(path)
        original=shared.read(base['runtime_verification'])['original_cpu_probe'];shared.pin(original['path'],original['sha256'])
        frozen[str(Path(original['path']).resolve())]=original['sha256']
        model_config=(Path(base['model_root'])/'config.json').resolve();frozen[str(model_config)]=shared.sha(model_config)
        snapshot=out/'source_snapshot';snapshot.mkdir()
        for name,expected in config['source_pins'].items():
            source=shared.pin(helper.BASE/name,expected);target=snapshot/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
        shared.write_new(out/'launch_freeze.json',dict(schema='dinner_full_own_ack_probe_launch_freeze_v1',source_sha256=config['source_pins'],input_sha256=frozen,
            parent=parent,physical_gpu=0,gpu_uuid=helper.UUID,condition=condition_name,counterfactual_action_queries_planned=2,task_trials=0,native_seed_claims=0,optimizer_steps=0))
        def stable():
            source_gate(helper.BASE,config['source_pins'],shared)
            for path,expected in frozen.items():shared.pin(path,expected)
            verify_owned_server(server,server_id,helper)
        stable();publish('OWNED_TWO_COUNTERFACTUAL_ACTION_QUERIES');env=os.environ.copy()
        for key in('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','LD_LIBRARY_PATH'):env.pop(key,None)
        env.update(CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1',HRI_FAMILY_PILOT_TAG=config['tag'])
        argv=[base['model_python'],str(helper.BASE/'scripts/serve_family_qwen.py'),'--repo',str(helper.BASE),'--model-root',base['model_root'],
            '--port',str(PORT),'--startup-record',str(out/'server_startup.json'),'--max-image-pixels','1048576']
        with(out/'server.log').open('xb')as log:server=subprocess.Popen(argv,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        server_id=helper.wait_child_identity(server,argv);shared.write_new(out/'server_process.json',server_id);publish('MODEL_LOADING')
        deadline=time.monotonic()+config['server_startup_timeout_seconds']
        while True:
            stable();require(server.poll()is None,'Owned server exited while loading')
            try:
                with urllib.request.urlopen('http://127.0.0.1:%d/health'%PORT,timeout=3)as response:health=json.load(response)
            except OSError:health={}
            if health.get('status')=='MODEL_READY':break
            require(time.monotonic()<deadline,'Owned model startup timeout');time.sleep(2)
        dinner.health_gate(health,server,dict(base,source_pins=config['source_pins']),helper)
        require(health.get('counts')==dict(requests=0,errors=0),'Fresh owned server must have zero prior queries')
        shared.write_new(out/'server_health_ready.json',health)
        run_queries(inputs['prepared'],out,lambda raw:http_query(raw,config['query_timeout_seconds']),probe.parse_action,stable,shared,rows)
        stable()
        with urllib.request.urlopen('http://127.0.0.1:%d/health'%PORT,timeout=3)as response:after=json.load(response)
        shared.write_new(out/'server_health_after.json',after)
        stable();dinner.health_gate(after,server,dict(base,source_pins=config['source_pins']),helper)
        require(after.get('counts')==dict(requests=2,errors=0)and len(rows)==2,
            'Owned server did not attest exactly two responses and zero server errors')
        if any(r['status']=='INFERENCE_ERROR'for r in rows):error='One or more single-attempt counterfactual queries failed; no retry was made'
    except BaseException as failure:error=repr(failure)
    finally:
        errors=[]
        try:
            try:helper.stop_owned(server,server_id)
            except BaseException as failure:errors.append(repr(failure))
            shared.write_new(out/'owned_group_cleanup.json',dict(owned_server_closed=server is None or server.poll()is not None,server=server_id,
                server_pid=server.pid if server else None,cleanup_errors=errors,unrelated_processes_signalled=0,native_worker_started=False))
        except BaseException as failure:errors.append('initial cleanup receipt: '+repr(failure))
        finally:
            final=dinner.wait_for_owned_exits(None,server,prior_error=error,cleanup_errors=errors,publish=lambda state:publish('CLEANUP_INCOMPLETE'))
            error=final.pop('error')
            try:
                shared.write_new(out/'owned_group_cleanup_final.json',dict(final,server=server_id,unrelated_processes_signalled=0,all_owned_processes_exited_before_unlock=True))
                helper.publish(owner,dict(status='RELEASED',tag=config['tag'],pid=None,parent=None,server=None,native=None,last_parent=parent,output=str(out),cleanup_errors=final['cleanup_errors']))
            except BaseException as failure:error=(error or '')+'; final cleanup receipt='+repr(failure)
            finally:fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()
        summary=dict(status='COMPLETED_TWO_COUNTERFACTUAL_ACTION_QUERIES'if error is None else'INFRASTRUCTURE_ERROR',error=error,condition=condition_name,
            counterfactual_action_queries=len(rows),task_trials=0,native_rollouts=0,native_seed_claims=0,training_steps=0,optimizer_steps=0,
            completed_responses=sum(r['status']=='RESPONSE_RECEIVED'for r in rows),inference_errors=sum(r['status']=='INFERENCE_ERROR'for r in rows),
            format_errors=sum(r.get('format_status')=='FORMAT_ERROR'for r in rows),cases=rows,output_repaired=False,native_actions_dispatched=0,
            scope=scope)
        shared.write_new(out/'summary.json',summary);helper.publish(out/'controller_state.json',dict(status=summary['status'],pid=os.getpid(),gpu_lock_held=False,error=error))
    if error:raise RuntimeError(error)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True);args=parser.parse_args();shared=load_shared();config=shared.read(args.config)
    require(os.name=='posix'and config.get('schema')=='dinner_full_own_ack_probe_run_config_v1','Explicit Linux PROBE_ONLY config required')
    source_gate(ROOT,config['source_pins'],shared);shared.pin(config['base_config'],config['base_config_sha256']);base=shared.read(config['base_config'])
    dinner,helper,_=shared.load_helpers();sys.path.insert(0,str(ROOT/'src'));probe=importlib.import_module('household_state_bench.dinner_full_own_ack_probe')
    require(ROOT==helper.BASE==Path(base['repo']).resolve()and base['runtime_mode']=='existing_cpu_verified'
        and base['model_python']==helper.EXISTING_PYTHON,'Authorized existing Pro6000 runtime only')
    for key,limit in(('readiness_timeout_seconds',7200),('server_startup_timeout_seconds',1200),('query_timeout_seconds',600)):
        require(type(config.get(key))in(int,float)and 0<config[key]<=limit,'Bounded timeout required: '+key)
    require(isinstance(config.get('tag'),str)and config['tag'].startswith('dinner_full_own_ack_probe_')and len(config['tag'])<=100,'Unique probe-only tag required')
    out=Path(config['output']).resolve();require(out.is_relative_to(helper.BASE/'outputs')and out.name.startswith('dinner_full_own_ack_probe_')and not out.exists(),'Fresh probe-only output required')
    inputs=prepare_inputs(config,probe,helper,shared=shared);out.mkdir(parents=True,exist_ok=False);shared.write_new(out/'controller_config.json',config)
    try:
        freeze_requests(inputs,out,shared)
        runtime=shared.read(base['runtime_verification']);download=shared.read(base['download_verification'])
        require(download.get('status')=='DOWNLOAD_VERIFIED','Existing complete checkpoint only; no download')
        require(helper.existing_runtime_gate(base,runtime)==base['model_python'],'Reviewed runtime interpreter changed')
        require(helper.bridge_download(base,download,runtime,out)==base['model_python'],'Existing checkpoint/runtime bridge changed')
        run_group(config,base,inputs,out,dinner,helper,probe,shared)
    except BaseException as failure:
        if not(out/'summary.json').exists():shared.write_new(out/'summary.json',dict(status='INFRASTRUCTURE_ERROR',error=repr(failure),counterfactual_action_queries=0,task_trials=0,native_rollouts=0,native_seed_claims=0,optimizer_steps=0))
        raise


if __name__=='__main__':main()
