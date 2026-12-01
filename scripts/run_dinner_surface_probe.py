"""Four frozen Dinner surface-image queries; no native episode or action.

An explicit Pro6000 GPU0 launcher using the unchanged existing Qwen server and
verified local runtime. Import and CPU tests never load a model. No retries,
repairs, native seed claims, training, download, installation or adoption.
"""
import argparse
import base64
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from urllib.error import HTTPError

ROOT=Path(__file__).resolve().parents[1]
PORT=8851
CASE_IDS=['case%02d'%i for i in range(1,5)]
SOURCE_FILES={'scripts/run_dinner_surface_probe.py','scripts/run_dinner_qwen_pilot.py',
    'scripts/run_family_qwen_pilot.py','scripts/serve_family_qwen.py',
    'src/household_state_bench/__init__.py','src/household_state_bench/dinner_surface_probe.py',
    'src/household_state_bench/family_qwen_policy.py','src/household_state_bench/dinner_qwen_policy.py'}


def require(ok,message):
    if not ok:raise RuntimeError(message)


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb')as stream:
        for block in iter(lambda:stream.read(1024**2),b''):value.update(block)
    return value.hexdigest()


def write_new(path,value):
    with Path(path).open('x',encoding='utf-8')as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def exact_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def load_helpers():
    dinner=exact_module('dinner_surface_owned_group_helpers',ROOT/'scripts/run_dinner_qwen_pilot.py')
    family=dinner.load_helper()
    sys.path.insert(0,str(ROOT/'src'))
    probe=importlib.import_module('household_state_bench.dinner_surface_probe')
    return dinner,family,probe


def pin(path,expected):
    require(isinstance(expected,str)and len(expected)==64 and all(c in '0123456789abcdef'for c in expected),'Actual lowercase SHA256 required')
    path=Path(path).resolve();require(path.is_file()and sha(path)==expected,'Frozen file changed: '+str(path));return path


def source_gate(repo,pins):
    repo=Path(repo).resolve();require(isinstance(pins,dict)and SOURCE_FILES<=set(pins),'Probe/helper/server source closure is not pinned')
    for relative,expected in pins.items():
        require(isinstance(relative,str)and '\\'not in relative and not Path(relative).is_absolute()and '..'not in Path(relative).parts,'Contained relative source path required')
        path=(repo/relative).resolve()
        require(path.is_relative_to(repo)and path.suffix in('.py','.json')and path.is_file()and path.stat().st_size<=16*1024**2,'Small code/JSON source closure only')
        pin(path,expected)
    return pins


def payload_images(payload):
    """Expected byte identities are computed from exactly the wire PNGs."""
    content=payload['messages'][0]['content'];rows=[]
    for entry in content:
        if entry.get('type')!='image_url':continue
        url=entry['image_url']['url'];require(url.startswith('data:image/png;base64,'),'Original lossless PNG payload required')
        raw=base64.b64decode(url.split(',',1)[1],validate=True)
        require(raw.startswith(b'\x89PNG\r\n\x1a\n')and raw[12:16]==b'IHDR','Invalid PNG payload')
        rows.append(dict(sha256=hashlib.sha256(raw).hexdigest(),size=list(struct.unpack('>II',raw[16:24]))))
    require(len(rows)==3,'Exactly three selected source images required');return rows


def prepare_inputs(config,probe,helper,repo=ROOT):
    repo=Path(repo).resolve();plan_path=pin(config['plan'],config['plan_sha256']);plan=read(plan_path)
    require(plan.get('schema')=='dinner_surface_probe_plan_v1'and plan.get('status')=='PROSPECTIVE_NOT_RUN'
        and plan.get('question')==probe.PHYSICAL_QUESTION and plan.get('max_tokens')==32,'Fixed prospective physical-surface question required')
    model=plan.get('model',{});require(model.get('repo_id')==helper.MODEL and model.get('revision')==helper.REVISION
        and model.get('served_model')==probe.SERVED_MODEL,'Probe checkpoint declaration changed')
    require(plan.get('generation')==dict(temperature=0,top_p=1,repetition_penalty=1,enable_thinking=False,max_tokens=32,
        exact_image_count=3,required_image_groups=3,queries_per_case=1,retries=0,output_repairs=0),'Fixed greedy nonthinking32-token/four-once decoding required')
    cases=plan.get('cases',[]);require(len(cases)==4 and [c.get('case_id')for c in cases]==CASE_IDS,'Exactly four fixed anonymous slots required')
    ap=pin(config['annotations'],config['annotations_sha256']);annotations=read(ap)
    require(annotations.get('status')=='FROZEN_BEFORE_QUERY'and annotations.get('model_requests')==0
        and annotations.get('plan_sha256')==config['plan_sha256'],'Annotations must be frozen against this plan before queries')
    ar=annotations.get('cases',[]);require(len(ar)==4 and [r.get('case_id')for r in ar]==CASE_IDS,'Four frozen annotation slots required')
    frozen={str(plan_path):sha(plan_path),str(ap):sha(ap)};prepared=[]
    for case,annotation in zip(cases,ar):
        source=Path(case['sample_dir']);source=source if source.is_absolute()else repo/source;source=source.resolve()
        require(source.is_relative_to(repo/'outputs'),'Saved original sample must be contained in outputs')
        metadata=pin(source/'metadata.json',case['metadata_sha256']);frozen[str(metadata)]=sha(metadata)
        payload,binding=probe.build_probe_request(source,question=probe.PHYSICAL_QUESTION,served_model=probe.SERVED_MODEL,max_tokens=32)
        images=payload_images(payload);image_hashes=[r['sha256']for r in images]
        require(image_hashes==case['image_sha256']==annotation.get('image_sha256'),'Plan/annotation/model-image SHA binding differs')
        require(type(annotation.get('scorable'))is bool and annotation.get('reference')in probe.SURFACE_LABELS,'Explicit frozen scorable/reference label required')
        for name,expected in zip(('model_bird.png','human.png','robot.png'),image_hashes):
            path=pin(source/name,expected);frozen[str(path)]=expected
        prepared.append(dict(case_id=case['case_id'],payload=payload,images=images,input_binding=binding))
    return dict(prepared=prepared,frozen=frozen)


def response_text(response,images):
    require(response.get('model')=='qwen3.8-27b'and len(response.get('choices',[]))==1,'Unexpected model/completion count')
    choice=response['choices'][0];message=choice['message']
    require(not message.get('reasoning')and not message.get('reasoning_content')and isinstance(message.get('content'),str),'Thinking/non-text output forbidden')
    tokens=response.get('prompt_token_ids');suffix=choice.get('token_ids')
    require(isinstance(tokens,list)and tokens and all(type(t)is int for t in tokens)
        and isinstance(suffix,list)and 0<len(suffix)<=32 and all(type(t)is int for t in suffix),'Actual prompt/completion token IDs required')
    groups=sum(t==248056 and(i==0 or tokens[i-1]!=248056)for i,t in enumerate(tokens))
    pm=response.get('processor_metadata',{})
    require(groups==3 and len(pm.get('image_grid_thw',[]))==3 and pm.get('images')==images,'Actual three-image processor identity/count mismatch')
    return message['content'],dict(image_groups=groups,prompt_token_count=len(tokens),completion_token_count=len(suffix),finish_reason=choice.get('finish_reason'))


def http_query(payload,timeout):
    raw=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode('utf-8')
    request=urllib.request.Request('http://127.0.0.1:%d/v1/chat/completions'%PORT,data=raw,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=timeout)as response:return json.load(response)


def run_queries(prepared,out,query,parse,before_query,rows=None):
    if rows is None:rows=[]
    for case in prepared:
        before_query();folder=Path(out)/case['case_id'];folder.mkdir(exist_ok=False)
        write_new(folder/'inference_request.json',case['payload']);write_new(folder/'input_binding.json',case['input_binding'])
        row=dict(case_id=case['case_id'],model_requests=1,observation_query=True,task_trial=False,output_repaired=False,
            request_sha256=sha(folder/'inference_request.json'),images=case['images'],task_success_scored=False)
        started=time.monotonic()
        try:
            response=query(case['payload']);write_new(folder/'inference_response.json',response)
            raw,metadata=response_text(response,case['images']);row.update(raw_text=raw,**metadata)
            try:
                label=parse(raw);row.update(format_status='VALID_LABEL',surface_label=label,unknown=label=='UNKNOWN')
            except (ValueError,TypeError,KeyError)as failure:row.update(format_status='FORMAT_ERROR',format_error=str(failure))
            row['status']='RESPONSE_RECEIVED'
        except Exception as failure:
            row.update(status='INFERENCE_ERROR',error=repr(failure))
            if isinstance(failure,HTTPError):
                body=failure.read();(folder/'http_error_body.bin').write_bytes(body)
                row['http_error_body_sha256']=sha(folder/'http_error_body.bin')
        row['wall_seconds']=time.monotonic()-started;write_new(folder/'answer_record.json',row);rows.append(row)
    return rows


def run_group(config,base,inputs,out,dinner,helper,probe):
    import fcntl
    records=helper.BASE/'outputs/operator_records';records.mkdir(parents=True,exist_ok=True)
    lock_path=records/'pro6000_gpu0.lock';lock=lock_path.open('a+');owner=records/'gpu0_current_owner.json'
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
            output=str(out),gpu_lock_held=True,observation_queries=len(rows),task_trials=0,updated_at=time.time())
        helper.publish(owner,row);helper.publish(out/'controller_state.json',row)
    try:
        write_new(out/'gpu0_owner_before.json',old);require(parent is not None,'Actual controller identity missing')
        source_gate(helper.BASE,config['source_pins'])
        gpu=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
        uuid,free=[x.strip()for x in gpu.strip().split(',')];require(uuid==helper.UUID and int(free)>=60000,'Pinned GPU0/free>=60000MiB required')
        compute=subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True)
        write_new(out/'gpu0_admission.json',dict(gpu=gpu,compute_inventory=compute,unrelated_compute_jobs_are_not_an_idle_only_block=True))
        with socket.socket()as s:require(s.connect_ex(('127.0.0.1',PORT))!=0,'Port8851 already owned; never adopt')
        frozen=dict(inputs['frozen'])
        for path in(base['runtime_verification'],base['download_verification'],out/'controller_config.json',config['base_config']):frozen[str(Path(path).resolve())]=sha(path)
        original=read(base['runtime_verification'])['original_cpu_probe'];pin(original['path'],original['sha256'])
        frozen[str(Path(original['path']).resolve())]=original['sha256']
        frozen[str((Path(base['model_root'])/'config.json').resolve())]=sha(Path(base['model_root'])/'config.json')
        snapshot=out/'source_snapshot';snapshot.mkdir()
        for relative,expected in config['source_pins'].items():
            path=pin(helper.BASE/relative,expected);target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes())
        write_new(out/'launch_freeze.json',dict(schema='dinner_surface_probe_launch_freeze_v1',source_sha256=config['source_pins'],input_sha256=frozen,
            parent=parent,physical_gpu=0,gpu_uuid=helper.UUID,observation_queries_planned=4,task_trials=0,native_seed_claims=0,optimizer_steps=0))
        def stable():
            source_gate(helper.BASE,config['source_pins'])
            for path,expected in frozen.items():pin(path,expected)
            if server is not None and server.poll()is None:require(server_id is not None and helper.process(server.pid)==server_id,'Owned server identity changed')
        stable();publish('OWNED_FOUR_SURFACE_QUERIES')
        env=os.environ.copy()
        for key in('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','LD_LIBRARY_PATH'):env.pop(key,None)
        env.update(CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1',HRI_FAMILY_PILOT_TAG=config['tag'])
        argv=[base['model_python'],str(helper.BASE/'scripts/serve_family_qwen.py'),'--repo',str(helper.BASE),'--model-root',base['model_root'],
            '--port',str(PORT),'--startup-record',str(out/'server_startup.json'),'--max-image-pixels','1048576']
        with(out/'server.log').open('xb')as log:server=subprocess.Popen(argv,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        server_id=helper.wait_child_identity(server,argv);write_new(out/'server_process.json',server_id);publish('MODEL_LOADING')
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
        write_new(out/'server_health_ready.json',health)
        run_queries(inputs['prepared'],out,lambda payload:http_query(payload,config['query_timeout_seconds']),probe.parse_surface,stable,rows)
        stable()
        with urllib.request.urlopen('http://127.0.0.1:%d/health'%PORT,timeout=3)as response:write_new(out/'server_health_after.json',json.load(response))
    except BaseException as failure:error=repr(failure)
    finally:
        errors=[]
        try:
            try:helper.stop_owned(server,server_id)
            except BaseException as failure:errors.append(repr(failure))
            write_new(out/'owned_group_cleanup.json',dict(owned_server_closed=server is None or server.poll()is not None,server=server_id,
                server_pid=server.pid if server else None,cleanup_errors=errors,unrelated_processes_signalled=0,native_worker_started=False))
        except BaseException as failure:errors.append('initial cleanup receipt: '+repr(failure))
        finally:
            final=dinner.wait_for_owned_exits(None,server,prior_error=error,cleanup_errors=errors,publish=lambda state:publish('CLEANUP_INCOMPLETE'))
            error=final.pop('error')
            try:
                write_new(out/'owned_group_cleanup_final.json',dict(final,server=server_id,unrelated_processes_signalled=0,all_owned_processes_exited_before_unlock=True))
                helper.publish(owner,dict(status='RELEASED',tag=config['tag'],pid=None,parent=None,server=None,native=None,last_parent=parent,output=str(out),cleanup_errors=final['cleanup_errors']))
            except BaseException as failure:error=(error or '')+'; final cleanup receipt='+repr(failure)
            finally:fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()
        summary=dict(status='COMPLETED_FOUR_OBSERVATION_QUERIES'if error is None else'INFRASTRUCTURE_ERROR',error=error,
            observation_queries=len(rows),task_trials=0,native_seed_claims=0,training_steps=0,optimizer_steps=0,
            completed_responses=sum(r['status']=='RESPONSE_RECEIVED'for r in rows),inference_errors=sum(r['status']=='INFERENCE_ERROR'for r in rows),
            format_errors=sum(r.get('format_status')=='FORMAT_ERROR'for r in rows),unknown_answers=sum(r.get('surface_label')=='UNKNOWN'for r in rows),
            cases=rows,output_repaired=False,annotation_scoring_performed=False,
            scope='Four selected-frame physical-surface queries; not new task trials or a planning/generalization estimate.')
        write_new(out/'summary.json',summary);helper.publish(out/'controller_state.json',dict(status=summary['status'],pid=os.getpid(),gpu_lock_held=False,error=error))
    if error:raise RuntimeError(error)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True);args=parser.parse_args()
    config=read(args.config)
    require(os.name=='posix','Explicit Pro6000 launcher only')
    pin(config['base_config'],config['base_config_sha256']);base=read(config['base_config'])
    dinner=exact_module('dinner_surface_source_gate_helpers',ROOT/'scripts/run_dinner_qwen_pilot.py');helper=dinner.load_helper()
    require(ROOT==helper.BASE==Path(base['repo']).resolve()and base['runtime_mode']=='existing_cpu_verified'
        and base['model_python']==helper.EXISTING_PYTHON,'Authorized existing Pro6000 model runtime only')
    source_gate(ROOT,config['source_pins']);dinner,helper,probe=load_helpers()
    for key,limit in(('readiness_timeout_seconds',7200),('server_startup_timeout_seconds',1200),('query_timeout_seconds',600)):
        require(type(config.get(key))in(int,float)and 0<config[key]<=limit,'Bounded timeout required: '+key)
    require(isinstance(config.get('tag'),str)and 0<len(config['tag'])<=100,'Group tag required')
    out=Path(config['output']).resolve();require(out.is_relative_to(helper.BASE/'outputs')and not out.exists(),'Fresh outputs directory required')
    inputs=prepare_inputs(config,probe,helper);out.mkdir(parents=True,exist_ok=False);write_new(out/'controller_config.json',config)
    try:
        runtime=read(base['runtime_verification']);download=read(base['download_verification'])
        require(download.get('status')=='DOWNLOAD_VERIFIED','Existing complete checkpoint receipt required; no download')
        require(helper.existing_runtime_gate(base,runtime)==base['model_python'],'Reviewed existing runtime interpreter changed')
        require(helper.bridge_download(base,download,runtime,out)==base['model_python'],'Existing checkpoint/runtime bridge changed')
        run_group(config,base,inputs,out,dinner,helper,probe)
    except BaseException as failure:
        if not(out/'summary.json').exists():write_new(out/'summary.json',dict(status='INFRASTRUCTURE_ERROR',error=repr(failure),observation_queries=0,task_trials=0,optimizer_steps=0))
        raise


if __name__=='__main__':main()
