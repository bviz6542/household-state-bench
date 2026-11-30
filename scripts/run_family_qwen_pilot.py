"""One bounded CPU controller: verified local Qwen server + three pilot episodes.

No training, downloads, environment installation, process adoption or GPU choice.
Actual GPU work starts only after pinned download/runtime/reference gates and the
shared Pro6000 physical-GPU0 flock. Never signal a process not created here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

BASE = Path('/home/users/junwoojung/household-state-bench')
MODEL = 'Qwen/Qwen3.8-27B'
REVISION = '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
UUID = 'GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
POLICIES = ['private_priority_01', 'private_priority_02', 'private_priority_03']
EXISTING_PYTHON = '/home/users/junwoojung/hri-proactive-poc-20261126/.venv/bin/python'


def require(ok, message):
    if not ok: raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8')) if Path(path).is_file() else {}


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''): value.update(block)
    return value.hexdigest()


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False); stream.write('\n')


def publish(path, value):
    path = Path(path); temporary = path.with_name(path.name+'.tmp.'+str(os.getpid()))
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    os.replace(temporary, path)


def process(pid):
    try:
        root = Path('/proc')/str(int(pid)); tail = (root/'stat').read_text().rsplit(')', 1)[1].split()
        if tail[0] == 'Z': return None
        return dict(pid=int(pid), start_tick=int(tail[19]), argv=(root/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0'))
    except (OSError, ValueError, TypeError): return None


def wait_child_identity(child, command, timeout_seconds=10., poll_seconds=.01):
    """Capture the owned child only after exec, retaining its first start tick.

    /proc/cmdline can be empty between Popen's fork and exec. Never freeze that
    transient argv as the identity and never accept a changed PID/start tick.
    Require two consecutive exact-command observations before returning.
    """
    expected=[str(value)for value in command]
    require(expected and all(expected),'Owned child requires a nonempty exact launch command')
    deadline=time.monotonic()+float(timeout_seconds)
    first_tick=None; exact_observations=0
    while True:
        require(child.poll() is None,'Owned child exited before its executed identity was captured')
        identity=process(child.pid)
        if identity is not None:
            require(identity.get('pid')==child.pid and type(identity.get('start_tick'))is int,
                    'Owned-child PID/start-tick record is invalid')
            if first_tick is None:first_tick=identity['start_tick']
            require(identity['start_tick']==first_tick,'Owned-child start tick changed during exec observation')
            exact_observations=exact_observations+1 if identity.get('argv')==expected else 0
            if exact_observations>=2:return identity
        else:exact_observations=0
        require(time.monotonic()<deadline,'Timed out waiting for owned child to exec the exact launch command')
        time.sleep(poll_seconds)


def stop_owned(child, identity):
    if child is None or child.poll() is not None: return
    require(process(child.pid) == identity, 'Owned-child PID/start-tick/argv changed; refusing any signal')
    child.terminate()
    try: child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        require(process(child.pid) == identity, 'Child identity changed before final owned-child signal')
        child.kill(); child.wait(timeout=15)


def reference_gate(config):
    path = Path(config['reference_audit']); expected = config['reference_audit_sha256']
    require(isinstance(expected, str) and len(expected)==64 and all(c in '0123456789abcdef' for c in expected),
            'Replace the pending reference-audit SHA with the actual decoded PASS receipt SHA')
    require(path.is_file() and sha(path)==expected, 'Pinned reference-audit file/SHA mismatch')
    receipt=read(path); checks=receipt.get('checks', [])
    video=[r for r in checks if r.get('name')=='source_video_hash_and_optional_actual_decode']
    require(receipt.get('status')=='PASS' and receipt.get('decode_video_requested') is True and len(checks)==10
            and receipt.get('reference_scope')=='scripted_kinematic_native_reference' and receipt.get('result_status')=='COMPLETE'
            and all(r.get('status')=='PASS' for r in checks) and len(video)==1
            and video[0].get('evidence',{}).get('decoded') is True, 'A complete independently decoded reference PASS is required')


def existing_runtime_gate(config, runtime):
    """Explicit alternative: pinned, CPU-only existing-environment contract.

    This does not claim GPU kernel/generation compatibility. Preserve the venv
    launch path rather than resolving its Python symlink to a base interpreter.
    """
    expected=config.get('runtime_verification_sha256','')
    require(len(expected)==64 and all(c in '0123456789abcdef'for c in expected),
            'Existing-runtime mode requires the reviewed CPU receipt SHA')
    require(sha(config['runtime_verification'])==expected,'Pinned existing-runtime receipt SHA changed')
    require(runtime.get('schema')=='qwen27b_existing_runtime_cpu_contract_v1' and runtime.get('status')=='PASS',
            'Existing runtime lacks the explicit successful CPU model contract')
    require(runtime.get('CUDA_VISIBLE_DEVICES')=='' and runtime.get('model_weights_loaded') is False
            and runtime.get('gpu_context_requested') is False and runtime.get('cuda_initialized_after') is False
            and runtime.get('installation_changes')==0 and runtime.get('network_downloads')==0
            and runtime.get('previous_environments_changed') is False,'Existing runtime probe must be CPU-only and make no environment changes')
    python=os.path.abspath(runtime.get('interpreter',''))
    identity=runtime.get('interpreter_identity',{})
    require(python==EXISTING_PYTHON and Path(python).is_file()
            and identity.get('sys_executable')==python and identity.get('launch_python_abspath')==python
            and identity.get('sys_prefix')==EXISTING_PYTHON.rsplit('/bin/python',1)[0]
            and identity.get('CUDA_VISIBLE_DEVICES')=='','Existing venv interpreter/prefix does not match the actual CPU probe')
    require(Path(runtime.get('model_root','')).resolve()==Path(config['model_root']).resolve(),
            'Existing runtime was probed against a different local model')
    stages={row.get('name'):row for row in runtime.get('stages',[])}
    imports=stages.get('CPU_IMPORTS_PASS',{}); cfg=stages.get('LOCAL_CONFIG_PASS',{})
    images=stages.get('THREE_IMAGE_PREPROCESS_PASS',{}); meta=stages.get('META_MODEL_CONSTRUCTION_PASS',{})
    require(imports.get('cuda_initialized') is False and imports.get('torch')=='2.7.1+cu128'
            and imports.get('transformers')=='5.5.4' and imports.get('torch_cuda_build')=='12.8',
            'Existing runtime core imports differ from the reviewed CPU contract')
    require(cfg.get('model_type')=='qwen3_5' and cfg.get('architectures')==['Qwen3_5ForConditionalGeneration']
            and cfg.get('config_sha256')==sha(Path(config['model_root'])/'config.json'),
            'Existing runtime local model architecture/config changed')
    require(images.get('image_groups')==3 and images.get('image_token_id')==248056
            and len(images.get('image_grid_thw',[]))==3
            and images.get('tensor_devices') and set(images['tensor_devices'].values())=={'cpu'},
            'Existing runtime did not preprocess exactly three actual images on CPU')
    require(meta.get('model_class')=='Qwen3_5ForConditionalGeneration'
            and meta.get('parameter_devices')==['meta'] and meta.get('buffer_devices')==['meta']
            and meta.get('parameters')==27356728560,'Existing runtime lacks the exact empty-meta model construction')
    original=runtime.get('original_cpu_probe',{})
    require(Path(original.get('path','')).is_file() and sha(original['path'])==original.get('sha256'),
            'Original immutable CPU probe receipt changed')
    return python


def wait_dependencies(config, out):
    mode=config.get('runtime_mode','isolated')
    require(mode in ('isolated','existing_cpu_verified'),'Unknown model runtime mode')
    deadline=time.monotonic()+config['readiness_timeout_seconds']
    while True:
        reference_gate(config)
        download, runtime=read(config['download_verification']), read(config['runtime_verification'])
        if mode=='existing_cpu_verified':
            existing_runtime_gate(config,runtime)
            if download.get('status')=='DOWNLOAD_VERIFIED':return download,runtime
        elif download.get('status')=='DOWNLOAD_VERIFIED' and runtime.get('status')=='ISOLATED_RUNTIME_CPU_IMPORT_PASS': return download,runtime
        stages={}
        for name,key in (('download','download_verification'),('runtime','runtime_verification')):
            if name=='runtime' and mode=='existing_cpu_verified':
                stages[name]='EXISTING_RUNTIME_CPU_CONTRACT_PASS';continue
            progress=read(Path(config[key]).parent/'progress.json'); stage=progress.get('stage',progress.get('status','WAITING'))
            require(str(stage).lower()!='failed', name+' preparation failed; preserve its receipt/logs')
            if progress.get('pid') and process(progress['pid']) is None:
                expected='DOWNLOAD_VERIFIED' if name=='download' else 'ISOLATED_RUNTIME_CPU_IMPORT_PASS'
                require(read(config[key]).get('status')==expected, name+' preparation PID exited before verification')
            stages[name]=stage
        publish(out/'controller_state.json', dict(status='WAITING_DEPENDENCIES', stages=stages, pid=os.getpid(), gpu_lock_held=False))
        require(time.monotonic()<deadline, 'Bounded dependency-wait deadline exceeded')
        time.sleep(15)


def bridge_download(config, download, runtime, out):
    root=Path(config['model_root']).resolve()
    require((download.get('repo'),download.get('revision'))==(MODEL,REVISION) and Path(download['target']).resolve()==root,
            'Downloaded checkpoint repo/revision/target is not pinned Qwen27B')
    require(download.get('model_loaded') is False and download.get('gpu_used') is False, 'Download receipt must be CPU-only original verification')
    rows=download['files']; names=[row['path'] for row in rows]
    require(len(names)==len(set(names))==download['file_count'] and sum(row['bytes'] for row in rows)==download['total_bytes'], 'Download manifest counts differ')
    for row in rows:
        path=(root/row['path']).resolve()
        require(path.is_relative_to(root) and path.is_file() and path.stat().st_size==row['bytes'], 'Verified model file size/path changed: '+row['path'])
    config_row=next(row for row in rows if row['path']=='config.json')
    require(sha(root/'config.json')==config_row['sha256'], 'Model config SHA changed after download verification')
    shards=set(read(root/'model.safetensors.index.json')['weight_map'].values())
    require(len(shards)==download.get('weight_shards')==18 and shards<=set(names), 'Pinned 18-shard index is incomplete')
    if config.get('runtime_mode','isolated')=='existing_cpu_verified':
        python=existing_runtime_gate(config,runtime)
    else:
        require(runtime.get('GPU_used') is False and runtime.get('model_loaded') is False
                and runtime.get('previous_environments_changed') is False and runtime['metadata']['cuda_initialized'] is False,
                'Runtime receipt must describe an isolated CPU-only import check')
        python=Path(runtime['python']).resolve(); isolated=(BASE/'external/runtime_envs/qwen27b_pro6000_v1').resolve()
        require(python.is_relative_to(isolated) and python.is_file(), 'Model server interpreter is not the verified new isolated runtime')
    provenance=dict(repo_id=MODEL,revision=REVISION,status='DOWNLOAD_VERIFIED',model_root=str(root),
        original_receipt=str(Path(config['download_verification']).resolve()), original_receipt_sha256=sha(config['download_verification']),
        config_sha256=config_row['sha256'], files=rows, file_count=len(rows), total_bytes=download['total_bytes'])
    target=root/'download_provenance.json'
    if target.exists(): require(read(target)==provenance, 'Existing model provenance differs; refusing overwrite')
    else: write_new(target,provenance)
    for name,key in (('download_verification.original.json','download_verification'),('runtime_verification.original.json','runtime_verification')):
        with (out/name).open('xb') as stream: stream.write(Path(config[key]).read_bytes())
    return str(python)


def public_protocol_gate(config):
    """Validate a declared input control without importing native/model code."""
    condition=config['condition']
    version=config.get('protocol_version')
    if version is None:version='v3'if condition=='native_state_diagnostic'else'v2'
    allowed={'v2':{'identity_captioned','current_caption'},'v3':{'native_state_diagnostic'},'v4':{'identity_captioned'},'v5':{'native_state_diagnostic'}}
    require(version in allowed and condition in allowed[version],'Unsupported pilot protocol/condition pair')
    if version=='v4':
        require(config.get('observation_assistance','none')=='none','V4 is an image-only static-rules control, not native state assistance')
    if version=='v5':
        require(config.get('observation_assistance')=='PRIVILEGED_NATIVE_CURRENT_STATE_ASSISTANCE',
                'V5 joint control requires explicit privileged native current-state assistance')
    return version


def source_hashes(repo, protocol_version=None):
    modules=('family_qwen_policy','native_family_qwen','native_family_reference','native_family_world','native_family_pose',
             'family_workflow','family_visualization','family_navigation','native_runtime_adapter','family_observable_state')
    paths=[repo/'src/household_state_bench'/(name+'.py') for name in modules]
    paths+=[repo/'src/household_state_bench/data/scenarios/family_travel_packing_v2/inference_protocol.json',
            repo/'src/household_state_bench/data/scenarios/family_travel_packing_v2/inference_protocol_v2.json',
            repo/'benchmark/scenarios/family_travel_packing_v2/inference_protocol_v3.json',
            repo/'src/household_state_bench/data/scenarios/family_travel_packing_v2/inference_protocol_v3.json',
            repo/'assets/family_travel_packing_v2.json',repo/'assets/family_reference_context_v1.json',
            repo/'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py']
    paths+=[repo/'scripts'/name for name in ('serve_family_qwen.py','run_family_qwen.py','run_family_qwen_pilot.py')]
    if protocol_version=='v4':
        paths+=[repo/'benchmark/scenarios/family_travel_packing_v2/inference_protocol_v4.json',
                repo/'src/household_state_bench/data/scenarios/family_travel_packing_v2/inference_protocol_v4.json']
    if protocol_version=='v5':
        paths+=[repo/'benchmark/scenarios/family_travel_packing_v2/inference_protocol_v5.json',
                repo/'src/household_state_bench/data/scenarios/family_travel_packing_v2/inference_protocol_v5.json']
    return {str(path.relative_to(repo)):sha(path) for path in sorted(set(paths))}


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args(); config=read(args.config)
    require(os.name=='posix' and Path(config['repo']).resolve()==BASE, 'Pro6000 deployed checkout only')
    reference_gate(config)
    require(len(config['seeds'])==3 and all(type(s)is int for s in config['seeds']) and len(set(config['seeds']))==3, 'Provide three confirmed-unused distinct integer seeds')
    require(config['max_decisions']==64 and config['max_seconds']==500
            and config['condition'] in ('identity_captioned','current_caption','native_state_diagnostic'), 'Use a declared three-policy 64-choice/500-second condition')
    if config['condition']=='native_state_diagnostic':
        require(config.get('observation_assistance')=='PRIVILEGED_NATIVE_CURRENT_STATE_ASSISTANCE',
                'Native current-state assistance must be explicitly declared as a privileged diagnostic')
    public_protocol_gate(config)
    require(Path(config['native_python']).is_file() and Path(config['runtime']).is_file(), 'Set the reviewed original native interpreter/runtime JSON')
    out=Path(config['output']).resolve(); out.mkdir(parents=True,exist_ok=False)
    write_new(out/'controller_config.json',config)
    try:
        download,runtime=wait_dependencies(config,out); server_python=bridge_download(config,download,runtime,out)
        run_locked(config,out,server_python)
    except BaseException as failure:
        publish(out/'controller_state.json',dict(status='ERROR',error=repr(failure),pid=os.getpid()))
        if not (out/'summary.json').exists(): write_new(out/'summary.json',dict(status='ERROR',error=repr(failure),episodes=[],training=False))
        raise


def run_locked(config,out,server_python):
    import fcntl
    records=BASE/'outputs/operator_records'; lock=(records/'pro6000_gpu0.lock').open('a+')
    owner=records/'gpu0_current_owner.json'; deadline=time.monotonic()+config['readiness_timeout_seconds']
    while True:
        try: fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            publish(out/'controller_state.json',dict(status='WAITING_GPU0_FLOCK',pid=os.getpid(),gpu_lock_held=False))
            require(time.monotonic()<deadline,'GPU0 lock wait deadline exceeded'); time.sleep(15); continue
        old=read(owner); old_pids=[old.get(k) for k in ('pid','parent_pid','server_pid','native_pid')]
        for key in ('parent','server','native'):
            value=old.get(key); old_pids.append(value.get('pid') if isinstance(value,dict) else value)
        if any(pid and pid!=os.getpid() and process(pid) is not None for pid in old_pids):
            fcntl.flock(lock.fileno(),fcntl.LOCK_UN); require(time.monotonic()<deadline,'Previous informational owner is still alive'); time.sleep(15); continue
        break
    write_new(out/'gpu0_owner_before.json',old)
    parent=process(os.getpid()); server=native=None; server_id=native_id=None; episodes=[]; error=None; health={}
    def update_owner(status):
        row=dict(status=status,tag=config['tag'],pid=os.getpid(),parent=parent,server=server_id,native=native_id,
                 physical_gpu=0,gpu_uuid=UUID,output=str(out),updated_at=time.time(),gpu_lock_held=True)
        publish(owner,row); publish(out/'controller_state.json',row)
    try:
        reference_gate(config); protocol_version=public_protocol_gate(config)
        frozen=source_hashes(BASE,protocol_version=protocol_version)
        for seed in config['seeds']:
            require(not(BASE/'outputs/operator_records/family_seeds'/(str(seed)+'.json')).exists(),'A selected seed is already consumed')
        write_new(out/'launch_freeze.json',dict(source_sha256=frozen,reference_audit_sha256=config['reference_audit_sha256'],
            download_receipt_sha256=sha(config['download_verification']),runtime_receipt_sha256=sha(config['runtime_verification']),
            parent=parent,tag=config['tag'],physical_gpu=0,gpu_uuid=UUID,policies=POLICIES,seeds=config['seeds'],
            public_protocol_version=protocol_version,observation_condition=config['condition']))
        update_owner('OWNED_THREE_PILOT_BATCH')
        with socket.socket() as probe: require(probe.connect_ex(('127.0.0.1',config['port']))!=0,'Port already owned; never adopt an existing server')
        server_env=os.environ.copy()
        for key in ('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','LD_LIBRARY_PATH'): server_env.pop(key,None)
        server_env.update(CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1',HRI_FAMILY_PILOT_TAG=config['tag'])
        command=[server_python,str(BASE/'scripts/serve_family_qwen.py'),'--repo',str(BASE),'--model-root',config['model_root'],
                 '--port',str(config['port']),'--startup-record',str(out/'server_startup.json')]
        with (out/'server.log').open('xb') as log:
            server=subprocess.Popen(command,env=server_env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        server_id=wait_child_identity(server,command)
        write_new(out/'server_process.json',dict(server_id,tag=config['tag'])); update_owner('MODEL_LOADING')
        deadline=time.monotonic()+config['server_startup_timeout_seconds']; health={}
        while health.get('status')!='MODEL_READY':
            require(server.poll() is None,'Owned model server exited during startup')
            try:
                with urllib.request.urlopen('http://127.0.0.1:'+str(config['port'])+'/health',timeout=3) as response: health=json.load(response)
            except OSError: pass
            require(time.monotonic()<deadline,'Owned model server startup timed out')
            if health.get('status')!='MODEL_READY': time.sleep(15)
        require(health.get('pid')==server.pid and health.get('gpu_uuid')==UUID and health.get('model')==MODEL
                and health.get('revision')==REVISION and health.get('physical_gpu')==0
                and health.get('training') is False and health.get('optimizer_steps')==0
                and health.get('trainable_parameters')==0,'Health belongs to a different server/model/GPU or unfrozen model')
        write_new(out/'server_health_ready.json',health)
        for index,(policy,seed) in enumerate(zip(POLICIES,config['seeds'])):
            reference_gate(config)
            require(all(sha(BASE/path)==value for path,value in frozen.items()),'Frozen inference/native source changed; no next episode')
            require(server.poll() is None and process(server.pid)==server_id,'Owned model server identity was lost')
            episode=out/('episode_'+str(index+1)+'_'+policy); env=os.environ.copy()
            for key in ('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE'): env.pop(key,None)
            env.update(CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1',HRI_FAMILY_PILOT_TAG=config['tag'])
            command=[config['native_python'],str(BASE/'scripts/run_family_qwen.py'),'--repo',str(BASE),'--runtime',config['runtime'],
                '--out',str(episode),'--model-root',config['model_root'],'--reference-audit',config['reference_audit'],
                '--port',str(config['port']),'--seed',str(seed),'--private-policy',policy,'--condition',config['condition'],
                '--protocol-version',protocol_version,
                '--max-decisions','64','--max-seconds','500']
            started=time.monotonic()
            with (out/('episode_'+str(index+1)+'.log')).open('xb') as log:
                native=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            native_id=wait_child_identity(native,command)
            write_new(out/('episode_'+str(index+1)+'_process.json'),dict(native_id,tag=config['tag'])); update_owner('RUNNING_'+policy)
            native.wait(timeout=config['episode_wall_timeout_seconds'])
            result=read(episode/'result.json'); cleanup=read(episode/'owned_cleanup.json'); wall=time.monotonic()-started
            row=dict(policy=policy,seed=seed,output=str(episode),returncode=native.returncode,status=result.get('status'),success=result.get('success'),
                episode_wall_seconds=wall,native_simulation_seconds=result.get('native_time_seconds'),
                inference_request_wall_seconds=result.get('total_inference_wall_seconds'),model_calls=result.get('model_calls'),
                wait_choices=result.get('wait_choices'),invalid_outputs=result.get('invalid_outputs'),rejected_actions=result.get('rejected_actions'))
            if isinstance(row['inference_request_wall_seconds'],(int,float)): row['native_and_io_wall_seconds']=wall-row['inference_request_wall_seconds']
            episodes.append(row); write_new(out/('episode_'+str(index+1)+'_summary.json'),row)
            require(native.returncode==0 and result.get('status') in ('COMPLETE','DECISION_LIMIT','TASK_TIMEOUT')
                    and result.get('optimizer_steps')==0 and cleanup.get('owned_environment_closed') is True,'Native pilot infrastructure/cleanup failed; stop batch')
            native=native_id=None; update_owner('PILOT_FINISHED_'+policy)
    except BaseException as failure: error=repr(failure)
    finally:
        try:
            cleanup_errors=[]
            for child,identity in ((native,native_id),(server,server_id)):
                try: stop_owned(child,identity)
                except BaseException as cleanup_error: cleanup_errors.append(repr(cleanup_error))
            if cleanup_errors: error=(error or '')+'; cleanup='+repr(cleanup_errors); update_owner('CLEANUP_INCOMPLETE')
            else: publish(owner,dict(status='RELEASED',tag=config['tag'],pid=None,parent=None,server=None,native=None,
                                     physical_gpu=0,last_parent=parent,output=str(out),updated_at=time.time()))
        finally: fcntl.flock(lock.fileno(),fcntl.LOCK_UN); lock.close()
        write_new(out/'summary.json',dict(status='COMPLETED_THREE_PILOTS' if error is None and len(episodes)==3 else 'ERROR',
            error=error,episodes=episodes,successful_tasks=sum(row['success'] is True for row in episodes),
            server_load_wall_seconds=health.get('load_wall_seconds'),
            training=False,optimizer_steps=0,scope='Three pilot episodes only; not an endless runner or benchmark generalization claim.'))
        publish(out/'controller_state.json',dict(status='COMPLETED_THREE_PILOTS' if error is None else 'ERROR',error=error,pid=os.getpid(),gpu_lock_held=False))
    if error: raise RuntimeError(error)


if __name__=='__main__': main()
