"""One owned Qwen27B server + one bounded Dinner episode on Pro6000 GPU0.

CPU-safe import. No download/install/adoption/training, native import or model
construction here. The worker authenticates its inherited already-held group
flock; it must never independently acquire that shared lock.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import socket
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
POLICY = 'private_dinner_priority_01'
PRIVATE_POLICIES = frozenset(('private_dinner_priority_01','private_dinner_priority_02','private_dinner_priority_03'))
PORT = 8851
REFERENCE_SEED = 104620011
NATIVE_PYTHON = '/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python'
AUDIT_CHECKS = {'result_complete', 'exact_three_prepared', 'exact_same_id_pot_membership', 'final_current_native_state',
                'actual_cooking_stove_checks', 'three_same_tick_views', 'metadata_continuity', 'full_video_decode',
                'frozen_sources_preserved', 'owned_native_cleanup'}


def require(ok, message):
    if not ok: raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):value.update(block)
    return value.hexdigest()


def write_new(path, value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def selected_private_policy(config):
    policy=config.get('private_policy',POLICY)
    require(isinstance(policy,str) and policy in PRIVATE_POLICIES,'Unknown private Dinner human policy')
    return policy


def selected_robot_controller(config):
    kind=config.get('robot_controller','frozen_qwen27b')
    require(kind in('frozen_qwen27b','frozen_mlp_head'),'Explicit Qwen generation or frozen MLP-head controller required')
    if kind=='frozen_mlp_head':require(config.get('protocol_version')=='v3','Frozen head requires unchanged native V3')
    return kind


def head_binding(config):
    if selected_robot_controller(config)!='frozen_mlp_head':return{}
    folder=Path(config['head_dir']).resolve()
    pin(folder/'head_state.pt',config['head_checkpoint_sha256']);pin(folder/'head_config.json',config['head_config_sha256'])
    return dict(robot_controller='frozen_mlp_head',head_dir=str(folder),
        head_checkpoint_sha256=config['head_checkpoint_sha256'],head_config_sha256=config['head_config_sha256'])


def load_helper():
    spec=importlib.util.spec_from_file_location('dinner_owned_family_controller_helpers',Path(__file__).with_name('run_family_qwen_pilot.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def pin(path, expected):
    require(isinstance(expected,str) and len(expected)==64 and all(c in '0123456789abcdef' for c in expected), 'Actual lowercase SHA256 required')
    path=Path(path).resolve();require(path.is_file() and sha(path)==expected,'Pinned file changed: '+str(path));return path


def reference_and_camera_gate(config):
    version=config.get('protocol_version','v2')
    require(version in ('v2','v3'),'Explicit native Dinner v2/v3 input contract required')
    audit=read(pin(config['reference_audit'],config['reference_audit_sha256']))
    require(audit.get('status')=='PASS' and audit.get('scenario')=='dinner_preparation_v4'
            and audit.get('seed')==REFERENCE_SEED and audit.get('native_reference_only') is True
            and audit.get('model_requests')==0 and audit.get('training_steps')==0
            and audit.get('check_count')==10 and set(audit.get('checks',{}))==AUDIT_CHECKS
            and all(v is True for v in audit['checks'].values()),'Complete decoded Dinner run08 native reference PASS required')
    camera=read(pin(config['camera_gate'],config['camera_gate_sha256']))
    schema='dinner_composite_camera_gate_v1' if version=='v2' else 'dinner_native_crop_camera_gate_v3'
    require(camera.get('schema')==schema and camera.get('status')=='PASS'
            and camera.get('scenario_id')=='dinner_preparation_v4' and camera.get('protocol_version')==version
            and camera.get('model_requests')==0 and camera.get('source_view_count')==4 and camera.get('model_image_count')==3
            and camera.get('raw_reference_audit_sha256')==config['reference_audit_sha256']
            and isinstance(camera.get('evidence'),dict) and bool(camera['evidence']), 'Pinned four-source/three-image composite camera review PASS required')
    if version=='v3':
        require(camera.get('validation_scope')=='PRELAUNCH_INPUT_PACKAGING_QA'
                and camera.get('fixed_crop_box')==[200,200,400,400] and camera.get('scale')==3
                and camera.get('resampling')=='LANCZOS'
                and camera.get('native_camera_geometry_changed') is False
                and camera.get('protocol_sha256')==config['source_pins'][
                    'src/household_state_bench/data/scenarios/dinner_preparation_v4/inference_protocol_v3.json'],
                'V3 needs its own fixed-crop prelaunch input-packaging review; not a fresh native-task validation')
    return audit,camera


def required_sources(repo):
    repo=Path(repo)
    names={'scripts/run_dinner_qwen_pilot.py','scripts/run_dinner_qwen_worker.py','scripts/serve_family_qwen.py',
           'scripts/run_family_qwen_pilot.py','src/household_state_bench/family_qwen_policy.py',
           'src/household_state_bench/family_visualization.py','src/household_state_bench/native_runtime_adapter.py',
           'vendor/prototypes/dinner_preparation_v3/SOURCE_MANIFEST.json'}
    for folder,pattern in (('src/household_state_bench','*dinner*.py'),
                           ('benchmark/scenarios/dinner_preparation_v4','**/*.json'),
                           ('src/household_state_bench/data/scenarios/dinner_preparation_v4','**/*.json'),
                           ('vendor/prototypes/dinner_preparation_v3','**/*.py')):
        names.update(p.relative_to(repo).as_posix() for p in (repo/folder).glob(pattern) if p.is_file())
    for base in ('benchmark','src/household_state_bench/data'):
        for version in ('v2','v3'):
            names.add(base+'/scenarios/dinner_preparation_v4/inference_protocol_'+version+'.json')
    return names


def source_gate(repo, pins):
    repo=Path(repo).resolve()
    require(isinstance(pins,dict) and required_sources(repo)<=set(pins),'Entire Dinner/server/helper/vendor closure must be source-pinned')
    result={}
    for relative,expected in pins.items():
        key=PurePosixPath(relative)
        require(isinstance(relative,str) and '\\' not in relative and not key.is_absolute() and '..' not in key.parts,
                'Source pins must use contained repository-relative paths')
        path=(repo/relative).resolve()
        require(path.is_relative_to(repo) and path.suffix in ('.py','.json') and path.is_file() and path.stat().st_size<=16*1024**2,
                'Source pin is outside the small code/JSON closure: '+relative)
        pin(path,expected);result[relative]=expected
    return result


def validate_config(config, helper, repo=ROOT):
    require(os.name=='posix' and Path(repo).resolve()==helper.BASE and Path(config['repo']).resolve()==helper.BASE,'Authorized Pro6000 BASE only')
    require(config.get('runtime_mode')=='existing_cpu_verified' and config.get('model_python')==helper.EXISTING_PYTHON
            and config.get('native_python')==NATIVE_PYTHON,'Use the existing verified model/native interpreters without resolving venv symlinks')
    require(Path(config['model_python']).is_file() and Path(config['native_python']).is_file(),'Existing interpreters missing')
    kind=selected_robot_controller(config)
    if kind=='frozen_mlp_head':
        require({'scripts/serve_dinner_frozen_head.py','scripts/dinner_frozen_head.py'}<=set(config['source_pins']), 'Explicit head server and feature implementation must be source-pinned')
        require(Path(config['head_dir']).resolve().is_relative_to(helper.BASE/'outputs'),'Trained head must be under authorized repository outputs')
        head_binding(config)
    require(config.get('port')==PORT and config.get('protocol_version') in ('v2','v3')
            and selected_private_policy(config) in PRIVATE_POLICIES and config.get('max_decisions')==64 and config.get('max_seconds')==500,
            'One allowlisted v2/v3 Dinner policy / port8851 / 64 choices / 500 native seconds required')
    require(type(config.get('seed')) is int and config['seed']>=0,'A confirmed-unused integer seed is required')
    require(isinstance(config.get('tag'),str) and 0<len(config['tag'])<=100,'Bounded group tag required')
    for key,maximum in (('readiness_timeout_seconds',7200),('server_startup_timeout_seconds',1200),('episode_wall_timeout_seconds',7200)):
        require(type(config.get(key)) in (int,float) and 0<config[key]<=maximum,'Invalid bounded timeout: '+key)
    require(Path(config['runtime']).is_file() and (Path(config['assets'])/'manifest.json').is_file(),'Existing native runtime/assets required')
    out=Path(config['output']).resolve()
    require(out.is_relative_to(helper.BASE/'outputs') and not out.exists(),'Fresh output under BASE/outputs required')
    source_gate(helper.BASE,config['source_pins']);reference_and_camera_gate(config)
    return out


def worker_command(config, binding_path, binding_sha, freeze_path, parent, lock_fd):
    command=[config['native_python'],str(Path(config['repo'])/'scripts/run_dinner_qwen_worker.py'),
        '--repo',config['repo'],'--runtime',config['runtime'],'--assets',config['assets'],
        '--out',str(Path(config['output'])/'episode'),'--seed',str(config['seed']),'--port',str(PORT),
        '--model-root',config['model_root'],'--private-policy',selected_private_policy(config),'--protocol-version',config.get('protocol_version','v2'),
        '--max-decisions','64','--max-seconds','500','--parent-pid',str(parent['pid']),
        '--parent-start-tick',str(parent['start_tick']),'--parent-lock-fd',str(lock_fd),
        '--parent-binding',str(binding_path),'--parent-binding-sha256',binding_sha,'--source-freeze',str(freeze_path)]
    if selected_robot_controller(config)=='frozen_mlp_head':
        for key,value in head_binding(config).items():command+=['--'+key.replace('_','-'),value]
    return command


def prove_lock_held(lock_path):
    """Only probe a NEW file description; never flock/unlock the inherited FD."""
    import fcntl
    fd=os.open(str(lock_path),os.O_RDWR)
    try:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        fcntl.flock(fd,fcntl.LOCK_UN)
        raise RuntimeError('Group lock was not already held; worker must not self-acquire it')
    finally:os.close(fd)


def verify_worker_binding(args):
    """Read-only parent/server/source attestation before worker native imports.

    The sole mutation is opening/closing a separate lock-probe FD. A blocked
    probe is required. The inherited shared-open-description FD is never locked,
    unlocked, closed or otherwise changed here. No process is adopted/signalled.
    """
    helper=load_helper();repo=Path(args.repo).resolve()
    require(os.name=='posix' and repo==helper.BASE and os.environ.get('CUDA_VISIBLE_DEVICES')=='0','Pro6000 physical GPU0 child only')
    require(os.getppid()==args.parent_pid,'Worker is not the direct child of the bound parent; refusing adoption')
    binding_path=pin(args.parent_binding,args.parent_binding_sha256);binding=read(binding_path)
    require(binding.get('schema')=='dinner_qwen_gpu_group_binding_v1' and binding.get('physical_gpu')==0
            and binding.get('gpu_uuid')==helper.UUID and binding.get('repo')==str(repo),'Wrong Dinner group/GPU/repository binding')
    parent=binding['parent'];server=binding['server'];locked=binding['lock'];episode=binding['episode']
    require(parent.get('pid')==args.parent_pid and parent.get('start_tick')==args.parent_start_tick
            and helper.process(args.parent_pid)==parent,'Exact live parent PID/start-tick/argv changed')
    require(helper.process(server.get('pid'))==server,'Exact owned model-server PID/start-tick/argv changed')
    canonical=repo/'outputs/operator_records/pro6000_gpu0.lock'
    require(Path(locked['path']).resolve()==canonical and type(locked['fd']) is int and locked['fd']==args.parent_lock_fd,
            'Inherited shared group lock path/FD mismatch')
    held=os.fstat(args.parent_lock_fd);actual=canonical.stat()
    require((held.st_dev,held.st_ino)==(actual.st_dev,actual.st_ino)==(locked['device'],locked['inode']), 'Inherited lock dev/inode mismatch')
    prove_lock_held(canonical)
    expected=dict(out=str(Path(args.out).resolve()),seed=args.seed,port=args.port,protocol_version=args.protocol_version,
                  private_policy=args.private_policy,max_decisions=args.max_decisions,max_seconds=args.max_seconds)
    mode=dict(robot_controller=getattr(args,'robot_controller','frozen_qwen27b'),protocol_version=args.protocol_version)
    if mode['robot_controller']=='frozen_mlp_head':
        mode.update(head_dir=args.head_dir,head_checkpoint_sha256=args.head_checkpoint_sha256,head_config_sha256=args.head_config_sha256)
    head=head_binding(mode);expected.update(head)
    require(episode==expected and episode['protocol_version'] in ('v2','v3') and episode['private_policy'] in PRIVATE_POLICIES
            and episode['port']==PORT and episode['max_decisions']==64 and episode['max_seconds']==500,
            'Worker episode/output/seed/protocol/budget differs from parent')
    require(binding['model_root']==str(Path(args.model_root).resolve()),'Worker/model-root mismatch')
    freeze_path=pin(args.source_freeze,binding['source_freeze']['sha256'])
    require(freeze_path==Path(binding['source_freeze']['path']).resolve() and freeze_path.parent==binding_path.parent,
            'Worker freeze/binding path mismatch')
    freeze=read(freeze_path);source_gate(repo,freeze['source_sha256'])
    for path,expected_sha in freeze['input_sha256'].items():pin(path,expected_sha)
    require(freeze.get('parent')==parent and freeze.get('seed')==args.seed and freeze.get('protocol_version')==args.protocol_version
            and freeze.get('private_policy')==args.private_policy, 'Frozen parent/seed/protocol/private-policy mismatch')
    require(all(freeze.get(key)==value for key,value in head.items()),'Frozen explicit head controller/checkpoint differs')
    health=read(pin(binding_path.parent/'server_health_ready.json',binding['server_health_sha256']))
    require(health.get('pid')==server['pid'] and health.get('model')==helper.MODEL and health.get('revision')==helper.REVISION
            and health.get('physical_gpu')==0 and health.get('gpu_uuid')==helper.UUID,'Bound server health differs')
    claim=read(pin(binding['seed_claim']['path'],binding['seed_claim']['sha256']))
    require(claim.get('seed')==args.seed and claim.get('parent')==parent and claim.get('episode_output')==episode['out'], 'Seed was not claimed by this exact parent/episode')
    return dict(schema='dinner_qwen_verified_inherited_group_v1',verified=True,parent=parent,server=server,
                binding_sha256=args.parent_binding_sha256,source_freeze_sha256=binding['source_freeze']['sha256'],
                lock=dict(path=str(canonical),fd=args.parent_lock_fd,device=held.st_dev,inode=held.st_ino,separate_probe_blocked=True),
                physical_gpu=0,gpu_uuid=helper.UUID,episode=episode,native_or_model_import_performed=False)


def classify_result(returncode,result,cleanup):
    require(returncode==0,'Worker nonzero exit is infrastructure failure')
    require(cleanup.get('owned_environment_closed') is True,'Owned native environment cleanup missing')
    require(result.get('optimizer_steps')==0 and type(result.get('model_calls')) is int and 1<=result['model_calls']<=64,
            'Invalid model-call/training record')
    status=str(result.get('evaluation_status',result.get('status',''))).upper()
    if status=='COMPLETE' and result.get('success') is True:return 'TASK_COMPLETE'
    if status in ('DECISION_LIMIT','TASK_TIMEOUT','DEADLINE') and result.get('success') is False:return 'TASK_FAILED'
    raise RuntimeError('Unknown/inconsistent Dinner worker status is infrastructure failure: '+status)


def health_gate(health,child,config,helper):
    if selected_robot_controller(config)=='frozen_mlp_head':
        head=head_binding(config);head_config=read(Path(head['head_dir'])/'head_config.json')
        require(health.get('status')=='FROZEN_HEAD_READY'and health.get('policy_kind')=='frozen_mlp_head'
            and health.get('generation_mode')=='NONE_CLASSIFIER_ARGMAX'and health.get('generated_tokens')==0
            and health.get('pid')==child.pid and health.get('model')==helper.MODEL and health.get('revision')==helper.REVISION
            and health.get('physical_gpu')==0 and health.get('gpu_uuid')==helper.UUID and health.get('host')=='127.0.0.1'and health.get('port')==PORT
            and health.get('training')is False and health.get('optimizer_steps')==0
            and health.get('backbone_trainable_parameters')==health.get('head_trainable_parameters')==0
            and health.get('torch_version')=='2.7.1+cu128'and health.get('transformers_version')=='5.5.4'
            and health.get('max_image_pixels')==1048576 and health.get('min_pixels')==65536
            and Path(health.get('model_root','')).resolve()==Path(config['model_root']).resolve()
            and Path(health.get('head_dir','')).resolve()==Path(head['head_dir'])
            and health.get('config_sha256')==sha(Path(config['model_root'])/'config.json')
            and health.get('source_sha256')==config['source_pins']['scripts/serve_dinner_frozen_head.py']
            and health.get('feature_source_sha256')==config['source_pins']['scripts/dinner_frozen_head.py']
            and health.get('head_checkpoint_sha256')==head['head_checkpoint_sha256']and health.get('head_config_sha256')==head['head_config_sha256']
            and health.get('protocol_version')=='v3'and health.get('protocol_sha256')==config['source_pins']['src/household_state_bench/data/scenarios/dinner_preparation_v4/inference_protocol_v3.json']
            and health.get('training_feature_manifest_sha256')==head_config.get('feature_manifest_sha256')
            and health.get('action_catalog')==head_config.get('action_catalog')
            and health.get('head_structure')=={key:head_config[key]for key in('hidden_dim','width','classes')},
            'Owned explicit frozen-head server/checkpoint/runtime health mismatch')
        return
    require(health.get('status')=='MODEL_READY' and health.get('pid')==child.pid and health.get('model')==helper.MODEL
            and health.get('revision')==helper.REVISION and health.get('gpu_uuid')==helper.UUID and health.get('physical_gpu')==0
            and health.get('training') is False and health.get('optimizer_steps')==0 and health.get('trainable_parameters')==0
            and health.get('torch_version')=='2.7.1+cu128' and health.get('transformers_version')=='5.5.4'
            and health.get('host')=='127.0.0.1' and health.get('port')==PORT and health.get('max_image_pixels')==1048576
            and Path(health.get('model_root','')).resolve()==Path(config['model_root']).resolve()
            and health.get('config_sha256')==sha(Path(config['model_root'])/'config.json')
            and health.get('source_sha256')==config['source_pins']['scripts/serve_family_qwen.py'], 'Owned frozen Qwen server health mismatch')


def wait_for_owned_exits(worker, server, *, prior_error=None, cleanup_errors=(), sleep=time.sleep, publish=None):
    """Retain the caller's flock until ALL owned Popen handles prove exit.

    Never signal, re-adopt or inspect another process. Even an interrupted wait
    or failed status publication cannot justify releasing a live group's lock.
    The caller may unlock/close its FD only after this function returns.
    """
    errors=list(cleanup_errors);iterations=0
    while True:
        closed=[]
        for child in (worker,server):
            try:closed.append(child is None or child.poll() is not None)
            except BaseException as failure:closed.append(False);errors.append('exit observation: '+repr(failure))
        state=dict(owned_worker_closed=closed[0],owned_server_closed=closed[1],wait_iterations=iterations)
        if all(closed):
            error=prior_error
            if errors:error=(error or '')+'; cleanup='+repr(errors)
            return dict(state,error=error,cleanup_errors=errors)
        if publish is not None:
            try:publish(state)
            except BaseException as failure:errors.append('cleanup status publication: '+repr(failure))
        try:sleep(2)
        except BaseException as failure:errors.append('cleanup wait interrupted: '+repr(failure))
        iterations+=1


def run_locked(config,out,helper):
    import fcntl
    policy=selected_private_policy(config)
    kind=selected_robot_controller(config);head=head_binding(config)
    records=helper.BASE/'outputs/operator_records';records.mkdir(parents=True,exist_ok=True)
    lock_path=records/'pro6000_gpu0.lock';lock=lock_path.open('a+');owner=records/'gpu0_current_owner.json'
    deadline=time.monotonic()+config['readiness_timeout_seconds']
    while True:
        try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            require(time.monotonic()<deadline,'Shared GPU0 lock wait timed out');time.sleep(2);continue
        old=helper.read(owner);pids=[old.get(k)for k in ('pid','parent_pid','server_pid','native_pid')]
        pids += [(old.get(k)or{}).get('pid')if isinstance(old.get(k),dict)else old.get(k)for k in ('parent','server','native')]
        if any(p and p!=os.getpid() and helper.process(p)is not None for p in pids):
            fcntl.flock(lock.fileno(),fcntl.LOCK_UN);require(time.monotonic()<deadline,'Previous informational GPU0 owner is still live');time.sleep(2);continue
        break
    server=worker=server_id=worker_id=None;error=None;task=None;health={};parent=helper.process(os.getpid())
    def publish(status):
        row=dict(status=status,tag=config['tag'],pid=os.getpid(),parent=parent,server=server_id,native=worker_id,
                 server_pid=server.pid if server else None,native_pid=worker.pid if worker else None,
                 physical_gpu=0,gpu_uuid=helper.UUID,gpu_lock_held=True,output=str(out),updated_at=time.time())
        helper.publish(owner,row);helper.publish(out/'controller_state.json',row)
    try:
        write_new(out/'gpu0_owner_before.json',old);require(parent is not None,'Actual controller identity missing')
        reference_and_camera_gate(config);pins=source_gate(helper.BASE,config['source_pins'])
        gpu=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
        gpu_uuid,free=[x.strip()for x in gpu.strip().split(',')]
        require(gpu_uuid==helper.UUID and int(free)>=60000,'Pinned physical GPU0/free>=60000MiB gate failed')
        compute=subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True)
        write_new(out/'gpu0_admission.json',dict(gpu=gpu,compute_inventory=compute,unrelated_compute_jobs_are_not_an_idle_only_block=True))
        with socket.socket()as probe:require(probe.connect_ex(('127.0.0.1',PORT))!=0,'Port8851 already owned; never adopt a server')
        seeds=records/'dinner_seeds';seeds.mkdir(exist_ok=True);claim_path=seeds/(str(config['seed'])+'.json')
        write_new(claim_path,dict(seed=config['seed'],parent=parent,group_output=str(out),episode_output=str(out/'episode'),
                                 scenario='dinner_preparation_v4',mode='qwen_model_evaluation',consumed_even_if_startup_fails=True))
        inputs={str(Path(config[k]).resolve()):sha(config[k])for k in ('runtime','download_verification','runtime_verification','reference_audit','camera_gate')}
        inputs[str((Path(config['assets'])/'manifest.json').resolve())]=sha(Path(config['assets'])/'manifest.json')
        inputs[str(out/'controller_config.json')]=sha(out/'controller_config.json')
        if head:
            for name in('head_state.pt','head_config.json'):
                path=Path(head['head_dir'])/name;inputs[str(path)]=sha(path)
        snapshot=out/'source_snapshot';snapshot.mkdir()
        for relative,expected in pins.items():
            raw=(helper.BASE/relative).read_bytes();require(hashlib.sha256(raw).hexdigest()==expected,'Source changed before freeze')
            target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
        freeze_path=out/'launch_freeze.json'
        write_new(freeze_path,dict(schema='dinner_qwen_group_freeze_v1',source_sha256=pins,input_sha256=inputs,parent=parent,
            seed=config['seed'],private_policy=policy,protocol_version=config['protocol_version'],physical_gpu=0,gpu_uuid=helper.UUID,
            port=PORT,max_decisions=64,max_native_seconds=500,model=helper.MODEL,revision=helper.REVISION,
            model_python=config['model_python'],native_python=config['native_python'],training=False,optimizer_steps=0,**head))
        def stable():
            source_gate(helper.BASE,pins)
            for path,value in inputs.items():pin(path,value)
            for child,identity in ((server,server_id),(worker,worker_id)):
                if child is not None and child.poll()is None:require(identity is not None and helper.process(child.pid)==identity,'Owned process identity changed')
        publish('OWNED_DINNER_QWEN_GROUP')
        env=os.environ.copy()
        for key in ('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','LD_LIBRARY_PATH'):env.pop(key,None)
        env.update(CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1',HRI_FAMILY_PILOT_TAG=config['tag'])
        command=[config['model_python'],str(helper.BASE/('scripts/serve_dinner_frozen_head.py'if head else'scripts/serve_family_qwen.py')),'--repo',str(helper.BASE),
                 '--model-root',config['model_root'],'--port',str(PORT),'--startup-record',str(out/'server_startup.json')]
        command+=['--head-dir',head['head_dir']]if head else['--max-image-pixels','1048576']
        with (out/'server.log').open('xb')as log:
            server=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        server_id=helper.wait_child_identity(server,command);write_new(out/'server_process.json',server_id);publish('MODEL_LOADING')
        deadline=time.monotonic()+config['server_startup_timeout_seconds']
        while True:
            stable();require(server.poll()is None,'Owned server exited while loading')
            try:
                with urllib.request.urlopen('http://127.0.0.1:%d/health'%PORT,timeout=3)as response:health=json.load(response)
            except OSError:health={}
            if health.get('status')==('FROZEN_HEAD_READY'if head else'MODEL_READY'):break
            require(time.monotonic()<deadline,'Owned server startup deadline exceeded');time.sleep(2)
        health_gate(health,server,config,helper);write_new(out/'server_health_ready.json',health);stable()
        stat=os.fstat(lock.fileno());binding_path=out/'gpu_group_binding.json'
        binding=dict(schema='dinner_qwen_gpu_group_binding_v1',repo=str(helper.BASE),parent=parent,server=server_id,
            lock=dict(path=str(lock_path),fd=lock.fileno(),device=stat.st_dev,inode=stat.st_ino),
            server_health_sha256=sha(out/'server_health_ready.json'),source_freeze=dict(path=str(freeze_path),sha256=sha(freeze_path)),
            seed_claim=dict(path=str(claim_path),sha256=sha(claim_path)),model_root=str(Path(config['model_root']).resolve()),
            episode=dict(out=str(out/'episode'),seed=config['seed'],port=PORT,protocol_version=config['protocol_version'],private_policy=policy,max_decisions=64,max_seconds=500,**head),
            physical_gpu=0,gpu_uuid=helper.UUID)
        write_new(binding_path,binding)
        command=worker_command(config,binding_path,sha(binding_path),freeze_path,parent,lock.fileno())
        write_new(out/'worker_launch.json',dict(argv=command,pass_fds=[lock.fileno()],binding_sha256=sha(binding_path)))
        with (out/'worker.log').open('xb')as log:
            worker=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                    start_new_session=True,pass_fds=(lock.fileno(),))
        worker_id=helper.wait_child_identity(worker,command);write_new(out/'worker_process.json',worker_id);publish('RUNNING_ONE_DINNER_EPISODE')
        worker.wait(timeout=config['episode_wall_timeout_seconds']);stable()
        result=helper.read(out/'episode/result.json');cleanup=helper.read(out/'episode/owned_cleanup.json')
        model_audit=helper.read(out/'episode/model_episode_audit.json')
        require(model_audit.get('status')=='PASS' and model_audit.get('private_policy')==policy
                and model_audit.get('checks',{}).get('private_policy_launch_bound') is True,
                'Worker audit does not bind the selected private human policy')
        classification=classify_result(worker.returncode,result,cleanup)
        if head:
            require(server.poll()is None and helper.process(server.pid)==server_id,'Owned head server exited before final counters')
            with urllib.request.urlopen('http://127.0.0.1:%d/health'%PORT,timeout=3)as response:after=json.load(response)
            health_gate(after,server,config,helper);write_new(out/'head_server_health_after.json',after)
            require(after.get('counts')==dict(requests=result['model_calls'],errors=0,backbone_forward_calls=result['model_calls'],
                head_forward_calls=result['model_calls'],head_predictions=result['model_calls'],generated_tokens=0),'Actual head server inference counters differ from native decisions')
        task=dict(classification=classification,returncode=worker.returncode,status=result.get('status'),
                  evaluation_status=result.get('evaluation_status'),success=result.get('success'),model_calls=result['model_calls'],
                  max_decisions=64,max_native_seconds=500,private_policy=policy,seed=config['seed'],output=str(out/'episode'),
                  policy_specific_full_reference_validated=policy==POLICY,
                  reference_scope='Primary-policy reference and shared camera geometry; other policies are exploratory closed-loop pilots.')
        if head:task.update(head,policy_kind=kind,generation_mode='NONE_CLASSIFIER_ARGMAX',generated_tokens=0,llm_generation_calls=0,
            backbone_forward_calls=result['backbone_forward_calls'],head_forward_calls=result['head_forward_calls'],head_predictions=result['head_predictions'])
        write_new(out/'episode_summary.json',task)
    except BaseException as failure:error=repr(failure)
    finally:
        cleanup_errors=[]
        try:
            for child,identity in ((worker,worker_id),(server,server_id)):
                try:helper.stop_owned(child,identity)
                except BaseException as failure:cleanup_errors.append(repr(failure))
            write_new(out/'owned_group_cleanup.json',dict(owned_worker_closed=worker is None or worker.poll()is not None,
                owned_server_closed=server is None or server.poll()is not None,worker=worker_id,server=server_id,
                worker_pid=worker.pid if worker else None,server_pid=server.pid if server else None,cleanup_errors=cleanup_errors,
                unrelated_processes_signalled=0))
        except BaseException as failure:cleanup_errors.append('initial cleanup receipt: '+repr(failure))
        finally:
            final_cleanup=wait_for_owned_exits(worker,server,prior_error=error,cleanup_errors=cleanup_errors,
                publish=lambda state:publish('CLEANUP_INCOMPLETE'))
            error=final_cleanup.pop('error')
            try:
                write_new(out/'owned_group_cleanup_final.json',dict(final_cleanup,worker=worker_id,server=server_id,
                    unrelated_processes_signalled=0,all_owned_processes_exited_before_unlock=True))
                helper.publish(owner,dict(status='RELEASED',tag=config['tag'],pid=None,parent=None,server=None,native=None,
                    last_parent=parent,output=str(out),cleanup_errors=final_cleanup['cleanup_errors']))
            except BaseException as failure:error=(error or '')+'; final cleanup receipt='+repr(failure)
            finally:fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()
        status='COMPLETED_ONE_DINNER_EPISODE'if error is None else'INFRASTRUCTURE_ERROR'
        write_new(out/'summary.json',dict(status=status,error=error,episode=task,robot_controller=kind,training=False,optimizer_steps=0,
            task_complete=task is not None and task['classification']=='TASK_COMPLETE',model_server_load_wall_seconds=health.get('load_wall_seconds'),
            scope='One bounded supervised-head closed-loop pilot with a frozen backbone; not RL or a generalization estimate.'if head else'One bounded zero-shot Dinner example; not RL, a benchmark estimate or human-policy generalization.'))
        helper.publish(out/'controller_state.json',dict(status=status,error=error,pid=os.getpid(),gpu_lock_held=False,
            owned_worker_closed=worker is None or worker.poll()is not None,owned_server_closed=server is None or server.poll()is not None))
    if error:raise RuntimeError(error)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args();config=read(args.config);helper=load_helper();out=validate_config(config,helper)
    out.mkdir(parents=True,exist_ok=False);write_new(out/'controller_config.json',config)
    try:
        runtime=helper.read(config['runtime_verification']);download=helper.read(config['download_verification'])
        require(download.get('status')=='DOWNLOAD_VERIFIED','Use the existing completed download verification; no download is started')
        require(helper.existing_runtime_gate(config,runtime)==config['model_python'],'Reviewed existing .venv launch path changed')
        require(helper.bridge_download(config,download,runtime,out)==config['model_python'],'Pinned checkpoint/runtime bridge changed interpreter')
        run_locked(config,out,helper)
    except BaseException as error:
        if not(out/'summary.json').exists():write_new(out/'summary.json',dict(status='INFRASTRUCTURE_ERROR',error=repr(error),episode=None,training=False,optimizer_steps=0))
        raise


if __name__=='__main__':main()
