"""CPU supervisor: wait for shared GPU0, collect matched recovery data, evaluate."""
from collections import Counter
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import zipfile

ROOT=Path('/home/users/junwoojung/household-state-bench')
RECORDS=ROOT/'outputs/operator_records'
OUT=ROOT/'outputs/dinner_recovery_sft_v1'
NATIVE='/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python'
MODEL_PY='/home/users/junwoojung/hri-proactive-poc-20261126/.venv/bin/python'
MODEL=ROOT/'models/Qwen3.8-27B/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
SOURCE_COMMIT='7a70d37'
OUT.mkdir(parents=True,exist_ok=False)
shutil.copyfile(__file__,OUT/'supervisor.original.py')

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,message):
    if not ok:raise RuntimeError(message)
def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')
def state(stage,**kwargs):save('controller_state.json',dict(stage=stage,pid=os.getpid(),updated_at=time.time(),**kwargs))

env=os.environ.copy()
for key in('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','LD_LIBRARY_PATH'):env.pop(key,None)
env.update(CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1')

def run(stage,argv):
    state(stage,argv=argv)
    with (OUT/(stage+'.log')).open('x')as log:
        child=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        save(stage+'_process.json',dict(pid=child.pid,argv=argv))
        rc=child.wait()
    require(rc==0,stage+' exited '+str(rc))

def deploy_when_free():
    lock=(RECORDS/'pro6000_gpu0.lock').open('a+')
    try:
        deadline=time.monotonic()+1800
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:
                owner=read(RECORDS/'gpu0_current_owner.json')
                state('WAITING_FOR_OTHER_GPU0_GROUP',waiting_on={k:owner.get(k)for k in('tag','status','pid')},gpu_lock_held=False)
                require(time.monotonic()<deadline,'Bounded GPU0 waiting interval exhausted before deployment')
                time.sleep(5)
        names={'scripts/run_dinner_reference.py','src/household_state_bench/dinner_native_teacher.py',
            'src/household_state_bench/native_dinner_reference.py','configs/dinner_recovery_sft_v1.plan.json'}
        archive=RECORDS/'dinner_recovery_runtime_v1.zip'
        with zipfile.ZipFile(archive)as z:
            require(set(z.namelist())==names,'Unexpected staged runtime member')
            data={n:z.read(n)for n in names}
        for n in names:
            path=ROOT/n;backup=OUT/'source_before'/n
            if path.exists():backup.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,backup)
        for n,raw in data.items():
            path=ROOT/n;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
            frozen=OUT/'deployed_source'/n;frozen.parent.mkdir(parents=True,exist_ok=True);frozen.write_bytes(raw)
        save('deployment.json',dict(source_commit=SOURCE_COMMIT,archive_sha256=sha(archive),source_sha256={n:sha(ROOT/n)for n in names},
            physical_gpu=0,gpu_work_started=False,lease_scope='Source deployment only; each following child holds its own full GPU lease'))
    finally:
        lock.close()

try:
    for seed in(104660001,104660002,104670001,104670002):
        require(not list(RECORDS.rglob(str(seed)+'.json')),'Candidate seed was already consumed: '+str(seed))
    deploy_when_free()
    baseline=read(ROOT/'outputs/dinner_teacher_and_head_v1/dataset.json')
    expected={e['private_policy']:Counter(s['target_action']for s in e['samples'])for e in baseline['episodes']if e['split']=='train'}
    episodes=[];negative_contexts=0
    for index in(1,2):
        policy='private_dinner_priority_%02d'%index;out=OUT/('teacher%02d'%index)
        run('collect%02d'%index,[NATIVE,str(ROOT/'scripts/run_dinner_reference.py'),'--repo',str(ROOT),
            '--runtime',str(ROOT/'outputs/pro6000_9502_initial_placement_v1/runtime_paths.json'),
            '--assets',str(ROOT/'external/dinner_assets_v1'),'--out',str(out),'--seed',str(104660000+index),
            '--private-policy',policy,'--robot-controller','scripted_teacher','--protocol-version','v3',
            '--max-decisions','64','--seconds','500','--stove-closeup-qa',
            '--teacher-perturbation','duplicate_first_supply_once'])
        data=read(out/'teacher_dataset.json');episode=data['episodes'][0]
        require(data['status']=='COMPLETE'and data['training_eligible']is True,'Recovery teacher must complete the native task and contract')
        require(len(episode['samples'])==8 and Counter(s['target_action']for s in episode['samples'])==expected[policy],
            'Replacement must preserve eight positive examples and per-policy action counts')
        require(len(episode['excluded_samples'])==1 and episode['excluded_samples'][0]['native_outcome']=='REJECTED_PRECONDITION',
            'Exactly one failed native choice must be preserved/excluded')
        for sample in episode['samples']:
            prefix=read(ROOT/sample['sample_dir']/'own_ack_prefix.json')
            negative_contexts+=any(a['outcome']=='REJECTED_PRECONDITION'for a in prefix[-8:])
        episodes.append(episode)
    require(negative_contexts==14,'Expected rejection context in seven of eight positive examples per policy')
    save('dataset.json',dict(schema='dinner_frozen_head_dataset_v1',protocol_version='v3',teacher_only=True,model_calls=0,
        status='COMPLETE',native_reference_success=True,episodes=episodes,replacement_not_addition=True,
        positive_samples=16,negative_ack_context_samples=negative_contexts,reference_policy03_excluded=True))
    run('extract',[MODEL_PY,str(ROOT/'scripts/dinner_frozen_head.py'),'extract','--dataset',str(OUT/'dataset.json'),
        '--model-root',str(MODEL),'--out',str(OUT/'features')])
    run('train',[MODEL_PY,str(ROOT/'scripts/dinner_frozen_head.py'),'train','--features',str(OUT/'features/feature_manifest.json'),
        '--out',str(OUT/'head'),'--width','256','--epochs','100','--batch-size','32','--lr','.001','--seed','17','--device','cpu'])
    metrics=read(OUT/'head/training_metrics.json')
    require(metrics['optimizer_steps']==100 and metrics['train_samples']==16 and metrics['heldout_reference_samples']==0,
        'Training sample count, optimizer budget or heldout boundary changed')
    spec=importlib.util.spec_from_file_location('recovery_head_controller',ROOT/'scripts/run_dinner_qwen_pilot.py')
    controller=importlib.util.module_from_spec(spec);spec.loader.exec_module(controller)
    base=read(ROOT/'outputs/dinner_frozen_head_human01_pilot_v1/controller_config.json');results=[]
    for policy,seed in[('01',104670001),('03',104670002)]:
        tag='dinner_recovery_head_human'+policy+'_pilot_v1';head=OUT/'head'
        config=dict(base,tag=tag,output=str(ROOT/'outputs'/tag),seed=seed,private_policy='private_dinner_priority_'+policy,
            robot_controller='frozen_mlp_head',head_dir=str(head),head_checkpoint_sha256=sha(head/'head_state.pt'),
            head_config_sha256=sha(head/'head_config.json'),source_commit=SOURCE_COMMIT)
        names=controller.required_sources(ROOT)|{'scripts/serve_dinner_frozen_head.py','scripts/dinner_frozen_head.py','configs/dinner_recovery_sft_v1.plan.json'}
        config['source_pins']={n:sha(ROOT/n)for n in sorted(names)}
        path=RECORDS/(tag+'_config.json')
        with path.open('x')as f:json.dump(config,f,indent=2);f.write('\n')
        run('evaluate'+policy,['/usr/bin/python3',str(ROOT/'scripts/run_dinner_qwen_pilot.py'),'--config',str(path)])
        result=read(ROOT/'outputs'/tag/'summary.json');require(result['error']is None,'Native head episode had an infrastructure error')
        results.append(result)
    save('summary.json',dict(status='COMPLETED_RECOVERY_TRAINING_AND_TWO_NATIVE_PILOTS',training_metrics=metrics,
        evaluations=results,backbone_optimizer_steps=0,rl_updates=0,scope='One replacement-data intervention; two authored cases, not a generalization estimate.'))
    state('COMPLETED_RECOVERY_TRAINING_AND_TWO_NATIVE_PILOTS')
except BaseException as error:
    state('STOPPED_WITH_ERROR',error=repr(error),raw_outputs_preserved=True)
    raise
