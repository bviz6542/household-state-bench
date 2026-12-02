"""Frozen Qwen prompt features + a supervised twelve-action MLP, not RL.

CPU-safe import/inspect. Torch and Transformers are imported only by explicit
extract/train commands. Real extraction never substitutes synthetic features.
Teacher labels/private policies remain dataset metadata and loss targets only.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path,PurePosixPath
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
MODEL_ID='Qwen/Qwen3.8-27B'
REVISION='1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
ACTIONS=tuple(['SUPPLY_INGREDIENT '+v for v in('tomato_a','tomato_b','potato')]+
    ['PLACE_SETTING '+v for v in('plate_1','plate_2','spoon_1','spoon_2','napkin_1','napkin_2','bread_side')]+['SERVE_POT','WAIT'])
SPLITS={'private_dinner_priority_01':'train','private_dinner_priority_02':'train','private_dinner_priority_03':'heldout'}
FEATURE_ORIGIN='ACTUAL_FROZEN_QWEN_LAST_PROMPT_HIDDEN_STATE'
TEACHER_RECEIPTS={'execution_freeze.json','result.json','teacher_decisions.json','robot_feedback.json','owned_cleanup.json'}


def require(ok,message):
    if not ok:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path,value):
    with Path(path).open('x',encoding='utf-8')as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def exact_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def dataset_rows(dataset):
    """Validate explicit manifest rows; never enumerate a filesystem dataset."""
    require(dataset.get('schema')=='dinner_frozen_head_dataset_v1'and dataset.get('protocol_version')=='v3','Explicit native V3 teacher dataset required')
    require(dataset.get('teacher_only')is True and dataset.get('model_calls')==0,'Actual scripted teacher labels only; not neural-policy pseudo-labels')
    require(dataset.get('status')=='COMPLETE'and dataset.get('native_reference_success')is True,
        'Successful complete native teacher controls required before feature extraction/training')
    episodes=dataset.get('episodes');require(isinstance(episodes,list)and episodes,'Teacher episodes required')
    episode_ids=set();sample_ids=set();paths=set();rows=[]
    for episode in episodes:
        eid=episode.get('episode_id');policy=episode.get('private_policy');split=episode.get('split')
        require(isinstance(eid,str)and eid and eid not in episode_ids,'Unique episode IDs required');episode_ids.add(eid)
        require(policy in SPLITS and split==SPLITS[policy],'Policies01/02 are train; policy03 is heldout/reference only')
        require(episode.get('status')=='COMPLETE'and episode.get('native_reference_success')is True,
            'Failed, incomplete or unvalidated teacher episodes are not eligible')
        require(episode.get('usage')==('TRAINING'if split=='train'else'REFERENCE_ONLY_NOT_TRAINING')
            and episode.get('model_calls')==0,'Explicit teacher episode usage/model-call boundary required')
        samples=episode.get('samples');require(isinstance(samples,list)and samples,'Explicit teacher samples required')
        for sample in samples:
            sid=sample.get('sample_id');path=sample.get('sample_dir');target=sample.get('target_action')
            require(isinstance(sid,str)and sid and sid not in sample_ids,'Unique sample IDs required')
            require(isinstance(path,str)and path and path not in paths,'No repeated source sample across splits')
            require('\\'not in path and not PurePosixPath(path).is_absolute()and '..'not in PurePosixPath(path).parts
                and path==PurePosixPath(path).as_posix()and path.startswith('outputs/'),'Canonical repo-relative teacher packet path required')
            require(target in ACTIONS,'Teacher target must be one exact public action')
            require(sample.get('native_outcome')==('WAIT_COMPLETED'if target=='WAIT'else'SUCCESS'),
                'Only completed successful native teacher actions are eligible labels')
            require(all(type(sample.get(k))is int and sample[k]>=0 for k in('teacher_decision_index','ack_index')),
                'Completed teacher decision/ACK links required')
            for key in('metadata_sha256','own_ack_prefix_sha256'):
                value=sample.get(key);require(isinstance(value,str)and len(value)==64 and all(c in'0123456789abcdef'for c in value),'Teacher source hashes required')
            sample_ids.add(sid);paths.add(path)
            rows.append(dict(sample,episode_id=eid,private_policy=policy,split=split,target_index=ACTIONS.index(target)))
    return rows


def validate_feature(array,hidden_dim):
    import numpy as np
    value=np.asarray(array)
    require(type(hidden_dim)is int and hidden_dim>0 and value.shape==(hidden_dim,), 'One actual hidden-size vector required')
    require(value.dtype==np.float32 and np.isfinite(value).all()and np.linalg.norm(value)>0,'Finite nonzero FP32 prompt features required')
    return value


def attested_dataset_rows(dataset,repo):
    """Small existing-receipt/ACK gate, not an independent native audit."""
    repo=Path(repo).resolve();rows=dataset_rows(dataset);seen=set()
    for episode in dataset['episodes']:
        source=(repo/episode['source_dir']).resolve()
        require(source.is_relative_to(repo/'outputs')and source.is_dir(),'Actual teacher episode under outputs required')
        files=episode.get('source_files',{});require(set(files)==TEACHER_RECEIPTS,'Five existing teacher episode receipts required')
        require(all(sha(source/name)==expected for name,expected in files.items()),'Teacher episode receipt changed')
        freeze=read(source/'execution_freeze.json');result=read(source/'result.json');cleanup=read(source/'owned_cleanup.json')
        require(freeze.get('private_policy')==result.get('private_policy')==episode['private_policy'],
            'Native private-policy receipt differs from dataset split')
        require(str(result.get('status','')).upper()=='COMPLETE'and result.get('success')is True
            and result.get('model_calls')==0 and cleanup.get('owned_environment_closed')is True,'Successful closed native teacher control required')
        decisions=read(source/'teacher_decisions.json');feedback=read(source/'robot_feedback.json')
        for row in(r for r in rows if r['episode_id']==episode['episode_id']):
            index=row['teacher_decision_index'];ack_index=row['ack_index']
            require(index<len(decisions)and ack_index<len(feedback),'Actual teacher decision/ACK link missing')
            decision=decisions[index];ack=feedback[ack_index];packet=(repo/row['sample_dir']).resolve()
            require(packet.is_relative_to(source)and packet==(source/decision['sample']).resolve()and packet not in seen,
                'Teacher packet aliases another sample or differs from its actual episode decision')
            seen.add(packet)
            require(decision.get('index')==index and decision.get('target_action')==ack.get('action')==row['target_action']
                and decision.get('native_outcome')==ack.get('outcome')==row['native_outcome']and decision.get('ack_index')==ack_index
                and ack.get('success')is True and type(ack.get('tick_start'))is int and type(ack.get('tick_end'))is int
                and 0<=ack['tick_start']<=ack['tick_end'],'Target label is not the actual completed teacher action/ACK')
            meta=read(packet/'metadata.json')
            require(sha(packet/'metadata.json')==row['metadata_sha256']and sha(packet/'own_ack_prefix.json')==row['own_ack_prefix_sha256']
                and meta.get('tick')==decision.get('tick')==ack['tick_start']
                and meta.get('native_time_seconds')==decision.get('native_time_seconds'), 'Teacher label/input pre-action boundary differs')
    return rows


def feature_forward_options(forward):
    require('logits_to_keep'in inspect.signature(forward).parameters,
        'Review this actual HF forward signature before extraction: explicit logits_to_keep support required')
    return dict(output_hidden_states=True,use_cache=False,return_dict=True,logits_to_keep=1)


def public_request(sample):
    """No current teacher target, policy, evaluator or future argument exists."""
    sys.path.insert(0,str(ROOT/'src'))
    from household_state_bench.dinner_qwen_policy import build_request,load_inference_protocol
    prefix=read(Path(sample)/'own_ack_prefix.json')
    return build_request(sample,prefix,load_inference_protocol('v3'))


def last_prompt_feature(model,inputs):
    import torch
    require(not model.training and all(not p.requires_grad for p in model.parameters()),'Entire backbone must be eval/frozen')
    require(inputs['input_ids'].shape[0]==1 and len(inputs['image_grid_thw'])==3,'One actual three-image prompt per forward')
    ids=inputs['input_ids'][0].tolist()
    require(sum(t==248056 and(i==0 or ids[i-1]!=248056)for i,t in enumerate(ids))==3,'Actual processor must encode three image groups')
    options=feature_forward_options(model.forward)
    with torch.no_grad():
        outputs=model(**inputs,**options)
        require(outputs.hidden_states is not None and len(outputs.hidden_states)>0,'Actual final prompt hidden states were not returned')
        hidden=outputs.hidden_states[-1];indices=torch.nonzero(inputs['attention_mask'][0],as_tuple=False).flatten()
        require(len(indices)>0 and hidden.shape[:2]==inputs['input_ids'].shape,'Prompt hidden-state/token alignment mismatch')
        index=int(indices[-1].item());vector=hidden[0,index].detach().cpu().float().numpy().copy()
    text_config=getattr(model.config,'text_config',model.config);dim=getattr(text_config,'hidden_size',None)
    validate_feature(vector,dim)
    return vector,dict(hidden_dim=dim,prompt_tokens=len(ids),selected_token_index=index,selected_token_id=ids[index],
        image_grid_thw=inputs['image_grid_thw'].tolist(),forward_options=options,gradient_enabled=False,
        feature_origin=FEATURE_ORIGIN,pooling='LAST_NONPAD_PROMPT_TOKEN_AFTER_GENERATION_PREFIX')


@contextmanager
def gpu0_group(repo,out):
    """Small standalone stage lock; no server/native worker/process adoption."""
    require(os.name=='posix'and os.environ.get('CUDA_VISIBLE_DEVICES')=='0','Physical GPU0 only')
    import fcntl
    helper=exact_module('frozen_head_existing_gpu_helpers',Path(repo)/'scripts/run_family_qwen_pilot.py')
    require(Path(repo).resolve()==helper.BASE,'Authorized existing Pro6000 checkout required')
    records=helper.BASE/'outputs/operator_records';records.mkdir(parents=True,exist_ok=True)
    lock=(records/'pro6000_gpu0.lock').open('a+');owner=records/'gpu0_current_owner.json';owned=False
    try:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=helper.read(owner);pids=[previous.get(k)for k in('pid','parent_pid','server_pid','native_pid')]
        pids += [(previous.get(k)or{}).get('pid')if isinstance(previous.get(k),dict)else previous.get(k)for k in('parent','server','native')]
        require(not any(p and p!=os.getpid()and helper.process(p)is not None for p in pids),'Previous informational GPU0 owner remains live')
        gpu=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
        uuid,free=[v.strip()for v in gpu.strip().split(',')];require(uuid==helper.UUID and int(free)>=60000,'Pinned GPU0/free60GiB gate failed')
        helper.publish(owner,dict(status='FROZEN_DINNER_FEATURE_OR_HEAD_STAGE',pid=os.getpid(),parent=helper.process(os.getpid()),
            gpu_lock_held=True,physical_gpu=0,gpu_uuid=uuid,output=str(out)));owned=True
        yield
    finally:
        if owned:helper.publish(owner,dict(status='RELEASED',pid=None,parent=None,server=None,native=None,output=str(out)))
        lock.close()  # Kernel flock release only after this synchronous stage ends.


def extract_features(dataset_path,model_root,out,repo=ROOT):
    import numpy as np
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='0','Extraction is physical GPU0 only; CLI owns its shared group lock')
    dataset_path=Path(dataset_path).resolve();rows=attested_dataset_rows(read(dataset_path),repo);model_root=Path(model_root).resolve();out=Path(out)
    provenance=read(model_root/'download_provenance.json')
    require((provenance.get('repo_id'),provenance.get('revision'))==(MODEL_ID,REVISION),'Existing pinned checkpoint only')
    require(sha(model_root/'config.json')==provenance.get('config_sha256'),'Pinned model configuration changed')
    require(not out.exists(),'Fresh feature-cache output required');out.mkdir(parents=True)
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText,AutoProcessor
    require(torch.__version__=='2.7.1+cu128'and transformers.__version__=='5.5.4','Use the existing reviewed model runtime')
    require(torch.cuda.is_available()and torch.cuda.device_count()==1,'Exactly one visible CUDA device required')
    torch.cuda.set_device(0);torch.set_num_threads(4)
    processor=AutoProcessor.from_pretrained(model_root,local_files_only=True,min_pixels=65536,max_pixels=1048576)
    server=exact_module('frozen_head_png_decode',Path(repo)/'scripts/serve_family_qwen.py')
    model=None;records=[]
    try:
        model=AutoModelForImageTextToText.from_pretrained(model_root,local_files_only=True,dtype=torch.bfloat16,
            device_map={'':0},attn_implementation='sdpa').eval();model.requires_grad_(False)
        require(getattr(model.config,'model_type',None)=='qwen3_5','Unexpected pinned model architecture')
        require({str(p.device)for p in model.parameters()}=={'cuda:0'},'Backbone offload/other GPUs forbidden')
        feature_forward_options(model.forward)
        for index,row in enumerate(rows):
            sample=Path(row['sample_dir']);sample=(sample if sample.is_absolute()else Path(repo)/sample).resolve()
            require(sample.is_relative_to(Path(repo).resolve()/'outputs'),'Teacher packet must remain under outputs')
            require(sha(sample/'metadata.json')==row['metadata_sha256']and sha(sample/'own_ack_prefix.json')==row['own_ack_prefix_sha256'],'Teacher source changed')
            payload,binding=public_request(sample);messages,images=server.decode_messages(payload,'qwen3.8-27b')
            encoded=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                return_dict=True,return_tensors='pt',enable_thinking=False)
            require(encoded['input_ids'].shape[1]<=16000,'No prompt truncation/summarization allowed')
            vector,feature_meta=last_prompt_feature(model,encoded.to('cuda:0'))
            name='feature_%06d.npy'%index;np.save(out/name,vector,allow_pickle=False)
            record=dict(sample_id=row['sample_id'],episode_id=row['episode_id'],private_policy=row['private_policy'],split=row['split'],
                target_action=row['target_action'],target_index=row['target_index'],feature_file=name,feature_sha256=sha(out/name),
                metadata_sha256=row['metadata_sha256'],own_ack_prefix_sha256=row['own_ack_prefix_sha256'],
                public_input=binding,images=images,**feature_meta)
            records.append(record);write_new(out/('feature_%06d.json'%index),record)
        dims={r['hidden_dim']for r in records};require(len(dims)==1,'Backbone hidden dimension changed')
        manifest=dict(schema='dinner_frozen_head_feature_cache_v1',status='COMPLETE',feature_origin=FEATURE_ORIGIN,
            model=MODEL_ID,revision=REVISION,model_config_sha256=sha(model_root/'config.json'),dataset_path=str(dataset_path),
            dataset_sha256=sha(dataset_path),repo=str(Path(repo).resolve()),teacher_sources_verified=True,
            hidden_dim=next(iter(dims)),action_catalog=list(ACTIONS),samples=records,
            actual_forward_calls=len(records),backbone_training=False,trainable_backbone_parameters=0,optimizer_steps=0,
            labels_passed_to_backbone=False,private_policy_passed_to_backbone=False,torch_version=torch.__version__,
            transformers_version=transformers.__version__,model_class=type(model).__name__,processor_class=type(processor).__name__,
            dtype='bfloat16',attention_implementation='sdpa',min_pixels=65536,max_pixels=1048576)
        write_new(out/'feature_manifest.json',manifest);return manifest
    except BaseException as failure:
        write_new(out/'extraction_failure.json',dict(error=repr(failure),completed_actual_forwards=len(records),synthetic_fallback=False));raise
    finally:
        if model is not None:del model
        torch.cuda.empty_cache()


def load_feature_cache(manifest_path):
    import numpy as np
    path=Path(manifest_path).resolve();cache=read(path)
    require(cache.get('schema')=='dinner_frozen_head_feature_cache_v1'and cache.get('status')=='COMPLETE'
        and cache.get('feature_origin')==FEATURE_ORIGIN and cache.get('model')==MODEL_ID and cache.get('revision')==REVISION
        and cache.get('action_catalog')==list(ACTIONS)and cache.get('trainable_backbone_parameters')==0
        and cache.get('labels_passed_to_backbone')is False and cache.get('private_policy_passed_to_backbone')is False,
        'Complete actual frozen-backbone features required; no synthetic real-training fallback')
    rows=cache.get('samples',[]);require(rows and cache.get('actual_forward_calls')==len(rows),'Actual forward count mismatch')
    require(cache.get('backbone_training')is False and cache.get('optimizer_steps')==0,'Feature extraction cannot update the backbone')
    dataset_path=Path(cache['dataset_path']);require(sha(dataset_path)==cache['dataset_sha256'],'Original split/label manifest changed')
    require(cache.get('teacher_sources_verified')is True,'Actual teacher receipt validation required')
    originals={r['sample_id']:r for r in attested_dataset_rows(read(dataset_path),cache['repo'])}
    require(len(rows)==len(originals)and{r['sample_id']for r in rows}==set(originals),'Cache sample set differs from explicit dataset')
    values=[];ids=set()
    for row in rows:
        original=originals[row['sample_id']]
        require(all(row.get(k)==original[k]for k in('episode_id','private_policy','split','target_action','target_index','metadata_sha256','own_ack_prefix_sha256')),
            'Cache labels/splits differ from the original teacher manifest')
        require(row.get('private_policy')in SPLITS and row.get('split')==SPLITS[row['private_policy']],'Heldout policy03 cannot enter training')
        require(row.get('sample_id')not in ids,'Repeated feature sample');ids.add(row['sample_id'])
        require(row.get('target_action')in ACTIONS and row.get('target_index')==ACTIONS.index(row['target_action']),'Feature target/action ordering mismatch')
        feature=(path.parent/row['feature_file']).resolve();require(feature.is_relative_to(path.parent)and sha(feature)==row['feature_sha256'],'Cached feature path/hash changed')
        values.append(validate_feature(np.load(feature,allow_pickle=False),cache['hidden_dim']))
    return cache,np.stack(values),np.asarray([r['target_index']for r in rows],dtype=np.int64)


def train_head(cache_path,out,*,width=256,epochs=100,batch_size=32,lr=.001,seed=17,device='cpu'):
    require(width in(128,256)and type(epochs)is int and 1<=epochs<=1000 and type(batch_size)is int and batch_size>0
        and 0<lr<=.1 and device in('cpu','cuda:0'),'Bounded MLP-only training settings required')
    require(device=='cpu'or os.environ.get('CUDA_VISIBLE_DEVICES')=='0','Head CUDA training is physical GPU0 only')
    cache,features,targets=load_feature_cache(cache_path)
    train=[i for i,r in enumerate(cache['samples'])if r['split']=='train'];heldout=[i for i,r in enumerate(cache['samples'])if r['split']=='heldout']
    require({cache['samples'][i]['private_policy']for i in train}==set(SPLITS)-{'private_dinner_priority_03'},'Train explicitly on policies01/02 only')
    require(not set(train)&set(heldout),'Train/heldout overlap')
    out=Path(out);require(not out.exists(),'Fresh trained-head output required');out.mkdir(parents=True)
    import torch
    from torch import nn
    torch.manual_seed(seed);torch.set_num_threads(4)
    x=torch.from_numpy(features).to(device);y=torch.from_numpy(targets).to(device)
    head=nn.Sequential(nn.Linear(cache['hidden_dim'],width),nn.GELU(),nn.Linear(width,12)).to(device)
    optimizer=torch.optim.AdamW(head.parameters(),lr=lr);history=[];updates=0
    for epoch in range(epochs):
        head.train();order=torch.tensor(train,device=device)[torch.randperm(len(train),device=device)];loss_sum=correct=count=0
        for batch in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True);logits=head(x[batch]);loss=nn.functional.cross_entropy(logits,y[batch]);loss.backward();optimizer.step();updates+=1
            n=len(batch);loss_sum+=float(loss.detach())*n;correct+=int((logits.argmax(-1)==y[batch]).sum());count+=n
        history.append(dict(epoch=epoch+1,train_loss=loss_sum/count,train_accuracy=correct/count))
    head.eval()
    with torch.no_grad():
        pred=head(x).argmax(-1);train_accuracy=float((pred[train]==y[train]).float().mean())
        heldout_accuracy=float((pred[heldout]==y[heldout]).float().mean())if heldout else None
    torch.save(head.cpu().state_dict(),out/'head_state.pt')
    config=dict(schema='dinner_frozen_mlp_head_v1',hidden_dim=cache['hidden_dim'],width=width,classes=12,
        action_catalog=list(ACTIONS),head_parameters=sum(p.numel()for p in head.parameters()),backbone_model=MODEL_ID,
        backbone_revision=REVISION,feature_manifest_sha256=sha(cache_path),backbone_trainable_parameters=0)
    write_new(out/'head_config.json',config)
    metrics=dict(schema='dinner_frozen_head_sft_metrics_v1',method='SUPERVISED_HEAD_ONLY_NOT_RL',optimizer_steps=updates,
        backbone_optimizer_steps=0,train_samples=len(train),heldout_reference_samples=len(heldout),seed=seed,epochs=epochs,
        batch_size=batch_size,learning_rate=lr,train_accuracy=train_accuracy,heldout_teacher_label_accuracy=heldout_accuracy,
        history=history,train_sample_ids=[cache['samples'][i]['sample_id']for i in train],
        heldout_sample_ids=[cache['samples'][i]['sample_id']for i in heldout],task_success_evaluated=False,
        scope='Teacher-label fit only; no closed-loop task success, RL, or heldout-human generalization claim.')
    write_new(out/'training_metrics.json',metrics);return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    show=sub.add_parser('inspect');show.add_argument('--dataset',type=Path,required=True)
    extract=sub.add_parser('extract');extract.add_argument('--dataset',type=Path,required=True);extract.add_argument('--model-root',type=Path,required=True);extract.add_argument('--out',type=Path,required=True)
    train=sub.add_parser('train');train.add_argument('--features',type=Path,required=True);train.add_argument('--out',type=Path,required=True)
    train.add_argument('--width',type=int,choices=(128,256),default=256);train.add_argument('--epochs',type=int,default=100)
    train.add_argument('--batch-size',type=int,default=32);train.add_argument('--lr',type=float,default=.001);train.add_argument('--seed',type=int,default=17);train.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    args=parser.parse_args()
    if args.command=='inspect':
        rows=dataset_rows(read(args.dataset));print(json.dumps(dict(samples=len(rows),train=sum(r['split']=='train'for r in rows),heldout=sum(r['split']=='heldout'for r in rows),model_loaded=False)));return
    if args.command=='extract':
        with gpu0_group(ROOT,args.out):result=extract_features(args.dataset,args.model_root,args.out)
    elif args.device=='cuda:0':
        with gpu0_group(ROOT,args.out):result=train_head(args.features,args.out,width=args.width,epochs=args.epochs,batch_size=args.batch_size,lr=args.lr,seed=args.seed,device=args.device)
    else:
        os.environ['CUDA_VISIBLE_DEVICES']='';result=train_head(args.features,args.out,width=args.width,epochs=args.epochs,batch_size=args.batch_size,lr=args.lr,seed=args.seed,device='cpu')
    print(json.dumps({k:v for k,v in result.items()if k not in('samples','history','train_sample_ids','heldout_sample_ids')},ensure_ascii=False))


if __name__=='__main__':main()
