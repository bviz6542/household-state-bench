"""Owned frozen-Qwen + learned MLP action endpoint, not token generation.

The owner parent holds the common GPU0 flock for this server's entire lifetime.
This child never acquires a duplicate lock or reads teacher labels/features.
"""
import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok,message):
    if not ok:raise ValueError(message)


def validate_head_config(config,catalog,hidden_dim):
    require(config.get('schema')=='dinner_frozen_mlp_head_v1'and config.get('action_catalog')==catalog
        and config.get('classes')==12 and config.get('hidden_dim')==hidden_dim and config.get('width')in(128,256)
        and config.get('backbone_model')=='Qwen/Qwen3.8-27B'
        and config.get('backbone_revision')=='1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
        and config.get('backbone_trainable_parameters')==0,'Only the matching twelve-action MLP checkpoint is supported')


def decode_request(payload,protocol):
    from PIL import Image
    from household_state_bench.dinner_qwen_policy import MODEL_ID,MODEL_REVISION,action_catalog,own_feedback_prompt,protocol_path
    expected={'schema','policy_kind','model','revision','protocol_version','protocol_sha256','action_catalog','messages'}
    require(set(payload)==expected and payload['schema']=='dinner_frozen_head_action_request_v1'
        and payload['policy_kind']=='frozen_mlp_head'and payload['model']==MODEL_ID and payload['revision']==MODEL_REVISION
        and payload['protocol_version']=='v3'and payload['protocol_sha256']==sha(protocol_path('v3'))
        and payload['action_catalog']==action_catalog(protocol),'Wrong explicit head action request contract')
    messages=payload['messages'];require(len(messages)==1 and set(messages[0])=={'role','content'}and messages[0]['role']=='user','One public user turn required')
    parts=messages[0]['content'];require(len(parts)==4 and[r.get('type')for r in parts]==['image_url']*3+['text'],'Exactly three PNGs and public text required')
    converted=[];images=[]
    for part in parts[:3]:
        require(set(part)=={'type','image_url'}and set(part['image_url'])=={'url'},'Only local PNG image entries allowed')
        header,encoded=part['image_url']['url'].split(',',1);raw=base64.b64decode(encoded,validate=True)
        require(header=='data:image/png;base64'and raw.startswith(b'\x89PNG\r\n\x1a\n')and len(raw)<=16*1024**2,'Bounded original PNG bytes required')
        with Image.open(io.BytesIO(raw))as image:
            require(image.mode=='RGB'and 64<=image.width<=2400 and 64<=image.height<=2400,'RGB native image dimensions required')
            converted.append(dict(type='image',image=image.copy()));images.append(dict(sha256=hashlib.sha256(raw).hexdigest(),size=list(image.size)))
    require(set(parts[3])=={'type','text'}and isinstance(parts[3]['text'],str)and len(parts[3]['text'])<=60000,'Bounded public text required')
    text=parts[3]['text'];header='\n\nYOUR ACTUAL PAST ACTIONS AND ACKNOWLEDGEMENTS\n';prefix=protocol['neutral_prompt']+header
    require(text.startswith(prefix),'Exact native V3 public prompt required')
    history,end=json.JSONDecoder().raw_decode(text,len(prefix));require(isinstance(history,list)and len(history)<=8,'Only original latest-eight own ACKs allowed')
    footer='\n\nChoose exactly one action line from the same complete static list:\n'+'\n'.join(action_catalog(protocol))
    require(text==protocol['neutral_prompt']+own_feedback_prompt(history)+footer,'No extra instructions, state, candidate mask or GT text permitted')
    converted.append(dict(type='text',text=text));return[dict(role='user',content=converted)],images


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in('repo','model-root','head-dir','startup-record'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--port',type=int,required=True);args=parser.parse_args()
    require(os.name=='posix'and os.environ.get('CUDA_VISIBLE_DEVICES')=='0','Physical GPU0 only under the owner parent lock')
    gpu=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    uuid,free=[v.strip()for v in gpu.strip().split(',')]
    require(uuid=='GPU-87736b57-143b-db07-62c0-3ab60b4165d8'and int(free)>=60000,'Pinned Pro6000 GPU0/free60GiB required')
    require(not Path(args.startup_record).exists(),'Preserve old startup records')
    repo=Path(args.repo).resolve();sys.path.insert(0,str(repo/'src'));sys.path.insert(0,str(repo/'scripts'))
    from household_state_bench.dinner_qwen_policy import MODEL_ID,MODEL_REVISION,load_inference_protocol,action_catalog,protocol_path
    import dinner_frozen_head as feature_api
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText,AutoProcessor
    require(torch.__version__=='2.7.1+cu128'and transformers.__version__=='5.5.4','Existing reviewed Torch/Transformers runtime required')
    require(torch.cuda.is_available()and torch.cuda.device_count()==1,'Exactly one visible GPU required')
    torch.cuda.set_device(0);torch.set_num_threads(4)
    root=Path(args.model_root).resolve();head_dir=Path(args.head_dir).resolve();source=json.loads((root/'download_provenance.json').read_text())
    require((source.get('repo_id'),source.get('revision'))==(MODEL_ID,MODEL_REVISION)and sha(root/'config.json')==source.get('config_sha256'),'Pinned existing backbone/config required')
    protocol=load_inference_protocol('v3');catalog=action_catalog(protocol);head_config=json.loads((head_dir/'head_config.json').read_text())
    cfg=json.loads((root/'config.json').read_text());dim=cfg['text_config']['hidden_size'];validate_head_config(head_config,catalog,dim)
    processor=AutoProcessor.from_pretrained(root,local_files_only=True,min_pixels=65536,max_pixels=1048576);started=time.monotonic()
    model=AutoModelForImageTextToText.from_pretrained(root,local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval();model.requires_grad_(False)
    require({str(p.device)for p in model.parameters()}=={'cuda:0'}and model.config.model_type=='qwen3_5','No offload/other GPU/architecture allowed')
    feature_api.feature_forward_options(model.forward)
    head=torch.nn.Sequential(torch.nn.Linear(dim,head_config['width']),torch.nn.GELU(),torch.nn.Linear(head_config['width'],12))
    head.load_state_dict(torch.load(head_dir/'head_state.pt',map_location='cpu',weights_only=True),strict=True)
    require(sum(p.numel()for p in head.parameters())==head_config['head_parameters'],'Head architecture/parameter count differs')
    head=head.to('cuda:0').eval();head.requires_grad_(False)
    record=dict(status='FROZEN_HEAD_READY',policy_kind='frozen_mlp_head',pid=os.getpid(),host='127.0.0.1',port=args.port,
        physical_gpu=0,gpu_uuid=uuid,model=MODEL_ID,revision=MODEL_REVISION,model_root=str(root),model_class=type(model).__name__,
        head_dir=str(head_dir),head_checkpoint_sha256=sha(head_dir/'head_state.pt'),head_config_sha256=sha(head_dir/'head_config.json'),
        head_structure=dict(hidden_dim=dim,width=head_config['width'],classes=12),head_parameters=head_config['head_parameters'],
        backbone_trainable_parameters=0,head_trainable_parameters=0,training=False,optimizer_steps=0,generated_tokens=0,
        generation_mode='NONE_CLASSIFIER_ARGMAX',protocol_version='v3',protocol_sha256=sha(protocol_path('v3')),
        training_feature_manifest_sha256=head_config['feature_manifest_sha256'],
        torch_version=torch.__version__,transformers_version=transformers.__version__,min_pixels=65536,max_image_pixels=1048576,
        config_sha256=sha(root/'config.json'),source_sha256=sha(__file__),feature_source_sha256=sha(repo/'scripts/dinner_frozen_head.py'),
        action_catalog=catalog,load_wall_seconds=time.monotonic()-started)
    with Path(args.startup_record).open('x',encoding='utf8')as stream:json.dump(record,stream,indent=2);stream.write('\n')
    lock=threading.Lock();counts=dict(requests=0,errors=0,backbone_forward_calls=0,head_forward_calls=0,head_predictions=0,generated_tokens=0)
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,value):
            raw=json.dumps(value,ensure_ascii=False,allow_nan=False).encode('utf8');self.send_response(status)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def do_GET(self):
            if self.path=='/health':return self.reply(200,dict(record,counts=dict(counts)))
            self.reply(404,dict(error='Unknown head-policy route'))
        def do_POST(self):
            if self.path!='/v1/action':return self.reply(404,dict(error='This is an action-head endpoint, not chat completions'))
            try:
                size=int(self.headers.get('Content-Length',0));require(0<size<=48*1024**2,'Bounded head request required')
                messages,images=decode_request(json.loads(self.rfile.read(size)),protocol)
                with lock:
                    started=time.monotonic();inputs=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                        return_dict=True,return_tensors='pt',enable_thinking=False)
                    ids=inputs['input_ids'][0].tolist();require(len(ids)<=16000,'No input truncation allowed')
                    vector,feature=feature_api.last_prompt_feature(model,inputs.to('cuda:0'));counts['backbone_forward_calls']+=1
                    with torch.no_grad():logits=head(torch.from_numpy(vector).to('cuda:0').unsqueeze(0))[0].float();probabilities=logits.softmax(-1);index=int(logits.argmax().item())
                    counts['head_forward_calls']+=1;counts['head_predictions']+=1
                    require(torch.isfinite(logits).all().item(),'Nonfinite learned-head logits cannot select an action')
                    counts['requests']+=1
                    result=dict(schema='dinner_frozen_head_action_response_v1',status='ACTION_SELECTED',policy_kind='frozen_mlp_head',
                        model=MODEL_ID,revision=MODEL_REVISION,action=catalog[index],action_index=index,action_catalog=catalog,
                        protocol_version='v3',protocol_sha256=record['protocol_sha256'],
                        logits=logits.cpu().tolist(),probabilities=probabilities.cpu().tolist(),backbone_forward_calls=1,
                        head_forward_calls=1,head_predictions=1,generation_mode='NONE_CLASSIFIER_ARGMAX',
                        generated_tokens=0,optimizer_steps=0,image_groups=3,prompt_token_ids=ids,
                        head_checkpoint_sha256=record['head_checkpoint_sha256'],head_config_sha256=record['head_config_sha256'],
                        processor_metadata=dict(images=images,image_grid_thw=feature['image_grid_thw'],wall_seconds=time.monotonic()-started))
                self.reply(200,result)
            except Exception as failure:counts['errors']+=1;self.reply(500,dict(error=repr(failure),policy_kind='frozen_mlp_head',output_repaired=False))
        def log_message(self,*args):pass
    print('FROZEN_DINNER_ACTION_HEAD_READY',json.dumps(record),flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__':main()
