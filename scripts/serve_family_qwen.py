"""Frozen Qwen27B server: default Pro6000 GPU0; explicit Exercise GPU2 opt-in.

Explicit launcher only: no imports of Torch/Transformers until main. No model
download, adapter, optimizer, unselected GPU, CPU offload, mask or output repair.
Wire format follows the preserved household Qwen OpenAI-compatible client.
"""
import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


def decode_messages(payload, served_model):
    """Convert only three supplied local PNGs and public text to processor input."""
    from PIL import Image
    expected={'model','messages','temperature','top_p','repetition_penalty','max_tokens',
              'return_token_ids','chat_template_kwargs'}
    if set(payload)!=expected or payload['model']!=served_model:
        raise ValueError('Unexpected request schema or served model')
    if (payload['temperature']!=0 or payload['top_p']!=1 or payload['repetition_penalty']!=1
            or payload['return_token_ids'] is not True
            or payload['chat_template_kwargs']!={'enable_thinking':False}
            or type(payload['max_tokens'])is not int or not 1<=payload['max_tokens']<=256):
        raise ValueError('Require the frozen greedy non-thinking generation settings')
    messages=payload['messages']
    if len(messages)!=1 or set(messages[0])!={'role','content'} or messages[0]['role']!='user':
        raise ValueError('Expected one public user turn')
    parts=messages[0]['content']
    if len(parts)!=4 or [row.get('type')for row in parts]!=['image_url']*3+['text']:
        raise ValueError('Expected exactly bird,human,robot PNGs then public text')
    converted,images=[],[]
    for row in parts[:3]:
        if set(row)!={'type','image_url'} or set(row['image_url'])!={'url'}:
            raise ValueError('Only local PNG data URIs are accepted')
        header,encoded=row['image_url']['url'].split(',',1)
        if header!='data:image/png;base64':raise ValueError('Only supplied local PNG bytes are accepted')
        raw=base64.b64decode(encoded,validate=True)
        if not raw.startswith(b'\x89PNG\r\n\x1a\n') or len(raw)>16*1024**2:
            raise ValueError('Invalid/oversized native image')
        with Image.open(io.BytesIO(raw))as image:
            if not 64<=image.width<=2400 or not 64<=image.height<=2400:
                raise ValueError('Unexpected source camera image dimensions')
            converted.append({'type':'image','image':image.convert('RGB').copy()})
            images.append({'sha256':hashlib.sha256(raw).hexdigest(),'size':[image.width,image.height]})
    if set(parts[3])!={'type','text'} or not isinstance(parts[3]['text'],str) or len(parts[3]['text'])>60000:
        raise ValueError('Invalid public mission/own-feedback text')
    converted.append({'type':'text','text':parts[3]['text']})
    return [{'role':'user','content':converted}],images


def gpu_profile_module():
    path = Path(__file__).resolve().parents[1] / 'src/household_state_bench/pro6000_gpu_profile_v1.py'
    spec = importlib.util.spec_from_file_location('server_gpu_profile', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def server_gpu_gate(name=None):
    route = None if name is None else gpu_profile_module().selected_profile(name)
    index, expected, visible = (0, 'GPU-87736b57-143b-db07-62c0-3ab60b4165d8', '0') if route is None else (
        route['physical_gpu'], route['gpu_uuid'], route['gpu_uuid'])
    if os.environ.get('CUDA_VISIBLE_DEVICES') != visible:
        raise RuntimeError('Physical GPU0 only' if route is None else 'Explicit GPU2 UUID visibility required')
    if route is not None and os.environ.get('HSB_PRO6000_GPU_PROFILE') != route['name']:
        raise RuntimeError('GPU2 server CLI and parent profile disagree')
    raw=subprocess.check_output(['nvidia-smi','-i',str(index),'--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    actual,free=[v.strip() for v in raw.strip().split(',')]
    if actual != expected or int(free) < 60000:
        raise RuntimeError('Pinned Pro6000 GPU0/free-memory gate failed' if route is None else 'Pinned Pro6000 GPU2/free-memory gate failed')
    return route, actual


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',required=True);parser.add_argument('--model-root',required=True)
    parser.add_argument('--port',type=int,required=True);parser.add_argument('--startup-record',required=True)
    parser.add_argument('--max-image-pixels',type=int,default=1048576)
    parser.add_argument('--gpu-profile',default=None)
    args=parser.parse_args()
    route, uuid = server_gpu_gate(args.gpu_profile)
    if Path(args.startup_record).exists():raise FileExistsError('Preserve previous server startup record')
    sys.path.insert(0,str(Path(args.repo).resolve()/'src'))
    from household_state_bench.family_qwen_policy import MODEL_ID, MODEL_REVISION, SERVED_MODEL, write_new
    root=Path(args.model_root).resolve()
    source=json.loads((root/'download_provenance.json').read_text(encoding='utf-8'))
    if (source.get('repo_id'),source.get('revision'))!=(MODEL_ID,MODEL_REVISION):
        raise RuntimeError('Model source must match the pinned downloaded checkpoint')
    index=json.loads((root/'model.safetensors.index.json').read_text(encoding='utf-8'))
    shards=sorted(set(index['weight_map'].values()))
    if any(not(root/name).is_file()or(root/name).stat().st_size<1000 for name in shards):
        raise RuntimeError('Downloaded model shards are incomplete')
    if not 65536<=args.max_image_pixels<=1048576:raise ValueError('Image pixel budget out of bounds')
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if not torch.cuda.is_available()or torch.cuda.device_count()!=1:raise RuntimeError('Exactly one visible GPU required')
    actual_torch_gpu = None if route is None else gpu_profile_module().torch_visible_uuid(torch, route)
    torch.cuda.set_device(0);torch.set_num_threads(4)
    processor=AutoProcessor.from_pretrained(root,local_files_only=True,min_pixels=65536,max_pixels=args.max_image_pixels)
    started=time.monotonic()
    model=AutoModelForImageTextToText.from_pretrained(root,local_files_only=True,dtype=torch.bfloat16,
                                                   device_map={'':0},attn_implementation='sdpa').eval()
    model.requires_grad_(False)
    if {str(p.device)for p in model.parameters()}!={'cuda:0'}:raise RuntimeError('Offload/other GPU forbidden')
    if getattr(model.config,'model_type',None)!='qwen3_5':raise RuntimeError('Unexpected pinned checkpoint architecture')
    record=dict(status='MODEL_READY',model=MODEL_ID,revision=MODEL_REVISION,model_root=str(root),
                served_model=SERVED_MODEL,physical_gpu=0 if route is None else 2,gpu_uuid=uuid,pid=os.getpid(),
                torch_version=torch.__version__,transformers_version=transformers.__version__,
                model_class=type(model).__name__,processor_class=type(processor).__name__,
                model_type=model.config.model_type,dtype='bfloat16',training=False,optimizer_steps=0,
                trainable_parameters=sum(p.numel()for p in model.parameters()if p.requires_grad),
                max_image_pixels=args.max_image_pixels,port=args.port,host='127.0.0.1',
                load_wall_seconds=time.monotonic()-started,shards=shards,
                config_sha256=hashlib.sha256((root/'config.json').read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if route is not None:
        record.update(gpu_profile=route['name'], cuda_visible_devices=route['gpu_uuid'],
                      torch_logical_device=0, actual_torch_gpu=actual_torch_gpu)
    write_new(args.startup_record,record)
    lock=threading.Lock();counts={'requests':0,'errors':0}
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,data):
            body=json.dumps(data,ensure_ascii=False,allow_nan=False).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def do_GET(self):
            if self.path=='/v1/models':return self.reply(200,{'object':'list','data':[{'id':SERVED_MODEL,'root':str(root)}]})
            if self.path=='/health':return self.reply(200,{**record,'counts':dict(counts)})
            self.reply(404,{'error':'Unknown loopback route'})
        def do_POST(self):
            if self.path!='/v1/chat/completions':return self.reply(404,{'error':'Unknown loopback route'})
            try:
                size=int(self.headers.get('Content-Length',0))
                if not 0<size<=48*1024**2:raise ValueError('Request size out of bounds')
                payload=json.loads(self.rfile.read(size));messages,images=decode_messages(payload,SERVED_MODEL)
                with lock:
                    started=time.monotonic()
                    inputs=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                        return_dict=True,return_tensors='pt',enable_thinking=False)
                    if 'image_grid_thw'not in inputs or len(inputs['image_grid_thw'])!=3:
                        raise RuntimeError('Processor must encode exactly three supplied images')
                    prompt_ids=inputs['input_ids'][0].tolist();length=len(prompt_ids)
                    if length>16000:raise ValueError('Prompt exceeds frozen16000token budget; no truncation')
                    grids=inputs['image_grid_thw'].tolist()
                    inputs=inputs.to('cuda:0')
                    with torch.inference_mode():
                        generated=model.generate(**inputs,do_sample=False,max_new_tokens=payload['max_tokens'])
                    suffix=generated[0,length:].tolist()
                    text=processor.tokenizer.decode(suffix,skip_special_tokens=True)
                    counts['requests']+=1
                    result=dict(model=SERVED_MODEL,choices=[{'index':0,'message':{'role':'assistant','content':text},
                        'token_ids':suffix,'finish_reason':'length'if len(suffix)>=payload['max_tokens']else'stop'}],
                        prompt_token_ids=prompt_ids,processor_metadata={'image_grid_thw':grids,'images':images,
                            'wall_seconds':time.monotonic()-started,'max_image_pixels':args.max_image_pixels},
                        usage={'prompt_tokens':length,'completion_tokens':len(suffix),'total_tokens':length+len(suffix)})
                self.reply(200,result)
            except Exception as error:
                counts['errors']+=1
                self.reply(500,{'error':type(error).__name__+': '+str(error),'output_repaired':False})
        def log_message(self,*args):pass
    print('QWEN_FAMILY_LOCAL_SERVER_READY',json.dumps(record),flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__':main()
