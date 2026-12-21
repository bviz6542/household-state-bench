"""Kimi server with one bounded public-input retry. Preserve the final literal output."""
import argparse
from kimi_guard_v2 import ask
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL='moonshotai/Kimi-VL-A3B-Instruct'
REV='398eede0903cd983a2bfa0cc634e9ac1d843f375'
SERVED='kimi-vl-a3b-instruct'
GPU=os.environ['HSB_GPU0_UUID']


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-root',required=True);ap.add_argument('--port',type=int,required=True)
    ap.add_argument('--startup-record',required=True);ap.add_argument('--request-helper',required=True)
    args=ap.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    uuid,free=map(str.strip,subprocess.check_output(['nvidia-smi','-i','0',
        '--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(','))
    assert uuid==GPU and int(free)>=42000
    spec=importlib.util.spec_from_file_location('frozen_public_decode',args.request_helper)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    import torch
    import transformers
    from transformers import AutoModelForCausalLM,AutoProcessor
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.cuda.set_device(0);torch.set_num_threads(4)
    root=Path(args.model_root).resolve();config=json.loads((root/'config.json').read_text())
    assert config['model_type']=='kimi_vl' and config['media_placeholder_token_id']==163605
    started=time.monotonic()
    processor=AutoProcessor.from_pretrained(root,trust_remote_code=True,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(root,trust_remote_code=True,local_files_only=True,
        torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='eager').eval()
    model.requires_grad_(False)
    assert {str(p.device)for p in model.parameters()}=={'cuda:0'}
    record=dict(status='MODEL_READY',model=MODEL,revision=REV,served_model=SERVED,
        model_root=str(root),pid=os.getpid(),physical_gpu=0,gpu_uuid=uuid,
        training=False,optimizer_steps=0,trainable_parameters=0,dtype='bfloat16',
        torch_version=torch.__version__,transformers_version=transformers.__version__,
        model_class=type(model).__name__,processor_class=type(processor).__name__,
        official_pinned_custom_code=True,attn_implementation='eager',
        image_processor=processor.image_processor.to_dict(),
        native_chat_template_sha256=hashlib.sha256(processor.chat_template.encode()).hexdigest(),
        load_wall_seconds=time.monotonic()-started,port=args.port,
        generation='greedy,max48,one_format_or_rejection_requery,no_action_mask,guard_v2',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with Path(args.startup_record).open('x')as f:json.dump(record,f,indent=2)
    lock=threading.Lock();counts=dict(requests=0,errors=0)
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,data):
            raw=json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
            self.send_response(status);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def do_GET(self):
            if self.path=='/health':return self.reply(200,{**record,'counts':dict(counts)})
            if self.path=='/v1/models':return self.reply(200,dict(data=[dict(id=SERVED,root=str(root))]))
            return self.reply(404,dict(error='Unknown route'))
        def do_POST(self):
            if self.path!='/v1/chat/completions':return self.reply(404,dict(error='Unknown route'))
            try:
                size=int(self.headers.get('Content-Length',0));assert 0<size<=48*1024**2
                payload=json.loads(self.rfile.read(size))
                messages,images=helper.decode_messages(payload,SERVED)
                pictures=[r['image']for r in messages[0]['content']if r['type']=='image']
                assert len(pictures)==3
                with lock:
                    started=time.monotonic()
                    public=messages[0]['content'][-1]['text']
                    generations=[]
                    def generate(question,k):
                        messages[0]['content'][-1]['text']=question
                        text=processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
                        inputs=processor(images=pictures,text=text,return_tensors='pt',padding=False,truncation=False)
                        ids=inputs['input_ids'][0].tolist();length=len(ids)
                        groups=sum(t==163605 and(i==0 or ids[i-1]!=163605)for i,t in enumerate(ids))
                        grids=inputs['image_grid_hws'].tolist()
                        assert groups==3 and len(grids)==3 and length<=16000
                        # Keep integer grid/token tensors; convert only pixels to model dtype.
                        inputs=inputs.to('cuda:0')
                        inputs['pixel_values']=inputs['pixel_values'].to(dtype=torch.bfloat16)
                        with torch.inference_mode():
                            outputs=model.generate(**inputs,do_sample=False,max_new_tokens=min(48, payload['max_tokens']))
                        suffix=outputs[0,length:].tolist()
                        literal=processor.tokenizer.decode(suffix,skip_special_tokens=True,
                                                           clean_up_tokenization_spaces=False)
                        generations.append((ids,length,grids,groups,suffix))
                        return literal
                    turns=ask(public,generate)
                    ids,length,grids,groups,suffix=generations[-1]
                    literal=turns[-1]['raw_text']
                    with (Path(args.startup_record).parent/'raw_attempts.jsonl').open('a') as fh:
                        row=dict(request=counts['requests'],public=public,attempts=turns,images=images,
                                 tokens=[x[4] for x in generations],time=time.time())
                        fh.write(json.dumps(row)+'\n')
                    counts['requests']+=1
                    response=dict(model=SERVED,choices=[dict(index=0,message=dict(role='assistant',content=literal),
                        token_ids=suffix,finish_reason='length'if len(suffix)>=min(48,payload['max_tokens'])else'stop')],
                        prompt_token_ids=ids,processor_metadata=dict(image_grid_hws=grids,images=images,
                            model=MODEL,revision=REV,image_groups=groups,
                            wall_seconds=time.monotonic()-started,original_input_PNGs_unchanged=True),
                        usage=dict(prompt_tokens=length,completion_tokens=len(suffix),total_tokens=length+len(suffix)))
                self.reply(200,response)
            except Exception as error:
                counts['errors']+=1
                import traceback;traceback.print_exc()
                self.reply(500,dict(error=repr(error),output_repaired=False))
        def log_message(self,*args):pass
    print('KIMI_OWNED_SERVER_READY',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__':main()
