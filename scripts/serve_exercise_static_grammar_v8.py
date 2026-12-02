"""Task-local static-grammar Qwen27B loopback server on Pro6000 physical GPU0.

Explicit launcher only: no imports of Torch/Transformers until main. No model
download, adapter, optimizer, other GPU, CPU offload, state-dependent action mask or output repair. All six actions remain in the static token trie.
Wire format follows the preserved household Qwen OpenAI-compatible client.
"""
import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


from serve_family_qwen import decode_messages as decode_public_messages

def decode_messages(payload,served_model,expected_condition):
    if payload.get('decoding_condition')!=expected_condition:
        raise ValueError('Declared state-independent decoding contract differs')
    original=dict(payload);original.pop('decoding_condition')
    return decode_public_messages(original,served_model)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',required=True);parser.add_argument('--model-root',required=True)
    parser.add_argument('--port',type=int,required=True);parser.add_argument('--startup-record',required=True)
    parser.add_argument('--max-image-pixels',type=int,default=1048576)
    parser.add_argument('--grammar-contract',required=True)
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise RuntimeError('Physical GPU0 only')
    gpu=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    uuid,free=[v.strip()for v in gpu.strip().split(',')]
    if uuid!='GPU-87736b57-143b-db07-62c0-3ab60b4165d8' or int(free)<60000:
        raise RuntimeError('Pinned Pro6000 GPU0/free-memory gate failed')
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
    torch.cuda.set_device(0);torch.set_num_threads(4)
    processor=AutoProcessor.from_pretrained(root,local_files_only=True,min_pixels=65536,max_pixels=args.max_image_pixels)
    from household_state_bench.exercise_static_grammar_v7 import (make_contract,StaticActionTrie,
        PromptBoundaryConstraint,request_condition)
    declared=json.loads(Path(args.grammar_contract).read_text(encoding='utf-8'))
    gen_config=json.loads((root/'generation_config.json').read_text(encoding='utf-8'))
    contract=make_contract(processor.tokenizer,gen_config['eos_token_id'])
    if contract!=declared:raise ValueError('Actual pinned tokenizer/EOS differs from frozen CPU contract')
    trie=StaticActionTrie(contract);condition=request_condition(contract)
    started=time.monotonic()
    model=AutoModelForImageTextToText.from_pretrained(root,local_files_only=True,dtype=torch.bfloat16,
                                                   device_map={'':0},attn_implementation='sdpa').eval()
    model.requires_grad_(False)
    if {str(p.device)for p in model.parameters()}!={'cuda:0'}:raise RuntimeError('Offload/other GPU forbidden')
    if getattr(model.config,'model_type',None)!='qwen3_5':raise RuntimeError('Unexpected pinned checkpoint architecture')
    if model.generation_config.num_beams not in(None,1) or model.generation_config.num_return_sequences not in(None,1):
        raise ValueError('Original greedy single-sequence generation configuration required')
    actual_eos=model.generation_config.eos_token_id
    if sorted(set(actual_eos if isinstance(actual_eos,list)else[actual_eos]))!=contract['eos_ids']:
        raise ValueError('Actual model EOS differs from static token contract')
    trace_root=Path(args.startup_record).parent/'generation_trace';trace_root.mkdir(exist_ok=False)
    record=dict(decoding_condition=condition,grammar_contract=contract,
                original_num_beams=model.generation_config.num_beams,original_num_return_sequences=model.generation_config.num_return_sequences,
                explicit_generation_kwargs=dict(do_sample=False,num_beams=1,num_return_sequences=1),
                generation_default_normalization='None and1 both select original GREEDY_SEARCH; explicit1 required by installed prefix processor max argument',
                grammar_contract_file_sha256=hashlib.sha256(Path(args.grammar_contract).read_bytes()).hexdigest(),
                original_wire_decoder_sha256=hashlib.sha256((Path(args.repo)/'scripts/serve_family_qwen.py').read_bytes()).hexdigest(),
                constrained_decoding_during_generate=True,state_dependent_action_mask=False,
                status='MODEL_READY',model=MODEL_ID,revision=MODEL_REVISION,model_root=str(root),
                served_model=SERVED_MODEL,physical_gpu=0,gpu_uuid=uuid,pid=os.getpid(),
                torch_version=torch.__version__,transformers_version=transformers.__version__,
                model_class=type(model).__name__,processor_class=type(processor).__name__,
                model_type=model.config.model_type,dtype='bfloat16',training=False,optimizer_steps=0,
                trainable_parameters=sum(p.numel()for p in model.parameters()if p.requires_grad),
                max_image_pixels=args.max_image_pixels,port=args.port,host='127.0.0.1',
                load_wall_seconds=time.monotonic()-started,shards=shards,
                config_sha256=hashlib.sha256((root/'config.json').read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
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
                payload=json.loads(self.rfile.read(size));messages,images=decode_messages(payload,SERVED_MODEL,condition)
                with lock:
                    started=time.monotonic()
                    inputs=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                        return_dict=True,return_tensors='pt',enable_thinking=False)
                    if 'image_grid_thw'not in inputs or len(inputs['image_grid_thw'])!=3:
                        raise RuntimeError('Processor must encode exactly three supplied images')
                    prompt_ids=inputs['input_ids'][0].tolist();length=len(prompt_ids)
                    if length>16000:raise ValueError('Prompt exceeds frozen16000token budget; no truncation')
                    grids=inputs['image_grid_thw'].tolist()
                    constraint=PromptBoundaryConstraint(trie,prompt_ids)
                    inputs=inputs.to('cuda:0')
                    with torch.inference_mode():
                        generated=model.generate(**inputs,do_sample=False,num_beams=1,num_return_sequences=1,max_new_tokens=payload['max_tokens'],
                            prefix_allowed_tokens_fn=constraint)
                    suffix=generated[0,length:].tolist()
                    text=processor.tokenizer.decode(suffix,skip_special_tokens=True)
                    counts['requests']+=1
                    trace=dict(request_index=counts['requests'],decoding_condition=condition,
                        prompt_token_ids_sha256=hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest(),
                        generated_suffix_token_ids=suffix,raw_decoded_text=text,allowed_calls=constraint.calls,
                        eos_ids=contract['eos_ids'],all_actions=list(contract['actions']),
                        actual_generate_prefix_allowed_tokens_fn=True,world_state_consulted=False,
                        output_repaired=False)
                    trace_path=trace_root/('%04d.json'%counts['requests']);write_new(trace_path,trace)
                    if len(constraint.calls)!=len(suffix):raise ValueError('Generation callback count differs')
                    for i,(call,token)in enumerate(zip(constraint.calls,suffix)):
                        if call['generated_prefix']!=suffix[:i]or token not in call['allowed_next_token_ids']:
                            raise ValueError('Generated raw token violates recorded static prefix allowance')
                    if text!=trie.completed_action(suffix):raise ValueError('Raw decoded action differs from canonical EOS path')
                    result=dict(model=SERVED_MODEL,decoding_condition=condition,
                        generation_trace_sha256=hashlib.sha256(trace_path.read_bytes()).hexdigest(),choices=[{'index':0,'message':{'role':'assistant','content':text},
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
