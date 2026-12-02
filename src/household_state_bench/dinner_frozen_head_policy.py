"""Explicit twelve-action classifier client; never a text-generation client."""
import base64
import hashlib
import json
import math
from pathlib import Path
import struct
import time
import urllib.request

from .dinner_qwen_policy import MODEL_ID,MODEL_REVISION,action_catalog,build_request,protocol_path

KIND='frozen_mlp_head'
REQUEST_SCHEMA='dinner_frozen_head_action_request_v1'
RESPONSE_SCHEMA='dinner_frozen_head_action_response_v1'


def require(ok,message):
    if not ok:raise ValueError(message)


def digest(raw):return hashlib.sha256(raw).hexdigest()
def wire_bytes(value):return json.dumps(value,ensure_ascii=False,allow_nan=False).encode('utf-8')
def save_new(path,raw):
    with Path(path).open('xb')as stream:stream.write(raw)


def build_head_request(sample,feedback,protocol):
    require(protocol.get('public_protocol_version')=='v3','Head policy requires the unchanged native V3 observation contract')
    original,binding=build_request(sample,feedback,protocol)
    payload=dict(schema=REQUEST_SCHEMA,policy_kind=KIND,model=MODEL_ID,revision=MODEL_REVISION,
        protocol_version='v3',protocol_sha256=digest(protocol_path('v3').read_bytes()),
        action_catalog=action_catalog(protocol),messages=original['messages'])
    images=[]
    for part in payload['messages'][0]['content'][:3]:
        raw=base64.b64decode(part['image_url']['url'].split(',',1)[1],validate=True)
        images.append(dict(sha256=digest(raw),size=list(struct.unpack('>II',raw[16:24]))))
    return payload,binding,images


def validate_response(response,images,catalog,head_sha,config_sha):
    require(response.get('schema')==RESPONSE_SCHEMA and response.get('policy_kind')==KIND
        and response.get('status')=='ACTION_SELECTED'and response.get('model')==MODEL_ID
        and response.get('revision')==MODEL_REVISION and response.get('head_checkpoint_sha256')==head_sha
        and response.get('head_config_sha256')==config_sha and response.get('protocol_version')=='v3'
        and response.get('protocol_sha256')==digest(protocol_path('v3').read_bytes()),'Wrong head/backbone/protocol response identity')
    require(response.get('action_catalog')==catalog and response.get('backbone_forward_calls')==1
        and response.get('head_forward_calls')==response.get('head_predictions')==1
        and response.get('generation_mode')=='NONE_CLASSIFIER_ARGMAX'
        and response.get('generated_tokens')==0 and response.get('optimizer_steps')==0,'Classifier response must not claim token generation/training')
    logits=response.get('logits');probabilities=response.get('probabilities');index=response.get('action_index')
    require(isinstance(logits,list)and isinstance(probabilities,list)and len(logits)==len(probabilities)==12
        and all(type(v)in(int,float)and math.isfinite(v)for v in logits+probabilities)
        and all(0<=p<=1 for p in probabilities)and abs(sum(probabilities)-1)<1e-4,'Twelve actual finite head logits/probabilities required')
    require(type(index)is int and 0<=index<12 and index==max(range(12),key=lambda i:logits[i])
        and response.get('action')==catalog[index],'Head action differs from its unmasked static argmax')
    tokens=response.get('prompt_token_ids');processor=response.get('processor_metadata',{})
    require(isinstance(tokens,list)and tokens and all(type(t)is int for t in tokens),'Actual backbone prompt token IDs required')
    groups=sum(t==248056 and(i==0 or tokens[i-1]!=248056)for i,t in enumerate(tokens))
    require(groups==response.get('image_groups')==3 and len(processor.get('image_grid_thw',[]))==3
        and processor.get('images')==images,'Actual head backbone three-image binding differs')
    return response['action']


class LocalDinnerFrozenHead:
    def __init__(self,port,*,model_root,head_dir,timeout=180.,transport=None):
        self.base='http://127.0.0.1:'+str(int(port));self.timeout=timeout;self.transport=transport
        head_dir=Path(head_dir);self.head_sha=digest((head_dir/'head_state.pt').read_bytes())
        self.config_sha=digest((head_dir/'head_config.json').read_bytes());health=self.request('/health')
        require(health.get('status')=='FROZEN_HEAD_READY'and health.get('policy_kind')==KIND
            and health.get('model')==MODEL_ID and health.get('revision')==MODEL_REVISION
            and health.get('physical_gpu')==0 and health.get('gpu_uuid')=='GPU-87736b57-143b-db07-62c0-3ab60b4165d8'
            and health.get('backbone_trainable_parameters')==0 and health.get('head_trainable_parameters')==0
            and health.get('generation_mode')=='NONE_CLASSIFIER_ARGMAX'and health.get('protocol_version')=='v3'
            and health.get('protocol_sha256')==digest(protocol_path('v3').read_bytes())
            and health.get('head_checkpoint_sha256')==self.head_sha and health.get('head_config_sha256')==self.config_sha
            and Path(health.get('model_root','')).resolve()==Path(model_root).resolve(), 'Explicit owned frozen-head endpoint required')
        self.health=health

    def request(self,route,payload=None):
        if self.transport is not None:return self.transport(route,payload)
        raw=None if payload is None else wire_bytes(payload)
        request=urllib.request.Request(self.base+route,data=raw,headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=self.timeout)as response:return json.load(response)

    def choose(self,sample_dir,feedback,protocol):
        sample=Path(sample_dir);payload,binding,images=build_head_request(sample,feedback,protocol)
        raw=wire_bytes(payload);save_new(sample/'head_request.json',raw);started=time.monotonic()
        try:
            response=self.request('/v1/action',payload)
            save_new(sample/'head_response.json',wire_bytes(response))
            catalog=action_catalog(protocol);action=validate_response(response,images,catalog,self.head_sha,self.config_sha)
            record=dict(status='RESPONSE_RECEIVED',model_request_sent=True,policy_kind=KIND,raw_text=action,
                model=MODEL_ID,revision=MODEL_REVISION,parse_error=None,image_groups=3,input_metadata=binding,
                protocol_version='v3',protocol_sha256=payload['protocol_sha256'],action_catalog=catalog,
                backbone_forward_calls=1,head_forward_calls=1,head_predictions=1,generation_mode='NONE_CLASSIFIER_ARGMAX',
                generated_tokens=0,output_repaired=False,request_sha256=digest(raw),
                head_checkpoint_sha256=self.head_sha,head_config_sha256=self.config_sha,
                prompt_token_count=len(response['prompt_token_ids']),wall_seconds=time.monotonic()-started)
            save_new(sample/'head_decision.json',wire_bytes(record));return record
        except BaseException as failure:
            save_new(sample/'head_error.json',wire_bytes(dict(status='INFERENCE_ERROR',error=repr(failure),
                policy_kind=KIND,request_sha256=digest(raw),model_request_sent=True,output_repaired=False)))
            raise
