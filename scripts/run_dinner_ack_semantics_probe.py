"""Two saved-frame ACK-meaning action queries; PROBE_ONLY, no native dispatch.

The reviewed full-own-ACK builder validates the original packets, but its
extended-history payload is discarded. Only one constant clarification is
inserted into the ORIGINAL last-eight-ACK wire request. Runtime supervision is
reused from the reviewed two-query controller, never copied or monkeypatched.
"""
import argparse
from copy import deepcopy
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
CONDITION='PROBE_ONLY_ACK_SEMANTICS'
CLARIFICATION='A successful WAIT acknowledgement confirms that time elapsed; it does not by itself certify progress or completion of the joint task.'
SERVED_MODEL='qwen3.8-27b'
CASE_IDS=['case01','case02']


def require(ok,message):
    if not ok:raise RuntimeError(message)


def load_controller():
    spec=importlib.util.spec_from_file_location('ack_semantics_existing_two_query_controller',ROOT/'scripts/run_dinner_full_own_ack_probe.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def load_probe():
    sys.path.insert(0,str(ROOT/'src'))
    return importlib.import_module('household_state_bench.dinner_full_own_ack_probe')


def build_probe_request(sample_dir):
    validator=load_probe();sample=Path(sample_dir).resolve()
    _,original_binding=validator.build_probe_request(sample)
    original=json.loads((sample/'inference_request.json').read_text(encoding='utf-8'))
    payload=deepcopy(original);text=original['messages'][0]['content'][-1]['text']
    require(text.count(validator.ACK_HEADER)==1 and CLARIFICATION not in text,'Original ACK header must occur once without this clarification')
    offset=text.index(validator.ACK_HEADER);insertion='\n\n'+CLARIFICATION
    changed=text[:offset]+insertion+text[offset:]
    payload['messages'][0]['content'][-1]['text']=changed
    restored=deepcopy(payload);restored['messages'][0]['content'][-1]['text']=changed[:offset]+changed[offset+len(insertion):]
    require(restored==original,'Only the constant ACK clarification may change')
    fields=('source_sample_dir','source_files','metadata_sha256','original_request_sha256','original_wire_request_sha256',
        'original_response_sha256','original_decision_sha256','prompt_sha256','image_sha256','model_images',
        'own_ack_prefix_sha256','own_ack_prefix_count','own_ack_boundary','original_prompt_token_count','model','revision')
    binding={key:deepcopy(original_binding[key])for key in fields}
    binding.update(schema='dinner_ack_semantics_counterfactual_binding_v1',condition=CONDITION,probe_only=True,
        original_window_count=8,supplied_window_count=8,displayed_ack_count=8,history_extended=False,history_unchanged=True,
        task_state_added=False,action_advice_added=False,clarification=CLARIFICATION,
        inserted_text_offset=offset,inserted_text=insertion,original_text_sha256=hashlib.sha256(text.encode('utf-8')).hexdigest(),
        counterfactual_text_sha256=hashlib.sha256(changed.encode('utf-8')).hexdigest(),
        counterfactual_request_sha256=hashlib.sha256(validator.wire_bytes(payload)).hexdigest(),
        max_tokens=192,static_action_count=12,images_goal_footer_and_other_fields_unchanged=True,
        output_repaired=False,native_execution=False,task_trial=False,native_action_acceptance='NOT_EVALUATED')
    return payload,binding


def parse_action(raw):return load_probe().parse_action(raw)


def prepare_inputs(config,helper,repo=ROOT,controller=None,shared=None):
    controller=controller or load_controller();shared=shared or controller.load_shared();repo=Path(repo).resolve()
    source_path=shared.pin(config['source_manifest'],config['source_manifest_sha256']);source=shared.read(source_path)
    require(source.get('schema')=='dinner_full_own_ack_probe_frozen_v1'and source.get('status')=='FROZEN_BEFORE_QUERY',
        'Original two-source frozen manifest required')
    manifest_path=shared.pin(config['frozen_manifest'],config['frozen_manifest_sha256']);manifest=shared.read(manifest_path)
    require(manifest.get('schema')=='dinner_ack_semantics_probe_frozen_v1'and manifest.get('status')=='FROZEN_BEFORE_QUERY'
        and manifest.get('condition')==CONDITION and manifest.get('clarification')==CLARIFICATION
        and manifest.get('displayed_ack_count')==8 and manifest.get('history_unchanged')is True
        and manifest.get('source_manifest_sha256')==config['source_manifest_sha256']
        and manifest.get('generation')==controller.GENERATION
        and manifest.get('model')==dict(repo_id=helper.MODEL,revision=helper.REVISION,served_model=SERVED_MODEL),
        'Explicit frozen constant-only ACK-semantics condition required')
    sources=source.get('cases',[]);cases=manifest.get('cases',[])
    require(len(sources)==len(cases)==2 and[r.get('case_id')for r in sources]==[r.get('case_id')for r in cases]==CASE_IDS,
        'Exactly the original two selected source cases required')
    frozen={str(path):shared.sha(path)for path in(source_path,manifest_path)};prepared=[]
    for case,baseline,count in zip(cases,sources,(51,63)):
        require({k:v for k,v in case.items()if k!='counterfactual_request_sha256'}==
            {k:v for k,v in baseline.items()if k!='counterfactual_request_sha256'},'Selected source case changed')
        sample=Path(case['sample_dir']);sample=(sample if sample.is_absolute()else repo/sample).resolve()
        require(sample.is_relative_to(repo/'outputs'),'Original source packet must be under repository outputs')
        payload,binding=build_probe_request(sample)
        require(binding['source_files']==case['source_files']and len(binding['source_files'])==17,'Exact original17-file source binding required')
        for name,expected in binding['source_files'].items():
            path=shared.pin(sample/name,expected);require(path.is_relative_to(sample),'Source packet escapes original directory');frozen[str(path)]=expected
        for key in('metadata_sha256','original_request_sha256','original_response_sha256','image_sha256','own_ack_prefix_sha256','own_ack_prefix_count'):
            require(binding[key]==case[key],'Original source field changed: '+key)
        require(binding['own_ack_prefix_count']==count and binding['supplied_window_count']==8 and not binding['history_extended'],
            'Keep the original last-eight window, not full own history')
        images=shared.payload_images(payload);raw=controller.request_bytes(payload)
        require([r['sha256']for r in images]==case['image_sha256']and hashlib.sha256(raw).hexdigest()==case['counterfactual_request_sha256'],
            'Frozen clarification wire or original images changed')
        response=shared.read(sample/'inference_response.json')
        prepared.append(dict(case_id=case['case_id'],payload=payload,request_raw=raw,images=images,input_binding=binding,
            original_prompt_token_count=len(response['prompt_token_ids']),original_completion_token_count=len(response['choices'][0]['token_ids'])))
    return dict(prepared=prepared,frozen=frozen)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args();controller=load_controller();shared=controller.load_shared();config=shared.read(args.config)
    require(os.name=='posix'and config.get('schema')=='dinner_ack_semantics_probe_run_config_v1','Explicit Linux PROBE_ONLY ACK-semantics config required')
    require('scripts/run_dinner_ack_semantics_probe.py'in config['source_pins'],'New wrapper must be source-pinned')
    controller.source_gate(ROOT,config['source_pins'],shared)
    shared.pin(config['base_config'],config['base_config_sha256']);base=shared.read(config['base_config']);dinner,helper,_=shared.load_helpers()
    require(ROOT==helper.BASE==Path(base['repo']).resolve()and base['runtime_mode']=='existing_cpu_verified'
        and base['model_python']==helper.EXISTING_PYTHON,'Authorized existing Pro6000 runtime only')
    for key,limit in(('readiness_timeout_seconds',7200),('server_startup_timeout_seconds',1200),('query_timeout_seconds',600)):
        require(type(config.get(key))in(int,float)and 0<config[key]<=limit,'Bounded timeout required: '+key)
    require(isinstance(config.get('tag'),str)and config['tag'].startswith('dinner_ack_semantics_probe_')and len(config['tag'])<=100,'Unique ACK-semantics tag required')
    out=Path(config['output']).resolve()
    require(out.is_relative_to(helper.BASE/'outputs')and out.name.startswith('dinner_ack_semantics_probe_')and not out.exists(),'Fresh ACK-semantics output required')
    inputs=prepare_inputs(config,helper,controller=controller,shared=shared)
    out.mkdir(parents=True,exist_ok=False);shared.write_new(out/'controller_config.json',config)
    try:
        controller.freeze_requests(inputs,out,shared)
        runtime=shared.read(base['runtime_verification']);download=shared.read(base['download_verification'])
        require(download.get('status')=='DOWNLOAD_VERIFIED','Existing complete checkpoint only; no download')
        require(helper.existing_runtime_gate(base,runtime)==base['model_python'],'Reviewed runtime interpreter changed')
        require(helper.bridge_download(base,download,runtime,out)==base['model_python'],'Existing runtime/checkpoint bridge changed')
        controller.run_group(config,base,inputs,out,dinner,helper,sys.modules[__name__],shared,condition_name='ack_semantics_v1')
    except BaseException as failure:
        if not(out/'summary.json').exists():shared.write_new(out/'summary.json',dict(status='INFRASTRUCTURE_ERROR',error=repr(failure),
            condition=CONDITION,counterfactual_action_queries=0,task_trials=0,native_rollouts=0,native_seed_claims=0,optimizer_steps=0))
        raise


if __name__=='__main__':main()
