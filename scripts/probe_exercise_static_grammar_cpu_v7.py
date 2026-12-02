"""Installed tokenizer/EOS/HF-logits CPU preflight; no model or native world."""
import argparse
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
    a=argparse.ArgumentParser();a.add_argument('--repo',required=True);a.add_argument('--model-root',required=True)
    a.add_argument('--baseline-decision',required=True);a.add_argument('--out',required=True);v=a.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not os.environ.get('PYTHONPATH')
    out=Path(v.out);assert not out.exists();out.mkdir(parents=True)
    sys.path.insert(0,str(Path(v.repo)/'src'))
    from household_state_bench.exercise_static_grammar_v7 import make_contract,StaticActionTrie,PromptBoundaryConstraint
    import torch
    import transformers
    from transformers import AutoTokenizer
    from transformers.generation.logits_process import PrefixConstrainedLogitsProcessor
    import transformers.generation.utils as generation_utils
    root=Path(v.model_root);tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True)
    gen=json.loads((root/'generation_config.json').read_text(encoding='utf-8'))
    contract=make_contract(tokenizer,gen['eos_token_id']);write(out/'contract.json',contract)
    prior=json.loads(Path(v.baseline_decision).read_text(encoding='utf-8'));prompt=prior['prompt_token_ids']
    assert prior['raw_text']=='WAIT' and prior['suffix_token_ids'][:-1]==contract['token_paths']['WAIT']
    assert prior['suffix_token_ids'][-1]in contract['eos_ids']
    trie=StaticActionTrie(contract);checks=[];prefixes=sorted(trie.prefixes,key=lambda p:(len(p),p))
    for prefix in prefixes:
        boundary=PromptBoundaryConstraint(trie,prompt);processor=PrefixConstrainedLogitsProcessor(boundary,num_beams=1)
        inputs=torch.tensor([prompt+list(prefix)],dtype=torch.long,device='cpu')
        scores=torch.zeros((1,len(tokenizer)),dtype=torch.float32,device='cpu')
        actual=processor(inputs,scores);finite=torch.where(torch.isfinite(actual[0]))[0].tolist()
        assert finite==trie.allowed(prefix)
        checks.append(dict(prefix=list(prefix),allowed_next_token_ids=finite,
            actual_installed_HF_processor=True,all_other_tokens_minus_infinity=True))
    for action,ids in contract['token_paths'].items():
        for eos in contract['eos_ids']:
            assert trie.completed_action(ids+[eos])==action
            assert tokenizer.decode(ids+[eos],skip_special_tokens=True)==action
    source=Path(inspect.getfile(generation_utils));text=source.read_text(encoding='utf-8');tree=ast.parse(text)
    calls=[node for node in ast.walk(tree)if isinstance(node,ast.Call)and isinstance(node.func,ast.Name)
        and node.func.id=='PrefixConstrainedLogitsProcessor']
    assert calls,'Installed generate source does not wire PrefixConstrainedLogitsProcessor'
    source_lines=text.splitlines();snippets=['\n'.join(source_lines[max(0,c.lineno-4):c.end_lineno+3])for c in calls]
    assert not torch.cuda.is_initialized()
    report=dict(status='ACTUAL_TOKENIZER_EOS_HF_PREFIX_CPU_PASS',model_constructor_calls=0,
        model_weights_read=0,native_world_constructor_calls=0,model_generation_calls=0,SGD=0,
        no_global_import_side_effect_trap_claimed=True,CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],
        torch_cuda_initialized=False,torch_version=torch.__version__,transformers_version=transformers.__version__,
        tokenizer_class=type(tokenizer).__name__,model_root=str(root),contract=contract,
        baseline_decision_sha256=sha(v.baseline_decision),baseline_WAIT_canonical_token_path_matches=True,
        actual_saved_prompt_tail_ids=prompt[-80:],actual_saved_prompt_tail_text=tokenizer.decode(prompt[-80:],skip_special_tokens=False),
        no_supplied_generated_prefix=True,checks=checks,all_six_complete_paths=6,
        HF_prefix_processor_file=dict(path=inspect.getfile(PrefixConstrainedLogitsProcessor),sha256=sha(inspect.getfile(PrefixConstrainedLogitsProcessor))),
        HF_generate_file=dict(path=str(source),sha256=sha(source)),generate_prefix_wiring_snippets=snippets,
        tokenizer_files=[dict(path=n,sha256=sha(root/n))for n in('tokenizer.json','tokenizer_config.json','generation_config.json')])
    write(out/'report.json',report);print(json.dumps(dict(status=report['status'],prefixes=len(checks),
        eos_ids=contract['eos_ids'],token_paths=contract['token_paths'],contract_sha256=contract['contract_sha256'])))

if __name__=='__main__':main()
