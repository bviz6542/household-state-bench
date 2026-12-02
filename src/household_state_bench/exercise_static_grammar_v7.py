"""State-independent canonical token trie for all six public exercise actions.

No environment, policy state, object readiness, feedback or recommended action
is accepted by this module. The complete catalog is always present. Constraints
are applied during generate; this module never repairs a model response.
"""
import hashlib
import json

ACTIONS=('SUPPLY_ITEM yoga_block','SUPPLY_ITEM hand_towel','RETURN_ITEM barbell',
         'RETURN_ITEM yoga_block','RETURN_ITEM hand_towel','WAIT')
CONDITION='STATIC_ALL_SIX_CANONICAL_TOKEN_TRIE_V1'

def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def make_contract(tokenizer,eos_ids):
    if isinstance(eos_ids,int):eos_ids=[eos_ids]
    if not eos_ids or any(type(t)is not int or t<0 for t in eos_ids):
        raise ValueError('Actual model generation EOS IDs required')
    eos=sorted(set(eos_ids));paths={}
    for action in ACTIONS:
        ids=tokenizer.encode(action,add_special_tokens=False)
        if not ids or any(type(t)is not int or t<0 or t in eos for t in ids):
            raise ValueError('Canonical action must contain ordinary nonempty token IDs')
        if tokenizer.decode(ids,skip_special_tokens=False)!=action:
            raise ValueError('Canonical action token round trip differs')
        if any(tokenizer.decode(ids+[t],skip_special_tokens=True)!=action for t in eos):
            raise ValueError('Actual EOS is not a removable termination token')
        paths[action]=ids
    if len({tuple(v)for v in paths.values()})!=len(ACTIONS):raise ValueError('Duplicate canonical token path')
    core=dict(condition=CONDITION,actions=list(ACTIONS),token_paths=paths,eos_ids=eos,
        supplied_suffix_prefix=[],all_six_state_independent=True,post_response_repair=False)
    return dict(core,contract_sha256=canonical_sha(core))

def validate_contract(c):
    if c.get('condition')!=CONDITION or c.get('actions')!=list(ACTIONS):
        raise ValueError('Full original six-action catalog required in original order')
    core={k:v for k,v in c.items()if k!='contract_sha256'}
    if set(core)!={'condition','actions','token_paths','eos_ids','supplied_suffix_prefix',
                   'all_six_state_independent','post_response_repair'}:
        raise ValueError('Only the static token catalog contract is accepted')
    if canonical_sha(core)!=c.get('contract_sha256'):raise ValueError('Contract SHA differs')
    if core.get('supplied_suffix_prefix')!=[] or core.get('all_six_state_independent')is not True:
        raise ValueError('No forced action prefix or state-dependent catalog')
    if core.get('post_response_repair')is not False:raise ValueError('No response repair')
    if set(c['token_paths'])!=set(ACTIONS)or not c['eos_ids']:raise ValueError('Incomplete token/EOS catalog')
    if any(type(t)is not int or t<0 for t in c['eos_ids'])or c['eos_ids']!=sorted(set(c['eos_ids'])):
        raise ValueError('Unique actual EOS IDs required')
    for path in c['token_paths'].values():
        if not path or any(type(t)is not int or t<0 or t in c['eos_ids']for t in path):
            raise ValueError('Invalid action token path')
    if len({tuple(v)for v in c['token_paths'].values()})!=len(ACTIONS):raise ValueError('Duplicate action path')
    return c

class StaticActionTrie:
    def __init__(self,contract):
        self.contract=validate_contract(contract);self.prefixes={};self.complete={}
        for action,path in contract['token_paths'].items():
            for i,t in enumerate(path):self.prefixes.setdefault(tuple(path[:i]),set()).add(t)
            leaf=tuple(path);self.complete[leaf]=action
            self.prefixes.setdefault(leaf,set()).update(contract['eos_ids'])
    def allowed(self,suffix):
        ids=self.prefixes.get(tuple(suffix))
        if not ids:raise ValueError('Generated suffix left the declared static trie')
        return sorted(ids)
    def completed_action(self,suffix):
        if len(suffix)<2 or suffix[-1]not in self.contract['eos_ids']:
            raise ValueError('Actual generated EOS required after a full action')
        action=self.complete.get(tuple(suffix[:-1]))
        if action is None:raise ValueError('Actual suffix is not a complete canonical action plus EOS')
        return action

class PromptBoundaryConstraint:
    def __init__(self,trie,prompt_ids):
        self.trie=trie;self.prompt=tuple(prompt_ids);self.calls=[]
    def __call__(self,batch_id,input_ids):
        ids=input_ids.tolist()
        if batch_id!=0 or tuple(ids[:len(self.prompt)])!=self.prompt:
            raise ValueError('Single original prompt boundary changed')
        suffix=ids[len(self.prompt):];allowed=self.trie.allowed(suffix)
        self.calls.append(dict(batch_id=batch_id,prompt_tokens=len(self.prompt),
            generated_prefix=suffix,allowed_next_token_ids=allowed,condition=CONDITION,
            world_or_action_readiness_consulted=False))
        return allowed

def request_condition(contract):
    validate_contract(contract)
    return dict(name=CONDITION,contract_sha256=contract['contract_sha256'],
        all_actions=list(ACTIONS),state_dependent_action_mask=False,output_repaired=False)
