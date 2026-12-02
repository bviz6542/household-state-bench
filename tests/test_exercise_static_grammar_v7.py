import hashlib
import json
from pathlib import Path
import shutil
import uuid
from types import SimpleNamespace
import unittest

from household_state_bench.exercise_static_grammar_v7 import (
    ACTIONS,make_contract,StaticActionTrie,PromptBoundaryConstraint,canonical_sha,validate_contract)
from household_state_bench.exercise_grammar_client_v7 import grammar_request
from household_state_bench.public_scene_qwen import public_request
from household_state_bench.exercise_qwen_pilot_v1 import GRAMMAR

class FakeTokenizer:
    paths={ACTIONS[0]:[1,10],ACTIONS[1]:[1,11],ACTIONS[2]:[2,12],
           ACTIONS[3]:[2,10],ACTIONS[4]:[2,11],ACTIONS[5]:[3]}
    def encode(self,text,add_special_tokens=False):return list(self.paths[text])
    def decode(self,ids,skip_special_tokens=False):
        if skip_special_tokens:ids=[i for i in ids if i not in(98,99)]
        return next((k for k,v in self.paths.items()if list(ids)==v),'INVALID')

class StaticGrammarBoundaries(unittest.TestCase):
    def setUp(self):self.contract=make_contract(FakeTokenizer(),[99,98]);self.trie=StaticActionTrie(self.contract)
    def test_all_six_original_actions_reachable_and_eos_only_at_complete_action(self):
        self.assertEqual(list(ACTIONS),GRAMMAR)
        self.assertEqual(self.trie.allowed([]),[1,2,3])
        for action,ids in self.contract['token_paths'].items():
            for i,t in enumerate(ids):
                self.assertIn(t,self.trie.allowed(ids[:i]));self.assertNotIn(98,self.trie.allowed(ids[:i]))
            self.assertEqual(self.trie.allowed(ids),[98,99])
            for eos in(98,99):self.assertEqual(self.trie.completed_action(ids+[eos]),action)
    def test_bad_prefix_early_eos_and_no_eos_are_rejected_without_repair(self):
        for suffix in([99],[77],[1,77],[3,99]):
            with self.assertRaises(ValueError):self.trie.allowed(suffix)
        with self.assertRaises(ValueError):self.trie.completed_action([1,10])
        with self.assertRaises(ValueError):self.trie.completed_action([99])
    def test_prompt_boundary_not_action_looking_prompt_tokens(self):
        cb=PromptBoundaryConstraint(self.trie,[1,10,3])
        tensor=lambda ids:SimpleNamespace(tolist=lambda:ids)
        self.assertEqual(cb(0,tensor([1,10,3])),[1,2,3])
        self.assertEqual(cb(0,tensor([1,10,3,2])),[10,11,12])
        with self.assertRaises(ValueError):cb(0,tensor([1,10,77]))
        with self.assertRaises(ValueError):cb(1,tensor([1,10,3]))
        self.assertFalse(cb.calls[0]['world_or_action_readiness_consulted'])
    def test_catalog_or_digest_tampering_is_rejected(self):
        c=json.loads(json.dumps(self.contract));c['actions'].pop()
        with self.assertRaises(ValueError):validate_contract(c)
        c=json.loads(json.dumps(self.contract));c['token_paths']['WAIT']=[77]
        with self.assertRaises(ValueError):validate_contract(c)
    def test_wire_images_prompt_and_feedback_exactly_unchanged(self):
        root=Path(__file__).resolve().parents[1]/'build';root.mkdir(exist_ok=True)
        p=root/('grammar-wire-'+uuid.uuid4().hex);p.mkdir()
        try:
            rows=[]
            for i in range(3):
                data=b'\x89PNG\r\n\x1a\n'+bytes([i]);name=f'{i}.png';(p/name).write_bytes(data)
                rows.append(dict(path=name,sha256=hashlib.sha256(data).hexdigest()))
            (p/'metadata.json').write_text(json.dumps(dict(model_images=rows)))
            protocol=dict(neutral_prompt='Same public mission',complete_static_grammar=list(ACTIONS))
            feedback=[dict(action='WAIT',success=True)]
            original,_=public_request(p,feedback,protocol,192)
            new,_=grammar_request(p,feedback,protocol,self.contract,192)
            metadata=new.pop('decoding_condition');self.assertEqual(new,original)
            self.assertEqual(metadata['all_actions'],list(ACTIONS));self.assertFalse(metadata['state_dependent_action_mask'])
        finally:
            assert p.resolve().parent==root.resolve()and p.name.startswith('grammar-wire-')
            shutil.rmtree(p)

if __name__=='__main__':unittest.main()
