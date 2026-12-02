from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from test_workspace_inputs import temporary_directory
from household_state_bench.workspace_feedback_v16 import rejection_detail,FirstInputMatchClient


class FeedbackCondition(unittest.TestCase):
    def test_only_exact_already_released_destination_failure_is_enriched(self):
        state=dict(supports={'laptop':'new_desk'},held_by={'laptop':None},stable={'laptop':True})
        before=deepcopy(state);text=rejection_detail('laptop',state,'Transport precondition not met')
        self.assertIn('ALREADY_AT_REQUESTED_DESTINATION',text)
        self.assertIn('laptop',text);self.assertIn('new_desk',text)
        self.assertNotIn('keyboard',text);self.assertNotIn('MOVE ',text)
        self.assertEqual(state,before)
        self.assertIsNone(rejection_detail('laptop',state,'BUSY: human interaction lease'))
        self.assertIsNone(rejection_detail('unknown',state,'Transport precondition not met'))

    def test_hidden_future_is_not_read_and_held_unstable_wrong_support_are_not_enriched(self):
        class Allowed(dict):
            def __getitem__(self,key):
                if key not in ('supports','held_by','stable'):raise AssertionError('Private field read')
                return super().__getitem__(key)
        good=Allowed(supports={'mouse':'new_desk'},held_by={'mouse':None},stable={'mouse':True})
        self.assertIsNotNone(rejection_detail('mouse',good,'Transport precondition not met'))
        for field,value in [('held_by','human'),('stable',False),('supports','old_desk')]:
            x=deepcopy(good);x[field]['mouse']=value
            self.assertIsNone(rejection_detail('mouse',x,'Transport precondition not met'))

    def gate(self,current,expected):
        with temporary_directory()as name:
            out=Path(name);baseline=out/'baseline.json';baseline.write_text(json.dumps(expected));sample=out/'sample';sample.mkdir();(sample/'metadata.json').write_text(json.dumps(dict(tick=0,model_images=[dict(sha256='x')]*3)))
            class Client:
                max_tokens=192;calls=0
                def choose(self,*args):self.calls+=1;return dict(raw_text='WAIT')
            client=Client();gate=FirstInputMatchClient(client,baseline,hashlib.sha256(baseline.read_bytes()).hexdigest(),out)
            with patch('household_state_bench.workspace_feedback_v16.public_request',return_value=(current,{})):
                if current==expected:
                    self.assertEqual(gate.choose(sample,[],{}),dict(raw_text='WAIT'));self.assertEqual(client.calls,1)
                else:
                    with self.assertRaises(RuntimeError):gate.choose(sample,[],{})
                    self.assertEqual(client.calls,0)
            proof=json.loads((out/'first_input_match.json').read_text());self.assertEqual(proof['same_first_public_request'],current==expected)

    def test_matching_input_passes_through_without_output_repair(self):self.gate({'image':'a'},{'image':'a'})
    def test_changed_input_stops_before_actual_generation(self):self.gate({'image':'b'},{'image':'a'})


if __name__=='__main__':unittest.main()
