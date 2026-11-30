"""JSON-only prospective joint-control checks; no active runtime is changed."""
import hashlib
import json
from pathlib import Path
import unittest

from household_state_bench.family_qwen_policy import action_catalog

ROOT=Path(__file__).resolve().parents[1]


def protocol(version,packaged=False):
    path=ROOT/('src/household_state_bench/data'if packaged else'benchmark')/'scenarios/family_travel_packing_v2'/('inference_protocol_'+version+'.json')
    return path,json.loads(path.read_text(encoding='utf-8'))


class JointInformationV5Tests(unittest.TestCase):
    def test_v5_exactly_combines_v4_public_rules_and_v3_state_contract(self):
        _,v3=protocol('v3');_,v4=protocol('v4');_,v5=protocol('v5')
        self.assertEqual(v5['neutral_prompt'],v4['neutral_prompt'])
        self.assertEqual(v5['public_mechanics'],v4['public_mechanics'])
        self.assertEqual(v5['conditions'],v3['conditions'])
        for key in ('public_mission','object_ids','bag_assignments','public_region_ids','image_order','action_grammar'):
            self.assertEqual(v5[key],v3[key])
        self.assertEqual(action_catalog(v5),action_catalog(v3));self.assertEqual(len(action_catalog(v5)),29)
        self.assertTrue(v5['conditions']['native_state_diagnostic']['privileged_current_state'])
        self.assertFalse(v5['conditions']['native_state_diagnostic']['vision_derived'])
        self.assertEqual(v5['status'],'NOT_RUN');self.assertEqual(v5['model_runs'],0)

    def test_previous_protocol_bytes_unchanged_and_new_copies_equal(self):
        hashes={'v2':'7bdccad2ffd45472171b45ebad171f832e716f25c04ff3ff448ebc7aef4d6da1',
                'v3':'e0154364e990ce6e043ff758c5f90b56faaa5f29930e8176321af49ea8b4b79e',
                'v4':'d6d869cdf44fd65f505a1caffce727ebffea541a280310e4a57e2ecddfcf0875'}
        for version,sha in hashes.items():
            for packaged in (False,True):
                path,_=protocol(version,packaged);self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),sha)
        a,_=protocol('v5');b,_=protocol('v5',True);self.assertEqual(a.read_bytes(),b.read_bytes())

    def test_new_config_changes_only_declared_joint_cell_operator_fields(self):
        old=json.loads((ROOT/'configs/family_qwen_state_diagnostic_v2.example.json').read_text(encoding='utf-8'))
        new=json.loads((ROOT/'configs/family_qwen_rules_state_diagnostic_v1.example.json').read_text(encoding='utf-8'))
        for key,value in old.items():
            if key not in ('tag','output','seeds','port'):self.assertEqual(new[key],value)
        self.assertEqual(new['protocol_version'],'v5');self.assertEqual(new['condition'],'native_state_diagnostic')
        self.assertEqual(new['observation_assistance'],'PRIVILEGED_NATIVE_CURRENT_STATE_ASSISTANCE')
        self.assertEqual(new['seeds'],[104610071,104610072,104610073]);self.assertEqual(new['port'],8846)
        self.assertNotEqual(new['output'],old['output'])


if __name__=='__main__':unittest.main()
