"""Prospective JSON-only control checks; no runtime binding or model execution."""
import hashlib
import json
from pathlib import Path
import unittest

from household_state_bench.family_qwen_policy import action_catalog
from household_state_bench.family_workflow import FamilyWorkflow,PRIVATE_BAG_PRIORITIES

ROOT=Path(__file__).resolve().parents[1]
V2_SHA='7bdccad2ffd45472171b45ebad171f832e716f25c04ff3ff448ebc7aef4d6da1'
V3_SHA='e0154364e990ce6e043ff758c5f90b56faaa5f29930e8176321af49ea8b4b79e'


def protocol(version,packaged=False):
    base=ROOT/('src/household_state_bench/data'if packaged else'benchmark')
    path=base/'scenarios/family_travel_packing_v2'/('inference_protocol_'+version+'.json')
    return path,json.loads(path.read_text(encoding='utf-8'))


class PublicMechanicsTests(unittest.TestCase):
    def test_existing_v2_v3_bytes_preserved_and_v4_copies_match(self):
        for version,sha in [('v2',V2_SHA),('v3',V3_SHA)]:
            for packaged in (False,True):
                path,_=protocol(version,packaged);self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),sha)
        a,_=protocol('v4');b,_=protocol('v4',True);self.assertEqual(a.read_bytes(),b.read_bytes())

    def test_only_two_static_sentences_added_to_same_public_input_contract(self):
        _,v2=protocol('v2');_,v4=protocol('v4')
        for key in ('public_mission','object_ids','bag_assignments','action_grammar','image_order','conditions',
                    'default_condition','public_region_ids','public_region_semantics'):
            self.assertEqual(v2[key],v4[key])
        self.assertEqual(len(v4['public_mechanics']),2)
        self.assertEqual(v4['neutral_prompt'],v2['neutral_prompt']+'\n\nPUBLIC MECHANICS\n'+' '.join(v4['public_mechanics']))
        self.assertEqual(action_catalog(v2),action_catalog(v4));self.assertEqual(len(action_catalog(v4)),29)
        appendix=' '.join(v4['public_mechanics'])
        for text in ('private_priority_','next bag is','RETURN_ITEM','when full','recommended','ready=true'):
            self.assertNotIn(text,appendix)
        self.assertIn('reserves one of two item slots',appendix)
        self.assertIn('packed or returned',appendix);self.assertIn('bags do not use',appendix)
        self.assertIn('one bag at a time',appendix);self.assertIn('only items assigned to that bag',appendix)
        self.assertEqual(v4['status'],'NOT_RUN');self.assertEqual(v4['model_runs'],0)

    def test_all_three_policies_share_active_bag_availability_contract(self):
        self.assertEqual(len(PRIVATE_BAG_PRIORITIES),3)
        for policy in PRIVATE_BAG_PRIORITIES:
            flow=FamilyWorkflow(private_policy=policy)
            # Synthetic current state probes only the pure shared availability
            # rule, not a native success or an authored execution trajectory.
            flow._active_bag='toiletry_bag'
            flow._objects['snack_cup']['zone']='pack_station'
            self.assertEqual(flow.available_for_human(),[])
            flow._objects['conditioner_tube']['zone']='pack_station'
            self.assertEqual(flow.available_for_human(),['conditioner_tube'])


if __name__=='__main__':unittest.main()
