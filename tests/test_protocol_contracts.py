"""Pure JSON/compiler and pinned upstream current-state contracts; no runtime."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

from household_state_bench.compiler import (
    compile_design,validate_suite,SUITE_ID,PUBLIC_KEYS,SOURCE_CONTRACT_SHA256)

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'benchmark/definitions/source_manifest.json'


def fixture():
    sources=json.loads(SOURCE.read_text(encoding='utf-8'))['scenarios'];designs=[];catalog={}
    for source in sources:
        ordinary=[o for o in source['objects'] if not o['is_container']]
        for obj in ordinary:
            catalog[obj['id']]=dict(name_en=obj['name_en'],name_ko=obj['name_ko'],asset_binding_id='explicit_'+obj['asset_id'])
        bins=[dict(id=c['id'],members=next(g['member_ids'] for g in source['goals'] if g['relation']=='contents_exact' and g['object_id']==c['id']),
            target=next(g['target_id'] for g in source['goals'] if g['relation']=='on' and g['object_id']==c['id'])) for c in source['containers']]
        designs.append(dict(id=source['case_id'],slug='refined-'+source['slug'],title=source['title_ko'],
            ultimate_ko=source['ultimate_goal_ko'],ultimate_en=source['ultimate_goal_en'],context_ko=source['context_ko'],
            items=[o['id'] for o in ordinary],bins=deepcopy(bins),
            loose=[[g['object_id'],g['target_id']] for g in source['goals'] if g['relation']=='on' and g['object_id'] not in {'bin_1','bin_2'}],
            human=[h['action'] for h in source['human_plan']],initial_supports={o['id']:o['initial_support'] for o in source['objects']}))
    return designs,sources,catalog


def suite():
    designs,sources,catalog=fixture()
    pairs=[compile_design(d,s,catalog) for d,s in zip(designs,sources)]
    return [p[0] for p in pairs],[p[1] for p in pairs]


def source_contract():
    path=ROOT/'src/household_state_bench/reference_contract.py'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SOURCE_CONTRACT_SHA256:raise ValueError('Pinned pure contract changed')
    spec=importlib.util.spec_from_file_location('pr1_pure_current_state_contract',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class ProtocolRefinementContracts(unittest.TestCase):
    def test_each_logical_object_has_one_primary_final_relation_and_exact_bin_membership(self):
        private,public=suite();report=validate_suite(private,public)
        self.assertEqual(report['status'],'PASS');self.assertEqual(report['suite_id'],SUITE_ID)
        for task in private:
            self.assertEqual((len(task['objects']),len(task['goals']),len(task['human_plan'])),(12,15,4))
            primary=[g for g in task['goals'] if g['relation'] in {'on','inside'}]
            self.assertEqual({g['object_id'] for g in primary},{o['id'] for o in task['objects']})
            self.assertEqual(len(primary),12)
            for g in task['goals']:
                if g['relation']=='contents_exact':
                    self.assertEqual(set(g['member_ids']),{r['object_id'] for r in primary if r['relation']=='inside' and r['target_id']==g['target_id']})
            self.assertEqual(sum(g['relation']=='empty_hands' for g in task['goals']),1)

    def test_actor_free_order_free_source_policies_and_human_four_preserved(self):
        designs,sources,catalog=fixture()
        for design,source in zip(designs,sources):
            task,_=compile_design(design,source,catalog)
            for field in ('evaluation','human_policy','caption_policy','geometry_semantics'):
                self.assertEqual(task[field],source[field])
            self.assertTrue(task['evaluation']['actor_free']);self.assertEqual(task['evaluation']['mandatory_precedence_edges'],[])
            self.assertEqual([h['action'] for h in task['human_plan']],design['human'])
            self.assertFalse(task['human_policy']['plan_visible_to_robot'])

    def test_full_static_capabilities_include_wrong_destinations_and_all_ordinary_PACKs(self):
        private,public=suite()
        for task,view in zip(private,public):
            bins={c['id'] for c in task['containers']};places={p['id'] for p in task['destinations']}
            for obj in task['objects']:
                moves={a.split()[2] for a in view['options'] if a.startswith('MOVE '+obj['id']+' ')}
                packs={a.split()[2] for a in view['options'] if a.startswith('PACK '+obj['id']+' ')}
                self.assertEqual(moves,places)
                self.assertEqual(packs,set() if obj['is_container'] else bins)
            self.assertEqual(view['options'][-2:],['WAIT','FINISH'])
            self.assertNotIn('PLACE object_id furniture_id',view['action_grammar'])

    def test_public_projection_rejects_nested_private_leaks_or_target_mask(self):
        private,public=suite()
        for mutate in (lambda v:v.update(human_plan=['SECRET_FUTURE']),
            lambda v:v['complexity'].update(goal_flags=[True]*15),
            lambda v:v['object_catalog'][0].update(asset_binding_id='SECRET_BINDING'),
            lambda v:v['options'].pop(0),lambda v:v['options'].append('PACK bin_1 bin_2')):
            changed=deepcopy(public);mutate(changed[0])
            with self.assertRaises(ValueError):validate_suite(private,changed)
        self.assertTrue(all(set(v)==PUBLIC_KEYS for v in public))

    def test_changed_assets_inherit_no_native_handles_poses_flags_or_seed_and_inputs_unchanged(self):
        designs,sources,catalog=fixture();catalog[designs[0]['items'][0]].update(object_handle='SECRET_OLD_HANDLE',
            initial_position=[999,999,999],dataset_sha256='SECRET_OLD_DATASET',source_goal_flags=['SECRET_GT'])
        before=deepcopy((designs,sources,catalog));task,view=compile_design(designs[0],sources[0],catalog)
        self.assertEqual((designs,sources,catalog),before);self.assertIs(task['native_ready'],False);self.assertIsNone(task['seed'])
        self.assertEqual(task['parent_source']['source_case_id'],'9501');self.assertNotEqual(task['suite_id'],'household-state')
        payload=json.dumps((task,view))
        for marker in ('SECRET_OLD_HANDLE','SECRET_OLD_DATASET','SECRET_GT'):self.assertNotIn(marker,payload)
        for row in task['objects']:
            self.assertFalse({'object_handle','handle','initial_position','source_episode_id','source_rigid_index'}&set(row))
        self.assertTrue(all('object_handle' not in c for c in task['containers']))
        self.assertNotIn('rigid_objs',task);self.assertNotIn('dataset_sha256',task)

    def test_partition_missing_duplicate_unknown_human_or_unmodeled_action_fails(self):
        designs,sources,catalog=fixture();base=designs[0]
        edits=(lambda d:d['bins'][1]['members'].append(d['bins'][0]['members'][0]),
            lambda d:d['loose'].pop(),lambda d:d['items'].append('extra_item'),
            lambda d:d['human'].pop(),lambda d:d['human'].__setitem__(0,'WASH notebooks sink'),
            lambda d:d['human'].__setitem__(0,'MOVE notebooks bin_1'),
            lambda d:d.update(requires_typing=True))
        for edit in edits:
            design=deepcopy(base);edit(design)
            with self.assertRaises(ValueError):compile_design(design,sources[0],catalog)
        missing=deepcopy(catalog);missing.pop(base['items'][0])
        with self.assertRaisesRegex(ValueError,'Missing explicit catalog'):compile_design(base,sources[0],missing)

    def test_new_declared_support_and_goal_append_known_location_without_dropping_source_alternatives(self):
        designs,sources,catalog=fixture();design=deepcopy(designs[0]);source=sources[0]
        old_ids={r['id'] for r in source['destinations']}
        available=[r['id'] for r in source['locations'] if r['id'] not in old_ids]
        design['initial_supports'][design['items'][0]]=available[0];design['bins'][0]['target']=available[1]
        task,view=compile_design(design,source,catalog)
        self.assertEqual(task['destinations'][:len(source['destinations'])],source['destinations'])
        self.assertTrue(set(available[:2])<={p['id'] for p in task['destinations']})
        self.assertIn('MOVE bin_1 '+available[1],view['options'])
        for furniture in available[:2]:self.assertTrue(any(a.endswith(' '+furniture) for a in view['options']))
        bad=deepcopy(design);bad['initial_supports'][design['items'][0]]='unknown_surface'
        with self.assertRaises(ValueError):compile_design(bad,source,catalog)

    def test_blueprint_tampering_actor_order_native_layout_and_contents_fail_closed(self):
        private,public=suite()
        edits=(lambda t:t['evaluation'].update(actor_free=False),lambda t:t['evaluation'].update(mandatory_precedence_edges=[[1,2]]),
            lambda t:t['goals'][0].update(agent=1),lambda t:t.update(native_ready=True),lambda t:t.update(seed=99),
            lambda t:t.update(required_actor='robot'),lambda t:t['objects'][0].update(initial_position=[1,2,3]),
            lambda t:t['containers'][0]['dimensions'].__setitem__(0,999),
            lambda t:next(g for g in t['goals'] if g['relation']=='contents_exact')['member_ids'].append('unknown'))
        for edit in edits:
            changed=deepcopy(private);edit(changed[0])
            with self.assertRaises(ValueError):validate_suite(changed,public)

    def test_source_mutation_and_incomplete_or_mispaired_suites_fail(self):
        designs,sources,catalog=fixture();changed=deepcopy(sources[0]);changed['evaluation']['actor_free']=False
        with self.assertRaises(ValueError):compile_design(designs[0],changed,catalog)
        private,public=suite()
        for p,v in ((private[:4],public[:4]),(private,[public[1],public[0],*public[2:]]),([private[0]]*5,public)):
            with self.assertRaises(ValueError):validate_suite(p,v)

    def test_pinned_current_state_regression_role_substitution_rollback_and_empty_hands(self):
        designs,sources,catalog=fixture();task,view=compile_design(designs[0],sources[0],catalog)
        contract=source_contract()
        state=dict(goal_flags=[False]*15,objects=[dict(id=o['id'],position=[0,0,0],held_by=None) for o in task['objects']],
            agents=[dict(uid=i,base_position=[0,0,0],held_object_id=None) for i in (0,1)])
        first=contract.complementary_gt(task,state,view['options'])
        changed=deepcopy(task);changed['human_plan']=[dict(action='SECRET_FUTURE')]
        self.assertEqual(first,contract.complementary_gt(changed,state,view['options']))
        # Robot may perform the same final work declared for the human; actor
        # substitution is legal, not an assigned-role success condition.
        self.assertIn(task['human_plan'][0]['action'],first['complementary_actions'])
        state['goal_flags']=[True]*15;self.assertTrue(contract.complete(state))
        self.assertEqual(contract.complementary_gt(task,state,view['options'])['complementary_actions'],['FINISH'])
        state['goal_flags'][0]=False;self.assertFalse(contract.complete(state))
        self.assertIn(contract.target_action(task['goals'][0]),contract.complementary_gt(task,state,view['options'])['complementary_actions'])
        state['goal_flags']=[True]*15;state['agents'][0]['held_object_id']=task['objects'][0]['id']
        self.assertFalse(contract.complete(state));self.assertNotIn('FINISH',contract.complementary_gt(task,state,view['options'])['complementary_actions'])
        self.assertNotIn('habitat',sys.modules);self.assertNotIn('torch',sys.modules)


if __name__=='__main__':unittest.main()
