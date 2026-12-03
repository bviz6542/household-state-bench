"""CPU-only reference-proof rejection tests; fixtures are never native results."""
from copy import deepcopy
import hashlib
import gzip
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest
import uuid
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT=Path(__file__).parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_dinner_v11_qwen_worker as worker


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


class DinnerV11ReferenceBindingTests(unittest.TestCase):
    def test_unowned_or_replayed_main_group_rejects_before_environment(self):
        plan=dict(seed=123,main_commit='a'*40,repo='/home/users/junwoojung/household-state-bench/task_worktrees/CPU_FIXTURE_ONLY')
        good=dict(task='dinner',seed=123,parent_pid=os.getppid(),native_pid=os.getpid(),main_commit='a'*40)
        # fcntl is imported only inside the runtime proof. These early failures
        # must precede any actual FD/GPU/Env operation, including on Windows.
        for key,value in [('task','exercise'),('seed',124),('parent_pid',0),('native_pid',0),('main_commit','b'*40)]:
            row=dict(good);row[key]=value
            with self.subTest(key=key),patch.dict(sys.modules,{'fcntl':NS()}),patch.object(worker.legacy,'read',return_value=row):
                with self.assertRaises(ValueError):worker.inherited_main_group(plan,'CPU_ONLY','0'*64,3)
        with patch.dict(sys.modules,{'fcntl':NS()}),patch.object(worker.legacy,'read',return_value=good),patch.object(
                worker.legacy,'process_identity',return_value=dict(pid=os.getppid(),argv=['python','unowned.py'])):
            with self.assertRaises(ValueError):worker.inherited_main_group(plan,'CPU_ONLY','0'*64,3)

    def fixture(self):
        base=ROOT/'build/unit-fixtures/dinner-v11-reference'/uuid.uuid4().hex
        actor=base/'CPU_ONLY_actor';reference=base/'CPU_ONLY_reference';actor.mkdir(parents=True)
        relatives=[worker.NATIVE_SOURCE,'src/household_state_bench/dinner_dining_layout_v11.py',
                   'src/household_state_bench/dinner_table_placement_v9.py','src/household_state_bench/dinner_workflow.py']
        pins={}
        for rel in relatives:
            before=(gzip.decompress((ROOT/'tests/fixtures/dinner_v11_reference_native_0d55a93.py.gz').read_bytes())
                    if rel==worker.NATIVE_SOURCE else (ROOT/rel).read_bytes())
            a=actor/rel;s=reference/'source_snapshot'/rel
            a.parent.mkdir(parents=True,exist_ok=True);s.parent.mkdir(parents=True,exist_ok=True)
            a.write_bytes((ROOT/rel).read_bytes());s.write_bytes(before)
            pins[rel]=hashlib.sha256(before).hexdigest()
        physical=ROOT/'tests/fixtures/dinner_v11_physical_inputs'
        role_files={}
        for name in ('portion_stance_calibration.json','wash_approach_calibration.json'):
            raw=gzip.decompress((physical/(name+'.gz')).read_bytes())
            rel='outputs/calibrations/dinner_full112/'+name
            for location in (actor/rel,reference/rel,reference/'source_snapshot'/rel):
                location.parent.mkdir(parents=True,exist_ok=True);location.write_bytes(raw)
            pins[rel]=hashlib.sha256(raw).hexdigest()
            role_files['portion_stance_plan' if name.startswith('portion') else 'wash_stance_plan']=actor/rel
        runtime=base/'runtime_paths.json';runtime.write_bytes(gzip.decompress((physical/'runtime_paths.json.gz').read_bytes()))
        assets=base/'CPU_ONLY_assets';assets.mkdir();manifest=assets/'manifest.json'
        manifest.write_bytes(gzip.decompress((physical/'manifest.json.gz').read_bytes()))
        freeze=dict(scenario='dinner_preparation_v8',seed=999999999,source_sha256=pins,
                    dining_layout_profile='inset_columns_v11',robot_controller='scripted_reference',
                    private_policy='private_dinner_priority_03',max_native_seconds=900.,
                    human_motion_profile='natural_v9',portion_motion_profile='legacy',
                    timings=dict(wash=5.,chop=4.,cook=25.,control_dt=.1),
                    runtime=json.loads(runtime.read_text(encoding='utf-8')),asset_manifest_sha256=worker.ASSET_MANIFEST_SHA256,
                    argv=['run_dinner_reference.py','--repo',str(reference),'--assets',str(assets),
                          '--portion-stance-plan',str(reference/'outputs/calibrations/dinner_full112/portion_stance_calibration.json'),
                          '--wash-stance-plan',str(reference/'outputs/calibrations/dinner_full112/wash_approach_calibration.json')])
        result=dict(status='complete',success=True,world_time_seconds=500.,both_actors_empty_handed=True,
                    workflow=dict(success=True,semantic_complete=True,pending_transports=[]))
        group=dict(status='OWNED_REFERENCE_CLOSED',native_returncode=0,owned_environment_closed=True,
                   native_pid_absent=True,error=None,native_identity=dict(pid=999999999))
        settings=['plate_1','plate_2','spoon_1','spoon_2','napkin_1','napkin_2','bread_side','soup_bowl_1','soup_bowl_2']
        terminal=dict(observed=True,native_jobs_empty=True,container_claims_empty=True,
                      hands_free=dict(human=True,robot=True),same_pot_id_verified=True,pot_on_stove_verified=True,
                      filled_bowl_ids=['soup_bowl_1','soup_bowl_2'],dining_support=dict.fromkeys(settings,True),
                      dining_unheld=dict.fromkeys(settings,True),cleanup_support=dict(kitchen_knife=True,cutting_board=True),
                      cleanup_unheld=dict(kitchen_knife=True,cutting_board=True),containers_closed=dict(fridge=True,storage=True))
        values=dict(reference_freeze=freeze,reference_result=result,reference_group_result=group,
                    reference_terminal_evidence=terminal)
        external={}
        for key,value in values.items():
            path=reference/(key+'.json');save(path,value);external[key]=dict(path=str(path))
        for key,path in dict(role_files,runtime=runtime,asset_manifest=manifest).items():
            external[key]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        return dict(repo=str(actor),assets=str(assets),external=external),values

    def test_model_only_entry_change_preserves_reference_physics_path(self):
        plan,_=self.fixture()
        result=worker.validate_reference(plan)
        self.assertTrue(result['scripted_reference_path_ast_equal'])
        self.assertEqual(len(result['unchanged_reference_source_files']),6)

    def test_only_known_model_entry_branches_and_exact_audit_literals_normalize(self):
        old='''def _execute():
 latest_v9 = robot_controller == 'frozen_qwen27b' and getattr(args,'protocol_version',None)=='dinner_full112_qwen27b_v1'
 if latest_v9:
  old_model_input()
 if neural_mode:
  query(limit=64)
 physics(margin=.04)
 write('dining_layout_profile_v11.json',dict(profile='inset_columns_v11',post_release_position_correction=False))
'''
        new='''def _execute():
 latest_v11 = robot_controller == 'frozen_qwen27b' and getattr(args,'protocol_version',None)=='dinner_v11_full_horizon_qwen27b_v1'
 latest_v9 = robot_controller == 'frozen_qwen27b' and getattr(args,'protocol_version',None)in('dinner_full112_qwen27b_v1','dinner_v11_full_horizon_qwen27b_v1')
 if latest_v9:
  new_model_input()
 if neural_mode:
  query(limit=1024)
 physics(margin=.04)
 write('dining_layout_profile_v11.json',dict(profile='inset_columns_v11',new_post_release_position_correction_added=False,inherited_robot_endpoint_actuation='kinematic_endpoint_assignment_after_desnap_or_place_apply',shared_human_robot_physical_release_validated=False))
'''
        self.assertEqual(worker._normalized_reference_ast(old),worker._normalized_reference_ast(new))
        self.assertNotEqual(worker._normalized_reference_ast(old),worker._normalized_reference_ast(new.replace('margin=.04','margin=.001')))
        with self.assertRaises(ValueError):worker._normalized_reference_ast(new.replace('assignment_after_desnap_or_place_apply','unreviewed_actuation'))
        with self.assertRaises(ValueError):worker._normalized_reference_ast(new.replace("robot_controller == 'frozen_qwen27b' and getattr(args,'protocol_version',None)=='dinner_v11_full_horizon_qwen27b_v1'",'move_physical_object()'))
        nested='''def _execute():
 def physical_helper():
  latest_v9 = move_physical_object()
  if latest_v9:
   mutate_world()
 physics(margin=.04)
'''
        self.assertNotEqual(worker._normalized_reference_ast(nested),worker._normalized_reference_ast(nested.replace('mutate_world()','pass')))

    def test_unreviewed_side_effect_duplicate_flag_or_nested_branch_is_rejected_by_source_pin(self):
        source=(ROOT/worker.NATIVE_SOURCE).read_text(encoding='utf-8')
        worker.reference_path_ast(source)
        variants=[source+"\nlatest_v11 = offsets.update({'plate_1': (.9, -.18)})\n",
                  source.replace('    source_offsets=',"    latest_v11 = offsets.update({'plate_1': (.9, -.18)})\n    source_offsets=",1),
                  source.replace('    source_offsets=',"    latest_v11 = robot_controller=='frozen_qwen27b'and getattr(args,'protocol_version',None)=='dinner_v11_full_horizon_qwen27b_v1'\n    source_offsets=",1),
                  source+"\ndef extra_physical_helper():\n if latest_v9:\n  mutate_world()\n"]
        for changed in variants:
            self.assertNotEqual(changed,source)
            with self.assertRaises(ValueError):worker.reference_path_ast(changed)

    def test_actual_calibration_runtime_and_asset_roles_cannot_point_to_self_consistent_alternates(self):
        for role in ('wash_stance_plan','portion_stance_plan','runtime'):
            with self.subTest(role=role):
                plan,_=self.fixture();original=Path(plan['external'][role]['path']);alternate=original.with_name('altered_'+original.name)
                alternate.write_bytes(original.read_bytes()+b' ')
                plan['external'][role]=dict(path=str(alternate),sha256=hashlib.sha256(alternate.read_bytes()).hexdigest())
                with self.assertRaises(ValueError):worker.validate_reference(plan)
        plan,values=self.fixture();values['reference_freeze']['runtime']={'unqualified_runtime':True}
        save(Path(plan['external']['reference_freeze']['path']),values['reference_freeze'])
        with self.assertRaises(ValueError):worker.validate_reference(plan)
        plan,_=self.fixture();old=Path(plan['assets']);alternate=old.with_name('other_assets_root');alternate.mkdir()
        (alternate/'manifest.json').write_bytes((old/'manifest.json').read_bytes());plan['assets']=str(alternate)
        plan['external']['asset_manifest']=dict(path=str(alternate/'manifest.json'),sha256=worker.ASSET_MANIFEST_SHA256)
        with self.assertRaises(ValueError):worker.validate_reference(plan)

    def test_actual_closure_terminal_and_full_source_contract_are_required(self):
        for category,key,value in [('reference_group_result','owned_environment_closed',False),
                                   ('reference_group_result','native_pid_absent',False),
                                   ('reference_freeze','dining_layout_profile','original_v9'),
                                   ('reference_result','success',False),
                                   ('reference_terminal_evidence','native_jobs_empty',False),
                                   ('reference_terminal_evidence','hands_free',{'human':False,'robot':True}),
                                   ('reference_terminal_evidence','dining_support',{}),
                                   ('reference_freeze','source_sha256',{})]:
            with self.subTest(category=category,key=key):
                plan,values=self.fixture();values[category][key]=value
                save(Path(plan['external'][category]['path']),values[category])
                with self.assertRaises(ValueError):worker.validate_reference(plan)

    def test_changed_physical_margin_or_snapshot_cannot_be_requalified(self):
        plan,_=self.fixture();native=Path(plan['repo'])/worker.NATIVE_SOURCE
        source=native.read_text(encoding='utf-8');changed=source.replace('margin_m=.04','margin_m=.001')
        self.assertNotEqual(changed,source);native.write_text(changed,encoding='utf-8')
        with self.assertRaises(ValueError):worker.validate_reference(plan)
        plan,_=self.fixture();snapshot=Path(plan['external']['reference_result']['path']).parent/'source_snapshot'/worker.NATIVE_SOURCE
        with snapshot.open('a',encoding='utf-8') as f:f.write('\n# altered fixture\n')
        with self.assertRaises(ValueError):worker.validate_reference(plan)


if __name__=='__main__':unittest.main()
