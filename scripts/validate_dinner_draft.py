"""Check dinner declarations and linked immutable evidence; never start native work."""
import hashlib
import json
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[1]
    scenario=root/'benchmark/scenarios/dinner_preparation_v4'
    def read(path):return json.loads(path.read_text(encoding='utf-8'))
    def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    def require(ok,message):
        if not ok:raise ValueError(message)
    task=read(scenario/'definition.json');checklist=read(scenario/'checklist.json')
    history=read(scenario/'historical_reference.json')
    archive=(root/history['archive_root']).resolve()
    require(archive.is_relative_to(root),'Historical archive escaped checkout')
    manifest_path=root/history['source_manifest'];manifest=read(manifest_path)
    require(digest(manifest_path)==history['source_manifest_sha256'],'Historical inventory hash changed')
    executed=read(archive/'evidence/run02/run_config.json')['source_sha256']
    source_count=0;metadata_count=0
    for row in manifest['files']:
        path=(archive/row['path']).resolve()
        require(path.is_relative_to(archive) and path.is_file(),'Historical file missing or out of archive')
        require(path.stat().st_size==row['bytes'] and digest(path)==row['sha256'],'Historical bytes changed: '+row['path'])
        if row['path'].startswith('source/'):
            source_count+=1
            require(executed.get(row['original_project_relative_path'])==row['sha256'],
                    'Source differs from actual historical run snapshot')
        elif row['path'].startswith('evidence/run02/'):metadata_count+=1
    require(source_count==7 and metadata_count==10,'Expected seven sources and ten original metadata files')
    ids=[row['id']for row in task['task_objects']]
    require(len(ids)==len(set(ids))==task['task_instance_count']==11,'Dinner requires eleven unique logical objects')
    require(set(task['ingredient_ids'])=={'tomato_a','tomato_b','potato'},'Actual supported ingredient identities differ')
    require(len(task['final_dining_object_ids'])==len(set(task['final_dining_object_ids']))==8
            and set(task['ingredient_ids']).isdisjoint(task['final_dining_object_ids'])
            and set(ids)==set(task['ingredient_ids'])|set(task['final_dining_object_ids']),
            'Eight final dining objects and three ingredients must account for every task instance')
    stages={'CPU_CONTRACT_TESTED','NATIVE_REFERENCE_VALIDATED'}
    require(task['status']in stages and task['native_ready']is False
            and task['runtime_implemented_for_this_version']is True,'Dinner stage/native readiness mismatch')
    require(all(task['evaluation'][key]==0 for key in ('new_version_model_runs','new_version_training_runs')),
            'A scripted dinner reference cannot claim a model/training result')
    require(checklist['template_id']=='household_task_authoring_checklist_v1'
            and checklist['stage']==task['status'] and checklist['native_ready']is False,'Use the shared authoring checklist')
    permitted={'PENDING','PASS','FAIL','BLOCKED','NOT_APPLICABLE'}
    require(all(row['status']in permitted and isinstance(row.get('evidence',[]),list)for row in checklist['checks']),
            'Checklist status/evidence format differs from the shared template')
    policies=read(scenario/'private/human_variations.json')
    require(policies['policy_count']==len(policies['policies'])==3
            and all(row['preferred_item_is_mandatory_next']is False for row in policies['policies']),
            'Private adaptive rules cannot require unavailable fixed-next items')
    contract=read(scenario/'cpu_contract_validation.json')
    require(contract['status']=='PASS' and contract['dinner_workflow_tests']==12
            and contract['native_runs']==contract['model_requests']==0,'Pure contract receipt cannot claim native/model execution')
    # This is an immutable historical 12-test receipt. Later opt-in v5 work
    # must not rewrite it or pretend that it tested today's shared executor.
    # Validate its exact source snapshot; the current executor is exercised
    # independently by the repository's normal CPU test suite.
    contract_snapshot=read(scenario/'cpu_contract_source_snapshot.json')
    require(contract_snapshot['scope']=='HISTORICAL_CPU_RECEIPT_NOT_CURRENT_EXECUTOR'
            and contract_snapshot['original_receipt_sha256']==digest(scenario/'cpu_contract_validation.json')
            and set(contract_snapshot['source_paths'])==set(contract['source_sha256'])
            =={'src/household_state_bench/dinner_workflow.py','tests/test_dinner_workflow.py'},
            'Historical CPU source snapshot must bind the unchanged receipt and exact source set')
    snapshot_root=(root/contract_snapshot['source_snapshot_root']).resolve()
    require(snapshot_root==(root/'docs/evidence/dinner_cpu_contract_v1/source_snapshot').resolve()
            and snapshot_root.is_relative_to(root/'docs/evidence') and snapshot_root.is_dir(),
            'Historical CPU snapshot must be preserved under repository evidence')
    for path,value in contract['source_sha256'].items():
        original=(snapshot_root/path).resolve()
        require(original.is_relative_to(snapshot_root) and original.is_file() and digest(original)==value,
                'Original pure executor/test source differs from the historical CPU receipt: '+path)
    # Checklist links are current authoring references. A native execution freeze
    # preserves its historical pre-run hashes; amended authoring metadata must
    # not be rewritten to impersonate that older frozen source snapshot.
    for check in checklist['checks']:
        for evidence in check.get('evidence',[]):
            path=(root/evidence['path']).resolve()
            require(path.is_relative_to(root) and path.is_file(),'Checklist evidence outside checkout or absent')
            require(digest(path)==evidence['sha256'],'Checklist evidence hash changed: '+evidence['path'])
    native_files=0
    if task['status']=='CPU_CONTRACT_TESTED':
        require(task['evaluation']['new_version_native_runs']==0
                and all(row['executed']is False for row in policies['policies']),
                'CPU-only stage cannot claim native execution')
    else:
        link=task['native_reference_evidence'];receipt_path=(root/link['path']).resolve()
        require(receipt_path.is_relative_to(root) and receipt_path.is_file()
                and digest(receipt_path)==link['sha256'],'Native reference receipt absent or changed')
        require(checklist['native_reference_evidence']==policies['native_evidence']==link,'Native evidence links differ')
        receipt=read(receipt_path)
        require(receipt['stage']=='NATIVE_REFERENCE_VALIDATED' and receipt['native_ready']is False
                and receipt['validation_scope']==task['validation_scope']==checklist['validation_scope']=='PRIMARY_POLICY_ONLY',
                'Primary-only native scope must stay explicit')
        require(task['evaluation']['accounting_scope']==checklist['accounting_scope']==
                'through primary run01; later engineering runs separate receipts',
                'Run01 counters must be explicitly scoped, not a global engineering-run total')
        require(receipt['native_attempts']==2
                and receipt['setup_runs']==1 and receipt['completed_full_reference_runs']==1
                and receipt['failed_native_attempts']==0,'Immutable run01 receipt accounting differs')
        require(receipt['model_requests']==receipt['training_steps']==0,'Native receipt cannot claim model/training work')
        for row in receipt['evidence_files']:
            path=(root/row['path']).resolve()
            require(path.is_relative_to(root) and path.is_file(),'Native metadata missing or outside checkout')
            require(path.stat().st_size==row['bytes'] and digest(path)==row['sha256'],
                    'Native original metadata bytes changed: '+row['path'])
            require(row['preserved_original_bytes']is True,'Metadata must be an original-byte copy')
            native_files+=1
        evidence=receipt_path.parent/'run01'
        result=read(evidence/'result.json');audit=read(evidence/'independent_audit.json')
        freeze=read(evidence/'execution_freeze.json');terminal=read(evidence/'terminal_native_evidence.json')
        setup=read(receipt_path.parent/'setup_run01/execution_freeze.json')
        require(setup['setup_only']is True and setup['seed']==104620001
                and freeze['setup_only']is False and freeze['seed']==104620002
                and freeze['private_policy']=='private_dinner_priority_01','Actual setup/reference seed or policy differs')
        require(result['status']=='complete' and result['success']is True
                and result['mode']=='scripted_kinematic_native_reference_not_VLM_or_RL','Not an actual complete scripted reference')
        require(audit['status']=='PASS' and audit['check_count']==10 and len(audit['checks'])==10
                and all(v is True for v in audit['checks'].values()),'Independent native/encoded audit did not pass')
        require(audit['decoded_frames']==result['frames']==receipt['encoded_frames']==829
                and result['video']['initial_frames']==1 and result['video']['final_hold_frames']==30
                and abs(result['workflow']['time_seconds']-79.8)<1e-6,'Actual full-reference continuity/count differs')
        require(all(set(result['workflow'][key])==set(task['ingredient_ids']) for key in ('washed','chopped','added')),
                'Actual preparation membership differs')
        targets=set(task['final_dining_object_ids'])
        require(set(terminal['dining_support'])==set(terminal['dining_unheld'])==targets
                and all(v is True for v in terminal['dining_support'].values())
                and all(v is True for v in terminal['dining_unheld'].values())
                and all(v is True for v in terminal['containers_closed'].values())
                and all(v is True for v in terminal['hands_free'].values())
                and all(terminal[k]is True for k in ('same_pot_id_verified','pot_carried_by_robot','native_jobs_empty','container_claims_empty')),
                'Actual current final state did not pass')
        require([row['variant_id']for row in policies['policies']if row['executed']is True]==['private_dinner_priority_01']
                and [row['native_reference_runs']for row in policies['policies']]==[1,0,0],
                'Only the primary human policy has actual native behavior evidence')
        pending={row['id']:row['status']for row in checklist['checks']}
        require(all(pending[key]=='PENDING'for key in (
            'asset_source_license_original_and_prepared_hashes','native_scale_orientation_collision_and_support',
            'layout_reach_grasp_release_and_navigation','exact_three_same_tick_camera_inputs',
            'public_goal_static_actions_and_private_future_boundary','model_evaluation_protocol_and_results')),
            'Unvalidated rights/layout/readability/model gates must remain pending')
    packaged=root/'src/household_state_bench/data/scenarios/dinner_preparation_v4'
    require(all(p.read_bytes()==(packaged/p.relative_to(scenario)).read_bytes()for p in scenario.rglob('*.json')),
            'Packaged dinner resources differ from benchmark authoring resources')
    print(json.dumps({'status':'DINNER_LINKED_EVIDENCE_PASS','stage':task['status'],'task_objects':11,'final_dining_objects':8,
        'historical_sources_verified':source_count,'historical_metadata_verified':metadata_count,
        'historical_v4_cpu_source_files_verified':2,'current_executor_validation':'Separate repository CPU test suite',
        'private_policies':3,'native_attempts_through_primary_run01':task['evaluation']['new_version_native_runs'],
        'copied_native_metadata_verified':native_files,'models_run':0,
        'external_asset_files_verified_here':False,'native_reexecuted_here':False,'video_redecoded_here':False}))


if __name__=='__main__':main()
