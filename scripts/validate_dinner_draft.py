"""Check dinner declarations and exact historical bytes; never start native work."""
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
    require(task['status']=='CPU_CONTRACT_TESTED' and task['native_ready'] is False
            and task['runtime_implemented_for_this_version'] is True,'CPU implementation must not become a native execution claim')
    require(all(task['evaluation'][key]==0 for key in ('new_version_native_runs','new_version_model_runs','new_version_training_runs')),
            'The unexecuted draft cannot claim a native/model/training result')
    require(checklist['template_id']=='household_task_authoring_checklist_v1'
            and checklist['stage']=='CPU_CONTRACT_TESTED','Use the shared authoring checklist')
    permitted={'PENDING','PASS','FAIL','BLOCKED','NOT_APPLICABLE'}
    require(all(row['status']in permitted and isinstance(row.get('evidence',[]),list)for row in checklist['checks']),
            'Checklist status/evidence format differs from the shared template')
    policies=read(scenario/'private/human_variations.json')
    require(policies['policy_count']==len(policies['policies'])==3
            and all(row['executed']is False and row['preferred_item_is_mandatory_next']is False for row in policies['policies']),
            'Private adaptive rules are unexecuted drafts, not fixed missing-item orders')
    contract=read(scenario/'cpu_contract_validation.json')
    require(contract['status']=='PASS' and contract['dinner_workflow_tests']==12
            and contract['native_runs']==contract['model_requests']==0,'Pure contract receipt cannot claim native/model execution')
    require(all(digest(root/path)==value for path,value in contract['source_sha256'].items()),'Pure executor/test source changed after linked CPU receipt')
    print(json.dumps({'status':'CPU_CONTRACT_AND_HISTORICAL_BYTES_PASS','task_objects':11,'final_dining_objects':8,
        'historical_sources_verified':source_count,'historical_metadata_verified':metadata_count,
        'private_policy_drafts':3,'new_v4_native_runs':0,'models_run':0,
        'external_asset_files_verified_here':False,'native_or_motion_fit_verified_here':False}))


if __name__=='__main__':main()
