"""Pre-import launch/file boundaries, without a native SDK or GPU."""
from pathlib import Path
import hashlib,importlib.util,json,unittest,uuid

R=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('evening_scene_entry',R/'scripts/run_hygiene_v2_scene_probe.py')
entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)


def fixture():
    root=R/'build/hygiene-v2'/('entry_test_'+uuid.uuid4().hex);root.mkdir(parents=True)
    sources={}
    for rel in ('src/household_state_bench/hygiene_v2_native_scene.py',
                'src/household_state_bench/hygiene_v2_layout.py',
                'src/household_state_bench/hygiene_v2_protocol.py','scripts/run_hygiene_v2_scene_probe.py'):
        p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('CPU file-link fixture, not executable native source')
        sources[rel]=entry.sha(p)
    proof=root/'input.json';proof.write_text('{}')
    row=dict(path=str(proof),sha256=entry.sha(proof))
    plan=dict(kind='HYGIENE_V2_GEOMETRY_SURVEY_ONLY',scope='INITIAL_SCENE_AND_BED_GEOMETRY_NO_WORK',
        physical_gpu=0,gpu_uuid=entry.UUID,mode='component',training=False,geometry_survey_mode=True,
        output=str(root/'outputs/fresh'),seed=999999,source_sha256=sources,
        descriptor_proof=dict(metadata=dict(row),parent_launch=dict(row)),asset_files=[dict(row)])
    for name in ('runtime','layout','asset_inventory','object_locations','predicate_source'):plan[name]=dict(row)
    return root,plan


def validate(root,p):
    path=root/'plan.json';path.write_text(json.dumps(p));return entry.validate_files(root,path,entry.sha(path))


class StaticSceneEntryBoundaries(unittest.TestCase):
    def test_file_check_does_not_execute_source_or_create_output(self):
        r,p=fixture();self.assertEqual(validate(r,p)['mode'],'component');self.assertFalse(Path(p['output']).exists())

    def test_scope_cannot_be_promoted_to_full_run(self):
        r,p=fixture();p['scope']='FULL_REFERENCE'
        with self.assertRaisesRegex(ValueError,'only a new static'):validate(r,p)

    def test_source_closure_and_asset_mutation_fail_before_native(self):
        r,p=fixture();p['source_sha256'].pop('src/household_state_bench/hygiene_v2_native_scene.py')
        with self.assertRaisesRegex(ValueError,'closure'):validate(r,p)
        r,p=fixture();Path(p['asset_files'][0]['path']).write_text('changed')
        with self.assertRaisesRegex(ValueError,'Pinned file'):validate(r,p)

    def test_existing_output_or_other_gpu_cannot_run(self):
        r,p=fixture();Path(p['output']).mkdir(parents=True)
        with self.assertRaisesRegex(ValueError,'Fresh'):validate(r,p)
        r,p=fixture();p['physical_gpu']=1
        with self.assertRaisesRegex(ValueError,'GPU0'):validate(r,p)


if __name__=='__main__':unittest.main()
