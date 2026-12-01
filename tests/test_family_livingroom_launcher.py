import importlib.util
import json
from pathlib import Path
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('livingroom_launcher', ROOT/'scripts/run_family_livingroom_reference.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class LauncherBoundary(unittest.TestCase):
    def fixture(self):
        shared=ROOT/'build/livingroom_launcher_tests'/uuid.uuid4().hex
        root=shared/'outputs/operator_records/family_livingroom_v3/source01'
        root.mkdir(parents=True)
        source=root/'worker.py'; source.write_text('not_executed=True\n')
        asset=shared/'assets/existing.json'; asset.parent.mkdir(); asset.write_text('{}')
        runtime=shared/'runtime.json'; runtime.write_text('{}')
        plan=dict(schema='family_livingroom_reference_prospective_v3',status='FROZEN_PROSPECTIVE',
            mode='scripted_reference',model_calls=0,training=False,pack_seconds=30.,finish_seconds=2.,
            physical_gpu=0,seed=106010000,max_seconds=1200.,repo=str(root),
            output=str(shared/'outputs/family_livingroom_v3/reference01'),runtime=str(runtime),
            runtime_sha256=launcher.sha(runtime),source_files=[dict(path='worker.py',sha256=launcher.sha(source))],
            asset_files=[dict(path=str(asset),sha256=launcher.sha(asset))])
        path=shared/'plan.json'
        path.write_text(json.dumps(plan))
        return shared, source, path, plan

    def test_source_mutation_rejected_without_execution_or_seed_reservation(self):
        shared,source,path,plan=self.fixture()
        old=launcher.SHARED;launcher.SHARED=shared
        try:
            self.assertEqual(launcher.validate(path,launcher.sha(path))['seed'],106010000)
            source.write_text('changed=True')
            with self.assertRaises(ValueError):launcher.validate(path,launcher.sha(path))
            self.assertFalse((shared/'outputs/operator_records/family_seeds').exists())
            self.assertFalse(Path(plan['output']).exists())
        finally:launcher.SHARED=old

    def test_foreign_task_output_namespace_rejected(self):
        shared,_,path,plan=self.fixture()
        plan['output']=str(shared/'outputs/dinner/run01')
        path.write_text(json.dumps(plan))
        old=launcher.SHARED;launcher.SHARED=shared
        try:
            with self.assertRaises(ValueError):launcher.validate(path,launcher.sha(path))
        finally:launcher.SHARED=old

    def test_existing_raw_output_and_changed_task_times_rejected(self):
        shared,_,path,plan=self.fixture()
        old=launcher.SHARED;launcher.SHARED=shared
        try:
            Path(plan['output']).mkdir(parents=True)
            with self.assertRaises(FileExistsError):launcher.validate(path,launcher.sha(path))
            plan['pack_seconds']=4.;path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):launcher.validate(path,launcher.sha(path))
        finally:launcher.SHARED=old


if __name__ == '__main__':unittest.main()
