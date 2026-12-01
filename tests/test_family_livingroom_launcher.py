import importlib.util
import json
from pathlib import Path
import unittest
import uuid
import shutil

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
        config=root/launcher.CONFIG_SOURCE;config.parent.mkdir(parents=True)
        shutil.copyfile(ROOT/launcher.CONFIG_SOURCE,config)
        config_spec=importlib.util.spec_from_file_location('fixture_timing',config)
        timing=importlib.util.module_from_spec(config_spec);config_spec.loader.exec_module(timing)
        asset=shared/'assets/existing.json'; asset.parent.mkdir(); asset.write_text('{}')
        runtime=shared/'runtime.json'; runtime.write_text('{}')
        plan=dict(schema='family_livingroom_reference_prospective_v9',status='FROZEN_PROSPECTIVE',
            mode='scripted_reference',model_calls=0,training=False,pack_seconds=5.,finish_seconds=2.,
            timing_profile=timing.timing_config(),
            physical_gpu=0,seed=106010000,max_seconds=1200.,repo=str(root),
            output=str(shared/'outputs/family_livingroom_v3/reference01'),runtime=str(runtime),
            runtime_sha256=launcher.sha(runtime),source_files=[dict(path='worker.py',sha256=launcher.sha(source)),
                dict(path=launcher.CONFIG_SOURCE,sha256=launcher.sha(config))],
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

    def test_probe_requires_explicit_cli_mode_scope_and_bound_not_full_reference(self):
        shared,_,path,plan=self.fixture();old=launcher.SHARED;launcher.SHARED=shared
        try:
            plan.update(mode='visual_pose_probe',execution_scope='POSE_MOTION_PREREQUISITE_ONLY',max_seconds=120.)
            path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):launcher.validate(path,launcher.sha(path))
            self.assertEqual(launcher.validate(path,launcher.sha(path),True)['mode'],'visual_pose_probe')
            plan['execution_scope']='COMPLETE_TASK';path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):launcher.validate(path,launcher.sha(path),True)
            plan['execution_scope']='POSE_MOTION_PREREQUISITE_ONLY';plan['max_seconds']=181
            path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):launcher.validate(path,launcher.sha(path),True)
        finally:launcher.SHARED=old

    def test_config_must_be_pinned_and_phase_durations_exact(self):
        shared,_,path,plan=self.fixture();old=launcher.SHARED;launcher.SHARED=shared
        try:
            plan['timing_profile']['pack_lower_seconds']=.7;path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):launcher.validate(path,launcher.sha(path))
            plan['timing_profile']['pack_lower_seconds']=.8
            plan['source_files']=plan['source_files'][:1];path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,'authoritative R9'):launcher.validate(path,launcher.sha(path))
        finally:launcher.SHARED=old

    def test_r9_requires_new_schema_and_frozen_human_table_phase_timings(self):
        shared,_,path,plan=self.fixture();old=launcher.SHARED;launcher.SHARED=shared
        try:
            plan['schema']='family_livingroom_reference_prospective_v7';path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,'new frozen R9'):launcher.validate(path,launcher.sha(path))
            plan['schema']='family_livingroom_reference_prospective_v9'
            plan['timing_profile'].pop('human_table_retract_seconds');path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,'timing profile'):launcher.validate(path,launcher.sha(path))
            plan['timing_profile']['human_table_retract_seconds']=.4
            plan['timing_profile']['human_table_face_seconds']=.3;path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,'timing profile'):launcher.validate(path,launcher.sha(path))
            plan['timing_profile']['human_table_face_seconds']=.4;path.write_text(json.dumps(plan))
            self.assertEqual(launcher.validate(path,launcher.sha(path))['schema'],plan['schema'])
        finally:launcher.SHARED=old

    def test_r17_one_saved_low_fixture_is_private_and_cannot_be_full_or_old_probe(self):
        shared,_,path,plan=self.fixture();old=launcher.SHARED;launcher.SHARED=shared
        identity=[[float(r==c) for c in range(4)] for r in range(4)]
        pins={p:'a'*64 for p in ('scripts/run_family_livingroom_reference.py','src/household_state_bench/native_family_livingroom.py',
            'src/household_state_bench/native_family_livingroom_putdown.py','src/household_state_bench/native_family_reference.py')}
        fixture=dict(fixture_id='SAVED_R16_LOW_TOILETRY',key='toiletry_bag',destination='bag_waiting_slot',
            faced_state=dict(joints=[0.,0.,0.,1.]*54,offset=identity,base=identity),attachment=identity,target_object_transform=identity,
            joint_groups=[dict(link_id=i,name='joint_'+str(i),start=i*4,count=4) for i in range(54)],
            provenance=dict(raw_path='saved/human_table_putdown.jsonl',raw_sha256='b'*64,record_line_1based=1,source_plan_sha256='c'*64,source_sha256=pins))
        try:
            plan.update(mode='visual_pose_probe',probe_selection='LOW_WAITING_BAG_ONLY',execution_scope='LOW_WAITING_BAG_PREREQUISITE_ONLY',
                fixture_count=1,max_seconds=15.,held_fixture=fixture)
            path.write_text(json.dumps(plan))
            self.assertEqual(launcher.validate(path,launcher.sha(path),False,False,True)['held_fixture'],fixture)
            for flags in [(False,False,False),(True,False,False),(False,True,False),(False,True,True)]:
                with self.assertRaises(ValueError):launcher.validate(path,launcher.sha(path),*flags)
            for field,value in [('fixture_count',3),('fixture_count',True),('max_seconds',15.1),('max_seconds',True)]:
                previous=plan[field];plan[field]=value;path.write_text(json.dumps(plan))
                with self.assertRaises(ValueError):launcher.validate(path,launcher.sha(path),False,False,True)
                plan[field]=previous
            for mutate in [lambda f:f['faced_state']['joints'].pop(),lambda f:f['attachment'][0].__setitem__(0,float('nan')),
                    lambda f:f['joint_groups'][1].__setitem__('start',0),
                    lambda f:f['provenance'].__setitem__('record_line_1based',0),lambda f:f.__setitem__('key','suitcase')]:
                bad=json.loads(json.dumps(fixture));mutate(bad);plan['held_fixture']=bad;path.write_text(json.dumps(plan))
                with self.assertRaises(ValueError):launcher.validate(path,launcher.sha(path),False,False,True)
            plan.update(mode='scripted_reference',max_seconds=1200.,held_fixture=fixture)
            plan.pop('probe_selection');path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,'belongs only'):launcher.validate(path,launcher.sha(path))
            self.assertFalse(Path(plan['output']).exists())
            self.assertFalse((shared/'outputs/operator_records/family_seeds').exists())
        finally:launcher.SHARED=old

    def test_r16_held_selection_needs_dedicated_flag_three_cases_and_short_scope(self):
        shared,_,path,plan=self.fixture();old=launcher.SHARED;launcher.SHARED=shared
        try:
            plan.update(mode='visual_pose_probe',probe_selection='HELD_TABLE_PLACEMENT_ONLY',
                execution_scope='HELD_TABLE_PLACEMENT_PREREQUISITE_ONLY',fixture_count=3,max_seconds=45.)
            path.write_text(json.dumps(plan))
            self.assertEqual(launcher.validate(path,launcher.sha(path),False,True)['fixture_count'],3)
            with self.assertRaises(ValueError):launcher.validate(path,launcher.sha(path))
            with self.assertRaises(ValueError):launcher.validate(path,launcher.sha(path),True,False)
            with self.assertRaises(ValueError):launcher.validate(path,launcher.sha(path),True,True)
            for field,value in [('fixture_count',12),('max_seconds',45.1),('max_seconds',True),
                    ('probe_selection','FULL_VISUAL_POSE'),('execution_scope','POSE_MOTION_PREREQUISITE_ONLY')]:
                original=plan[field];plan[field]=value;path.write_text(json.dumps(plan))
                with self.assertRaises(ValueError):launcher.validate(path,launcher.sha(path),False,True)
                plan[field]=original
            # Old public full/visual modes retain their original semantics.
            plan.pop('probe_selection');plan.pop('fixture_count')
            plan.update(execution_scope='POSE_MOTION_PREREQUISITE_ONLY',max_seconds=120.)
            path.write_text(json.dumps(plan))
            self.assertEqual(launcher.validate(path,launcher.sha(path),True)['mode'],'visual_pose_probe')
            plan.update(mode='scripted_reference',max_seconds=1200.)
            path.write_text(json.dumps(plan))
            self.assertEqual(launcher.validate(path,launcher.sha(path))['mode'],'scripted_reference')
        finally:launcher.SHARED=old


if __name__ == '__main__':unittest.main()
