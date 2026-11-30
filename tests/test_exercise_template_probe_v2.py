"""New origin-v2 CPU gates and fail-closed scheduling; no native imports."""
import ast
from contextlib import ExitStack
import gzip
import importlib.util
import json
from pathlib import Path
import shutil
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import uuid


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('exercise_origin_probe_v2',
    ROOT / 'scripts/probe_exercise_template_frames_v2.py')
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


class ProbeV2Tests(unittest.TestCase):
    def setUp(self):
        self.boundary = ROOT / 'build/test_exercise_template_probe_v2'
        self.boundary.mkdir(parents=True, exist_ok=True)
        self.repo = (self.boundary / uuid.uuid4().hex).resolve()
        self.repo.mkdir()
        self.addCleanup(self.cleanup)
        names = list(PROBE.PYTHON_CLOSURE)
        for name in names:
            self.save(name, b'# CPU fixture; not executed\n')
        rows = []
        for key in PROBE.ORDER:
            mesh, config, source = ('assets/' + key + x for x in ('.glb', '.object_config.json', '.source.json'))
            for n in (mesh, config, source):
                self.save(n, b'CPU fixture bytes; not imported')
            self.save(config, dict(render_asset=Path(mesh).name, collision_asset=Path(mesh).name))
            names += [mesh, config, source]
            rows.append(dict(id=key, mesh=mesh, object_config=config, source_record=source,
                mesh_sha256=PROBE.sha(self.repo / mesh), config_sha256=PROBE.sha(self.repo / config)))
        self.save('assets/home_exercise_v1.json', dict(assets=rows))
        names.append('assets/home_exercise_v1.json')
        self.rows = {r['id']: r for r in rows}
        for n in ('scene.json', 'humanoid.urdf', 'motion.pkl'):
            self.save('external/' + n, b'CPU fixture; never native imported or unpickled')
        dataset = self.repo / 'external/source.json.gz'
        dataset.write_bytes(gzip.compress(json.dumps(dict(episodes=[dict(
            episode_id='9502', scene_dataset_config='data/scene.json')])).encode()))
        runtime = dict(dataset=str(dataset), humanoid_urdf=str(self.repo / 'external/humanoid.urdf'),
            humanoid_motion=str(self.repo / 'external/motion.pkl'), scenes_dir=str(self.repo / 'external'))
        self.save('runtime.json', runtime)
        self.save('proof/metadata.json', dict(CPU_FIXTURE_ONLY=True))
        self.save('proof/launch.json', dict(CPU_FIXTURE_ONLY=True))
        # Only this preflight fixture substitutes expected raw-document hashes.
        # It never calls the SDK verifier or creates a FRAME_BOUND capability.
        # TestCase.enterContext was added in Python 3.11; the CI matrix also
        # supports 3.10. Keep identical patch lifetime with the older API.
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch.object(PROBE, 'METADATA_SHA', PROBE.sha(self.repo / 'proof/metadata.json')))
        patches.enter_context(patch.object(PROBE, 'PARENT_LAUNCH_SHA', PROBE.sha(self.repo / 'proof/launch.json')))
        sources = [dict(path=n, sha256=PROBE.sha(self.repo / n)) for n in names]
        self.save('review.json', dict(status='PASS', scope=PROBE.REVIEW_SCOPE,
            source_sha256={r['path']: r['sha256'] for r in sources if r['path'].endswith('.py')}))
        self.save('local.json', {}); self.save('remote.json', {})
        self.save('seed.json', dict(kind='household_state_bench.seed_inventory', status='UNUSED_SEED_CONFIRMED',
            candidate_seed=123, remote_inventory_completed=True,
            inventory_scope='local_and_remote_owned_project_records', consumed_seeds=[], protected_seeds=[],
            evidence={k: dict(path=k + '.json', sha256=PROBE.sha(self.repo / (k + '.json')))
                      for k in ('local', 'remote')}))
        self.plan = dict(kind='exercise_origin_template_frames_v2', template_order=list(PROBE.ORDER),
            stop_policy=PROBE.POLICY, source_episode_id='9502', seed=123,
            output=str(self.repo / 'outputs/new'), gpu_control_root=str(self.repo),
            physical_gpu=0, gpu_uuid=PROBE.UUID, source_files=sources,
            runtime=dict(path=str(self.repo / 'runtime.json'), sha256=PROBE.sha(self.repo / 'runtime.json')),
            independent_review=dict(path='review.json', sha256=PROBE.sha(self.repo / 'review.json')),
            seed_inventory=dict(path='seed.json', sha256=PROBE.sha(self.repo / 'seed.json')),
            descriptor_proof={k: dict(path='proof/' + n, sha256=PROBE.sha(self.repo / 'proof' / n))
                              for k, n in [('metadata', 'metadata.json'), ('parent_launch', 'launch.json')]},
            external_files=[dict(role=k, path=v, sha256=PROBE.sha(v)) for k, v in {
                **{k: runtime[k] for k in ('dataset', 'humanoid_urdf', 'humanoid_motion')},
                'scene_config': str(self.repo / 'external/scene.json')}.items()])

    def save(self, name, data):
        p = self.repo / name; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else (json.dumps(data) + '\n').encode())
        return p

    def cleanup(self):
        if self.repo == self.boundary.resolve() or not self.repo.is_relative_to(self.boundary.resolve()):
            raise RuntimeError('Owned CPU fixture boundary required')
        shutil.rmtree(self.repo)

    def check(self):
        p = self.save('plan.json', self.plan)
        return PROBE.preflight(self.repo, p, PROBE.sha(p))

    def test_readonly_preflight_no_output_or_seed_reservation(self):
        _, _, _, rows, out, control = self.check()
        self.assertEqual(set(rows), set(PROBE.ORDER)); self.assertEqual(control, self.repo)
        self.assertFalse(out.exists()); self.assertFalse((self.repo / 'outputs/operator_records').exists())

    def test_consumed_v1_seed_cannot_be_reauthorized_by_unused_receipt(self):
        self.plan['seed'] = 104700000
        with self.assertRaisesRegex(ValueError, 'protocol'): self.check()

    def test_source_closure_omission_and_injected_python_rejected(self):
        self.plan['source_files'] = [r for r in self.plan['source_files']
                                    if not r['path'].endswith('geometry_inspection.py')]
        with self.assertRaisesRegex(ValueError, 'five-file'): self.check()
        self.plan['source_files'].append(dict(path='extra.py', sha256='a' * 64))
        with self.assertRaisesRegex(ValueError, 'five-file'): self.check()

    def test_changed_descriptor_raw_cannot_be_repinned_without_authority(self):
        self.save('proof/launch.json', dict(actual_returncode=0, CPU_FORGED=True))
        self.plan['descriptor_proof']['parent_launch']['sha256'] = PROBE.sha(self.repo / 'proof/launch.json')
        with self.assertRaisesRegex(ValueError, 'raw SHA differs'): self.check()

    def test_existing_output_and_shared_root_escape_rejected(self):
        self.plan['gpu_control_root'] = str(self.repo.parent)
        with self.assertRaisesRegex(ValueError, 'control root'): self.check()
        self.plan['gpu_control_root'] = str(self.repo)
        (self.repo / 'outputs/new').mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'Fresh owned output'): self.check()

    def test_same_bytes_new_external_target_not_authorized(self):
        runtime = PROBE.read(self.repo / 'runtime.json')
        self.save('external/new.urdf', (self.repo / 'external/humanoid.urdf').read_bytes())
        runtime['humanoid_urdf'] = str(self.repo / 'external/new.urdf')
        self.save('runtime.json', runtime)
        self.plan['runtime']['sha256'] = PROBE.sha(self.repo / 'runtime.json')
        with self.assertRaisesRegex(ValueError, 'target differs'): self.check()

    def test_inventory_protection_and_exact_source_review_required(self):
        inv = PROBE.read(self.repo / 'seed.json'); inv['protected_seeds'] = [123]
        self.save('seed.json', inv); self.plan['seed_inventory']['sha256'] = PROBE.sha(self.repo / 'seed.json')
        with self.assertRaisesRegex(ValueError, 'Consumed or protected'): self.check()
        inv['protected_seeds'] = []; self.save('seed.json', inv)
        self.plan['seed_inventory']['sha256'] = PROBE.sha(self.repo / 'seed.json')
        self.save('review.json', dict(status='PASS', scope='different', source_sha256={}))
        self.plan['independent_review']['sha256'] = PROBE.sha(self.repo / 'review.json')
        with self.assertRaisesRegex(ValueError, 'independent source review'): self.check()

    def test_config_dependency_must_be_the_pinned_original_mesh(self):
        row = self.rows['barbell']
        self.save(row['object_config'], dict(render_asset='unbacked.glb', collision_asset='barbell.glb'))
        row['config_sha256'] = PROBE.sha(self.repo / row['object_config'])
        inventory = PROBE.read(self.repo / 'assets/home_exercise_v1.json')
        inventory['assets'][0]['config_sha256'] = row['config_sha256']
        self.save('assets/home_exercise_v1.json', inventory)
        for pin in self.plan['source_files']:
            if pin['path'] in (row['object_config'], 'assets/home_exercise_v1.json'):
                pin['sha256'] = PROBE.sha(self.repo / pin['path'])
        with self.assertRaisesRegex(ValueError, 'dependency differs'): self.check()

    def test_candidate_only_first_template_removed_and_later_templates_not_attempted(self):
        class CpuObject:
            object_id = 77
        obj = CpuObject(); removed = []; imports = []
        attr = SimpleNamespace(scale=[1, 1, 1])
        tm = SimpleNamespace(load_configs=lambda path, flag: imports.append(path) or [1],
                             get_template_by_id=lambda _: attr)
        rom = SimpleNamespace(add_object_by_template_id=lambda _: obj,
                              remove_object_by_id=lambda i: removed.append(i))
        sim = SimpleNamespace(get_object_template_manager=lambda: tm, get_rigid_object_manager=lambda: rom)
        frames = SimpleNamespace(measure_native_mesh_frame=lambda *a, **kw: dict(
            status='UNIQUE_BOUNDS_CONSISTENT_CANDIDATE', FRAME_BOUND=False,
            native_authority=False, anchor_ready=False, observation={'CPU_DOUBLE': True}),
            is_live_frame_binding=lambda r: False)
        report = dict(templates={k: dict(status='NOT_ATTEMPTED') for k in PROBE.ORDER}, attempted_templates=[])
        out = self.repo / 'raw'; out.mkdir()
        PROBE.measure_templates(sim, self.rows, self.repo, out, object(), frames, report)
        self.assertEqual(report['status'], 'UNSUPPORTED_FRAME_BINDING')
        self.assertEqual(report['attempted_templates'], ['barbell']); self.assertEqual(len(imports), 1)
        self.assertEqual(removed, [77]); self.assertTrue(report['templates']['barbell']['removed'])
        self.assertEqual(report['templates']['barbell']['actual_native_object_class']['qualname'], CpuObject.__qualname__)
        self.assertTrue(all(report['templates'][k]['status'] == 'NOT_ATTEMPTED' for k in PROBE.ORDER[1:]))
        saved = PROBE.read(out / 'result.partial.json')
        self.assertEqual(saved['templates']['barbell']['measurement']['status'], 'UNIQUE_BOUNDS_CONSISTENT_CANDIDATE')
        # A forged JSON flag cannot turn an unregistered result into live authority.
        frames.measure_native_mesh_frame = lambda *a, **kw: dict(
            status='FRAME_BOUND', FRAME_BOUND=True, native_authority=True, anchor_ready=False)
        report = dict(templates={k: dict(status='NOT_ATTEMPTED') for k in PROBE.ORDER}, attempted_templates=[])
        PROBE.measure_templates(sim, self.rows, self.repo, out, object(), frames, report)
        self.assertEqual(report['status'], 'UNSUPPORTED_FRAME_BINDING')

    def test_observation_exception_preserves_object_type_and_removes_object(self):
        removed = []; obj = SimpleNamespace(object_id=9)
        tm = SimpleNamespace(load_configs=lambda *a: [1], get_template_by_id=lambda _: SimpleNamespace(scale=[1, 1, 1]))
        rom = SimpleNamespace(add_object_by_template_id=lambda _: obj, remove_object_by_id=removed.append)
        sim = SimpleNamespace(get_object_template_manager=lambda: tm, get_rigid_object_manager=lambda: rom)
        def failed(*args, **kwargs): raise ValueError('CPU classifier error')
        frames = SimpleNamespace(measure_native_mesh_frame=failed)
        report = dict(templates={k: dict(status='NOT_ATTEMPTED') for k in PROBE.ORDER}, attempted_templates=[])
        out = self.repo / 'raw'; out.mkdir()
        with self.assertRaisesRegex(ValueError, 'CPU classifier error'):
            PROBE.measure_templates(sim, self.rows, self.repo, out, object(), frames, report)
        self.assertEqual(removed, [9])
        self.assertIn('actual_native_object_class', PROBE.read(out / 'result.partial.json')['templates']['barbell'])

    def test_exported_class_metadata_and_loaded_module_target_are_diagnostic(self):
        module = ModuleType('SDK_CPU_DOUBLE'); module.ManagedBulletRigidObject = type('ManagedBulletRigidObject', (), {})
        row = PROBE.exported_object_types([module])['SDK_CPU_DOUBLE']['ManagedBulletRigidObject']
        self.assertEqual(row['mro'][-1], 'builtins.object'); self.assertNotIn('FRAME_BOUND', row)
        module.__file__ = str(self.repo / 'runtime.json')
        with self.assertRaisesRegex(RuntimeError, 'binding changed'):
            PROBE.loaded_repository_module(module, self.repo, 'proof/metadata.json', {'proof/metadata.json': 'a' * 64})

    def test_python39_static_call_boundary_no_pose_or_step_dispatch(self):
        text = (ROOT / 'scripts/probe_exercise_template_frames_v2.py').read_text(encoding='utf-8')
        tree = ast.parse(text, feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotIn(node.func.attr, {'step', 'step_physics', 'snap_to_obj', 'snap_down', 'set_pose', 'set_joint_transform'})
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                self.assertFalse(any(isinstance(t, ast.Attribute) and t.attr in
                    {'translation', 'rotation', 'transformation', 'motion_type', 'com', 'scale'} for t in targets))


if __name__ == '__main__':
    unittest.main()
