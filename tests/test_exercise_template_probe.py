"""Pre-Env input gates for the one-shot origin measurement; no native imports."""
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import unittest
import uuid


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('exercise_origin_probe', ROOT / 'scripts/probe_exercise_template_frames.py')
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


class ProbeInputTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / 'build/test_exercise_template_probe'
        base.mkdir(parents=True, exist_ok=True)
        # tempfile's private Windows ACL is incompatible with the managed
        # workspace. Ordinary owned fixtures inherit its existing permissions.
        self.repo = (base / uuid.uuid4().hex).resolve()
        self.repo.mkdir()
        self.addCleanup(self.cleanup_fixture)
        self.put = lambda name, data: self.save(name, data)
        names = ['scripts/probe_exercise_template_frames.py', 'src/household_state_bench/__init__.py',
                 'src/household_state_bench/exercise_native_world.py', 'src/household_state_bench/exercise_motion.py',
                 'src/household_state_bench/exercise_recording.py', 'src/household_state_bench/native_runtime_adapter.py']
        for name in names:
            self.save(name, b'# CPU fixture, never executed\n')
        rows = []
        for name in PROBE.ORDER:
            mesh, config = 'assets/' + name + '.glb', 'assets/' + name + '.json'
            self.save(mesh, b'CPU fixture; not a native asset')
            self.save(config, b'{}')
            names += [mesh, config]
            rows.append(dict(id=name, mesh=mesh, mesh_sha256=PROBE.sha(self.repo / mesh),
                             object_config=config, config_sha256=PROBE.sha(self.repo / config)))
        self.save('assets/home_exercise_v1.json', dict(assets=rows))
        names.append('assets/home_exercise_v1.json')
        self.save('external/scene.json', {})
        self.save('external/rig.urdf', b'CPU fixture')
        self.save('external/motion.pkl', b'CPU fixture; never unpickled')
        dataset = self.repo / 'external/source.json.gz'
        dataset.write_bytes(gzip.compress(json.dumps(dict(episodes=[dict(
            episode_id='9502', scene_dataset_config='data/scene.json')])).encode('utf-8')))
        runtime = dict(dataset=str(dataset), humanoid_urdf=str(self.repo / 'external/rig.urdf'),
                       humanoid_motion=str(self.repo / 'external/motion.pkl'), scenes_dir=str(self.repo / 'external'))
        self.save('runtime.json', runtime)
        sources = [dict(path=n, sha256=PROBE.sha(self.repo / n)) for n in names]
        self.save('review.json', dict(status='PASS', source_sha256={r['path']: r['sha256']
                  for r in sources if r['path'].endswith('.py')}))
        self.save('local.json', {}); self.save('remote.json', {})
        self.save('seed.json', dict(kind='household_state_bench.seed_inventory', status='UNUSED_SEED_CONFIRMED',
            candidate_seed=123, consumed_seeds=[], protected_seeds=[], remote_inventory_completed=True,
            inventory_scope='local_and_remote_owned_project_records', evidence={
                name: dict(path=name + '.json', sha256=PROBE.sha(self.repo / (name + '.json')))
                for name in ('local', 'remote')}))
        self.plan = dict(kind='exercise_origin_template_frames_v1', template_order=PROBE.ORDER,
            source_episode_id='9502', seed=123, output=str(self.repo / 'outputs/fresh'), physical_gpu=0,
            gpu_uuid=PROBE.UUID, source_files=sources,
            runtime=dict(path=str(self.repo / 'runtime.json'), sha256=PROBE.sha(self.repo / 'runtime.json')),
            independent_review=dict(path='review.json', sha256=PROBE.sha(self.repo / 'review.json')),
            seed_inventory=dict(path='seed.json', sha256=PROBE.sha(self.repo / 'seed.json')),
            external_files=[dict(role=role, path=path, sha256=PROBE.sha(path))
                            for role, path in {**{k: runtime[k] for k in ('dataset', 'humanoid_urdf', 'humanoid_motion')},
                                               'scene_config': str(self.repo / 'external/scene.json')}.items()])

    def save(self, name, data):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else (json.dumps(data) + '\n').encode('utf-8'))
        return path

    def cleanup_fixture(self):
        boundary = (ROOT / 'build/test_exercise_template_probe').resolve()
        if not self.repo.is_relative_to(boundary) or self.repo == boundary:
            raise RuntimeError('Refuse cleanup outside the exact owned fixture boundary')
        shutil.rmtree(self.repo)

    def check(self):
        path = self.save('plan.json', self.plan)
        return PROBE.preflight(self.repo, path, PROBE.sha(path))

    def test_valid_preflight_only_reads_and_does_not_create_run_output(self):
        _, _, _, rows, out = self.check()
        self.assertEqual(set(rows), set(PROBE.ORDER))
        self.assertFalse(out.exists())

    def test_changed_asset_rejected_before_any_native_import(self):
        self.save('assets/barbell.glb', b'changed payload')
        with self.assertRaisesRegex(ValueError, 'bytes changed'):
            self.check()

    def test_identical_bytes_at_different_runtime_target_do_not_satisfy_binding(self):
        runtime = PROBE.read(self.repo / 'runtime.json')
        self.save('external/different.urdf', b'CPU fixture')
        runtime['humanoid_urdf'] = str(self.repo / 'external/different.urdf')
        self.save('runtime.json', runtime)
        self.plan['runtime']['sha256'] = PROBE.sha(self.repo / 'runtime.json')
        with self.assertRaisesRegex(ValueError, 'binding differs'):
            self.check()

    def test_existing_attempt_is_not_reused(self):
        (self.repo / 'outputs/fresh').mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'Fresh output'):
            self.check()

    def test_shared_saved_link_retarget_is_not_reauthorized_by_identical_bytes(self):
        from unittest.mock import patch
        original = self.repo / 'external/rig.urdf'
        new = self.save('external/replacement.urdf', original.read_bytes())
        resolve = Path.resolve
        def retarget(path, *args, **kwargs):
            return resolve(new, *args, **kwargs) if path == original else resolve(path, *args, **kwargs)
        with patch.object(Path, 'resolve', retarget):
            with self.assertRaisesRegex(ValueError, 'canonical path'):
                self.check()


if __name__ == '__main__':
    unittest.main()
