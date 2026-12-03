"""New V21/main-child boundaries, using CPU fixtures and no native constructors."""
import importlib.util
import io
import gzip
import hashlib
import json
from pathlib import Path
import sys
import types
import unittest
import uuid
from contextlib import redirect_stderr
from unittest.mock import patch

from household_state_bench.family_livingroom_qwen_evaluation import (
    EvaluationMixin, EvaluationV21Mixin, evaluation_protocol, native_driver_class)

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT / 'scripts')] + sys.path):
    spec = importlib.util.spec_from_file_location('family_v21_main_worker', ROOT / 'scripts/run_family_livingroom_qwen_v21.py')
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class FamilyV21Boundaries(unittest.TestCase):
    def folder(self):
        path = ROOT / 'build/family_v21_CPU_fixtures' / uuid.uuid4().hex
        path.mkdir(parents=True)
        return path

    def controls(self):
        return dict(schema='family_livingroom_main_qwen_v21_plan_v1', runtime_version=worker.VERSION,
                    controls=dict(version=worker.VERSION, scheduler_profile=worker.SCHEDULER),
                    private_policy='private_priority_05', seed=42, max_decisions=64,
                    max_native_seconds=1200., passive_tail=True, port=19199,
                    model_endpoint='http://127.0.0.1:19199', model=worker.group.MODEL,
                    revision=worker.group.REVISION, model_root=str(worker.group.MODEL_ROOT),
                    generation=dict(greedy=True, max_tokens=192, thinking=False,
                                    hardmask=False, output_repair=False), training=False, optimizer_steps=0)

    def test_only_v21_human_standby_uses_actual_nontransport_reference_method(self):
        from household_state_bench.native_family_livingroom import LivingroomReference
        v21, old = native_driver_class(version='v21'), native_driver_class()
        self.assertIs(v21.advance_human_work_standby, LivingroomReference.advance_human_work_standby)
        self.assertIs(old.advance_evaluation_job, EvaluationMixin.advance_evaluation_job)
        self.assertIs(v21.advance_evaluation_job, EvaluationV21Mixin.advance_evaluation_job)
        for cls, expected in ((v21, 'standby'), (old, 'transport')):
            instance = cls.__new__(cls)
            calls = []
            instance.advance_human_work_standby = lambda job: calls.append(('standby', job['key'])) or True
            instance.advance_transport = lambda uid, job: calls.append(('transport', job['key'])) or False
            instance.advance_human_work = lambda job: calls.append(('work', job['key'])) or False
            instance.advance_evaluation_job(1, dict(kind='ReturnToWork', key=''))
            self.assertEqual(calls, [(expected, '')])
            calls.clear()
            instance.advance_evaluation_job(1, dict(kind='PackItem', key='book'))
            instance.advance_evaluation_job(0, dict(kind='SupplyItem', key='book'))
            self.assertEqual(calls, [('work', 'book'), ('transport', 'book')])
        with self.assertRaises(ValueError):
            native_driver_class(version='latest')

    def test_same_public_protocol_and_generation_contract_rejects_mixed_versions(self):
        expected = evaluation_protocol(64, 1200.)
        worker.validate_controls(self.controls())
        self.assertEqual(len(expected['complete_static_grammar']), 33)
        self.assertNotIn('private_priority_05', json.dumps(expected))
        for changes in (dict(runtime_version='r19'), dict(max_decisions=63),
                        dict(max_native_seconds=900), dict(passive_tail=False),
                        dict(model_endpoint='http://elsewhere:19199'), dict(training=True),
                        dict(generation=dict(greedy=True, max_tokens=192, thinking=True,
                                             hardmask=False, output_repair=False))):
            with self.assertRaises(ValueError):
                worker.validate_controls(dict(self.controls(), **changes))

    def preserved_reference_sources(self):
        evidence = json.loads((ROOT / 'benchmark/evidence/family_livingroom_qwen_v21/source_readiness.json').read_text(encoding='utf-8'))
        return evidence['preserved_reference']['nonasset_source_sha256']

    def historical_reference_fixture(self, sources):
        # Preserve exact historical adapter and seated-pose helper bytes only
        # in this isolated test checkout. Current production sources still need
        # a fresh qualified reference; their source guard has no exception.
        fixtures = {
            'src/household_state_bench/native_runtime_adapter.py': 'native_runtime_adapter_reference_v21.py.gz',
            'src/household_state_bench/native_family_pose.py': 'native_family_pose_reference_v21.py.gz',
        }
        historical = {}
        for rel, name in fixtures.items():
            fixture = ROOT / 'benchmark/evidence/family_livingroom_qwen_v21/fixtures' / name
            historical[rel] = gzip.decompress(fixture.read_bytes())
            self.assertEqual(hashlib.sha256(historical[rel]).hexdigest(), sources[rel])
        repo = self.folder()
        for rel in set(sources) | worker.REQUIRED:
            path = repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(historical[rel] if rel in historical else (ROOT / rel).read_bytes())
        return repo

    def test_preserved_reference32_exact_sources_need_no_physical_exception(self):
        sources = self.preserved_reference_sources()
        repo = self.historical_reference_fixture(sources)
        current = dict(sources)
        current.update({rel: worker.legacy.sha(repo / rel) for rel in worker.REQUIRED})
        plan = dict(controls=dict(source_sha256=current))
        ref = dict(source_files=[dict(path=k, sha256=v) for k, v in sources.items()])
        verified = worker.reference_source_contract(plan, ref, repo)
        self.assertEqual(len(verified), 32)
        self.assertEqual(sum(k.endswith('.py') for k in verified), 20)
        bad = dict(current)
        bad['src/household_state_bench/native_family_livingroom.py'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'reference source changed'):
            worker.reference_source_contract(dict(controls=dict(source_sha256=bad)), ref, repo)
        self.assertEqual(worker.legacy.sha(ROOT / 'scripts/run_family_livingroom_qwen.py'),
                         '255967bd431138ba3a203bf40349b8bad017f1972f20b372716e0d918005c5e4')

    def test_current_changed_adapter_cannot_reuse_preserved_reference32(self):
        sources = self.preserved_reference_sources()
        adapter = 'src/household_state_bench/native_runtime_adapter.py'
        self.assertNotEqual(worker.legacy.sha(ROOT / adapter), sources[adapter])
        repo = self.historical_reference_fixture(sources)
        (repo / adapter).write_bytes((ROOT / adapter).read_bytes())
        current = {rel: worker.legacy.sha(repo / rel) for rel in set(sources) | worker.REQUIRED}
        ref = dict(source_files=[dict(path=k, sha256=v) for k, v in sources.items()])
        with self.assertRaisesRegex(ValueError, 'V21 reference source changed: ' + adapter):
            worker.reference_source_contract(dict(controls=dict(source_sha256=current)), ref, repo)

    def test_current_pose_with_historical_adapter_cannot_reuse_preserved_reference32(self):
        sources = self.preserved_reference_sources()
        pose = 'src/household_state_bench/native_family_pose.py'
        repo = self.historical_reference_fixture(sources)
        (repo / pose).write_bytes((ROOT / pose).read_bytes())
        self.assertNotEqual(worker.legacy.sha(repo / pose), sources[pose])
        current = {rel: worker.legacy.sha(repo / rel) for rel in set(sources) | worker.REQUIRED}
        ref = dict(source_files=[dict(path=k, sha256=v) for k, v in sources.items()])
        with self.assertRaisesRegex(ValueError, 'V21 reference source changed: ' + pose):
            worker.reference_source_contract(dict(controls=dict(source_sha256=current)), ref, repo)

    def group_fixture(self):
        base = self.folder()
        plan = dict(self.controls(), repo=str(base / 'task_worktrees/CPU_ONLY'),
                    output=str(base / 'task_worktrees/CPU_ONLY/outputs/CPU_ONLY'),
                    main_commit='a' * 40, worker_exit=str(base / 'outputs/operator_records/CPU_ONLY/exit.json'))
        child = base / 'CPU_ONLY_child.json'
        records = base / 'outputs/operator_records/CPU_ONLY'
        p = dict(schema='main_qwen27b_single_task_group_v1', with_model=True, training=False,
                 task_id='family', repo=plan['repo'], output=plan['output'], seed=plan['seed'],
                 main_commit=plan['main_commit'], port=plan['port'], records=str(records),
                 worker=str(Path(plan['repo']) / 'scripts/run_family_livingroom_qwen_v21.py'),
                 worker_plan=str(child), worker_plan_sha256='b' * 64, worker_exit=plan['worker_exit'])
        group_path = base / 'CPU_ONLY_parent.json'
        write(group_path, p)
        group_sha = worker.legacy.sha(group_path)
        parent = dict(pid=worker.os.getppid(), start_tick=1,
                      argv=['python', str(Path(plan['repo']) / 'scripts/run_main_qwen_task_group_v1.py'),
                            '--plan', str(group_path), '--plan-sha256', group_sha, '--execute'])
        server = dict(pid=999, start_tick=2,
                      argv=['python', str(Path(plan['repo']) / 'scripts/serve_family_qwen.py'),
                            '--repo', plan['repo'], '--port', str(plan['port']), '--model-root', plan['model_root']])
        row = dict(seed=plan['seed'], task='family', parent_pid=parent['pid'], native_pid=worker.os.getpid(),
                   main_commit=plan['main_commit'], group_plan_sha256=group_sha)
        ledger = base / 'outputs/operator_records/three_task_seed_reservations' / (str(plan['seed']) + '.json')
        write(ledger, row)
        write(records / 'launch.json', dict(parent_pid=parent['pid'], plan_sha256=group_sha,
                                           source=dict(commit=plan['main_commit'])))
        write(records / 'server_launch.json', server)
        lock = base / 'outputs/operator_records/pro6000_gpu0.lock'
        lock.touch()
        return base, plan, child, parent, server, ledger, row, lock

    def test_actual_parent_seed_identity_and_distinct_lock_probe_are_required(self):
        base, plan, child, parent, server, ledger, row, lock = self.group_fixture()
        fcntl = types.SimpleNamespace(LOCK_EX=2, LOCK_NB=4,
            flock=lambda *args: (_ for _ in ()).throw(BlockingIOError('CPU held probe')))
        def identity(pid):
            return parent if pid == parent['pid'] else server
        # Production namespaces are strict POSIX paths. This isolated ownership
        # fixture uses the host's Windows build directory, not a runtime plan.
        def host_fixture_within(path, parent):
            return Path(parent).resolve() in Path(path).resolve().parents
        with patch.object(worker, 'SHARED', base), patch.object(worker.legacy, 'process_identity', identity), \
                patch.object(worker.os, 'fstat', return_value=lock.stat()), \
                patch.object(worker.group, 'within', side_effect=host_fixture_within), patch.dict(sys.modules, fcntl=fcntl):
            proof = worker.inherited_group(plan, child, 'b' * 64, 7)
            self.assertTrue(proof['separate_probe_blocked'])
            write(ledger, dict(row, task='dinner'))
            with self.assertRaisesRegex(ValueError, 'seed/parent/native/main'):
                worker.inherited_group(plan, child, 'b' * 64, 7)
            write(ledger, row)
            with self.assertRaisesRegex(ValueError, 'Parent/child task binding'):
                worker.inherited_group(plan, child, 'c' * 64, 7)
            fcntl.flock = lambda *args: None
            with self.assertRaisesRegex(ValueError, 'lifetime lock'):
                worker.inherited_group(plan, child, 'b' * 64, 7)

    def episode(self, *, initialization_failure=False, cleanup_failure=False):
        base = self.folder()
        out = base / 'absent_until_native'
        exit_path = base / 'operator_exit.json'
        state = {}
        class World:
            def __init__(self, *args):
                self.env = object()
                if initialization_failure:
                    raise RuntimeError('CPU initialization interrupted before output')
                out.mkdir()
            def close(self):
                state['env_close_called'] = True
                if cleanup_failure:
                    raise RuntimeError('CPU cleanup failed')
        class Driver:
            model_requests, error = 3, None
            def __init__(self, *args, **kwargs): self.client = args[3]
            def run(self):
                self.client.completed_generation_http_responses = 3
                write(out / 'evaluation_result.json', dict(classification='TASK_INCOMPLETE', success=False))
            def close(self): state['driver_close_called'] = True
        class Client:
            completed_generation_http_responses, http_inflight, http_error = 0, False, False
            def __init__(self, *args, **kwargs): pass
        plan = dict(self.controls(), repo=str(ROOT), runtime='CPU_ONLY_NO_RUNTIME',
                    output=str(out), worker_exit=str(exit_path), main_commit='a' * 40)
        with patch.object(worker, 'runtime_types', return_value=(World, Driver, Client)), redirect_stderr(io.StringIO()):
            if initialization_failure or cleanup_failure:
                with self.assertRaises(RuntimeError): worker.execute_episode(plan, {})
            else:
                worker.execute_episode(plan, {})
        return state, json.loads(exit_path.read_text()), out

    def test_initialization_failure_before_output_still_closes_and_receipts_operator_exit(self):
        state, result, out = self.episode(initialization_failure=True)
        self.assertFalse(out.exists())
        self.assertTrue(state['env_close_called'])
        self.assertTrue(result['owned_environment_closed'])
        self.assertEqual(result['status'], 'UNSCORED_RUNTIME_INTERRUPTION')
        self.assertFalse(result['current_terminal'])
        self.assertFalse(result['inflight_http'])
        self.assertEqual(result['model_calls'], 0)

    def test_incomplete_goal_is_not_runtime_error_or_process_exit_success_claim(self):
        state, result, _ = self.episode()
        self.assertTrue(state['driver_close_called'])
        self.assertEqual(result['status'], 'TASK_INCOMPLETE')
        self.assertFalse(result['current_terminal'])
        self.assertEqual(result['model_calls'], 3)
        self.assertTrue(result['actual_process_exit_requires_parent_observation'])

    def test_cleanup_failure_cannot_certify_owned_close(self):
        _, result, _ = self.episode(cleanup_failure=True)
        self.assertFalse(result['owned_environment_closed'])
        self.assertEqual(result['status'], 'UNSCORED_RUNTIME_INTERRUPTION')
        self.assertIn('cleanup failed', result['cleanup_error'])

    def test_lazy_native_binding_failure_still_has_an_unscored_operator_receipt(self):
        folder = self.folder()
        plan = dict(self.controls(), output=str(folder / 'absent'), worker_exit=str(folder / 'exit.json'),
                    main_commit='a' * 40)
        with patch.object(worker, 'runtime_types', side_effect=ImportError('CPU binding unavailable')), \
                redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'binding unavailable'):
                worker.execute_episode(plan, {})
        result = json.loads((folder / 'exit.json').read_text())
        self.assertEqual(result['status'], 'UNSCORED_RUNTIME_INTERRUPTION')
        self.assertFalse(result['owned_environment_closed'])
        self.assertEqual(result['model_calls'], 0)
        self.assertFalse((folder / 'absent').exists())

    def test_invalid_plan_stops_before_resource_or_runtime_construction(self):
        with patch.object(worker, 'validate_plan', side_effect=ValueError('CPU mixed profile')), \
                patch.object(worker, 'inherited_group') as inherited, \
                patch.object(worker, 'execute_episode') as native:
            with self.assertRaisesRegex(ValueError, 'mixed profile'):
                worker.main(['--plan', 'CPU_ONLY', '--plan-sha256', '0' * 64, '--lock-fd', '7'])
            inherited.assert_not_called()
            native.assert_not_called()


if __name__ == '__main__':
    unittest.main()
