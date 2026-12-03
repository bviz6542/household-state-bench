"""Guard boundaries; no native/model modules, network, GPU or subprocess launch."""
import importlib.util
import json
import os
from pathlib import Path, PureWindowsPath
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('main_qwen_group_under_test', ROOT / 'scripts/run_main_qwen_task_group_v1.py')
group = importlib.util.module_from_spec(spec)
spec.loader.exec_module(group)


class Response:
    def __init__(self, value):
        self.data = json.dumps(value).encode()

    def __enter__(self):
        from io import BytesIO
        return BytesIO(self.data)

    def __exit__(self, *args):
        pass


class MainExecutionGuards(unittest.TestCase):
    def test_path_scope_rejects_escape_root_and_relative(self):
        root = '/home/users/junwoojung/household-state-bench/task_worktrees'
        self.assertTrue(group.within(root + '/main-v1', root))
        for bad in (root, root + '/../other', 'relative/main', root + '-other/main'):
            self.assertFalse(group.within(bad, root), bad)

    def test_typed_windows_paths_preserve_the_same_posix_scope_without_repairing_raw_strings(self):
        root = '/home/users/junwoojung/household-state-bench/task_worktrees'
        self.assertTrue(group.within(PureWindowsPath(root)/'main-v1', PureWindowsPath(root)))
        self.assertFalse(group.within(PureWindowsPath(root)/'../other', PureWindowsPath(root)))
        self.assertFalse(group.within(PureWindowsPath(root), PureWindowsPath(root)))
        self.assertFalse(group.within(root.replace('/', '\\')+'\\main-v1', root))

    def main_result(self, *, branch='main', dirty='', remote=None):
        commit = 'a' * 40
        def output(command, **unused):
            args = command[3:]
            if args == ['rev-parse', 'HEAD^{tree}']:
                return 'b' * 40
            if args == ['symbolic-ref', '--short', 'HEAD']:
                return branch
            if args[0] == 'status':
                return dirty
            if args == ['rev-parse', 'refs/remotes/origin/main']:
                return remote or commit
            return commit
        with patch.object(group.subprocess, 'check_output', side_effect=output):
            return group.main_checkout(str(group.BASE / 'task_worktrees/main-v1'), commit)

    def test_unmerged_branch_cannot_be_presented_as_main(self):
        with self.assertRaisesRegex(RuntimeError, 'not an unmerged branch'):
            self.main_result(branch='codex/not-merged')

    def test_dirty_main_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'dirty'):
            self.main_result(dirty=' M src/runtime.py')

    def test_published_main_must_match(self):
        with self.assertRaisesRegex(RuntimeError, 'Published-main'):
            self.main_result(remote='c' * 40)

    def test_clean_exact_main_accepted(self):
        result = self.main_result()
        self.assertEqual(result['commit'], 'a' * 40)
        self.assertTrue(result['tracked_clean'])

    def test_model_and_native_environments_are_separate(self):
        with patch.dict(os.environ, dict(PYTHONPATH='overlay', PYTHONHOME='bad',
                                        LD_LIBRARY_PATH='bad', CUDA_VISIBLE_DEVICES='7')):
            model, native = group.model_environment(), group.model_environment(native=True)
        self.assertEqual(model['CUDA_VISIBLE_DEVICES'], '0')
        self.assertNotIn('PYTHONPATH', model)
        self.assertNotIn('PYTHONHOME', native)
        self.assertNotIn('LD_LIBRARY_PATH', model)
        self.assertEqual(native['LD_LIBRARY_PATH'], group.NATIVE_LIB)

    def health(self):
        return dict(status='MODEL_READY', pid=123, gpu_uuid=group.GPU, physical_gpu=0,
                    model=group.MODEL, revision=group.REVISION, model_root=str(group.MODEL_ROOT),
                    training=False, optimizer_steps=0, trainable_parameters=0,
                    counts=dict(requests=0, errors=0))

    def test_another_server_or_gpu_or_trainable_model_is_never_adopted(self):
        for changed in (dict(pid=124), dict(physical_gpu=1), dict(gpu_uuid='other'),
                        dict(revision='other'), dict(trainable_parameters=1)):
            h = self.health()
            h.update(changed)
            with self.subTest(changed=changed), patch.object(group, 'urlopen', return_value=Response(h)):
                with self.assertRaises(RuntimeError):
                    group.health_check(19140, dict(pid=123))

    def test_owned_original_health_accepted(self):
        with patch.object(group, 'urlopen', return_value=Response(self.health())):
            self.assertEqual(group.health_check(19140, dict(pid=123))['pid'], 123)


if __name__ == '__main__':
    unittest.main()
