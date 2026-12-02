"""Real POSIX flock handoff on temporary files; never touches an actual GPU lease."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CLI=Path(__file__).parents[1]/'scripts/run_dinner_reference.py'
CHILD_CODE=r'''
import importlib.util,sys
spec=importlib.util.spec_from_file_location('isolated_dinner_lock_cli',sys.argv[1])
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
with module.open_shared_gpu0_lock(sys.argv[2],inherited_fd=int(sys.argv[3])):
    print('READY',flush=True)
    if sys.stdin.readline().strip()!='EXIT':raise RuntimeError('Missing controlled child exit')
'''


@unittest.skipUnless(os.name=='posix','Requires real POSIX fcntl and pass_fds; no actual GPU operation')
class SharedGpu0LockHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec=importlib.util.spec_from_file_location('isolated_dinner_lock_cli_tests',CLI)
        cls.cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.cli)

    def test_child_retains_same_kernel_lease_after_parent_closes_until_child_exit(self):
        import select
        with tempfile.TemporaryDirectory(prefix='dinner-lock-test-')as directory:
            records=Path(directory);parent=self.cli.open_shared_gpu0_lock(records)
            child=None
            try:
                child=subprocess.Popen([sys.executable,'-c',CHILD_CODE,str(CLI),str(records),str(parent.fileno())],
                    pass_fds=(parent.fileno(),),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                readable,_,_=select.select([child.stdout],[],[],10.)
                self.assertTrue(readable,'Owned lock-test child did not report readiness')
                self.assertEqual(child.stdout.readline().strip(),'READY')
                parent.close()
                self.assertIsNone(child.poll(),'Child must remain alive while its lease is checked')
                with self.assertRaises(BlockingIOError):self.cli.open_shared_gpu0_lock(records)
                child.stdin.write('EXIT\n');child.stdin.flush()
                _,stderr=child.communicate(timeout=10.)
                self.assertEqual(child.returncode,0,stderr)
                with self.cli.open_shared_gpu0_lock(records)as successor:
                    self.assertGreaterEqual(successor.fileno(),3)
            finally:
                parent.close()
                if child is not None:
                    if child.poll()is None:
                        child.kill();child.communicate(timeout=10.)
                    for stream in (child.stdin,child.stdout,child.stderr):
                        if stream is not None:stream.close()

    def test_other_regular_file_descriptor_is_rejected_without_consuming_it(self):
        with tempfile.TemporaryDirectory(prefix='dinner-lock-test-')as directory:
            records=Path(directory)
            with self.cli.open_shared_gpu0_lock(records):
                with (records/'different.lock').open('a+')as other:
                    with self.assertRaisesRegex(ValueError,'not the shared GPU0 kernel lock'):
                        self.cli.open_shared_gpu0_lock(records,inherited_fd=other.fileno())
                    self.assertEqual(os.fstat(other.fileno()).st_ino,(records/'different.lock').stat().st_ino)
                with self.assertRaises(BlockingIOError):self.cli.open_shared_gpu0_lock(records)

    def test_standard_descriptors_are_rejected_before_any_fd_ownership_transfer(self):
        with tempfile.TemporaryDirectory(prefix='dinner-lock-test-')as directory:
            for descriptor in (-1,0,1,2):
                with self.subTest(descriptor=descriptor):
                    with self.assertRaisesRegex(ValueError,'one inherited shared-lock descriptor'):
                        self.cli.open_shared_gpu0_lock(Path(directory),inherited_fd=descriptor)

    def test_wait_and_inherit_cannot_reopen_or_replace_the_existing_lease(self):
        with tempfile.TemporaryDirectory(prefix='dinner-lock-test-')as directory:
            records=Path(directory)
            with self.cli.open_shared_gpu0_lock(records)as owner:
                with self.assertRaisesRegex(ValueError,'without a second wait'):
                    self.cli.open_shared_gpu0_lock(records,wait=True,inherited_fd=owner.fileno())
                self.assertFalse(owner.closed);os.fstat(owner.fileno())
                with self.assertRaises(BlockingIOError):self.cli.open_shared_gpu0_lock(records)

    def test_cli_help_accepts_the_inherited_descriptor_option_without_native_start(self):
        completed=subprocess.run([sys.executable,str(CLI),'--help'],capture_output=True,text=True,timeout=10.)
        self.assertEqual(completed.returncode,0,completed.stderr)
        self.assertIn('--gpu0-lock-fd',completed.stdout)


if __name__=='__main__':unittest.main()
