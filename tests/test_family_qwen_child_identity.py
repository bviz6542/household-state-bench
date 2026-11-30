"""Owned-child fork/exec identity race regression; no processes are launched."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('family_pilot_child_identity',ROOT/'scripts/run_family_qwen_pilot.py')
PILOT=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(PILOT)


class ChildIdentityTests(unittest.TestCase):
    def setUp(self):
        self.child=SimpleNamespace(pid=123,poll=Mock(return_value=None))
        self.command=['/reviewed/.venv/bin/python','/repo/server.py','--port','8843']
        self.good=dict(pid=123,start_tick=456,argv=self.command)

    def test_empty_preexec_argv_is_not_frozen_and_exact_identity_must_stabilize(self):
        rows=[dict(pid=123,start_tick=456,argv=['']),dict(self.good),dict(self.good)]
        with patch.object(PILOT,'process',side_effect=rows)as observe,patch.object(PILOT.time,'sleep'):
            result=PILOT.wait_child_identity(self.child,self.command)
        self.assertEqual(result,self.good);self.assertEqual(observe.call_count,3)

    def test_start_tick_change_is_rejected_even_when_later_argv_matches(self):
        rows=[dict(pid=123,start_tick=456,argv=['']),dict(pid=123,start_tick=999,argv=self.command)]
        with patch.object(PILOT,'process',side_effect=rows),patch.object(PILOT.time,'sleep'):
            with self.assertRaisesRegex(RuntimeError,'start tick changed'):
                PILOT.wait_child_identity(self.child,self.command)

    def test_exited_child_and_bounded_wrong_argv_are_rejected(self):
        self.child.poll.return_value=1
        with self.assertRaisesRegex(RuntimeError,'exited'):
            PILOT.wait_child_identity(self.child,self.command)
        self.child.poll.return_value=None
        with patch.object(PILOT,'process',return_value=dict(pid=123,start_tick=456,argv=[''])),\
             patch.object(PILOT.time,'monotonic',side_effect=[0.,0.,.2]),patch.object(PILOT.time,'sleep'):
            with self.assertRaisesRegex(RuntimeError,'Timed out'):
                PILOT.wait_child_identity(self.child,self.command,timeout_seconds=.1)


if __name__=='__main__':unittest.main()
