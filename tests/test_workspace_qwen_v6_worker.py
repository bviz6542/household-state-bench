"""The explicit V6 entry must not silently execute the historical V5 world."""
import importlib.util
from pathlib import Path
import unittest

from household_state_bench.workspace_qwen_v5 import QwenWorkspaceV5World
from household_state_bench.workspace_qwen_v6 import QwenWorkspaceV6World
from household_state_bench.workspace_interdependent_v6 import InterdependentWorkspaceWorld


class V6WorkerBinding(unittest.TestCase):
    def setUp(self):
        p=Path(__file__).resolve().parents[1]/'scripts/run_workspace_qwen_v5.py'
        spec=importlib.util.spec_from_file_location('workspace_fixed_variant_worker',p)
        self.worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.worker)

    def test_entry_is_explicit_and_default_stays_v5(self):
        self.assertIs(self.worker.world_type(),QwenWorkspaceV5World)
        self.assertIs(self.worker.world_type('v6'),QwenWorkspaceV6World)
        with self.assertRaises(ValueError):self.worker.world_type('latest')

    def test_v6_rejects_legacy_or_mixed_plans_before_native_construction(self):
        self.worker.validate_variant({},'v5') # existing plans remain accepted
        p=dict(runtime_version='workspace_interdependent_anatomical_v6',
            controls=dict(version='workspace_interdependent_anatomical_v6'))
        self.worker.validate_variant(p,'v6')
        with self.assertRaisesRegex(ValueError,'V5 entry'):self.worker.validate_variant(p,'v5')
        with self.assertRaisesRegex(ValueError,'V5 entry'):
            self.worker.validate_variant(dict(controls=p['controls']),'v5')
        for bad in ({},dict(p,controls=dict(version='workspace_natural_carry_v5')),
                    dict(p,runtime_version='workspace_natural_carry_v5')):
            with self.assertRaises(ValueError):self.worker.validate_variant(bad,'v6')

    def test_only_controller_changes_from_the_qualified_native_world(self):
        for method in('advance_job','after_interval','schedule','make_pose',
                       'runtime_terminal','observation','capture_now','camera_clear'):
            self.assertIs(getattr(QwenWorkspaceV6World,method),getattr(InterdependentWorkspaceWorld,method))
        self.assertEqual(QwenWorkspaceV6World.PROFILE,InterdependentWorkspaceWorld.PROFILE)
        self.assertEqual(QwenWorkspaceV6World.PROTOCOL,InterdependentWorkspaceWorld.PROTOCOL)
        self.assertEqual(QwenWorkspaceV6World.WAIT_NATIVE_SECONDS,1.)


if __name__=='__main__':unittest.main()
