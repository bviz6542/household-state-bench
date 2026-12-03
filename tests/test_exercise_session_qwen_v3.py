"""New-session model boundary contracts, no Habitat/model construction."""
import json
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from household_state_bench.exercise_session_qwen_v3 import ExerciseSessionQwenV3, ExerciseSessionRuntimeV3
from household_state_bench.exercise_session_motion_v6 import NativeSessionRetargetV6
from household_state_bench.exercise_session_workflow_v2 import ExerciseSessionError


class ModelBoundary(unittest.TestCase):
    def runtime(self, folder, answer=None):
        runtime = object.__new__(ExerciseSessionQwenV3)
        runtime.w = SimpleNamespace(tick=10, out=Path(folder), logical_keys=("barbell",),
            fixture_keys=(), font=None, actor=lambda uid: SimpleNamespace(base_pos=[0, 0, 0],
                ee_transform=lambda index: SimpleNamespace(translation=[0, 1, 0])),
            capture_now=Mock(return_value={}), write=Mock())
        runtime.qwen_client = SimpleNamespace(count=0, choose=Mock(return_value=answer))
        runtime.max_choices, runtime.idle_ticks = 64, 10
        runtime.pending_wait, runtime.budget_tail_started = None, False
        runtime.next_decision_tick, runtime.human_job, runtime.robot_job = 0, None, None
        runtime.protocol = dict(neutral_prompt="static public mission", complete_static_grammar=["WAIT"])
        runtime.feedback = [dict(action="WAIT", success=True)]*12
        runtime._clock = lambda: float(runtime.w.tick)/10
        runtime.event, runtime._write_row = Mock(), Mock()
        return runtime

    def test_reference_and_model_use_same_v6_without_relaxing_gates(self):
        self.assertIs(ExerciseSessionRuntimeV3.session_retarget_class, NativeSessionRetargetV6)
        self.assertTrue(issubclass(ExerciseSessionQwenV3, ExerciseSessionRuntimeV3))

    def test_wait_ack_follows_actual_idle_not_admission(self):
        with nullcontext("CPU_MEMORY_ONLY") as folder:
            runtime = self.runtime(folder, dict(valid=True, action="WAIT", raw_text="WAIT"))
            with patch("household_state_bench.exercise_session_qwen_v3.export_session_input"):
                runtime.start_robot()
                self.assertEqual(len(runtime.feedback), 12)
                self.assertEqual(runtime.pending_wait, dict(start_tick=10, end_tick=20))
                runtime.w.tick = 19
                runtime.start_robot()
                self.assertEqual(runtime.qwen_client.choose.call_count, 1)
                runtime.w.tick = 20
                runtime.qwen_client.count = 64
                runtime.start_robot()
                self.assertEqual(runtime.feedback[-1], dict(action="WAIT", success=True,
                    outcome="WAIT_COMPLETED", start_tick=10, end_tick=20))
                self.assertTrue(runtime.budget_tail_started)

    def test_only_actual_last8_and_no_reference_helpful_candidates(self):
        with nullcontext("CPU_MEMORY_ONLY") as folder:
            runtime = self.runtime(folder, dict(valid=True, action="SUPPLY_ITEM barbell", raw_text="SUPPLY_ITEM barbell"))
            runtime._ordered_transport_choices = Mock(side_effect=AssertionError("private helpful set used"))
            runtime._start_transport = Mock(side_effect=ExerciseSessionError("item currently in use"))
            with patch("household_state_bench.exercise_session_qwen_v3.export_session_input") as export:
                self.assertFalse(runtime.start_robot())
            args = runtime.qwen_client.choose.call_args.args
            self.assertEqual(len(args[1]), 8)
            self.assertEqual(args[2], runtime.protocol)
            self.assertEqual(export.call_args.args[2], dict(tick=10, native_time_seconds=1.))
            runtime._ordered_transport_choices.assert_not_called()
            self.assertEqual(runtime.feedback[-1]["outcome"], "PRECONDITION_REJECTED")
            self.assertEqual(runtime.next_decision_tick, 20)

    def test_parse_failure_has_no_motor_fallback_and_http_error_propagates(self):
        with nullcontext("CPU_MEMORY_ONLY") as folder:
            runtime = self.runtime(folder, dict(valid=False, raw_text="I will help", parse_error="NOT_ONE_STATIC_COMMAND"))
            runtime._start_transport = Mock()
            with patch("household_state_bench.exercise_session_qwen_v3.export_session_input"):
                runtime.start_robot()
                runtime._start_transport.assert_not_called()
                self.assertEqual(runtime.feedback[-1]["action"], "I will help")
                runtime.w.tick = 20
                runtime.qwen_client.choose.side_effect = TimeoutError("pending request")
                with self.assertRaises(TimeoutError):
                    runtime.start_robot()
            self.assertFalse(runtime.feedback[-1]["success"])

    def test_success_comes_only_after_native_release_superclass_returns(self):
        with nullcontext("CPU_MEMORY_ONLY") as folder:
            runtime = self.runtime(folder)
            job = dict(action="RETURN_ITEM", key="barbell", model_start_tick=5)
            from household_state_bench.exercise_session_runtime_v2 import ExerciseSessionRuntimeV2
            with patch.object(ExerciseSessionRuntimeV2, "finish_robot_release", side_effect=RuntimeError("unsupported release")):
                with self.assertRaises(RuntimeError):
                    runtime.finish_robot_release(job)
            self.assertEqual(len(runtime.feedback), 12)
            with patch.object(ExerciseSessionRuntimeV2, "finish_robot_release"):
                runtime.finish_robot_release(job)
            self.assertEqual(runtime.feedback[-1]["outcome"], "EXECUTED")
            self.assertEqual(runtime.feedback[-1]["end_tick"], 10)


if __name__ == "__main__":
    unittest.main()
