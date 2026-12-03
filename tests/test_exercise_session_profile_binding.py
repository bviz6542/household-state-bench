"""Selected motion identity gates before work fitting, without native SDK."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from household_state_bench.exercise_session_runtime_v2 import ExerciseSessionRuntimeV2
from household_state_bench.exercise_session_qwen_v3 import ExerciseSessionRuntimeV3
from household_state_bench.exercise_session_motion_v5 import NativeSessionRetargetV5, PROFILE as V5
from household_state_bench.exercise_session_motion_v6 import NativeSessionRetargetV6, PROFILE as V6


def pose(cls, profile):
    value = object.__new__(cls)
    value.profile = profile
    value.native_metadata = dict(motion_profile=profile)
    return value


class ProfileBinding(unittest.TestCase):
    def test_old_runtime_keeps_v5_and_rejects_v6_even_with_forged_old_string(self):
        runtime = object.__new__(ExerciseSessionRuntimeV2)
        self.assertEqual(runtime.validate_session_pose_profile(pose(NativeSessionRetargetV5, V5)), V5)
        for profile in (V6, V5):
            with self.subTest(profile=profile), self.assertRaisesRegex(RuntimeError, "explicitly selected"):
                runtime.validate_session_pose_profile(pose(NativeSessionRetargetV6, profile))

    def test_selected_new_runtime_requires_exact_v6_type_profile_and_metadata(self):
        runtime = object.__new__(ExerciseSessionRuntimeV3)
        self.assertEqual(runtime.validate_session_pose_profile(pose(NativeSessionRetargetV6, V6)), V6)
        for value in (pose(NativeSessionRetargetV5, V5), pose(NativeSessionRetargetV6, "unknown")):
            with self.assertRaisesRegex(RuntimeError, "explicitly selected"):
                runtime.validate_session_pose_profile(value)
        value = pose(NativeSessionRetargetV6, V6)
        value.native_metadata["motion_profile"] = V5
        with self.assertRaisesRegex(RuntimeError, "explicitly selected"):
            runtime.validate_session_pose_profile(value)

    def test_work_setup_rejects_unknown_profile_before_any_fit_or_work_ack(self):
        runtime = object.__new__(ExerciseSessionRuntimeV3)
        runtime.w = SimpleNamespace(grasp=lambda uid: SimpleNamespace(is_grasped=False),
            stand=Mock(), write=Mock())
        runtime.session_pose = Mock(return_value=pose(NativeSessionRetargetV6, "unknown"))
        runtime._fit_work_pose = Mock()
        runtime.flow = SimpleNamespace(begin_recovery=Mock())
        with self.assertRaisesRegex(RuntimeError, "explicitly selected"):
            runtime._work_setup(dict(work_kind="Rest", key=None))
        runtime._fit_work_pose.assert_not_called()
        runtime.flow.begin_recovery.assert_not_called()
        runtime.w.write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
