"""Same recorded native clock, new full-anatomy transverse target mapping."""
from .exercise_session_probe_v3 import ExerciseSessionDeadliftProbeV3
from .exercise_session_motion_v4 import NativeSessionRetargetV4, PROFILE


class ExerciseSessionDeadliftProbeV5(ExerciseSessionDeadliftProbeV3):
    def make_retarget(self, floor_zone='lift_zone'):
        w = self.w
        pose = NativeSessionRetargetV4(w.actor(1), self.timeline,
            w.layout['scene_transform_rows'], w.floor_heights[floor_zone],
            w.runtime['humanoid_urdf'])
        w.write('native_retarget_initial_metadata.json', pose.native_metadata)
        return pose

    def run_deadlift_probe(self):
        try:
            result = super().run_deadlift_probe()
            result.update(motion_profile=PROFILE, native_clock_adapter='RECORDED_SETTLE_V3',
                anatomical_target_mapping='RELATIVE_NATIVE_ANATOMY_AND_MARKERS')
            return result
        finally:
            self.w.write('active_motion_profile.json', dict(profile=PROFILE,
                native_clock_adapter='RECORDED_SETTLE_V3', full_task=False,
                inherited_stop_profile_tag='Base V2 stop file retains its historical class tag; this declaration and raw fit rows identify actual V4 mapping'))
