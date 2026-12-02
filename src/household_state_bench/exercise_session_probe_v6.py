"""Same recorded native clock, new full-anatomy transverse target mapping."""
from .exercise_session_probe_v3 import ExerciseSessionDeadliftProbeV3
from .exercise_session_motion_v5 import NativeSessionRetargetV5, PROFILE


class ExerciseSessionDeadliftProbeV6(ExerciseSessionDeadliftProbeV3):
    def make_retarget(self, floor_zone='lift_zone'):
        w = self.w
        pose = NativeSessionRetargetV5(w.actor(1), self.timeline,
            w.layout['scene_transform_rows'], w.floor_heights[floor_zone],
            w.runtime['humanoid_urdf'])
        w.write('native_retarget_initial_metadata.json', pose.native_metadata)
        return pose

    def run_deadlift_probe(self):
        try:
            result = super().run_deadlift_probe()
            result.update(motion_profile=PROFILE, native_clock_adapter='RECORDED_SETTLE_V3',
                anatomical_target_mapping='PARENT_AWARE_NATIVE_EDGES_AND_SOURCE_ELBOW_HINT')
            return result
        finally:
            self.w.write('active_motion_profile.json', dict(profile=PROFILE,
                native_clock_adapter='RECORDED_SETTLE_V3', full_task=False,
                inherited_stop_profile_tag='Base V2 stop file retains its historical class tag; this declaration and raw fit rows identify actual V5 mapping'))
