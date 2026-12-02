"""New adapter condition: preserve the native deadlift clock's starting phase."""
from .exercise_session_probe_v2 import ExerciseSessionDeadliftProbeV2


class ExerciseSessionDeadliftProbeV3(ExerciseSessionDeadliftProbeV2):
    def begin_set(self):
        # The retained scheduler starts work on the first measured native tick
        # (.096), then sees .104/.096 intervals. Starting it at native zero
        # instead saw .096 first and crossed two required sample boundaries.
        # Record the real initial settle interval; do not invent a timestamp,
        # skip a source sample, or shift the source's 16.8-second work clock.
        self.require(self.w.tick == 0 and self.recorder.previous_tick == 0,
                     'One original-initial-state clock settle required')
        before = float(self.w.sim.get_world_time())
        self.w.step()
        self.event('motion_clock_settle_before_work', before_native_seconds=before,
            actual_elapsed=float(self.w.sim.get_world_time())-before,
            counts_as_exercise=False, model_request=False)
        self.record('motion_ready_settle')
        return super().begin_set()
