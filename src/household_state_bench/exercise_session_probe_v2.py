"""One real, uncut native deadlift check of the new transverse motion frame."""
from .exercise_all_heading_runtime_v9 import ExerciseAllHeadingRuntimeV9
from .exercise_recording_v2 import ExerciseRecorderV2
from .exercise_session_motion_v2 import NativeSessionRetargetV2, PROFILE


class ExerciseSessionDeadliftProbeV2(ExerciseAllHeadingRuntimeV9):
    def make_retarget(self, floor_zone='lift_zone'):
        w = self.w
        return NativeSessionRetargetV2(w.actor(1), self.timeline,
            w.layout['scene_transform_rows'], w.floor_heights[floor_zone],
            w.runtime['humanoid_urdf'])

    def run_deadlift_probe(self):
        w = self.w
        self.recorder = ExerciseRecorderV2(w, self.protocol)
        error = None
        try:
            self.record('initial')
            self.begin_set()
            while w.tick < 190:
                self.advance_deadlift()
                w.step()
                self.record('deadlift')
                if 'DeadliftSet' in self.flow.private_audit()['completed']:
                    break
            self.require(len(self.motion_rows) == 169, 'Incomplete original three-repetition motion')
            self.require(all(x['native_pose_verified'] for x in self.motion_rows),
                         'New transverse-frame pose gate failed')
            self.require(w.hands_empty(), 'Deadlift completion left a native held object')
            self.require(w.supported('barbell', 'lift_zone')['verified'],
                         'Final same-ID barbell release lacks current support')
            return dict(status='DEADLIFT_TRANSVERSE_MOTION_NATIVE_PASS', motion_profile=PROFILE,
                original_source_samples=169, repetitions=3, model_calls=0, training=False,
                both_hands_empty=True, full_task=False,
                native_tick=w.tick, native_seconds=float(w.sim.get_world_time()),
                other_exercises_and_new_layout_not_attempted=True)
        except BaseException as exc:
            error = repr(exc)
            try:
                capture = w.capture_now()
                folder = w.out/'failed_pose_same_tick'
                folder.mkdir()
                for name in ('bird', 'human', 'robot'):
                    capture['frames'][name].save(folder/(name+'.png'))
                w.write('failed_pose_same_tick/metadata.json', dict(tick=w.tick,
                    native_seconds=float(w.sim.get_world_time()), error=error,
                    actual_joints=list(w.actor(1).sim_obj.joint_positions),
                    actual_base=w.matrix_rows(w.actor(1).base_transformation),
                    actual_root=w.matrix_rows(w.actor(1).sim_obj.transformation),
                    actual_yaw=float(w.actor(1).base_rot),
                    last_motion_fit=None if self.retarget is None or not self.retarget.history else self.retarget.history[-1],
                    appended_to_continuous_movie=False,
                    scope='Current rejected pose, without stepping or repairing the simulation'))
            except BaseException as capture_error:
                w.write('failed_pose_capture_error.json', dict(error=repr(capture_error)))
            if self.recorder.previous_tick != w.tick:
                try:
                    self.record('motion_probe_error')
                except BaseException as capture_error:
                    w.write('failure_capture_error.json', dict(error=repr(capture_error)))
            raise
        finally:
            self.recorder.close()
            for name, rows in [('actual_events.json', w.events),
                ('exercise_motion_samples.json', self.motion_rows),
                ('native_clock_samples.json', w.native_clock_samples),
                ('private_workflow_audit.json', self.flow.private_audit())]:
                w.write(name, rows)
            w.write('motion_probe_stop.json', dict(error=error, model_calls=0,
                full_task=False, motion_profile=PROFILE,
                actual_motion_rows=len(self.motion_rows), both_hands_empty=w.hands_empty()))
