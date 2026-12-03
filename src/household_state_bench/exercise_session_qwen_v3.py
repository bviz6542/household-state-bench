"""Latest session reference and unmodified27B loop on the same native mechanics.

V6 changes the deadlift elbow target only. All original native acceptance gates,
same-ID manipulations, private human policy and whole-session goals remain.
Import is CPU-only. The operator supplies the live world and owned HTTP client.
"""
import hashlib

from .exercise_reference_v2 import current_human_camera_target
from .exercise_session_motion_v6 import NativeSessionRetargetV6
from .exercise_session_recording_v2 import SessionRecorderV2, export_session_input
from .exercise_session_runtime_v2 import ExerciseSessionRuntimeV2, CurrentRouteBlocked
from .exercise_session_workflow_v2 import ExerciseSessionError, STATIC_ACTIONS


class ExerciseSessionRuntimeV3(ExerciseSessionRuntimeV2):
    session_retarget_class = NativeSessionRetargetV6

    def sweep(self, key, before, after, uid, departure_zone=None, landing_zone=None):
        try:
            return super().sweep(key, before, after, uid, departure_zone=departure_zone, landing_zone=landing_zone)
        except BaseException:
            # Preserve the original guard/exception. Read-only diagnosis is
            # attached only to the actual current blocking event, never used
            # to ignore a collider, change a pose or replace a failed route.
            blocked = self.w.events[-1] if self.w.events else {}
            if blocked.get('event') == 'bar_sweep_blocked' and blocked.get('tick') == self.w.tick:
                try:
                    from .native_scene_identity import capture_native_scene_identity
                    ids = [row['id'] for row in blocked['hits']]
                    snapshot = capture_native_scene_identity(self.w.sim, self.w.mn, self.w.np,
                        actor_objects={actor: self.w.actor(actor).sim_obj for actor in (0, 1)},
                        requested_ids=ids, tick=self.w.tick)
                    self.w.write('bar_sweep_blocking_scene_identity.json', dict(snapshot, blocking_event=blocked))
                except BaseException as diagnostic_error:
                    try:
                        self.w.write('bar_sweep_identity_capture_error.json', dict(error=repr(diagnostic_error),
                            original_blocking_event=blocked, original_guard_not_overridden=True))
                    except BaseException:
                        pass  # Diagnostic I/O must never replace the original safety exception.
            raise


class ExerciseSessionQwenV3(ExerciseSessionRuntimeV3):
    """Full static11 commands, three current views and actual own feedback only."""
    def __init__(self, world, client, *, private_policy="strength_then_yoga",
                 max_seconds=600., max_choices=64, idle_ticks=10):
        if type(max_choices) is not int or not 1 <= max_choices <= 64 or idle_ticks != 10:
            raise ValueError("At most64 actual choices and the declared10tick idle required")
        super().__init__(world, private_policy=private_policy, allocation="shared", max_seconds=max_seconds)
        self.robot_policy, self.qwen_client = "qwen", client
        self.max_choices, self.idle_ticks, self.pending_wait = max_choices, idle_ticks, None
        self.budget_tail_started = False
        self.protocol = dict(self.protocol)
        self.protocol["neutral_prompt"] += (
            "\nPublic execution budget: at most%d model decisions and %.0f native seconds. "
            "WAIT advances10 control ticks, about1 native second. Invalid or rejected commands "
            "consume the same idle interval. Inference pauses the native world. Transport "
            "executes navigation, grasp, carry and release before another model decision."
            % (max_choices, max_seconds))
        self.protocol["neutral_prompt_sha256"] = hashlib.sha256(
            self.protocol["neutral_prompt"].encode("utf-8")).hexdigest()
        if tuple(self.protocol["complete_static_grammar"]) != STATIC_ACTIONS:
            raise ValueError("All eleven static commands must remain available")

    def _feedback(self, action, success, outcome, **fields):
        row = dict(action=action, success=success, outcome=outcome, **fields)
        self.feedback.append(row)
        self._write_row("model_own_feedback.jsonl", row)
        return row

    def start_robot(self):
        w = self.w
        if self.pending_wait is not None:
            if w.tick < self.pending_wait["end_tick"]:
                return False
            row, self.pending_wait = self.pending_wait, None
            self._feedback("WAIT", True, "WAIT_COMPLETED", **row)
            self.event("model_wait_completed", **row)
        if w.tick < self.next_decision_tick:
            return False
        if self.qwen_client.count >= self.max_choices:
            if not self.budget_tail_started:
                self.event("model_choice_budget_tail_started", actual_model_calls=self.qwen_client.count,
                           passive_tail_not_model_generation=True)
                self.budget_tail_started = True
            return False
        if self.human_job is not None and self.human_job["kind"] == "session_work":
            target = self.human_work_camera_target()
        else:
            target = current_human_camera_target(w.actor(1).base_pos, w.actor(1).ee_transform(0).translation)
        views = w.capture_now(target)
        tick, clock = w.tick, self._clock()
        folder = w.out/"qwen_inputs"/("%04d_tick%06d" % (self.qwen_client.count+1, tick))
        export_session_input(folder, views, dict(tick=tick, native_time_seconds=clock), self.protocol,
            logical_keys=w.logical_keys, fixture_keys=w.fixture_keys, font_path=w.font)
        w.write("pilot_progress.json", dict(stage="MODEL_REQUEST_IN_FLIGHT", tick=tick,
            native_seconds=clock, saved_responses=self.qwen_client.count))
        answer = self.qwen_client.choose(folder, self.feedback[-8:], self.protocol)
        self.require(w.tick == tick and abs(self._clock()-clock) <= 1e-9,
                     "Native world advanced during the synchronous model request")
        self.event("actual_qwen_output", **answer)
        self._write_row("model_decisions.jsonl", dict(answer, tick=tick, native_seconds=clock))
        if not answer["valid"]:
            self._feedback(answer["raw_text"], False, "PARSE_REJECTED", start_tick=tick, end_tick=tick,
                           detail=answer["parse_error"])
            self.next_decision_tick = tick+self.idle_ticks
            return False
        command = answer["action"]
        if command == "WAIT":
            self.pending_wait = dict(start_tick=tick, end_tick=tick+self.idle_ticks)
            self.event("model_wait_started", **self.pending_wait)
            return False
        try:
            started = self._start_transport("robot", command)
        except (ExerciseSessionError, CurrentRouteBlocked) as error:
            self._feedback(command, False, "PRECONDITION_REJECTED", start_tick=tick, end_tick=tick,
                           detail=str(error))
            self.next_decision_tick = tick+self.idle_ticks
            return False
        if started:
            self.robot_job["model_start_tick"] = tick
        return started

    def finish_robot_release(self, job):
        command, tick = job["action"]+" "+job["key"], job["model_start_tick"]
        super().finish_robot_release(job)
        self._feedback(command, True, "EXECUTED", start_tick=tick, end_tick=self.w.tick,
                       detail="Same-ID native grasp/release and current declared support acknowledged")

    def run_session(self):
        w = self.w
        self.require(w.tick == 0 and w.hands_empty(), "Validated empty-handed tick0 required")
        self.recorder = SessionRecorderV2(w, self.protocol)
        start, error, terminal = self._clock(), None, None
        try:
            self.record("initial")
            while self._clock()-start < self.max_seconds:
                w.step()
                self.flow.advance_clock(self._clock())
                self.advance_human()
                self.advance_robot()
                self.record(self.sample_name)
                self.sample_name = None
                w.write("pilot_progress.json", dict(stage="CLOSED_LOOP_RUNNING", tick=w.tick,
                    native_seconds=self._clock(), saved_responses=self.qwen_client.count,
                    passive_tail=self.budget_tail_started))
                if self.flow.terminal():
                    terminal = self.native_terminal()
                    if terminal["pass_current"]:
                        break
            terminal = terminal or self.native_terminal()
            w.write("terminal_current_state.json", terminal)
            return dict(status="MODEL_TASK_SUCCESS" if terminal["pass_current"] else "MODEL_BUDGET_INCOMPLETE",
                current_native_terminal_pass=terminal["pass_current"], model_calls=self.qwen_client.count,
                actual_control_ticks=w.tick, native_seconds=self._clock(), reference_run=False,
                stop_reason="CURRENT_TERMINAL" if terminal["pass_current"] else "NATIVE_TIME_BUDGET",
                model_choice_budget_exhausted=self.qwen_client.count >= self.max_choices,
                pending_model_wait=self.pending_wait, passive_tail_not_model_generation=True,
                output_repaired=False, hardmask=False, training=False)
        except BaseException as exc:
            error = repr(exc)
            if self.recorder.previous_tick != w.tick:
                try:
                    self.record("actual_failure")
                except BaseException as capture:
                    w.write("failure_capture_error.json", dict(error=repr(capture)))
            raise
        finally:
            try:
                self.recorder.close()
            finally:
                self._flush(error)

    run = run_session
