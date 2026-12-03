"""Bounded Qwen evaluation around the unchanged R19 native primitives.

Importing this module starts no simulator/model/process. The robot's model
interface remains the existing public three-view, static33-command interface.
Private progress is used only by the runner for stopping and offline evidence.
"""
import json
import math
from pathlib import Path

from .family_livingroom_inputs import LocalLivingroomQwen, load_protocol
from .family_qwen_policy import write_new

SCHEMA = 'family_livingroom_qwen_evaluation_v1'
PRIVATE_POLICY = 'private_priority_05'
MAX_DECISIONS = 64
DEFAULT_MAX_SECONDS = 1200.0
PASSIVE_ACTION = '__DECLARED_PASSIVE_TAIL_WAIT_NOT_MODEL__'


def validate_limits(max_decisions, max_seconds, passive_tail):
    if type(max_decisions) is not int or max_decisions != MAX_DECISIONS:
        raise ValueError('Freeze exactly64 actual model decisions')
    if (type(max_seconds) not in (int, float) or not math.isfinite(max_seconds)
            or not 120 <= max_seconds <= 1500):
        raise ValueError('ROOT must freeze one120..1500 native-second horizon before execution')
    if passive_tail is not True:
        raise ValueError('This version explicitly includes the declared passive tail')
    return float(max_seconds)


def evaluation_protocol(max_decisions, max_seconds):
    """Only add public evaluation limits; never accept a private-state argument."""
    validate_limits(max_decisions, max_seconds, True)
    protocol = load_protocol()
    protocol['neutral_prompt'] += (
        '\n\nPUBLIC EVALUATION LIMITS\nAt most %d model choices and %.6g native simulation seconds. '
        'After the model-choice budget, the runner advances literal one-second waits with the '
        'same human controller until the joint current goal or native time limit; these waits '
        'are not additional model choices. Inference pauses native simulation. Rejected or '
        'malformed outputs also cause a literal one-second wait. A successful WAIT ACK '
        'certifies elapsed waiting, not task progress or completion.' % (max_decisions, max_seconds))
    return protocol


class RecordedLivingroomQwen(LocalLivingroomQwen):
    """Retain the proven client and additionally receipt original suffix IDs."""
    def __init__(self, *args, **kwargs):
        self.http_inflight = False
        self.http_error = False
        self.completed_generation_http_responses = 0
        super().__init__(*args, **kwargs)

    def request(self, route, payload=None):
        generation = route == '/v1/chat/completions'
        if generation:
            if self.http_inflight or self.http_error:
                raise RuntimeError('No retry after an unresolved/failed model HTTP request')
            self.http_inflight = True
        try:
            result = super().request(route, payload)
        except BaseException:
            if generation:
                self.http_error = True
                # A client timeout does not prove the server finished. Keep the
                # conservative in-flight flag so ROOT cannot start another task.
            raise
        if generation:
            self.http_inflight = False
            self.completed_generation_http_responses += 1
        return result

    def choose(self, sample_dir, feedback, protocol):
        record = super().choose(sample_dir, feedback, protocol)
        sample = Path(sample_dir)
        response = json.loads((sample / 'inference_response.json').read_text(encoding='utf-8'))
        choice = response['choices'][0]
        ids = choice.get('token_ids')
        if (not isinstance(ids, list) or not 1 <= len(ids) <= 192
                or any(type(token) is not int or token < 0 for token in ids)
                or choice.get('finish_reason') not in ('stop', 'length')):
            raise ValueError('Original greedy suffix IDs/finish reason missing or invalid')
        write_new(sample / 'suffix_receipt.json', dict(
            schema='family_livingroom_original_suffix_receipt_v1',
            token_ids=ids, raw_text=record['raw_text'], finish_reason=choice['finish_reason'],
            source='Original saved server response, not re-tokenization or argmax verification',
            output_repaired=False, native_action_dispatched_by_receipt=False))
        return record


class EvaluationMixin:
    """Reuse R19 scheduling/physical methods; bound and label model decisions."""
    def __init__(self, world, private_policy, max_seconds, client,
                 max_decisions=MAX_DECISIONS, passive_tail=True):
        max_seconds = validate_limits(max_decisions, max_seconds, passive_tail)
        if private_policy != PRIVATE_POLICY:
            raise ValueError('This first current-version evaluation freezes R19 private05')
        super().__init__(world, private_policy, max_seconds)
        self.robot_client = client
        self.max_decisions = max_decisions
        self.protocol = evaluation_protocol(max_decisions, max_seconds)
        self.evaluation_stop_reason = None
        self.evaluation_current_native = None
        self.evaluation_goal_before_cleanup = False
        self.passive_tail_started_tick = None
        self.passive_tail_completed = []
        self.inference_wall_seconds = 0.0

    def _robot_choice(self):
        if self.model_requests >= self.max_decisions:
            if self.passive_tail_started_tick is None:
                self.passive_tail_started_tick = self.w.tick
                self.event('declared_passive_tail_started', model_requests=self.model_requests,
                           model_sample=False, human_policy_changed=False)
            self.jobs[0] = dict(kind='Wait', key='', phase='literal_wait', remaining=10,
                public_action=PASSIVE_ACTION, start_tick=self.w.tick,
                start_native_time=float(self.w.sim.get_world_time()),
                wait_outcome='WAIT_COMPLETED', wait_success=True,
                wait_detail='Declared budget tail; not a sampled model action')
            return None
        # The inherited method exports public-only actual images and checks
        # the paused native clock before dispatch. Its128 guard is unreachable.
        result = super()._robot_choice()
        if self.decisions:
            self.inference_wall_seconds += float(self.decisions[-1]['reply'].get('wall_seconds', 0.0))
        return result

    def feedback(self, action, outcome, success, start, detail):
        if action == PASSIVE_ACTION:
            row = dict(tick_start=int(start), tick_end=self.w.tick,
                       outcome=outcome, success=bool(success), model_sample=False,
                       action_source='DECLARED_PASSIVE_TAIL_NOT_MODEL')
            self.passive_tail_completed.append(row)
            self.w.write('passive_tail.json', self.passive_tail_completed)
            return
        return super().feedback(action, outcome, success, start, detail)

    def _current_goal(self):
        return self.flow.current_progress()['complete'] and not self.jobs

    def advance_evaluation_job(self, uid, job):
        """Preserve the historical dispatch unless a version explicitly opts in."""
        return (self.advance_human_work(job)
                if uid == 1 and job['kind'] in ('PackItem', 'FinishBag')
                else self.advance_transport(uid, job))

    def run(self):
        """R19 tick body unchanged; incomplete evaluation is a bounded outcome.

        Unlike reference.run(), a declared horizon without the goal is expected
        task incompletion. Primitive/FK/capture/API errors still propagate and
        are unscored runtime interruptions. No timeout triggers another request.
        """
        from .native_family_livingroom import actual_elapsed
        try:
            self.capture('initial')
            while (float(self.w.sim.get_world_time()) - self.native_start < self.max_seconds
                   and not self._current_goal()):
                self.schedule()
                for uid, job in list(self.jobs.items()):
                    if job['kind'] == 'Wait':
                        continue
                    done = self.advance_evaluation_job(uid, job)
                    if done:
                        if uid == 0:
                            self.feedback(job.get('public_action', job['kind'] + ' ' + job['key']),
                                'SUCCESS', True, job['start_tick'],
                                'Current same-ID native release and destination support ACK')
                        del self.jobs[uid]
                before = float(self.w.sim.get_world_time())
                self.w.sim.step_physics(self.w.dt)
                after = float(self.w.sim.get_world_time())
                elapsed = actual_elapsed(before, after)
                self.w.tick += 1
                self.event('actual_native_interval', before_seconds=before, after_seconds=after,
                           elapsed_native_seconds=elapsed, requested_seconds=self.w.dt)
                for uid, job in list(self.jobs.items()):
                    if job['kind'] == 'Wait':
                        job['remaining'] -= 1
                        if job['remaining'] == 0:
                            self.feedback(job.get('public_action', 'WAIT'), job['wait_outcome'],
                                          job['wait_success'], job['start_tick'], job['wait_detail'])
                            self.event('literal_robot_wait_completed', tick_start=job['start_tick'],
                                tick_end=self.w.tick, native_before_seconds=job['start_native_time'],
                                native_after_seconds=after, actual_native_seconds=after-job['start_native_time'],
                                outcome=job['wait_outcome'], model_action_repaired=False,
                                model_sample=job.get('public_action') != PASSIVE_ACTION)
                            del self.jobs[uid]
                    elif uid == 1 and job['kind'] in ('PackItem', 'FinishBag'):
                        if self.after_native_interval(job):
                            del self.jobs[uid]
                    else:
                        self.update_held(uid, job)
                self.capture()
                if self.w.tick % 10 == 0:
                    self.w.write('progress.json', dict(tick=self.w.tick, native_time_seconds=after,
                        private_progress=self.flow.current_progress(), model_requests=self.model_requests,
                        passive_tail_started_tick=self.passive_tail_started_tick))
            self.evaluation_current_native = self.native_final()
            self.w.write('evaluation_current_native_before_cleanup.json', self.evaluation_current_native)
            if self._current_goal():
                final = self.evaluation_current_native
                self.require(final['native_hands_empty'] and final['source_object_ids_preserved']
                    and all(row['floor_supported'] for row in final['bags'].values())
                    and all(final['exact_semantic_membership'].values())
                    and not final['bag_pair_overlaps'], 'Current native entrance/member/ID audit failed')
                self.terminal_native = final
                self.evaluation_goal_before_cleanup = True
                self.evaluation_stop_reason = 'CURRENT_TERMINAL'
                self.w.write('terminal_native_audit.json', final)
            else:
                self.evaluation_stop_reason = 'NATIVE_DEADLINE'
            self.capture('final', record=False)
            return self.evaluation_current_native
        except BaseException as failure:
            self.error = repr(failure)
            self.evaluation_stop_reason = 'RUNTIME_INTERRUPTION_UNSCORED'
            try:
                self.capture('failure_current', record=self.w.tick == self._last_captured_tick + 1)
            except BaseException as capture_error:
                self.event('failure_capture_error', error=repr(capture_error), primary_error=self.error)
            raise
        finally:
            self.write_result()

    def write_result(self):
        super().write_result()
        # The native reference result is retained separately, with its original
        # status conventions. This evaluation record carries the bounded outcome.
        success = self.evaluation_goal_before_cleanup and self.error is None
        classification = ('UNSCORED_RUNTIME_INTERRUPTION' if self.error else
                          'TASK_COMPLETE' if success else 'TASK_INCOMPLETE')
        self.w.write('evaluation_result.json', dict(schema=SCHEMA,
            classification=classification, success=success, error=self.error,
            stop_reason=self.evaluation_stop_reason, controller='QWEN27B',
            max_model_decisions=self.max_decisions, model_requests_attempted=self.model_requests,
            completed_model_responses=self.robot_client.completed_generation_http_responses,
            accepted_model_decisions=len(self.decisions),
            native_elapsed_seconds=float(self.w.sim.get_world_time())-self.native_start,
            max_native_seconds=self.max_seconds, tick=self.w.tick, frames=len(self.frame_records),
            private_current_progress=self.flow.current_progress(),
            pending_jobs_before_cleanup_not_goal=[] if success else list(self.jobs),
            passive_tail_started_tick=self.passive_tail_started_tick,
            passive_tail_completed_intervals=len(self.passive_tail_completed),
            completion_after_model_budget=self.passive_tail_started_tick is not None and success,
            inference_wall_seconds=self.inference_wall_seconds, native_time_paused_during_inference=True,
            terminal_requires_separate_owned_close=True, native_ready=False,
            model='Qwen/Qwen3.8-27B', revision='1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0',
            training=False, optimizer_steps=0, hardmask=False, output_repaired=False,
            private_future_in_model_input=False,
            known_unvalidated_branches='Human waiting-bag pickup and source-to-work body reach; preserve as unscored runtime interruptions, no automatic fallback or retry.'))


class EvaluationV21Mixin(EvaluationMixin):
    """Only the explicit V21 entry follows V21's non-transport standby walk."""
    def advance_evaluation_job(self, uid, job):
        if uid == 1 and job['kind'] == 'ReturnToWork':
            return self.advance_human_work_standby(job)
        return super().advance_evaluation_job(uid, job)


def native_driver_class(*, version='r19'):
    """Lazy import keeps CPU planning/tests independent of Habitat imports."""
    if version not in ('r19', 'v21'):
        raise ValueError('Explicit known Family evaluation version required')
    from .native_family_livingroom import LivingroomReference
    mixin = EvaluationV21Mixin if version == 'v21' else EvaluationMixin
    return type('FamilyLivingroomQwenEvaluation', (mixin, LivingroomReference), {})
