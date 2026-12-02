"""One bounded 27B exercise pilot, reusing the R28 native primitives unchanged."""
from pathlib import Path

from .exercise_reference_v2 import (ExerciseReferenceV2, current_human_camera_target,
                                  human_observed_action)
from .exercise_recording_v2 import ExerciseRecorderV2, export_input, write_json
from .exercise_workflow_v2 import parse_action

GRAMMAR = ['SUPPLY_ITEM yoga_block', 'SUPPLY_ITEM hand_towel', 'RETURN_ITEM barbell',
           'RETURN_ITEM yoga_block', 'RETURN_ITEM hand_towel', 'WAIT']


class ChoiceBudgetExhausted(Exception):
    pass


class ExerciseQwenPilotV1(ExerciseReferenceV2):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.protocol=dict(self.protocol)
        self.protocol['neutral_prompt'] += ('\nPublic execution budget: at most48model decisions and240native seconds. '
            'WAIT advances10control ticks, about1native second. Invalid or currently rejected commands '
            'also consume that idle interval and receive execution feedback. Human activity advances '
            'during actual simulation intervals; model inference pauses the native world. '
            'A transport command executes its named navigation, grasp, carry and release until acknowledged.')

    def start_robot(self):
        """Model only: no reference candidates, recommended actions or masks."""
        if self.w.tick < self.next_decision_tick:
            return
        if self.qwen_client.count >= 48:
            raise ChoiceBudgetExhausted()
        target = (self.w.items['barbell'].translation if self.human_state == 'deadlift' else
                  current_human_camera_target(self.w.actor(1).base_pos,
                                              self.w.actor(1).ee_transform(0).translation))
        views = self.w.capture_now(target)
        current = dict(tick=self.w.tick, native_time_seconds=float(self.w.sim.get_world_time()),
            robot_action='WAIT', human_action=human_observed_action(self.human_state,self.human_job),
            current_objects=[dict(id=k, position=list(o.translation), held_by=self.w.holder(k))
                             for k,o in self.w.items.items() if k != 'yoga_mat'], captions=[])
        folder = self.w.out/'qwen_inputs'/('%04d_tick%06d' % (self.qwen_client.count+1,self.w.tick))
        meta = export_input(folder,views,current,self.protocol,font_path=self.w.font)
        meta['model_images'] = meta['selected_images']
        write_json(folder/'metadata.json',meta)
        self.w.write('pilot_progress.json',dict(stage='MODEL_REQUEST_IN_FLIGHT',tick=self.w.tick,
            native_seconds=float(self.w.sim.get_world_time()),saved_responses=self.qwen_client.count))
        answer = self.qwen_client.choose(folder,self.feedback[-8:],
                                        dict(self.protocol,complete_static_grammar=GRAMMAR))
        self.event('actual_qwen_output',**answer)
        if not answer['valid']:
            # Rejection advances a declared idle interval, not a repaired WAIT command.
            self.feedback.append(dict(action=answer['raw_text'],success=False,
                                      detail=answer['parse_error'],outcome='PARSE_REJECTED'))
            self.event('robot_parse_rejection',raw_text=answer['raw_text'],implicit_idle_ticks=10,
                       output_repaired=False)
            self.next_decision_tick=self.w.tick+10
            return
        action,key = parse_action(answer['action'])
        if action == 'WAIT':
            self.event('model_wait_accepted',command='WAIT',duration_ticks=10)
            self.feedback.append(dict(action='WAIT',success=True,outcome='WAIT_ADMITTED',
                                      start_tick=self.w.tick,end_tick=self.w.tick+10))
            self.next_decision_tick=self.w.tick+10
            return
        try:
            source=self.flow.private_audit()['objects'][key]['zone']
            destination=self.flow.claim_transport('robot',action,key)
        except Exception as error:
            self.feedback.append(dict(action=answer['action'],success=False,detail=str(error)))
            self.event('robot_current_rejection',command=answer['action'],reason=str(error),
                       implicit_idle_ticks=10,output_repaired=False)
            self.next_decision_tick=self.w.tick+10
            return
        self.robot_job=dict(action=action,key=key,source=source,target=destination,phase='approach',
            route=self.route(0,self.w.layout['robot_approaches'][source]),route_verified=True)
        self.event('robot_action_attempt',action=action,object_id=key,source=source,target=destination)

    def run(self):
        w=self.w;self.recorder=ExerciseRecorderV2(w,self.protocol)
        started=float(w.sim.get_world_time());stop='NATIVE_TIME_BUDGET';error=None
        try:
            self.record('initial')
            while float(w.sim.get_world_time())-started < self.max_seconds:
                w.step();self.flow.advance_clock(float(w.sim.get_world_time()))
                try:self.advance_robot()
                except ChoiceBudgetExhausted:
                    stop='MODEL_CHOICE_BUDGET';self.record('choice_budget_stop');break
                self.advance_human()
                self.record(self.sample_name);self.sample_name=None
                self.w.write('pilot_progress.json',dict(stage='CLOSED_LOOP_RUNNING',tick=w.tick,
                    native_seconds=float(w.sim.get_world_time()),saved_responses=self.qwen_client.count))
                if self.flow.terminal():stop='WORKFLOW_TERMINAL';break
            terminal=self.native_terminal()
            w.write('terminal_current_state.json',terminal)
            return dict(status='MODEL_TASK_SUCCESS' if terminal['pass'] else 'MODEL_BUDGET_INCOMPLETE',
                stop_reason=stop,native_current_terminal_pass=terminal['pass'],model_calls=self.qwen_client.count,
                actual_control_ticks=w.tick,native_seconds=float(w.sim.get_world_time()),
                model_runs=1,training=False,output_repaired=False,hardmask=False,
                reference_run=False,media_post_decode_review='PENDING')
        except BaseException as exc:
            error=repr(exc)
            try:w.write('terminal_current_state_at_error.json',self.native_terminal())
            except Exception as audit_error:w.write('terminal_audit_error.json',dict(error=repr(audit_error)))
            if self.recorder.previous_tick != w.tick:
                try:self.record('runtime_error_state')
                except Exception as capture_error:w.write('failure_capture_error.json',dict(error=repr(capture_error)))
            raise
        finally:
            self.recorder.close()
            for name,rows in [('exercise_motion_samples.json',self.motion_rows),
                ('next_work_motion_samples.json',self.work_rows),('barbell_sampled_sweep.json',self.transport_rows),
                ('native_routes.json',self.route_rows),('actual_events.json',w.events),
                ('private_workflow_audit.json',self.flow.private_audit()),('native_clock_samples.json',w.native_clock_samples)]:
                w.write(name,rows)
            if error:w.write('failure.json',dict(error=error,classification='INFRASTRUCTURE_OR_IMPLEMENTATION_ERROR',
                                                consumed_seed_preserved=True,retry=False))
