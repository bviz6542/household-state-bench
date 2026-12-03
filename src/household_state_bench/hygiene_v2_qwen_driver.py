"""Unmodified Qwen27B chooses the robot actions in the actual V2 care world.

Same native motions, transport guards, adaptive private human and terminal
measurements as the V2 reference. Only static mission/grammar, exact current
bird-human-robot PNGs and actual robot feedback enter the model request.
Imports create no native environment, model or HTTP request.
"""
from .hygiene_v2_native_driver import EveningCareNativeDriver, DriverBlocked
from .hygiene_v2_workflow import ContractError, WORKS
from .hygiene_v2_protocol import GRAMMAR, parse_action, prompt
from .hygiene_task_driver import model_sample

PROFILE = 'hygiene_evening_v2_qwen27b_v1'


def validate_model_controls(plan):
    if plan.get('model_driver_profile') != PROFILE or plan.get('training') is not False:
        raise ValueError('Explicit untrained V2 Qwen27B profile required')
    for key,low,high in (('model_choice_budget',1,64),('max_suffix_tokens',1,192),
                          ('model_wait_ticks',1,120)):
        value=plan.get(key)
        if type(value) is not int or not low<=value<=high:
            raise ValueError('Explicit bounded integer '+key+' required')
    from urllib.parse import urlparse
    endpoint=urlparse(plan.get('model_endpoint',''))
    if endpoint.scheme!='http' or endpoint.hostname not in ('127.0.0.1','localhost'):
        raise ValueError('Only the separately owned loopback Qwen server is permitted')
    if plan.get('output_repair') is not False or plan.get('hardmask') is not False:
        raise ValueError('Literal free-vocabulary output without repair/masking required')


class EveningCareQwenDriver(EveningCareNativeDriver):
    MODEL_MODE=True

    def __init__(self,world,*,garment=None):
        super().__init__(world,garment=garment)
        from .public_scene_qwen import PublicSceneQwenClient
        self.client=PublicSceneQwenClient(world.plan['model_endpoint'],world.out/'model_calls',
                                         max_tokens=world.plan['max_suffix_tokens'])
        self.model_decisions=[]
        self.model_budget_exhausted_tick=None

    def _wait_with_feedback(self,text,start,*,valid):
        yield from self.wait(self.w.plan['model_wait_ticks'])
        if valid:self.feedback(text,True,'Explicit model WAIT advanced actual native ticks',start)

    def _transport_with_feedback(self,text,start,item,target,job,event_start):
        yield from job
        # Only the unchanged native release ACK can make this a successful
        # model action. A stale queued intent ending normally is not success.
        released=any(row.get('kind')=='same_ID_release_ack' and row.get('actor')=='robot'
            and row.get('item')==item and row.get('native_id')==self.flow.native_ids[item]
            and row.get('region')==target for row in self.flow.events[event_start:])
        self.feedback(text,released,'Same-ID native release ACK at requested region' if released
                      else 'Current transport intent ended without matching native release ACK',start)

    def start_model_action(self,text):
        start=self.w.tick
        command=parse_action(text)
        if command=='WAIT':
            self.jobs[0]=self._wait_with_feedback(command,start,valid=True)
            self.actions[0]='WAIT';self.access[0]=dict(operation='WAIT')
            return
        action,item=command.split(' ',1)
        try:
            # This checks actual public preconditions, not private helpful-
            # action alternatives. Every static command remains selectable.
            event_start=len(self.flow.events)
            self.start_transport(0,action,item)
        except (ContractError,DriverBlocked) as error:
            self.feedback(command,False,str(error),start)
            self.jobs[0]=self._wait_with_feedback(command,start,valid=False)
            self.actions[0]='WAIT after rejected model command';self.access[0]=dict(operation='WAIT')
            return
        target=self.access[0]['target'];job=self.jobs[0]
        self.jobs[0]=self._transport_with_feedback(command,start,item,target,job,event_start)

    def schedule_robot(self):
        if 0 in self.jobs or 0 in self.spatial.clear_jobs:return
        if self.model_count>=self.w.plan['model_choice_budget']:
            if self.model_budget_exhausted_tick is None:self.model_budget_exhausted_tick=self.w.tick
            self.actions[0]='PASSIVE WAIT after model choice budget (not a model output)'
            return
        saved=self.w.out/'inputs'/('%06d'%self.w.tick)
        sample=model_sample(saved,self.w.out/'policy_inputs'/('%04d'%self.model_count))
        clock=float(self.w.sim.get_world_time());tick=self.w.tick
        result=self.client.choose(sample,self.own_feedback,
            dict(neutral_prompt=prompt(bed_rest_profile=self.w.plan.get('bed_rest_profile')),
                complete_static_grammar=list(GRAMMAR)))
        if self.w.tick!=tick or float(self.w.sim.get_world_time())!=clock:
            raise RuntimeError('Native state advanced during paused V2 Qwen request')
        self.model_count+=1
        self.model_decisions.append(dict(tick=tick,native_time_seconds=clock,result=result))
        self.w.write('model_action_timeline.json',self.model_decisions)
        if result['valid']:self.start_model_action(result['action'])
        else:
            self.feedback(result['raw_text'],False,'Not one literal complete static command',tick)
            self.jobs[0]=self._wait_with_feedback(result['raw_text'],tick,valid=False)
            self.actions[0]='WAIT after invalid model output';self.access[0]=dict(operation='WAIT')

    def terminal_snapshot(self):
        row=super().terminal_snapshot()
        row.update(model_calls=self.model_count,training_steps=0,
                   model_budget_exhausted_tick=self.model_budget_exhausted_tick)
        return row

    def preserve_evidence(self):
        super().preserve_evidence()
        self.w.write('model_action_timeline.json',self.model_decisions)
        self.w.write('policy_own_feedback.json',self.own_feedback)

    def run(self):
        try:
            while self.w.tick<self.budget:
                # Test current completion before issuing an unnecessary fresh
                # model command. Human behavior is exactly the reference's
                # adaptive current-state scheduler, never model-visible GT.
                if self.flow.completed==set(WORKS) and not self.jobs:
                    terminal=self.terminal_snapshot()
                    if terminal['current_terminal_verified']:
                        self.finished=True;break
                self.schedule();self.spatial.step_jobs()
                self.sync_held();self.w.step();self.sync_held()
                self.spatial.record_step()
                self.w.capture_frame(self.actions[0],self.phase or self.actions[1])
            terminal=self.terminal_snapshot()
            self.finished=bool(terminal['current_terminal_verified'])
            terminal['status']='CURRENT_TERMINAL_VERIFIED_PENDING_CLEANUP' if self.finished else 'MODEL_RESOURCE_BUDGET_INCOMPLETE'
            terminal['resource_budget_is_not_task_deadline']=True
            self.w._world.current_terminal_verified=bool(self.finished and terminal['current_terminal_verified'])
            self.w.write('native_v2_model_terminal.json',terminal)
            return terminal
        except BaseException as error:
            self.w.write('native_v2_model_error.json',dict(status='UNSCORED_RUNTIME_INTERRUPTION',
                error=repr(error),tick=self.w.tick,model_calls=self.model_count,training_steps=0))
            raise
        finally:self.preserve_evidence()
