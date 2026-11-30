"""Actual Qwen robot decisions with the same native human/skill implementation.

Only human scheduling reads the private human policy. Model requests contain
three exported current camera views, static mission and own past execution ACKs.
The complete action grammar is never filtered by hidden state. Native time is
paused while HTTP inference runs; wall latency is recorded separately.
"""
import json
import math

from .native_family_reference import FamilyReference


class DecisionLimitReached(RuntimeError):
    pass


def select_public_protocol(condition, requested=None):
    """Preserve V2/V3 defaults; V4 image-only and V5 joint controls are explicit."""
    version=requested if requested is not None else('v3'if condition=='native_state_diagnostic'else'v2')
    allowed={'v2':{'identity_captioned','raw_vision','current_caption'},
             'v3':{'native_state_diagnostic'},'v4':{'identity_captioned'},'v5':{'native_state_diagnostic'}}
    if version not in allowed or condition not in allowed[version]:
        raise ValueError('Unsupported protocol/condition pair: '+str(version)+' / '+str(condition))
    return version


def add_public_region_anchors(capture, world):
    """Add only fixed public geometry anchors; never read human/FSM state."""
    from .family_visualization import project_world
    pack,ready=world.centers['work'],world.centers['completed']
    entries=list(world.entry_centers.values())
    if not entries:raise ValueError('Declared public entrance geometry is missing')
    points={'pack_station':[float(pack[0]),float(world.tops['work'])+.02,float(pack[2])],
            'ready_station':[float(ready[0]),float(world.tops['completed'])+.02,float(ready[2])],
            'entrance':[sum(float(p[0])for p in entries)/len(entries),
                        sum(float(y)for y in world.entry_floor_y.values())/len(world.entry_floor_y)+.02,
                        sum(float(p[1])for p in entries)/len(entries)]}
    result=dict(capture)
    labels=[dict(row)for row in capture.get('projected_labels',[])if row.get('key')not in points]
    for key,point in points.items():
        labels.append(dict(key=key,label=key,world_point=point,**project_world(point,capture['cameras']['bird'])))
    result['projected_labels']=labels
    return result


def export_decision_input(sample, capture, current, world, *, condition, protocol_version,
                          frame_provenance=None, font_path=None):
    """Export the real input and keep diagnostic provenance in a sidecar.

    The exporter receives only its existing camera/source/ACK provenance keys.
    Full native-assistance provenance is saved after that validation succeeds,
    before any caller can send an HTTP request. It is not model prompt content.
    """
    from pathlib import Path
    from .family_visualization import export_model_input_sample
    prepared=dict(current)
    assistance=None
    if condition=='native_state_diagnostic':
        from .family_observable_state import native_current_state_facts
        assistance=native_current_state_facts(world)
        prepared['current_objects']=assistance['current_objects']
        prepared['captions']=list(current.get('captions',[]))+[
            'PRIVILEGED CURRENT-STATE DIAGNOSTIC: native measurements, not vision predictions; no future human plan.']
    receipt=export_model_input_sample(sample,capture,prepared,condition=condition,font_path=font_path,
        protocol_version=protocol_version,frame_provenance=frame_provenance)
    if assistance is not None:
        with (Path(sample)/'native_state_provenance.json').open('x',encoding='utf-8')as stream:
            json.dump(assistance['provenance'],stream,indent=2,ensure_ascii=False,allow_nan=False)
            stream.write('\n')
    return receipt


class FamilyQwenEvaluation(FamilyReference):
    def __init__(self, world, client, private_policy, max_seconds, *, condition='identity_captioned',
                 max_decisions=64, wait_seconds=1., protocol_version=None):
        self.protocol_version=select_public_protocol(condition,protocol_version)
        super().__init__(world, private_policy, max_seconds)
        from .family_visualization import load_inference_protocol
        self.client, self.protocol, self.condition = client, load_inference_protocol(version=self.protocol_version), condition
        if condition not in self.protocol['conditions']:raise ValueError('Unknown public observation condition')
        self.max_decisions, self.wait_seconds = int(max_decisions), float(wait_seconds)
        if self.max_decisions<1 or not 0<self.wait_seconds<=10:raise ValueError('Invalid evaluation budget')
        self.decisions, self.feedback, self.pending_feedback = [], [], None
        self.request_attempts = 0
        self.analysis_contexts = []
        self.next_decision_tick, self.robot_wait = 0, None

    def add_feedback(self, action, outcome, success, start_tick, detail):
        row=dict(action=action,outcome=outcome,success=bool(success),tick_start=int(start_tick),
                 tick_end=int(self.w.tick),detail=detail)
        self.feedback.append(row)
        self.event('qwen_execution_feedback',**row)
        self.w.write('robot_feedback.json',self.feedback)

    def public_current(self):
        # Current_caption deliberately avoids exposing a controller's intended
        # target while the human merely approaches it. Held IDs are actual native
        # ownership, and packing identifies only an ongoing visible work motion.
        human='moving or idle'
        gm=self.w.grasp(1)
        if gm.is_grasped:
            names=[k for k,obj in self.w.items.items()if int(obj.object_id)==int(gm.snap_idx)]
            if len(names)==1:
                human=('packing ' if self.jobs.get(1,{}).get('kind')=='PackItem' else 'carrying ')+names[0]
        return dict(tick=int(self.w.tick),native_time_seconds=float(self.w.sim.get_world_time()),
                    frame_id=int(self.w.frames),ack_id=len(self.events),
                    robot_action=self.action(0),human_action=human,
                    captions=['Qwen robot decisions; native kinematic transport and authored human motions.',
                              'Closed-bag contents are a semantic packing abstraction.'],current_objects=[])

    def decide_robot(self):
        w=self.w
        if len(self.decisions)>=self.max_decisions:raise DecisionLimitReached('Declared model decision budget exhausted')
        analysis=self.immediate_help_context()
        sample=w.out/'decisions'/('%04d'%len(self.decisions))
        before=float(w.sim.get_world_time())
        capture=add_public_region_anchors(w.capture_now(self.work_target),w)
        current=self.public_current()
        provenance={'source_run_id':w.out.name,'source_frame_id':w.frames,
                    'camera_metadata':capture['cameras'],'ack_record_path':'robot_feedback.json'}
        export_decision_input(sample,capture,current,w,condition=self.condition,font_path=w.font,
            protocol_version=self.protocol_version,frame_provenance=provenance)
        self.request_attempts+=1
        record=self.client.choose(sample,self.feedback,self.protocol)
        self.require(float(w.sim.get_world_time())==before,'Native clock advanced during paused inference')
        record.update(decision_index=len(self.decisions),tick=w.tick,native_time_seconds=before,
                      native_clock_paused_during_inference=True,sample=str(sample.relative_to(w.out)))
        self.decisions.append(record)
        analysis['decision_index']=len(self.decisions)-1
        analysis['chosen_action']=record['action']
        self.analysis_contexts.append(analysis)
        private=w.out/'private_analysis';private.mkdir(exist_ok=True)
        w.write('private_analysis/decision_contexts.json',self.analysis_contexts)
        w.write('model_decisions.json',self.decisions)
        self.event('qwen_decision_received',decision_index=len(self.decisions)-1,
                   action=record['action'],parse_error=record['parse_error'],wall_seconds=record['wall_seconds'])
        action=record['action']
        if action is None:
            self.add_feedback(record['raw_text'][:1000],'INVALID_OUTPUT',False,w.tick,record['parse_error'])
            self.next_decision_tick=w.tick+max(1,math.ceil(self.wait_seconds/w.dt))
            return
        text,verb,key=action['text'],action['verb'],action['object_id']
        if verb=='WAIT':
            self.robot_wait=dict(action=text,start_tick=w.tick)
            self.next_decision_tick=w.tick+max(1,math.ceil(self.wait_seconds/w.dt))
            self.event('qwen_wait_started',duration_seconds=self.wait_seconds)
            return
        from .family_workflow import WorkflowError
        purpose={'SUPPLY_ITEM':'SupplyItem','RETURN_ITEM':'ReturnItem','DELIVER_READY_BAG':'DeliverBag'}[verb]
        try:
            slot=None
            if purpose=='SupplyItem':
                if None not in w.input_slots:raise WorkflowError('Input table is full')
                slot=w.input_slots.index(None)
            self.start_transport(purpose,key,slot)
        except WorkflowError as error:
            self.add_feedback(text,'REJECTED_PRECONDITION',False,w.tick,str(error))
            self.next_decision_tick=w.tick+max(1,math.ceil(self.wait_seconds/w.dt))
            return
        self.pending_feedback=dict(action=text,start_tick=w.tick)

    def immediate_help_context(self):
        """Privileged analysis ONLY; never an argument to the HTTP policy.

        This set covers immediate active-bag help, not every reasonable proactive
        forecast. An action outside it is not automatically called wrong.
        """
        bag=self.flow._active_bag
        ready=[b for b in self.members if b in self.finished and b not in self.delivered]
        supplies=[]
        if bag is not None and None in self.w.input_slots:
            for item in self.members[bag]:
                obj=self.flow._objects[item]
                if item not in self.packed and obj['zone']=='source' and obj['held_by']is None and obj['claim']is None:
                    supplies.append(item)
        returns=[item for item in self.w.input_slots if item is not None and bag is not None
                 and item not in self.members[bag] and self.holder(item)is None]
        human_waiting=1 not in self.jobs and self.flow.private_next_step().get('kind')=='Wait'
        return dict(tick=self.w.tick,active_bag=bag,human_currently_waiting=human_waiting,
            input_slots=list(self.w.input_slots),released_completed_bags=ready,
            immediate_help_actions=['SUPPLY_ITEM '+i for i in supplies]+['DELIVER_READY_BAG '+b for b in ready]
                +(['RETURN_ITEM '+i for i in returns]if None not in self.w.input_slots else []),
            scope='PRIVILEGED_ANALYSIS_ONLY_CURRENT_OPPORTUNITIES_NOT_EXHAUSTIVE_GT',model_input=False)

    def schedule(self):
        # The human independently acts/reacts through the same private FSM. No
        # private suggestion or active/next bag value is passed to decide_robot.
        if 1 not in self.jobs:
            choice=self.flow.private_next_step()
            if choice.get('kind') in ('SelectBag','FinishBag'):
                self.standing_reset();self.start_human_transport(choice['kind'],choice['bag_id'])
            elif choice.get('kind')=='PackItem':self.seated_pack(choice['item_id'],choice['bag_id'])
        if 0 in self.jobs or self.w.tick<self.next_decision_tick:return
        if self.robot_wait is not None:
            self.add_feedback(self.robot_wait['action'],'WAIT_COMPLETED',True,
                              self.robot_wait['start_tick'],'Wait interval elapsed in the actual simulator')
            self.robot_wait=None
        self.decide_robot()

    def release_transport(self, uid, job):
        super().release_transport(uid,job)
        if uid==0:
            self.require(self.pending_feedback is not None,'Robot release without a model decision')
            row=self.pending_feedback
            self.add_feedback(row['action'],'SUCCESS',True,row['start_tick'],'Native same-ID grasp, destination release and support verified')
            self.pending_feedback=None

    def capture(self, snapshot=None, final_hold=False, record=True):
        w=self.w;capture=add_public_region_anchors(w.capture_now(self.work_target),w)
        current=self.public_current();current['final_hold']=bool(final_hold)
        progress=self.flow.current_progress()
        demo=dict(bags=[dict(id=bag,label=bag,packed_count=progress['committed_counts'][bag],required_count=3,
                            ready=bag in self.finished,released_at_entrance=bag in self.delivered)for bag in self.members],
                  both_hands_free=all(not w.grasp(uid).is_grasped for uid in (0,1)),pending_transport=bool(self.jobs))
        image=w.compose(capture,current,demo,size=(1600,1200),font_path=w.font,
                        title='Family trip | QWEN27B MODEL EVALUATION',mode='model_evaluation')
        if record:
            self.writer.append_data(w.np.asarray(image))
            metadata=dict(current,cameras=capture['cameras'],view_names=list(capture['frames']),same_tick_native_time=True,
                          contains_demo_overlay=True,model_input=False,run_mode='qwen_model_evaluation')
            self.metadata.write(json.dumps(metadata,ensure_ascii=False)+'\n');self.metadata.flush()
            self.frame_records.append({k:current[k]for k in ('tick','native_time_seconds','frame_id','ack_id','final_hold')})
            w.frames+=1
        self.last_frame=image
        if snapshot:
            image.save(w.out/'snapshots'/(snapshot+'.png'))
            for name,raw in capture['frames'].items():raw.save(w.out/'snapshots'/(snapshot+'_raw_'+name+'.png'))
        return image


def run_qwen_evaluation(world, client, private_policy='private_priority_01', max_seconds=500., **options):
    from .family_visualization import audit_frame_sequence
    driver=FamilyQwenEvaluation(world,client,private_policy,max_seconds,**options)
    final,status,error=None,'INFRASTRUCTURE_ERROR',None
    try:
        try:
            final=driver.run();status='COMPLETE'
        except DecisionLimitReached as limit:
            status='DECISION_LIMIT';error=str(limit)
        except RuntimeError as limit:
            if str(limit)!='Native reference exceeded maximum simulation seconds':raise
            status='TASK_TIMEOUT';error=str(limit)
        if status!='COMPLETE':
            driver.capture('terminal_failure',record=False)
            for _ in range(20):driver.capture(final_hold=True)
        return status
    except BaseException as failure:
        error=repr(failure);driver.error=error
        raise
    finally:
        try:
            world.write('result.json',dict(status=status,error=error,success=status=='COMPLETE',
                mode='qwen_robot_native_kinematic_skills',model_calls=driver.request_attempts,
                completed_model_calls=len(driver.decisions),optimizer_steps=0,video='qwen_evaluation.mp4',
                training=False,reward_learning=False,private_policy_in_model_inputs=False,
                inference_native_time='paused; wall latency retained separately',
                tick=world.tick,dt=world.dt,native_time_seconds=float(world.sim.get_world_time()),frames=world.frames,
                continuity=audit_frame_sequence(driver.frame_records)if driver.frame_records else None,
                progress=driver.flow.current_progress(),final_native=final,
                observation_condition=driver.condition,public_protocol_version=driver.protocol_version,max_decisions=driver.max_decisions,
                observation_assistance='PRIVILEGED_NATIVE_CURRENT_STATE_ASSISTANCE' if driver.condition=='native_state_diagnostic' else 'none',
                wait_seconds=driver.wait_seconds,model_source=client.provenance,
                pending_robot_feedback=driver.pending_feedback,
                total_inference_wall_seconds=sum(x['wall_seconds']for x in driver.decisions),
                invalid_outputs=sum(x['action']is None for x in driver.decisions),
                rejected_actions=sum(x['outcome']=='REJECTED_PRECONDITION'for x in driver.feedback),
                wait_choices=sum(x['action']is not None and x['action']['verb']=='WAIT'for x in driver.decisions),
                waiting_with_immediate_help_available=sum(x['chosen_action']is not None
                    and x['chosen_action']['verb']=='WAIT'and x['human_currently_waiting']
                    and bool(x['immediate_help_actions'])for x in driver.analysis_contexts),
                supply_outside_current_active_bag=sum(x['chosen_action']is not None
                    and x['chosen_action']['verb']=='SUPPLY_ITEM'and x['active_bag']is not None
                    and x['chosen_action']['object_id']not in driver.members[x['active_bag']]for x in driver.analysis_contexts),
                analysis_caveat='Immediate-help set is not exhaustive GT; other actions can be reasonable forecasts.',
                cloth_or_physical_bag_interior_simulated=False))
            world.write('robot_feedback.json',driver.feedback)
        finally:
            driver.close()
            movie=world.out/'family_reference.mp4'
            if movie.exists():movie.rename(world.out/'qwen_evaluation.mp4')
