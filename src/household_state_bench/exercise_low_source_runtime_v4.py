"""Separate fixed low-source repair. No task/asset/goal/solver/gate changes."""
import json
import math

from .exercise_face_source_v3 import ExerciseFaceSourceRepairV3,source_face_step
from .exercise_low_source_candidate_v4 import existing_low_reach_body_offsets
from .exercise_reference_v2 import ExerciseReferenceV2,native_phase_fraction
from .exercise_recording_v2 import ExerciseRecorderV2


def held_step_is_same_clock_jump(previous_tick,current_tick,object_distance):
    return previous_tick is not None and current_tick<=previous_tick and object_distance>1e-5


class ExerciseLowSourceRuntimeV4(ExerciseFaceSourceRepairV3):
    coverage_probe=False

    def grasp(self,uid,key,job,*,bilateral=False):
        # The former isolated face probe had a narrower override. Retain the
        # original bilateral bar-set call on this full original-init route.
        return ExerciseReferenceV2.grasp(self,uid,key,job,bilateral=bilateral)

    def start_robot(self):
        if not self.coverage_probe:return super().start_robot()
        if self.w.tick<self.next_decision_tick:return
        if getattr(self,'coverage_towel_started',False):
            self.next_decision_tick=self.w.tick+10
            self.event('coverage_reference_wait',command='WAIT',model_request=False)
            return
        key='hand_towel';source=self.flow.private_audit()['objects'][key]['zone']
        target=self.flow.claim_transport('robot','SUPPLY_ITEM',key)
        self.robot_job=dict(action='SUPPLY_ITEM',key=key,source=source,target=target,phase='approach',
            route=self.route(0,self.w.layout['robot_approaches'][source]),route_verified=True)
        self.coverage_towel_started=True
        self.event('robot_action_attempt',action='SUPPLY_ITEM',object_id=key,source=source,target=target,
                   scripted_coverage_choice=True,model_request=False)

    def held_update(self,uid,key,job):
        w=self.w;previous=job.get('held_continuity_previous')
        super().held_update(uid,key,job)
        if uid!=1 or job.get('kind')!='HumanSupply':return
        obj=w.np.asarray(w.items[key].translation,dtype=float)
        hand=w.np.asarray(w.actor(1).ee_transform(0).translation,dtype=float)
        grip=self.grip_world(key)
        error=float(w.np.linalg.norm(grip-hand))
        self.require(error<=1e-5,'Held actual object grip differs from current human hand')
        distance=0. if previous is None else float(w.np.linalg.norm(obj-w.np.asarray(previous['object'])))
        self.require(not held_step_is_same_clock_jump(None if previous is None else previous['tick'],w.tick,distance),
                     'Held object moved twice without a new actual control interval')
        elapsed=0. if previous is None else float(w.sim.get_world_time())-previous['time']
        self.require(elapsed>=0.,'Held continuity clock moved backwards')
        row=dict(tick=w.tick,native_seconds=float(w.sim.get_world_time()),phase=job['phase'],
            object_id=key,actual_object_position=obj.tolist(),actual_hand=hand.tolist(),grip_error_m=error,
            previous_tick=None if previous is None else previous['tick'],object_step_m=distance,
            native_elapsed=w.last_native_elapsed,requested_control_dt=w.dt,
            object_speed_m_per_native_second=distance/elapsed if elapsed>0. else 0.,
            body_follows_measured_hand=True,instant_pose_restore=False)
        with(w.out/'human_supply_continuity.jsonl').open('a')as f:f.write(json.dumps(row)+'\n')
        job['held_continuity_previous']=dict(tick=w.tick,time=float(w.sim.get_world_time()),object=obj.tolist())

    def move(self,uid,points):
        before=self.w.np.asarray(self.w.actor(uid).base_pos,dtype=float).copy()
        done=super().move(uid,points)
        travelled=float(self.w.np.linalg.norm(self.w.np.asarray(self.w.actor(uid).base_pos)-before))
        self.require(travelled<=1.0*self.w.dt+2e-5,'Existing base walking step-speed bound exceeded')
        return done

    def _face_supply_target(self,job,target,held):
        w=self.w;actor=w.actor(1);position=[float(v)for v in actor.base_pos]
        face=source_face_step(float(actor.base_rot),position,target)
        if face['done']:return True
        actor.base_rot=float(actor.base_rot)+face['applied_step'];actor.base_pos=w.mn.Vector3(position);actor.update()
        # Preserve the held pose while turning. A canonical stand/reset here
        # would move the held object without a recorded recover transition.
        if held:self.held_update(1,job['key'],job)
        else:w.stand()
        self.require(max(abs(float(a)-b)for a,b in zip(actor.base_pos,position))<=2e-5,
                     'Supply-facing changed its fixed admitted position')
        self.event('human_supply_face',object_id=job['key'],phase=job['phase'],held=held,**face)
        return False

    def _fit_supply(self,job,hands,body_fraction):
        w=self.w;yaw=float(w.actor(1).base_rot)
        offsets=existing_low_reach_body_offsets(body_fraction,[math.cos(yaw),0.,-math.sin(yaw)])
        self.event('human_supply_low_body_target',object_id=job['key'],phase=job['phase'],
                   hand_targets=w.np.asarray(hands).tolist(),body_fraction=body_fraction,**offsets)
        return job['pose'].fit_work(hands,**offsets)

    def _destination_grip(self,job):
        w=self.w;dest=w.layout['destinations']['next_station'][job['key']]
        return w.np.asarray(w.mn.Vector3(dest['position'])+
            w.items[job['key']].rotation.transform_vector(w.mn.Vector3(self.grip_local_body(job['key']))))

    def advance_human_supply(self):
        w,np=self.w,self.w.np;job=self.human_job;key=job['key'];now=float(w.sim.get_world_time())
        if job['phase']=='approach':
            if not self.move(1,job['route']):return
            job['phase']='face_source';return
        if job['phase']=='face_source':
            if not self._face_supply_target(job,self.grip_world(key),False):return
            w.stand();job.update(phase='reach',pose=self.make_retarget(job['source']),phase_started=now,
                start_hands=np.asarray([w.actor(1).ee_transform(i).translation for i in(0,1)]))
            return
        if job['phase']=='reach':
            alpha=native_phase_fraction(now-job['phase_started'],.8)
            goal=np.asarray([self.grip_world(key),job['start_hands'][1]])
            # Preserve the original source hand path and actual object grip.
            self._fit_supply(job,(1-alpha)*job['start_hands']+alpha*goal,alpha)
            if alpha<1.:return
            self.grasp(1,key,job)
            job.update(phase='recover_source',phase_started=now,
                grasp_hands=np.asarray([w.actor(1).ee_transform(i).translation for i in(0,1)]),
                held_continuity_previous=dict(tick=w.tick,time=now,object=list(w.items[key].translation)))
            self.event('human_supply_grasp_before_recovery',object_id=key,instant_restore=False)
            return
        if job['phase']=='recover_source':
            alpha=native_phase_fraction(now-job['phase_started'],.8);u=alpha*alpha*(3.-2.*alpha)
            hands=(1-u)*job['grasp_hands']+u*job['start_hands']
            self._fit_supply(job,hands,1-alpha);self.held_update(1,key,job)
            if alpha<1.:return
            # Do not call pose.restore/stand while the object is held.
            job.update(phase='carry',route=self.route(1,w.layout['human_next']['position']))
            self.event('human_supply_held_recovery_complete',object_id=key,instant_restore=False)
            return
        if job['phase']=='carry':
            arrived=self.move(1,job['route']);self.held_update(1,key,job)
            if arrived:job['phase']='face_release'
            return
        if job['phase']=='face_release':
            if not self._face_supply_target(job,self._destination_grip(job),True):return
            job.update(phase='release',pose=self.make_retarget('next_station'),phase_started=now,
                release_start=np.asarray([w.actor(1).ee_transform(i).translation for i in(0,1)]))
            return
        if job['phase']=='release':
            alpha=native_phase_fraction(now-job['phase_started'],.8)
            goal=np.asarray([self._destination_grip(job),job['release_start'][1]])
            self._fit_supply(job,(1-alpha)*job['release_start']+alpha*goal,alpha)
            self.held_update(1,key,job)
            if alpha<1.:return
            self.release(1,key);support=w.supported(key,'next_station')
            w.write('human_supply_release_support.json',support)
            self.require(support['verified'],'Self-supplied prop release lacks actual station support')
            self.flow.ack_transport_release('human',key,'next_station',dict(actor='human',object_id=key,zone='next_station',
                same_native_id=True,released=True,supported=True,hand_empty=True,route_verified=True))
            job.update(phase='recover_release',phase_started=now,
                released_hands=np.asarray([w.actor(1).ee_transform(i).translation for i in(0,1)]))
            self.event('human_supply_actual_release',object_id=key,support=support)
            return
        if job['phase']=='recover_release':
            alpha=native_phase_fraction(now-job['phase_started'],.8);u=alpha*alpha*(3.-2.*alpha)
            hands=(1-u)*job['released_hands']+u*job['release_start']
            self._fit_supply(job,hands,1-alpha)
            if alpha<1.:return
            self.event('human_self_supply_completed',object_id=key,support=w.supported(key,'next_station'))
            self.human_job=None;self.human_state='next';return
        raise RuntimeError('Unknown fixed human-supply phase')

    def run_original_init_supply_probe(self,max_ticks=1200):
        w=self.w;self.source_probe_only=False;self.coverage_probe=True
        # Start at the original declared evaluation init, without actor teleports
        # or a diagnostic robot pose. One legal scripted towel supply then WAIT
        # lets the unchanged adaptive human naturally enter missing-block supply.
        w.write('coverage_probe_contract.json',dict(original_evaluation_init=True,
            diagnostic_actor_pose_override=False,robot_script=['SUPPLY_ITEM hand_towel','WAIT'],
            human_policy_unchanged=True,model_calls=0,whole_task_success_not_claimed=True,
            stop='actual human block pickup, held recovery, carry, supported release and empty-handed recovery'))
        self.recorder=ExerciseRecorderV2(w,self.protocol);error=None
        try:
            self.record('full_source_probe_initial')
            for _ in range(max_ticks):
                w.step();self.flow.advance_clock(float(w.sim.get_world_time()))
                self.advance_robot();self.advance_human()
                self.record(self.sample_name);self.sample_name=None
                if any(e['event']=='human_self_supply_completed'and e['object_id']=='yoga_block'for e in w.events):break
            self.require(self.human_job is None and any(e['event']=='human_self_supply_completed'and
                e['object_id']=='yoga_block'for e in w.events),'Full human-supply prerequisite exceeded bounded1200ticks')
            support=w.supported('yoga_block','next_station');actual=w.object_packet('yoga_block')
            error_m=float(w.np.linalg.norm(w.np.asarray(actual['position'])-
                w.np.asarray(w.layout['destinations']['next_station']['yoga_block']['position'])))
            no_claims=all(o['claim']is None for o in self.flow.private_audit()['objects'].values())
            self.require(support['verified']and w.hands_empty()and error_m<=.08 and no_claims
                         and self.robot_job is None,
                         'Full human-supply current release/support/hands/membership failed')
            return dict(status='HUMAN_LOW_SOURCE_SUPPLY_PREREQUISITE_PASS',full_task=False,model_calls=0,
                same_ID_grasp_and_release=True,actual_object=actual,support=support,
                current_membership_error_m=error_m,both_hands_empty=True,native_tick=w.tick,
                native_seconds=float(w.sim.get_world_time()),original_evaluation_init=True,
                diagnostic_actor_pose_override=False)
        except BaseException as exc:
            error=repr(exc)
            if self.recorder.previous_tick!=w.tick:
                try:self.record('full_source_probe_rejection')
                except Exception as capture_error:w.write('failure_capture_error.json',dict(error=repr(capture_error)))
            raise
        finally:
            self.recorder.close();w.write('actual_events.json',w.events)
            w.write('private_workflow_audit.json',self.flow.private_audit());w.write('native_routes.json',self.route_rows)
            w.write('native_clock_samples.json',w.native_clock_samples)
            w.write('full_source_probe_stop.json',dict(error=error,
                phase=None if self.human_job is None else self.human_job['phase'],
                actual_object=w.object_packet('yoga_block'),both_hands_empty=w.hands_empty(),
                full_task=False,model_calls=0,old_wholeworld_replay=False))
