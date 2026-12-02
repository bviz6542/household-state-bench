"""Separate repair condition: existing in-place facing before human source reach."""
import json
import math

from .exercise_qwen_pilot_v1 import ExerciseQwenPilotV1
from .exercise_recording_v2 import ExerciseRecorderV2


def source_face_step(yaw,position,grip):
    values=[float(yaw),*[float(x)for x in position],*[float(x)for x in grip]]
    if len(values)!=7 or not all(math.isfinite(x)for x in values):
        raise ValueError('Finite actual source-facing anchors required')
    dx,dz=float(grip[0])-float(position[0]),float(grip[2])-float(position[2])
    if math.hypot(dx,dz)<1e-8:raise ValueError('Source grip has no horizontal bearing')
    target=math.atan2(-dz,dx);turn=(target-float(yaw)+math.pi)%(2*math.pi)-math.pi
    return dict(target_yaw=target,remaining_turn=turn,done=abs(turn)<=.015,
                applied_step=0. if abs(turn)<=.015 else max(-.15,min(.15,turn)))


def json_numbers(value):
    """Storage dtype conversion only, never geometric projection/normalization."""
    if isinstance(value,dict):return {k:json_numbers(v)for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [json_numbers(v)for v in value]
    if hasattr(value,'item'):return value.item()
    return value


def audited_fit(original,write_audit,*args,**kwargs):
    strict=kwargs.pop('strict',True)
    # The original computation/targets/gates are unchanged. Capture its returned
    # audit before applying exactly the original strict boolean rejection.
    row=original(*args,strict=False,**kwargs)
    write_audit(row)
    if strict and not row['native_pose_verified']:
        raise RuntimeError('Next-station gesture target unreachable')
    return row


class SourceGraspProbeComplete(Exception):
    pass


class ExerciseFaceSourceRepairV3(ExerciseQwenPilotV1):
    source_probe_only=False

    def make_retarget(self,floor_zone='lift_zone'):
        pose=super().make_retarget(floor_zone)
        if self.human_state=='self_supply' and (self.human_job or {}).get('kind')=='HumanSupply':
            original=pose.fit_work
            def capture(row):
                actor=self.w.actor(1);job=self.human_job
                packet=dict(tick=self.w.tick,native_seconds=float(self.w.sim.get_world_time()),
                    object_id=job['key'],phase=job['phase'],audit=json_numbers(row),
                    raw_root=self.w.matrix_rows(actor.sim_obj.transformation),
                    raw_base=self.w.matrix_rows(actor.base_transformation),
                    raw_offset=self.w.matrix_rows(actor.offset_transform),
                    actual_object=self.w.object_packet(job['key']),
                    actual_joint_positions=[float(v)for v in actor.sim_obj.joint_positions],
                    grasped=bool(self.w.grasp(1).is_grasped),snap_idx=self.w.grasp(1).snap_idx)
                with(self.w.out/'human_supply_fit_rows.jsonl').open('a')as f:
                    f.write(json.dumps(packet,allow_nan=False)+'\n')
                self.w.write('human_supply_last_fit.json',packet)
            pose.fit_work=lambda *args,**kwargs:audited_fit(original,capture,*args,**kwargs)
        return pose

    def advance_human_supply(self):
        w=self.w;job=self.human_job
        if job['phase']=='approach':
            if not self.move(1,job['route']):return
            job['phase']='face_source'
        if job['phase']=='face_source':
            actor=w.actor(1);position=[float(v)for v in actor.base_pos]
            face=source_face_step(float(actor.base_rot),position,self.grip_world(job['key']))
            if not face['done']:
                actor.base_rot=float(actor.base_rot)+face['applied_step']
                actor.base_pos=w.mn.Vector3(position);actor.update();w.stand()
                self.require(max(abs(float(a)-b)for a,b in zip(actor.base_pos,position))<=2e-5,
                             'Source-facing changed admitted source position')
                self.event('human_face_source',object_id=job['key'],before_position=position,
                    actual_position=[float(v)for v in actor.base_pos],actual_yaw=float(actor.base_rot),**face)
                return
            w.stand()
            job.update(phase='reach',pose=self.make_retarget(job['source']),start=w.tick,
                start_hands=w.np.asarray([w.actor(1).ee_transform(i).translation for i in (0,1)]))
            self.event('human_face_source_complete',object_id=job['key'],**face)
        return super().advance_human_supply()

    def grasp(self,uid,key,job):
        super().grasp(uid,key,job)
        if self.source_probe_only and uid==1 and key=='yoga_block':
            raise SourceGraspProbeComplete()

    def run_source_probe(self,arrival_yaw,max_ticks=60):
        w=self.w;self.source_probe_only=True
        position=w.layout['robot_approaches']['equipment_storage']
        actor=w.actor(1);actor.base_rot=float(arrival_yaw);actor.base_pos=w.mn.Vector3(position);actor.update();w.stand()
        self.flow.claim_transport('human','SUPPLY_ITEM','yoga_block')
        self.human_state='self_supply'
        self.human_job=dict(kind='HumanSupply',key='yoga_block',source='equipment_storage',
                            target='next_station',phase='face_source')
        self.recorder=ExerciseRecorderV2(w,self.protocol);error=None;success=False
        try:
            self.record('source_probe_initial')
            for _ in range(max_ticks):
                w.step();self.flow.advance_clock(float(w.sim.get_world_time()))
                try:self.advance_human_supply()
                except SourceGraspProbeComplete:
                    self.record('source_grasp_probe_stop');success=True;break
                self.record()
            if not success:raise RuntimeError('Source-pickup probe exceeded its declared60ticks')
            manager=w.grasp(1)
            self.require(manager.is_grasped and int(manager.snap_idx)==int(w.items['yoga_block'].object_id),
                         'Source-pickup probe lacks actual same-ID human grasp')
            return dict(status='SOURCE_FACE_PICKUP_PREREQUISITE_PASS',same_ID_grasp=True,
                actual_object=w.object_packet('yoga_block'),native_tick=w.tick,
                native_seconds=float(w.sim.get_world_time()),full_task=False,model_calls=0)
        except BaseException as exc:
            error=repr(exc)
            if self.recorder.previous_tick!=w.tick:
                try:self.record('source_probe_rejection')
                except Exception as capture_error:w.write('failure_capture_error.json',dict(error=repr(capture_error)))
            raise
        finally:
            self.recorder.close();w.write('actual_events.json',w.events)
            w.write('private_workflow_audit.json',self.flow.private_audit())
            w.write('native_clock_samples.json',w.native_clock_samples)
            w.write('source_probe_stop.json',dict(source_facing_only_repair=True,grasp_observed=success,
                error=error,actual_object=w.object_packet('yoga_block'),model_calls=0,
                same_old_world_replay=False,full_task=False))
