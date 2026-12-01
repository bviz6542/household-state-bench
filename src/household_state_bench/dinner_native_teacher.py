"""Scripted current-state teacher; real native actions, zero model requests.

Ground-truth action labels are operator/dataset files only. The existing native
V3 exporter supplies unchanged public images, mission and frozen own-ACK prefix.
The normal client can later reconstruct its last-eight-ACK policy input.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from .dinner_native_model import narrow_camera
from .dinner_qwen_policy import INGREDIENT_IDS, SETTING_IDS, load_inference_protocol, parse_action
from .dinner_workflow import PRIVATE_POLICIES


def _write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def _read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def teacher_action(workflow):
    """Current GT opportunities only; no future human priority or oracle plan."""
    options=workflow.robot_tasks()
    if not options:return 'WAIT'
    chosen=next((row for row in options if row['object_id']=='meal_pot'),options[0])
    key=chosen['object_id']
    if chosen.get('actor')!='robot':raise ValueError('Teacher opportunity is not a robot task')
    if key in INGREDIENT_IDS and chosen['destination']=='input_counter':return 'SUPPLY_INGREDIENT '+key
    if key in SETTING_IDS and chosen['destination']=='dining_table':return 'PLACE_SETTING '+key
    if key=='meal_pot'and chosen['destination']=='dining_table':return 'SERVE_POT'
    raise ValueError('Current teacher opportunity is outside the unchanged twelve-action contract')


class DinnerNativeTeacherLoop:
    def __init__(self,output,*,workflow,region_anchors,native_clock,max_decisions=64,exporter=None):
        if type(max_decisions)is not int or max_decisions!=64:raise ValueError('Teacher uses the same64-decision limit')
        if exporter is None:
            from .dinner_native_crop_input import export_dinner_native_crop_input
            exporter=export_dinner_native_crop_input
        self.output=Path(output);self.samples=self.output/'teacher_inputs';self.samples.mkdir(exist_ok=False)
        self.workflow,self.clock,self.exporter=workflow,native_clock,exporter
        self.regions={key:[float(v)for v in point]for key,point in region_anchors.items()}
        self.protocol=load_inference_protocol('v3');self.max_decisions=max_decisions;self.decisions=[]

    @property
    def exhausted(self):return len(self.decisions)>=self.max_decisions

    def choose(self,*,tick,recorder,dispatcher,event_prefix_length,dispatch_kwargs):
        if self.exhausted or dispatcher.pending is not None:raise RuntimeError('Teacher cannot choose during an active choice or after budget')
        if type(tick)is not int or tick<0 or type(event_prefix_length)is not int or event_prefix_length<0:
            raise ValueError('Current native tick/event boundary required')
        prefix=dispatcher.feedback  # Full copy BEFORE capture; input consumer selects only last8.
        before=float(self.clock())
        if not math.isfinite(before)or before<0:raise RuntimeError('Invalid native teacher clock')
        packet=recorder.capture_for_model(tick=tick)
        if float(self.clock())!=before or packet['tick']!=tick or packet['native_time_seconds']!=before:
            raise RuntimeError('Teacher capture advanced native time or changed the current instant')
        stove=packet['operator_stove_closeup']
        if stove is None:raise RuntimeError('Teacher needs the same fourth native stove source')
        capture=dict(frames=packet['frames'],cameras={key:narrow_camera(value)for key,value in packet['cameras'].items()},
            identity_positions=packet['identity_positions'])
        stove_capture=dict(frame=stove['image'],camera=narrow_camera(stove['camera']),tick=stove['tick'],
            native_time_seconds=stove['native_time_seconds'],frame_id=stove['frame_id'])
        info=dict(tick=tick,native_time_seconds=before,frame_id=packet['frame_id'],ack_id=event_prefix_length,
            same_simulation_tick=True,simulation_advanced=False,view_ticks={view:tick for view in('bird','human','robot')},
            view_native_times={view:before for view in('bird','human','robot')})
        index=len(self.decisions);sample=self.samples/('decision_%04d'%index)
        self.exporter(sample,capture,info,region_anchors=self.regions,own_ack_prefix=prefix,stove_capture=stove_capture,
            provenance=dict(source_run_id=self.output.name,ack_record_path=str(self.output/'robot_feedback.json')))
        action=teacher_action(self.workflow);parse_action(action,self.protocol)
        if float(self.clock())!=before:raise RuntimeError('Teacher selection/export advanced native time')
        _write(sample/'teacher_label.json',dict(schema='dinner_current_gt_teacher_label_v1',target_action=action,
            teacher_decision_index=index,label_source='CURRENT_WORKFLOW_ROBOT_TASKS_NOT_FUTURE_HUMAN_PLAN',
            model_request_sent=False,label_is_model_input=False,native_completion_not_yet_claimed=True))
        result=dispatcher.dispatch(action,tick=tick,native_time_seconds=before,**dispatch_kwargs)
        self.decisions.append(dict(index=index,sample=sample.relative_to(self.output).as_posix(),tick=tick,native_time_seconds=before,
            target_action=action,dispatch=deepcopy(result),teacher_selection_advanced_native_time=False,model_request_sent=False))
        self.save(dispatcher);return result

    def save(self,dispatcher):
        _write(self.output/'teacher_decisions.json',self.decisions)
        _write(self.output/'robot_feedback.json',dispatcher.feedback)


def write_teacher_dataset(repo,output):
    """Called AFTER native.run closes its owned Env; retains every raw choice."""
    repo,out=Path(repo).resolve(),Path(output).resolve()
    if not out.is_relative_to(repo/'outputs'):raise ValueError('Teacher output must remain under repository outputs')
    result,freeze,cleanup=(_read(out/name)for name in('result.json','execution_freeze.json','owned_cleanup.json'))
    policy=freeze['private_policy']
    if policy not in PRIVATE_POLICIES or result.get('private_policy')!=policy:raise ValueError('Actual teacher policy differs from launch')
    if result.get('mode')!='scripted_teacher_native_collection_no_model' or result.get('model_calls')!=0:
        raise ValueError('Only explicit zero-model native teacher results can become teacher data')
    if cleanup.get('owned_environment_closed')is not True:raise ValueError('Teacher native environment has not closed')
    decisions,acks=(_read(out/name)for name in('teacher_decisions.json','robot_feedback.json'))
    if len(decisions)!=result['teacher_steps'] or len(acks)>len(decisions):raise ValueError('Teacher steps/ACK count mismatch')
    samples=[];excluded=[]
    for index,row in enumerate(decisions):
        sample=(out/row['sample']).resolve()
        if not sample.is_relative_to(out/'teacher_inputs')or row['index']!=index or row.get('model_request_sent')is not False:
            raise ValueError('Teacher sample path/index/request claim changed')
        label=_read(sample/'teacher_label.json')
        if label.get('target_action')!=row['target_action']or label.get('label_is_model_input')is not False:
            raise ValueError('Teacher label is not separate or differs from dispatched choice')
        ack=acks[index]if index<len(acks)else None
        if ack is not None and(ack['action']!=row['target_action']or ack['tick_start']!=row['tick']):
            raise ValueError('Teacher decision does not match its actual completed own ACK')
        eligible=bool(ack and ack['success']is True and ack['outcome']==('WAIT_COMPLETED'if row['target_action']=='WAIT'else'SUCCESS'))
        row['native_outcome']=None if ack is None else ack['outcome'];row['ack_index']=None if ack is None else index
        common=dict(sample_id=out.name+'/decision_%04d'%index,sample_dir=sample.relative_to(repo).as_posix(),teacher_decision_index=index)
        if eligible:
            samples.append(dict(common,metadata_sha256=hashlib.sha256((sample/'metadata.json').read_bytes()).hexdigest(),
                own_ack_prefix_sha256=hashlib.sha256((sample/'own_ack_prefix.json').read_bytes()).hexdigest(),
                target_action=row['target_action'],native_outcome=ack['outcome'],ack_index=index))
        else:excluded.append(dict(common,reason='INFLIGHT_AT_CUTOFF'if ack is None else'UNSUCCESSFUL_NATIVE_CHOICE',
            native_outcome=None if ack is None else ack['outcome']))
    _write(out/'teacher_decisions.json',decisions)
    success=result.get('success')is True and str(result.get('status')).upper()=='COMPLETE'
    split='heldout'if policy=='private_dinner_priority_03'else'train'
    episode=dict(episode_id=out.name,private_policy=policy,split=split,
        usage='REFERENCE_ONLY_NOT_TRAINING'if split=='heldout'else'TRAINING',status=str(result['status']).upper(),
        native_reference_success=success,owned_environment_closed=True,teacher_steps=len(decisions),model_calls=0,
        source_dir=out.relative_to(repo).as_posix(),source_files={name:hashlib.sha256((out/name).read_bytes()).hexdigest()
            for name in('execution_freeze.json','result.json','teacher_decisions.json','robot_feedback.json','owned_cleanup.json')},
        samples=samples,excluded_samples=excluded)
    manifest=dict(schema='dinner_frozen_head_dataset_v1',protocol_version='v3',teacher_only=True,model_calls=0,
        status=episode['status'],native_reference_success=success,episodes=[episode],
        scope='Scripted current-GT native demonstrations; not model performance, RL or a human-generalization result.')
    _write(out/'teacher_dataset.json',manifest);return manifest
