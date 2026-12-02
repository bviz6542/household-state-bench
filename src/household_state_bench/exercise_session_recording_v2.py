"""Task-owned four-exercise recording and static three-image input export.

No controller, private schedule, model client or native SDK is imported here.
Viewer overlays and actual own-feedback handling remain separate from model
images. This module exports samples; it never sends a policy request.
"""
import hashlib
import json
import math
from pathlib import Path
import re


LOGICAL_IDS=('barbell','dumbbell','kettlebell','yoga_mat','hand_towel','water_bottle')
FIXTURE_IDS=('barbell_rack','equipment_rack','refreshment_table','used_towel_basket','ready_equipment_pad')
MOVABLE_IDS=('barbell','dumbbell','kettlebell','hand_towel','water_bottle')
STATIC_ACTIONS=tuple('SUPPLY_ITEM '+key for key in MOVABLE_IDS)+tuple(
    'RETURN_ITEM '+key for key in MOVABLE_IDS)+('WAIT',)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def _keys(logical_keys,fixture_keys):
    logical,fixtures=tuple(logical_keys),tuple(fixture_keys)
    if len(logical)!=len(LOGICAL_IDS) or set(logical)!=set(LOGICAL_IDS):
        raise ValueError('Declare all six current exercise-session logical IDs')
    if len(fixtures)!=len(FIXTURE_IDS) or set(fixtures)!=set(FIXTURE_IDS):
        raise ValueError('Declare all five current physical fixture IDs')
    return logical,fixtures


def _static_protocol(protocol):
    prompt=protocol.get('neutral_prompt')
    if not isinstance(prompt,str) or not prompt.strip():
        raise ValueError('Explicit static exercise-session mission required')
    actions=protocol.get('complete_static_grammar')
    if not isinstance(actions,(list,tuple)) or tuple(actions)!=STATIC_ACTIONS:
        raise ValueError('The same complete eleven-command static language is required')
    expected=protocol.get('neutral_prompt_sha256')
    if expected is not None and hashlib.sha256(prompt.encode('utf-8')).hexdigest()!=expected:
        raise ValueError('Static mission hash differs')
    return prompt,list(actions)


def export_session_input(out,capture,current,protocol,*,logical_keys,fixture_keys,
                         condition='identity_captioned',font_path=None):
    """Save three current PNGs plus fixed mission/grammar, never dynamic GT.

    The caller supplies one paused native capture. The recorder checks its
    clock across capture; this exporter alone cannot attest simulator truth.
    Deliberate secret text inside a supplied neutral prompt cannot be detected
    by structural checks and must be excluded by the frozen public protocol.
    """
    from .family_visualization import make_model_inputs,caption_bird_identities
    logical,fixtures=_keys(logical_keys,fixture_keys)
    prompt,actions=_static_protocol(protocol)
    if condition not in('identity_captioned','raw_vision'):
        raise ValueError('Only static identity assistance or raw images are implemented')
    # Dynamic object/action/lease/evaluator dictionaries never become text.
    # Only these two scalar current references enter the generic image helper.
    safe=make_model_inputs(capture,dict(tick=current['tick'],
        native_time_seconds=current['native_time_seconds']))
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    raw={}
    for name in('bird','human','robot'):
        path=out/(name+'.png');safe['views'][name].save(path)
        raw[name]=dict(path=path.name,sha256=sha(path))
    selected=['bird.png','human.png','robot.png'];labels=[]
    if condition=='identity_captioned':
        # Fixtures are actual physical object identities. The shared function's
        # public_region_ids parameter is restricted to three family-only place
        # names, so exercise fixtures use its ordinary known-object path.
        image,labels=caption_bird_identities(capture,object_ids=logical+fixtures,
            public_region_ids=(),font_path=font_path)
        image.save(out/'model_bird.png');selected[0]='model_bird.png'
    (out/'prompt.txt').write_text(prompt,encoding='utf-8')
    (out/'action_language.txt').write_text('\n'.join(actions)+'\n',encoding='utf-8')
    model_images=[dict(view=name,path=path,sha256=sha(out/path))
                  for name,path in zip(('bird','human','robot'),selected)]
    metadata=dict(schema='exercise_session_input_v2',task_id='home_exercise_v2',condition=condition,
        tick=current['tick'],native_time_seconds=current['native_time_seconds'],
        image_order=['bird','human','robot'],selected_images=model_images,model_images=model_images,
        raw_images=raw,prompt_sha256=sha(out/'prompt.txt'),
        action_language_sha256=sha(out/'action_language.txt'),complete_static_grammar=actions,
        camera_metadata=capture['cameras'],identity_labels=labels,
        logical_identity_ids=list(logical),fixture_identity_ids=list(fixtures),
        fixture_label_scope='Actual physical fixture IDs, not private state or readiness regions',
        occlusion_visibility_not_established_by_projection=True,
        camera_semantics=dict(bird='fixed native overhead',human='external current-work/tracking',
                              robot='external robot-tracking; not literal robot-eye camera'),
        source_capture_scope='Caller-supplied paused native capture; exporter does not step or inspect a simulator',
        model_request_sent=False,history_supplied=False,dynamic_current_text_exported=False,
        viewer_progress_in_model_inputs=False,private_policy_or_future_in_prompt=False,
        sets_remaining_or_use_lease_exported=False,GT_or_evaluator_exported=False)
    write_json(out/'metadata.json',metadata)
    return metadata


def _open_writer(path):
    import imageio.v2 as imageio
    return imageio.get_writer(str(path),fps=10,codec='libx264',quality=7,macro_block_size=1)


def _observed_objects(rows,allowed):
    if not isinstance(rows,(list,tuple)):
        raise ValueError('Current object observations must be explicit rows')
    clean=[];seen=set()
    for row in rows:
        if not isinstance(row,dict) or row.get('id')not in allowed or row['id']in seen:
            raise ValueError('Distinct declared current object identities required')
        seen.add(row['id']);record=dict(id=row['id'])
        if 'position'in row:
            p=[float(x)for x in row['position']]
            if len(p)!=3 or not all(math.isfinite(x)for x in p):
                raise ValueError('Finite actual current object position required')
            record['position']=p
        if 'held_by'in row:
            if row['held_by']not in(None,'human','robot'):
                raise ValueError('Current native holder must name one actor or None')
            record['held_by']=row['held_by']
        clean.append(record)
    return clean


class SessionRecorderV2:
    """Every native control tick, one world, raw captures and separate viewer."""
    def __init__(self,world,protocol):
        self.logical_keys,self.fixture_keys=_keys(world.logical_keys,world.fixture_keys)
        _static_protocol(protocol)
        self.w,self.protocol=world,protocol
        self.execution_mode=getattr(world,'execution_mode','reference')
        self.video_name='exercise_session_qwen.mp4'if self.execution_mode=='qwen'else'exercise_session_reference.mp4'
        self.count,self.previous_tick,self.previous_time=0,None,None
        self.final_hold_started=False;self.closed=False;self.sample_keys=set()
        (world.out/'raw_frames').mkdir(exist_ok=False)
        (world.out/'input_samples').mkdir(exist_ok=False)
        self.stream=(world.out/'frame_metadata.jsonl').open('x',encoding='utf-8')
        try:self.writer=_open_writer(world.out/self.video_name)
        except BaseException:self.stream.close();raise

    def capture(self,*,robot_action,human_action,current_objects,work_target=None,
                sample=None,final_hold=False):
        from .family_visualization import compose_frame
        if self.closed:raise RuntimeError('A closed recording cannot accept frames')
        if not isinstance(final_hold,bool):raise ValueError('Final hold flag must be Boolean')
        if sample is not None and (not isinstance(sample,str)or re.fullmatch(r'[A-Za-z0-9._-]+',sample)is None or sample in('.','..')):
            raise ValueError('A sample name must stay inside input_samples')
        w=self.w;tick=w.tick;time=float(w.sim.get_world_time())
        if isinstance(tick,bool)or not isinstance(tick,int)or tick<0 or not math.isfinite(time)or time<0:
            raise ValueError('Actual finite native clock and nonnegative control tick required')
        if self.previous_tick is None:
            if tick!=0 or final_hold:raise ValueError('Record actual initial tick0 before any final hold')
        elif final_hold:
            if tick!=self.previous_tick or abs(time-self.previous_time)>1e-8:
                raise ValueError('Final hold must repeat the last actual state')
        elif self.final_hold_started or tick!=self.previous_tick+1 or time<=self.previous_time:
            raise ValueError('No skipped/repeated tick or new work after a final hold')
        objects=_observed_objects(current_objects,set(self.logical_keys+self.fixture_keys))
        if work_target is not None:
            target=[float(x)for x in work_target]
            if len(target)!=3 or not all(math.isfinite(x)for x in target):
                raise ValueError('Actual current hand/head camera target must be finite xyz')
        views=w.capture_now(work_target)
        if w.tick!=tick or abs(float(w.sim.get_world_time())-time)>1e-8:
            raise RuntimeError('Native time changed during the three-view capture')
        current=dict(tick=tick,native_time_seconds=time,robot_action=str(robot_action),
            human_action=str(human_action),current_objects=objects,captions=[],final_hold=final_hold)
        raw={}
        for name in('bird','human','robot'):
            path=w.out/'raw_frames'/('%06d_%s.png'%(self.count,name));views['frames'][name].save(path)
            raw[name]=dict(path=path.relative_to(w.out).as_posix(),sha256=sha(path),source_control_tick=tick)
        frame=compose_frame(views,current,demo_progress=dict(both_hands_free=w.hands_empty()),
            font_path=w.font,title='HOME EXERCISE V2 | '+self.execution_mode.upper(),
            mode='model_evaluation'if self.execution_mode=='qwen'else'scripted_reference')
        self.writer.append_data(w.np.asarray(frame))
        row=dict(frame_index=self.count,control_tick=tick,native_time_seconds=time,final_hold=final_hold,
            raw_views=raw,cameras=views['cameras'],projected_labels=views.get('projected_labels',[]),
            actual_events_through=len(w.events),actual_robot_action=str(robot_action),
            actual_human_action=str(human_action),current_objects=objects,
            viewer_frame_is_model_input=False,three_views_same_paused_native_clock_checked=True,
            actual_current_work_target_supplied=work_target is not None,
            camera_semantics='Fixed overhead plus external robot/human tracking; not literal actor eyes')
        self.stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');self.stream.flush()
        if sample is not None and sample not in self.sample_keys:
            export_session_input(w.out/'input_samples'/sample,views,current,self.protocol,
                logical_keys=self.logical_keys,fixture_keys=self.fixture_keys,font_path=w.font)
            self.sample_keys.add(sample)
        self.previous_tick,self.previous_time=tick,time
        self.final_hold_started=self.final_hold_started or final_hold
        self.count+=1
        return row

    def close(self):
        if self.closed:return
        error=None
        try:self.writer.close()
        except BaseException as exc:error=repr(exc)
        finally:self.stream.close();self.closed=True
        video=self.w.out/self.video_name
        manifest=dict(schema='exercise_session_recording_v2',frames=self.count,fps=10,video=self.video_name,
            video_sha256=sha(video)if video.exists()else None,
            frame_metadata_sha256=sha(self.w.out/'frame_metadata.jsonl'),raw_images_saved_each_tick=True,
            native_time_is_not_video_or_wall_time=True,initial_tick0_required=True,
            actual_last_tick=self.previous_tick,actual_native_stop_seconds=self.previous_time,
            final_holds_explicitly_marked=True,model_request_sent=False,history_supplied=False,
            viewer_progress_is_model_input=False,
            post_encoding_decode_and_independent_source_alignment='PENDING',
            status='ENCODER_CLOSE_ERROR'if error else'CAPTURED_NOT_YET_DECODED'if self.count else'NO_FRAMES_CAPTURED')
        if error:manifest['encoder_close_error']=error
        write_json(self.w.out/'recording_manifest.json',manifest)
        if error:raise RuntimeError('Exercise session encoder close failed: '+error)
        return manifest
