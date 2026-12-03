"""Frozen27B bridge for the unchanged full112 V8 task and V9 human motions.

Imports start no model, native environment, seed reservation or GPU operation.
Runtime guards never become an action mask or a model state/answer caption.
"""
import base64
from copy import deepcopy
from dataclasses import asdict
import hashlib
import io
import json
import math
from pathlib import Path
import time
from urllib.error import HTTPError

from .dinner_recipe_v8 import INGREDIENT_IDS, TABLE_SETTING_IDS, SOUP_BOWL_IDS, CLEANUP_TOOL_IDS
from .dinner_qwen_actions import DinnerActionDispatcher, _need, _Rejected, _tick, _time
from .dinner_qwen_policy import freeze_own_ack_prefix, own_feedback_prompt
from .dinner_workflow import WorkflowError
from .family_qwen_policy import LocalFamilyQwen, MODEL_ID, MODEL_REVISION, IMAGE_TOKEN, write_new

PROTOCOL_ID = 'dinner_full112_qwen27b_v1'
REGIONS = ('fridge', 'input_counter', 'sink', 'chopping_board', 'stove', 'cupboard', 'dining_table', 'serving_counter')
OBJECT_IDS = tuple(dict.fromkeys(INGREDIENT_IDS + TABLE_SETTING_IDS + SOUP_BOWL_IDS + CLEANUP_TOOL_IDS + ('meal_pot', 'ladle')))
CATALOG = tuple(['SUPPLY_INGREDIENT '+k for k in INGREDIENT_IDS]
    + ['PLACE_SETTING '+k for k in TABLE_SETTING_IDS]
    + ['DELIVER_FILLED_BOWL '+k for k in SOUP_BOWL_IDS]
    + ['CLEAR_USED_TOOL '+k for k in CLEANUP_TOOL_IDS] + ['WAIT'])
MISSION = """You control Spot. Help the person prepare a two-person vegetable soup dinner and tidy the kitchen.
The five ingredients are tomato_a, tomato_b, potato, carrot and onion. Their initial source is fridge.
The human can also fetch ingredients, and only the human washes, chops, adds, stirs and portions the soup.
For each ingredient, wash then chop then add to meal_pot; four seconds of human stirring follows each addition.
The final human cooking stage requires twenty-five seconds of qualified stirring. The same meal_pot stays on stove.
The human fills soup_bowl_1 and soup_bowl_2 at serving_counter, with two scoops/twelve qualified seconds per bowl.
Either partner can carry a released filled bowl to dining_table and clear released used kitchen_knife and cutting_board to sink after cooking.
The seven table settings start in cupboard: plate_1, plate_2, spoon_1, spoon_2, napkin_1, napkin_2 and bread_side.
Either partner may set an unclaimed setting on dining_table while ingredients are being prepared; table setting does not require cooking to finish.
Finish with both filled soup bowls and all seven settings released and supported on dining_table, kitchen_knife and cutting_board released at sink, meal_pot on stove, source containers closed, both hands free and no active processing/transport.

PUBLIC ACTION SEMANTICS
SUPPLY_INGREDIENT id: fetch that fresh ingredient from fridge to input_counter, including open, same-ID pick, close, carry and supported release. Do not supply held, claimed or already processed ingredients.
PLACE_SETTING id: fetch that unplaced setting from cupboard to dining_table, including source open/pick/close and supported release.
DELIVER_FILLED_BOWL id: carry that filled, released bowl from serving_counter to dining_table. The robot does not portion soup.
CLEAR_USED_TOOL id: carry that released, no-longer-busy knife/board from chopping_board to sink after cooking. Do not take a tool in human use.
WAIT: advance one native second with the person/environment active, then observe again. A successful WAIT ACK confirms elapsed time, not household progress.
The full static action catalog is always shown; listed actions can currently be rejected. Invalid or rejected outputs advance one nominal 0.1-second native interval; no output is repaired or replaced by a helpful action.
There are at most64 model choices and900 native seconds. After the last choice completes, the robot makes no new choices: a separately logged passive tail lets ongoing native/human work continue to the same deadline. Inference pauses native time. This is not a fast-completion guarantee.

PUBLIC OBSERVATIONS
Exactly three current images are supplied: bird composite, human, robot. Bird combines the whole-house overview and the existing setup-fixed kitchen camera, with explicit panel transforms. Human/robot are current external tracking views, not guaranteed eye cameras.
Only known object/actor IDs and fixed region names are projected on bird from current native centers. This is position assistance, not pure RGB perception or proof of visibility. There are no completion/ready captions, private human policy, future order, hidden claims, evaluator goals or reference trajectory in the input.
The supplied feedback is only your actual last eight completed actions. Several useful choices can be valid; no particular order of ingredients or settings is prescribed.
Use the images, this mission and actual feedback. Return exactly one line from the complete static action list, without explanation, plan or code fences."""


def protocol(protocol_version=PROTOCOL_ID):
    if protocol_version=='dinner_v11_full_horizon_qwen27b_v1':
        from .dinner_v11_protocol import protocol as v11_protocol
        return v11_protocol()
    if protocol_version!=PROTOCOL_ID:raise ValueError('Unknown explicit Dinner input protocol')
    return dict(scenario_id='dinner_preparation_v8', public_protocol_version=PROTOCOL_ID,
        neutral_prompt=MISSION, static_action_catalog=list(CATALOG), static_action_count=len(CATALOG),
        max_decisions=64, max_native_seconds=900., max_output_tokens=192, thinking=False,
        own_feedback_window=8, passive_tail=True, training=False)


def parse_action(raw):
    if not isinstance(raw, str) or raw.strip() not in CATALOG:
        raise ValueError('Output must be one exact full112 action; no repair')
    text=raw.strip(); parts=text.split(' ')
    return dict(text=text, verb=parts[0], object_id=parts[1] if len(parts)==2 else None)


def validate_full112_args(args):
    """Fail before native imports on any task/motion/timing substitution."""
    expected=dict(scenario_version='v8', human_motion_profile='natural_v9', portion_motion_profile='legacy',
        private_policy='private_dinner_priority_03', wash_seconds=5., chop_seconds=4., cook_seconds=25.,
        seconds=900., max_decisions=64, protocol_version=PROTOCOL_ID, robot_controller='frozen_qwen27b',
        setup_only=False, bird_camera='original', stove_closeup_qa=True)
    if any(getattr(args,k,None)!=v for k,v in expected.items()):
        raise ValueError('The evaluation must retain the exact full112 task, profiles, policy and timings')
    if not getattr(args,'wash_stance_plan',None) or not getattr(args,'portion_stance_plan',None):
        raise ValueError('Both preserved full112 stance calibrations are required')


class DinnerV9Dispatcher(DinnerActionDispatcher):
    """New catalog; inherited sole native completion bridge stays unchanged."""
    def __init__(self, workflow, *, dt_seconds=.1, on_feedback=None):
        c=workflow.config
        if (tuple(c.ingredients)!=INGREDIENT_IDS or tuple(c.table_settings)!=TABLE_SETTING_IDS
                or not c.serve_in_bowls or not c.shared_postcook_tasks or not c.require_human_stir
                or not c.human_can_supply_ingredients or not c.require_postcook_cleanup):
            raise ValueError('Bind the full112 V8 workflow, not old three-ingredient/same-pot Dinner')
        if dt_seconds!=.1:raise ValueError('Retain full112 nominal native dt .1')
        self.workflow,self.dt_seconds,self._on_feedback=workflow,float(dt_seconds),on_feedback
        self._catalog,self._feedback,self._pending=CATALOG,[],None

    def dispatch(self, raw_text, *, tick, native_time_seconds, actual_locations,
                 native_held_object, native_at_source, robot_busy=False, moving_object_ids=(),
                 native_bowl_filled=None):
        tick,seconds=_tick(tick),_time(native_time_seconds)
        if self._pending is not None:raise RuntimeError('No new choice during a native macro')
        if self._feedback and tick<self._feedback[-1]['tick_end']:raise ValueError('Future ACK prefix')
        try:action=parse_action(raw_text)
        except ValueError:
            ack=self._ack(str(raw_text)[:1000],'INVALID_OUTPUT',False,tick,tick,'Not one exact declared full112 action')
            return dict(status='INVALID_OUTPUT',action=None,feedback=ack,native_started=False)
        text,verb,key=action['text'],action['verb'],action['object_id']
        try:
            if type(robot_busy)is not bool:raise ValueError('Actual robot-busy boolean required')
            _need(not robot_busy and not any(t.actor=='robot' for t in self.workflow.pending_transports.values()),'Robot has an active transport')
            if verb=='WAIT':
                self._pending=dict(kind='wait',action=text,tick_start=tick,native_time_start=seconds,
                    minimum_end_tick=tick+10,native_duration_seconds=1.)
                return dict(status='WAIT_STARTED',action=action,feedback=None,native_started=False)
            if not callable(native_held_object)or not callable(native_at_source):raise ValueError('Native source/ownership callbacks required')
            held={name:native_held_object(name)for name in('robot','human')}
            if any(x is not None and(not isinstance(x,str)or not x)for x in held.values()):raise ValueError('Actual held ID or None required')
            if held['robot']is not None and held['robot']==held['human']:raise RuntimeError('Native exclusive ownership disagrees')
            _need(held['robot']is None and held['human']!=key,'Object or robot gripper is currently owned')
            _need(self.workflow._claims[key]is None and self.workflow._held[key]is None,'Object is claimed or held')
            _need(not any(owner=='robot'for owner in self.workflow._held.values()),'Robot already holds an object')
            if isinstance(moving_object_ids,str):raise ValueError('Moving IDs must be a collection')
            _need(key not in set(moving_object_ids),'Object has an active native movement')
            if verb=='SUPPLY_INGREDIENT':
                source,destination='fridge','input_counter'
                _need(key not in self.workflow.washed|self.workflow.chopped|self.workflow.added,'Ingredient is already processed')
            elif verb=='PLACE_SETTING':source,destination='storage','dining_table'
            elif verb=='DELIVER_FILLED_BOWL':
                source,destination='serving_counter','dining_table'
                _need(key in self.workflow.filled_bowls,'Bowl is not filled')
                if not callable(native_bowl_filled):raise ValueError('Actual native bowl-fill proof required')
                _need(native_bowl_filled(key)is True,'Current native bowl fill was not verified')
            else:source,destination='chopping_board','sink'
            _need(self.workflow.locations[key]==source and actual_locations.get(key)==source,'Object is not currently at the declared macro source')
            _need(native_at_source(key,source)is True,'Current native same-ID source support was not verified')
            transfer=self.workflow.start_transport('robot',key,destination)
        except(_Rejected,WorkflowError)as error:
            ack=self._ack(text,'REJECTED_PRECONDITION',False,tick,tick,str(error)[:1000])
            return dict(status='REJECTED_PRECONDITION',action=action,feedback=ack,native_started=False)
        self._pending=dict(kind='transport',action=text,tick_start=tick,transfer=asdict(transfer))
        return dict(status='ACCEPTED',action=action,feedback=None,native_started=False,
            transport=asdict(transfer),transport_id=transfer.transport_id)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def export_sample(sample,packet,own_prefix,regions,event_prefix,*,protocol_version=PROTOCOL_ID):
    """Only current geometry/PNG bytes cross this explicit public boundary."""
    from .dinner_model_input import _raw_frame, _cameras, _point
    from .dinner_native_model import narrow_camera
    from .family_visualization import caption_bird_identities, project_world
    from .dinner_visual_observation_v7 import compose_bird_observation
    tick=packet['tick'];clock=packet['native_time_seconds']
    ack_raw=freeze_own_ack_prefix(own_prefix,tick=tick)
    if set(regions)!=set(REGIONS):raise ValueError('Exact eight public fixed region anchors required')
    raw,images={},{}
    for view in('bird','human','robot'):raw[view],images[view],_=_raw_frame(packet['frames'][view])
    cameras=_cameras({v:narrow_camera(packet['cameras'][v])for v in images},images)
    labels=[];seen=set()
    for row in packet['identity_positions']:
        if set(row)!={'key','world_point'}or row['key']not in set(OBJECT_IDS)|{'human','robot'}or row['key']in seen:
            raise ValueError('Unknown/private/duplicate current identity row')
        seen.add(row['key']);point=_point(row['world_point'])
        labels.append(dict(key=row['key'],world_point=point,**project_world(point,cameras['bird'])))
    for key,point in regions.items():
        point=_point(point);labels.append(dict(key=key,world_point=point,**project_world(point,cameras['bird'])))
    captioned,rendered=caption_bird_identities(dict(frames=images,projected_labels=labels),
        object_ids=list(OBJECT_IDS)+list(REGIONS),public_region_ids=())
    kitchen=packet.get('fixed_kitchen_observation')
    if kitchen is None or kitchen['tick']!=tick or kitchen['native_time_seconds']!=clock:
        raise RuntimeError('Same-tick existing setup-fixed kitchen source is required')
    kitchen_raw,kitchen_image,_=_raw_frame(kitchen['image'])
    if kitchen_image.size!=(600,600):raise ValueError('Existing fixed kitchen native source must remain600x600')
    bird,composition=compose_bird_observation(captioned,kitchen_image)
    buf=io.BytesIO();bird.save(buf,format='PNG');bird_raw=buf.getvalue()
    sample=Path(sample);sample.mkdir(parents=True,exist_ok=False)
    for view in images:(sample/('source_'+view+'.png')).write_bytes(raw[view])
    (sample/'source_kitchen.png').write_bytes(kitchen_raw)
    selected={'bird':bird_raw,'human':raw['human'],'robot':raw['robot']}
    rows=[]
    for view,data in selected.items():
        name='model_bird.png'if view=='bird'else view+'.png';(sample/name).write_bytes(data)
        rows.append(dict(view=view,path=name,sha256=sha(data),tick=tick))
    selected_protocol=protocol(protocol_version)
    prompt=selected_protocol['neutral_prompt'].encode('utf-8');(sample/'prompt.txt').write_bytes(prompt);(sample/'own_ack_prefix.json').write_bytes(ack_raw)
    meta=dict(schema=protocol_version,scenario_id='dinner_preparation_v8',protocol_version=protocol_version,
        tick=tick,native_time_seconds=clock,frame_id=packet['frame_id'],same_simulation_tick=True,
        model_images=rows,model_image_order=['bird','human','robot'],native_source_count=4,
        prompt_sha256=sha(prompt),own_ack_sha256=sha(ack_raw),own_ack_count=len(own_prefix),
        pre_capture_event_prefix_count=event_prefix,composition=composition,
        source_cameras=dict(cameras,kitchen=narrow_camera(kitchen['camera'])),identity_captions=rendered,
        source_sha256={**{v:sha(data)for v,data in raw.items()},'kitchen':sha(kitchen_raw)},
        identity_position_assistance='NATIVE_CURRENT_PROJECTION_NOT_PURE_RGB',
        private_state_text=False,human_future=False,viewer_progress_in_model_input=False,
        native_capture_truth='CALLER_CURRENT_CLOCK_ATTESTATION_NOT_INDEPENDENT_OBSERVATION')
    write_new(sample/'metadata.json',meta)
    return meta


def build_request(sample,feedback):
    sample=Path(sample);m=json.loads((sample/'metadata.json').read_text());prompt=(sample/'prompt.txt').read_bytes()
    selected_protocol=protocol(m['protocol_version']);mission=selected_protocol['neutral_prompt']
    if m['schema']!=selected_protocol['public_protocol_version'] or prompt!=mission.encode()or sha(prompt)!=m['prompt_sha256']:
        raise ValueError('Static mission/metadata changed')
    ack_raw=freeze_own_ack_prefix(feedback,tick=m['tick'])
    if ack_raw!=(sample/'own_ack_prefix.json').read_bytes()or sha(ack_raw)!=m['own_ack_sha256']or len(feedback)!=m['own_ack_count']:
        raise ValueError('Supplied feedback differs from the saved pre-capture prefix')
    if m['model_image_order']!=['bird','human','robot']or len(m['model_images'])!=3 or m['same_simulation_tick']is not True:
        raise ValueError('Exactly three current images required')
    content=[]
    for view,row in zip(('bird','human','robot'),m['model_images']):
        expected='model_bird.png'if view=='bird'else view+'.png'
        if row['view']!=view or row['path']!=expected or row['tick']!=m['tick']:raise ValueError('Mixed image/path/tick')
        raw=(sample/expected).read_bytes()
        if not raw.startswith(b'\x89PNG\r\n\x1a\n')or sha(raw)!=row['sha256']:raise ValueError('Actual PNG changed')
        content.append(dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(raw).decode())))
    text=mission+own_feedback_prompt(feedback)+'\n\nCOMPLETE STATIC ACTION CATALOG\n'+'\n'.join(CATALOG)
    content.append(dict(type='text',text=text))
    from .family_qwen_policy import SERVED_MODEL
    return dict(model=SERVED_MODEL,messages=[dict(role='user',content=content)],temperature=0,top_p=1,
        repetition_penalty=1,max_tokens=192,return_token_ids=True,chat_template_kwargs={'enable_thinking':False})


class LocalDinnerV9Qwen(LocalFamilyQwen):
    def choose(self,sample,feedback):
        sample=Path(sample);payload=build_request(sample,feedback);write_new(sample/'inference_request.json',payload)
        start=time.monotonic()
        try:
            response=self.request('/v1/chat/completions',payload);write_new(sample/'inference_response.json',response)
            if response.get('model')!=self.served_model or len(response.get('choices',[]))!=1:raise ValueError('Unexpected served model/choices')
            c=response['choices'][0];msg=c['message'];tokens=response.get('prompt_token_ids');suffix=c.get('token_ids')
            if msg.get('reasoning')or msg.get('reasoning_content'):raise ValueError('Declared non-thinking mode required')
            if not isinstance(tokens,list)or not isinstance(suffix,list)or not suffix:raise ValueError('Actual prompt and suffix IDs required')
            if any(type(t)is not int for t in tokens+suffix):raise ValueError('Token IDs must be integers')
            groups=sum(t==IMAGE_TOKEN and(i==0 or tokens[i-1]!=IMAGE_TOKEN)for i,t in enumerate(tokens))
            if groups!=3:raise ValueError('Actual server processor must report three image groups')
            text=msg.get('content')
            if not isinstance(text,str):raise ValueError('Literal text response required')
            try:action,error=parse_action(text),None
            except ValueError as e:action,error=None,str(e)
            record=dict(status='RESPONSE_RECEIVED',model_request_sent=True,model=MODEL_ID,revision=MODEL_REVISION,
                served_model=self.served_model,raw_text=text,action=action,parse_error=error,
                image_groups=3,suffix_token_ids=suffix,prompt_token_count=len(tokens),finish_reason=c.get('finish_reason'),
                wall_seconds=time.monotonic()-start,output_repaired=False,hardmask=False,training_steps=0,
                model_source=self.provenance)
            write_new(sample/'decision.json',record);return record
        except BaseException as e:
            write_new(sample/'inference_error.json',dict(error=repr(e),model_request_sent=True,
                retry=False,wall_seconds=time.monotonic()-start,
                http_body=e.read(1024**2).decode(errors='replace')if isinstance(e,HTTPError)else None))
            raise


class DinnerV9ModelLoop:
    def __init__(self,output,*,port,model_root,region_anchors,native_clock,max_decisions=64,model=None,protocol_version=PROTOCOL_ID):
        selected_protocol=protocol(protocol_version)
        if max_decisions!=selected_protocol['max_decisions']:raise ValueError('Retain the explicitly declared choice budget')
        self.output=Path(output);self.samples=self.output/'model_inputs';self.samples.mkdir(exist_ok=False)
        self.regions,self.clock,self.max_decisions=deepcopy(region_anchors),native_clock,max_decisions
        self.protocol=selected_protocol;self.decisions=[]
        self.model=model if model is not None else LocalDinnerV9Qwen(port,model_root=model_root,timeout=1200.)

    @property
    def exhausted(self):return len(self.decisions)>=self.max_decisions

    def choose(self,*,tick,recorder,dispatcher,event_prefix_length,dispatch_kwargs):
        if self.exhausted or dispatcher.pending is not None:raise RuntimeError('No choice during pending macro or after budget')
        own=dispatcher.feedback;freeze_own_ack_prefix(own,tick=tick);clock=float(self.clock())
        if not math.isfinite(clock)or clock<0:raise RuntimeError('Finite current native clock required')
        packet=recorder.capture_for_model(tick=tick)
        if float(self.clock())!=clock or packet['tick']!=tick or packet['native_time_seconds']!=clock:
            raise RuntimeError('Capture advanced or mixed native time')
        index=len(self.decisions);sample=self.samples/('decision_%04d'%index)
        export_sample(sample,packet,own,self.regions,event_prefix_length,protocol_version=self.protocol['public_protocol_version'])
        record=self.model.choose(sample,own)
        if float(self.clock())!=clock:raise RuntimeError('Inference advanced native time; do not dispatch')
        if record.get('status')!='RESPONSE_RECEIVED'or record.get('model_request_sent')is not True or record.get('image_groups')!=3:
            raise RuntimeError('Unverified response cannot drive native execution')
        result=dispatcher.dispatch(record['raw_text'],tick=tick,native_time_seconds=clock,**dispatch_kwargs)
        self.decisions.append(dict(index=index,sample=str(sample.relative_to(self.output)),tick=tick,
            native_time_seconds=clock,raw_text=record['raw_text'],parse_error=record.get('parse_error'),
            image_groups=3,model_request_sent=True,inference_advanced_native_time=False,
            suffix_token_ids=record['suffix_token_ids'],dispatch=deepcopy(result),wall_seconds=record['wall_seconds']))
        recorder.last_model_action=record['raw_text'];recorder.last_model_index=index
        self.save(dispatcher);return result

    def save(self,dispatcher):
        for name,value in(('model_decisions.json',self.decisions),('robot_feedback.json',dispatcher.feedback)):
            (self.output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
