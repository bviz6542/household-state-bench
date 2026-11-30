"""Bind saved observation-probe sources only; never query a model or simulator.

The resolved bundle remains PENDING annotation. Private sources and original
answers stay under operator/, never in the public four-question prompt. Source
files are read and snapshotted byte-for-byte, not modified or re-simulated.
"""
import argparse
import base64
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path,PurePosixPath
import struct

IMAGE_ORDER=['bird','human','robot']
ACK_FIELDS={'action','outcome','success','tick_start','tick_end','detail'}
ACK_HEADER='\n\nYOUR ACTUAL PAST ACTIONS AND ACKNOWLEDGEMENTS\n'
ACTION_HEADER='\n\nChoose exactly one action line from the same complete static list:\n'
STATIC_FIELDS=['public_mission','bag_assignments','object_ids','public_region_semantics','public_mechanics']
QUESTION_KEYS=['bag_on_pack_station','bags_on_ready_station','loose_items_on_pack_station','human_held_object']


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def inside(root,relative):
    require(isinstance(relative,str)and relative and '\\'not in relative and ':'not in relative,'Invalid relative source path')
    parts=PurePosixPath(relative)
    require(not parts.is_absolute()and all(p not in ('..','.')for p in parts.parts),'Source path escapes its root')
    path=(root/Path(*parts.parts)).resolve()
    require(path.is_relative_to(root.resolve()),'Source symlink escapes its root')
    return path


def dump(path,value):
    with Path(path).open('x',encoding='utf-8')as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


class Sources:
    def __init__(self):self.rows={}
    def raw(self,name,path,optional=False):
        if optional and not path.is_file():return None
        require(path.is_file(),'Missing source: '+str(path))
        raw=path.read_bytes();self.rows[name]={'path':str(path),'bytes':len(raw),'sha256':sha(raw),'raw':raw}
        return raw
    def json(self,name,path,optional=False):
        raw=self.raw(name,path,optional)
        return None if raw is None else json.loads(raw)
    def recheck(self):
        for row in self.rows.values():
            require(sha(Path(row['path']).read_bytes())==row['sha256'],'Source changed during resolution: '+row['path'])
    def snapshot(self,out):
        out.mkdir(parents=True)
        result={}
        for number,(name,row)in enumerate(self.rows.items()):
            suffix=Path(row['path']).suffix or '.bytes';filename='%02d_'%number+name+suffix
            (out/filename).write_bytes(row['raw'])
            result[name]={key:row[key]for key in ('path','bytes','sha256')}
            result[name]['snapshot']=filename
        return result


def validate_acks(rows):
    require(isinstance(rows,list)and len(rows)<=8,'Expected original last up-to-eight ACKs')
    for row in rows:
        require(isinstance(row,dict)and set(row)==ACK_FIELDS,'Unexpected fields in own execution ACK')
        require(type(row['success'])is bool and type(row['tick_start'])is int and type(row['tick_end'])is int
                and 0<=row['tick_start']<=row['tick_end'],'Invalid ACK interval')
        require(row['outcome']in('SUCCESS','REJECTED_PRECONDITION','INVALID_OUTPUT','WAIT_COMPLETED'),'Unknown ACK outcome')
        require(all(isinstance(row[key],str)and len(row[key])<=1000 for key in ('action','detail')),'Invalid ACK text')


def original_ack_block(text,saved_prompt,source_protocol):
    require(isinstance(text,str)and text.startswith(saved_prompt),'Original request/public-prompt prefix mismatch')
    suffix=text[len(saved_prompt):]
    require(suffix.startswith(ACK_HEADER),'Original ACK header is not at its known request boundary')
    body=suffix[len(ACK_HEADER):]
    rows,end=json.JSONDecoder().raw_decode(body)
    validate_acks(rows)
    bags={row['id']for row in source_protocol['bag_assignments']}
    items=[item for item in source_protocol['object_ids']if item not in bags]
    actions=['SUPPLY_ITEM '+item for item in items]+['RETURN_ITEM '+item for item in items]
    actions+=['DELIVER_READY_BAG '+row['id']for row in source_protocol['bag_assignments']]+['WAIT']
    require(body[end:]==ACTION_HEADER+'\n'.join(actions),'Original request action tail differs from its static catalog')
    return rows,body[:end]


def bind_case(source_root,case,plan):
    sources=Sources();batch=inside(source_root,case['source_run']);episode=inside(batch,case['episode'])
    controller=sources.json('controller_config',batch/'controller_config.json',optional=True)
    summary=sources.json('batch_summary',batch/'summary.json',optional=True)
    state=sources.json('controller_state',batch/'controller_state.json',optional=True)
    if summary and summary.get('status')=='ERROR':return None,dict(reason='SKIP_INFRASTRUCTURE_NOT_COMPARABLE')
    if not(summary and summary.get('status')=='COMPLETED_THREE_PILOTS'and summary.get('error')is None
           and state and state.get('status')=='COMPLETED_THREE_PILOTS'and state.get('gpu_lock_held')is False):
        return None,dict(reason='SKIP_SOURCE_BATCH_NOT_CLOSED')
    sample=inside(episode,plan['selection']['decision_directory'])
    if not sample.is_dir():return None,dict(reason='MISSING_NOT_SELECTED_INCOMPLETE')
    result=sources.json('episode_result',episode/'result.json',optional=True)
    if (episode/'failure.json').exists()or result and result.get('status')in('ERROR','INFRASTRUCTURE_ERROR'):
        return None,dict(reason='SKIP_INFRASTRUCTURE_NOT_COMPARABLE')
    if not(result and result.get('status')in('COMPLETE','DECISION_LIMIT','TASK_TIMEOUT')):
        return None,dict(reason='MISSING_NOT_SELECTED_INCOMPLETE')
    cleanup=sources.json('owned_cleanup',episode/'owned_cleanup.json',optional=True)
    if not cleanup or cleanup.get('owned_environment_closed')is not True:
        return None,dict(reason='MISSING_NOT_SELECTED_INCOMPLETE')
    require(controller and controller.get('condition')=='identity_captioned','Selected source condition is not the declared image-only baseline')
    version=controller.get('protocol_version')or'v2'
    require(version==case['source_input_protocol'],'Selected source protocol differs from the fixed case')
    required=[sample/'metadata.json',sample/'prompt.txt',sample/'inference_request.json',episode/'events.json',
              episode/'robot_feedback.json',episode/'model_decisions.json']
    if not all(path.is_file()for path in required):return None,dict(reason='MISSING_NOT_SELECTED_INCOMPLETE')
    meta=sources.json('decision_metadata',sample/'metadata.json')
    require(meta.get('condition')=='identity_captioned'and meta.get('protocol_version')==version,'Original input condition/version mismatch')
    require(meta.get('model_image_order')==IMAGE_ORDER and meta.get('raw_image_order')==IMAGE_ORDER,'Original image order is not bird,human,robot')
    require(meta.get('viewer_progress_in_model_inputs')is False and meta.get('future_human_plan_included')is False
            and meta.get('privileged_current_state',False)is False,'Original input contains privileged/viewer state')
    tick,seconds,ack_id=meta.get('tick'),meta.get('native_time_seconds'),meta.get('ack_id')
    require(type(tick)is int and tick>=0 and type(seconds)in(int,float)and math.isfinite(seconds)
            and type(ack_id)is int and ack_id>=0,'Invalid original input instant')
    request=sources.json('original_inference_request',sample/'inference_request.json')
    require(request.get('model')=='qwen3.8-27b','Unexpected original model endpoint identity')
    messages=request.get('messages',[])
    require(len(messages)==1 and messages[0].get('role')=='user','Unexpected original message structure')
    parts=messages[0].get('content',[])
    require(len(parts)==4 and[row.get('type')for row in parts]==['image_url']*3+['text'],'Original request does not contain exactly three images and text')
    prompt_raw=sources.raw('original_public_prompt',sample/'prompt.txt')
    require(meta.get('prompt',{}).get('sha256')==sha(prompt_raw),'Original public-prompt SHA mismatch')
    filename='inference_protocol_'+version+'.json'
    relative='src/household_state_bench/data/scenarios/family_travel_packing_v2/'+filename
    snapshot=inside(episode,'source_snapshot/'+relative)
    protocol_path=snapshot if snapshot.is_file()else inside(source_root,relative)
    source_protocol=sources.json('original_input_protocol',protocol_path)
    require(meta.get('protocol_sha256_kind')=='packaged_file_bytes'
            and meta.get('protocol_sha256')==sources.rows['original_input_protocol']['sha256'],'Original input protocol SHA mismatch')
    history,verbatim=original_ack_block(parts[3]['text'],prompt_raw.decode('utf-8'),source_protocol)
    events=sources.json('events',episode/'events.json');feedback=sources.json('robot_feedback',episode/'robot_feedback.json')
    require(isinstance(events,list)and ack_id<=len(events)and isinstance(feedback,list),'Invalid original ACK/event files')
    prefix=events[:ack_id];prior=[]
    for row in prefix:
        require(type(row.get('tick'))is int and row['tick']<=tick,'Pre-query event prefix contains a later tick')
        require(type(row.get('native_time_seconds'))in(int,float)and row['native_time_seconds']<=seconds+1e-7,
                'Pre-query event prefix contains later native time')
        if row.get('event')=='qwen_execution_feedback':
            require(ACK_FIELDS<=set(row),'Native execution ACK is missing public feedback fields')
            prior.append({key:row[key]for key in ACK_FIELDS})
    require(feedback[:len(prior)]==prior,'Original feedback/event prefix mismatch')
    require(history==prior[-8:],'Saved request history differs from its exact pre-query last-eight ACK prefix')
    require(all(row['tick_end']<=tick for row in history),'Request history contains a future execution outcome')
    decisions=sources.json('model_decisions',episode/'model_decisions.json')
    require(isinstance(decisions,list),'Invalid saved model decision list')
    selected=[row for row in decisions if row.get('decision_index')==case['decision_index']]
    require(len(selected)==1 and selected[0].get('tick')==tick
            and selected[0].get('native_time_seconds')==seconds,'Selected response and original input instant differ')
    image_rows=meta.get('model_images',[]);require(len(image_rows)==3,'Missing original model image rows')
    images=[]
    for index,(name,row,part)in enumerate(zip(IMAGE_ORDER,image_rows,parts[:3]),1):
        require(row.get('view')==name,'Original model image identity/order mismatch')
        raw=sources.raw('model_image_'+str(index),inside(sample,row['path']))
        require(raw.startswith(b'\x89PNG\r\n\x1a\n')and len(raw)>=24 and raw[12:16]==b'IHDR','Expected original PNG bytes')
        width,height=struct.unpack('>II',raw[16:24])
        require([width,height]==[row.get('width'),row.get('height')]and sha(raw)==row.get('sha256'),'Original image dimensions/SHA mismatch')
        url=part.get('image_url',{}).get('url','');require(url.startswith('data:image/png;base64,'),'Original image URI is not local PNG')
        require(base64.b64decode(url.split(',',1)[1],validate=True)==raw,'Original request image bytes differ from the selected image')
        images.append(dict(order=index,view=name,raw=raw,width=width,height=height,sha256=sha(raw)))
    for name,path in [('initial_geometry','initial_geometry.json'),('private_decision_contexts','private_analysis/decision_contexts.json'),
                      ('native_state_provenance','decisions/0063/native_state_provenance.json')]:
        sources.json(name,inside(episode,path),optional=True)
    sources.recheck()
    return dict(sources=sources,images=images,history=history,history_verbatim=verbatim,
                tick=tick,native_time_seconds=seconds,ack_id=ack_id,pre_query_ack_count=len(prior),
                event_prefix_sha256=sha(json.dumps(prefix,ensure_ascii=False,separators=(',',':')).encode('utf-8')),
                camera_metadata=meta.get('current_source_provenance',{}).get('camera_metadata')) ,None


def resolve(plan_path,source_root,out):
    source_root=Path(source_root).resolve();out=Path(out).resolve();plan_path=Path(plan_path).resolve()
    require(not out.exists(),'Output directory already exists; preserve it and choose a fresh directory')
    plan_raw=plan_path.read_bytes();plan=json.loads(plan_raw)
    require(plan.get('schema')=='family_selected_observation_probe_plan_v1'and plan['selection']['decision_index']==63
            and plan['selection']['decision_directory']=='decisions/0063','Unsupported probe plan/selection')
    cases=plan['operator_only_cases']
    require(len(cases)==plan['selection']['expected_slots']==6 and len({row['case_id']for row in cases})==6,'Plan must retain its six fixed slots')
    require(all(row['decision_index']==63 for row in cases),'Per-case selection differs from the plan')
    require([row['key']for row in plan['questions']]==QUESTION_KEYS,'Expected only the four predeclared state questions')
    require(plan['model_visible_input']['static_fields_identical_across_all_cases']==STATIC_FIELDS,'Unexpected static-context whitelist')
    for case in cases:require(not out.is_relative_to(inside(source_root,case['source_run'])),'Output cannot modify a selected immutable source batch')
    protocol_path=inside(source_root,plan['model_visible_input']['static_context_source'])
    protocol_raw=protocol_path.read_bytes();protocol=json.loads(protocol_raw)
    static={key:protocol[key]for key in STATIC_FIELDS}
    require(protocol.get('public_protocol_version')=='v4'and len(static['object_ids'])==16
            and len(static['public_mechanics'])==2,'Static context is not the declared public-mechanics protocol')
    out.mkdir(parents=True,exist_ok=False);operator=out/'operator';operator.mkdir()
    authoring=operator/'authoring_snapshot';authoring.mkdir()
    (authoring/'plan.original.json').write_bytes(plan_raw);(authoring/'public_context_protocol.original.json').write_bytes(protocol_raw)
    manifest=dict(schema='family_observation_resolved_sources_v1',status='SOURCES_RESOLVED_PENDING_ANNOTATION',
        resolved_at_utc=datetime.now(timezone.utc).isoformat(),plan_sha256=sha(plan_raw),static_protocol_sha256=sha(protocol_raw),
        source_root=str(source_root),model_requests=0,runner_implemented=False,annotation_status='PENDING',
        model_query_permitted=False,requires_completed_frozen_annotation_manifest=True,cases=[])
    annotation=dict(schema='family_observation_annotation_template_v1',status='PENDING',model_requests=0,cases=[])
    for number,case in enumerate(cases,1):
        anonymous='case%02d'%number
        try:bound,skip=bind_case(source_root,case,plan)
        except (OSError,ValueError,KeyError,TypeError,IndexError)as error:
            bound=None;skip=dict(reason='SOURCE_BINDING_MISMATCH',error=type(error).__name__+': '+str(error))
        record=dict(anonymous_case=anonymous,operator_source_case=case,status='SKIP'if skip else'ELIGIBLE')
        if skip:record.update(skip);manifest['cases'].append(record);continue
        public=out/anonymous;public.mkdir();private=operator/anonymous;private.mkdir()
        image_manifest=[]
        for image in bound['images']:
            filename='image'+str(image['order'])+'.png';(public/filename).write_bytes(image['raw'])
            image_manifest.append({key:image[key]for key in ('order','view','width','height','sha256')})
            image_manifest[-1]['file']=filename
        prompt=dict(instruction=plan['fixed_instruction'],image_order=IMAGE_ORDER,public_context=static,
                    own_prior_robot_feedback=bound['history'],questions=plan['questions'])
        dump(public/'prompt.json',prompt)
        text=(plan['fixed_instruction']+'\n\nPUBLIC CONTEXT\n'+json.dumps(static,ensure_ascii=False,sort_keys=True)
              +ACK_HEADER+bound['history_verbatim']+'\n\nFOUR CURRENT-STATE QUESTIONS\n'
              +json.dumps(plan['questions'],ensure_ascii=False,sort_keys=True)+'\n')
        with (public/'prompt.txt').open('x',encoding='utf-8')as stream:stream.write(text)
        provenance=dict(source_case=case,source_files=bound['sources'].snapshot(private/'source_snapshots'),
            tick=bound['tick'],native_time_seconds=bound['native_time_seconds'],ack_id=bound['ack_id'],
            event_cutoff='events[:ack_id], not tick-only',pre_query_ack_count=bound['pre_query_ack_count'],
            event_prefix_sha256=bound['event_prefix_sha256'],history_verbatim_sha256=sha(bound['history_verbatim'].encode('utf-8')),
            camera_metadata=bound['camera_metadata'],model_input=False,ground_truth_created=False)
        dump(private/'source_provenance.json',provenance)
        record.update(images=image_manifest,tick=bound['tick'],native_time_seconds=bound['native_time_seconds'],
            ack_id=bound['ack_id'],prompt_json_sha256=sha((public/'prompt.json').read_bytes()),
            prompt_text_sha256=sha((public/'prompt.txt').read_bytes()),annotation_status='PENDING')
        manifest['cases'].append(record)
        annotation['cases'].append(dict(anonymous_case=anonymous,annotation_status='PENDING',
            questions=[dict(key=row['key'],scorable=None,reference=None,visibility=None,evidence=[],uncertainty=None)for row in plan['questions']]))
    manifest['eligible_cases']=sum(row['status']=='ELIGIBLE'for row in manifest['cases'])
    manifest['skipped_cases']=6-manifest['eligible_cases']
    if any(row.get('reason')=='SOURCE_BINDING_MISMATCH'for row in manifest['cases']):manifest['status']='SOURCE_BINDING_ERRORS_PENDING_REVIEW'
    dump(operator/'annotation_manifest.template.json',annotation);dump(out/'resolved_manifest.json',manifest)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path(__file__).resolve().parents[1]/'configs/family_observation_probe_v1.plan.json')
    parser.add_argument('--source-root',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();manifest=resolve(args.plan,args.source_root,args.out)
    print(json.dumps({key:manifest[key]for key in ('status','eligible_cases','skipped_cases','annotation_status','model_requests')}))
    return 1 if manifest['status']=='SOURCE_BINDING_ERRORS_PENDING_REVIEW'else 0


if __name__=='__main__':raise SystemExit(main())
