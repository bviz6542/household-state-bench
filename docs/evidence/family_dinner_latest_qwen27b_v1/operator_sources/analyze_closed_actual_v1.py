"""Small stdlib posthoc of this CLOSED latest-family/latest-dinner archive.

Reads only downloaded existing evidence. No extraction, inference, simulator,
tokenizer, media decoding, old audit, retry, output repair or raw-file mutation.
Checks saved-wire/link arithmetic; it does not verify GPU argmax or hidden CoT.
"""
import argparse
import ast
import base64
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

MODEL='Qwen/Qwen3.8-27B'
REVISION='1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
FEEDBACK_HEADER='\n\nYOUR ACTUAL PAST ACTIONS AND ACKNOWLEDGEMENTS\n'
OWN_FIELDS={'action','outcome','success','tick_start','tick_end','detail'}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
    return h.hexdigest()
def need(ok,message):
    if not ok:raise ValueError(message)


def relative_file(root,rel):
    p=PurePosixPath(str(rel).replace('\\','/'))
    need(not p.is_absolute()and'..'not in p.parts,'Unsafe saved relative path: '+str(rel))
    result=Path(root).joinpath(*p.parts).resolve()
    need(result.is_relative_to(Path(root).resolve()),'Saved path escaped case')
    return result


class Evidence:
    def __init__(self,snapshot,source_root):
        self.root=Path(snapshot).resolve();self.source_root=Path(source_root).resolve()if source_root else None
        self.manifest=read(self.root/'export_manifest.json');self.sources={}

    def source(self,case,rel,expected):
        candidates=[case/'source_snapshot'/rel,case/'evaluation_source_snapshot'/rel]
        if self.source_root:candidates.append(self.source_root/rel)
        for row in self.manifest.get('files',[]):
            original=row.get('source_path','').replace('\\','/')
            if original.endswith('/'+rel)and row.get('sha256')==expected:
                candidates.append(relative_file(self.root,row['path']))
        for p in candidates:
            if p.is_file()and file_sha(p)==expected:
                self.sources[rel]=dict(path=str(p),sha256=expected)
                return p
        raise ValueError('Exact frozen source unavailable: '+rel)


def literal_constant(path,name):
    tree=ast.parse(Path(path).read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node,ast.Assign)and any(isinstance(t,ast.Name)and t.id==name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('Missing literal public source constant '+name)


def public_contract(task,case,evidence):
    if task=='family':
        plan=read(case/'qwen_evaluation_plan_exact.json')
        pins={r['path']:r['sha256']for r in plan['source_files']}
        rel='src/household_state_bench/data/scenarios/family_travel_livingroom_v3/inference_protocol.json'
        base=read(evidence.source(case,rel,pins[rel]))
        rel='src/household_state_bench/family_livingroom_qwen_evaluation.py'
        tree=ast.parse(evidence.source(case,rel,pins[rel]).read_text(encoding='utf-8'))
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='evaluation_protocol')
        aug=next(n for n in fn.body if isinstance(n,ast.AugAssign))
        need(isinstance(aug.value,ast.BinOp)and isinstance(aug.value.op,ast.Mod),'Unexpected evaluation public limit formatter')
        suffix=ast.literal_eval(aug.value.left)%(plan['max_decisions'],plan['max_seconds'])
        catalog=base['complete_static_grammar']
        prompt=base['neutral_prompt']+suffix+'\n\nComplete static action list:\n'+'\n'.join(catalog)+'\n'
        return dict(prompt=prompt,catalog=catalog,max_seconds=plan['max_seconds'],max_decisions=plan['max_decisions'],
            model=plan['model'],revision=plan['revision'],private_policy=plan['private_policy'],
            catalog_binding_scope='Exact SHA-pinned packaged public protocol JSON')
    freeze=read(case/'execution_freeze.json');plan=freeze['plan'];p=read(case/'public_protocol.json')
    rel='src/household_state_bench/dinner_v9_qwen.py';source=evidence.source(case,rel,plan['source_sha256'][rel])
    mission=literal_constant(source,'MISSION')
    need(p['neutral_prompt']==mission and p['scenario_id']=='dinner_preparation_v8','Dinner mission/source mismatch')
    need(p['static_action_count']==17 and len(p['static_action_catalog'])==17,'Expected saved published17action catalog')
    return dict(prompt=mission,catalog=p['static_action_catalog'],max_seconds=plan['native_controls']['seconds'],
        max_decisions=plan['native_controls']['max_decisions'],model=plan['model'],revision=plan['revision'],
        private_policy=plan['native_controls']['private_policy'],
        catalog_binding_scope='Saved published public_protocol.json17action list; compared to every wire request, not independently rederived from Python CATALOG')


def own_prefix(rows,count,tick):
    need(len(rows)>=count,'Missing previous actual completed own ACK')
    selected=rows[:count][-8:]
    for row in selected:
        need(set(row)==OWN_FIELDS,'Unknown/private own ACK field')
        need(type(row['success'])is bool and type(row['tick_start'])is int and type(row['tick_end'])is int
            and 0<=row['tick_start']<=row['tick_end']<=tick,'Future/incomplete own ACK')
        need(all(isinstance(row[k],str)for k in('action','outcome','detail')),'Malformed own ACK text')
    return selected


def video_clock(case,task):
    path=case/'frame_metadata.jsonl';rows={};count=0;final_holds=0;last_native=None
    if not path.is_file():return {},dict(declared_fps=10,metadata_rows=0,final_hold_rows=0,
        mapping_scope='No frame metadata; no video-clock linkage claimed')
    with path.open(encoding='utf-8')as f:
        for line in f:
            r=json.loads(line);count+=1
            if r.get('final_hold'):final_holds+=1;continue
            tick=r['tick'];index=r.get('frame_index',r.get('frame_id'))
            need(type(index)is int and index>=0,'Missing actual encoded frame index')
            need(tick not in rows,'Duplicate primary native tick in video metadata')
            now=r['native_time_seconds'];need(math.isfinite(now),'Invalid metadata native time')
            if last_native is not None:need(now>=last_native,'Native metadata clock reversed')
            last_native=now;rows[tick]=dict(frame_index=index,native_seconds=now)
    if task=='family':fps=read(case/'recording_manifest.json')['fps']
    else:fps=(read(case/'result.json')if(case/'result.json').is_file()else{}).get('video',{}).get('fps',10)
    need(type(fps)in(int,float)and fps>0,'Missing positive declared FPS')
    return rows,dict(declared_fps=fps,metadata_rows=count,final_hold_rows=final_holds,
        mapping_scope='Saved metadata frame_index/FPS only, not a repeated MP4 decode or same-tick pixel identity proof')


def sample_for(case,task,index,row):
    return(case/'model_input_samples'/('decision_%04d'%index)if task=='family'
        else relative_file(case,row['sample']))


def request_inventory(case,task,decisions):
    root=case/('model_input_samples'if task=='family'else'model_inputs')
    requests={p.parent.resolve():p for p in root.glob('decision_*/inference_request.json')}
    responses={p.parent.resolve():p for p in root.glob('decision_*/inference_response.json')}
    recorded={sample_for(case,task,i,r).resolve()for i,r in enumerate(decisions)}
    def describe(sample):
        row=dict(sample_path=str(sample),sample_index=int(sample.name.rsplit('_',1)[1]),
            request_present=sample in requests,response_present=sample in responses,
            native_decision_recorded=sample in recorded,client_decision_file_present=(sample/'decision.json').is_file())
        try:
            m=read(sample/'metadata.json');row.update(tick=m.get('tick'),native_seconds=m.get('native_time_seconds'))
        except Exception as error:row['metadata_read_error']=repr(error)
        return row
    response_rows=[describe(p)for p in sorted(responses,key=lambda p:int(p.name.rsplit('_',1)[1]))]
    return dict(saved_requests=len(requests),saved_completed_response_files=len(responses),
        completed_responses_without_top_native_decision=[describe(p)for p in sorted(set(responses)-recorded)],
        requests_without_completed_response=[describe(p)for p in sorted(set(requests)-set(responses))],
        responses_without_request=[describe(p)for p in sorted(set(responses)-set(requests))],
        recorded_decisions_without_response=[describe(p)for p in sorted(recorded-set(responses))],
        last_completed_response_metadata=None if not response_rows else response_rows[-1],
        inventory_scope='Saved HTTP response files are not by themselves verified native decisions or accepted actions.')


def wire_check(sample,row,task,index,feedback,contract,frames,fps):
    request=read(sample/'inference_request.json');response=read(sample/'inference_response.json')
    record=read(sample/'decision.json');meta=read(sample/'metadata.json')
    need(len(request.get('messages',[]))==1 and request['messages'][0]['role']=='user','Unexpected request role/context')
    parts=request['messages'][0]['content']
    need(len(parts)==4 and[x.get('type')for x in parts]==['image_url']*3+['text'],'Exactly three PNGs and one public text required')
    need(request.get('temperature')==0 and request.get('top_p')==1 and request.get('repetition_penalty')==1
        and request.get('max_tokens')==192 and request.get('return_token_ids')is True
        and request.get('chat_template_kwargs')=={'enable_thinking':False},'Changed greedy192/nonthinking generation controls')
    selected=own_prefix(feedback,index,row['tick'])
    static=(sample/'prompt.txt').read_text(encoding='utf-8')
    need(static==contract['prompt'],'Saved static prompt differs from exact frozen public source')
    ack=FEEDBACK_HEADER+json.dumps(selected,ensure_ascii=False)
    text=contract['prompt']+ack
    if task=='dinner':text+='\n\nCOMPLETE STATIC ACTION CATALOG\n'+'\n'.join(contract['catalog'])
    need(parts[3]['text']==text,'Wire text differs from exact static mission/catalog+actual previous own8ACKs')
    need(meta['model_image_order']==['bird','human','robot']and len(meta['model_images'])==3,'Wrong saved image count/order')
    need(meta['tick']==row['tick']and meta['native_time_seconds']==row['native_time_seconds'],'Model sample/decision native clock mismatch')
    if task=='family':
        need(meta.get('viewer_progress_in_model_inputs')is False and meta.get('future_human_plan_included')is False
            and meta.get('current_caption_facts')is None,'Private/dynamic text metadata differs')
    else:
        need(meta.get('private_state_text')is False and meta.get('human_future')is False
            and meta.get('viewer_progress_in_model_input')is False,'Private/dynamic text metadata differs')
        prefix=json.loads((sample/'own_ack_prefix.json').read_text(encoding='utf-8'))
        need(prefix==feedback[:index],'Saved full pre-capture own ACK prefix differs')
    image_hashes=[]
    for view,part,image in zip(('bird','human','robot'),parts[:3],meta['model_images']):
        expected='model_bird.png'if view=='bird'else view+'.png'
        need(image['view']==view and image['path']==expected,'Unexpected saved model PNG path')
        raw=relative_file(sample,expected).read_bytes();url=part['image_url']['url'];prefix='data:image/png;base64,'
        need(url.startswith(prefix),'Expected PNG data URI')
        actual=base64.b64decode(url[len(prefix):],validate=True)
        need(raw==actual and raw.startswith(b'\x89PNG\r\n\x1a\n'),'Wire PNG differs from exact saved model PNG')
        h=hashlib.sha256(raw).hexdigest();need(h==image['sha256'],'Saved model image hash differs')
        image_hashes.append(dict(view=view,sha256=h))
    need(len(response.get('choices',[]))==1,'Exactly one returned completion required')
    choice=response['choices'][0];message=choice['message'];raw_text=message['content'];ids=choice.get('token_ids')
    need(not message.get('reasoning')and not message.get('reasoning_content'),'Unexpected exposed reasoning channel')
    need(isinstance(raw_text,str)and isinstance(ids,list)and 1<=len(ids)<=192
        and all(type(x)is int and x>=0 for x in ids),'Original suffix IDs/text missing')
    need(choice.get('finish_reason')in('stop','length'),'Unknown completion stop')
    need(record['raw_text']==raw_text and response.get('model')==request['model'],'Raw response/decision/server text mismatch')
    top=row['reply']if task=='family'else row
    need(top['raw_text']==raw_text,'Top-level model decision differs from saved response')
    if task=='family':
        suffix=read(sample/'suffix_receipt.json')
        need(suffix['token_ids']==ids and suffix['raw_text']==raw_text and suffix['finish_reason']==choice['finish_reason'],
            'Original suffix receipt mismatch')
    else:need(record['suffix_token_ids']==ids==row['suffix_token_ids'],'Original suffix list mismatch')
    parsed=raw_text.strip()if raw_text.strip()in contract['catalog']else None
    expected=record.get('action');need((expected or{}).get('text')==parsed,'Strict action parsing differs; no repair allowed')
    need(record.get('output_repaired')is False and record.get('hardmask')is False,'Output repair/hardmask flag differs')
    timing=frames.get(row['tick']);need(timing is not None,'No matching actual video frame tick')
    need(abs(timing['native_seconds']-row['native_time_seconds'])<1e-7,'Native/video-metadata clock differs')
    return dict(index=index,tick=row['tick'],native_seconds=row['native_time_seconds'],
        encoded_frame_index=timing['frame_index'],encoded_seconds=timing['frame_index']/fps,
        raw_text=raw_text,strict_action=parsed,format_valid=parsed is not None,
        suffix_ids=ids,suffix_finish_reason=choice['finish_reason'],selected_own_ACK_count=len(selected),
        selected_own_ACKs=selected,model_images=image_hashes,
        request_path=str(sample/'inference_request.json'),response_path=str(sample/'inference_response.json'),
        sample_path=str(sample),wire_3PNG_and_static_own8_text_equal=True,
        token_scope='Original saved suffix lists/text linked; no tokenizer decode, model forward, argmax or hidden-thinking verification')


def case_analysis(task,evidence):
    case=evidence.root/'cases'/task
    if not(case/'end_result.json').is_file():return dict(task=task,status='NO_PUBLISHED_END_RESULT',scored=False)
    end=read(case/'end_result.json');result=read(case/'result.json')if(case/'result.json').exists()else{}
    evaluation=read(case/'evaluation_result.json')if(case/'evaluation_result.json').exists()else{}
    decisions=read(case/'model_decisions.json')if(case/'model_decisions.json').exists()else[]
    feedback=read(case/'robot_feedback.json')if(case/'robot_feedback.json').exists()else[]
    inventory=request_inventory(case,task,decisions)
    try:contract=public_contract(task,case,evidence)
    except Exception as error:
        return dict(task=task,analysis_status='CLOSED_RAW_PRESERVED_PUBLIC_SOURCE_CONTRACT_UNAVAILABLE',
            classification=end.get('classification'),owned_environment_closed=end.get('owned_environment_closed'),
            current_terminal_after_close=False,scored=False,error=end.get('error'),
            linkage_error=repr(error),model_calls=end.get('model_calls'),dispatched_decisions=len(decisions),
            request_response_inventory=inventory,
            note='Missing setup/raw contract cannot manufacture a model task failure or linkage PASS.')
    frames,video=video_clock(case,task)
    rows=[];failures=[]
    for i,row in enumerate(decisions):
        sample=sample_for(case,task,i,row)
        try:rows.append(wire_check(sample,row,task,i,feedback,contract,frames,video['declared_fps']))
        except Exception as e:failures.append(dict(index=i,sample=str(sample),error=repr(e)))
    request_count,response_count=inventory['saved_requests'],inventory['saved_completed_response_files']
    successes=[r for r in feedback if r['outcome']=='SUCCESS'];explicit_wait=sum(r['strict_action']=='WAIT'for r in rows)
    if task=='family':
        passive=read(case/'passive_tail.json')if(case/'passive_tail.json').exists()else[]
        tail=dict(kind='DECLARED_LITERAL_WAITS_NOT_MODEL',start_tick=evaluation.get('passive_tail_started_tick'),
            completed_intervals=len(passive),recorded_native_ticks=sum(r['tick_end']-r['tick_start']for r in passive),
            source=str(case/'passive_tail.json'),not_added_to_model_choices=True)
        current=evaluation.get('private_current_progress',result.get('private_progress'))
        clock=evaluation.get('native_elapsed_seconds',result.get('native_time_seconds'))
    else:
        events=read(case/'events.json')if(case/'events.json').exists()else[]
        starts=[r for r in events if r.get('type')=='passive_tail_started']
        tail=dict(kind='PASSIVE_NO_NEW_ROBOT_CHOICES_NOT_MODEL_WAIT',start_events=starts,
            start_tick=None if not starts else starts[0]['tick'],
            native_start_seconds=None if not starts else starts[0]['native_time_seconds'],
            source=str(case/'events.json'),not_added_to_model_choices=True)
        current=dict(workflow=result.get('workflow'),final_native_on_dining_table=result.get('final_native_on_dining_table'),
            source_containers_closed=result.get('source_containers_closed'),both_actors_empty_handed=result.get('both_actors_empty_handed'))
        clock=result.get('world_time_seconds')
    classification=end['classification']
    runtime_interrupted=classification.startswith('UNSCORED')or end.get('error')is not None
    closed=end.get('owned_environment_closed')is True
    current_terminal=end.get('current_terminal')is True and closed and not runtime_interrupted
    counts=dict(completed_responses=response_count,saved_requests=request_count,dispatched_decisions=len(decisions),
        wire_linked_decisions=len(rows),end_result_model_calls=end.get('model_calls'),
        raw_action_counts=dict(Counter((r['reply']['raw_text']if task=='family'else r['raw_text'])for r in decisions)),
        strict_valid_action_counts=dict(Counter(r['strict_action']for r in rows if r['strict_action']is not None)),
        model_WAIT_choices=explicit_wait,raw_exact_WAIT_count=sum(r['raw_text']=='WAIT'for r in rows),
        completed_feedback_outcomes=dict(Counter(r['outcome']for r in feedback)),
        positive_macro_ACK_count=len(successes),positive_macro_ACK_actions=dict(Counter(r['action']for r in successes)))
    if response_count!=end.get('model_calls'):failures.append(dict(error='Published end model_calls differs from actual saved completed response files'))
    coverage_complete=(len(rows)==response_count==request_count==len(decisions)
        and not any(inventory[k]for k in('completed_responses_without_top_native_decision','requests_without_completed_response',
            'responses_without_request','recorded_decisions_without_response')))
    if not coverage_complete:failures.append(dict(error='Partial response coverage: preserve unlinked request/response records; no full linkage PASS'))
    last_recorded=None if not decisions else dict(index=len(decisions)-1,tick=decisions[-1]['tick'],native_seconds=decisions[-1]['native_time_seconds'])
    last_linked=None if not rows else{k:rows[-1][k]for k in('index','tick','native_seconds')}
    return dict(task=task,analysis_status=('PARTIAL_NEW_RESPONSE_LINKAGE_PRESERVE_RAW'if not coverage_complete else
        'NEW_SAVED_WIRE_AND_CLOCK_LINKAGE_PASS'if not failures else'LINKAGE_FINDINGS_PRESERVE_RAW'),
        failures=failures,classification=classification,case_scope='ONE_ACTUAL_DEVELOPMENT_EPISODE_NOT_GENERAL_SUCCESS_RATE',
        native_runtime_interruption_unscored=runtime_interrupted,owned_environment_closed=closed,
        current_terminal_after_close=current_terminal,inflight_http=end.get('inflight_http'),http_error=end.get('http_error'),
        error=end.get('error'),raw_status=end.get('raw_status',result.get('status')),current_state=current,
        actual_native_elapsed_seconds=clock,max_native_seconds=contract['max_seconds'],max_model_choices=contract['max_decisions'],
        incomplete_elapsed_is_not_success_completion_time=not current_terminal,
        counts=counts,passive_tail=tail,actual_success_ACKs=successes,decision_timeline=rows,video_clock=video,
        request_response_inventory=inventory,linkage_coverage_complete=coverage_complete,
        last_recorded_native_decision=last_recorded,last_completed_response_metadata=inventory['last_completed_response_metadata'],
        last_wire_linked_decision=last_linked,catalog_binding_scope=contract['catalog_binding_scope'],
        later_passive_tail_state_is_not_an_additional_model_observation=True,
        privacy_check_scope='Wire static mission/own prior8 + three PNG byte identity and source-declared metadata. Familycatalog is SHA-pinned protocol JSON; Dinnercatalog is the saved published17list, not independently source-rederived. Not a pixel-scene/visibility/physics audit.',
        reasoning_scope='Non-thinking requests; literal returned text only, not hidden reasoning',
        raw_end_result_path=str(case/'end_result.json'),raw_result_path=str(case/'result.json'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',required=True);p.add_argument('--source-root');p.add_argument('--out',required=True);a=p.parse_args()
    evidence=Evidence(a.snapshot,a.source_root);group=read(evidence.root/'group/group_result.json')
    need(group.get('server_pid_absent')is True and group.get('native_pid_absent')is True,'Analyze only the published CLOSED group')
    out=Path(a.out).resolve();need(not out.exists()and not out.is_relative_to(evidence.root),'Fresh derived output outside original snapshot required')
    report=dict(schema='latest_family_dinner_actual_posthoc_v1',status='EXISTING_CLOSED_NEW_CASE_RECORD_ANALYSIS',
        new_native=0,new_inference=0,training=0,old_audits_repeated=False,originals_modified=False,
        source_contract='Exact frozen source SHA/AST mission accepted, never code-executed. Familycatalog uses pinned protocol JSON; Dinnercatalog uses saved published17list and is not independently source-rederived.',
        group_status=group.get('status'),group_error=group.get('error'),group_cleanup_errors=group.get('cleanup_errors'),
        tasks=[case_analysis(t,evidence)for t in('family','dinner')],source_bindings=evidence.sources,
        helper_sha256=file_sha(__file__),limits=['No model forward/argmax/encoder or hidden chain-of-thought recomputation.',
            'No tokenizer re-decode: suffix identity is a saved original-list/text linkage.',
            'No video re-decode or pixel modification; clock mapping uses saved frame metadata and declared FPS.',
            'Native/runtime interruptions remain unscored; a human-assisted terminal after budget is not proof of model stopping or efficiency.',
            'One episode per task, no matched-seed optimal-reference or generalization claim.'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8')as f:json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(out=str(out),sha256=file_sha(out),cases=[dict(task=t['task'],status=t.get('analysis_status'),classification=t.get('classification'),counts=t.get('counts'))for t in report['tasks']]),ensure_ascii=False))


if __name__=='__main__':main()
