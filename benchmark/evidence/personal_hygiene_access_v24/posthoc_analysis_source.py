"""Post-hoc inspection of this one saved access-prefix and Qwen episode."""
from pathlib import Path
import base64, collections, csv, hashlib, json, math, sys
R=Path(__file__).resolve().parents[2]
H=R.parents[1]; A=H/'artifacts/hyga24'; E=A/'hygiene_access_qwen_v1'; P=A/'hygiene_access_prefix_v1'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
write=lambda p,v:p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
out=A/'analysis.json'; assert not out.exists()
sys.path.insert(0,str(R/'src'))
from household_state_bench.public_scene_qwen import public_request
from household_state_bench.hygiene_protocol import prompt
from household_state_bench.hygiene_workflow import ITEMS
grammar=[op+' '+i for op in ('SUPPLY_ITEM','RETURN_ITEM') for i in ITEMS]+['WAIT']
manifest=read(A/'operator/manifest.FROZEN.json')
remote='/home/users/junwoojung/household-state-bench/task_worktrees/hygiene-task-v24-access/'
for rel in ('src/household_state_bench/public_scene_qwen.py','src/household_state_bench/hygiene_protocol.py','src/household_state_bench/hygiene_workflow.py'):
    assert sha(R/rel)==manifest['pinned_files'][remote+rel]
decisions=read(E/'model_action_timeline.json'); feedback=read(E/'policy_own_feedback.json'); events=read(E/'events.json')
terminal=read(E/'task_terminal.json'); final=read(E/'result.json'); frames=[json.loads(x) for x in (E/'frame_metadata.jsonl').read_text().splitlines()]
assert final['status']=='CURRENT_TERMINAL_VERIFIED' and len(decisions)==len(feedback)==64
assert terminal['spatial_idle'] and not terminal['claims'] and not terminal['pending_jobs'] and all(terminal['current_supports'].values())
timeline=[]
for i,d in enumerate(decisions):
    sample=E/'policy_inputs'/('%04d'%i); meta=read(sample/'metadata.json')
    call=E/'model_calls'/('model_call_%04d'%(i+1)); response=read(call/'response_bytes.json'); req=read(call/'request.json'); actual=d['result']
    expected,receipt=public_request(sample,feedback[:i],dict(neutral_prompt=prompt(),complete_static_grammar=grammar),192)
    assert req==expected and actual==read(call/'decision.json')
    assert receipt['own_feedback_count']<=8 and not receipt['private_future_or_GT_supplied']
    original=E/'inputs'/('%06d'%d['tick'])/'metadata.json'; assert sha(original)==meta['original_metadata_sha256']
    assert meta['tick']==d['tick'] and meta['native_time_seconds']==d['native_time_seconds']
    assert response['choices'][0]['message']['content']==actual['raw_text']
    assert response['choices'][0]['token_ids']==actual['suffix_token_ids'] and response['prompt_token_ids']==actual['prompt_token_ids']
    assert not actual['output_repaired'] and not actual['hardmask']
    f=feedback[i]; assert f['action']==actual['raw_text'].strip() if actual['valid'] else f['action']==actual['raw_text']
    assert f['start_tick']==d['tick'] and f['end_tick']>=d['tick']
    timeline.append(dict(index=i+1,tick=d['tick'],native_seconds=d['native_time_seconds'],video_seconds=frames[d['tick']]['frame_index']/10 if 'frame_index' in frames[d['tick']] else d['tick']/10,raw_text=actual['raw_text'],action=actual['action'],valid=actual['valid'],suffix_tokens=len(actual['suffix_token_ids']),feedback=f['outcome'],feedback_end_tick=f['end_tick'],feedback_detail=f['detail']))
pending={}; pairs=[]
for e in events:
    if e['kind'] not in ('native_grasp_ack','native_release_ack'):continue
    key=(e['actor'],e['item']); assert e['native_id']==terminal['native_ids'][e['item']]
    if e['kind']=='native_grasp_ack':
        assert key not in pending and e['native_id']==e['actual_grasp_id']; pending[key]=e
    else:
        assert key in pending; g=pending.pop(key); assert g['native_id']==e['native_id']
        pairs.append(dict(actor=e['actor'],item=e['item'],native_id=e['native_id'],grasp_tick=g['tick'],release_tick=e['tick']))
assert not pending
grants={}; clears={}; claims=0; releases=0
for e in events:
    if e['kind']=='spatial_granted':grants[e['ticket']]=e
    elif e['kind']=='spatial_item_claim_after_grant':
        assert e['ticket'] in grants and grants[e['ticket']]['uid']==e['uid']; claims+=1
    elif e['kind']=='spatial_clear_ack':clears[e['uid']]=e
    elif e['kind']=='spatial_owner_released':
        g=grants.pop(e['ticket']); c=clears[e['uid']]; assert c['end_tick']==e['tick']
        assert min(math.hypot(e['actual_base'][0]-p[0],e['actual_base'][2]-p[2]) for p in g['points'])>=.45-1e-6
        releases+=1
assert not grants
works=[e for e in events if e['kind']=='native_work_commit']; assert len(works)==4
last_work=max(e['native_time_seconds'] for e in works)
transports=[e for e in events if e['kind']=='native_transport_ack']; robot=[e for e in transports if e['actor']=='robot']
post=[e for e in robot if e['native_time_seconds']>last_work]
pre=read(P/'access_prefix_terminal.json'); assert pre['probe_success'] and pre['spatial_idle'] and pre['naturally_selected_human_supply']=='toothbrush'
assert read(P/'owned_cleanup.json')['owned_environment_closed']
with (A/'actions.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(timeline[0]));writer.writeheader();writer.writerows(timeline)
write(A/'action_timeline.json',timeline)
analysis=dict(status='SAVED_NEW_V24_EVIDENCE_CONSISTENT',author_review_not_independent=True,source_commit='f7b9548',
    plan_sha256=sha(A/'operator/manifest.FROZEN.json'),scope='Saved current-input request reconstruction, response/token-ID links, ACK pairing and clock/state arithmetic only; no model/processor/argmax/FK/native/physics rerun',
    prefix=dict(status=pre['status'],tick=pre['tick'],naturally_selected_human_supply=pre['naturally_selected_human_supply'],robot_native_id=pre['toothpaste_native_id'],human_native_id=pre['human_native_id'],first_yield=pre['idle_human_yield_ACKs'][0],full_task=False),
    final=dict(status=final['status'],tick=terminal['tick'],native_seconds=terminal['native_time_seconds'],current_works=terminal['completed_works'],current_supports=terminal['current_supports'],empty_hands=terminal['all_native_slots_empty'],spatial_idle=terminal['spatial_idle'],all_owned_closed=True),
    responses=dict(total=len(decisions),valid=sum(d['result']['valid'] for d in decisions),format_rejected=sum(not d['result']['valid'] for d in decisions),commands=dict(collections.Counter(d['result']['action'] or 'FORMAT_REJECTED' for d in decisions)),feedback_outcomes=dict(collections.Counter(f['outcome'] for f in feedback)),rejection_reasons=dict(collections.Counter(f['detail'] for f in feedback if not f['success'])),suffix_lengths=dict(collections.Counter(len(d['result']['suffix_token_ids']) for d in decisions)),return_commands=0),
    native=dict(work_ACKs=works,all_same_ID_grasp_release_pairs=len(pairs),transports=len(transports),robot_transports=len(robot),human_transports=len(transports)-len(robot),robot_deliveries_after_all_four_work_ACKs=len(post),post_work_robot_deliveries=post,space_grants_released=releases,claims_only_after_grant=claims,stale_intents_normally_rejected=sum(e['kind']=='spatial_stale_transport_rejected' for e in events)),
    budget=dict(model_choice_cap=64,last_generation_tick=decisions[-1]['tick'],last_generation_native_seconds=decisions[-1]['native_time_seconds'],last_command=decisions[-1]['result']['action'],last_feedback=feedback[-1],final_native_seconds=terminal['native_time_seconds'],native_seconds_after_last_generation=terminal['native_time_seconds']-decisions[-1]['native_time_seconds'],interpretation='After the64th rejected command and its literal wait, no new model generations; the adaptive human finished cleanup under the frozen executor. Final completion is not a model stop decision.'),
    information_limits=['Current same-tick views and last8 own action feedback only; no temporal image history or human work-completion ledger is supplied. Human work ACKs in viewer panel are private/viewer-only.','At selected60s frame the human camera is substantially wall-occluded; at128s human/Spot silhouettes overlap. Bird identity/place labels cluster densely.','Current appearance alone may not identify whether a previously returned tool has already been used. This is a possible observation/history limitation, not a demonstrated causal explanation.','One development episode, different executor/seed from H22. No matched efficiency claim; no broad VLM failure rate, force/contact or full13branch readiness claim.'])
write(out,analysis);print(json.dumps({k:analysis[k] for k in ('status','final','responses','budget')},ensure_ascii=False))
