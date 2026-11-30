"""Small saved-evidence consistency check; never replay native/forward passes."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import math

from .workspace_workflow import ITEMS, WORK_ITEM, DESTINATIONS


def audit_reference(folder):
    folder=Path(folder).resolve();failures=[]
    def require(ok,message):
        if not ok:failures.append(message)
    def load(name):return json.loads((folder/name).read_text(encoding='utf-8'))
    result=load('result.json');events=load('events.json');workflow=load('private_workflow_events.json')
    require(result.get('status')=='COMPLETE'and result.get('success')is True,'Full current reference success absent')
    require(result.get('model_calls')==0 and result.get('optimizer_steps')==0,'Reference must contain no model/training')
    obs=result['observation'];ids=obs['native_ids']
    require(set(ids)==set(ITEMS)and len(set(ids.values()))==4 and result.get('current_native_ids_unchanged')is True,'Continuous four distinct nativeIDs required')
    require(obs['both_hands_free']is True and all(obs['held_by'][k]is None for k in ITEMS),'Actual empty hands required')
    require(all(obs['supports'][k]==DESTINATIONS[k]and obs['stable'][k]is True for k in ITEMS),'Current release/support including cable storage failed')
    require(not result['state']['claims']and result['state']['work']is None,'Claims/work remain')
    for name in ('grasp_ACK','release_ACK'):
        rows=[r for r in events if r.get('type')==name]
        require(Counter(r['item']for r in rows)==Counter(ITEMS),'Expected exactly one '+name+' per transported item')
        require(all(r.get('success')is True and r['native_id']==ids.get(r['item'])for r in rows),'Failed/wrong-ID '+name)
    commits=[r for r in workflow if r.get('event')=='work_commit_ACK']
    require(Counter(r['kind']for r in commits)==Counter(WORK_ITEM.keys()),'Five explicit work ACKs required')
    require(all(r['native_id']==ids[r['item']]and r['success']is True and r['elapsed']+1e-6>=r['duration']for r in commits),'Invalid work evidence')
    starts=[r for r in workflow if r.get('event')=='work_start']
    require(Counter(r['kind']for r in starts)==Counter(WORK_ITEM.keys()),'Five work-start clock records required')
    start_by_kind={r['kind']:r for r in starts}
    require(all(r['kind']in start_by_kind and
                abs(r['native_time_seconds']-start_by_kind[r['kind']]['native_time_seconds']-r['elapsed'])<1e-6
                and result['native_start_seconds']<=start_by_kind[r['kind']]['native_time_seconds']<r['native_time_seconds']
                <=result['native_time_seconds']+1e-6 for r in commits),'Work duration differs from actual start/commit clock')
    samples=load('native_work_samples.json')
    require(bool(samples)and all(max(r['hand_errors_m'])<=.12 for r in samples),'Actual per-tick hand-reach records missing/invalid')
    require(len({tuple(r['joints'])for r in samples})>1,'No actual joint work variation saved')
    steps=load('native_step_clock.json')
    require(len(steps)==result['tick'],'Actual native-step clock receipts missing')
    require(all(type(s.get('actual_seconds'))in (int,float)and math.isfinite(s['actual_seconds'])and
                s['actual_seconds']>0 and abs(s['after_seconds']-s['before_seconds']-s['actual_seconds'])<1e-8
                for s in steps),'Native elapsed time differs from measured timestamps')
    require(abs(sum(s['actual_seconds']for s in steps)-(result['native_time_seconds']-result['native_start_seconds']))<1e-6,
            'Actual native interval sum differs from final clock')
    records=[json.loads(s)for s in (folder/'frame_metadata.jsonl').read_text().splitlines()if s]
    require(len(records)==result['tick']+1+20==result['video_frames'],'Uncut tick0/every tick/finalhold frame arithmetic differs')
    require([r['tick']for r in records if not r['final_hold']]==list(range(result['tick']+1)),'Native ticks skipped/reordered')
    require(sum(r['final_hold']for r in records)==20,'Final hold must be separately tagged')
    checked=set()
    for record in records:
        require(record.get('same_tick_native_time')is True,'Unmatched camera tick')
        require([r['view']for r in record['raw_images']]==['bird','human','robot'],'Exact three raw images required')
        for row in record['raw_images']:
            path=(folder/row['path']).resolve()
            if not path.is_relative_to(folder):raise ValueError('Raw frame escapes folder')
            if path not in checked:
                require(hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256'],'Raw image bytes differ');checked.add(path)
    for name in ('initial_layout_audit.json','final_layout_audit.json'):
        require(not load(name)['conservative_visual_AABB_overlaps'],'Native layout overlap evidence: '+name)
    require(load('owned_cleanup.json').get('owned_environment_closed')is True,'Owned environment cleanup absent')
    return dict(status='SAVED_EVIDENCE_CONSISTENT'if not failures else 'FAIL',failures=failures,
        raw_images_checked=len(checked),native_ticks=result['tick'],video_frames=len(records),
        scope='Saved source/native event/current-state consistency only; no forward/native/AdamW replay.',
        external_owned_PID_exit_verified=False,native_ready=False,
        remaining_gate='ROOT independent evidence review + actual external PID exit + full video decode/visual QA')
