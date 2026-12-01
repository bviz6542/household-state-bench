"""Small saved-evidence consistency check; never replay native/forward passes."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import math

from .workspace_workflow import ITEMS, WORK_ITEM, DESTINATIONS


def audit_reference(folder, *, cleanup_record=None):
    folder=Path(folder).resolve();failures=[]
    def require(ok,message):
        if not ok:failures.append(message)
    def load(name):return json.loads((folder/name).read_text(encoding='utf-8'))
    result=load('result.json');events=load('events.json');workflow=load('private_workflow_events.json')
    require(result.get('status')=='COMPLETE'and result.get('success')is True,'Full current reference success absent')
    require(result.get('model_calls')==0 and result.get('optimizer_steps')==0,'Reference must contain no model/training')
    obs=result['observation'];ids=obs['native_ids']
    require(set(ids)==set(ITEMS)and len(set(ids.values()))==4 and all(type(v)is int and v>=0 for v in ids.values())
            and result.get('current_native_ids_unchanged')is True,'Continuous four distinct nativeIDs required')
    require(obs['both_hands_free']is True and all(obs['held_by'][k]is None for k in ITEMS),'Actual empty hands required')
    require(all(obs['supports'][k]==DESTINATIONS[k]and obs['stable'][k]is True for k in ITEMS),'Current release/support including cable storage failed')
    require(not result['state']['claims']and result['state']['work']is None,'Claims/work remain')
    held={'human':None,'robot':None}
    for event in events:
        if event.get('type')not in('grasp_ACK','release_ACK'):continue
        actor=event.get('actor');item=event.get('item')
        require(actor in held and item in ITEMS,'Unknown physical actor/item')
        if actor not in held:continue
        if event['type']=='grasp_ACK':
            require(held[actor]is None and item not in held.values(),'Concurrent or conflicting physical grasp')
            held[actor]=item
        else:
            require(held[actor]==item,'Release without matching own physical grasp');held[actor]=None
    for name in ('grasp_ACK','release_ACK'):
        rows=[r for r in events if r.get('type')==name]
        require(Counter(r['item']for r in rows)==Counter(ITEMS),'Expected exactly one '+name+' per transported item')
        require(all(r.get('success')is True and r['native_id']==ids.get(r['item'])for r in rows),'Failed/wrong-ID '+name)
        require(all(type(r.get('hand_grip_distance_m'))in(int,float)and math.isfinite(r['hand_grip_distance_m'])
                    and 0<=r['hand_grip_distance_m']<=.08 for r in rows),'Missing/remote actual hand fit: '+name)
        if name=='release_ACK':
            require(all(r.get('authored_pose_correction_m')==0. and r.get('grasp_manager_empty')is True
                        and 0<=r.get('root_anchor_error_m',float('inf'))<=.08 for r in rows),'Invalid release anchor/correction evidence')
    reaches=[r for r in events if r.get('type')=='native_reach_sample']
    require(all(math.isfinite(r['delta_m'])and 0<=r['delta_m']<=.08 for r in reaches),'Unbounded actual EE motion sample')
    for item in ITEMS:
        for phase in ('grasp','release'):
            require(sum(r.get('item')==item and r.get('phase')==phase and not r.get('reverse')for r in reaches)>=8,
                    'Bounded reach interpolation missing: '+item+'/'+phase)
    supports=[r for r in events if r.get('type')=='released_support_diagnostic']
    require(Counter(r['item']for r in supports)==Counter(ITEMS),'Four current release-support diagnostics required')
    require(all(r.get('authored_pose_correction_m')==0. and r['support']['all_nine_verified']is True
                and len(r['support']['rays'])==9 and all(q['verified']is True and
                    q['actual_hit_id']==q['expected_support_id'] and -.01<=q['object_bottom_minus_support_y_m']<=.03
                    for q in r['support']['rays'])for r in supports),'Current nine-ray release support failed')
    commits=[r for r in workflow if r.get('event')=='work_commit_ACK']
    require(Counter(r['kind']for r in commits)==Counter(WORK_ITEM.keys()),'Five explicit work ACKs required')
    require(all(r['native_id']==ids[r['item']]and r['success']is True and r['elapsed']+1e-6>=r['duration']for r in commits),'Invalid work evidence')
    baselines=[r for r in events if r.get('type')=='work_motion_baseline']
    require(Counter(r['kind']for r in baselines)==Counter(WORK_ITEM.keys()),'Five actual native motion baselines required')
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
    require(all(len({tuple(r['joints'])for r in samples if r.get('kind')==kind})>1 for kind in WORK_ITEM),
            'A human work phase has no actual joint motion samples')
    baseline_by_kind={r['kind']:r for r in baselines}
    for commit in commits:
        kind=commit['kind'];baseline=baseline_by_kind.get(kind);rows=[r for r in samples if r.get('kind')==kind]
        if not baseline:continue
        actual_joint=max(max(abs(a-b)for a,b in zip(r['joints'],baseline['native_joints']))for r in rows)if rows else 0.
        actual_link=max(max(abs(matrix[i][j]-baseline['native_link_world_transforms'][link][i][j])
                            for link,matrix in r['native_link_world_transforms'].items()for i in range(3)for j in range(3))
                        for r in rows)if rows else 0.
        ack=commit.get('native_motion_measurement',{})
        require(len(rows)>=3 and actual_joint>=.005 and actual_link>=.005,'Static native work cannot commit: '+kind)
        require(ack.get('measurement_source')=='native_adapter'and ack.get('actor')=='human'
                and ack.get('native_id')==ids[commit['item']]and ack.get('samples')==len(rows)
                and abs(ack.get('max_joint_component_change',float('inf'))-actual_joint)<1e-6
                and abs(ack.get('max_native_link_rotation_change',float('inf'))-actual_link)<1e-6,
                'Native work motion ACK differs from raw joints/link transforms: '+kind)
    poses=result.get('human_poses',[])
    require(Counter(r['kind']for r in poses)==Counter(WORK_ITEM.keys())and all(
        not r['hypothetical_setup_probe'] and max(r['hand_errors_m']+r['motion_endpoint_hand_errors_m'])<=.12
        and r['device_front_cosine_to_human']>=.2 and r['human_forward_cosine_to_target']>=.8
        and r['device_up_world_y']>=.95 for r in poses),'Actual five human-facing upright work poses missing/invalid')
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
    if cleanup_record is None:
        cleanup=load('owned_cleanup.json')
    else:
        cleanup=json.loads(Path(cleanup_record).read_text(encoding='utf-8'));execution=load('execution_freeze.json')
        require(cleanup.get('mode')=='reference' and type(cleanup.get('pid'))is int
                and cleanup['pid']==execution['pid'] and cleanup.get('plan_sha256')==execution['plan_sha256'],
                'External cleanup record differs from the actual reference PID/plan')
    require(cleanup.get('owned_environment_closed')is True,'Owned environment cleanup absent')
    return dict(status='SAVED_EVIDENCE_CONSISTENT'if not failures else 'FAIL',failures=failures,
        raw_images_checked=len(checked),native_ticks=result['tick'],video_frames=len(records),
        scope='Saved source/native event/current-state consistency only; no forward/native/AdamW replay.',
        external_owned_PID_exit_verified=False,native_ready=False,
        remaining_gate='ROOT independent evidence review + actual external PID exit + full video decode/visual QA')
