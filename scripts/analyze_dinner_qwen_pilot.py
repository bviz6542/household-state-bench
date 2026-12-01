"""Read one bounded Dinner rollout without rerunning or repairing any action."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(path,default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def longest_wait(decisions):
    best=current=0
    for row in decisions:
        current=current+1 if row['raw_text'].strip()=='WAIT' else 0
        best=max(best,current)
    return best


def analyze(group):
    group=Path(group);episode=group/'episode'
    summary=read(group/'summary.json',{});state=read(group/'controller_state.json',{})
    decisions=read(episode/'model_decisions.json',[]);feedback=read(episode/'robot_feedback.json',[])
    result=read(episode/'result.json',{});events=read(episode/'events.json',[])
    audit=read(episode/'model_episode_audit.json',{})
    artifacts={key:len(list((episode/'model_inputs').glob('decision_*/'+name)))for key,name in
        [('saved_requests','inference_request.json'),('saved_responses','inference_response.json'),
         ('verified_responses','decision.json'),('inference_errors','inference_error.json')]}
    if not summary:
        status='IN_PROGRESS_OR_NOT_FINISHED';completed_task_trials=0;successes=None
    elif summary.get('status')!='COMPLETED_ONE_DINNER_EPISODE':
        status='INFRASTRUCTURE_ERROR';completed_task_trials=0;successes=None
    else:
        status='TASK_COMPLETE' if summary['task_complete'] else 'BOUNDED_TASK_FAILED'
        completed_task_trials=1;successes=int(summary['task_complete'])
    reconciled=(len(decisions)==artifacts['saved_requests']==artifacts['saved_responses']
                ==artifacts['verified_responses']==result.get('model_calls') and audit.get('status')=='PASS')
    if completed_task_trials and not reconciled:
        status='UNRESOLVED_EVIDENCE_MISMATCH';completed_task_trials=0;successes=None
    actions=Counter(row['raw_text'].strip() for row in decisions)
    ack_outcomes=Counter(row['outcome'] for row in feedback)
    successful_macros=Counter(row['action'] for row in feedback if row['outcome']=='SUCCESS')
    rejected=Counter(row['detail'] for row in feedback if row['outcome']=='REJECTED_PRECONDITION')
    releases=[row for row in events if row['type']=='native_release']
    supplied=[row['object_id']for row in releases if row['actor_uid']==0 and row['destination']=='input_counter']
    robot_settings=[row['object_id']for row in releases if row['actor_uid']==0 and row['destination']=='dining_table' and row['object_id']!='meal_pot']
    human_settings=[row['object_id']for row in releases if row['actor_uid']==1 and row['destination']=='dining_table']
    added=[row['object_id']for row in events if row['type']=='transport_finished' and row.get('succeeded') is True and row.get('destination')=='pot']
    ready_indices=[index for index,event in enumerate(events) if event['type']=='meal_ready']
    after_ready=[]
    if ready_indices:
        for decision in decisions:
            metadata=read(episode/decision['sample']/'metadata.json',{})
            # Event prefixes, not equal-tick comparisons, determine whether the
            # readiness event had already happened before this actual query.
            if metadata.get('ack_id',-1)>ready_indices[0]:
                after_ready.append(dict(index=decision['index'],tick=decision['tick'],
                    native_time_seconds=decision['native_time_seconds'],raw_text=decision['raw_text'],
                    sample=decision['sample'],event_prefix_ack_id=metadata['ack_id']))
    hashes={}
    for rel in ['summary.json','episode/result.json','episode/model_episode_audit.json','episode/owned_cleanup.json',
                'owned_group_cleanup.json','owned_group_cleanup_final.json','launch_freeze.json',
                'episode/execution_freeze.json','episode/model_decisions.json','episode/robot_feedback.json']:
        path=group/rel
        if path.is_file():hashes[rel]=hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(schema='dinner_qwen_pilot_descriptive_analysis_v1',status=status,
        actual_group_status=summary.get('status',state.get('status')),completed_task_trials=completed_task_trials,
        task_successes=successes,termination=result.get('status'),artifacts=artifacts,
        actual_dispatched_responses=len(decisions),evidence_reconciled=reconciled,
        action_choices=dict(actions),own_ack_outcomes=dict(ack_outcomes),successful_native_macros=dict(successful_macros),
        precondition_rejection_details=dict(rejected),format_error_choices=sum(row.get('parse_error')is not None for row in decisions),
        wait_choices=actions.get('WAIT',0),completed_wait_intervals=ack_outcomes.get('WAIT_COMPLETED',0),
        longest_consecutive_wait_choices=longest_wait(decisions),inflight_at_terminal=result.get('inflight_robot_choice_at_terminal'),
        post_cooking_ready=dict(event_index=ready_indices[0] if ready_indices else None,
            event=events[ready_indices[0]] if ready_indices else None,decision_count=len(after_ready),
            action_choices=dict(Counter(row['raw_text'].strip()for row in after_ready)),decisions=after_ready,
            scope='Private retrospective event-prefix alignment; not a model input, visual accuracy score or unique optimal-action GT.'),
        actual_native_progress=dict(robot_supplied=supplied,human_washed=[row['object_id']for row in events if row['type']=='wash_finished'],
            human_chopped=[row['object_id']for row in events if row['type']=='chop_finished'],ingredients_added=added,
            robot_settings_delivered=robot_settings,human_settings_delivered=human_settings,
            same_pot_carried_by_robot=result.get('pot_carried_by_spot'),
            current_dining_support=result.get('final_native_on_dining_table')),
        completion_native_seconds=result.get('world_time_seconds') if successes==1 else None,
        censored_elapsed_native_seconds=result.get('world_time_seconds') if successes!=1 else None,
        optimizer_steps=0,training_steps=0,source_result_sha256=hashes,
        interpretation_limits=['One authored human policy example; not a general benchmark estimate.',
            'WAIT/rejection patterns describe outputs and execution, not inferred model beliefs.',
            'Three model images include a composite from four native cameras and projected native IDs; not pure RGB.',
            'QA readability is non-blind assistant inspection, not model recognition accuracy.',
            'A failed bounded episode has no successful completion-time measurement.',
            'A task failure with a passed provenance/video audit is distinct from infrastructure or missing evidence.',
            'No output repair, action fallback, SFT, RL, optimizer update or causal/generalization claim.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--group',required=True)
    parser.add_argument('--out',required=True);args=parser.parse_args()
    report=analyze(args.group)
    with Path(args.out).open('x',encoding='utf-8')as stream:json.dump(report,stream,indent=2,ensure_ascii=False);stream.write('\n')
    print(json.dumps({key:report[key]for key in ['status','completed_task_trials','task_successes','actual_dispatched_responses','wait_choices','format_error_choices']}))


if __name__=='__main__':main()
