"""Descriptive CPU analysis of saved family Qwen pilot evidence only.

Reads existing JSON, never imports project/native/model libraries or starts a
process. Missing/running episodes are not task failures. Privileged immediate
opportunity sets are diagnostic and are not exhaustive or optimal-action GT.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

POLICIES=('private_priority_01','private_priority_02','private_priority_03')
MEMBERS={
    'backpack':('reading_book','crayons','handheld_game'),
    'suitcase':('hat','hand_towel','sneaker'),
    'lunch_cooler':('snack_cup','chocolate_bar','raisin_chocolate'),
    'toiletry_bag':('conditioner_tube','boxed_cleanser','boxed_moisturizer')}
ITEMS={item for values in MEMBERS.values()for item in values}
TERMINAL_CONTROLLER={'COMPLETED_THREE_PILOTS','ERROR'}


def counts(values):
    return dict(sorted(Counter(values).items()))


def action_text(action):
    return action.get('text')if isinstance(action,dict)else None


def streak(rows, predicate, signature=None):
    best,current=[],[]
    for row in rows:
        adjacent=not current or row['decision_index']==current[-1]['decision_index']+1
        same=not current or signature is None or signature(row)==signature(current[-1])
        if predicate(row):
            current=current+[row]if adjacent and same else[row]
            if len(current)>len(best):best=list(current)
        else:current=[]
    if not best:return dict(decisions=0)
    first,last=best[0],best[-1]
    result=dict(decisions=len(best),first_decision_index=first['decision_index'],last_decision_index=last['decision_index'],
                first_tick=first.get('tick'),last_tick=last.get('tick'))
    times=[first.get('native_time_seconds'),last.get('native_time_seconds')]
    if all(type(v)in(int,float)and math.isfinite(v)for v in times):
        result['native_seconds_between_observations']=times[1]-times[0]
    if signature is not None:
        result.update(active_bag=first['context'].get('active_bag'),input_slots=first['context'].get('input_slots'))
    return result


def decision_metrics(decisions, contexts, feedback):
    """Count observed choices and ACKs; do not infer missing responses or GT."""
    problems=[];context_map={};records=[];seen=set()
    for row in contexts:
        index=row.get('decision_index')if isinstance(row,dict)else None
        if type(index)is not int or index in context_map:
            problems.append('Invalid/duplicate private context decision index');continue
        if row.get('model_input')is not False:
            problems.append('Private context is not explicitly marked model_input=false')
        context_map[index]=row
    for row in decisions:
        index=row.get('decision_index')if isinstance(row,dict)else None
        if type(index)is not int or index in seen:
            problems.append('Invalid/duplicate model decision index');continue
        seen.add(index);record=dict(row);record['context']=context_map.get(index)
        if record['context']is not None and record['context'].get('chosen_action')!=row.get('action'):
            problems.append('Chosen action differs between response and private context at index '+str(index))
        if record['context']is not None and record['context'].get('tick')!=row.get('tick'):
            problems.append('Response/private-context tick differs at index '+str(index))
        records.append(record)
    records.sort(key=lambda row:row['decision_index'])
    paired=[row for row in records if row['context']is not None]
    def waiting(row):return action_text(row.get('action'))=='WAIT'
    def available(row,prefix=None):
        options=row['context'].get('immediate_help_actions',[])
        return [v for v in options if isinstance(v,str)and(prefix is None or v.startswith(prefix))]
    def blocked_wrong_queue(row):
        context=row['context'];bag=context.get('active_bag');slots=context.get('input_slots',[])
        return (context.get('human_currently_waiting')is True and bag in MEMBERS and len(slots)==2
                and all(item in ITEMS and item not in MEMBERS[bag]for item in slots))
    def wrong_signature(row):
        return row['context'].get('active_bag'),tuple(row['context'].get('input_slots',[]))
    ack_rows=[row for row in feedback if isinstance(row,dict)]
    verbs=[row['action'].get('verb','UNKNOWN')for row in records if isinstance(row.get('action'),dict)]
    outside=[row for row in paired if isinstance(row.get('action'),dict)and row['action'].get('verb')=='SUPPLY_ITEM'
             and row['context'].get('active_bag')in MEMBERS
             and row['action'].get('object_id')not in MEMBERS[row['context']['active_bag']]]
    result=dict(model_responses_observed=len(records),invalid_outputs=sum(row.get('action')is None for row in records),
        action_verb_counts=counts(verbs),action_counts=counts(action_text(row['action'])for row in records if row.get('action')is not None),
        execution_ack_outcome_counts=counts(row.get('outcome','UNKNOWN')for row in ack_rows),
        rejected_precondition_counts=counts(str(row.get('detail',''))for row in ack_rows if row.get('outcome')=='REJECTED_PRECONDITION'),
        wait_choices=sum(waiting(row)for row in records),longest_consecutive_wait_choices=streak(records,waiting),
        opportunity_contexts_observed=len(paired),missing_context_decision_indices=sorted(seen-set(context_map)),
        context_without_response_indices=sorted(set(context_map)-seen),
        wait_with_any_immediate_help_available=sum(waiting(row)and bool(available(row))for row in paired),
        human_blocked_wait_with_immediate_help_available=sum(waiting(row)and row['context'].get('human_currently_waiting')is True
                                                           and bool(available(row))for row in paired),
        return_opportunity_decision_states=sum(bool(available(row,'RETURN_ITEM '))for row in paired),
        wait_choices_with_return_opportunity=sum(waiting(row)and bool(available(row,'RETURN_ITEM '))for row in paired),
        delivery_opportunity_decision_states=sum(bool(available(row,'DELIVER_READY_BAG '))for row in paired),
        wait_choices_with_delivery_opportunity=sum(waiting(row)and bool(available(row,'DELIVER_READY_BAG '))for row in paired),
        human_blocked_full_queue_without_active_bag_items_observations=sum(blocked_wrong_queue(row)for row in paired),
        wait_choices_while_human_blocked_by_two_nonmatching_items=sum(waiting(row)and blocked_wrong_queue(row)for row in paired),
        longest_same_queue_blocked_wait_sequence=streak(paired,lambda row:waiting(row)and blocked_wrong_queue(row),wrong_signature),
        supply_outside_current_active_bag=len(outside),
        supply_outside_current_active_bag_examples=[dict(decision_index=row['decision_index'],tick=row.get('tick'),
            action=action_text(row['action']),active_bag=row['context']['active_bag'])for row in outside[:8]],
        opportunity_interpretation='Privileged current immediate-help sets are non-exhaustive; outside-set actions can be useful forecasts. No optimal/unique GT is asserted.',
        sequence_interpretation='Streaks are consecutive saved model-decision observations, not independent proof of every intervening physics state.',
        evidence_issues=problems)
    if paired:
        last=paired[-1]
        result['last_observed_decision_state']={key:last['context'].get(key)for key in
            ('decision_index','tick','active_bag','human_currently_waiting','input_slots','released_completed_bags','immediate_help_actions')}
    return result


def analyze(pilot_dir):
    root=Path(pilot_dir).resolve();sources={};read_errors=[]
    def load(relative):
        path=root/relative
        if not path.is_file():return None
        raw=path.read_bytes();sources[relative]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        try:return json.loads(raw)
        except (ValueError,UnicodeError)as error:
            read_errors.append(dict(path=relative,error=str(error)));return None
    controller=load('controller_state.json')or{}
    summary=load('summary.json')or{}
    config=load('controller_config.json')or{}
    terminal=(summary.get('status')or controller.get('status'))in TERMINAL_CONTROLLER
    declared_complete=(summary.get('status')or controller.get('status'))=='COMPLETED_THREE_PILOTS'
    episodes=[]
    for number,policy in enumerate(POLICIES,1):
        folder='episode_'+str(number)+'_'+policy
        result=load(folder+'/result.json');failure=load(folder+'/failure.json')
        decisions=load(folder+'/model_decisions.json');contexts=load(folder+'/private_analysis/decision_contexts.json')
        feedback=load(folder+'/robot_feedback.json')
        row=dict(episode=number,private_policy=policy,path=folder,raw_result_status=result.get('status')if isinstance(result,dict)else None)
        if failure is not None or isinstance(result,dict)and result.get('status')in('INFRASTRUCTURE_ERROR','ERROR'):
            classification='INFRASTRUCTURE_ERROR'
        elif isinstance(result,dict)and result.get('status')=='COMPLETE'and result.get('success')is True:
            classification='COMPLETED_TASK_SUCCESS'
        elif isinstance(result,dict)and result.get('status')in('DECISION_LIMIT','TASK_TIMEOUT')and result.get('success')is False:
            classification='COMPLETED_TASK_FAILURE'
        elif result is not None:classification='INCONSISTENT_OR_UNRECOGNIZED_RESULT'
        elif (root/folder).is_dir():classification='MISSING_RESULT'if terminal else'RUNNING_OR_INCOMPLETE'
        else:classification='MISSING_EPISODE'if declared_complete else('NOT_STARTED_AFTER_CONTROLLER_STOP'if terminal else'NOT_STARTED')
        row['classification']=classification
        row['missing_metric_files']=[name for name,value in [('model_decisions.json',decisions),('private_analysis/decision_contexts.json',contexts),('robot_feedback.json',feedback)]if value is None]
        if decisions is not None and not isinstance(decisions,list):row['missing_metric_files'].append('model_decisions.json has wrong type');decisions=None
        if contexts is not None and not isinstance(contexts,list):row['missing_metric_files'].append('private_analysis/decision_contexts.json has wrong type');contexts=None
        if feedback is not None and not isinstance(feedback,list):row['missing_metric_files'].append('robot_feedback.json has wrong type');feedback=None
        if decisions is not None:
            row['observed_metrics']=decision_metrics(decisions,contexts or[],feedback or[])
        if isinstance(result,dict):
            row['recorded_result']={key:result.get(key)for key in ('success','model_calls','completed_model_calls','native_time_seconds',
                'total_inference_wall_seconds','wait_choices','invalid_outputs','rejected_actions','optimizer_steps','training','progress')}
            progress=result.get('progress')or{}
            if isinstance(progress.get('finished_bags'),list)and isinstance(progress.get('delivered_bags'),list):
                row['recorded_finished_bags_not_delivered']=sorted(set(progress['finished_bags'])-set(progress['delivered_bags']))
            metrics=row.get('observed_metrics')
            if metrics is not None and classification.startswith('COMPLETED_'):
                for key,observed in [('completed_model_calls',metrics['model_responses_observed']),('wait_choices',metrics['wait_choices']),('invalid_outputs',metrics['invalid_outputs'])]:
                    if result.get(key)!=observed:metrics['evidence_issues'].append('Recorded '+key+' differs from saved response count')
        if failure is not None:row['failure_record']=failure
        episodes.append(row)
    groups=counts(row['classification']for row in episodes)
    return dict(schema='family_qwen_pilot_descriptive_analysis_v1',created_at_utc=datetime.now(timezone.utc).isoformat(),
        pilot_dir=str(root),controller_status=controller.get('status'),controller_summary_status=summary.get('status'),
        controller_tag=config.get('tag'),expected_pilot_episodes=3,episode_classification_counts=groups,
        completed_task_successes=groups.get('COMPLETED_TASK_SUCCESS',0),completed_task_failures=groups.get('COMPLETED_TASK_FAILURE',0),
        infrastructure_errors=groups.get('INFRASTRUCTURE_ERROR',0),episodes=episodes,source_files=sources,read_errors=read_errors,
        scope='Descriptive observations from at most three authored-policy pilot episodes; no training, optimality or generalization claim.',
        analysis_execution='stdlib CPU JSON analysis only; no inference, native execution, process signals or source modification',
        completeness='Missing/running episodes are explicitly separate from completed task failures; live files can represent different observation instants.')


def write_report(path,report):
    target=Path(path)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x',encoding='utf-8')as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-dir',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if not args.pilot_dir.is_dir():parser.error('--pilot-dir must be an existing saved pilot directory')
    if args.out.exists():parser.error('--out already exists; preserve it and choose a new path')
    report=analyze(args.pilot_dir);write_report(args.out,report)
    print(json.dumps(dict(output=str(args.out.resolve()),classifications=report['episode_classification_counts'],
                         successes=report['completed_task_successes'],task_failures=report['completed_task_failures'],
                         infrastructure_errors=report['infrastructure_errors']),ensure_ascii=False))


if __name__=='__main__':main()
