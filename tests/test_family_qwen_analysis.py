"""Synthetic saved-data analysis regressions; these are not model results."""
import ast
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
import uuid

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('family_pilot_analysis',ROOT/'scripts/analyze_family_qwen_pilot.py')
ANALYSIS=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(ANALYSIS)


class FamilyQwenAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.root=ROOT/'build/family-analysis-tests'/uuid.uuid4().hex;self.root.mkdir(parents=True)

    def save(self,name,data):
        path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(data),encoding='utf-8');return path

    def sample(self):
        texts=['SUPPLY_ITEM snack_cup','WAIT','WAIT','WAIT','DELIVER_READY_BAG suitcase']
        decisions=[];contexts=[]
        for i,text in enumerate(texts):
            fields=text.split();action={'text':text,'verb':fields[0],'object_id':fields[1]if len(fields)>1 else None}
            decisions.append(dict(decision_index=i,tick=i*10,native_time_seconds=float(i),action=action))
            contexts.append(dict(decision_index=i,tick=i*10,active_bag='toiletry_bag',human_currently_waiting=i>0,
                input_slots=['snack_cup','chocolate_bar']if i else[None,None],released_completed_bags=['backpack'],
                immediate_help_actions=['RETURN_ITEM snack_cup','RETURN_ITEM chocolate_bar','DELIVER_READY_BAG backpack'],
                chosen_action=deepcopy(action),model_input=False))
        feedback=[dict(action='SUPPLY_ITEM snack_cup',outcome='SUCCESS',success=True,tick_start=0,tick_end=10,detail='native'),
                  dict(action='DELIVER_READY_BAG suitcase',outcome='REJECTED_PRECONDITION',success=False,
                       tick_start=40,tick_end=40,detail='Only released completed bags can be delivered')]
        return decisions,contexts,feedback

    def test_exact_wait_queue_and_opportunity_counts_not_unique_gt(self):
        decisions,contexts,feedback=self.sample()
        metrics=ANALYSIS.decision_metrics(decisions,contexts,feedback)
        self.assertEqual(metrics['model_responses_observed'],5)
        self.assertEqual(metrics['wait_choices'],3)
        self.assertEqual(metrics['longest_consecutive_wait_choices']['decisions'],3)
        self.assertEqual(metrics['human_blocked_wait_with_immediate_help_available'],3)
        self.assertEqual(metrics['wait_choices_while_human_blocked_by_two_nonmatching_items'],3)
        self.assertEqual(metrics['longest_same_queue_blocked_wait_sequence']['native_seconds_between_observations'],2.)
        self.assertEqual(metrics['supply_outside_current_active_bag'],1)
        self.assertEqual(metrics['rejected_precondition_counts'],{'Only released completed bags can be delivered':1})
        self.assertIn('non-exhaustive',metrics['opportunity_interpretation'])
        self.assertEqual(metrics['evidence_issues'],[])

    def test_completed_task_failure_infra_and_missing_episode_are_separate(self):
        decisions,contexts,feedback=self.sample()
        folder='episode_1_private_priority_01/'
        self.save('controller_state.json',{'status':'ERROR'})
        self.save(folder+'result.json',dict(status='DECISION_LIMIT',success=False,completed_model_calls=5,wait_choices=3,
            invalid_outputs=0,progress={'finished_bags':['backpack','suitcase'],'delivered_bags':[]}))
        self.save(folder+'model_decisions.json',decisions);self.save(folder+'private_analysis/decision_contexts.json',contexts)
        self.save(folder+'robot_feedback.json',feedback)
        self.save('episode_2_private_priority_02/failure.json',{'error':'CPU fixture infrastructure error'})
        report=ANALYSIS.analyze(self.root)
        self.assertEqual([row['classification']for row in report['episodes']],
            ['COMPLETED_TASK_FAILURE','INFRASTRUCTURE_ERROR','NOT_STARTED_AFTER_CONTROLLER_STOP'])
        self.assertEqual(report['completed_task_failures'],1);self.assertEqual(report['infrastructure_errors'],1)
        self.assertEqual(report['episodes'][0]['recorded_finished_bags_not_delivered'],['backpack','suitcase'])
        path=folder+'model_decisions.json'
        self.assertEqual(report['source_files'][path]['sha256'],hashlib.sha256((self.root/path).read_bytes()).hexdigest())

    def test_live_partial_missing_context_is_not_task_failure_or_complete_metric(self):
        decisions,contexts,feedback=self.sample()
        self.save('controller_state.json',{'status':'RUNNING_private_priority_01'})
        folder='episode_1_private_priority_01/'
        self.save(folder+'model_decisions.json',decisions)
        self.save(folder+'private_analysis/decision_contexts.json',contexts[:2])
        report=ANALYSIS.analyze(self.root)
        self.assertEqual(report['completed_task_failures'],0)
        self.assertEqual(report['episodes'][0]['classification'],'RUNNING_OR_INCOMPLETE')
        metrics=report['episodes'][0]['observed_metrics']
        self.assertEqual(metrics['opportunity_contexts_observed'],2)
        self.assertEqual(metrics['missing_context_decision_indices'],[2,3,4])
        self.assertIn('robot_feedback.json',report['episodes'][0]['missing_metric_files'])

    def test_analysis_never_overwrites_sources_or_prior_output(self):
        source=self.save('controller_state.json',{'status':'WAITING_DEPENDENCIES'})
        before=source.read_bytes();report=ANALYSIS.analyze(self.root)
        self.assertEqual(source.read_bytes(),before)
        out=self.root/'analysis.json';ANALYSIS.write_report(out,report);written=out.read_bytes()
        with self.assertRaises(FileExistsError):ANALYSIS.write_report(out,report)
        self.assertEqual(out.read_bytes(),written)

    def test_script_parses_python39_and_mismatched_contexts_are_flagged(self):
        ast.parse((ROOT/'scripts/analyze_family_qwen_pilot.py').read_text(encoding='utf-8'),feature_version=(3,9))
        decisions,contexts,feedback=self.sample();contexts[1]['chosen_action']=None
        metrics=ANALYSIS.decision_metrics(decisions,contexts,feedback)
        self.assertTrue(metrics['evidence_issues'])

    def test_missing_archived_episode_after_claimed_completion_is_explicit(self):
        self.save('summary.json',{'status':'COMPLETED_THREE_PILOTS'})
        report=ANALYSIS.analyze(self.root)
        self.assertEqual(report['episode_classification_counts'],{'MISSING_EPISODE':3})
        self.assertEqual(report['completed_task_failures'],0)


if __name__=='__main__':unittest.main()
