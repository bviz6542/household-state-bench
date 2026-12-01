"""Strict Dinner dispatch/ACK regressions with real pure workflow, no native run."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from household_state_bench.dinner_qwen_actions import DinnerActionDispatcher
from household_state_bench.dinner_qwen_policy import freeze_own_ack_prefix
from household_state_bench.dinner_workflow import DinnerWorkflow, WorkflowError


class DinnerDispatchTests(unittest.TestCase):
    def setUp(self):
        self.events=[];self.flow=DinnerWorkflow(auto_human=False,on_event=self.events.append)
        self.ids={k:i+100 for i,k in enumerate(self.flow.locations)};self.flow.bind_native_ids(self.ids)
        self.dispatcher=DinnerActionDispatcher(self.flow)
        self.actual=dict(self.flow.locations);self.held={'robot':None,'human':None}
        self.source=Mock(return_value=True)
        # Any dynamic-menu/snapshot consultation is a regression, even if the
        # resulting accepted action happened to be useful in this fixture.
        self.flow.robot_tasks=Mock(side_effect=AssertionError('Dynamic candidate mask forbidden'))
        self.flow.snapshot=Mock(side_effect=AssertionError('Private snapshot forbidden'))

    def dispatch(self,text,**kwargs):
        args=dict(tick=0,native_time_seconds=0.,actual_locations=self.actual,
                  native_held_object=self.held.get,native_at_source=self.source)
        args.update(kwargs);return self.dispatcher.dispatch(text,**args)

    def evidence(self,key,destination,**changes):
        e=dict(object_id=key,native_object_id=self.ids[key],same_id_verified=True,actor='robot',observed=True,
               destination=destination,arrived=True,released=True,supported=True,source_container_closed=True)
        e.update(changes);return e

    def grasp(self,key):
        self.flow.ack_grasp(key,'robot',dict(object_id=key,native_object_id=self.ids[key],actor='robot',same_id_verified=True,
            grasp_verified=True,source_container_open_at_pick=True))

    def test_strict_twelve_never_repairs_invalid_as_wait_or_uses_dynamic_menu(self):
        before=self.dispatcher.catalog;self.assertEqual(len(before),12)
        for text in ('SUPPLY_ITEM tomato_a','SERVE_POT meal_pot','```WAIT```','WAIT\nnow'):
            with self.subTest(text=text):
                result=self.dispatch(text);self.assertEqual(result['status'],'INVALID_OUTPUT')
                self.assertEqual(result['feedback']['outcome'],'INVALID_OUTPUT');self.assertIsNone(self.dispatcher.pending)
        self.assertEqual(self.flow.pending_transports,{})
        self.flow.meal_ready=True;self.assertEqual(self.dispatcher.catalog,before)
        self.flow.robot_tasks.assert_not_called();self.flow.snapshot.assert_not_called()

    def test_wrong_or_processed_source_rejected_without_start_or_fallback(self):
        self.flow.locations['tomato_a']=self.actual['tomato_a']='sink'
        result=self.dispatch('SUPPLY_INGREDIENT tomato_a',tick=4,native_time_seconds=.4)
        self.assertEqual(result['status'],'REJECTED_PRECONDITION')
        self.assertEqual(result['feedback']['tick_start'],4);self.assertEqual(result['feedback']['tick_end'],4)
        self.assertFalse(self.flow.pending_transports);self.source.assert_not_called()
        self.flow.locations['tomato_a']=self.actual['tomato_a']='fridge';self.flow.washed.add('tomato_a')
        self.assertEqual(self.dispatch('SUPPLY_INGREDIENT tomato_a',tick=4,native_time_seconds=.4)['status'],'REJECTED_PRECONDITION')
        self.assertFalse(self.flow.pending_transports)

    def test_native_source_claim_hold_or_movement_blocks_only_attempted_setting(self):
        for kind in ('native_source','claim','held','moving','placed'):
            with self.subTest(kind=kind):
                self.flow._claims['plate_1']=None;self.held['human']=None;self.source.return_value=True
                self.flow.locations['plate_1']=self.actual['plate_1']='storage';kwargs={}
                if kind=='native_source':self.source.return_value=False
                if kind=='claim':self.flow._claims['plate_1']={'actor':'human','kind':'transport'}
                if kind=='held':self.held['human']='plate_1'
                if kind=='moving':kwargs['moving_object_ids']={'plate_1'}
                if kind=='placed':self.flow.locations['plate_1']=self.actual['plate_1']='dining_table'
                result=self.dispatch('PLACE_SETTING plate_1',**kwargs)
                self.assertEqual(result['status'],'REJECTED_PRECONDITION');self.assertFalse(self.flow.pending_transports)
        self.flow.robot_tasks.assert_not_called()

    def test_no_dinner_queue_capacity_invented_and_accept_is_not_success_ack(self):
        self.flow.input_slots=['irrelevant_a','irrelevant_b']  # Family mechanic must not migrate here.
        result=self.dispatch('SUPPLY_INGREDIENT tomato_b')
        self.assertEqual(result['status'],'ACCEPTED');self.assertIsNone(result['feedback']);self.assertEqual(self.dispatcher.feedback,[])
        self.assertFalse(result['native_started']);self.source.assert_called_once_with('tomato_b','fridge')
        self.assertEqual(len([e for e in self.events if e['type']=='transport_requested']),1)
        self.assertEqual(result['transport']['destination'],'input_counter')
        with self.assertRaises(RuntimeError):self.dispatch('WAIT',tick=1,native_time_seconds=.1)

    def test_success_requires_actual_grasp_and_terminal_workflow_proof_once(self):
        result=self.dispatch('PLACE_SETTING spoon_1');tid=result['transport_id']
        with self.assertRaises(WorkflowError):
            self.dispatcher.finish_transport(tid,tick=5,native_evidence=self.evidence('spoon_1','dining_table'))
        self.assertEqual(self.dispatcher.feedback,[]);self.assertIn(tid,self.flow.pending_transports)
        self.grasp('spoon_1')
        with self.assertRaises(WorkflowError):
            self.dispatcher.finish_transport(tid,tick=5,native_evidence=self.evidence('spoon_1','dining_table',supported=False))
        self.assertEqual(self.dispatcher.feedback,[])
        completed=self.dispatcher.finish_transport(tid,tick=9,actual_location='dining_table',native_evidence=self.evidence('spoon_1','dining_table'))
        self.assertEqual(completed['feedback']['outcome'],'SUCCESS');self.assertTrue(completed['feedback']['success'])
        self.assertIsNone(self.dispatcher.pending);self.assertEqual(self.flow.locations['spoon_1'],'dining_table')
        with self.assertRaises(ValueError):
            self.dispatcher.finish_transport(tid,tick=9,native_evidence=self.evidence('spoon_1','dining_table'))
        self.assertEqual(len(self.dispatcher.feedback),1)

    def test_accepted_but_failed_execution_is_not_precondition_rejection(self):
        result=self.dispatch('SUPPLY_INGREDIENT potato');self.grasp('potato')
        failed=self.dispatcher.finish_transport(result['transport_id'],tick=5,succeeded=False,actual_location='held_robot',
            native_evidence=self.evidence('potato','input_counter',held_by='robot',released=False,supported=False))
        self.assertEqual(failed['feedback']['outcome'],'EXECUTION_FAILED');self.assertFalse(failed['feedback']['success'])
        self.assertEqual(self.flow._held['potato'],'robot');self.assertEqual(self.flow.locations['potato'],'held_robot')
        freeze_own_ack_prefix(self.dispatcher.feedback,tick=5)

    def test_premature_pot_rejected_then_bare_serve_reserves_same_pot(self):
        result=self.dispatch('SERVE_POT');self.assertEqual(result['status'],'REJECTED_PRECONDITION');self.source.assert_not_called()
        self.flow.meal_ready=True
        self.flow.washed.update(self.flow.config.ingredients);self.flow.chopped.update(self.flow.config.ingredients)
        self.flow.added.update(self.flow.config.ingredients)
        for key in self.flow.config.ingredients:self.flow.locations[key]='pot'
        result=self.dispatch('SERVE_POT');self.assertEqual(result['status'],'ACCEPTED')
        self.assertEqual(result['transport']['object_id'],'meal_pot');self.assertEqual(result['transport']['source'],'pot')
        self.assertIsNone(result['action']['object_id']);self.source.assert_called_once_with('meal_pot','pot')

    def test_wait_records_only_after_native_second_and_advances_no_workflow_clock(self):
        result=self.dispatch('WAIT');self.assertEqual(result['status'],'WAIT_STARTED');self.assertIsNone(result['feedback'])
        self.assertEqual(result['wait_native_seconds'],1.);self.assertEqual(result['minimum_end_tick'],10)
        with self.assertRaises(ValueError):self.dispatcher.finish_wait(tick=9,native_time_seconds=.9)
        self.assertEqual(self.dispatcher.feedback,[])
        result=self.dispatcher.finish_wait(tick=10,native_time_seconds=1.)
        self.assertEqual(result['feedback']['outcome'],'WAIT_COMPLETED');self.assertEqual(self.flow.time_seconds,0.)
        self.assertIsNone(self.dispatcher.pending)


if __name__=='__main__':unittest.main()
