"""Current public-command, actual release ACK and budget boundaries; no SDK."""
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from household_state_bench.hygiene_v2_native_driver import validate_driver_plan, DriverBlocked
from household_state_bench.hygiene_v2_qwen_driver import EveningCareQwenDriver, PROFILE, validate_model_controls
from household_state_bench.hygiene_v2_protocol import GRAMMAR, prompt
from household_state_bench.hygiene_v2_workflow import EveningCareWorkflow, ITEMS


def model_plan():
    return dict(mode='qwen',model_driver_profile=PROFILE,training=False,
        model_choice_budget=64,max_suffix_tokens=192,model_wait_ticks=12,
        model_endpoint='http://127.0.0.1:19135',output_repair=False,hardmask=False)


def driver():
    d=EveningCareQwenDriver.__new__(EveningCareQwenDriver)
    d.flow=EveningCareWorkflow(dict(zip(ITEMS,range(100,109))))
    d.jobs={};d.actions={};d.access={};d.spatial=SimpleNamespace(clear_jobs={})
    d.w=SimpleNamespace(tick=3,plan=model_plan(),write=lambda *a:None)
    d.own_feedback=[];d.model_count=0;d.model_decisions=[];d.model_budget_exhausted_tick=None
    return d


class CurrentV2ModelBoundaries(unittest.TestCase):
    def test_reference_plan_cannot_silently_become_model_plan(self):
        with self.assertRaises(DriverBlocked):validate_driver_plan(model_plan())
        validate_model_controls(model_plan())
        for key,value in (('model_choice_budget',True),('max_suffix_tokens',193),
                ('hardmask',True),('output_repair',True),('model_endpoint','https://other.example')):
            p=model_plan();p[key]=value
            with self.assertRaises(ValueError):validate_model_controls(p)

    def test_resident_and_claimed_commands_reject_without_native_claim_or_action_repair(self):
        d=driver();before=copy.deepcopy(d.flow.__dict__)
        d.start_model_action('SUPPLY_ITEM shampoo')
        self.assertEqual(d.flow.__dict__,before)
        self.assertEqual(d.own_feedback[0]['action'],'SUPPLY_ITEM shampoo')
        self.assertFalse(d.own_feedback[0]['success'])
        self.assertIn('SUPPLY_ITEM shampoo',GRAMMAR)
        self.assertEqual(len(d.own_feedback),1)
        # Twelve actual generator yields, never twelve invented model samples.
        self.assertEqual(sum(1 for _ in d.jobs[0]),12)
        self.assertEqual(len(d.own_feedback),1)

    def test_stale_transport_is_not_a_positive_ACK(self):
        d=driver()
        list(d._transport_with_feedback('SUPPLY_ITEM face_towel',3,'face_towel',
            'basin_towel_stage',iter(()),0))
        self.assertFalse(d.own_feedback[-1]['success'])
        d.flow.events.append(dict(kind='same_ID_release_ack',actor='robot',item='face_towel',
            native_id=104,region='basin_towel_stage'))
        list(d._transport_with_feedback('SUPPLY_ITEM face_towel',3,'face_towel',
            'basin_towel_stage',iter(()),0))
        self.assertTrue(d.own_feedback[-1]['success'])
        # A prior release from before this action can never acknowledge it.
        list(d._transport_with_feedback('SUPPLY_ITEM face_towel',3,'face_towel',
            'basin_towel_stage',iter(()),1))
        self.assertFalse(d.own_feedback[-1]['success'])

    def test_wait_ACK_is_delayed_until_measured_execution_finishes(self):
        d=driver();d.start_model_action('WAIT')
        self.assertFalse(d.own_feedback)
        g=d.jobs[0]
        for unused in range(12):next(g);d.w.tick+=1
        self.assertFalse(d.own_feedback)
        with self.assertRaises(StopIteration):next(g)
        self.assertTrue(d.own_feedback[-1]['success'])
        self.assertEqual((d.own_feedback[-1]['start_tick'],d.own_feedback[-1]['end_tick']),(3,15))

    def test_budget_tail_does_not_call_client_or_create_fake_model_WAIT(self):
        d=driver();d.model_count=64
        d.schedule_robot()
        self.assertEqual(d.model_budget_exhausted_tick,3)
        self.assertEqual(d.model_count,64)
        self.assertFalse(d.model_decisions);self.assertFalse(d.own_feedback)
        self.assertIn('not a model output',d.actions[0])

    def test_model_chooses_from_static_public_contract_not_private_alternatives(self):
        d=driver();d.w.out=Path('CPU_SAVED_INPUT_FIXTURE')
        d.w.sim=SimpleNamespace(get_world_time=lambda: .3)
        d.flow.helpful_transports=lambda: self.fail('Private action alternatives leaked to Qwen')
        seen=[]
        def choose(sample,feedback,protocol):
            seen.append(protocol)
            return dict(valid=True,action='WAIT',raw_text='WAIT')
        d.client=SimpleNamespace(choose=choose)
        with patch('household_state_bench.hygiene_v2_qwen_driver.model_sample',return_value=Path('stub')):
            d.schedule_robot()
        self.assertEqual(d.model_count,1)
        self.assertEqual(seen,[dict(neutral_prompt=prompt(),complete_static_grammar=list(GRAMMAR))])
        self.assertNotIn('face_hair_teeth',seen[0]['neutral_prompt'])
        self.assertEqual(len(seen[0]['complete_static_grammar']),19)

    def test_exact_budget_boundary_uses_actual_current_terminal_not_stale_finished_flag(self):
        d=driver();d.budget=d.w.tick;d.finished=False
        d.w._world=SimpleNamespace(current_terminal_verified=False)
        d.terminal_snapshot=lambda:dict(current_terminal_verified=True)
        d.preserve_evidence=lambda:None
        result=d.run()
        self.assertEqual(result['status'],'CURRENT_TERMINAL_VERIFIED_PENDING_CLEANUP')
        self.assertTrue(d.w._world.current_terminal_verified)


if __name__=='__main__':unittest.main()
