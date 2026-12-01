"""Pure workflow attestations for the opt-in qualified-work release latch.

These cases exercise work state and evidence contracts, not native geometry.
"""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from household_state_bench.dinner_workflow import DinnerConfig, DinnerWorkflow, SERVING_BOWLS, WorkflowError


def active_case(kind,latch):
    config=DinnerConfig(ingredients=('tomato_a',),table_settings=('plate_1',),cook_seconds=1.,
        chop_uses_tool_grasp=kind=='chop',serve_in_bowls=kind=='portion',portion_seconds=12.,
        retain_qualified_work_for_release=latch)
    flow=DinnerWorkflow(config,initial_locations={'tomato_a':'pot'if kind=='portion'else'chopping_board',
                                                'plate_1':'dining_table'},auto_human=kind=='chop')
    ids={key:100+i for i,key in enumerate(flow.locations)};flow.bind_native_ids(ids)
    if kind=='chop':
        flow.bind_chopping_tool(999);flow.washed.add('tomato_a');flow.tick(0.)
        identity=dict(object_id='tomato_a',native_object_id=ids['tomato_a'],same_id_verified=True,
                      actor='human',station='chopping_board',tool_native_object_id=999)
        flow.ack_grasp('tomato_a','human',dict(identity,grasp_verified=True))
        transition=dict(identity,food_released=True,food_supported=True,at_station=True,
                        tool_grasp_verified=True,human_holds_tool=True)
        flow.ack_chop_tool_grasp(transition)
        observation=dict(transition,pose_valid=True)
        finish=dict(identity,kind='chop',pose_valid=True,work_motion_verified=True,food_released=True,
                    food_supported=True,at_station=True,tool_released=True,hands_free=True)
        return SimpleNamespace(flow=flow,key='tomato_a',duration=4.,observation=observation,finish=finish,
            observe=flow.observe_work,commit=flow.finish_work,ready=lambda:flow.work_ready,
            elapsed=lambda:flow.chop_elapsed_seconds,committed=lambda:'tomato_a'in flow.chopped,
            invalid_field='pose_valid',release_field='tool_released',support_field='food_supported',ready_event='chop_ready')
    flow.bind_serving_bowls(dict(zip(SERVING_BOWLS,(997,998))),ladle_native_id=999,
                           initial_locations=dict.fromkeys(SERVING_BOWLS,'serving_counter'))
    flow.washed.add('tomato_a');flow.chopped.add('tomato_a');flow.added.add('tomato_a');flow.tick(0.)
    flow.observe_cooking(dict(pot_id='meal_pot',native_object_id=ids['meal_pot'],on_stove=True,ingredients_retained=True));flow.tick(1.)
    key=SERVING_BOWLS[0];flow.start_portion(key)
    identity=dict(object_id=key,native_object_id=997,same_id_verified=True,actor='human',station='serving_counter',
                  pot_id='meal_pot',pot_native_object_id=ids['meal_pot'],ladle_native_object_id=999)
    observation=dict(identity,pot_on_stove=True,ingredients_retained=True,bowl_supported=True,bowl_released=True,
                     human_at_station=True,ladle_grasped=True,portion_motion_valid=True)
    finish=dict(identity,pot_on_stove=True,ingredients_retained=True,bowl_supported=True,bowl_released=True,
                at_station=True,portion_motion_verified=True,native_fill_observed=True,ladle_released=True,
                hands_free=True,native_dip_count=2,native_pour_count=2)
    return SimpleNamespace(flow=flow,key=key,duration=12.,observation=observation,finish=finish,
        observe=flow.observe_portion,commit=flow.finish_portion,ready=lambda:flow.portion_ready,
        elapsed=lambda:flow.portion_elapsed_seconds,committed=lambda:key in flow.filled_bowls,
        invalid_field='portion_motion_valid',release_field='ladle_released',support_field='bowl_supported',ready_event='portion_ready')


class QualifiedReleaseLatchTests(unittest.TestCase):
    def test_completed_work_survives_return_animation_without_extra_credit_or_early_commit(self):
        for kind in('chop','portion'):
            with self.subTest(kind=kind):
                case=active_case(kind,True);case.observe(case.observation);case.flow.tick(case.duration)
                ready=deepcopy(case.ready());self.assertIsNotNone(ready)
                invalid=dict(case.observation);invalid[case.invalid_field]=False
                case.observe(invalid);case.flow.tick(.4)
                case.flow.tick(1.)  # A fresh observation was deliberately omitted.
                case.observe(case.observation);case.flow.tick(10.)
                self.assertEqual(case.elapsed(),case.duration);self.assertEqual(case.ready(),ready)
                self.assertFalse(case.committed())
                events=case.flow.private_audit_log()['events']
                self.assertEqual(sum(e['type']==case.ready_event for e in events),1)

    def test_unfinished_work_still_resets_on_invalid_or_missing_fresh_evidence(self):
        for kind in('chop','portion'):
            with self.subTest(kind=kind):
                case=active_case(kind,True);case.observe(case.observation);case.flow.tick(case.duration-.1)
                self.assertIsNone(case.ready())
                invalid=dict(case.observation);invalid[case.invalid_field]=False
                case.observe(invalid);case.flow.tick(.1)
                self.assertEqual(case.elapsed(),0.);self.assertIsNone(case.ready())
                case.flow.tick(20.);self.assertEqual(case.elapsed(),0.)
                case.observe(case.observation);case.flow.tick(.1)
                self.assertAlmostEqual(case.elapsed(),.1);self.assertFalse(case.committed())

    def test_default_legacy_profile_still_resets_even_after_qualification(self):
        self.assertFalse(DinnerConfig().retain_qualified_work_for_release)
        for kind in('chop','portion'):
            with self.subTest(kind=kind):
                case=active_case(kind,False);case.observe(case.observation);case.flow.tick(case.duration)
                self.assertIsNotNone(case.ready())
                case.flow.tick(.1)
                self.assertEqual(case.elapsed(),0.);self.assertIsNone(case.ready());self.assertFalse(case.committed())

    def test_latched_duration_cannot_bypass_release_free_hands_or_current_support_evidence(self):
        for kind in('chop','portion'):
            with self.subTest(kind=kind):
                case=active_case(kind,True);case.observe(case.observation);case.flow.tick(case.duration);case.flow.tick(.5)
                self.assertIsNotNone(case.ready())
                for field in(case.release_field,case.support_field,'hands_free'):
                    bad=dict(case.finish);bad[field]=False
                    with self.subTest(kind=kind,field=field),self.assertRaises(WorkflowError):case.commit(bad)
                    self.assertFalse(case.committed());self.assertIsNotNone(case.ready())
                if kind=='portion':
                    bad=dict(case.finish,native_pour_count=1)
                    with self.assertRaises(WorkflowError):case.commit(bad)
                case.commit(case.finish)
                self.assertTrue(case.committed());self.assertIsNone(case.ready())


if __name__=='__main__':unittest.main()
