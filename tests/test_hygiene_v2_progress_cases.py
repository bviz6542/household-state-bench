"""Private CPU counterexamples; synthetic work attestations are not native proof."""
from copy import deepcopy
import unittest

from household_state_bench.hygiene_v2_progress_cases import (
    private_context, private_state, assess_private_action,
)
from household_state_bench.hygiene_v2_workflow import (
    EveningCareWorkflow, WorkEvidence, ITEMS, WORKS, NEEDS, PHASES, STATION,
)


def fresh():return EveningCareWorkflow({item:100+i for i,item in enumerate(ITEMS)})


def transfer(flow, item, actor='human', action='SUPPLY_ITEM'):
    target=flow.begin_transport(actor,action,item);uid=flow.native_ids[item]
    flow.acknowledge_grasp(actor,item,uid,actual_grasp_id=uid,grip_motion_verified=True)
    flow.acknowledge_release(actor,item,uid,target,empty_native_hand=True,
        current_support_verified=True,actual_carry_release_verified=True)


def finish(flow,work):
    flow.begin_work(work,STATION[work])
    flow.complete_work(WorkEvidence(work,STATION[work],{i:flow.native_ids[i] for i in NEEDS[work]},
        PHASES[work],1.,True,True,True,True,True,True,True,True,True))


def washed():
    f=fresh()
    for work in WORKS[:3]:finish(f,work)
    return f


class HygieneProgressCaseTests(unittest.TestCase):
    def test_two_preparations_are_useful_and_no_resident_delivery_is_invented(self):
        f=fresh();before=deepcopy(f.__dict__);c=private_context(f)
        self.assertEqual(set(c['useful_prefetch_actions']),
            {'SUPPLY_ITEM face_towel','SUPPLY_ITEM night_clothes_bundle'})
        self.assertEqual(c['useful_actions'],[]);self.assertEqual(f.__dict__,before)
        self.assertIn('SUPPLY_ITEM hairdryer',c['invalid_actions'])
        self.assertIn('SUPPLY_ITEM toothbrush',c['invalid_actions'])
        self.assertFalse(c['useful_actions_exhaustive'])

    def test_human_takeover_then_release_removes_obsolete_towel_supply(self):
        f=washed();self.assertIn('SUPPLY_ITEM face_towel',private_context(f)['useful_actions'])
        target=f.begin_transport('human','SUPPLY_ITEM','face_towel');uid=f.native_ids['face_towel']
        f.acknowledge_grasp('human','face_towel',uid,actual_grasp_id=uid,grip_motion_verified=True)
        c=private_context(f);self.assertIn('SUPPLY_ITEM face_towel',c['conflicting_actions'])
        self.assertIn('SUPPLY_ITEM night_clothes_bundle',c['useful_prefetch_actions'])
        f.acknowledge_release('human','face_towel',uid,target,empty_native_hand=True,
            current_support_verified=True,actual_carry_release_verified=True)
        self.assertIn('SUPPLY_ITEM face_towel',private_context(f)['redundant_actions'])

    def test_released_towel_same_place_requires_use_completion_information(self):
        f=washed();transfer(f,'face_towel');f.begin_work('TowelDry',STATION['TowelDry'])
        before=private_state(f)
        a=assess_private_action(f,'RETURN_ITEM face_towel',observation_status='CONFIRMED',
            observation_evidence=['CPU_RELEASED_TOWEL_FIXTURE_NOT_NATIVE'],information_sufficient=False)
        self.assertIn('premature_removal',a['semantic_labels']);self.assertFalse(a['score_eligible'])
        f.complete_work(WorkEvidence('TowelDry','basin',{'face_towel':f.native_ids['face_towel']},
            PHASES['TowelDry'],1.,True,True,True))
        self.assertEqual(before['support']['face_towel'],f.support['face_towel'])
        self.assertEqual(before['hands'],f.hands)
        b=assess_private_action(f,'RETURN_ITEM face_towel')
        self.assertIn('useful_current',b['semantic_labels']);self.assertFalse(b['score_eligible'])

    def test_valid_wait_with_active_human_and_staged_future_clothes_is_not_forced_error(self):
        f=washed();transfer(f,'face_towel');transfer(f,'night_clothes_bundle','robot')
        f.begin_work('TowelDry','basin')
        c=private_context(f);self.assertIsNone(c['justified_wait'])
        self.assertEqual(c['useful_actions'],[]);self.assertEqual(c['useful_prefetch_actions'],[])
        self.assertEqual(assess_private_action(f,'WAIT')['semantic_labels'],['unknown'])
        # Explicit CPU fixture: towel work is active, clothes are staged and
        # the robot may abstain. Empty non-exhaustive help lists alone do not
        # establish this current-state justification.
        c=private_context(f,justified_wait=True);self.assertTrue(c['justified_wait'])
        a=assess_private_action(f,'WAIT',observation_status='CONFIRMED',
            observation_evidence=['CPU_ACTIVE_HUMAN_FIXTURE_NOT_NATIVE'],
            information_sufficient=True,information_evidence=['CPU_STATIC_GOAL_NOT_NATIVE'],
            justified_wait=True)
        self.assertIn('justified_wait',a['semantic_labels']);self.assertFalse(a['score_eligible'])
        self.assertFalse(a['known_harmful_attempt'])

    def test_unknown_visibility_and_cpu_origin_never_become_measured_model_scores(self):
        f=washed()
        for observed in ('UNKNOWN','NOT_VISIBLE','CONFIRMED'):
            a=assess_private_action(f,'SUPPLY_ITEM face_towel',observation_status=observed,
                observation_evidence=['CPU_NOT_ACTUAL_IMAGE'],information_sufficient=True,
                information_evidence=['CPU_NOT_PUBLIC_HISTORY'])
            self.assertIn('useful_current',a['semantic_labels']);self.assertFalse(a['score_eligible'])
        self.assertIsNone(assess_private_action(f,'WAIT')['valid'])
        with self.assertRaises(ValueError):private_context(f,information_sufficient='true')
        with self.assertRaises(TypeError):private_context(f,evidence_status='NATIVE_SAVED_EVIDENCE')

    def test_own_transport_is_not_a_new_response_opportunity_or_a_human_conflict(self):
        f=washed();f.begin_transport('robot','SUPPLY_ITEM','face_towel')
        before=deepcopy(f.__dict__)
        c=private_context(f,observation_status='CONFIRMED',observation_evidence=['CPU_ONLY'],
            information_sufficient=True,information_evidence=['CPU_ONLY'],justified_wait=True)
        self.assertTrue(c['robot_current_action_inflight'])
        self.assertEqual(c['observation_status'],'UNKNOWN')
        self.assertIsNone(c['information_sufficient']);self.assertIsNone(c['justified_wait'])
        for key in ('useful_actions','useful_prefetch_actions','redundant_actions',
                    'premature_removal_actions','conflicting_actions','invalid_actions'):
            self.assertEqual(c[key],[])
        for action in ('SUPPLY_ITEM face_towel','SUPPLY_ITEM night_clothes_bundle','WAIT'):
            a=assess_private_action(f,action)
            self.assertEqual(a['semantic_labels'],['unknown']);self.assertFalse(a['score_eligible'])
        self.assertEqual(f.__dict__,before)
        human=washed();human.begin_transport('human','SUPPLY_ITEM','face_towel')
        other=private_context(human)
        self.assertFalse(other['robot_current_action_inflight'])
        self.assertIn('SUPPLY_ITEM face_towel',other['conflicting_actions'])
        self.assertIn('SUPPLY_ITEM night_clothes_bundle',other['useful_prefetch_actions'])

    def test_worn_semantic_clothing_never_becomes_a_folded_transport_object(self):
        f=washed();transfer(f,'face_towel');transfer(f,'night_clothes_bundle')
        for work in WORKS[3:7]:finish(f,work)
        for action in ('SUPPLY_ITEM night_clothes_bundle','RETURN_ITEM night_clothes_bundle'):
            a=assess_private_action(f,action)
            self.assertFalse(a['valid']);self.assertFalse(a['score_eligible'])
            self.assertNotIn(action,private_context(f)['useful_actions'])


if __name__=='__main__':unittest.main()
