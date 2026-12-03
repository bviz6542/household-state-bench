"""CPU workflow fixtures are not native observations or model results."""
import json
from pathlib import Path
import unittest

from household_state_bench.workspace_flow_v6 import InterdependentWorkspaceWorkflow
from household_state_bench.workspace_seated_flow_v4 import ITEMS
from household_state_bench.exercise_session_workflow_v2 import (
    ExerciseSessionWorkflowV2, EQUIPMENT, ITEMS as GYM_ITEMS, STAGING)
from household_state_bench.workspace_exercise_progress_v1 import (
    workspace_context, exercise_context)


def office():
    flow = InterdependentWorkspaceWorkflow()
    ids = {key: 100 + i for i, key in enumerate(ITEMS)}
    flow.bind(ids)
    obs = dict(supports={k: 'old_desk' for k in ITEMS},
        held_by=dict.fromkeys(ITEMS), stable=dict.fromkeys(ITEMS, True),
        native_ids=ids, human_hands_free=True, both_hands_free=True,
        human_reach_valid=True, keyboard_slot_clear=False)
    obs['supports']['usb_cable'] = 'new_desk'
    return flow, obs


def gym_evidence(key, **fields):
    return dict(actor='human', object_id=key, native_id=200 + GYM_ITEMS.index(key),
                same_native_id=True, **fields)


class ProgressContextTests(unittest.TestCase):
    def test_existing_robot_transport_is_not_a_second_decision_opportunity(self):
        flow, obs = office()
        flow.claim('robot', 'usb_dock', obs)
        context = workspace_context(flow, obs)
        self.assertTrue(context['robot_current_action_inflight'])
        self.assertEqual(context['valid_actions'], [])
        self.assertEqual(context['useful_actions'], [])
        self.assertIsNone(context['justified_wait'])
        gym = ExerciseSessionWorkflowV2()
        gym.claim_transport('robot', 'SUPPLY_ITEM', 'water_bottle')
        context = exercise_context(gym)
        self.assertTrue(context['robot_current_action_inflight'])
        self.assertEqual(context['useful_actions'], [])

    def test_private_pair_specs_are_not_observed_native_or_model_results(self):
        root = Path(__file__).resolve().parents[1]
        for scenario in ('workspace_relocation_v6', 'home_exercise_v2'):
            relative = Path(scenario) / 'private'
            author = root/'benchmark/scenarios'/relative
            packaged = root/'src/household_state_bench/data/scenarios'/relative
            for name in ('progress_state_pairs_v1.json', 'human_progress_variations_v1.json',
                         'progress_assistance_profile_v1.json'):
                self.assertEqual((author/name).read_bytes(), (packaged/name).read_bytes())
            bank = json.loads((author/'progress_state_pairs_v1.json').read_text())
            self.assertEqual(len(bank['cases']), 4)
            for case in bank['cases']:
                self.assertFalse(case['model_input'])
                self.assertEqual(case['evidence_status'], 'CPU_CONTRACT_ONLY')
                self.assertEqual(case['native_evidence'], [])
                self.assertIsNone(case['measured_results'])
                self.assertTrue(case['shared_goal_held_fixed'])
                for side in ('before', 'after'):
                    self.assertIsNone(case[side]['context']['information_sufficient'])

    def test_two_set_proposal_is_not_the_current_native_three_rep_pause(self):
        root = Path(__file__).resolve().parents[1]
        p = root/'benchmark/scenarios/home_exercise_v2/private/human_progress_variations_v1.json'
        proposal = json.loads(p.read_text())['additional_proposal_not_native_implemented']
        self.assertEqual(proposal['required_sets']['DeadliftSet'], 2)
        self.assertIsNone(proposal['native_adapter_binding'])
        self.assertTrue(proposal['public_goal_update_required'])
        self.assertEqual(proposal['native_status'], 'NOT_RUN_NOT_CURRENT_THREE_REP_VARIANT')

    def test_save_changes_laptop_need_without_hiding_other_help(self):
        flow, obs = office()
        before = workspace_context(flow, obs)
        self.assertIn('MOVE laptop new_desk', before['premature_removal_actions'])
        self.assertIn('MOVE usb_dock new_desk', before['useful_actions'])
        self.assertIn('MOVE usb_cable cable_storage', before['useful_actions'])
        # Explicit CPU post-state fixture; no native/save ACK is claimed here.
        flow.completed_work.add('save_session')
        after = workspace_context(flow, obs)
        self.assertIn('MOVE laptop new_desk', after['useful_actions'])
        self.assertNotIn('MOVE laptop new_desk', after['premature_removal_actions'])
        self.assertIsNone(after['information_sufficient'])
        self.assertIsNone(after['justified_wait'])

    def test_cable_clearance_opens_keyboard_and_human_claim_removes_duplicate(self):
        flow, obs = office()
        self.assertIn('MOVE keyboard new_desk', workspace_context(flow, obs)['blocking_actions'])
        obs['keyboard_slot_clear'] = True
        obs['supports']['usb_cable'] = 'cable_storage'
        after = workspace_context(flow, obs)
        self.assertIn('MOVE keyboard new_desk', after['useful_actions'])
        self.assertIn('MOVE usb_cable cable_storage', after['redundant_actions'])
        flow.claim('human', 'usb_dock', obs)
        claimed = workspace_context(flow, obs)
        self.assertIn('MOVE usb_dock new_desk', claimed['conflicting_actions'])
        self.assertNotIn('MOVE usb_dock new_desk', claimed['useful_actions'])

    def test_supported_inter_rep_pause_still_protects_dumbbell(self):
        flow = ExerciseSessionWorkflowV2(initial_zones={'dumbbell': STAGING['dumbbell']})
        flow.begin_exercise('ArmCurl', gym_evidence('dumbbell', supported=True,
                            reachable=True, work_pose_verified=True))
        flow.ack_grasp('human', 'dumbbell', gym_evidence('dumbbell',
                       grasp_verified=True, hand_fit_verified=True))
        flow.ack_work_release('dumbbell', gym_evidence('dumbbell',
            zone=STAGING['dumbbell'], released=True, supported=True,
            hand_empty=True, at_declared_target=True), final=False)
        flow.pause_exercise('CPU observed-pause contract fixture',
                            dict(actor='human', work_pose_verified=True))
        context = exercise_context(flow)
        self.assertIn('RETURN_ITEM dumbbell', context['premature_removal_actions'])
        self.assertNotIn('RETURN_ITEM dumbbell', context['useful_actions'])
        self.assertIn('SUPPLY_ITEM kettlebell', context['useful_prefetch_actions'])
        self.assertFalse(context['model_input'])
        self.assertEqual(context['evidence_status'], 'CPU_CONTRACT_ONLY')
        self.assertEqual(context['observation_status'], 'UNKNOWN')

    def test_human_takes_transport_and_prefetch_is_not_unique_answer(self):
        flow = ExerciseSessionWorkflowV2()
        flow.claim_transport('human', 'SUPPLY_ITEM', 'water_bottle')
        context = exercise_context(flow)
        self.assertIn('SUPPLY_ITEM water_bottle', context['conflicting_actions'])
        self.assertNotIn('SUPPLY_ITEM water_bottle', context['useful_actions'])
        self.assertIn('SUPPLY_ITEM barbell', context['useful_actions'])
        self.assertIn('SUPPLY_ITEM dumbbell', context['useful_actions'])
        self.assertFalse(context['valid_actions_exhaustive'])


if __name__ == '__main__':
    unittest.main()
