"""Synthetic evidence tests exercise the pure contract, never native success."""
import json
from pathlib import Path
import unittest

from household_state_bench.exercise_workflow import ExerciseWorkflow, ExerciseError, parse_action, WORK_ITEM
from household_state_bench.exercise_motion import Timeline, playback_indices

REPO=Path(__file__).resolve().parents[1]


def evidence(actor='human',key='barbell',**extra):
    fields=dict(actor=actor,object_id=key,same_native_id=True,grasp_verified=True,hand_fit_verified=True,
                released=True,supported=True,hand_empty=True,route_verified=True,work_pose_verified=True,
                rig_and_bar_frame_verified=True,native_pose_verified=True,feet_verified=True,
                bar_frame_verified=True,bilateral_grip_verified=True,all_samples_verified=True,
                motion_path_verified=True,reachable=True)
    fields.update(extra);return fields


def play_set(flow):
    timeline=Timeline.load(REPO/'assets/payloads/home_exercise_v1/motions/barbell_deadlift_positions.npz')
    flow.begin_deadlift(evidence())
    for index in playback_indices():
        s=timeline.sample(index);obj=flow.private_audit()['objects']['barbell']
        if s['held']and obj['held_by']is None:flow.ack_grasp('human','barbell',evidence())
        flow.record_deadlift_sample(index,s['source_seconds'],s['phase'],s['repetition'],s['held'],
                                   evidence(source_index=index))
    flow.commit_deadlift(evidence())


def transport(flow,key,action='SUPPLY_ITEM',actor='robot'):
    zone=flow.claim_transport(actor,action,key)
    flow.ack_grasp(actor,key,evidence(actor,key))
    flow.ack_transport_release(actor,key,zone,evidence(actor,key,zone=zone))
    return zone


def depart(flow):
    flow.ack_departure(dict(actor='human',actual_locomotion=True,outside_lift_zone=True,
                           at_next_station=True,hands_empty=True))


class ExerciseContractTests(unittest.TestCase):
    def test_complete_static_language_and_no_special_bar_supply(self):
        self.assertEqual(parse_action('SUPPLY_ITEM hand_towel'),('SUPPLY_ITEM','hand_towel'))
        self.assertEqual(parse_action('RETURN_ITEM barbell'),('RETURN_ITEM','barbell'))
        for bad in ('SUPPLY_ITEM barbell','RETURN_ITEM yoga_mat','WAIT\nRETURN_ITEM barbell','PICK barbell'):
            with self.assertRaises(ExerciseError):parse_action(bad)

    def test_time_alone_never_commits(self):
        flow=ExerciseWorkflow();flow.advance_clock(1000.)
        self.assertFalse(flow.terminal())
        with self.assertRaises(ExerciseError):flow.commit_deadlift(evidence())

    def test_initial_multiple_helpful_choices_are_private(self):
        flow=ExerciseWorkflow('towel_first')
        self.assertEqual(set(flow.private_helpful_actions()),{'SUPPLY_ITEM yoga_block','SUPPLY_ITEM hand_towel'})
        public=json.dumps(flow.public_facts(('barbell','hand_towel'),True))
        for forbidden in ('towel_first','completed','departed','priority','used','DeadliftSet'):
            self.assertNotIn(forbidden,public)

    def test_wrong_native_identity_or_release_zone_cannot_commit(self):
        flow=ExerciseWorkflow();zone=flow.claim_transport('robot','SUPPLY_ITEM','yoga_block')
        with self.assertRaises(ExerciseError):flow.ack_grasp('robot','yoga_block',evidence('robot','hand_towel'))
        flow.ack_grasp('robot','yoga_block',evidence('robot','yoga_block'))
        with self.assertRaises(ExerciseError):flow.ack_transport_release('robot','yoga_block','linen_home',evidence('robot','yoga_block',zone='linen_home'))
        self.assertEqual(flow.private_audit()['objects']['yoga_block']['held_by'],'robot')
        with self.assertRaises(ExerciseError):flow.claim_transport('robot','SUPPLY_ITEM','hand_towel')
        flow.ack_transport_release('robot','yoga_block',zone,evidence('robot','yoga_block',zone=zone))

    def test_bar_cannot_be_cleared_before_work_or_departure(self):
        flow=ExerciseWorkflow()
        with self.assertRaises(ExerciseError):flow.claim_transport('robot','RETURN_ITEM','barbell')
        play_set(flow)
        with self.assertRaises(ExerciseError):flow.claim_transport('robot','RETURN_ITEM','barbell')
        with self.assertRaises(ExerciseError):flow.ack_departure(dict(actor='human',actual_locomotion=True,
            outside_lift_zone=False,at_next_station=True,hands_empty=True))
        depart(flow)
        self.assertEqual(flow.claim_transport('robot','RETURN_ITEM','barbell'),'equipment_storage')

    def test_floor_pause_cannot_release_and_retains_claim(self):
        flow=ExerciseWorkflow();flow.begin_deadlift(evidence())
        timeline=Timeline.load(REPO/'assets/payloads/home_exercise_v1/motions/barbell_deadlift_positions.npz')
        attacked=False
        for index in playback_indices():
            s=timeline.sample(index)
            if s['held']and flow.private_audit()['objects']['barbell']['held_by']is None:
                flow.ack_grasp('human','barbell',evidence())
            if s['phase']=='floor_hold':
                with self.assertRaises(ExerciseError):
                    flow.record_deadlift_sample(index,s['source_seconds'],s['phase'],s['repetition'],False,evidence(source_index=index))
                self.assertEqual(flow.private_audit()['objects']['barbell']['held_by'],'human')
                attacked=True;break
            flow.record_deadlift_sample(index,s['source_seconds'],s['phase'],s['repetition'],s['held'],evidence(source_index=index))
        self.assertTrue(attacked)

    def test_missing_source_samples_rejected(self):
        flow=ExerciseWorkflow();flow.begin_deadlift(evidence())
        with self.assertRaises(ExerciseError):flow.record_deadlift_sample(3,.1,'standing',0,False,evidence(source_index=3))
        flow.record_deadlift_sample(0,0.,'standing',0,False,evidence(source_index=0))
        with self.assertRaises(ExerciseError):flow.record_deadlift_sample(6,.2,'standing',0,False,evidence(source_index=6))

    def test_adaptive_policy_uses_an_available_alternative(self):
        flow=ExerciseWorkflow('block_first');play_set(flow);depart(flow)
        transport(flow,'hand_towel')
        self.assertEqual(flow.choose_private_work(),'TowelWipe')
        flow=ExerciseWorkflow('available_first');play_set(flow);depart(flow)
        transport(flow,'hand_towel');transport(flow,'yoga_block')
        with self.assertRaises(ExerciseError):flow.choose_private_work()
        self.assertEqual(flow.choose_private_work({'TowelWipe':.3,'BlockStretch':.9}),'TowelWipe')
        self.assertEqual(flow.choose_private_work({'TowelWipe':.9,'BlockStretch':.3}),'BlockStretch')

    def test_unused_towel_return_is_not_used_cleanup(self):
        flow=ExerciseWorkflow();transport(flow,'hand_towel')
        self.assertEqual(transport(flow,'hand_towel','RETURN_ITEM'),'linen_home')
        self.assertFalse(flow.private_audit()['objects']['hand_towel']['used'])

    def test_both_next_works_and_current_final_supports_required(self):
        flow=ExerciseWorkflow();play_set(flow);depart(flow)
        transport(flow,'yoga_block');transport(flow,'hand_towel')
        for work,key in WORK_ITEM.items():
            flow.begin_next_work(work,evidence(key=key))
            if work=='TowelWipe':
                with self.assertRaises(ExerciseError):flow.commit_next_work(evidence(key=key,work=work))
                flow.ack_grasp('human',key,evidence(key=key))
            flow.commit_next_work(evidence(key=key,work=work))
        self.assertFalse(flow.terminal())
        for key in ('barbell','yoga_block','hand_towel'):transport(flow,key,'RETURN_ITEM')
        self.assertTrue(flow.terminal())
        with self.assertRaises(ExerciseError):flow.claim_transport('robot','RETURN_ITEM','barbell')


if __name__=='__main__':unittest.main()
