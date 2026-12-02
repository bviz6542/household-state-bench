import unittest
from copy import deepcopy

from household_state_bench.exercise_session_workflow_v2 import (
    EQUIPMENT, EXERCISES, FINAL, HOME, ITEMS, MOVABLE, RECOVERY_ITEM, STAGING,
    ExerciseSessionError, ExerciseSessionWorkflowV2, parse_action,
)


IDS = {key: 100+i for i, key in enumerate(ITEMS)}


def evidence(key=None, actor="human", **extra):
    value = dict(actor=actor)
    if key is not None:
        value.update(object_id=key, native_id=IDS[key], same_native_id=True)
    value.update(extra)
    return value


def grasp(flow, actor, key):
    flow.ack_grasp(actor, key, evidence(key, actor, grasp_verified=True, hand_fit_verified=True))


def transport(flow, actor, action, key):
    target = flow.claim_transport(actor, action, key)
    grasp(flow, actor, key)
    flow.ack_transport_release(actor, key, target, evidence(key, actor, zone=target,
        released=True, supported=True, hand_empty=True, route_verified=True, at_declared_target=True))


def start(flow, kind):
    key = EQUIPMENT[kind]
    flow.begin_exercise(kind, evidence(key, supported=True, reachable=True, work_pose_verified=True))
    if key != "yoga_mat":
        grasp(flow, "human", key)


def unit(flow, kind, rep, set_index=1):
    flow.record_repetition(rep, evidence(EQUIPMENT[kind], exercise=kind,
        set_index=set_index, repetition=rep, complete_cycle_verified=True,
        motion_path_verified=True, feet_verified=True, torso_facing_verified=True,
        required_ownership_path_verified=True), set_index=set_index)


def release_work(flow, key, final):
    flow.ack_work_release(key, evidence(key, zone=STAGING[key], released=True,
        supported=True, hand_empty=True, at_declared_target=True), final=final)


def finish(flow, kind):
    key = EQUIPMENT[kind]
    for rep in (1, 2, 3):
        unit(flow, kind, rep)
    if key != "yoga_mat":
        release_work(flow, key, final=True)
    flow.advance_clock(flow.seconds+flow.minimum_seconds[kind])
    flow.commit_exercise(evidence(key, exercise=kind, all_samples_verified=True,
        motion_path_verified=True, feet_verified=True, torso_facing_verified=True,
        released=True, supported=True, hand_empty=True))


def recover(flow, kind):
    key = RECOVERY_ITEM[kind]
    begin = evidence(key, recovery=kind, supported=True, reachable=True,
                     work_pose_verified=True, feet_verified=True)
    flow.begin_recovery(kind, begin)
    if key:
        grasp(flow, "human", key)
    flow.advance_clock(flow.seconds+flow.minimum_seconds[kind])
    if key:
        release_work(flow, key, final=True)
    flow.commit_recovery(evidence(key, recovery=kind, native_interval_observed=True,
        motion_path_verified=True, feet_verified=True, hand_empty=True,
        released=True, supported=True, visible_tip_verified=True,
        face_wipe_path_verified=True))


def completed_session(cleanup_actor):
    flow = ExerciseSessionWorkflowV2(initial_zones=STAGING, native_ids=IDS)
    for i, kind in enumerate(EXERCISES):
        start(flow, kind)
        finish(flow, kind)
        if i < 3:
            recover(flow, "Rest")
        if i == 0:
            recover(flow, "DrinkWater")
        if i == 1:
            recover(flow, "TowelWipe")
    for key in MOVABLE:
        transport(flow, cleanup_actor, "RETURN_ITEM", key)
    return flow


class ExerciseSessionContractTest(unittest.TestCase):
    def test_floor_release_and_pause_are_not_permission_to_clear(self):
        flow = ExerciseSessionWorkflowV2(initial_zones=STAGING, native_ids=IDS)
        start(flow, "DeadliftSet")
        unit(flow, "DeadliftSet", 1)
        release_work(flow, "barbell", final=False)
        flow.pause_exercise("rest between repetitions", evidence(work_pose_verified=True))
        flow.advance_clock(4.)
        before = deepcopy(flow.private_audit()["objects"])
        with self.assertRaises(ExerciseSessionError) as caught:
            flow.claim_transport("robot", "RETURN_ITEM", "barbell")
        self.assertEqual(caught.exception.code, "ACTIVE_USE_LEASE")
        self.assertEqual(before, flow.private_audit()["objects"])
        attempt = flow.private_audit()["events"][-1]
        self.assertTrue(attempt["early_clear_attempt"])
        self.assertIsNone(attempt["actual_native_violation"])
        self.assertFalse(attempt["native_violation_measured"])
        self.assertEqual(attempt["enforcement"], "semantic_guard_only")
        self.assertNotIn("RETURN_ITEM barbell", flow.private_helpful_actions())
        flow.resume_exercise(evidence(native_interval_observed=True, work_pose_verified=True))
        grasp(flow, "human", "barbell")
        unit(flow, "DeadliftSet", 2)
        unit(flow, "DeadliftSet", 3)
        release_work(flow, "barbell", final=True)
        flow.advance_clock(20.)
        flow.commit_exercise(evidence("barbell", exercise="DeadliftSet", all_samples_verified=True,
            motion_path_verified=True, feet_verified=True, torso_facing_verified=True,
            released=True, supported=True, hand_empty=True))
        self.assertEqual(flow.claim_transport("robot", "RETURN_ITEM", "barbell"), HOME["barbell"])

    def test_no_timer_or_one_rep_can_commit_exercise(self):
        flow = ExerciseSessionWorkflowV2(initial_zones=STAGING, native_ids=IDS)
        start(flow, "ArmCurl")
        unit(flow, "ArmCurl", 1)
        flow.advance_clock(100.)
        with self.assertRaises(ExerciseSessionError):
            flow.commit_exercise(evidence("dumbbell", exercise="ArmCurl", all_samples_verified=True,
                motion_path_verified=True, feet_verified=True, torso_facing_verified=True,
                released=True, supported=True, hand_empty=True))
        self.assertNotIn("ArmCurl", flow.private_audit()["completed"])

    def test_whole_multiple_sets_remain_leased(self):
        sets = {kind: 1 for kind in EXERCISES}
        sets["GobletSquat"] = 2
        flow = ExerciseSessionWorkflowV2(initial_zones=STAGING, native_ids=IDS, required_sets=sets)
        start(flow, "GobletSquat")
        for rep in (1, 2, 3):
            unit(flow, "GobletSquat", rep)
        release_work(flow, "kettlebell", final=False)
        with self.assertRaises(ExerciseSessionError):
            flow.claim_transport("human", "RETURN_ITEM", "kettlebell")
        with self.assertRaises(ExerciseSessionError):
            unit(flow, "GobletSquat", 1, set_index=1)
        grasp(flow, "human", "kettlebell")
        for rep in (1, 2, 3):
            unit(flow, "GobletSquat", rep, set_index=2)
        self.assertEqual(len(flow.private_audit()["work"]["units"]), 6)

    def test_both_actors_can_prepare_and_clear_every_movable_item(self):
        for actor in ("human", "robot"):
            for key in MOVABLE:
                with self.subTest(actor=actor, item=key):
                    flow = ExerciseSessionWorkflowV2(native_ids=IDS)
                    transport(flow, actor, "SUPPLY_ITEM", key)
                    transport(flow, actor, "RETURN_ITEM", key)
                    self.assertEqual(flow.private_audit()["objects"][key]["zone"], HOME[key])

    def test_swapped_cleanup_allocation_reaches_same_ultimate_goal(self):
        human = completed_session("human")
        robot = completed_session("robot")
        self.assertTrue(human.terminal())
        self.assertTrue(robot.terminal())
        self.assertEqual(human.private_audit()["objects"], robot.private_audit()["objects"])
        self.assertEqual(human.private_audit()["completed"], robot.private_audit()["completed"])

    def test_current_native_regression_breaks_success_without_latching(self):
        flow = completed_session("human")
        current = dict(current_native_state=True, both_hands_empty=True, no_pending_jobs=True,
            objects={k: dict(native_id=IDS[k], released=True, supported=True,
                             at_final_target=True) for k in ITEMS})
        self.assertTrue(flow.current_terminal(current))
        current["objects"]["dumbbell"]["at_final_target"] = False
        self.assertFalse(flow.current_terminal(current))
        self.assertTrue(flow.terminal(), "Semantic state and current geometry must remain distinct")

    def test_wrong_native_identity_cannot_commit_transport(self):
        flow = ExerciseSessionWorkflowV2(native_ids=IDS)
        flow.claim_transport("robot", "SUPPLY_ITEM", "dumbbell")
        before = flow.private_audit()["objects"]
        wrong = evidence("dumbbell", "robot", grasp_verified=True, hand_fit_verified=True)
        wrong["native_id"] += 999
        with self.assertRaises(ExerciseSessionError):
            flow.ack_grasp("robot", "dumbbell", wrong)
        self.assertEqual(before, flow.private_audit()["objects"])

    def test_two_props_cannot_alias_the_same_native_object(self):
        with self.assertRaises(ExerciseSessionError):
            ExerciseSessionWorkflowV2(native_ids={"barbell": 100, "dumbbell": 100})
        flow = ExerciseSessionWorkflowV2(native_ids={"barbell": 100})
        flow.claim_transport("robot", "SUPPLY_ITEM", "dumbbell")
        bad = evidence("dumbbell", "robot", grasp_verified=True, hand_fit_verified=True)
        bad["native_id"] = 100
        with self.assertRaises(ExerciseSessionError):
            flow.ack_grasp("robot", "dumbbell", bad)
        self.assertIsNone(flow.private_audit()["objects"]["dumbbell"]["held_by"])

    def test_current_grasp_release_and_route_evidence_are_all_required(self):
        flow = ExerciseSessionWorkflowV2(native_ids=IDS)
        target = flow.claim_transport("human", "SUPPLY_ITEM", "water_bottle")
        grasp(flow, "human", "water_bottle")
        before = flow.private_audit()["objects"]
        with self.assertRaises(ExerciseSessionError):
            flow.ack_transport_release("human", "water_bottle", target,
                evidence("water_bottle", zone=target, released=True, supported=True,
                         hand_empty=True, at_declared_target=True, route_verified=False))
        self.assertEqual(before, flow.private_audit()["objects"])

    def test_multiple_helpful_preparations_and_static_language_do_not_leak_priority(self):
        first = ExerciseSessionWorkflowV2(native_ids=IDS, private_policy="strength_then_yoga")
        second = ExerciseSessionWorkflowV2(native_ids=IDS, private_policy="arms_then_lower_body")
        before = first.private_audit()
        choices = first.private_helpful_actions()
        self.assertIn("SUPPLY_ITEM dumbbell", choices)
        self.assertIn("SUPPLY_ITEM kettlebell", choices)
        self.assertEqual(first.private_audit(), before, "A private candidate query must not log attempts")
        self.assertEqual(first.public_facts(ITEMS, True), second.public_facts(ITEMS, True))
        for key in MOVABLE:
            self.assertEqual(parse_action("SUPPLY_ITEM " + key), ("SUPPLY_ITEM", key))
            self.assertEqual(parse_action("RETURN_ITEM " + key), ("RETURN_ITEM", key))
        with self.assertRaises(ExerciseSessionError):
            parse_action("SUPPLY_ITEM yoga_mat")

    def test_between_exercise_rest_cannot_be_farmed_at_same_boundary(self):
        flow = ExerciseSessionWorkflowV2(initial_zones=STAGING, native_ids=IDS)
        start(flow, "DeadliftSet")
        finish(flow, "DeadliftSet")
        recover(flow, "Rest")
        with self.assertRaises(ExerciseSessionError):
            recover(flow, "Rest")
        self.assertEqual(flow.private_audit()["recovery_counts"]["Rest"], 1)

    def test_drink_needs_actual_grasp_tip_and_release_not_elapsed_time(self):
        flow = ExerciseSessionWorkflowV2(initial_zones=STAGING, native_ids=IDS)
        start(flow, "DeadliftSet")
        finish(flow, "DeadliftSet")
        flow.begin_recovery("DrinkWater", evidence("water_bottle", recovery="DrinkWater",
            supported=True, reachable=True, work_pose_verified=True))
        flow.advance_clock(flow.seconds+4.)
        with self.assertRaises(ExerciseSessionError):
            flow.commit_recovery(evidence("water_bottle", recovery="DrinkWater",
                native_interval_observed=True, motion_path_verified=True,
                feet_verified=True, hand_empty=True, released=True, supported=True,
                visible_tip_verified=True))
        self.assertEqual(flow.private_audit()["recovery_counts"]["DrinkWater"], 0)


if __name__ == "__main__":
    unittest.main()
