"""Pure semantic regression tests using synthetic adapter attestations only."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("family_workflow_reference", ROOT / "src/household_state_bench/family_workflow.py")
WF = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WF)


def grasp(flow, obj, actor):
    flow.ack_grasp(obj, actor, {"object_id": obj, "actor": actor, "grasp_verified": True,
                              "committed_member_ids": list(WF.BAG_MEMBERS.get(obj, ())), "contents_retained": True})


def supply(flow, item):
    flow.supply_claim(item)
    grasp(flow, item, "robot")
    flow.ack_release(item, "robot", "pack_station", {"object_id": item, "actor": "robot", "zone": "pack_station",
                                                     "released": True, "supported": True})


def select(flow, bag):
    flow.start_select(bag, {"bag_id": bag, "work_pose_valid": True, "selection_started_observed": True})
    grasp(flow, bag, "human")
    flow.select_bag(bag, {"object_id": bag, "actor": "human", "zone": "pack_station", "released": True,
                          "supported": True, "work_pose_valid": True})


def start_pack(flow, item, bag):
    flow.start_pack(item, {"item_id": item, "bag_id": bag, "item_released_at_station": True,
                           "bag_released_at_station": True, "work_pose_valid": True, "packing_started_observed": True})
    grasp(flow, item, "human")


def pack_evidence(item, bag):
    return {"item_id": item, "bag_id": bag, "packing_motion_verified": True,
            "human_release_verified": True, "bag_released_at_station": True, "work_pose_valid": True}


def pack(flow, item, bag):
    start_pack(flow, item, bag)
    flow.tick(flow.pack_seconds)
    flow.commit_pack(item, bag, pack_evidence(item, bag))


def finish(flow, bag):
    flow.start_finish(bag, {"bag_id": bag, "work_pose_valid": True, "finish_started_observed": True})
    grasp(flow, bag, "human")
    flow.tick(flow.finish_seconds)
    flow.finish_bag(bag, {"object_id": bag, "actor": "human", "zone": "completed_area", "released": True,
                          "supported": True, "committed_member_ids": list(WF.BAG_MEMBERS[bag]), "contents_retained": True})


class FamilyWorkflowContracts(unittest.TestCase):
    def test_full_four_bag_twelve_item_reference_has_twenty_actual_human_actions(self):
        flow = WF.FamilyWorkflow()
        for bag in WF.PRIVATE_BAG_PRIORITIES["private_priority_01"]:
            select(flow, bag)
            for item in reversed(WF.BAG_MEMBERS[bag]):
                supply(flow, item)
                self.assertEqual(flow.private_next_step()["item_id"], item)
                pack(flow, item, bag)
            finish(flow, bag)
            self.assertNotIn(bag, flow.current_progress()["delivered_bags"])
            flow.deliver_claim(bag)
            grasp(flow, bag, "robot")
            flow.ack_release(bag, "robot", "entrance", {"object_id": bag, "actor": "robot", "zone": "entrance",
                             "released": True, "supported": True, "committed_member_ids": list(WF.BAG_MEMBERS[bag]),
                             "contents_retained": True})
        self.assertTrue(flow.current_progress()["complete"])
        sequence = flow.private_audit_log()["actual_human_sequence"]
        self.assertEqual(len(sequence), 20)
        self.assertEqual([sum(e["kind"] == kind for e in sequence) for kind in ("SelectBag", "PackItem", "FinishBag")], [4, 12, 4])

    def test_available_item_is_adaptive_not_a_hidden_next_item_deadlock(self):
        flow = WF.FamilyWorkflow()
        select(flow, "backpack")
        self.assertEqual(flow.private_next_step()["kind"], "Wait")
        supply(flow, "handheld_game")
        self.assertEqual(flow.private_next_step(), {"kind": "PackItem", "item_id": "handheld_game", "bag_id": "backpack"})
        supply(flow, "hat")
        self.assertNotIn("hat", flow.available_for_human())

    def test_select_and_finish_need_real_grasp_release_ack_not_hidden_bag_swap(self):
        flow = WF.FamilyWorkflow()
        with self.assertRaises(WF.WorkflowError):
            flow.select_bag("backpack", {"released": True})
        flow.start_select("backpack", {"bag_id": "backpack", "work_pose_valid": True, "selection_started_observed": True})
        with self.assertRaises(WF.WorkflowError):
            flow.select_bag("backpack", {"object_id": "backpack", "actor": "human", "zone": "pack_station",
                                        "released": True, "supported": True, "work_pose_valid": True})
        with self.assertRaises(WF.WorkflowError):
            flow.deliver_claim("backpack")

    def test_claims_grasps_and_releases_are_exclusive_and_wrong_release_rejected(self):
        flow = WF.FamilyWorkflow()
        flow.supply_claim("reading_book")
        with self.assertRaises(WF.WorkflowError):
            flow.supply_claim("crayons")
        with self.assertRaises(WF.WorkflowError):
            flow.ack_grasp("reading_book", "human", {"object_id": "reading_book", "actor": "human", "grasp_verified": True})
        grasp(flow, "reading_book", "robot")
        with self.assertRaises(WF.WorkflowError):
            flow.ack_release("reading_book", "robot", "entrance", {})
        with self.assertRaises(WF.WorkflowError):
            flow.start_pack("reading_book", {})

    def test_work_timer_alone_wrong_bag_and_missing_release_cannot_commit(self):
        flow = WF.FamilyWorkflow(pack_seconds=6.0)
        select(flow, "backpack")
        supply(flow, "reading_book")
        start_pack(flow, "reading_book", "backpack")
        flow.tick(4.0)
        with self.assertRaises(WF.WorkflowError):
            flow.commit_pack("reading_book", "backpack", pack_evidence("reading_book", "backpack"))
        flow.tick(2.0)
        with self.assertRaises(WF.WorkflowError):
            flow.commit_pack("reading_book", "suitcase", pack_evidence("reading_book", "suitcase"))
        bad = pack_evidence("reading_book", "backpack")
        bad["human_release_verified"] = False
        with self.assertRaises(WF.WorkflowError):
            flow.commit_pack("reading_book", "backpack", bad)
        self.assertEqual(flow.current_progress()["committed_counts"]["backpack"], 0)
        flow.commit_pack("reading_book", "backpack", pack_evidence("reading_book", "backpack"))
        with self.assertRaises(WF.WorkflowError):
            flow.deliver_claim("backpack")
        with self.assertRaises(WF.WorkflowError):
            flow.start_finish("backpack", {})

    def test_return_item_is_actual_transport_not_membership_or_human_action(self):
        flow = WF.FamilyWorkflow()
        supply(flow, "hat")
        flow.return_item_claim("hat")
        grasp(flow, "hat", "robot")
        flow.ack_release("hat", "robot", "source", {"object_id": "hat", "actor": "robot", "zone": "source",
                                                   "released": True, "supported": True})
        self.assertEqual(flow.public_facts(["hat"])["visible_objects"][0]["zone"], "source")
        self.assertEqual(flow.private_audit_log()["actual_human_sequence"], [])

    def test_future_policy_never_public_and_query_never_fabricates_execution(self):
        outputs = []
        for policy in WF.PRIVATE_BAG_PRIORITIES:
            flow = WF.FamilyWorkflow(private_policy=policy)
            flow.private_next_step()
            self.assertEqual(flow.private_audit_log()["actual_human_sequence"], [])
            outputs.append(flow.public_facts(WF.BAG_MEMBERS))
        self.assertTrue(all(view == outputs[0] for view in outputs))
        text = json.dumps(outputs)
        for marker in ("private_priority", "next_step", "priority", "committed_counts", "finished_bags"):
            self.assertNotIn(marker, text)
        flow = WF.FamilyWorkflow()
        select(flow, "backpack")
        supply(flow, "reading_book")
        pack(flow, "reading_book", "backpack")
        self.assertNotIn("reading_book", json.dumps(flow.public_facts(["reading_book"])))

    def test_wait_is_only_logged_on_actual_ack_and_current_blockage(self):
        flow = WF.FamilyWorkflow()
        with self.assertRaises(WF.WorkflowError):
            flow.observe_wait(1, "no_appropriate_released_item", {"wait_observed": True, "native_ticks": 60})
        select(flow, "backpack")
        with self.assertRaises(WF.WorkflowError):
            flow.observe_wait(1, "no_appropriate_released_item", {"wait_observed": True})
        flow.observe_wait(1, "no_appropriate_released_item", {"wait_observed": True, "native_ticks": 60})
        self.assertEqual(flow.private_audit_log()["actual_human_sequence"][-1]["kind"], "Wait")
        supply(flow, "crayons")
        with self.assertRaises(WF.WorkflowError):
            flow.observe_wait(1, "no_appropriate_released_item", {"wait_observed": True, "native_ticks": 60})

    def test_invalid_timing_and_incomplete_finish_contents_rejected(self):
        for seconds in (0, -1, float("nan"), float("inf"), True):
            with self.assertRaises(WF.WorkflowError):
                WF.FamilyWorkflow(pack_seconds=seconds)
        flow = WF.FamilyWorkflow()
        select(flow, "backpack")
        for item in WF.BAG_MEMBERS["backpack"]:
            supply(flow, item)
            pack(flow, item, "backpack")
        flow.start_finish("backpack", {"bag_id": "backpack", "work_pose_valid": True, "finish_started_observed": True})
        grasp(flow, "backpack", "human")
        flow.tick(flow.finish_seconds)
        with self.assertRaises(WF.WorkflowError):
            flow.finish_bag("backpack", {"object_id": "backpack", "actor": "human", "zone": "completed_area",
                  "released": True, "supported": True, "committed_member_ids": ["reading_book"], "contents_retained": True})
        self.assertFalse(flow.current_progress()["complete"])


if __name__ == "__main__":
    unittest.main()
