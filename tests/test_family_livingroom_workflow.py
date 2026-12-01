"""Synthetic native-adapter attestations test semantics, not Habitat success."""
from copy import deepcopy
import json
import unittest

from household_state_bench.family_livingroom_workflow import (
    BAG_MEMBERS, BAG_SLOT, ITEM_SLOTS, PRIVATE_BAG_PRIORITIES,
    LivingRoomFamilyWorkflow, WorkflowError,
)


class Harness:
    def __init__(self, policy="private_priority_01"):
        self.flow = LivingRoomFamilyWorkflow(policy)
        self.ids = {name: index for index, name in enumerate(
            (*BAG_MEMBERS, *(item for members in BAG_MEMBERS.values() for item in members)))}
        self.flow.bind_native_ids(self.ids)
        self.now = 0.0

    def ev(self, obj, actor, **extra):
        return {"object_id": obj, "actor": actor, "native_id": self.ids[obj],
                "same_id_verified": True, "measurement_source": "native_adapter",
                "measured_native_time_seconds": self.now, **extra}

    def contents(self, bag):
        return {"committed_member_ids": list(BAG_MEMBERS[bag]), "contents_retained": True}

    def transport(self, obj, kind, actor="robot"):
        claim = self.flow.claim_transport(obj, kind, actor)
        contents = self.contents(obj) if kind == "DeliverBag" else {}
        self.flow.ack_grasp(obj, actor, self.ev(obj, actor, grasp_verified=True, **contents))
        self.now += 1.0
        self.flow.ack_release(obj, actor, claim["destination"], self.ev(
            obj, actor, zone=claim["destination"], released=True, hand_empty=True,
            support_verified=True, support_id=900 if claim["destination"] != "entrance" else 901,
            **contents))
        return claim

    def work_ev(self, obj, bag, **extra):
        return self.ev(obj, "human", bag_id=bag, bag_native_id=self.ids[bag],
                       bag_released_at_table=True, seated_pose_verified=True,
                       static_hold_verified=True, work_pose_valid=True, **extra)

    def begin_pack(self, item, bag):
        self.flow.claim_pack(item, bag, self.work_ev(
            item, bag, item_released_at_table=True, support_verified=True,
            support_id=900, bag_support_id=900))
        self.flow.ack_grasp(item, "human", self.ev(item, "human", grasp_verified=True))
        self.flow.start_pack(item, self.work_ev(item, bag, grasp_verified=True,
            hand_in_bag_verified=True, packing_started_observed=True))

    def advance(self, obj, bag, duration):
        self.now += duration
        self.flow.advance_native_time(self.now, self.work_ev(obj, bag,
            hold_interval_verified=True, grasp_verified=True, hand_in_bag_verified=True))

    def commit_pack(self, item, bag):
        receipt = self.flow.commit_pack(item, bag, self.work_ev(
            item, bag, item_id=item, packing_motion_verified=True,
            human_release_verified=True, hand_empty=True))
        self.flow.ack_hidden(item, receipt, self.ev(item, "human", hidden_after_commit=True))
        return receipt

    def pack(self, item, bag):
        self.begin_pack(item, bag)
        self.advance(item, bag, 30.0)
        return self.commit_pack(item, bag)

    def finish(self, bag):
        self.flow.start_finish(bag, self.work_ev(bag, bag, finish_started_observed=True))
        self.advance(bag, bag, 2.0)
        self.flow.finish_bag(bag, self.work_ev(bag, bag, zone=BAG_SLOT,
            mark_ready_motion_verified=True, hand_empty=True, support_verified=True,
            support_id=900, **self.contents(bag)))


class LivingRoomWorkflowContracts(unittest.TestCase):
    def test_all_sixteen_objects_complete_with_both_actors_and_no_completed_area(self):
        h = Harness()
        self.assertEqual(len(h.ids), 16)
        for index, bag in enumerate(PRIVATE_BAG_PRIORITIES["private_priority_01"]):
            h.transport(bag, "SupplyBag", "human" if index % 2 else "robot")
            for item_index, item in enumerate(reversed(BAG_MEMBERS[bag])):
                h.transport(item, "SupplyItem", "human" if item_index % 2 else "robot")
                h.pack(item, bag)
            h.finish(bag)
            self.assertEqual(h.flow.object_state(bag)["zone"], BAG_SLOT)
            self.assertEqual(h.flow.current_progress()["slots"][BAG_SLOT], bag)
            h.transport(bag, "DeliverBag", "robot" if index % 2 else "human")
        self.assertTrue(h.flow.current_progress()["complete"])
        events = h.flow.private_audit_log()["events"]
        self.assertEqual(sum(e["event"] == "semantic_pack_committed" for e in events), 12)
        self.assertEqual(sum(e["event"] == "bag_mark_ready_committed" for e in events), 4)
        self.assertNotIn("completed_area", json.dumps(events))

    def test_atomic_slot_reservations_and_actor_busy_prevent_double_supply(self):
        h = Harness()
        self.assertEqual(h.flow.supply_bag_claim("backpack", "human")["destination"], BAG_SLOT)
        with self.assertRaises(WorkflowError):
            h.flow.supply_bag_claim("suitcase", "robot")
        with self.assertRaises(WorkflowError):
            h.flow.supply_claim("reading_book", "human")
        self.assertEqual(h.flow.supply_claim("reading_book", "robot")["destination"], ITEM_SLOTS[0])
        with self.assertRaises(WorkflowError):
            h.flow.ack_grasp("reading_book", "human", h.ev("reading_book", "human", grasp_verified=True))
        # A claim reserves the slot even before native grasp or release.
        self.assertEqual(h.flow.current_progress()["slots"][ITEM_SLOTS[0]], "reading_book")
        self.assertEqual(h.flow.transport_choices("robot"), [])

    def test_wrong_native_identity_and_release_leave_claim_and_slots_unchanged(self):
        h = Harness()
        h.flow.supply_bag_claim("backpack")
        before = h.flow.private_audit_log()
        # bool False compares equal to integer zero; it still must not be a native ID.
        wrong = h.ev("backpack", "robot", grasp_verified=True)
        wrong["native_id"] = False
        with self.assertRaises(WorkflowError):
            h.flow.ack_grasp("backpack", "robot", wrong)
        self.assertEqual(h.flow.private_audit_log(), before)
        h.flow.ack_grasp("backpack", "robot", h.ev("backpack", "robot", grasp_verified=True))
        with self.assertRaises(WorkflowError):
            h.flow.ack_release("backpack", "robot", "completed_area", {})
        self.assertEqual(h.flow.object_state("backpack")["held_by"], "robot")

    def test_pack_lease_starts_before_grasp_but_thirty_seconds_only_after_seated_hold(self):
        h = Harness()
        h.transport("backpack", "SupplyBag")
        h.transport("reading_book", "SupplyItem")
        h.flow.claim_pack("reading_book", "backpack", h.work_ev("reading_book", "backpack",
            item_released_at_table=True, support_verified=True, support_id=900, bag_support_id=900))
        with self.assertRaises(WorkflowError):
            h.flow.claim_transport("backpack", "DeliverBag", "robot")
        h.now += 40.0
        with self.assertRaises(WorkflowError):
            h.flow.advance_native_time(h.now, h.work_ev("reading_book", "backpack", hold_interval_verified=True))
        h.flow.ack_grasp("reading_book", "human", h.ev("reading_book", "human", grasp_verified=True))
        h.flow.start_pack("reading_book", h.work_ev("reading_book", "backpack",
            grasp_verified=True, hand_in_bag_verified=True, packing_started_observed=True))
        h.advance("reading_book", "backpack", 29.0)
        with self.assertRaises(WorkflowError):
            h.commit_pack("reading_book", "backpack")
        h.advance("reading_book", "backpack", 1.0)
        receipt = h.commit_pack("reading_book", "backpack")
        self.assertTrue(receipt["permit_hide"])
        self.assertEqual(h.flow.current_progress()["slots"][ITEM_SLOTS[0]], None)

    def test_timer_missing_static_pose_or_release_cannot_pack_or_hide(self):
        h = Harness()
        h.transport("backpack", "SupplyBag")
        h.transport("reading_book", "SupplyItem")
        h.begin_pack("reading_book", "backpack")
        h.now += 30
        bad = h.work_ev("reading_book", "backpack", hold_interval_verified=True,
                        grasp_verified=True, hand_in_bag_verified=True)
        bad["static_hold_verified"] = False
        with self.assertRaises(WorkflowError):
            h.flow.advance_native_time(h.now, bad)
        with self.assertRaises(WorkflowError):
            h.flow.ack_hidden("reading_book", {"permit_hide": True}, h.ev(
                "reading_book", "human", hidden_after_commit=True))
        h.flow.advance_native_time(h.now, {**bad, "static_hold_verified": True})
        evidence = h.work_ev("reading_book", "backpack", item_id="reading_book",
            packing_motion_verified=True, human_release_verified=False, hand_empty=True)
        with self.assertRaises(WorkflowError):
            h.flow.commit_pack("reading_book", "backpack", evidence)
        self.assertEqual(h.flow.current_progress()["committed_counts"]["backpack"], 0)

    def test_return_slot_clears_only_on_same_id_source_release_and_ready_bag_blocks_next(self):
        h = Harness()
        h.transport("backpack", "SupplyBag")
        h.transport("hat", "SupplyItem", "human")
        h.transport("hand_towel", "SupplyItem")
        with self.assertRaises(WorkflowError):
            h.flow.supply_claim("reading_book", "human")
        h.transport("hat", "ReturnItem", "human")
        self.assertEqual(set(h.flow.current_progress()["slots"]), {BAG_SLOT, *ITEM_SLOTS})
        self.assertEqual(h.flow.current_progress()["slots"][ITEM_SLOTS[1]], "hand_towel")
        h.transport("hand_towel", "ReturnItem")
        for item in BAG_MEMBERS["backpack"]:
            h.transport(item, "SupplyItem")
            h.pack(item, "backpack")
        h.finish("backpack")
        with self.assertRaises(WorkflowError):
            h.flow.supply_bag_claim("suitcase", "human")
        h.transport("backpack", "DeliverBag", "human")
        self.assertEqual(h.flow.supply_bag_claim("suitcase")["destination"], BAG_SLOT)

    def test_three_private_variants_are_adaptive_pure_and_public_does_not_expose_them(self):
        first_choices = []
        for policy in PRIVATE_BAG_PRIORITIES:
            h = Harness(policy)
            before = deepcopy(h.flow.__dict__)
            choice = h.flow.private_next_step()
            self.assertEqual(h.flow.__dict__, before)
            self.assertIn(choice, h.flow.enabled_human_choices())
            self.assertEqual(choice["kind"], "SupplyBag")
            first_choices.append(choice["object_id"])
            h.transport(choice["object_id"], "SupplyBag")
            # Any appropriate arrived item can be packed; no fixed next-item sequence.
            item = BAG_MEMBERS[choice["object_id"]][-1]
            h.transport(item, "SupplyItem")
            self.assertIn({"kind": "PackItem", "item_id": item, "bag_id": choice["object_id"]},
                          h.flow.enabled_human_choices())
            public = json.dumps(h.flow.public_facts(h.ids, True))
            self.assertNotIn(policy, public)
            for secret in ("priority", "finished_bags", "committed_counts", "next_step", "permit_hide"):
                self.assertNotIn(secret, public)
        self.assertEqual(len(set(first_choices)), 3)

    def test_finish_requires_two_measured_seconds_at_table_not_bag_transport(self):
        h = Harness()
        h.transport("backpack", "SupplyBag")
        for item in BAG_MEMBERS["backpack"]:
            h.transport(item, "SupplyItem")
            h.pack(item, "backpack")
        h.flow.start_finish("backpack", h.work_ev("backpack", "backpack", finish_started_observed=True))
        with self.assertRaises(WorkflowError):
            h.flow.ack_grasp("backpack", "human", h.ev("backpack", "human", grasp_verified=True))
        h.advance("backpack", "backpack", 1.9)
        with self.assertRaises(WorkflowError):
            h.flow.finish_bag("backpack", {})
        h.advance("backpack", "backpack", .1)
        h.flow.finish_bag("backpack", h.work_ev("backpack", "backpack", zone=BAG_SLOT,
            mark_ready_motion_verified=True, hand_empty=True, support_verified=True,
            support_id=900, **h.contents("backpack")))
        self.assertEqual(h.flow.object_state("backpack")["zone"], BAG_SLOT)

    def test_each_private_policy_can_finish_with_actual_human_transport_fallback(self):
        for policy in PRIVATE_BAG_PRIORITIES:
            h = Harness(policy)
            for _ in range(80):
                if h.flow.current_progress()["complete"]:
                    break
                before = deepcopy(h.flow.__dict__)
                choice = h.flow.private_next_step()
                self.assertEqual(h.flow.__dict__, before)
                self.assertIn(choice, h.flow.enabled_human_choices())
                if choice["kind"] == "PackItem":
                    h.pack(choice["item_id"], choice["bag_id"])
                elif choice["kind"] == "FinishBag":
                    h.finish(choice["bag_id"])
                else:
                    h.transport(choice["object_id"], choice["kind"], "human")
            self.assertTrue(h.flow.current_progress()["complete"], policy)

    def test_missing_none_receipt_cannot_authorize_precommit_hide(self):
        h = Harness()
        before = deepcopy(h.flow.__dict__)
        with self.assertRaises(WorkflowError):
            h.flow.ack_hidden("reading_book", None, h.ev(
                "reading_book", "human", hidden_after_commit=True))
        self.assertEqual(h.flow.__dict__, before)


if __name__ == "__main__":
    unittest.main()
