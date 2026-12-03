"""Synthetic native-adapter attestations test semantics, not Habitat success."""
from copy import deepcopy
import json
import unittest

from household_state_bench.family_livingroom_workflow import (
    BAG_MEMBERS, BAG_SLOT, WAITING_BAG_SLOT, ITEM_SLOTS, PRIVATE_BAG_PRIORITIES,
    LivingRoomFamilyWorkflow, WorkflowError,
)
from household_state_bench.family_livingroom_config import (
    PACK_SECONDS, PACK_VISIBLE_HOLD_SECONDS, PACK_LOWER_SECONDS, FINISH_SECONDS,
    PROFILE, TRANSPORT_PUTDOWN_SECONDS, pack_visual_phase, timing_config,
    FACE_SECONDS, HUMAN_PUTDOWN_RETRACT_SECONDS,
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
        if claim["origin_slot"] is not None:self.clear_origin(obj,actor,claim["origin_slot"])
        human_table=actor=="human" and claim['destination'] in (BAG_SLOT,WAITING_BAG_SLOT,*ITEM_SLOTS)
        start=self.now+(FACE_SECONDS if human_table else 0.)
        end=start+TRANSPORT_PUTDOWN_SECONDS
        self.now=end+(HUMAN_PUTDOWN_RETRACT_SECONDS if human_table else 0.)
        self.flow.ack_release(obj, actor, claim["destination"], self.ev(
            obj, actor, zone=claim["destination"], released=True, hand_empty=True,
            support_verified=True, support_id=900 if claim["destination"] != "entrance" else 901,
            destination_nonoverlap_verified=True,human_table_facing_verified=True,empty_retract_verified=True,
            measured_face_seconds=FACE_SECONDS,measured_retract_seconds=HUMAN_PUTDOWN_RETRACT_SECONDS,
            putdown_motion_verified=True, putdown_started_native_time_seconds=start,putdown_finished_native_time_seconds=end,
            measured_putdown_seconds=TRANSPORT_PUTDOWN_SECONDS,
            **contents))
        return claim

    def clear_origin(self,obj,actor,slot):
        self.flow.ack_slot_cleared(obj,actor,slot,self.ev(obj,actor,origin_slot=slot,
            grasp_verified=True,origin_slot_clear_verified=True,
            object_aabb_world_min=[2.,0.,2.],object_aabb_world_max=[3.,1.,3.],
            slot_region_world_min=[-1.,0.,-1.],slot_region_world_max=[1.,0.,1.]))

    def work_ev(self, obj, bag, **extra):
        return self.ev(obj, "human", bag_id=bag, bag_native_id=self.ids[bag],
                       bag_released_at_table=True, seated_pose_verified=True,
                       static_hold_verified=True, work_pose_valid=True,
                       work_interval_verified=True, gaze_at_bag_verified=True,
                       support_hand_at_bag_verified=True, item_air_pose_verified=True, **extra)

    def begin_pack(self, item, bag):
        self.flow.claim_pack(item, bag, self.work_ev(
            item, bag, item_released_at_table=True, support_verified=True,
            support_id=900, bag_support_id=900))
        self.flow.ack_grasp(item, "human", self.ev(item, "human", grasp_verified=True))
        self.clear_origin(item,"human",self.flow.object_state(item)['claim']['origin_slot'])
        self.flow.start_pack(item, self.work_ev(item, bag, grasp_verified=True,
            hand_in_bag_verified=True, packing_started_observed=True))

    def advance(self, obj, bag, duration):
        work = self.flow._activity
        if work["kind"] == "PackItem":
            remaining = PACK_VISIBLE_HOLD_SECONDS - work["visible_hold_elapsed"]
            if remaining > 1e-9 and duration > remaining + 1e-9:
                self.advance(obj, bag, remaining)
                return self.advance(obj, bag, duration - remaining)
        self.now += duration
        evidence = self.work_ev(obj, bag, hold_interval_verified=True,
                               grasp_verified=True, hand_in_bag_verified=True)
        if work["kind"] == "PackItem":
            phase = pack_visual_phase(work["visible_hold_elapsed"])
            evidence.update(visual_phase=phase, static_hold_verified=phase == "VISIBLE_HOLD",
                            controlled_lowering_verified=phase == "LOWERING",
                            body_and_support_static_verified=True)
        self.flow.advance_native_time(self.now, evidence)

    def commit_pack(self, item, bag):
        receipt = self.flow.commit_pack(item, bag, self.work_ev(
            item, bag, item_id=item, packing_motion_verified=True,
            human_release_verified=True, hand_empty=True, lowering_completed_verified=True))
        self.flow.ack_hidden(item, receipt, self.ev(item, "human", hidden_after_commit=True))
        return receipt

    def pack(self, item, bag):
        self.begin_pack(item, bag)
        self.advance(item, bag, PACK_SECONDS)
        return self.commit_pack(item, bag)

    def finish(self, bag):
        self.flow.start_finish(bag, self.work_ev(bag, bag, finish_started_observed=True))
        self.advance(bag, bag, FINISH_SECONDS)
        self.flow.finish_bag(bag, self.work_ev(bag, bag, zone=BAG_SLOT,
            mark_ready_motion_verified=True, hand_empty=True, support_verified=True,
            support_id=900, **self.contents(bag)))


class LivingRoomWorkflowContracts(unittest.TestCase):
    def test_inflight_current_item_is_not_treated_as_completed_for_human_prefetch(self):
        h=Harness('private_priority_05')
        h.transport('backpack','SupplyBag');h.transport('suitcase','SupplyBag')
        for item in ('crayons','handheld_game'):
            h.transport(item,'SupplyItem');h.pack(item,'backpack')
        h.flow.claim_transport('reading_book','SupplyItem','robot')
        self.assertEqual(h.flow._missing_source_items('backpack'),[])
        self.assertEqual(h.flow._unpacked_current_items('backpack'),['reading_book'])
        self.assertEqual(h.flow._incoming_current_items('backpack'),['reading_book'])
        self.assertTrue(any(c['kind']=='SupplyItem' and c['object_id']=='boxed_cleanser'
                            for c in h.flow.enabled_human_choices()))
        before=deepcopy(h.flow.__dict__)
        self.assertEqual(h.flow.private_next_step(),
                         {'kind':'Wait','reason':'current_item_transport_in_progress'})
        self.assertEqual(h.flow.__dict__,before)

    def test_matching_input_waits_for_current_promotion_instead_of_future_bag_trip(self):
        h=self._waiting_with_empty_work('private_priority_05','suitcase')
        h.transport('hand_towel','SupplyItem')
        claim=h.flow.claim_transport('suitcase','SupplyBag','robot')
        h.flow.ack_grasp('suitcase','robot',h.ev('suitcase','robot',grasp_verified=True))
        h.clear_origin('suitcase','robot',claim['origin_slot'])
        self.assertTrue(any(c['kind']=='SupplyBag' and c['destination']==WAITING_BAG_SLOT
                            for c in h.flow.enabled_human_choices()))
        before=deepcopy(h.flow.__dict__)
        self.assertEqual(h.flow.private_next_step(),
                         {'kind':'Wait','reason':'current_bag_transport_in_progress'})
        self.assertEqual(h.flow.__dict__,before)

    def test_private05_waits_without_claims_while_robot_busy_and_inputs_reserved(self):
        h=self._waiting_with_empty_work('private_priority_05','suitcase')
        h.flow.claim_transport('hand_towel','SupplyItem','robot')
        h.transport('boxed_cleanser','SupplyItem','human')
        promotion={'kind':'SupplyBag','object_id':'suitcase','destination':BAG_SLOT}
        self.assertIn(promotion,h.flow.enabled_human_choices())
        before=deepcopy(h.flow.__dict__)
        self.assertEqual(h.flow.private_next_step(),
                         {'kind':'Wait','reason':'no_current_enabled_private_choice'})
        self.assertEqual(h.flow.__dict__,before)
        self.assertFalse(h.flow._busy('human'))
        self.assertEqual(h.flow.object_state('suitcase')['zone'],WAITING_BAG_SLOT)
        self.assertIsNone(h.flow.object_state('suitcase')['claim'])

    def test_private05_supplies_missing_current_item_before_fetching_future_bag(self):
        h=Harness('private_priority_05');h.transport('suitcase','SupplyBag')
        h.transport('hand_towel','SupplyItem');h.pack('hand_towel','suitcase')
        h.flow.claim_transport('hat','SupplyItem','robot')
        future=[c for c in h.flow.enabled_human_choices()
                if c['kind']=='SupplyBag' and c['destination']==WAITING_BAG_SLOT]
        self.assertTrue(future)  # The capability is not removed or masked.
        self.assertEqual(h.flow._incoming_current_items('suitcase'),['hat'])
        self.assertEqual(h.flow._missing_source_items('suitcase'),['sneaker'])
        before=deepcopy(h.flow.__dict__)
        self.assertEqual(h.flow.private_next_step(),
                         {'kind':'SupplyItem','object_id':'sneaker','destination':'input_slot_1'})
        self.assertEqual(h.flow.__dict__,before)

    def test_robot_clears_wrong_full_input_before_person_claims_matching_input(self):
        h=Harness();h.transport('backpack','SupplyBag')
        h.transport('suitcase','SupplyBag')
        h.transport('reading_book','SupplyItem');h.transport('hat','SupplyItem')
        self.assertEqual(h.flow._released_current_inputs('backpack'),['reading_book'])
        self.assertEqual(set(h.flow._missing_source_items('backpack')),{'crayons','handheld_game'})
        before=deepcopy(h.flow.__dict__)
        self.assertEqual(h.flow.choose_robot_reference(),
                         {'kind':'ReturnItem','object_id':'hat','destination':'source_hat'})
        self.assertEqual(h.flow.__dict__,before)
        self.assertTrue(all(h.flow.current_progress()['slots'][s] is not None for s in ITEM_SLOTS))

    def test_robot_prepares_waiting_bag_during_human_finished_bag_delivery(self):
        h=Harness();h.transport('backpack','SupplyBag');h.transport('suitcase','SupplyBag')
        for item in BAG_MEMBERS['backpack']:
            h.transport(item,'SupplyItem');h.pack(item,'backpack')
        h.finish('backpack');h.flow.claim_transport('backpack','DeliverBag','human')
        before=deepcopy(h.flow.__dict__)
        chosen=h.flow.choose_robot_reference()
        self.assertEqual(chosen['kind'],'SupplyItem')
        self.assertIn(chosen['object_id'],BAG_MEMBERS['suitcase'])
        self.assertIn(chosen,h.flow.transport_choices('robot'))
        self.assertEqual(h.flow.__dict__,before)

    def test_human_future_item_prefetch_targets_actual_waiting_bag_only(self):
        h=Harness('private_priority_02')
        h.transport('backpack','SupplyBag');h.transport('suitcase','SupplyBag')
        for item in ('crayons','handheld_game'):
            h.transport(item,'SupplyItem');h.pack(item,'backpack')
        h.transport('reading_book','SupplyItem')
        enabled=h.flow.enabled_human_choices()
        self.assertTrue(any(c['kind']=='SupplyItem' and c['object_id']=='boxed_cleanser' for c in enabled))
        before=deepcopy(h.flow.__dict__);chosen=h.flow.private_next_step()
        self.assertEqual(chosen['kind'],'SupplyItem')
        self.assertIn(chosen['object_id'],BAG_MEMBERS['suitcase'])
        self.assertEqual(h.flow.__dict__,before)

    def test_r19_private05_respects_released_or_reserved_queue_without_masking_capabilities(self):
        for source_bag in BAG_MEMBERS:
            other=[bag for bag in BAG_MEMBERS if bag!=source_bag]
            active,waiting=other[:2]
            for released in (False,True):
                h=Harness('private_priority_05');h.transport(active,'SupplyBag')
                if released:h.transport(waiting,'SupplyBag')
                else:h.flow.claim_transport(waiting,'SupplyBag','robot')
                for item in BAG_MEMBERS[active]:h.transport(item,'SupplyItem','human');h.pack(item,active)
                h.finish(active);h.transport(active,'DeliverBag','human')
                choice={'kind':'SupplyBag','object_id':source_bag,'destination':BAG_SLOT}
                self.assertIn(choice,h.flow.enabled_human_choices())
                before=deepcopy(h.flow.__dict__);selected=h.flow.private_next_step();self.assertEqual(h.flow.__dict__,before)
                self.assertNotEqual(selected['kind'],'Wait')
                self.assertFalse(selected['kind']=='SupplyBag' and selected['destination']==BAG_SLOT)
                claim=h.flow.claim_transport(source_bag,'SupplyBag','human')
                self.assertEqual(claim['destination'],BAG_SLOT)  # Legal capability remains.
        h=Harness('private_priority_05')
        self.assertEqual(h.flow.private_next_step()['destination'],BAG_SLOT)  # No queue.
        h.transport('backpack','SupplyBag')
        selected=h.flow.private_next_step()
        self.assertEqual((selected['kind'],selected['destination']),('SupplyItem','input_slot_0'))
        self.assertIn(selected['object_id'],BAG_MEMBERS['backpack'])
        waiting_choice=next(c for c in h.flow.enabled_human_choices()
                            if c['kind']=='SupplyBag' and c['destination']==WAITING_BAG_SLOT)
        h.transport(waiting_choice['object_id'],'SupplyBag','human')  # Still a legal capability.
        initial=Harness('private_priority_05');initial.flow.claim_transport('backpack','SupplyBag','robot')
        initial_choice=initial.flow.private_next_step()
        self.assertEqual((initial_choice['kind'],initial_choice['destination']),('SupplyBag',WAITING_BAG_SLOT))
        old=self._waiting_with_empty_work('private_priority_04','suitcase')
        self.assertEqual(old.flow.private_next_step(),{'kind':'SupplyBag','object_id':'toiletry_bag','destination':BAG_SLOT})

    def test_r19_private05_cooperative_pure_four_bag_completion_preserves_public_boundary(self):
        h=Harness('private_priority_05');robot_promotions=0;human_promotions=0
        for _ in range(160):
            if h.flow.current_progress()['complete']:break
            robot=h.flow.choose_robot_reference()
            if robot:
                claim=h.transport(robot['object_id'],robot['kind'],'robot')
                robot_promotions+=int(claim['purpose']=='SupplyBag' and claim['origin_slot']==WAITING_BAG_SLOT)
            if h.flow.current_progress()['complete']:break
            human=h.flow.private_next_step()
            if human['kind']=='PackItem':h.pack(human['item_id'],human['bag_id'])
            elif human['kind']=='FinishBag':h.finish(human['bag_id'])
            elif human['kind']=='Wait':self.assertIsNotNone(robot,'Unexpected pure cooperative deadlock')
            else:
                claim=h.transport(human['object_id'],human['kind'],'human')
                human_promotions+=int(claim['purpose']=='SupplyBag' and claim['origin_slot']==WAITING_BAG_SLOT)
        self.assertTrue(h.flow.current_progress()['complete'])
        self.assertGreater(robot_promotions,0);self.assertEqual(human_promotions,0)
        public=json.dumps(h.flow.public_facts(h.ids,True))
        self.assertNotIn('private_priority_05',public);self.assertNotIn('WAITING_QUEUE',public)

    def _waiting_with_empty_work(self, policy, waiting_bag):
        h=Harness(policy)
        active=next(bag for bag in BAG_MEMBERS if bag!=waiting_bag)
        h.transport(active,"SupplyBag");h.transport(waiting_bag,"SupplyBag")
        for item in BAG_MEMBERS[active]:h.transport(item,"SupplyItem");h.pack(item,active)
        h.finish(active);h.transport(active,"DeliverBag")
        return h

    def test_r18_uniform_private_waiting_deferral_preserves_all_human_capabilities(self):
        from household_state_bench import family_workflow as legacy
        from household_state_bench.family_livingroom_workflow import LIVINGROOM_PRIVATE_BAG_PRIORITIES
        original=deepcopy(legacy.PRIVATE_BAG_PRIORITIES)
        self.assertEqual(set(legacy.PRIVATE_BAG_PRIORITIES),{"private_priority_01","private_priority_02","private_priority_03"})
        self.assertEqual(LIVINGROOM_PRIVATE_BAG_PRIORITIES['private_priority_04'],original['private_priority_01'])
        for bag in BAG_MEMBERS:
            h=self._waiting_with_empty_work('private_priority_04',bag)
            promotion={"kind":"SupplyBag","object_id":bag,"destination":BAG_SLOT}
            enabled=h.flow.enabled_human_choices()
            self.assertIn(promotion,enabled)
            before=deepcopy(h.flow.__dict__)
            selected=h.flow.private_next_step()
            self.assertEqual(h.flow.__dict__,before)
            self.assertNotEqual(selected,promotion)
            self.assertIn(selected,enabled)  # Use another real current help before WAIT.
            self.assertEqual(h.flow.choose_robot_reference(),promotion)
            public=json.dumps(h.flow.public_facts(h.ids,True))
            self.assertNotIn('private_priority_04',public)
            self.assertNotIn('DEFER_TO_ROBOT',public)
            claim=h.transport(bag,"SupplyBag","human")  # Still legal when explicitly chosen.
            self.assertEqual(claim['origin_slot'],WAITING_BAG_SLOT)
            self.assertEqual(h.flow.object_state(bag)['zone'],BAG_SLOT)
        old=self._waiting_with_empty_work('private_priority_01','backpack')
        self.assertEqual(old.flow.private_next_step(),{"kind":"SupplyBag","object_id":"backpack","destination":BAG_SLOT})
        self.assertEqual(legacy.PRIVATE_BAG_PRIORITIES,original)

    def test_r18_cooperative_private04_completes_pure_contract_without_human_promotion(self):
        h=Harness('private_priority_04');robot_promotions=0;human_promotions=0
        for _ in range(160):
            if h.flow.current_progress()['complete']:break
            robot=h.flow.choose_robot_reference()
            if robot:
                claim=h.transport(robot['object_id'],robot['kind'],'robot')
                robot_promotions+=int(claim['purpose']=='SupplyBag' and claim['origin_slot']==WAITING_BAG_SLOT)
            if h.flow.current_progress()['complete']:break
            before=deepcopy(h.flow.__dict__);human=h.flow.private_next_step();self.assertEqual(h.flow.__dict__,before)
            if human['kind']=='PackItem':h.pack(human['item_id'],human['bag_id'])
            elif human['kind']=='FinishBag':h.finish(human['bag_id'])
            elif human['kind']=='Wait':self.assertIsNotNone(robot,'Unexpected pure cooperative deadlock')
            else:
                claim=h.transport(human['object_id'],human['kind'],'human')
                human_promotions+=int(claim['purpose']=='SupplyBag' and claim['origin_slot']==WAITING_BAG_SLOT)
        self.assertTrue(h.flow.current_progress()['complete'])
        self.assertGreater(robot_promotions,0);self.assertEqual(human_promotions,0)
        catalog=json.loads((__import__('pathlib').Path(__file__).resolve().parents[1]/
            'benchmark/scenarios/family_travel_livingroom_v3/private/human_policies.json').read_bytes())
        row=next(p for p in catalog['policies'] if p['policy_id']=='private_priority_04')
        self.assertEqual(row['bag_priority'],list(PRIVATE_BAG_PRIORITIES['private_priority_01']))
        self.assertEqual(row['current_choice_priority'],catalog['policies'][0]['current_choice_priority'])
        self.assertFalse(row['development_reference_condition']['model_input'])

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
        self.assertEqual(h.flow.supply_bag_claim("suitcase", "robot")["destination"], WAITING_BAG_SLOT)
        with self.assertRaises(WorkflowError):
            h.flow.supply_claim("reading_book", "human")
        with self.assertRaises(WorkflowError):
            h.flow.ack_grasp("reading_book", "human", h.ev("reading_book", "human", grasp_verified=True))
        # A claim reserves the slot even before native grasp or release.
        self.assertEqual(h.flow.current_progress()["slots"][WAITING_BAG_SLOT], "suitcase")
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

    def test_pack_lease_starts_before_grasp_but_five_seconds_only_after_seated_hold(self):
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
        h.clear_origin("reading_book","human",h.flow.object_state("reading_book")['claim']['origin_slot'])
        h.flow.start_pack("reading_book", h.work_ev("reading_book", "backpack",
            grasp_verified=True, hand_in_bag_verified=True, packing_started_observed=True))
        h.advance("reading_book", "backpack", PACK_SECONDS - .1)
        with self.assertRaises(WorkflowError):
            h.commit_pack("reading_book", "backpack")
        h.advance("reading_book", "backpack", .1)
        receipt = h.commit_pack("reading_book", "backpack")
        self.assertTrue(receipt["permit_hide"])
        self.assertEqual(h.flow.current_progress()["slots"][ITEM_SLOTS[0]], None)

    def test_timer_missing_static_pose_or_release_cannot_pack_or_hide(self):
        h = Harness()
        h.transport("backpack", "SupplyBag")
        h.transport("reading_book", "SupplyItem")
        h.begin_pack("reading_book", "backpack")
        h.now += PACK_VISIBLE_HOLD_SECONDS
        bad = h.work_ev("reading_book", "backpack", hold_interval_verified=True,
                        grasp_verified=True, hand_in_bag_verified=True, visual_phase="VISIBLE_HOLD")
        bad["static_hold_verified"] = False
        with self.assertRaises(WorkflowError):
            h.flow.advance_native_time(h.now, bad)
        with self.assertRaises(WorkflowError):
            h.flow.ack_hidden("reading_book", {"permit_hide": True}, h.ev(
                "reading_book", "human", hidden_after_commit=True))
        h.flow.advance_native_time(h.now, {**bad, "static_hold_verified": True})
        h.advance("reading_book", "backpack", PACK_LOWER_SECONDS)
        evidence = h.work_ev("reading_book", "backpack", item_id="reading_book",
            packing_motion_verified=True, human_release_verified=False, hand_empty=True,
            lowering_completed_verified=True)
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
        self.assertEqual(set(h.flow.current_progress()["slots"]), {BAG_SLOT, WAITING_BAG_SLOT, *ITEM_SLOTS})
        self.assertEqual(h.flow.current_progress()["slots"][ITEM_SLOTS[1]], "hand_towel")
        h.transport("hand_towel", "ReturnItem")
        for item in BAG_MEMBERS["backpack"]:
            h.transport(item, "SupplyItem")
            h.pack(item, "backpack")
        h.finish("backpack")
        h.transport("suitcase","SupplyBag","human")
        with self.assertRaises(WorkflowError):h.flow.supply_bag_claim("toiletry_bag","robot")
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

    def test_r7_phase_and_single_timing_profile_do_not_fake_lowering_as_static(self):
        self.assertEqual(PACK_VISIBLE_HOLD_SECONDS + PACK_LOWER_SECONDS, PACK_SECONDS)
        self.assertEqual(timing_config()["profile"], PROFILE)
        copied = timing_config(); copied["pack_seconds"] = 30
        self.assertEqual(timing_config()["pack_seconds"], 5)
        with self.assertRaises(WorkflowError): LivingRoomFamilyWorkflow(pack_seconds=30)
        h = Harness(); h.transport("backpack", "SupplyBag"); h.transport("reading_book", "SupplyItem")
        h.begin_pack("reading_book", "backpack"); before = deepcopy(h.flow.__dict__)
        h.now += PACK_SECONDS
        jumped = h.work_ev("reading_book", "backpack", grasp_verified=True,
                          visual_phase="LOWERING", controlled_lowering_verified=True,
                          body_and_support_static_verified=True)
        jumped["static_hold_verified"] = False
        with self.assertRaisesRegex(WorkflowError, "visible hold must finish"):
            h.flow.advance_native_time(h.now, jumped)
        self.assertEqual(h.flow.__dict__, before)
        h.now -= PACK_SECONDS; h.advance("reading_book", "backpack", PACK_VISIBLE_HOLD_SECONDS)
        h.now += PACK_LOWER_SECONDS
        false_static = h.work_ev("reading_book", "backpack", grasp_verified=True,
            visual_phase="LOWERING", controlled_lowering_verified=True, body_and_support_static_verified=True)
        with self.assertRaisesRegex(WorkflowError, "moving hand static"):
            h.flow.advance_native_time(h.now, false_static)

    def test_transport_lease_survives_early_released_putdown_until_measured_ack(self):
        h = Harness();claim=h.flow.supply_bag_claim("backpack", "human")
        h.flow.ack_grasp("backpack", "human", h.ev("backpack", "human", grasp_verified=True))
        h.now = .5
        early=h.ev("backpack", "human", zone=claim["destination"], released=True, hand_empty=True,
            support_verified=True, support_id=900, putdown_motion_verified=True,
            putdown_started_native_time_seconds=0.,putdown_finished_native_time_seconds=.5, measured_putdown_seconds=.5,
            destination_nonoverlap_verified=True,human_table_facing_verified=True,empty_retract_verified=True,
            measured_face_seconds=FACE_SECONDS,measured_retract_seconds=HUMAN_PUTDOWN_RETRACT_SECONDS)
        with self.assertRaisesRegex(WorkflowError,"common0.6s"):
            h.flow.ack_release("backpack", "human", claim["destination"], early)
        self.assertEqual(h.flow.current_progress()["slots"][BAG_SLOT],"backpack")
        self.assertIsNone(h.flow.current_progress()["active_bag"])
        self.assertEqual(h.flow.transport_choices("human"),[])
        h.now=FACE_SECONDS+TRANSPORT_PUTDOWN_SECONDS+HUMAN_PUTDOWN_RETRACT_SECONDS
        early.update(measured_native_time_seconds=h.now,putdown_started_native_time_seconds=FACE_SECONDS,
                     putdown_finished_native_time_seconds=FACE_SECONDS+TRANSPORT_PUTDOWN_SECONDS,
                     measured_putdown_seconds=TRANSPORT_PUTDOWN_SECONDS)
        h.flow.ack_release("backpack", "human", claim["destination"], early)
        self.assertEqual(h.flow.current_progress()["active_bag"],"backpack")

    def test_nonuniform_native_clock_crosses_nominal_phase_boundary_without_fake_static_motion(self):
        h=Harness();h.transport("backpack","SupplyBag");h.transport("reading_book","SupplyItem")
        h.begin_pack("reading_book","backpack");started=h.now;dt=.096
        while h.flow._activity["visible_hold_elapsed"] + 1e-9 < PACK_VISIBLE_HOLD_SECONDS:
            h.now+=dt
            e=h.work_ev("reading_book","backpack",visual_phase="VISIBLE_HOLD",grasp_verified=True)
            h.flow.advance_native_time(h.now,e)
        self.assertAlmostEqual(h.flow._activity["visible_hold_elapsed"],4.224)
        before=deepcopy(h.flow.__dict__)
        extra=h.work_ev("reading_book","backpack",visual_phase="VISIBLE_HOLD",grasp_verified=True)
        extra["measured_native_time_seconds"]=h.now+dt
        with self.assertRaisesRegex(WorkflowError,"next interval must lower"):
            h.flow.advance_native_time(h.now+dt,extra)
        self.assertEqual(h.flow.__dict__,before)
        while h.flow._activity["lowering_elapsed"] + 1e-9 < PACK_LOWER_SECONDS:
            h.now+=dt
            e=h.work_ev("reading_book","backpack",visual_phase="LOWERING",grasp_verified=True,
                controlled_lowering_verified=True,body_and_support_static_verified=True)
            e["static_hold_verified"]=False;h.flow.advance_native_time(h.now,e)
        self.assertAlmostEqual(h.now-started,5.088)
        h.now+=dt
        with self.assertRaisesRegex(WorkflowError,"cannot resume"):
            h.flow.advance_native_time(h.now,h.work_ev("reading_book","backpack",
                visual_phase="VISIBLE_HOLD",grasp_verified=True))
        h.now-=dt;h.commit_pack("reading_book","backpack")

    def test_staged_physical_promotion_and_late_delivery_ack_preserve_new_active(self):
        h=Harness();h.transport("backpack","SupplyBag");h.transport("suitcase","SupplyBag")
        self.assertEqual(h.flow.object_state("suitcase")['zone'],WAITING_BAG_SLOT)
        for item in BAG_MEMBERS['backpack']:h.transport(item,'SupplyItem');h.pack(item,'backpack')
        h.finish('backpack');h.flow.deliver_claim('backpack','robot')
        h.flow.ack_grasp('backpack','robot',h.ev('backpack','robot',grasp_verified=True,**h.contents('backpack')))
        with self.assertRaises(WorkflowError):h.flow.supply_bag_claim('suitcase','human')
        before=deepcopy(h.flow.__dict__)
        overlapping=h.ev('backpack','robot',origin_slot=BAG_SLOT,grasp_verified=True,origin_slot_clear_verified=True,
            object_aabb_world_min=[-.5,0.,-.5],object_aabb_world_max=[.5,1.,.5],
            slot_region_world_min=[-1.,0.,-1.],slot_region_world_max=[1.,0.,1.])
        with self.assertRaisesRegex(WorkflowError,'still overlaps'):h.flow.ack_slot_cleared('backpack','robot',BAG_SLOT,overlapping)
        self.assertEqual(h.flow.__dict__,before)
        h.clear_origin('backpack','robot',BAG_SLOT)
        self.assertIsNone(h.flow.current_progress()['active_bag'])
        promotion=h.transport('suitcase','SupplyBag','human')
        self.assertEqual(promotion['origin_slot'],WAITING_BAG_SLOT)
        self.assertEqual(h.flow.current_progress()['active_bag'],'suitcase')
        self.assertIsNone(h.flow.current_progress()['slots'][WAITING_BAG_SLOT])
        start=h.now;h.now+=TRANSPORT_PUTDOWN_SECONDS
        h.flow.ack_release('backpack','robot','entrance',h.ev('backpack','robot',zone='entrance',released=True,
            hand_empty=True,support_verified=True,support_id=901,putdown_motion_verified=True,
            putdown_started_native_time_seconds=start,putdown_finished_native_time_seconds=h.now,
            measured_putdown_seconds=TRANSPORT_PUTDOWN_SECONDS,**h.contents('backpack')))
        self.assertEqual(h.flow.current_progress()['active_bag'],'suitcase')
        self.assertEqual(h.flow.current_progress()['slots'][BAG_SLOT],'suitcase')

    def test_reference_releases_future_bag_and_item_while_current_pack_is_active_without_private_priority(self):
        h=Harness();h.transport('backpack','SupplyBag');h.transport('reading_book','SupplyItem');h.pack('reading_book','backpack')
        for item in ['crayons','handheld_game']:h.transport(item,'SupplyItem')
        h.begin_pack('crayons','backpack')
        choice=h.flow.choose_robot_reference();self.assertEqual(choice['kind'],'SupplyBag')
        h.transport(choice['object_id'],choice['kind']);self.assertEqual(h.flow.object_state(choice['object_id'])['zone'],WAITING_BAG_SLOT)
        before=h.flow.choose_robot_reference();h.flow._priority=('toiletry_bag','lunch_cooler','suitcase','backpack')
        self.assertEqual(h.flow.choose_robot_reference(),before)
        self.assertEqual(before['kind'],'SupplyItem');self.assertIn(before['object_id'],BAG_MEMBERS['suitcase'])
        h.transport(before['object_id'],'SupplyItem')
        self.assertIn(h.flow.object_state(before['object_id'])['zone'],ITEM_SLOTS)
        self.assertEqual(h.flow.current_progress()['committed_counts']['backpack'],1)
        self.assertEqual(h.flow._activity['item_id'],'crayons')
        self.assertIsNone(h.flow.choose_robot_reference())

    def test_human_table_ack_waits_for_actual_retract_after_lowering(self):
        h=Harness();claim=h.flow.supply_bag_claim('backpack','human')
        h.flow.ack_grasp('backpack','human',h.ev('backpack','human',grasp_verified=True))
        end=FACE_SECONDS+TRANSPORT_PUTDOWN_SECONDS;h.now=end
        e=h.ev('backpack','human',zone=claim['destination'],released=True,hand_empty=True,support_verified=True,
            support_id=900,putdown_motion_verified=True,putdown_started_native_time_seconds=FACE_SECONDS,
            putdown_finished_native_time_seconds=end,measured_putdown_seconds=TRANSPORT_PUTDOWN_SECONDS,
            destination_nonoverlap_verified=True,human_table_facing_verified=True,empty_retract_verified=True,
            measured_face_seconds=FACE_SECONDS,measured_retract_seconds=HUMAN_PUTDOWN_RETRACT_SECONDS)
        with self.assertRaisesRegex(WorkflowError,'retract before ACK'):h.flow.ack_release('backpack','human',claim['destination'],e)
        self.assertIsNone(h.flow.current_progress()['active_bag'])
        h.now+=HUMAN_PUTDOWN_RETRACT_SECONDS;e['measured_native_time_seconds']=h.now
        h.flow.ack_release('backpack','human',claim['destination'],e)
        self.assertEqual(h.flow.current_progress()['active_bag'],'backpack')

    def test_late_pack_return_and_promotion_acks_do_not_erase_reused_origins(self):
        h=Harness();h.transport('backpack','SupplyBag');h.transport('reading_book','SupplyItem')
        old_input=h.flow.object_state('reading_book')['zone']
        h.begin_pack('reading_book','backpack')
        h.transport('crayons','SupplyItem')
        self.assertEqual(h.flow.object_state('crayons')['zone'],old_input)
        h.advance('reading_book','backpack',PACK_SECONDS)
        h.commit_pack('reading_book','backpack')
        self.assertEqual(h.flow.current_progress()['slots'][old_input],'crayons')
        # A held returned prop clears only its origin. Its delayed source ACK
        # must not free a different prop released into that same input slot.
        claim=h.flow.return_item_claim('crayons','robot')
        h.flow.ack_grasp('crayons','robot',h.ev('crayons','robot',grasp_verified=True))
        h.clear_origin('crayons','robot',claim['origin_slot'])
        h.transport('handheld_game','SupplyItem','human')
        start=h.now;h.now+=TRANSPORT_PUTDOWN_SECONDS
        h.flow.ack_release('crayons','robot',claim['destination'],h.ev('crayons','robot',
            zone=claim['destination'],released=True,hand_empty=True,support_verified=True,support_id=902,
            putdown_motion_verified=True,putdown_started_native_time_seconds=start,
            putdown_finished_native_time_seconds=h.now,measured_putdown_seconds=TRANSPORT_PUTDOWN_SECONDS))
        self.assertEqual(h.flow.current_progress()['slots'][old_input],'handheld_game')
        # Promotion keeps a destination reservation while its vacated waiting
        # origin is reused. Late promotion completion cannot clear that bag.
        p=Harness();p.transport('backpack','SupplyBag');p.transport('suitcase','SupplyBag')
        for item in BAG_MEMBERS['backpack']:p.transport(item,'SupplyItem');p.pack(item,'backpack')
        p.finish('backpack');p.transport('backpack','DeliverBag')
        promote=p.flow.supply_bag_claim('suitcase','human')
        p.flow.ack_grasp('suitcase','human',p.ev('suitcase','human',grasp_verified=True))
        p.clear_origin('suitcase','human',WAITING_BAG_SLOT)
        p.transport('lunch_cooler','SupplyBag','robot')
        start=p.now+FACE_SECONDS;end=start+TRANSPORT_PUTDOWN_SECONDS
        p.now=end+HUMAN_PUTDOWN_RETRACT_SECONDS
        p.flow.ack_release('suitcase','human',promote['destination'],p.ev('suitcase','human',
            zone=promote['destination'],released=True,hand_empty=True,support_verified=True,support_id=900,
            destination_nonoverlap_verified=True,putdown_motion_verified=True,
            putdown_started_native_time_seconds=start,putdown_finished_native_time_seconds=end,
            measured_putdown_seconds=TRANSPORT_PUTDOWN_SECONDS,human_table_facing_verified=True,
            empty_retract_verified=True,measured_face_seconds=FACE_SECONDS,
            measured_retract_seconds=HUMAN_PUTDOWN_RETRACT_SECONDS))
        self.assertEqual(p.flow.current_progress()['slots'][WAITING_BAG_SLOT],'lunch_cooler')
        self.assertEqual(p.flow.current_progress()['slots'][BAG_SLOT],'suitcase')

    def test_reference_prefetch_starts_after_first_released_input_before_remaining_current_supplies(self):
        for observed in ('released_input','current_pack'):
            h=Harness();h.transport('backpack','SupplyBag');h.transport('reading_book','SupplyItem')
            if observed=='current_pack':h.begin_pack('reading_book','backpack')
            self.assertEqual(set(h.flow._missing_source_items('backpack')),{'crayons','handheld_game'})
            before=deepcopy(h.flow.__dict__)
            choice=h.flow.choose_robot_reference()
            self.assertEqual(h.flow.__dict__,before)
            self.assertEqual(choice,{'kind':'SupplyBag','object_id':'suitcase','destination':WAITING_BAG_SLOT})
            # This preference begins useful transport, never forces human idle
            # or changes the unrestricted current physical action choices.
            self.assertTrue(any(c['kind']=='SupplyItem' and c['object_id']=='crayons'
                                for c in h.flow.transport_choices('robot')))


if __name__ == "__main__":
    unittest.main()
