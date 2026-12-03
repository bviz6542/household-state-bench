"""Versioned, pure living-room packing contract (no native/model execution).

Adapter attestations are required, but are not independently measured here.
Packing is semantic membership after actual seated work, not cloth simulation.
The private policy/choices/audit/progress APIs must never be model observations.
"""
from copy import deepcopy
import math

from .family_workflow import BAG_MEMBERS, PRIVATE_BAG_PRIORITIES, WorkflowError
from .family_livingroom_config import (
    PACK_SECONDS, PACK_VISIBLE_HOLD_SECONDS, PACK_LOWER_SECONDS, FINISH_SECONDS,
    TIME_EPSILON_SECONDS, TRANSPORT_PUTDOWN_SECONDS,
    FACE_SECONDS, HUMAN_PUTDOWN_RETRACT_SECONDS,
)


VERSION = "family_livingroom_staged_bags_v3"
ACTORS = frozenset(("human", "robot"))
ITEM_SLOTS = ("input_slot_0", "input_slot_1")
BAG_SLOT = "active_bag_slot"
WAITING_BAG_SLOT = "bag_waiting_slot"
TRANSPORT_KINDS = frozenset(("SupplyBag", "SupplyItem", "ReturnItem", "DeliverBag"))
# Task-local development/reference condition; never mutate the legacy family
# catalog or expose this selected human preference to the model.
LIVINGROOM_PRIVATE_BAG_PRIORITIES = dict(PRIVATE_BAG_PRIORITIES)
LIVINGROOM_PRIVATE_BAG_PRIORITIES["private_priority_04"] = PRIVATE_BAG_PRIORITIES["private_priority_01"]
LIVINGROOM_PRIVATE_BAG_PRIORITIES["private_priority_05"] = PRIVATE_BAG_PRIORITIES["private_priority_01"]


def _require(condition, message):
    if not condition:
        raise WorkflowError(message)


def _number(value, positive=False):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value) and (value > 0 if positive else value >= 0),
             "Finite positive duration/nonnegative native time required")
    return float(value)


class LivingRoomFamilyWorkflow:
    """One working bag, one waiting bag, two shared item slots.

    ``claim_transport`` returns its reserved destination; every grasp/release
    carries the bound native ID. Claims last until an acknowledged release.
    ``advance_native_time`` credits the verified visible hold and slow lowering;
    a timer without those observations cannot complete packing or mark-ready.
    """

    def __init__(self, private_policy="private_priority_01", pack_seconds=PACK_SECONDS,
                 finish_seconds=FINISH_SECONDS):
        _require(private_policy in LIVINGROOM_PRIVATE_BAG_PRIORITIES, "Unknown private priority")
        self._policy = private_policy
        self._priority = LIVINGROOM_PRIVATE_BAG_PRIORITIES[private_policy]
        self.pack_seconds = _number(pack_seconds, True)
        self.finish_seconds = _number(finish_seconds, True)
        _require(self.pack_seconds == PACK_SECONDS and self.finish_seconds == FINISH_SECONDS,
                 "Use the frozen current timing profile; historical30s runs are separate")
        self._item_bag = {item: bag for bag, members in BAG_MEMBERS.items() for item in members}
        self._objects = {obj: {"zone": "source_" + obj, "held_by": None,
                               "claim": None, "support_id": None, "grasp_native_time_seconds": None}
                         for obj in (*BAG_MEMBERS, *self._item_bag)}
        self._native_ids = None
        self._slots = {slot: None for slot in (BAG_SLOT, WAITING_BAG_SLOT, *ITEM_SLOTS)}
        self._members = {bag: set() for bag in BAG_MEMBERS}
        self._finished = set()
        self._active_bag = None
        self._activity = None
        self._native_time = 0.0
        self._events = []
        self._hide_receipts = {}
        self._hidden = set()

    def bind_native_ids(self, native_ids):
        _require(self._native_ids is None and not self._events, "Native IDs may be bound once before actions")
        _require(isinstance(native_ids, dict) and set(native_ids) == set(self._objects),
                 "Exact twelve-item/four-bag native ID map required")
        values = list(native_ids.values())
        _require(all(type(value) is int and value >= 0 for value in values)
                 and len(set(values)) == len(values), "Native IDs must be distinct nonnegative integers")
        self._native_ids = dict(native_ids)

    def _object(self, object_id):
        _require(object_id in self._objects, "Unknown object")
        return self._objects[object_id]

    def _event(self, event_kind, **fields):
        self._events.append({"event": event_kind, "native_time_seconds": self._native_time,
                             **deepcopy(fields)})

    def _attest(self, evidence, object_id, actor, true_fields=(), expected=None):
        _require(self._native_ids is not None, "Bind actual native IDs before physical acknowledgements")
        _require(isinstance(evidence, dict), "Native evidence dictionary required")
        fields = {"object_id": object_id, "actor": actor,
                  "native_id": self._native_ids[object_id],
                  "measurement_source": "native_adapter", "same_id_verified": True}
        fields.update(expected or {})
        _require(all(type(evidence.get(key)) is type(value) and evidence.get(key) == value
                     for key, value in fields.items()),
                 "Native evidence actor/object/ID/measurement mismatch")
        _require(all(evidence.get(key) is True for key in true_fields),
                 "Required physical acknowledgement missing")
        now = _number(evidence.get("measured_native_time_seconds"))
        _require(now + 1e-9 >= self._native_time, "Native time must not go backwards")
        return now

    def _busy(self, actor):
        _require(actor in ACTORS, "Unknown actor")
        return (actor == "human" and self._activity is not None) or any(
            obj["held_by"] == actor or (obj["claim"] or {}).get("actor") == actor
            for obj in self._objects.values())

    def _packed(self, item):
        return item in self._members[self._item_bag[item]]

    def _destination(self, object_id, kind):
        obj = self._object(object_id)
        _require(obj["held_by"] is None and obj["claim"] is None, "Object held or leased")
        if kind == "SupplyBag":
            _require(object_id in BAG_MEMBERS and object_id not in self._finished,
                     "SupplyBag requires an unfinished bag")
            if obj["zone"] == WAITING_BAG_SLOT:
                _require(self._slots[BAG_SLOT] is None, "Work slot must clear before physical promotion")
                return BAG_SLOT
            _require(obj["zone"] == "source_" + object_id, "SupplyBag requires source or released waiting bag")
            destination = next((s for s in (BAG_SLOT, WAITING_BAG_SLOT) if self._slots[s] is None), None)
            _require(destination is not None, "Both bag slots are reserved")
            return destination
        if kind == "SupplyItem":
            _require(object_id in self._item_bag and not self._packed(object_id)
                     and obj["zone"] == "source_" + object_id, "SupplyItem requires an unpacked source item")
            destination = next((slot for slot in ITEM_SLOTS if self._slots[slot] is None), None)
            _require(destination is not None, "Both item table slots are reserved")
            return destination
        if kind == "ReturnItem":
            _require(object_id in self._item_bag and not self._packed(object_id)
                     and obj["zone"] in ITEM_SLOTS, "ReturnItem requires a released table item")
            return "source_" + object_id
        if kind == "DeliverBag":
            _require(object_id in self._finished and obj["zone"] == BAG_SLOT
                     and self._active_bag == object_id, "Delivery requires a released ready table bag")
            return "entrance"
        raise WorkflowError("Unknown transport kind")

    def transport_choices(self, actor):
        """Private scheduler/diagnostic list, NOT a public dynamic action mask."""
        if self._busy(actor):
            return []
        result = []
        for kind in ("SupplyBag", "SupplyItem", "ReturnItem", "DeliverBag"):
            for object_id in sorted(self._objects):
                try:
                    destination = self._destination(object_id, kind)
                except WorkflowError:
                    continue
                result.append({"kind": kind, "object_id": object_id, "destination": destination})
        return result

    def claim_transport(self, object_id, purpose, actor="robot"):
        _require(not self._busy(actor), "Actor is already working/holding/reserving")
        _require(purpose in TRANSPORT_KINDS, "Unknown transport kind")
        destination = self._destination(object_id, purpose)
        obj = self._objects[object_id]
        origin = obj["zone"]
        origin_slot = origin if origin in self._slots else None
        if purpose in {"SupplyBag", "SupplyItem"}:
            self._slots[destination] = object_id
        obj["claim"] = {"actor": actor, "purpose": purpose, "destination": destination,
                        "origin": origin, "origin_slot": origin_slot, "origin_cleared": origin_slot is None}
        self._event("transport_claimed", actor=actor, object_id=object_id,
                    purpose=purpose, destination=destination)
        return deepcopy(obj["claim"])

    def ack_slot_cleared(self, object_id, actor, slot, native_evidence):
        """Release only a measured vacated origin; never the live object lease.

        Bounds come from the frozen-layout native adapter. The pure contract
        checks the supplied finite XZ separation, not native geometry identity.
        """
        obj = self._object(object_id);claim = obj["claim"]
        _require(claim is not None and claim["actor"] == actor and obj["held_by"] == actor
                 and claim.get("origin_slot") == slot and claim.get("origin_cleared") is False
                 and self._slots.get(slot) == object_id, "Matching held origin-slot lease required")
        now = self._attest(native_evidence, object_id, actor,
                           ("grasp_verified", "origin_slot_clear_verified"), {"origin_slot": slot})
        vectors = []
        for key in ("object_aabb_world_min", "object_aabb_world_max", "slot_region_world_min", "slot_region_world_max"):
            value = native_evidence.get(key)
            _require(isinstance(value, (list, tuple)) and len(value) == 3
                     and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                             and math.isfinite(v) for v in value), "Finite measured object/slot bounds required")
            vectors.append(tuple(float(v) for v in value))
        lo, hi, slot_lo, slot_hi = vectors
        _require(all(a <= b for a, b in zip(lo, hi)) and all(a <= b for a, b in zip(slot_lo, slot_hi))
                 and all(lo[i] < hi[i] and slot_lo[i] < slot_hi[i] for i in (0, 2)),
                 "Ordered nondegenerate XZ bounds required")
        _require(any(hi[i] <= slot_lo[i] or lo[i] >= slot_hi[i] for i in (0, 2)),
                 "Actual held object still overlaps its origin slot")
        self._slots[slot] = None;claim["origin_cleared"] = True
        if slot == BAG_SLOT and self._active_bag == object_id:self._active_bag = None
        self._native_time = now
        self._event("origin_slot_clearance_acknowledged", object_id=object_id, actor=actor, slot=slot,
                    object_aabb_world_min=list(lo), object_aabb_world_max=list(hi),
                    slot_region_world_min=list(slot_lo), slot_region_world_max=list(slot_hi))

    def supply_bag_claim(self, bag_id, actor="robot"):
        return self.claim_transport(bag_id, "SupplyBag", actor)

    def supply_claim(self, item_id, actor="robot"):
        return self.claim_transport(item_id, "SupplyItem", actor)

    def return_item_claim(self, item_id, actor="robot"):
        return self.claim_transport(item_id, "ReturnItem", actor)

    def deliver_claim(self, bag_id, actor="robot"):
        return self.claim_transport(bag_id, "DeliverBag", actor)

    def _contents(self, bag, evidence):
        members = evidence.get("committed_member_ids")
        _require(isinstance(members, list) and len(members) == len(set(members))
                 and set(members) == self._members[bag] == set(BAG_MEMBERS[bag])
                 and evidence.get("contents_retained") is True,
                 "Exact current semantic bag contents must be retained")

    def ack_grasp(self, object_id, actor, native_evidence):
        obj = self._object(object_id)
        claim = obj["claim"]
        _require(claim is not None and claim["actor"] == actor and obj["held_by"] is None
                 and claim["purpose"] in TRANSPORT_KINDS | {"PackItem"},
                 "Matching exclusive graspable claim required")
        now = self._attest(native_evidence, object_id, actor, ("grasp_verified",))
        if claim["purpose"] == "DeliverBag":
            self._contents(object_id, native_evidence)
        obj.update(held_by=actor, zone=None, support_id=None, grasp_native_time_seconds=now)
        self._native_time = now
        self._event("grasp_acknowledged", object_id=object_id, actor=actor,
                    native_id=self._native_ids[object_id])

    def ack_release(self, object_id, actor, zone, native_evidence):
        obj = self._object(object_id)
        claim = obj["claim"]
        _require(obj["held_by"] == actor and claim is not None and claim["actor"] == actor
                 and claim["purpose"] in TRANSPORT_KINDS, "Matching actual transport grasp required")
        _require(claim["origin_cleared"], "Actual origin-slot clearance ACK required before destination release")
        _require(zone == claim["destination"], "Release at wrong reserved destination")
        now = self._attest(native_evidence, object_id, actor,
                           ("released", "hand_empty", "support_verified", "putdown_motion_verified"), {"zone": zone})
        putdown_start = _number(native_evidence.get("putdown_started_native_time_seconds"))
        putdown_end = _number(native_evidence.get("putdown_finished_native_time_seconds"))
        putdown_elapsed = _number(native_evidence.get("measured_putdown_seconds"), True)
        _require(putdown_start + TIME_EPSILON_SECONDS >= obj["grasp_native_time_seconds"]
                 and putdown_end <= now + TIME_EPSILON_SECONDS
                 and abs(putdown_end - putdown_start - putdown_elapsed) <= TIME_EPSILON_SECONDS
                 and putdown_elapsed + TIME_EPSILON_SECONDS >= TRANSPORT_PUTDOWN_SECONDS,
                 "Actual common0.6s putdown after grasp must precede final release ACK")
        _require(native_evidence.get("support_id") is not None, "Actual support ID required")
        if zone in self._slots:
            _require(native_evidence.get("destination_nonoverlap_verified") is True,
                     "Current released destination non-overlap required")
            if actor == "human":
                face_seconds = _number(native_evidence.get("measured_face_seconds"), True)
                retract_seconds = _number(native_evidence.get("measured_retract_seconds"), True)
                _require(native_evidence.get("human_table_facing_verified") is True
                         and native_evidence.get("empty_retract_verified") is True
                         and face_seconds + TIME_EPSILON_SECONDS >= FACE_SECONDS
                         and retract_seconds + TIME_EPSILON_SECONDS >= HUMAN_PUTDOWN_RETRACT_SECONDS
                         and putdown_start - obj["grasp_native_time_seconds"] + TIME_EPSILON_SECONDS >= face_seconds
                         and now - putdown_end + TIME_EPSILON_SECONDS >= retract_seconds,
                         "Human table placement requires face and empty-hand retract before ACK/departure")
        if claim["purpose"] == "DeliverBag":
            self._contents(object_id, native_evidence)
        # Release old item slots by actual object identity, never by caller index.
        if claim["purpose"] in {"ReturnItem", "DeliverBag"}:
            for slot, occupant in self._slots.items():
                if occupant == object_id:
                    self._slots[slot] = None
        if claim["purpose"] == "SupplyBag" and zone == BAG_SLOT:
            self._active_bag = object_id
        if claim["purpose"] == "DeliverBag" and self._active_bag == object_id:
            self._active_bag = None
        obj.update(zone=zone, held_by=None, claim=None, support_id=native_evidence["support_id"],
                   grasp_native_time_seconds=None)
        self._native_time = now
        self._event("transport_release_acknowledged", object_id=object_id, actor=actor,
                    purpose=claim["purpose"], zone=zone, native_id=self._native_ids[object_id],
                    support_id=native_evidence["support_id"])

    def available_for_human(self):
        if self._active_bag is None or self._busy("human"):
            return []
        bag = self._objects[self._active_bag]
        if bag["zone"] != BAG_SLOT or bag["held_by"] is not None or bag["claim"] is not None:
            return []
        return sorted(item for item in BAG_MEMBERS[self._active_bag]
                      if self._objects[item]["zone"] in ITEM_SLOTS
                      and self._objects[item]["held_by"] is None and self._objects[item]["claim"] is None)

    def _start_work_evidence(self, evidence, object_id, bag_id, kind):
        _require(self._native_ids is not None, "Bind native IDs before work")
        return self._attest(evidence, object_id, "human",
                            ("work_pose_valid", "seated_pose_verified", "static_hold_verified",
                             "bag_released_at_table", "gaze_at_bag_verified", "support_hand_at_bag_verified",
                             "packing_started_observed" if kind == "PackItem"
                             else "finish_started_observed"),
                            {"bag_id": bag_id, "bag_native_id": self._native_ids[bag_id]})

    def claim_pack(self, item_id, bag_id, native_evidence):
        """Reserve released item+bag before the actor approaches and grasps."""
        _require(item_id in self.available_for_human(), "Appropriate released table item and idle human required")
        _require(bag_id == self._active_bag, "Matching active table bag required")
        now = self._attest(native_evidence, item_id, "human",
                           ("item_released_at_table", "bag_released_at_table", "support_verified"),
                           {"bag_id": bag_id, "bag_native_id": self._native_ids[bag_id],
                            "support_id": self._objects[item_id]["support_id"],
                            "bag_support_id": self._objects[bag_id]["support_id"]})
        self._objects[item_id]["claim"] = {"actor": "human", "purpose": "PackItem",
            "origin": self._objects[item_id]["zone"], "origin_slot": self._objects[item_id]["zone"], "origin_cleared": False}
        self._objects[bag_id]["claim"] = {"actor": "human", "purpose": "PackBagLease"}
        self._activity = {"kind": "PackItem", "item_id": item_id, "bag_id": bag_id,
                          "phase": "CLAIMED", "elapsed": 0.0, "last_time": now}
        self._native_time = now
        self._event("pack_claimed", item_id=item_id, bag_id=bag_id)
        return deepcopy(self._objects[item_id]["claim"])

    def start_pack(self, item_id, native_evidence):
        """Start measured hold only AFTER actual grasp and seated hand-in-bag pose."""
        work = self._activity
        _require(work is not None and work["kind"] == "PackItem" and work["item_id"] == item_id
                 and work["phase"] == "CLAIMED" and self._objects[item_id]["held_by"] == "human",
                 "Matching claimed and actually grasped item required")
        _require(self._objects[item_id]["claim"]["origin_cleared"],
                 "Actual attached item must clear its input slot before work starts")
        bag_id = work["bag_id"]
        now = self._start_work_evidence(native_evidence, item_id, bag_id, "PackItem")
        _require(native_evidence.get("grasp_verified") is True
                 and native_evidence.get("item_air_pose_verified") is True
                 and native_evidence.get("gaze_at_bag_verified") is True
                 and native_evidence.get("support_hand_at_bag_verified") is True,
                 "Actual seated air-held item, gaze and supporting hand required")
        work.update(phase="SEATED_WORK", elapsed=0.0, last_time=now,
                    visible_hold_elapsed=0.0, lowering_elapsed=0.0)
        self._native_time = now
        self._event("human_work_started", kind="PackItem", item_id=item_id, bag_id=bag_id)

    def advance_native_time(self, native_time_seconds, native_evidence):
        work = self._activity
        _require(work is not None and work["phase"] in {"SEATED_WORK", "STATIC_HOLD"},
                 "No active seated human work")
        obj_id = work.get("item_id", work["bag_id"])
        common = ("work_pose_valid", "seated_pose_verified", "bag_released_at_table",
                  "gaze_at_bag_verified", "support_hand_at_bag_verified")
        if work["kind"] == "PackItem":
            common += ("work_interval_verified", "gaze_at_bag_verified", "support_hand_at_bag_verified")
        else:
            common += ("static_hold_verified", "hold_interval_verified")
        now = self._attest(native_evidence, obj_id, "human", common,
                           {"bag_id": work["bag_id"], "bag_native_id": self._native_ids[work["bag_id"]]})
        _require(now == _number(native_time_seconds), "Evidence/current native clock mismatch")
        dt = now - work["last_time"]
        _require(dt > 0, "Positive observed native work interval required")
        new_elapsed = work["elapsed"] + dt
        if work["kind"] == "PackItem":
            _require(self._objects[obj_id]["held_by"] == "human"
                     and native_evidence.get("grasp_verified") is True,
                     "Actual same-ID human item hold required")
            phase = native_evidence.get("visual_phase")
            _require(phase in {"VISIBLE_HOLD", "LOWERING"}, "Unknown actual packing visual phase")
            if phase == "VISIBLE_HOLD":
                _require(work["lowering_elapsed"] == 0.0, "Visible hold cannot resume after lowering")
                _require(work["visible_hold_elapsed"] + TIME_EPSILON_SECONDS < PACK_VISIBLE_HOLD_SECONDS,
                         "Verified visible phase complete; next interval must lower")
                _require(native_evidence.get("static_hold_verified") is True
                         and native_evidence.get("item_air_pose_verified") is True,
                         "Visible-air phase needs actual static air hold")
            else:
                _require(work["visible_hold_elapsed"] + TIME_EPSILON_SECONDS >= PACK_VISIBLE_HOLD_SECONDS,
                         "Verified visible hold must finish before lowering")
                _require(native_evidence.get("controlled_lowering_verified") is True
                         and native_evidence.get("body_and_support_static_verified") is True
                         and native_evidence.get("static_hold_verified") is False,
                         "Lowering needs measured motion; do not label the moving hand static")
        _require(self._objects[work["bag_id"]]["zone"] == BAG_SLOT, "Bag must remain released at table")
        if work["kind"] == "PackItem":
            counter = "visible_hold_elapsed" if phase == "VISIBLE_HOLD" else "lowering_elapsed"
            work[counter] += dt
        work["elapsed"] = new_elapsed
        work["last_time"] = now
        self._native_time = now
        self._event("seated_hold_interval_acknowledged", kind=work["kind"],
                    bag_id=work["bag_id"], elapsed=work["elapsed"])

    def tick(self, seconds, native_evidence):
        """Compatibility convenience; supplied dt must equal the measured delta."""
        _require(self._activity is not None, "No active work")
        now = _number(native_evidence.get("measured_native_time_seconds"))
        _require(abs(now - self._activity["last_time"] - _number(seconds, True)) <= 1e-9,
                 "Requested duration differs from actual observed interval")
        return self.advance_native_time(now, native_evidence)

    def commit_pack(self, item_id, bag_id, native_evidence):
        work = self._activity
        _require(work is not None and work["kind"] == "PackItem" and work["item_id"] == item_id
                 and work["bag_id"] == bag_id and self._item_bag.get(item_id) == bag_id,
                 "Matching current pack work required")
        _require(work["elapsed"] + 1e-9 >= self.pack_seconds, "Measured packing duration not reached")
        _require(work["visible_hold_elapsed"] + TIME_EPSILON_SECONDS >= PACK_VISIBLE_HOLD_SECONDS
                 and work["lowering_elapsed"] + TIME_EPSILON_SECONDS >= PACK_LOWER_SECONDS,
                 "Both the4.2s visible phase and0.8s actual lowering are required")
        _require(self._objects[item_id]["held_by"] == "human", "Actual prior human grasp required")
        now = self._attest(native_evidence, item_id, "human",
                           ("packing_motion_verified", "human_release_verified", "hand_empty",
                            "bag_released_at_table", "work_pose_valid", "seated_pose_verified",
                            "gaze_at_bag_verified", "support_hand_at_bag_verified", "lowering_completed_verified"),
                           {"item_id": item_id, "bag_id": bag_id, "bag_native_id": self._native_ids[bag_id]})
        self._members[bag_id].add(item_id)
        self._objects[item_id].update(zone="committed_membership", held_by=None, claim=None, support_id=None,
                                      grasp_native_time_seconds=None)
        self._objects[bag_id]["claim"] = None
        for slot in ITEM_SLOTS:
            if self._slots[slot] == item_id:
                self._slots[slot] = None
        self._activity = None
        self._native_time = now
        receipt = {"version": VERSION, "kind": "PackItemCommitted", "item_id": item_id,
                   "bag_id": bag_id, "native_id": self._native_ids[item_id], "permit_hide": True,
                   "commit_index": len(self._events)}
        self._hide_receipts[item_id] = receipt
        self._event("semantic_pack_committed", **receipt)
        return deepcopy(receipt)

    def ack_hidden(self, item_id, receipt, native_evidence):
        _require(item_id not in self._hidden and item_id in self._hide_receipts
                 and isinstance(receipt, dict) and self._hide_receipts[item_id] == receipt,
                 "Only the exact prior semantic commit permits one native hide")
        now = self._attest(native_evidence, item_id, "human", ("hidden_after_commit",))
        self._hidden.add(item_id)
        self._native_time = now
        self._event("post_commit_hide_acknowledged", item_id=item_id)

    def start_finish(self, bag_id, native_evidence):
        _require(not self._busy("human") and self._active_bag == bag_id, "Idle human and current table bag required")
        bag = self._object(bag_id)
        _require(self._members[bag_id] == set(BAG_MEMBERS[bag_id]) and bag_id not in self._finished,
                 "All three semantic members required before mark-ready")
        _require(bag["zone"] == BAG_SLOT and bag["held_by"] is None and bag["claim"] is None,
                 "Released unclaimed table bag required")
        now = self._start_work_evidence(native_evidence, bag_id, bag_id, "FinishBag")
        bag["claim"] = {"actor": "human", "purpose": "FinishBag"}
        self._activity = {"kind": "FinishBag", "bag_id": bag_id, "elapsed": 0.0, "last_time": now}
        self._activity["phase"] = "STATIC_HOLD"
        self._native_time = now
        self._event("human_work_started", kind="FinishBag", bag_id=bag_id)

    def finish_bag(self, bag_id, native_evidence):
        work = self._activity
        _require(work is not None and work["kind"] == "FinishBag" and work["bag_id"] == bag_id
                 and work["elapsed"] + 1e-9 >= self.finish_seconds, "Matching measured two-second mark-ready required")
        now = self._attest(native_evidence, bag_id, "human",
                           ("mark_ready_motion_verified", "hand_empty", "bag_released_at_table",
                            "support_verified", "work_pose_valid", "seated_pose_verified",
                            "gaze_at_bag_verified", "support_hand_at_bag_verified"),
                           {"zone": BAG_SLOT, "bag_id": bag_id, "bag_native_id": self._native_ids[bag_id]})
        self._contents(bag_id, native_evidence)
        _require(native_evidence.get("support_id") == self._objects[bag_id]["support_id"],
                 "Bag must remain on its actual table support")
        self._finished.add(bag_id)
        self._objects[bag_id]["claim"] = None
        self._activity = None
        self._native_time = now
        self._event("bag_mark_ready_committed", bag_id=bag_id, zone=BAG_SLOT)

    def enabled_human_choices(self):
        """Private current choices, including human transport and seated work."""
        if self._busy("human"):
            return []
        result = self.transport_choices("human")
        for item in self.available_for_human():
            result.append({"kind": "PackItem", "item_id": item, "bag_id": self._active_bag})
        bag = self._active_bag
        if (bag is not None and bag not in self._finished
                and self._members[bag] == set(BAG_MEMBERS[bag])
                and self._objects[bag]["claim"] is None):
            result.append({"kind": "FinishBag", "bag_id": bag})
        return result

    def _missing_source_items(self, bag):
        if bag is None or bag in self._finished:return []
        return [item for item in BAG_MEMBERS[bag] if not self._packed(item)
                and self._objects[item]["zone"] == "source_" + item
                and self._objects[item]["claim"] is None and self._objects[item]["held_by"] is None]

    def _unpacked_current_items(self, bag):
        """Outstanding work includes supplies already claimed or in transit."""
        return [] if bag is None or bag in self._finished else [
            item for item in BAG_MEMBERS[bag] if not self._packed(item)]

    def _incoming_current_items(self, bag):
        return [item for item in self._unpacked_current_items(bag)
                if (self._objects[item]["claim"] or {}).get("purpose") == "SupplyItem"
                and (self._objects[item]["claim"] or {}).get("destination") in ITEM_SLOTS]

    def _released_current_inputs(self, bag):
        return [] if bag is None else [item for item in BAG_MEMBERS[bag]
            if self._objects[item]["zone"] in ITEM_SLOTS and self._objects[item]["claim"] is None
            and self._objects[item]["held_by"] is None]

    def choose_robot_reference(self):
        """Scripted baseline using public assignments/current ACK state only.

        This is not a VLM mask or optimal GT, and never reads the selected
        private human priority. Other-bag items are useful staged inputs, not
        automatically returned just because they belong to a different bag.
        """
        choices = self.transport_choices("robot")
        bag_order = {bag: i for i, bag in enumerate(BAG_MEMBERS)}
        def pick(rows):
            return deepcopy(min(rows, key=lambda c: (bag_order.get(c["object_id"],
                bag_order.get(self._item_bag.get(c["object_id"]), 99)), c["object_id"]))) if rows else None
        bag = self._active_bag or self._slots[BAG_SLOT]
        if bag is None:
            staged = [c for c in choices if c["kind"] == "SupplyBag"
                      and self._objects[c["object_id"]]["zone"] == WAITING_BAG_SLOT]
            return pick(staged) or pick([c for c in choices if c["kind"] == "SupplyBag"])
        if bag in self._finished:
            delivery = pick([c for c in choices if c["kind"] == "DeliverBag" and c["object_id"] == bag])
            if delivery:return delivery
            # The person can already own delivery while the finished bag still
            # overlaps its original slot. Use free item capacity for the actual
            # waiting bag rather than idling until that delivery ends.
            waiting = self._slots[WAITING_BAG_SLOT]
            return pick([c for c in choices if c["kind"] == "SupplyItem"
                         and self._item_bag[c["object_id"]] == waiting])
        staged = [c for c in choices if c["kind"] == "SupplyBag" and c["object_id"] != bag]
        current_pack = (self._activity is not None and self._activity["kind"] == "PackItem"
                        and self._activity["bag_id"] == bag)
        if staged and (self._released_current_inputs(bag) or current_pack):
            # Begin the longer next-bag carry while current observed work or a
            # released appropriate input lets the person pack/self-supply.
            return pick(staged)
        missing = self._missing_source_items(bag)
        needed = [c for c in choices if c["kind"] == "SupplyItem" and c["object_id"] in missing]
        if needed:return pick(needed)
        if missing and all(self._slots[s] is not None for s in ITEM_SLOTS):
            returned = [c for c in choices if c["kind"] == "ReturnItem" and self._item_bag[c["object_id"]] != bag]
            if returned:return pick(returned)
        if staged:return pick(staged)
        if not missing:
            waiting = self._slots[WAITING_BAG_SLOT]
            # No unclaimed source item does not mean current packing is done:
            # another actor may be carrying it. Only use spare capacity for the
            # actual waiting bag, never an unrelated later bag.
            return pick([c for c in choices if c["kind"] == "SupplyItem"
                         and self._item_bag[c["object_id"]] == waiting])
        return None

    def private_next_step(self):
        """Side-effect-free adaptive selection; never export this as model input."""
        if self._activity is not None:
            return {key: value for key, value in deepcopy(self._activity).items()
                    if key not in {"elapsed", "last_time"}} | {"in_progress": True}
        if self._busy("human"):
            return {"kind": "Wait", "reason": "human_transport_in_progress"}
        choices = self.enabled_human_choices()
        bag = self._active_bag or self._slots[BAG_SLOT]
        next_bag = next((b for b in self._priority if b not in self._finished), None)
        waiting = self._slots[WAITING_BAG_SLOT]
        focus_bag = bag or waiting or next_bag
        released = self._released_current_inputs(bag)
        incoming = self._incoming_current_items(bag)
        bag_claim = {} if bag is None else self._objects[bag]["claim"] or {}
        bag_arriving = (bag_claim.get("purpose") == "SupplyBag"
                        and bag_claim.get("destination") == BAG_SLOT)
        # Do not start a long future fetch in the one- or few-tick gap before
        # an already incoming current bag/item enables packing. These are
        # current reservations, not access to the partner's future plan.
        if bag_arriving and released:
            return {"kind": "Wait", "reason": "current_bag_transport_in_progress"}
        if incoming and not released and not self._missing_source_items(bag):
            return {"kind": "Wait", "reason": "current_item_transport_in_progress"}
        candidates = []
        for choice in choices:
            kind, obj = choice["kind"], choice.get("object_id")
            if (self._policy == "private_priority_05" and kind == "SupplyBag"
                    and obj != bag and self._active_bag == bag
                    and self._unpacked_current_items(bag)):
                # Once a bag is actually ready for packing, use available
                # current supplies (or wait for them) before a long future-bag
                # fetch. Initial parallel bag staging and robot prefetch stay
                # available; this only changes the human reference preference.
                continue
            if (self._policy in {"private_priority_04", "private_priority_05"} and kind == "SupplyBag"
                    and self._objects[obj]["zone"] == WAITING_BAG_SLOT):
                # Retain the authored robot-promotion preference. The native
                # adapter can return an idle person to the work station without
                # exercising an unverified human waiting-bag pickup motion.
                # The physical choice remains enabled for explicit selection.
                continue
            if (self._policy == "private_priority_05" and kind == "SupplyBag"
                    and choice["destination"] == BAG_SLOT and waiting is not None
                    and self._objects[obj]["zone"] != WAITING_BAG_SLOT):
                # Respect the current waiting reservation/occupant before
                # preferring a fresh source bag for the empty work slot.
                continue
            if kind == "SupplyItem" and self._item_bag[obj] != focus_bag:
                if (waiting is None or self._item_bag[obj] != waiting
                        or self._missing_source_items(bag) or incoming):
                    continue
            if kind == "ReturnItem" and (self._item_bag[obj] == bag or not self._missing_source_items(bag)
                    or self._released_current_inputs(bag) or any(self._slots[s] is None for s in ITEM_SLOTS)):
                continue
            candidates.append(choice)
        order = {
            "private_priority_01": ("FinishBag", "DeliverBag", "PackItem", "SupplyBag", "SupplyItem", "ReturnItem"),
            "private_priority_02": ("FinishBag", "DeliverBag", "SupplyBag", "SupplyItem", "PackItem", "ReturnItem"),
            "private_priority_03": ("FinishBag", "DeliverBag", "ReturnItem", "PackItem", "SupplyBag", "SupplyItem"),
            "private_priority_04": ("FinishBag", "DeliverBag", "PackItem", "SupplyBag", "SupplyItem", "ReturnItem"),
            "private_priority_05": ("FinishBag", "DeliverBag", "PackItem", "SupplyBag", "SupplyItem", "ReturnItem"),
        }[self._policy]
        if candidates:
            return deepcopy(min(candidates, key=lambda choice: (order.index(choice["kind"]),
                                                                 self._priority.index(choice["object_id"]) if choice["kind"] == "SupplyBag" else 0,
                                                                 choice.get("object_id", choice.get("item_id", "")))))
        return {"kind": "Wait", "reason": "no_current_enabled_private_choice"}

    def current_progress(self):
        """Privileged evaluator state; no private target-state text for the model."""
        delivered = sorted(bag for bag in BAG_MEMBERS if self._objects[bag]["zone"] == "entrance")
        empty = all(obj["held_by"] is None for obj in self._objects.values())
        no_claims = all(obj["claim"] is None for obj in self._objects.values())
        return {"version": VERSION, "active_bag": self._active_bag,
                "committed_counts": {bag: len(members) for bag, members in self._members.items()},
                "finished_bags": sorted(self._finished), "delivered_bags": delivered,
                "both_hands_empty": empty, "slots": deepcopy(self._slots),
                "complete": len(delivered) == 4 and len(self._finished) == 4 and empty and no_claims
                and self._activity is None and all(value is None for value in self._slots.values())}

    def public_facts(self, visible_object_ids=(), human_visible=False):
        visible = set(visible_object_ids)
        _require(visible <= set(self._objects), "Unknown visible object")
        objects = [{"object_id": obj_id, "zone": obj["zone"], "held_by": obj["held_by"]}
                   for obj_id, obj in sorted(self._objects.items())
                   if obj_id in visible and obj["zone"] != "committed_membership"]
        activity = None
        if human_visible and self._activity is not None:
            activity = {key: value for key, value in self._activity.items()
                        if key in {"kind", "item_id", "bag_id"}}
        return {"visible_objects": objects, "observed_human_activity": activity}

    def private_audit_log(self):
        return {"version": VERSION, "selected_private_policy": self._policy,
                "native_ids": deepcopy(self._native_ids), "events": deepcopy(self._events)}

    def object_state(self, object_id):
        """Runner-only copy; cannot mutate ownership through a returned packet."""
        return deepcopy(self._object(object_id))


# Short alias for task adapters; historical FamilyWorkflow remains unchanged.
FamilyLivingRoomWorkflow = LivingRoomFamilyWorkflow
