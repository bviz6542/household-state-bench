"""Pure family-travel workflow; native actions/evidence are supplied by an adapter.

No geometry, animation, timer, hiding, reward or model call is performed here.
Evidence booleans are adapter attestations, not independent native verification.
The caller must only acknowledge actions after observing their physical result.
"""
from copy import deepcopy
import math


BAG_MEMBERS = {
    "backpack": ("reading_book", "crayons", "handheld_game"),
    "suitcase": ("hat", "hand_towel", "sneaker"),
    "lunch_cooler": ("snack_cup", "chocolate_bar", "raisin_chocolate"),
    "toiletry_bag": ("conditioner_tube", "boxed_cleanser", "boxed_moisturizer"),
}
# Private runner choices, not model input or evaluated train/test partitions.
PRIVATE_BAG_PRIORITIES = {
    "private_priority_01": ("backpack", "suitcase", "toiletry_bag", "lunch_cooler"),
    "private_priority_02": ("suitcase", "backpack", "toiletry_bag", "lunch_cooler"),
    "private_priority_03": ("toiletry_bag", "backpack", "suitcase", "lunch_cooler"),
}
ZONES = frozenset({"source", "pack_station", "completed_area", "entrance"})


class WorkflowError(ValueError):
    """Requested transition is not enabled by the current acknowledged state."""


def _require(condition, message):
    if not condition:
        raise WorkflowError(message)


def _seconds(value):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value) and value > 0, "Seconds must be finite and positive")
    return float(value)


def _evidence(value, expected, true_fields):
    _require(isinstance(value, dict), "Native evidence dictionary required")
    _require(all(value.get(key) == expected_value for key, expected_value in expected.items()),
             "Native evidence identifies the wrong object/actor/bag/zone")
    _require(all(value.get(key) is True for key in true_fields), "Required native acknowledgement missing")


class FamilyWorkflow:
    """Ack-gated semantic reference, with 4s pack and 1.2s finish defaults.

    Zones denote acknowledged physical support regions; native transforms and
    validation remain the runner's responsibility.  A PACK commit represents
    explicit semantic membership, not simulated cloth/interior containment.
    ``private_next_step``, ``current_progress`` and audit methods are runner-only.
    ``public_facts`` additionally requires caller-supplied current visibility.
    """

    def __init__(self, private_policy="private_priority_01", pack_seconds=4.0, finish_seconds=1.2):
        _require(private_policy in PRIVATE_BAG_PRIORITIES, "Unknown private bag-priority policy")
        self._policy = private_policy
        self._priority = PRIVATE_BAG_PRIORITIES[private_policy]
        self.pack_seconds = _seconds(pack_seconds)
        self.finish_seconds = _seconds(finish_seconds)
        self._item_bag = {item: bag for bag, items in BAG_MEMBERS.items() for item in items}
        self._objects = {obj: {"zone": "source", "held_by": None, "claim": None}
                         for obj in (*BAG_MEMBERS, *self._item_bag)}
        self._members = {bag: set() for bag in BAG_MEMBERS}
        self._finished = set()
        self._active_bag = None
        self._activity = None
        self._events = []
        self._human_sequence = []

    def _object(self, object_id):
        _require(object_id in self._objects, "Unknown object")
        return self._objects[object_id]

    def _event(self, event_kind, **fields):
        self._events.append({"event": event_kind, **deepcopy(fields)})

    def _human_done(self, kind, **fields):
        event = {"kind": kind, **deepcopy(fields)}
        self._human_sequence.append(event)
        self._event("human_action_acknowledged", **event)

    def claim_transport(self, object_id, purpose, actor="robot"):
        """Reserve robot SupplyItem, ReturnItem-to-source or DeliverBag transport."""
        _require(actor == "robot", "Robot transport actions require the robot actor")
        obj = self._object(object_id)
        _require(obj["claim"] is None and obj["held_by"] is None, "Object already claimed or held")
        _require(not any(o["held_by"] == actor or (o["claim"] or {}).get("actor") == actor
                         for o in self._objects.values()), "Actor already holds/reserves an object")
        if purpose == "SupplyItem":
            _require(object_id in self._item_bag and not self._is_packed(object_id), "Supply requires an unpacked item")
            _require(obj["zone"] != "pack_station", "Item already supplied")
        elif purpose == "ReturnItem":
            _require(object_id in self._item_bag and not self._is_packed(object_id), "Return requires an unpacked item")
            _require(obj["zone"] == "pack_station", "Return requires an item released at the pack station")
        elif purpose == "DeliverBag":
            _require(object_id in self._finished and obj["zone"] == "completed_area", "Only released completed bags can be delivered")
        else:
            raise WorkflowError("Unknown transport purpose")
        obj["claim"] = {"actor": actor, "purpose": purpose}
        self._event("transport_claimed", object_id=object_id, actor=actor, purpose=purpose)

    def supply_claim(self, item_id, actor="robot"):
        self.claim_transport(item_id, "SupplyItem", actor)

    def return_item_claim(self, item_id, actor="robot"):
        self.claim_transport(item_id, "ReturnItem", actor)

    def deliver_claim(self, bag_id, actor="robot"):
        self.claim_transport(bag_id, "DeliverBag", actor)

    def ack_grasp(self, object_id, actor, native_evidence):
        obj = self._object(object_id)
        _require(obj["claim"] is not None and obj["claim"]["actor"] == actor and obj["held_by"] is None,
                 "Matching exclusive claim required before grasp")
        _evidence(native_evidence, {"object_id": object_id, "actor": actor}, ("grasp_verified",))
        if obj["claim"]["purpose"] == "DeliverBag":
            self._check_contents(object_id, native_evidence)
        obj["held_by"], obj["zone"] = actor, None
        self._event("grasp_acknowledged", object_id=object_id, actor=actor)

    def ack_release(self, object_id, actor, zone, native_evidence):
        obj = self._object(object_id)
        _require(obj["held_by"] == actor and obj["claim"] is not None, "Object must actually be held")
        purpose = obj["claim"]["purpose"]
        expected_zone = {"SupplyItem": "pack_station", "ReturnItem": "source", "DeliverBag": "entrance"}.get(purpose)
        _require(zone == expected_zone, "Wrong transport release region; human work has explicit commit methods")
        _evidence(native_evidence, {"object_id": object_id, "actor": actor, "zone": zone}, ("released", "supported"))
        if purpose == "DeliverBag":
            self._check_contents(object_id, native_evidence)
        obj.update(zone=zone, held_by=None, claim=None)
        self._event("transport_release_acknowledged", object_id=object_id, actor=actor, zone=zone, purpose=purpose)

    def _is_packed(self, item_id):
        return any(item_id in members for members in self._members.values())

    def _check_contents(self, bag_id, native_evidence):
        members = native_evidence.get("committed_member_ids")
        _require(isinstance(members, list) and len(members) == len(set(members))
                 and set(members) == set(BAG_MEMBERS[bag_id]) == self._members[bag_id]
                 and native_evidence.get("contents_retained") is True,
                 "Current committed contents must be retained and exact")

    def start_select(self, bag_id, native_evidence):
        """Reserve the staged bag for the human's actual SelectBag motion."""
        _require(self._activity is None and self._active_bag is None, "Human already has an active bag/work action")
        _require(not any(o["held_by"] == "human" or (o["claim"] or {}).get("actor") == "human"
                         for o in self._objects.values()), "Human hands/claim must be free")
        next_bag = next((b for b in self._priority if b not in self._finished), None)
        _require(bag_id == next_bag, "SelectBag must follow the private bag priority")
        bag = self._object(bag_id)
        _require(bag["zone"] in {"source", "pack_station"} and bag["held_by"] is None and bag["claim"] is None,
                 "Bag must be released and available in nearby staging/work region")
        _evidence(native_evidence, {"bag_id": bag_id}, ("work_pose_valid", "selection_started_observed"))
        bag["claim"] = {"actor": "human", "purpose": "SelectBag"}
        self._activity = {"kind": "SelectBag", "bag_id": bag_id, "elapsed": 0.0}
        self._event("human_work_started", kind="SelectBag", bag_id=bag_id)

    def select_bag(self, bag_id, native_evidence):
        """Commit SelectBag only after native human grasp and station release."""
        work = self._activity
        _require(work is not None and work["kind"] == "SelectBag" and work["bag_id"] == bag_id,
                 "Matching SelectBag work required")
        bag = self._objects[bag_id]
        _require(bag["held_by"] == "human", "Native human bag grasp must be acknowledged")
        _evidence(native_evidence, {"object_id": bag_id, "actor": "human", "zone": "pack_station"},
                  ("released", "supported", "work_pose_valid"))
        bag.update(zone="pack_station", held_by=None, claim=None)
        self._active_bag = bag_id
        self._activity = None
        self._human_done("SelectBag", bag_id=bag_id)

    def available_for_human(self):
        """Runner-only current availability, never a hidden fixed next-item order."""
        if self._active_bag is None or self._activity is not None:
            return []
        return sorted(item for item in BAG_MEMBERS[self._active_bag]
                      if not self._is_packed(item) and self._objects[item]["zone"] == "pack_station"
                      and self._objects[item]["held_by"] is None and self._objects[item]["claim"] is None)

    def start_pack(self, item_id, native_evidence):
        _require(item_id in self.available_for_human(), "Need an appropriate already released available item")
        bag_id = self._active_bag
        _evidence(native_evidence, {"item_id": item_id, "bag_id": bag_id},
                  ("item_released_at_station", "bag_released_at_station", "work_pose_valid", "packing_started_observed"))
        _require(not any(o["held_by"] == "human" or (o["claim"] or {}).get("actor") == "human"
                         for o in self._objects.values()), "Human hands/claim must be free")
        self._objects[item_id]["claim"] = {"actor": "human", "purpose": "PackItem"}
        self._activity = {"kind": "PackItem", "item_id": item_id, "bag_id": bag_id, "elapsed": 0.0}
        self._event("human_work_started", kind="PackItem", item_id=item_id, bag_id=bag_id)

    def tick(self, seconds):
        """Accumulate observed native simulation time; does not complete work."""
        dt = _seconds(seconds)
        if self._activity is not None:
            object_id = self._activity.get("item_id", self._activity["bag_id"])
            _require(self._objects[object_id]["held_by"] == "human", "Human work time starts after acknowledged grasp")
            self._activity["elapsed"] += dt

    def commit_pack(self, item_id, bag_id, native_evidence):
        work = self._activity
        _require(work is not None and work["kind"] == "PackItem" and work["item_id"] == item_id
                 and work["bag_id"] == bag_id and self._item_bag.get(item_id) == bag_id,
                 "Correct current item/bag work required")
        _require(work["elapsed"] + 1e-9 >= self.pack_seconds, "Packing work duration not reached")
        _require(self._objects[item_id]["held_by"] == "human", "Human grasp acknowledgement required")
        _evidence(native_evidence, {"item_id": item_id, "bag_id": bag_id},
                  ("packing_motion_verified", "human_release_verified", "bag_released_at_station", "work_pose_valid"))
        self._members[bag_id].add(item_id)
        self._objects[item_id].update(zone="committed_membership", held_by=None, claim=None)
        self._activity = None
        self._human_done("PackItem", item_id=item_id, bag_id=bag_id)
        # Native visual hiding is permitted only after this explicit commit.

    def start_finish(self, bag_id, native_evidence):
        _require(self._active_bag == bag_id and self._activity is None, "Need idle active bag")
        _require(self._members[bag_id] == set(BAG_MEMBERS[bag_id]), "All three items must be committed")
        bag = self._objects[bag_id]
        _require(bag["zone"] == "pack_station" and bag["held_by"] is None and bag["claim"] is None,
                 "Finish requires released work-station bag")
        _require(not any(o["held_by"] == "human" or (o["claim"] or {}).get("actor") == "human"
                         for o in self._objects.values()), "Human hands/claim must be free")
        _evidence(native_evidence, {"bag_id": bag_id}, ("work_pose_valid", "finish_started_observed"))
        bag["claim"] = {"actor": "human", "purpose": "FinishBag"}
        self._activity = {"kind": "FinishBag", "bag_id": bag_id, "elapsed": 0.0}
        self._event("human_work_started", kind="FinishBag", bag_id=bag_id)

    def finish_bag(self, bag_id, native_evidence):
        work = self._activity
        _require(work is not None and work["kind"] == "FinishBag" and work["bag_id"] == bag_id,
                 "Matching FinishBag work required")
        _require(work["elapsed"] + 1e-9 >= self.finish_seconds, "Finish duration not reached")
        _require(self._objects[bag_id]["held_by"] == "human", "Human bag grasp acknowledgement required")
        _evidence(native_evidence, {"object_id": bag_id, "actor": "human", "zone": "completed_area"},
                  ("released", "supported"))
        self._check_contents(bag_id, native_evidence)
        self._objects[bag_id].update(zone="completed_area", held_by=None, claim=None)
        self._finished.add(bag_id)
        self._active_bag, self._activity = None, None
        self._human_done("FinishBag", bag_id=bag_id)

    def observe_wait(self, seconds, reason, native_evidence):
        """Record actual observed idle human wait, not inferred policy-list delay."""
        dt = _seconds(seconds)
        _require(self._activity is None, "Active work is not idle WAIT")
        _require(reason in {"bag_unavailable", "no_appropriate_released_item", "work_pose_unavailable"}, "Unknown wait reason")
        _evidence(native_evidence, {}, ("wait_observed",))
        if reason == "work_pose_unavailable":
            _require(native_evidence.get("work_pose_unavailable") is True, "Observed pose blockage required")
        else:
            suggestion = self.private_next_step()
            _require(suggestion.get("kind") == "Wait" and suggestion.get("reason") == reason,
                     "WAIT reason must match a current blocking condition")
        ticks = native_evidence.get("native_ticks")
        _require(type(ticks) is int and ticks > 0, "Observed native tick count required")
        self._human_done("Wait", seconds=dt, reason=reason, native_ticks=ticks)

    def private_next_step(self):
        """Runner-only suggestion; querying it executes/logs nothing."""
        if self._activity is not None:
            return {key: value for key, value in self._activity.items() if key != "elapsed"} | {"in_progress": True}
        if self._active_bag is None:
            bag = next((b for b in self._priority if b not in self._finished), None)
            if bag is None:
                return {"control": "all_human_bags_finished"}
            obj = self._objects[bag]
            if obj["zone"] not in {"source", "pack_station"} or obj["claim"] is not None or obj["held_by"] is not None:
                return {"kind": "Wait", "reason": "bag_unavailable", "private_bag_id": bag}
            return {"kind": "SelectBag", "bag_id": bag}
        bag = self._active_bag
        if self._members[bag] == set(BAG_MEMBERS[bag]):
            return {"kind": "FinishBag", "bag_id": bag}
        available = self.available_for_human()
        if available:
            return {"kind": "PackItem", "item_id": available[0], "bag_id": bag}
        return {"kind": "Wait", "reason": "no_appropriate_released_item"}

    def current_progress(self):
        """Privileged runner/evaluator facts, not a VLM observation payload."""
        return {"committed_counts": {bag: len(items) for bag, items in self._members.items()},
                "finished_bags": sorted(self._finished),
                "delivered_bags": sorted(b for b in self._finished if self._objects[b]["zone"] == "entrance"),
                "both_hands_empty": all(o["held_by"] is None for o in self._objects.values()),
                "complete": len(self._finished) == 4 and all(self._objects[b]["zone"] == "entrance" for b in BAG_MEMBERS)
                and all(o["held_by"] is None and o["claim"] is None for o in self._objects.values())
                and self._activity is None}

    def public_facts(self, visible_object_ids=(), human_visible=False):
        """Only currently visible ordinary facts; no policy, readiness or contents.

        Visibility is attested by the camera adapter.  This is not an occlusion
        detector.  Packed/hidden items are never listed as visible bag contents.
        """
        visible = set(visible_object_ids)
        _require(visible <= set(self._objects), "Unknown visible object")
        objects = [{"object_id": obj_id, "zone": obj["zone"], "held_by": obj["held_by"]}
                   for obj_id, obj in sorted(self._objects.items())
                   if obj_id in visible and obj["zone"] != "committed_membership"]
        activity = None
        if human_visible and self._activity is not None:
            activity = {key: value for key, value in self._activity.items() if key != "elapsed"}
        elif human_visible and self._active_bag is not None:
            activity = {"kind": "at_selected_bag", "bag_id": self._active_bag}
        return {"visible_objects": objects, "observed_human_activity": activity}

    def private_audit_log(self):
        return {"selected_private_policy": self._policy,
                "actual_human_sequence": deepcopy(self._human_sequence), "events": deepcopy(self._events)}
