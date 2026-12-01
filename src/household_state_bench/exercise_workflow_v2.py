"""V2 authored operational FSM. Mapping attestations are not FRAME_BOUND, semantic grip or force-contact evidence."""
from copy import deepcopy
import math


ITEMS = ("barbell", "yoga_block", "hand_towel")
SUPPLY = ("yoga_block", "hand_towel")
HOME = {"barbell": "equipment_storage", "yoga_block": "equipment_storage",
        "hand_towel": "linen_home"}
FINAL = dict(HOME, hand_towel="used_towel_home")
PRIVATE_PRIORITIES = {"block_first": ("BlockStretch", "TowelWipe"),
                      "towel_first": ("TowelWipe", "BlockStretch"),
                      "available_first": ("BlockStretch", "TowelWipe")}
WORK_ITEM = {"BlockStretch": "yoga_block", "TowelWipe": "hand_towel"}


class ExerciseError(ValueError):
    pass


def need(value, message):
    if not value:
        raise ExerciseError(message)


def finite(value, name):
    need(type(value) in (int, float) and math.isfinite(value), name + " must be finite")
    return float(value)


def attest(evidence, expected, required):
    need(isinstance(evidence, dict), "Named native evidence is required")
    need(all(evidence.get(k) == v for k, v in expected.items()), "Wrong evidence identity")
    need(all(evidence.get(k) is True for k in required), "Missing measured evidence: " + ",".join(required))


def parse_action(text):
    """Complete static language; never masks by private priorities/readiness."""
    need(isinstance(text, str) and "\n" not in text.strip(), "Return one command")
    words = text.strip().split()
    if words == ["WAIT"]:
        return "WAIT", None
    need(len(words) == 2, "Expected action and object ID")
    name, key = words
    need((name == "SUPPLY_ITEM" and key in SUPPLY) or
         (name == "RETURN_ITEM" and key in ITEMS), "Unknown static action")
    return name, key


class ExerciseWorkflowV2:
    def __init__(self, private_policy="block_first"):
        need(private_policy in PRIVATE_PRIORITIES, "Unknown private policy")
        self._policy = private_policy
        self._objects = {key: {"zone": "lift_zone" if key == "barbell" else HOME[key],
                               "claim": None, "held_by": None, "used": False}
                         for key in ITEMS}
        self._work = None
        self._done = set()
        self._departed = False
        self._deadlift_samples = []
        self._events = []
        self.seconds = 0.

    def _event(self, kind, **fields):
        self._events.append(dict(event=kind, native_seconds=self.seconds, **fields))

    def advance_clock(self, seconds):
        seconds = finite(seconds, "time")
        need(seconds >= self.seconds, "Native clock cannot reverse")
        self.seconds = seconds

    def _item(self, key):
        need(key in self._objects, "Unknown object")
        return self._objects[key]

    def _free_actor(self, actor):
        need(actor in ("human", "robot"), "Unknown actor")
        need(not any(o["held_by"] == actor or (o["claim"] or {}).get("actor") == actor
                     for o in self._objects.values()), "Actor already holds/reserves a prop")

    def claim_transport(self, actor, action, key):
        need(action in ("SUPPLY_ITEM", "RETURN_ITEM"), "Transport action required")
        need(action != "SUPPLY_ITEM" or key in SUPPLY, "Bar is not a next-station supply")
        self._free_actor(actor)
        obj = self._item(key)
        need(obj["claim"] is None and obj["held_by"] is None, "Object already owned")
        if action == "SUPPLY_ITEM":
            need(not obj["used"] and obj["zone"] != "next_station", "Not an unused supply")
            target = "next_station"
        else:
            if key == "barbell":
                need("DeadliftSet" in self._done and self._departed,
                     "Bar return requires acknowledged final release AND departure")
            target = FINAL[key] if obj["used"] else HOME[key]
            need(obj["zone"] != target, "Already at destination")
        obj["claim"] = {"actor": actor, "purpose": action, "target": target}
        self._event("transport_claimed", actor=actor, object_id=key, action=action, target=target)
        return target

    def ack_grasp(self, actor, key, evidence):
        obj = self._item(key)
        need(obj["claim"] is not None and obj["claim"]["actor"] == actor and
             obj["held_by"] is None, "Matching exclusive claim required")
        attest(evidence, {"actor": actor, "object_id": key},
               ("same_native_id", "grasp_verified", "hand_fit_verified"))
        obj.update(held_by=actor, zone=None)
        self._event("grasp_ack", actor=actor, object_id=key)

    def ack_transport_release(self, actor, key, zone, evidence):
        obj = self._item(key)
        claim = obj["claim"]
        need(obj["held_by"] == actor and claim is not None and
             claim["actor"] == actor and claim["purpose"] in ("SUPPLY_ITEM", "RETURN_ITEM")
             and zone == claim["target"], "Wrong transport release")
        attest(evidence, {"actor": actor, "object_id": key, "zone": zone},
               ("same_native_id", "released", "supported", "hand_empty", "route_verified"))
        obj.update(zone=zone, claim=None, held_by=None)
        self._event("transport_release_ack", actor=actor, object_id=key, zone=zone)

    def begin_deadlift(self, evidence):
        need(self._work is None and "DeadliftSet" not in self._done, "Set already active/completed")
        self._free_actor("human")
        obj = self._item("barbell")
        need(obj["zone"] == "lift_zone" and obj["claim"] is None, "Bar must be released at lift zone")
        attest(evidence, {"actor": "human", "object_id": "barbell"},
               ("supported", "work_pose_verified", "authored_mapping_consistent"))
        obj["claim"] = {"actor": "human", "purpose": "DeadliftSet"}
        self._work = {"kind": "DeadliftSet", "item": "barbell"}
        self._event("work_started", actor="human", work="DeadliftSet")

    def record_deadlift_sample(self, source_index, source_seconds, phase, repetition, held, evidence):
        need(self._work is not None and self._work["kind"] == "DeadliftSet", "No active set")
        need(type(source_index) is int and 0 <= source_index <= 504, "Invalid source frame")
        source_seconds = finite(source_seconds, "source timestamp")
        need(abs(source_seconds - source_index / 30.) < 1e-8, "Original timeline changed")
        if self._deadlift_samples:
            need(source_index == self._deadlift_samples[-1]["source_index"] + 3,
                 "10Hz playback must preserve every declared third source frame")
        else:
            need(source_index == 0, "Record the initial motion state")
        need(type(held) is bool and type(repetition) is int, "Actual phase fields required")
        obj = self._item("barbell")
        attest(evidence, {"actor": "human", "object_id": "barbell", "source_index": source_index},
               ("native_pose_verified", "feet_verified", "authored_mapping_consistent"))
        if held:
            need(obj["held_by"] == "human", "Held phase needs same-ID native ownership")
            attest(evidence, {}, ("bilateral_grip_verified", "same_native_id"))
        elif obj["held_by"] == "human":
            need(phase == "release" and source_seconds >= 14.4666666666,
                 "A lowered/floor-pause bar is never a release")
            attest(evidence, {}, ("released", "supported", "hand_empty", "same_native_id"))
            obj.update(held_by=None, zone="lift_zone")
        self._deadlift_samples.append(dict(source_index=source_index, source_seconds=source_seconds,
                                          phase=phase, repetition=repetition, held=held))

    def commit_deadlift(self, evidence):
        need(self._work is not None and self._work["kind"] == "DeadliftSet", "No active set")
        need(len(self._deadlift_samples) == 169 and self._deadlift_samples[-1]["source_index"] == 504,
             "Complete original 16.8-second timeline required")
        for rep in (1, 2, 3):
            phases = {s["phase"] for s in self._deadlift_samples if s["repetition"] == rep}
            need({"lift", "standing_hold", "lower", "floor_hold"} <= phases, "Missing repetition phase")
        obj = self._item("barbell")
        need(obj["held_by"] is None and obj["zone"] == "lift_zone", "Final native bar release required")
        attest(evidence, {"actor": "human", "object_id": "barbell"},
               ("same_native_id", "released", "supported", "hand_empty", "all_samples_verified"))
        obj.update(claim=None, used=True)
        self._done.add("DeadliftSet")
        self._work = None
        self._event("work_committed", work="DeadliftSet", object_id="barbell")

    def ack_departure(self, evidence):
        need("DeadliftSet" in self._done and self._work is None, "Finish the set before departure")
        attest(evidence, {"actor": "human"},
               ("actual_locomotion", "outside_lift_zone", "at_next_station", "hands_empty"))
        self._departed = True
        self._event("departure_ack", actor="human")

    def begin_next_work(self, kind, evidence):
        need(kind in WORK_ITEM and kind not in self._done and self._work is None,
             "Invalid/finished/overlapping work")
        need(self._departed and "DeadliftSet" in self._done, "Next work follows release and departure")
        self._free_actor("human")
        key = WORK_ITEM[kind]
        obj = self._item(key)
        need(obj["zone"] == "next_station" and obj["claim"] is None and not obj["used"],
             "Required same prop has not arrived/released")
        attest(evidence, {"actor": "human", "object_id": key},
               ("supported", "reachable", "work_pose_verified"))
        obj["claim"] = {"actor": "human", "purpose": kind}
        self._work = {"kind": kind, "item": key}
        self._event("work_started", actor="human", work=kind, object_id=key)

    def commit_next_work(self, evidence):
        need(self._work is not None and self._work["kind"] in WORK_ITEM, "No next-station work")
        kind, key = self._work["kind"], self._work["item"]
        obj = self._item(key)
        if kind == "TowelWipe":
            need(obj["held_by"] == "human", "Actual towel grasp required")
        else:
            need(obj["held_by"] is None and obj["zone"] == "next_station", "Stretch block stays supported")
        attest(evidence, {"actor": "human", "object_id": key, "work": kind},
               ("motion_path_verified", "feet_verified", "same_native_id", "released", "supported", "hand_empty"))
        obj.update(claim=None, held_by=None, zone="next_station", used=True)
        self._done.add(kind)
        self._work = None
        self._event("work_committed", work=kind, object_id=key)

    def choose_private_work(self, distance_by_work=None):
        """A suggestion only; actual adapter work/ACK is still required."""
        if not self._departed or self._work is not None:
            return None
        priority = PRIVATE_PRIORITIES[self._policy]
        if self._policy == 'available_first':
            need(isinstance(distance_by_work, dict) and set(distance_by_work) == set(WORK_ITEM),
                 'Nearest-available policy requires current measured physical distances')
            need(all(finite(v, 'distance') >= 0 for v in distance_by_work.values()), 'Negative distance')
            priority = sorted(WORK_ITEM, key=lambda k: (distance_by_work[k], k))
        for work in priority:
            obj = self._item(WORK_ITEM[work])
            if work not in self._done and obj["zone"] == "next_station" and obj["claim"] is None:
                return work
        return None

    def observe_wait(self, actor, seconds, reason, evidence):
        need(actor in ("human", "robot") and isinstance(reason, str) and reason.strip(), "Observed reason required")
        duration = finite(seconds, "wait seconds")
        need(duration > 0, "Wait must advance actual native time")
        attest(evidence, {"actor": actor}, ("native_interval_observed",))
        self._event("wait_observed", actor=actor, duration_seconds=duration, reason=reason)

    def private_helpful_actions(self):
        """Offline diagnostic alternatives, NEVER supplied to the policy."""
        if any(o["held_by"] == "robot" or (o["claim"] or {}).get("actor") == "robot"
               for o in self._objects.values()):
            return ["WAIT"]
        result = []
        for key in SUPPLY:
            o = self._item(key)
            if not o["used"] and o["held_by"] is None and o["claim"] is None and o["zone"] != "next_station":
                result.append("SUPPLY_ITEM " + key)
        for key, o in self._objects.items():
            if o["used"] and o["held_by"] is None and o["claim"] is None and o["zone"] != FINAL[key]:
                if key != "barbell" or self._departed:
                    result.append("RETURN_ITEM " + key)
        return result or ["WAIT"]

    def public_facts(self, visible_ids=(), human_visible=False):
        need(set(visible_ids) <= set(ITEMS), "Unknown visible prop")
        rows = [{"object_id": key, "support": self._objects[key]["zone"],
                 "held_by": self._objects[key]["held_by"]} for key in sorted(set(visible_ids))]
        return {"current_objects": rows, "human_action": self._work["kind"]
                if human_visible and self._work is not None else None}

    def private_audit(self):
        return deepcopy({"objects": self._objects, "work": self._work, "completed": sorted(self._done),
                         "departed": self._departed, "samples": self._deadlift_samples, "events": self._events})

    def terminal(self):
        return self._done == {"DeadliftSet", "BlockStretch", "TowelWipe"} and self._departed and \
            self._work is None and all(o["zone"] == FINAL[key] and o["claim"] is None and
                                       o["held_by"] is None for key, o in self._objects.items())
