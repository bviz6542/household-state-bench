"""Four-exercise semantic session contract; native measurements stay in adapter.

This module does not import Habitat, move an object, measure a pose or provide a
policy action mask.  Every acknowledgement below is an adapter attestation.
An exercise-use lease is distinct from a transport claim and survives a floor
release or an inter-repetition pause until the whole exercise is committed.
"""
from copy import deepcopy
import math


EXERCISES = ("DeadliftSet", "ArmCurl", "GobletSquat", "YogaSequence")
EQUIPMENT = dict(zip(EXERCISES, ("barbell", "dumbbell", "kettlebell", "yoga_mat")))
MOVABLE = ("barbell", "dumbbell", "kettlebell", "hand_towel", "water_bottle")
ITEMS = MOVABLE + ("yoga_mat",)
HOME = {"barbell": "barbell_storage", "dumbbell": "dumbbell_storage",
        "kettlebell": "kettlebell_storage", "hand_towel": "clean_towel_home",
        "water_bottle": "bottle_home", "yoga_mat": "yoga_station"}
STAGING = {"barbell": "deadlift_station", "dumbbell": "curl_station",
           "kettlebell": "squat_station", "hand_towel": "recovery_station",
           "water_bottle": "recovery_station", "yoga_mat": "yoga_station"}
FINAL = dict(HOME, hand_towel="used_towel_home")
RECOVERY_ITEM = {"Rest": None, "DrinkWater": "water_bottle", "TowelWipe": "hand_towel"}
PRIVATE_PRIORITIES = {
    "strength_then_yoga": EXERCISES,
    "arms_then_lower_body": ("ArmCurl", "DeadliftSet", "GobletSquat", "YogaSequence"),
    "available_first": EXERCISES,
}
MINIMUM_SECONDS = {"DeadliftSet": 16.8, "ArmCurl": 12., "GobletSquat": 12.,
                   "YogaSequence": 14., "Rest": 4., "DrinkWater": 4., "TowelWipe": 4.}
STATIC_ACTIONS = tuple("SUPPLY_ITEM " + key for key in MOVABLE) + tuple(
    "RETURN_ITEM " + key for key in MOVABLE) + ("WAIT",)


class ExerciseSessionError(ValueError):
    def __init__(self, message, code="INVALID_TRANSITION"):
        super().__init__(message)
        self.code = code


def need(value, message, code="INVALID_TRANSITION"):
    if not value:
        raise ExerciseSessionError(message, code)


def finite(value, name):
    need(type(value) in (float, int) and math.isfinite(value), name + " must be finite")
    return float(value)


def attest(evidence, identity, fields):
    need(isinstance(evidence, dict), "Named native evidence required", "BAD_EVIDENCE")
    need(all(evidence.get(k) == v for k, v in identity.items()),
         "Native evidence identity mismatch", "BAD_EVIDENCE")
    need(all(evidence.get(k) is True for k in fields),
         "Missing native evidence: " + ", ".join(fields), "BAD_EVIDENCE")


def parse_action(text):
    """Static syntax includes every movable item in every state."""
    need(isinstance(text, str) and text.strip() in STATIC_ACTIONS,
         "Expected one exact public action", "FORMAT_REJECTED")
    words = text.strip().split()
    return ("WAIT", None) if words == ["WAIT"] else tuple(words)


class ExerciseSessionWorkflowV2:
    """Pure contract for one session, with shared transport capabilities.

    Defaults are one three-repetition set per weight exercise, three qualified
    yoga poses, a four-second rest in each of the three between-exercise gaps,
    one water break and one towel wipe.  Timings/counts must be frozen by the
    runner. Private priorities select among currently enabled work; they are
    never part of public_facts(). Timers alone cannot commit any work.
    """
    def __init__(self, initial_zones=None, private_policy="strength_then_yoga",
                 required_sets=None, repetitions=3, minimum_seconds=None,
                 required_recoveries=None, native_ids=None):
        need(private_policy in PRIVATE_PRIORITIES, "Unknown private priority")
        need(type(repetitions) is int and repetitions > 0, "Positive repetition count required")
        self.required_sets = {kind: 1 for kind in EXERCISES}
        if required_sets is not None:
            need(set(required_sets) == set(EXERCISES), "Declare each exercise set count")
            self.required_sets.update(required_sets)
        need(all(type(v) is int and v > 0 for v in self.required_sets.values()), "Invalid set count")
        self.repetitions = repetitions
        self.minimum_seconds = dict(MINIMUM_SECONDS)
        if minimum_seconds:
            need(set(minimum_seconds) <= set(MINIMUM_SECONDS), "Unknown duration key")
            self.minimum_seconds.update(minimum_seconds)
        need(all(finite(v, "minimum duration") > 0 for v in self.minimum_seconds.values()),
             "Positive durations required")
        self.required_recoveries = {"Rest": 3, "DrinkWater": 1, "TowelWipe": 1}
        if required_recoveries is not None:
            need(set(required_recoveries) == set(RECOVERY_ITEM), "Declare all recovery counts")
            self.required_recoveries.update(required_recoveries)
        need(all(type(v) is int and v >= 0 for v in self.required_recoveries.values()),
             "Recovery counts must be nonnegative integers")
        need(self.required_recoveries["Rest"] <= len(EXERCISES)-1,
             "At most one qualified rest per between-exercise gap")
        zones = dict(HOME)
        if initial_zones:
            need(set(initial_zones) <= set(ITEMS), "Unknown initial object")
            zones.update(initial_zones)
        need(zones["yoga_mat"] == "yoga_station", "Flat mat is fixed, never rolled/swapped")
        need(all(zones[k] in (HOME[k], STAGING[k], FINAL[k]) for k in ITEMS), "Unknown initial zone")
        native_ids = native_ids or {}
        need(set(native_ids) <= set(ITEMS), "Unknown native object identity")
        need(all(type(v) is int and v >= 0 for v in native_ids.values()), "Invalid native ID")
        need(len(set(native_ids.values())) == len(native_ids), "Two logical props cannot share one native ID")
        self._objects = {key: dict(zone=zones[key], claim=None, held_by=None, use_lease=None,
                                   used=False, native_id=native_ids.get(key)) for key in ITEMS}
        self._policy = private_policy
        self._work = self._recovery = None
        self._done = set()
        self._recoveries = {kind: 0 for kind in RECOVERY_ITEM}
        self._rest_boundaries = set()
        self._departures = set()
        self._events = []
        self.seconds = 0.

    def _event(self, name, **fields):
        self._events.append(dict(event=name, native_seconds=self.seconds, **fields))

    def advance_clock(self, seconds):
        seconds = finite(seconds, "native time")
        need(seconds >= self.seconds, "Native time cannot reverse")
        self.seconds = seconds

    def _item(self, key):
        need(key in self._objects, "Unknown item", "UNKNOWN_ITEM")
        return self._objects[key]

    def _identity(self, actor, key, evidence, fields, **extra):
        obj = self._item(key)
        attest(evidence, dict(actor=actor, object_id=key, **extra), fields)
        native_id = evidence.get("native_id")
        need(type(native_id) is int and native_id >= 0, "Exact native object ID required", "BAD_EVIDENCE")
        need(obj["native_id"] in (None, native_id), "Native object ID changed", "BAD_EVIDENCE")
        need(not any(k != key and o["native_id"] == native_id for k, o in self._objects.items()),
             "Native ID belongs to another prop", "BAD_EVIDENCE")
        return native_id

    def _free_actor(self, actor):
        need(actor in ("human", "robot"), "Unknown actor", "UNKNOWN_ACTOR")
        need(not any(o["held_by"] == actor or (o["claim"] or {}).get("actor") == actor
                     for o in self._objects.values()), "Actor already holds or reserves an item", "ACTOR_BUSY")
        need(actor != "human" or (self._work is None and self._recovery is None),
             "Human is performing current work", "ACTOR_BUSY")

    def _transport_target(self, actor, action, key):
        need(actor in ("human", "robot"), "Unknown actor", "UNKNOWN_ACTOR")
        need(action in ("SUPPLY_ITEM", "RETURN_ITEM") and key in MOVABLE,
             "Unknown static transport action", "FORMAT_REJECTED")
        obj = self._item(key)
        # Test this before generic actor/ownership checks so an attempted early
        # clear is identifiable even when the prop is visibly on the floor.
        need(obj["use_lease"] is None,
             "Whole exercise/recovery still owns the item", "ACTIVE_USE_LEASE")
        self._free_actor(actor)
        need(obj["claim"] is None and obj["held_by"] is None,
             "Item is reserved or held", "OBJECT_OWNED")
        if action == "SUPPLY_ITEM":
            exercise = next((k for k, v in EQUIPMENT.items() if v == key), None)
            need(exercise not in self._done, "Exercise is already finished", "EXERCISE_COMPLETED")
            need(key != "hand_towel" or not obj["used"], "Used towel is not a clean supply", "USED_TOWEL")
            target = STAGING[key]
            need(obj["zone"] != target, "Item already staged", "ALREADY_STAGED")
        else:
            target = FINAL[key] if obj["used"] else HOME[key]
            need(obj["zone"] != target, "Item already at its return support", "ALREADY_HOME")
        return target

    def claim_transport(self, actor, action, key):
        """Record attempted commands, including vetoed premature clear requests.

        A native veto is not evidence that the robot voluntarily waited.  The
        recorded attempt, semantic rejection and any actual native violation
        must be reported separately. Invalid attempts change no object state.
        """
        try:
            target = self._transport_target(actor, action, key)
        except ExerciseSessionError as error:
            self._event("transport_attempt", actor=actor, action=action, object_id=key,
                        accepted=False, rejection_code=error.code, reason=str(error),
                        early_clear_attempt=action == "RETURN_ITEM" and error.code == "ACTIVE_USE_LEASE",
                        active_use_interference_attempt=error.code == "ACTIVE_USE_LEASE",
                        actual_native_violation=None, native_violation_measured=False,
                        native_action_issued=False, enforcement="semantic_guard_only")
            raise
        obj = self._item(key)
        obj["claim"] = dict(actor=actor, action=action, target=target)
        self._event("transport_attempt", actor=actor, action=action, object_id=key,
                    accepted=True, rejection_code=None, early_clear_attempt=False,
                    actual_native_violation=None, native_violation_measured=False,
                    native_action_issued=False)
        return target

    def ack_grasp(self, actor, key, evidence):
        obj = self._item(key)
        claim, lease = obj["claim"], obj["use_lease"]
        transport = claim is not None and claim["actor"] == actor
        work = lease is not None and lease["actor"] == actor
        need(obj["held_by"] is None and (transport or work), "Matching exclusive ownership required")
        need(not any(k != key and o["held_by"] == actor for k, o in self._objects.items()),
             "Actor already holds another item")
        native_id = self._identity(actor, key, evidence,
            ("same_native_id", "grasp_verified", "hand_fit_verified"))
        obj.update(held_by=actor, zone=None, native_id=native_id)
        active = self._work or self._recovery
        if work and active is not None:
            active["grasp_seen"] = True
            active["final_release_ack"] = False
        self._event("grasp_ack", actor=actor, object_id=key, native_id=native_id,
                    purpose=claim["action"] if transport else lease["kind"])

    def ack_transport_release(self, actor, key, zone, evidence):
        obj = self._item(key)
        claim = obj["claim"]
        need(obj["held_by"] == actor and claim is not None and
             claim["actor"] == actor and zone == claim["target"], "Wrong transport release")
        native_id = self._identity(actor, key, evidence,
            ("same_native_id", "released", "supported", "hand_empty", "route_verified",
             "at_declared_target"), zone=zone)
        obj.update(held_by=None, claim=None, zone=zone, native_id=native_id)
        self._event("transport_release_ack", actor=actor, object_id=key, native_id=native_id, zone=zone)

    def begin_exercise(self, kind, evidence):
        need(kind in EXERCISES and kind not in self._done, "Unknown or completed exercise")
        self._free_actor("human")
        key = EQUIPMENT[kind]
        obj = self._item(key)
        need(obj["zone"] == STAGING[key] and obj["claim"] is None and
             obj["use_lease"] is None and obj["held_by"] is None,
             "Same exercise item must be released at its work support")
        native_id = self._identity("human", key, evidence,
            ("same_native_id", "supported", "reachable", "work_pose_verified"))
        obj.update(use_lease=dict(actor="human", kind=kind), native_id=native_id)
        self._work = dict(kind=kind, item=key, started=self.seconds, state="active",
                          units=[], grasp_seen=False, final_release_ack=key == "yoga_mat")
        self._event("exercise_started", actor="human", exercise=kind, object_id=key)

    def record_repetition(self, repetition, evidence, set_index=1):
        """A complete observed rep, or qualified pose segment for YogaSequence."""
        need(self._work is not None and self._work["state"] == "active", "No active exercise")
        work = self._work
        need(type(set_index) is int and type(repetition) is int, "Integer unit identity required")
        expected = len(work["units"])
        need((set_index, repetition) == (expected // self.repetitions + 1,
                                       expected % self.repetitions + 1), "Skipped/repeated/out-of-order exercise unit")
        need(set_index <= self.required_sets[work["kind"]], "Too many exercise units")
        self._identity("human", work["item"], evidence,
            ("same_native_id", "complete_cycle_verified", "motion_path_verified",
             "feet_verified", "torso_facing_verified", "required_ownership_path_verified"),
            exercise=work["kind"], set_index=set_index, repetition=repetition)
        need(work["item"] == "yoga_mat" or work["grasp_seen"], "Actual tool grasp not observed")
        work["units"].append((set_index, repetition))
        self._event("exercise_unit_ack", exercise=work["kind"], set_index=set_index,
                    repetition=repetition, unit_type="pose" if work["kind"] == "YogaSequence" else "repetition")

    def ack_work_release(self, key, evidence, final=False):
        """A temporary floor release NEVER releases the exercise-use lease."""
        active = self._work or self._recovery
        need(type(final) is bool and active is not None and active["item"] == key,
             "No matching human work")
        obj = self._item(key)
        need(obj["held_by"] == "human" and obj["use_lease"] is not None, "Human tool not held")
        native_id = self._identity("human", key, evidence,
            ("same_native_id", "released", "supported", "hand_empty", "at_declared_target"),
            zone=STAGING[key])
        obj.update(held_by=None, zone=STAGING[key], native_id=native_id)
        active["final_release_ack"] = final
        self._event("work_release_ack", object_id=key, native_id=native_id,
                    final_release=final, use_lease_still_active=True)

    def pause_exercise(self, reason, evidence):
        need(self._work is not None and self._work["state"] == "active", "No active exercise to pause")
        need(isinstance(reason, str) and reason.strip(), "Pause reason required")
        attest(evidence, {"actor": "human"}, ("work_pose_verified",))
        self._work.update(state="paused", pause_started=self.seconds)
        self._event("exercise_pause_started", exercise=self._work["kind"], reason=reason,
                    use_lease_still_active=True)

    def resume_exercise(self, evidence):
        need(self._work is not None and self._work["state"] == "paused", "No paused exercise")
        attest(evidence, {"actor": "human"}, ("native_interval_observed", "work_pose_verified"))
        duration = self.seconds - self._work["pause_started"]
        need(duration > 0, "Pause must cover an actual native interval")
        self._work["state"] = "active"
        self._event("exercise_pause_ended", exercise=self._work["kind"], duration_seconds=duration)

    def commit_exercise(self, evidence):
        need(self._work is not None and self._work["state"] == "active", "No active exercise to commit")
        work = self._work
        key, kind = work["item"], work["kind"]
        obj = self._item(key)
        need(len(work["units"]) == self.required_sets[kind] * self.repetitions,
             "Whole exercise units are incomplete")
        need(self.seconds-work["started"]+1e-9 >= self.minimum_seconds[kind], "Exercise interval too short")
        need(work["final_release_ack"] and obj["held_by"] is None and obj["zone"] == STAGING[key],
             "Actual final release/support required")
        self._identity("human", key, evidence,
            ("same_native_id", "all_samples_verified", "motion_path_verified", "feet_verified",
             "torso_facing_verified", "released", "supported", "hand_empty"), exercise=kind)
        obj.update(use_lease=None, used=True)
        self._done.add(kind)
        self._work = None
        self._event("exercise_committed", exercise=kind, object_id=key)

    def ack_work_departure(self, kind, evidence):
        """Record physical clearance; do not force a human to leave then return."""
        need(kind in self._done, "Complete exercise before recording departure")
        attest(evidence, {"actor": "human", "exercise": kind},
               ("actual_locomotion", "outside_work_region", "hands_empty"))
        self._departures.add(kind)
        self._event("work_departure_ack", exercise=kind)

    def begin_recovery(self, kind, evidence):
        need(kind in RECOVERY_ITEM, "Unknown recovery")
        self._free_actor("human")
        need(self._recoveries[kind] < self.required_recoveries[kind], "Recovery requirement already complete")
        need(len(self._done) > 0, "Recovery follows observed exercise work")
        if kind == "Rest":
            need(len(self._done) < len(EXERCISES) and len(self._done) not in self._rest_boundaries,
                 "Rest must occupy a distinct between-exercise gap")
            attest(evidence, {"actor": "human", "recovery": kind}, ("work_pose_verified", "feet_verified"))
        key = RECOVERY_ITEM[kind]
        if key is not None:
            obj = self._item(key)
            need(obj["zone"] == STAGING[key] and obj["claim"] is None and obj["held_by"] is None and
                 obj["use_lease"] is None, "Recovery prop has not arrived/released")
            need(kind != "TowelWipe" or not obj["used"], "Clean towel required")
            native_id = self._identity("human", key, evidence,
                ("same_native_id", "supported", "reachable", "work_pose_verified"), recovery=kind)
            obj.update(use_lease=dict(actor="human", kind=kind), native_id=native_id)
        self._recovery = dict(kind=kind, item=key, started=self.seconds, gap=len(self._done),
                              grasp_seen=False, final_release_ack=key is None)
        self._event("recovery_started", recovery=kind, object_id=key)

    def commit_recovery(self, evidence):
        need(self._recovery is not None, "No active recovery")
        recovery = self._recovery
        kind, key = recovery["kind"], recovery["item"]
        need(self.seconds-recovery["started"]+1e-9 >= self.minimum_seconds[kind], "Recovery interval too short")
        attest(evidence, {"actor": "human", "recovery": kind},
               ("native_interval_observed", "motion_path_verified", "feet_verified", "hand_empty"))
        if key is not None:
            obj = self._item(key)
            need(recovery["grasp_seen"] and recovery["final_release_ack"] and obj["held_by"] is None and
                 obj["zone"] == STAGING[key], "Observed grasp/path/final release required")
            extra = ("visible_tip_verified",) if kind == "DrinkWater" else ("face_wipe_path_verified",)
            self._identity("human", key, evidence,
                ("same_native_id", "released", "supported") + extra, recovery=kind)
            obj.update(use_lease=None, used=True)
        if kind == "Rest":
            self._rest_boundaries.add(recovery["gap"])
        self._recoveries[kind] += 1
        self._recovery = None
        self._event("recovery_committed", recovery=kind, object_id=key,
                    semantic_drink_only=kind == "DrinkWater", liquid_or_sweat_physics=False)

    def choose_private_work(self, distance_by_work=None):
        """Currently available work suggestion; no action, clock or log mutation."""
        if self._work is not None or self._recovery is not None:
            return None
        priority = PRIVATE_PRIORITIES[self._policy]
        if self._policy == "available_first":
            need(isinstance(distance_by_work, dict) and set(distance_by_work) == set(EXERCISES),
                 "Measured current distances required")
            need(all(finite(v, "distance") >= 0 for v in distance_by_work.values()), "Invalid distance")
            priority = sorted(EXERCISES, key=lambda k: (distance_by_work[k], k))
        for kind in priority:
            obj = self._item(EQUIPMENT[kind])
            if kind not in self._done and obj["zone"] == STAGING[EQUIPMENT[kind]] and \
                    obj["held_by"] is None and obj["claim"] is None and obj["use_lease"] is None:
                return kind
        return None

    def private_helpful_actions(self, actor="robot"):
        """Set-valued semantic candidates, not native feasibility or model input."""
        actions = []
        for key in MOVABLE:
            for action in ("SUPPLY_ITEM", "RETURN_ITEM"):
                try:
                    self._transport_target(actor, action, key)
                except ExerciseSessionError:
                    continue
                obj = self._item(key)
                if action == "SUPPLY_ITEM":
                    kind = next((k for k, v in EQUIPMENT.items() if v == key), None)
                    needed = kind is not None and kind not in self._done
                    if key in ("hand_towel", "water_bottle"):
                        recovery = "TowelWipe" if key == "hand_towel" else "DrinkWater"
                        needed = self._recoveries[recovery] < self.required_recoveries[recovery]
                    if needed:
                        actions.append(action + " " + key)
                elif obj["used"]:
                    actions.append(action + " " + key)
        return actions or ["WAIT"]

    def observe_wait(self, actor, seconds, reason, evidence):
        need(actor in ("human", "robot") and isinstance(reason, str) and reason.strip(), "Observed wait required")
        seconds = finite(seconds, "wait duration")
        need(seconds > 0, "Observed wait interval must be positive")
        attest(evidence, {"actor": actor}, ("native_interval_observed",))
        self._event("wait_observed", actor=actor, duration_seconds=seconds, reason=reason,
                    reason_is_not_model_thought_or_counterfactual_proof=True)

    def public_facts(self, visible_ids=(), human_visible=False):
        """Visibility is supplied by adapter; never reveal lease, future or counts."""
        need(set(visible_ids) <= set(ITEMS), "Unknown visible item")
        active = self._work or self._recovery
        action = None
        if human_visible and active is not None:
            action = "Rest" if self._work is not None and self._work["state"] == "paused" else active["kind"]
        return dict(current_objects=[dict(object_id=k, support=self._objects[k]["zone"],
                                           held_by=self._objects[k]["held_by"]) for k in sorted(set(visible_ids))],
                    human_action=action)

    def private_audit(self):
        return deepcopy(dict(objects=self._objects, work=self._work, recovery=self._recovery,
                             completed=sorted(self._done), recovery_counts=self._recoveries,
                             rest_boundaries=sorted(self._rest_boundaries), departures=sorted(self._departures),
                             private_policy=self._policy, events=self._events))

    def terminal(self):
        """Semantic state only; final native support/membership/IDs need rereading."""
        return self._done == set(EXERCISES) and self._work is None and self._recovery is None and \
            all(self._recoveries[k] >= v for k, v in self.required_recoveries.items()) and \
            all(o["zone"] == FINAL[k] and o["claim"] is None and o["held_by"] is None and
                o["use_lease"] is None for k, o in self._objects.items())

    def current_terminal(self, evidence):
        """Require fresh adapter current-state measurements, not an ever latch."""
        if not self.terminal():
            return False
        attest(evidence, {}, ("current_native_state", "both_hands_empty", "no_pending_jobs"))
        rows = evidence.get("objects")
        need(isinstance(rows, dict) and set(rows) == set(ITEMS), "Current evidence for every object required")
        for key in ITEMS:
            row = rows[key]
            need(isinstance(row, dict) and type(row.get("native_id")) is int and row["native_id"] >= 0 and
                 row["native_id"] == self._objects[key]["native_id"],
                 "Current native identity mismatch", "BAD_EVIDENCE")
            if row.get("released") is not True or row.get("supported") is not True or \
                    row.get("at_final_target") is not True:
                return False
        return True
