"""Task-owned readback bridge from legacy primitives to the v2 workflow.

No native import, simulator construction, motion or ACK synthesis occurs here.
The supplied world is queried at its current paused state. Hand fit remains an
explicit upstream primitive/FK attestation: the bridge never replaces a valid
bilateral shaft fit with an unrelated EE-to-object-COM distance test.
"""
from copy import deepcopy
import math
import operator

from .exercise_session_workflow_v2 import FINAL


POSITION_TOLERANCE_M = .08
ACTOR_UID = {"robot": 0, "human": 1}


class NativeSessionEvidenceError(RuntimeError):
    """A physical/readback integration error, not a model semantic rejection."""
    def __init__(self, message, code="NATIVE_EVIDENCE_MISMATCH"):
        super().__init__(message)
        self.code = code


def require(value, message, code="NATIVE_EVIDENCE_MISMATCH"):
    if not value:
        raise NativeSessionEvidenceError(message, code)


def native_id(value):
    require(not isinstance(value, bool), "Boolean is not a native object ID")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise NativeSessionEvidenceError("Integer native object ID required") from error
    require(result >= 0, "Nonnegative native object ID required")
    return result


def xyz(value, name):
    try:
        result = [float(x) for x in value]
    except (TypeError, ValueError, OverflowError) as error:
        raise NativeSessionEvidenceError(name + " requires three finite coordinates") from error
    require(len(result) == 3 and all(math.isfinite(x) for x in result),
            name + " requires three finite coordinates")
    return result


class NativeSessionFlowBridge:
    """Delegate semantic methods, enriching only measured native ACK fields.

    ``actor_jobs_callback()`` returns exactly ``{'human': job_or_None,
    'robot': job_or_None}`` from the current controller. It is required for a
    terminal snapshot unless the same dictionary is supplied to that method.

    Optional ``hand_fit_callback(actor, key, legacy_evidence)`` returns an
    authoritative upstream record with ``hand_fit_verified=True`` and a
    nonempty ``source`` label/path. It may name ``actor/object_id/native_id``;
    if present those identities must agree. The callback does not excuse a
    false/missing legacy hand-fit assertion. Without it, the legacy True value
    is explicitly recorded as an un-recomputed upstream attestation.
    """
    def __init__(self, workflow, world, actor_jobs_callback=None, *, hand_fit_callback=None):
        self.workflow = workflow
        self.world = world
        self.actor_jobs_callback = actor_jobs_callback
        self.hand_fit_callback = hand_fit_callback
        self._receipts = []

    def __getattr__(self, name):
        return getattr(self.workflow, name)

    def private_native_evidence(self):
        """Readback provenance for raw audit only; never a model input."""
        return deepcopy(self._receipts)

    def _item(self, key):
        require(key in self.world.items, "Native item registry has no " + str(key))
        item = self.world.items[key]
        return item, native_id(item.object_id)

    def _legacy(self, evidence, actor, key, flags, zone=None):
        require(actor in ACTOR_UID, "Unknown actor")
        require(isinstance(evidence, dict), "Legacy named evidence required")
        identity = {"actor": actor, "object_id": key}
        if zone is not None:
            identity["zone"] = zone
        require(all(evidence.get(k) == v for k, v in identity.items()),
                "Legacy evidence identity mismatch")
        require(all(evidence.get(k) is True for k in flags),
                "Missing or false legacy attestations: " + ", ".join(flags))
        _, actual_id = self._item(key)
        if "native_id" in evidence:
            require(native_id(evidence["native_id"]) == actual_id, "Legacy native ID differs from current item")
        return deepcopy(evidence), actual_id

    def _position_membership(self, key, zone):
        item, actual_id = self._item(key)
        try:
            target = self.world.layout["destinations"][zone][key]["position"]
        except (KeyError, TypeError) as error:
            raise NativeSessionEvidenceError("Missing declared body-pose target for " + str((zone, key)),
                                             "MISSING_NATIVE_TARGET") from error
        expected = xyz(target, "Declared body target")
        actual = xyz(item.translation, "Actual body translation")
        distance = math.sqrt(sum((a-b)**2 for a, b in zip(actual, expected)))
        return dict(native_id=actual_id, actual_position=actual, expected_position=expected,
                    position_error_m=distance, declared_tolerance_m=POSITION_TOLERANCE_M,
                    at_declared_target=distance <= POSITION_TOLERANCE_M,
                    rotation_not_checked_here=True)

    def ack_grasp(self, actor, key, legacy_evidence):
        evidence, actual_id = self._legacy(legacy_evidence, actor, key,
            ("same_native_id", "grasp_verified", "hand_fit_verified"))
        manager = self.world.grasp(ACTOR_UID[actor])
        require(bool(manager.is_grasped) and native_id(manager.snap_idx) == actual_id,
                "Current native grasp manager does not hold the exact requested item")
        require(self.world.holder(key) == actor, "Current native holder disagrees with named actor")
        hand_scope = "UPSTREAM_LEGACY_ADAPTER_ATTESTATION_NOT_RECOMPUTED"
        hand_record = None
        if self.hand_fit_callback is not None:
            hand_record = self.hand_fit_callback(actor, key, deepcopy(legacy_evidence))
            require(isinstance(hand_record, dict) and hand_record.get("hand_fit_verified") is True and
                    isinstance(hand_record.get("source"), str) and hand_record["source"].strip(),
                    "Authoritative hand-fit callback did not attest a verified source")
            for field, expected in (("actor", actor), ("object_id", key), ("native_id", actual_id)):
                if field in hand_record:
                    value = native_id(hand_record[field]) if field == "native_id" else hand_record[field]
                    require(value == expected, "Hand-fit source identity mismatch")
            hand_scope = "AUTHORITATIVE_UPSTREAM_FK_OR_BILATERAL_ROW_NOT_COM_DISTANCE"
        evidence.update(native_id=actual_id)
        # Every boolean above was already supplied or checked from real GM state.
        # No new hand-fit True is invented and no COM fit threshold is introduced.
        result = self.workflow.ack_grasp(actor, key, evidence)
        self._receipts.append(dict(event="native_grasp_ack_enriched", actor=actor, object_id=key,
            native_id=actual_id, manager_snap_idx=native_id(manager.snap_idx), actual_holder=actor,
            hand_fit_scope=hand_scope, upstream_hand_fit=deepcopy(hand_record)))
        return result

    def ack_transport_release(self, actor, key, zone, legacy_evidence):
        evidence, actual_id = self._legacy(legacy_evidence, actor, key,
            ("same_native_id", "released", "supported", "hand_empty", "route_verified"), zone=zone)
        if "at_declared_target" in evidence:
            require(evidence["at_declared_target"] is True, "False upstream target-membership assertion")
        manager = self.world.grasp(ACTOR_UID[actor])
        require(not bool(manager.is_grasped), "Named actor is still grasping at release ACK")
        require(self.world.holder(key) is None, "Released item is still natively held")
        support = self.world.supported(key, zone)
        require(isinstance(support, dict) and support.get("verified") is True,
                "Current native support is not verified", "UNSUPPORTED_NATIVE_RELEASE")
        membership = self._position_membership(key, zone)
        require(membership["at_declared_target"], "Current body pose is outside the declared8cm target",
                "NATIVE_TARGET_MISMATCH")
        evidence.update(native_id=actual_id, at_declared_target=True)
        result = self.workflow.ack_transport_release(actor, key, zone, evidence)
        self._receipts.append(dict(event="native_transport_release_ack_enriched", actor=actor,
            object_id=key, zone=zone, native_id=actual_id, membership=membership,
            current_support=deepcopy(support), route_verified_scope="UPSTREAM_NAMED_ACTOR_ROUTE_ATTESTATION"))
        return result

    def terminal_current_evidence(self, final_zones=None, actor_jobs=None):
        """Read fresh current geometry and controller state, without a goal latch.

        Ordinary wrong positions/supports produce False evidence rows. Missing
        targets, ID conflicts or unavailable current jobs are integration errors.
        This method does not assert full task success from geometry alone.
        """
        final_zones = dict(FINAL if final_zones is None else final_zones)
        audit = self.workflow.private_audit()
        require(set(final_zones) == set(audit["objects"]), "Final target map must cover every task object")
        if actor_jobs is None:
            require(self.actor_jobs_callback is not None, "Current actor jobs unavailable; refusing to guess empty",
                    "NATIVE_JOB_STATE_UNAVAILABLE")
            actor_jobs = self.actor_jobs_callback()
        require(isinstance(actor_jobs, dict) and set(actor_jobs) == set(ACTOR_UID),
                "Current human and robot job records required")
        start_tick = native_id(self.world.tick)
        start_time = float(self.world.sim.get_world_time())
        require(math.isfinite(start_time), "Current native time is nonfinite")
        rows = {}
        for key, zone in final_zones.items():
            membership = self._position_membership(key, zone)
            actual_id = membership["native_id"]
            expected_id = audit["objects"][key].get("native_id")
            require(expected_id is None or native_id(expected_id) == actual_id,
                    "Current native ID differs from workflow-bound item")
            holder = self.world.holder(key)
            support = self.world.supported(key, zone)
            require(isinstance(support, dict), "Current support measurement record required")
            rows[key] = dict(native_id=actual_id, released=holder is None,
                held_by=holder, supported=support.get("verified") is True,
                at_final_target=membership["at_declared_target"], membership=membership,
                support_evidence=deepcopy(support))
        require(len({x["native_id"] for x in rows.values()}) == len(rows),
                "Two logical task props alias one native body")
        managers_empty = all(not bool(self.world.grasp(uid).is_grasped) for uid in ACTOR_UID.values())
        require(bool(self.world.hands_empty()) == managers_empty, "Native empty-hands helpers disagree")
        no_claims = all(o["claim"] is None and o["use_lease"] is None and o["held_by"] is None
                        for o in audit["objects"].values())
        no_jobs = all(job is None for job in actor_jobs.values()) and audit.get("work") is None and \
            audit.get("recovery") is None and no_claims
        end_time = float(self.world.sim.get_world_time())
        require(self.world.tick == start_tick and math.isfinite(end_time) and abs(end_time-start_time) <= 1e-9,
                "Native state advanced while terminal snapshot was read")
        geometry_pass = managers_empty and no_jobs and all(
            x["released"] and x["supported"] and x["at_final_target"] for x in rows.values())
        workflow_terminal = bool(self.workflow.terminal())
        return dict(current_native_state=True, control_tick=start_tick, native_seconds=start_time,
            both_hands_empty=managers_empty, no_pending_jobs=no_jobs, no_pending_claims_or_use_leases=no_claims,
            objects=rows, current_geometry_and_ownership_pass=bool(geometry_pass),
            workflow_terminal=workflow_terminal,
            current_native_terminal_pass=bool(geometry_pass and workflow_terminal),
            current_state_not_ever_latch=True, force_or_contact_physics_verified=False)
