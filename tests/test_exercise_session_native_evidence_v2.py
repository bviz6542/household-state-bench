"""Explicit fake-world CPU boundaries, never native execution evidence."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from household_state_bench.exercise_session_native_evidence_v2 import (
    NativeSessionEvidenceError, NativeSessionFlowBridge,
)
from household_state_bench.exercise_session_workflow_v2 import (
    FINAL, HOME, ITEMS, STAGING, ExerciseSessionWorkflowV2,
)


IDS = {key: 300+i for i, key in enumerate(ITEMS)}


class FakeWorld:
    def __init__(self):
        self.tick, self.seconds = 3, .3
        self.sim = SimpleNamespace(get_world_time=lambda: self.seconds)
        self.managers = {i: SimpleNamespace(is_grasped=False, snap_idx=None) for i in (0, 1)}
        self.items = {k: SimpleNamespace(object_id=IDS[k], translation=[i*2., 0., 0.])
                      for i, k in enumerate(ITEMS)}
        self.layout = {"destinations": {}}
        self.supports = {}
        for i, key in enumerate(ITEMS):
            for zone, z in ((HOME[key], 0.), (STAGING[key], 2.), (FINAL[key], 4.)):
                self.layout["destinations"].setdefault(zone, {})[key] = {"position": [i*2., 0., z]}
                self.supports[(key, zone)] = True

    def grasp(self, uid):
        return self.managers[uid]

    def holder(self, key):
        held = [actor for uid, actor in ((0, "robot"), (1, "human"))
                if self.managers[uid].is_grasped and self.managers[uid].snap_idx == IDS[key]]
        if len(held) > 1:
            raise RuntimeError("Duplicate native holder")
        return held[0] if held else None

    def supported(self, key, zone):
        return dict(verified=self.supports[(key, zone)], zone=zone, rays=[dict(cpu_fixture=True)])

    def hands_empty(self):
        return all(not x.is_grasped for x in self.managers.values())


def legacy_grasp(actor, key):
    return dict(actor=actor, object_id=key, same_native_id=True,
                grasp_verified=True, hand_fit_verified=True)


def legacy_release(actor, key, zone):
    return dict(actor=actor, object_id=key, zone=zone, same_native_id=True,
                released=True, supported=True, hand_empty=True, route_verified=True)


def setup_claim(actor="robot", key="barbell", hand_callback=None):
    world = FakeWorld()
    workflow = ExerciseSessionWorkflowV2(native_ids=IDS)
    bridge = NativeSessionFlowBridge(workflow, world,
        lambda: {"human": None, "robot": None}, hand_fit_callback=hand_callback)
    zone = bridge.claim_transport(actor, "SUPPLY_ITEM", key)
    manager = world.grasp(0 if actor == "robot" else 1)
    manager.is_grasped, manager.snap_idx = True, IDS[key]
    return world, workflow, bridge, manager, zone


class NativeEvidenceBridgeTest(unittest.TestCase):
    def test_grasp_enriches_exact_id_and_preserves_bilateral_upstream_fit_scope(self):
        # No actor EE/COM API exists on this fixture. A verified bilateral FK
        # attestation must not be replaced by a new EE-to-COM distance gate.
        callback = lambda actor, key, _old: dict(hand_fit_verified=True,
            source="current_retarger_bilateral_row", actor=actor, object_id=key, native_id=IDS[key])
        for actor in ("human", "robot"):
            world, flow, bridge, manager, zone = setup_claim(actor, hand_callback=callback)
            bridge.ack_grasp(actor, "barbell", legacy_grasp(actor, "barbell"))
            self.assertEqual(flow.private_audit()["objects"]["barbell"]["held_by"], actor)
            self.assertEqual(bridge.private_native_evidence()[-1]["native_id"], IDS["barbell"])
            self.assertIn("BILATERAL", bridge.private_native_evidence()[-1]["hand_fit_scope"])
            with self.assertRaises(AttributeError):
                getattr(bridge, "begin_deadlift")

    def test_wrong_actual_id_or_missing_hand_attestation_cannot_ack_grasp(self):
        for mode in ("wrong_snap", "wrong_legacy_id", "missing_hand_fit", "callback_denied", "callback_wrong_id_type"):
            with self.subTest(mode=mode):
                callback = (lambda *_args: dict(hand_fit_verified=False, source="failed_row")) \
                    if mode == "callback_denied" else None
                if mode == "callback_wrong_id_type":
                    callback = lambda *_args: dict(hand_fit_verified=True, source="mistyped_ID", native_id=float(IDS["barbell"]))
                world, flow, bridge, manager, zone = setup_claim(hand_callback=callback)
                old = legacy_grasp("robot", "barbell")
                if mode == "wrong_snap":
                    manager.snap_idx = IDS["dumbbell"]
                if mode == "wrong_legacy_id":
                    old["native_id"] = IDS["dumbbell"]
                if mode == "missing_hand_fit":
                    old.pop("hand_fit_verified")
                before = flow.private_audit()["objects"]
                with self.assertRaises(NativeSessionEvidenceError):
                    bridge.ack_grasp("robot", "barbell", old)
                self.assertEqual(flow.private_audit()["objects"], before)

    def test_release_uses_current_target_support_and_exact_eight_centimetre_boundary(self):
        world, flow, bridge, manager, zone = setup_claim()
        bridge.ack_grasp("robot", "barbell", legacy_grasp("robot", "barbell"))
        manager.is_grasped, manager.snap_idx = False, None
        target = world.layout["destinations"][zone]["barbell"]["position"]
        world.items["barbell"].translation = [target[0]+.08, target[1], target[2]]
        bridge.ack_transport_release("robot", "barbell", zone, legacy_release("robot", "barbell", zone))
        obj = flow.private_audit()["objects"]["barbell"]
        self.assertEqual(obj["zone"], zone)
        self.assertIsNone(obj["held_by"])
        self.assertIsNone(obj["claim"])
        self.assertAlmostEqual(bridge.private_native_evidence()[-1]["membership"]["position_error_m"], .08)

    def test_bad_release_geometry_route_or_identity_never_commits_semantics(self):
        for mode in ("unsupported", "missing_target", "far_pose", "route_missing", "wrong_id", "still_held"):
            with self.subTest(mode=mode):
                world, flow, bridge, manager, zone = setup_claim()
                bridge.ack_grasp("robot", "barbell", legacy_grasp("robot", "barbell"))
                manager.is_grasped, manager.snap_idx = False, None
                world.items["barbell"].translation = list(world.layout["destinations"][zone]["barbell"]["position"])
                old = legacy_release("robot", "barbell", zone)
                if mode == "unsupported":
                    world.supports[("barbell", zone)] = False
                elif mode == "missing_target":
                    del world.layout["destinations"][zone]["barbell"]
                elif mode == "far_pose":
                    world.items["barbell"].translation[0] += .081
                elif mode == "route_missing":
                    old.pop("route_verified")
                elif mode == "wrong_id":
                    old["native_id"] = IDS["dumbbell"]
                elif mode == "still_held":
                    manager.is_grasped, manager.snap_idx = True, IDS["barbell"]
                before = flow.private_audit()["objects"]
                with self.assertRaises(NativeSessionEvidenceError):
                    bridge.ack_transport_release("robot", "barbell", zone, old)
                self.assertEqual(flow.private_audit()["objects"], before)

    def test_terminal_snapshot_rereads_geometry_without_latch_or_fake_work_completion(self):
        world = FakeWorld()
        flow = ExerciseSessionWorkflowV2(native_ids=IDS)
        bridge = NativeSessionFlowBridge(flow, world, lambda: {"human": None, "robot": None})
        for key, zone in FINAL.items():
            world.items[key].translation = list(world.layout["destinations"][zone][key]["position"])
        first = bridge.terminal_current_evidence()
        self.assertTrue(first["current_geometry_and_ownership_pass"])
        self.assertFalse(first["workflow_terminal"])
        self.assertFalse(first["current_native_terminal_pass"], "Geometry alone is not completed work")
        world.items["water_bottle"].translation[0] += .2
        second = bridge.terminal_current_evidence()
        self.assertFalse(second["objects"]["water_bottle"]["at_final_target"])
        self.assertFalse(second["current_geometry_and_ownership_pass"])
        world.items["water_bottle"].translation[0] -= .2
        world.supports[("water_bottle", FINAL["water_bottle"])] = False
        self.assertFalse(bridge.terminal_current_evidence()["objects"]["water_bottle"]["supported"])

    def test_terminal_requires_current_jobs_and_claims_instead_of_assuming_empty(self):
        world = FakeWorld()
        flow = ExerciseSessionWorkflowV2(native_ids=IDS)
        bridge = NativeSessionFlowBridge(flow, world)
        with self.assertRaises(NativeSessionEvidenceError) as caught:
            bridge.terminal_current_evidence()
        self.assertEqual(caught.exception.code, "NATIVE_JOB_STATE_UNAVAILABLE")
        busy = bridge.terminal_current_evidence(actor_jobs={"human": {"phase": "walk"}, "robot": None})
        self.assertFalse(busy["no_pending_jobs"])
        flow.claim_transport("robot", "SUPPLY_ITEM", "dumbbell")
        pending = bridge.terminal_current_evidence(actor_jobs={"human": None, "robot": None})
        self.assertFalse(pending["no_pending_claims_or_use_leases"])
        self.assertFalse(pending["no_pending_jobs"])


if __name__ == "__main__":
    unittest.main()
