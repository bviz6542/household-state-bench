"""Task-owned, model-free full exercise-session native controller.

The world and recorder are supplied by the explicit operator entrypoint. Import
does not construct Habitat, run a model or move anything. Old robot FK,
attachment and sampled bar sweeps are reused without editing their sources.
Private scheduling below is reference behaviour, never a policy action mask.
"""
import heapq
import json
import math

from .exercise_all_heading_runtime_v9 import ExerciseAllHeadingRuntimeV9
from .exercise_reference_v2 import (
    ExerciseReferenceV2, current_human_camera_target, human_held_pose_command,
    native_phase_fraction,
)
from .exercise_motion import Timeline, transform_points
from .exercise_session_native_evidence_v2 import NativeSessionFlowBridge
from .exercise_session_workflow_v2 import (
    EQUIPMENT, EXERCISES, FINAL, HOME, ITEMS, MOVABLE, PRIVATE_PRIORITIES,
    RECOVERY_ITEM, STAGING, ExerciseSessionWorkflowV2, ExerciseSessionError, parse_action,
)
from .exercise_session_recording_v2 import SessionRecorderV2
from .family_navigation import obstacle_waypoints, path_clear


class CurrentRouteBlocked(RuntimeError):
    """A currently occupied route; no physical command has been issued."""


ALLOCATION_NAMES = ("shared", "human_dumbbell", "human_all_transport")
BASKET_PHASES = ("basket_raise_clear", "basket_align_above", "basket_vertical_lower")


def basket_return_geometry(fixture):
    """Declared raised-hamper opening, separate from its enclosing solid AABB.

    The authored .46m fixture has physical inner walls at +/-.205m. The
    +/-.195m admitted opening keeps a1cm lateral margin. This is an explicit
    task geometry contract, subsequently checked against actual native bounds;
    it is not inferred from an outer box being empty.
    """
    position = [float(x) for x in fixture["pose"]["position"]]
    extent = [float(x) for x in fixture["extent_xz_m"]]
    bottom, rim = float(fixture["support_top_world_y_m"]), float(fixture["rim_top_world_y_m"])
    if len(position) != 3 or len(extent) != 2 or not all(math.isfinite(x) for x in position+extent+[bottom, rim]) or \
            any(abs(x-.46) > 1e-6 for x in extent) or not bottom < rim:
        raise ValueError("Pinned .46m raised hamper with finite opening/bottom/rim required")
    return dict(centre_world=position, inside_bottom_world_y=bottom, rim_top_world_y=rim,
        opening_min_xz=[position[0]-.195, position[2]-.195],
        opening_max_xz=[position[0]+.195, position[2]+.195],
        commanded_rim_clearance_m=.10, minimum_actual_horizontal_clearance_m=.005,
        bottom_contact_tolerance_m=.015, opening_scope="DECLARED_INNER_WALL_MINUS_ONE_CM_PATCH")


def assess_basket_bounds(low, high, geometry, phase, fixtures):
    """Sampled AABB admission, never continuous collision or force proof.

    ``fixtures`` contains all five current fixture world bounds. The hamper's
    outer box is exempted only for a footprint fully inside its declared open
    patch and above the inner bottom. Its side/rim walls are never exempted.
    """
    low, high = [float(v) for v in low], [float(v) for v in high]
    if phase not in BASKET_PHASES or len(low) != 3 or len(high) != 3 or \
            not all(math.isfinite(v) for v in low+high) or any(a > b for a, b in zip(low, high)):
        raise ValueError("Current finite object AABB and basket phase required")
    required_fixtures = {"barbell_rack", "equipment_rack", "refreshment_table", "ready_equipment_pad", "used_towel_basket"}
    if not isinstance(fixtures, dict) or set(fixtures) != required_fixtures:
        raise ValueError("Actual current bounds for exactly all five fixtures required")
    for key, bounds in fixtures.items():
        try:
            lo, hi = [float(x) for x in bounds["min_world"]], [float(x) for x in bounds["max_world"]]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Current named finite fixture AABB required: "+key) from error
        if len(lo) != 3 or len(hi) != 3 or not all(math.isfinite(x) for x in lo+hi) or any(a > b for a, b in zip(lo, hi)):
            raise ValueError("Current named finite ordered fixture AABB required: "+key)
    inside = all(low[axis] >= geometry["opening_min_xz"][i] and high[axis] <= geometry["opening_max_xz"][i]
        for i, axis in enumerate((0, 2)))
    clearance = low[1]-geometry["rim_top_world_y"]
    above = clearance >= geometry["minimum_actual_horizontal_clearance_m"]
    floor_ok = low[1] >= geometry["inside_bottom_world_y"]-geometry["bottom_contact_tolerance_m"]
    phase_ok = above if phase == "basket_align_above" else (inside and floor_ok if phase == "basket_vertical_lower" else True)
    collisions, exemptions = [], []
    for key, bounds in fixtures.items():
        lo, hi = bounds["min_world"], bounds["max_world"]
        intersects = all(high[axis] > float(lo[axis])+1e-7 and low[axis] < float(hi[axis])-1e-7 for axis in range(3))
        if not intersects:
            continue
        if key == "used_towel_basket" and inside and floor_ok:
            exemptions.append(dict(fixture_id=key, reason="FULL_FOOTPRINT_INSIDE_DECLARED_OPENING_ABOVE_INNER_BOTTOM"))
        else:
            collisions.append(key)
    return dict(accepted=bool(phase_ok and not collisions), min_world=low, max_world=high,
        whole_footprint_inside_opening=inside, actual_bottom_rim_clearance_m=clearance,
        actual_bottom_above_horizontal_clearance=above, above_inner_bottom=floor_ok,
        phase_condition_pass=bool(phase_ok), colliding_fixture_aabbs=collisions,
        declared_opening_exceptions=exemptions, phase=phase,
        sampled_kinematic_bounds_only=True, continuous_or_contact_force_validated=False)


def allocation_candidates(actions, actor, allocation):
    """Reference preference only; both actors retain the same capabilities.

    A reserved reference assignment filters a *scheduler*, not the transport
    grammar, native skill or workflow. Human assigned work can still be delayed
    by actual ownership/physical guards; these are not success guarantees.
    """
    if allocation not in ALLOCATION_NAMES or actor not in ("human", "robot"):
        raise ValueError("Explicit reference allocation and actor required")
    choices = list(actions)
    if allocation == "shared":
        return choices
    if allocation == "human_all_transport":
        return choices if actor == "human" else ["WAIT"]
    if actor == "human":
        preferred = [x for x in choices if x.endswith(" dumbbell")]
        return preferred or choices
    return [x for x in choices if not x.endswith(" dumbbell")] or ["WAIT"]


def pick_recovery(audit, required):
    """Currently eligible reference recovery, with no future public text."""
    completed = len(audit["completed"])
    if completed == 0:
        return None
    counts = audit["recovery_counts"]
    if completed < len(EXERCISES) and completed not in audit["rest_boundaries"] and counts["Rest"] < required["Rest"]:
        return "Rest"
    for kind in ("DrinkWater", "TowelWipe"):
        obj = audit["objects"][RECOVERY_ITEM[kind]]
        if counts[kind] < required[kind] and obj["zone"] == "recovery_station" and \
                obj["claim"] is None and obj["held_by"] is None and obj["use_lease"] is None:
            return kind
    return None


class _SessionRuntimeCoreV2(ExerciseAllHeadingRuntimeV9):
    """Shared-capability scripted runtime; HumanWorkMixin is injected below.

    ``world`` is an already constructed and explicitly validated
    ExerciseSessionWorldV2. ``allocation`` changes the reference scheduler only.
    It does not grant/remove an actor capability. Failed ACKs are fatal and
    preserved; no forced success, teleport, retry or replacement layout occurs.
    """
    def __init__(self, world, private_policy="strength_then_yoga", allocation="shared", max_seconds=600.):
        if allocation not in ALLOCATION_NAMES or not math.isfinite(float(max_seconds)) or max_seconds <= 0:
            raise ValueError("Explicit allocation and positive native bound required")
        self.w, self.allocation, self.max_seconds = world, allocation, float(max_seconds)
        initial = {key: world.session_candidate["objects"][key]["initial_zone"] for key in ITEMS}
        workflow = ExerciseSessionWorkflowV2(initial_zones=initial, private_policy=private_policy,
            native_ids={k: int(world.items[k].object_id) for k in ITEMS})
        self.robot_job = self.human_job = self.retarget = None
        self.flow = NativeSessionFlowBridge(workflow, world,
            lambda: {"human": self.human_job, "robot": self.robot_job}, hand_fit_callback=self._upstream_hand_fit)
        self.timeline = Timeline.load(world.repo/"assets/payloads/home_exercise_v1/motions/barbell_deadlift_positions.npz")
        self.protocol = json.loads((world.repo/"benchmark/scenarios/home_exercise_v2/inference_protocol.json").read_text(encoding="utf-8"))
        self.recorder = None
        self.human_state = "next"
        self.motion_rows, self.work_rows, self.transport_rows = [], [], []
        self.route_rows, self.prerequisite_rows = [], []
        self.robot_policy, self.qwen_client = "reference", None
        self.feedback, self.next_decision_tick = [], 0
        self.motion_start = self.last_bar_body = self.sample_name = None
        self._current_route_blocks = []
        self._current_manipulation_blocks = []
        self._last_hand_fit = {}
        self._completed_human_transports = []
        self._completed_robot_transports = []
        self._last_wait_tick = {}

    def _upstream_hand_fit(self, actor, key, legacy):
        record = self._last_hand_fit.get((actor, key))
        if record is None:
            # Work mixin owns qualified work hand fitting; its grasp call must
            # supply the strict fit row, rather than manufacture a True here.
            job = self.human_job if actor == "human" else self.robot_job
            for name in ("last_fit", "last_fit_row", "hand_fit_evidence"):
                row = (job or {}).get(name)
                if isinstance(row, dict) and row.get("native_pose_verified") is True:
                    return dict(hand_fit_verified=True, actor=actor, object_id=key,
                        native_id=int(self.w.items[key].object_id),
                        source="CURRENT_JOB_STRICT_NATIVE_FK_ROW:"+name, row=row)
            raise RuntimeError("Current grasp has no authoritative upstream hand-fit row: "+str((actor, key)))
        return record

    def _write_row(self, filename, row):
        with (self.w.out/filename).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")

    def _clock(self):
        return float(self.w.sim.get_world_time())

    def _bounds_row(self, key):
        lo, hi = self.w.world_bounds(key)
        return dict(min_world=[float(v) for v in lo], max_world=[float(v) for v in hi], object_id=key)

    def _route_obstacles(self, uid, *, dynamic=True):
        """Read current fixture/other-body geometry, no private future regions."""
        w, np = self.w, self.w.np
        boxes = [self._bounds_row(k) for k in w.fixture_keys]
        if not dynamic:
            return boxes
        other = 1-uid
        base = np.asarray(w.actor(other).base_pos, dtype=float)
        radius = .22 if other == 1 else .30
        boxes.append(dict(min_world=[float(base[0]-radius), float(base[1]), float(base[2]-radius)],
            max_world=[float(base[0]+radius), float(base[1]+2.), float(base[2]+radius)],
            object_id="current_other_actor", current_only=True))
        if uid == 0 and self.human_job is not None and self.human_job.get("kind") == "session_work":
            from .native_family_pose import _named_links, _link_position
            names = _named_links(w.actor(1))
            feet = np.asarray([_link_position(w.actor(1), names[k])
                for k in ("left_ankle", "right_ankle", "left_foot", "right_foot")])
            boxes.append(dict(min_world=[float(feet[:, 0].min()-.10), float(feet[:, 1].min()), float(feet[:, 2].min()-.10)],
                max_world=[float(feet[:, 0].max()+.10), float(base[1]+2.), float(feet[:, 2].max()+.10)],
                object_id="current_active_human_footwork", current_only=True))
            audit = self.flow.private_audit()
            for key, row in audit["objects"].items():
                if row["use_lease"] is not None and key != "yoga_mat":
                    boxes.append(self._bounds_row(key))
        return boxes

    def _native_leg(self, start, end):
        w, np = self.w, self.w.np
        path = w.hs.ShortestPath()
        path.requested_start, path.requested_end = w.mn.Vector3(start), w.mn.Vector3(end)
        if not w.sim.pathfinder.find_path(path):
            return None
        points = [np.asarray(p, dtype=float) for p in path.points]
        return points if points else None

    def _bounded_route(self, start, target, boxes, radius):
        """Native paths through a finite fixture-corner graph, no pose search.

        Only navigation waypoints are considered. The declared source, target,
        support height, object template and work stance never change. Every leg
        is checked after the actual native navmesh returns its points.
        """
        w, np = self.w, self.w.np
        direct = self._native_leg(start, target)
        if direct is not None and path_clear(direct, boxes, radius=radius):
            return direct
        nodes = [np.asarray(start), np.asarray(target)]
        for x, z in obstacle_waypoints(boxes, radius=radius, margin=.06):
            declared = np.asarray([x, target[1], z])
            actual = np.asarray(w.sim.pathfinder.snap_point(w.mn.Vector3(declared)), dtype=float)
            if not np.isfinite(actual).all() or np.linalg.norm(actual-declared) > .08:
                continue
            if path_clear([actual], boxes, radius=radius) and not any(np.linalg.norm(actual-v) < 1e-6 for v in nodes):
                nodes.append(actual)
        if len(nodes) > 64:
            raise RuntimeError("Bounded navigation corner inventory exceeded64 points")
        distances, previous, paths, queue = {0: 0.}, {}, {}, [(0., 0)]
        visited = set()
        while queue:
            distance, index = heapq.heappop(queue)
            if index in visited:
                continue
            visited.add(index)
            if index == 1:
                chain, current = [], 1
                while current != 0:
                    parent = previous[current]
                    chain.append(paths[(parent, current)])
                    current = parent
                joined = []
                for leg in reversed(chain):
                    joined.extend(leg if not joined else leg[1:])
                return joined
            for other in range(1, len(nodes)):
                if other == index or other in visited:
                    continue
                leg = self._native_leg(nodes[index], nodes[other])
                if leg is None or not path_clear(leg, boxes, radius=radius):
                    continue
                length = sum(float(np.linalg.norm(b-a)) for a, b in zip(leg, leg[1:]))
                candidate = distance+length
                if candidate+1e-9 < distances.get(other, float("inf")):
                    distances[other], previous[other], paths[(index, other)] = candidate, index, leg
                    heapq.heappush(queue, (candidate, other))
        return None

    def route(self, uid, target):
        w, np = self.w, self.w.np
        if uid not in (0, 1):
            raise ValueError("Current native actor required")
        start = np.asarray(w.actor(uid).base_pos, dtype=float).copy()
        if uid == 0:
            start[1] += w.robot_navmesh_floor_delta
        target = np.asarray(target, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise RuntimeError("Declared finite native approach required")
        snapped = np.asarray(w.sim.pathfinder.snap_point(w.mn.Vector3(target)), dtype=float)
        accepted = bool(np.isfinite(snapped).all() and np.linalg.norm(snapped-target) <= .08)
        self._write_row("native_route_target_measurements.jsonl", dict(actor_uid=uid, tick=w.tick,
            declared_target=target.tolist(), actual_snapped_point=snapped.tolist() if np.isfinite(snapped).all() else None,
            accepted=accepted, target_not_replaced=True))
        self.require(accepted, "Declared session approach is not on actual native navmesh")
        radius = .30 if uid == 0 else .22
        boxes = self._route_obstacles(uid)
        points = self._bounded_route(start, snapped, boxes, radius)
        if points is None:
            static = self._bounded_route(start, snapped, self._route_obstacles(uid, dynamic=False), radius)
            row = dict(actor_uid=uid, tick=w.tick, start=start.tolist(), target=target.tolist(),
                obstacles=boxes, current_dynamic_blocked=static is not None, native_action_issued=False)
            self._current_route_blocks.append(row)
            self._write_row("current_route_blocks.jsonl", row)
            if static is not None:
                raise CurrentRouteBlocked("Current other actor/work blocks the declared route")
            raise RuntimeError("No native capsule-clear route to the declared approach; no layout replacement")
        control = [p.copy() for p in (points[1:] or [snapped])]
        if uid == 1:
            control[-1][1] = target[1]
        self.route_rows.append(dict(uid=uid, tick=w.tick, start=start.tolist(), target=target.tolist(),
            points=[p.tolist() for p in points], returned_actor_control_points=[p.tolist() for p in control],
            actual_obstacles=boxes, capsule_radius_m=radius, human_final_support_height_retained=uid == 1,
            legacy_departed_gate_used=False, private_future_used=False,
            navigation_only_bounded_corner_graph=True))
        return control

    def move(self, uid, points):
        """Current interval clearance, then the retained native heading/gait."""
        w, np = self.w, self.w.np
        if not points:
            return True
        start = np.asarray(w.actor(uid).base_pos, dtype=float).copy()
        if uid == 0:
            start[1] += w.robot_navmesh_floor_delta
        delta = np.asarray(points[0])-start
        length = float(np.linalg.norm(delta))
        end = start+(delta/length*min(length, w.dt) if length > 1e-9 else 0.)
        boxes = self._route_obstacles(uid)
        if not path_clear([start, end], boxes, radius=.30 if uid == 0 else .22):
            self.event("current_locomotion_wait", actor="human" if uid else "robot",
                current_obstacles=boxes, native_action_issued=False,
                reason="Current fixture/other actor/work clearance blocks this interval")
            job = self.human_job if uid else self.robot_job
            if job is not None and w.tick-job.get("last_route_replan", -10) >= 10:
                job["last_route_replan"] = w.tick
                if job.get("kind") == "session_work":
                    declared = job["target"]["position"] if job.get("phase") == "approach_work" else None
                else:
                    zone = job["source"] if job.get("phase") == "approach" else job.get("target")
                    declared = self.transport_approach(uid, job["key"], zone)
                if declared is not None:
                    try:
                        replacement = self.route(uid, declared)
                    except CurrentRouteBlocked:
                        pass
                    else:
                        points[:] = replacement
            return False
        result = super().move(uid, points)
        job = self.human_job if uid else self.robot_job
        if uid == 1 and job is not None and job.get("kind") == "session_transport" and w.grasp(1).is_grasped:
            self._fit_carried_hands(job)
        return result

    def validate_session_pose_profile(self, pose):
        """Bind the runtime's selected class to that class's own source profile.

        No string whitelist admits a different retargeter. This only checks
        version identity; all measured FK/feet/hand gates still run unchanged.
        """
        import importlib
        from .exercise_session_motion_v5 import NativeSessionRetargetV5
        selected = getattr(self, "session_retarget_class", NativeSessionRetargetV5)
        expected = getattr(importlib.import_module(selected.__module__), "PROFILE", None)
        self.require(type(pose) is selected and isinstance(expected, str) and
            getattr(pose, "profile", None) == expected and
            getattr(pose, "native_metadata", {}).get("motion_profile") == expected,
            "Human motion must match the explicitly selected session retarget class and profile")
        return expected

    def session_pose(self, floor_zone=None):
        from .exercise_session_motion_v5 import NativeSessionRetargetV5
        w = self.w
        if floor_zone in w.work_floor_heights:
            floor = w.work_floor_heights[floor_zone]
            floor_scope = "DECLARED_WORK_STANCE_MEASURED_FLOOR"
        else:
            # Foot support convention is separate from an item's shelf top.
            # Current visual sole establishes the fitter's preservation plane;
            # this is not a new scene ray/support or biomechanics proof.
            from .native_family_pose import _named_links, _feet_geometry, _urdf_visual_boxes
            feet = _feet_geometry(w.actor(1), _named_links(w.actor(1)), _urdf_visual_boxes(w.runtime["humanoid_urdf"]))
            floor = min(float(row["min_world"][1]) for row in feet)
            floor_scope = "CURRENT_NATIVE_VISUAL_SOLE_PRESERVATION_NOT_SUPPORT_RAY"
        pose_class = getattr(self, "session_retarget_class", NativeSessionRetargetV5)
        pose = pose_class(w.actor(1), self.timeline, w.layout["scene_transform_rows"],
            floor, w.runtime["humanoid_urdf"])
        pose.native_metadata.update(session_floor_scope=floor_scope, supplied_floor_zone=floor_zone)
        return pose

    def make_retarget(self, floor_zone=None):
        return self.session_pose(floor_zone)

    def _transport_choices(self, actor):
        return allocation_candidates(self.flow.private_helpful_actions(actor), actor, self.allocation)

    def _ordered_transport_choices(self, actor):
        choices = [c for c in self._transport_choices(actor) if c != "WAIT"]
        priority = {k: i for i, k in enumerate(MOVABLE)}
        # Clear released used props first, then prepare all currently useful
        # props. It is one lawful reference allocation, not an optimal answer.
        return sorted(choices, key=lambda c: (0 if c.startswith("RETURN_ITEM") else 1,
            0 if actor == "human" and self.allocation == "human_dumbbell" and c.endswith(" dumbbell") else 1,
            priority[c.split()[1]]))

    def transport_approach(self, uid, key, zone):
        """Select an already declared stance, never search or shift the layout.

        Staging bench props have distinct authored human pickup stances. Those
        same stances apply when supplying and when returning from staging.
        Storage/basket and robot paths retain their declared zone approaches.
        """
        w = self.w
        self.require(type(uid) is int and uid in (0, 1) and key in MOVABLE, "Declared actor and movable prop required")
        if uid == 1 and zone == STAGING[key] and key in w.session_candidate.get("human_pickup_stances", {}):
            position = w.session_candidate["human_pickup_stances"][key]["position"]
        else:
            position = w.layout["human_approaches" if uid else "robot_approaches"][zone]
        values = [float(x) for x in position]
        self.require(len(values) == 3 and all(math.isfinite(x) for x in values), "Declared finite native transport stance required")
        return values

    def _actor_manipulation_bounds(self, uid):
        """Actual full articulated render AABB plus a current-root footprint.

        The footprint radii are the same declared .22/.30m navigation margins;
        its vertical span comes from the current native body AABB. It is a
        conservative manipulation exclusion, not a native force collider.
        """
        w, np = self.w, self.w.np
        actor = w.actor(uid)
        obj, node = actor.sim_obj, actor.sim_obj.root_scene_node
        bounds = node.cumulative_bb
        low, high = np.asarray(list(bounds.min), dtype=float), np.asarray(list(bounds.max), dtype=float)
        self.require(low.shape == (3,) and high.shape == (3,) and np.isfinite(np.r_[low, high]).all() and
            bool(np.all(high > low)), "Actual full native actor bounds are unavailable or invalid")
        value = node.absolute_transformation
        transform = value() if callable(value) else value
        points = np.asarray([transform.transform_point(w.mn.Vector3(x, y, z))
            for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=float)
        lo, hi = points.min(0), points.max(0)
        base = np.asarray(actor.base_pos, dtype=float)
        self.require(points.shape == (8, 3) and base.shape == (3,) and np.isfinite(np.r_[points.ravel(), base]).all(),
            "Actual finite current actor world bounds/base required")
        return dict(actor_uid=uid, actor="human" if uid else "robot", native_id=int(obj.object_id),
            min_world=lo.tolist(), max_world=hi.tolist(), current_base=base.tolist(),
            footprint_radius_m=.22 if uid == 1 else .30,
            bounds_source="ACTUAL_ARTICULATED_ROOT_CUMULATIVE_BB_EIGHT_CURRENT_WORLD_CORNERS",
            footprint_scope="DECLARED_NAVIGATION_MARGIN_ON_ACTUAL_ROOT_WITH_CURRENT_NATIVE_BODY_Y_SPAN",
            force_collider_or_continuous_collision_proof=False)

    def _source_manipulation_clearance(self, uid, key, action):
        """Check only the other actor's *current* geometry before a claim.

        Self geometry is excluded for either requesting actor. Exercise state,
        completed/departed flags, future policy and readiness are not queried.
        A semantic active-use lease remains a separate workflow guard.
        """
        w, np = self.w, self.w.np
        tick, native_time = w.tick, self._clock()
        prop = self._bounds_row(key)
        other = self._actor_manipulation_bounds(1-uid)
        low, high = np.asarray(prop["min_world"]), np.asarray(prop["max_world"])
        body_low, body_high = np.asarray(other["min_world"]), np.asarray(other["max_world"])
        overlap = np.minimum(high, body_high)-np.maximum(low, body_low)
        body_intersects = bool(np.all(overlap >= 0.))
        centre = np.asarray(other["current_base"])[[0, 2]]
        nearest = np.maximum(low[[0, 2]], np.minimum(high[[0, 2]], centre))
        xz_distance = float(np.linalg.norm(centre-nearest))
        height_overlap = bool(high[1] >= body_low[1] and low[1] <= body_high[1])
        footprint_intersects = bool(xz_distance <= other["footprint_radius_m"] and height_overlap)
        blocked = body_intersects or footprint_intersects
        row = dict(tick=tick, native_seconds=native_time, requesting_actor="human" if uid else "robot",
            requesting_uid=uid, requested_action=action, object_id=key, native_id=int(w.items[key].object_id),
            actual_prop_aabb=prop, actual_other_actor=other, other_actor_native_id=other["native_id"],
            current_axis_overlap_m=overlap.tolist(), current_body_aabb_intersects=body_intersects,
            current_footprint_xz_distance_m=xz_distance, current_height_overlap=height_overlap,
            current_other_footprint_intersects=footprint_intersects,
            physical_wait=bool(blocked), accepted=not blocked,
            requesting_actor_body_excluded=True, semantic_lease_or_departure_or_future_examined=False,
            semantic_early_return_veto=False, native_action_issued=False, semantic_claim_issued=False,
            scope="CURRENT_SOURCE_MANIPULATION_CLEARANCE_AT_TRANSPORT_START_NOT_CONTINUOUS_COLLISION")
        self.require(w.tick == tick and abs(self._clock()-native_time) <= 1e-9,
            "Native world advanced while source manipulation clearance was read")
        self._write_row("source_manipulation_clearance.jsonl", row)
        if blocked:
            self._current_manipulation_blocks.append(row)
            self.event("current_manipulation_physical_wait", **{k:v for k, v in row.items() if k not in ("tick", "native_seconds")})
            raise CurrentRouteBlocked("Other actor currently overlaps source manipulation geometry")
        return row

    def _start_transport(self, actor, command):
        action, key = parse_action(command)
        self.require(action != "WAIT", "Transport requires a named static action")
        uid = 1 if actor == "human" else 0
        try:
            # Read-only validation cannot reserve an item. Invalid commands
            # still go through the existing failed-attempt logger so a live
            # exercise-use lease is not hidden by a simultaneous body overlap.
            self.flow._transport_target(actor, action, key)
        except ExerciseSessionError:
            self.flow.claim_transport(actor, action, key)
            raise RuntimeError("Semantic transport validation changed within one paused controller call")
        source = self.flow.private_audit()["objects"][key]["zone"]
        self._source_manipulation_clearance(uid, key, action)
        approach = self.transport_approach(uid, key, source)
        route = self.route(uid, approach)  # No claim if the current route is blocked.
        target = self.flow.claim_transport(actor, action, key)
        job = dict(kind="session_transport", action=action, key=key, source=source, target=target,
            phase="approach", route=route, route_verified=True)
        if uid:
            self.human_job, self.human_state = job, "session_transport"
        else:
            self.robot_job = job
        self.event(actor+"_action_attempt", action=action, object_id=key, source=source, target=target,
            scripted_reference=actor == "human" or getattr(self, "robot_policy", "reference") == "reference",
            model_request=actor == "robot" and getattr(self, "robot_policy", "reference") == "qwen",
            actor_capabilities_identical=True)
        return True

    def start_robot(self):
        for command in self._ordered_transport_choices("robot"):
            try:
                return self._start_transport("robot", command)
            except CurrentRouteBlocked:
                continue
        return False

    def advance_robot(self):
        if self.robot_job is None:
            self.start_robot()
        if self.robot_job is None:
            self._wait("robot", "No current unclaimed useful route-feasible transport")
            return
        job = self.robot_job
        if self._is_basket_return(job) and job["phase"] in BASKET_PHASES+("basket_face",):
            if job["phase"] == "basket_face":
                if not ExerciseReferenceV2.robot_face(self, self._destination_body(job).translation):
                    self.held_update(0, job["key"], job)
                    return
                self._begin_basket_return(0, job)
                return
            return self._advance_basket_return(0, job)
        if job["phase"] == "await_carry_route":
            manager = self.w.grasp(0)
            self.require(manager.is_grasped and int(manager.snap_idx) == int(self.w.items[job["key"]].object_id),
                "Waiting robot lost the exact held transport object")
            try:
                route = self.route(0, self.w.layout["robot_approaches"][job["target"]])
            except CurrentRouteBlocked:
                self.held_update(0, job["key"], job)
                self._wait("robot", "Current other actor blocks the held-item route")
                return
            job.update(phase="carry", route=route)
        # Retain actual native arm/attachment/bar release/sweep code.
        try:
            return ExerciseReferenceV2.advance_robot(self)
        except CurrentRouteBlocked:
            # The retained lift primitive asks for its target route only after
            # its measured lift is finished. A moving partner can temporarily
            # block it: preserve the same held body/arm and wait, no re-grasp,
            # stand/reset, alternate target or policy fallback.
            self.require(job["phase"] == "lift_carry", "Unexpected blocked route phase in retained robot primitive")
            manager = self.w.grasp(0)
            self.require(manager.is_grasped and int(manager.snap_idx) == int(self.w.items[job["key"]].object_id),
                "Finished lift is missing its exact native object")
            job.update(phase="await_carry_route", route=None)
            self.event("robot_held_route_pending", object_id=job["key"], target=job["target"],
                physical_body_retained=True, alternate_target=False, native_action_issued=False)
            self._wait("robot", "Current other actor blocks the newly lifted item route")

    def robot_face(self, target):
        job = self.robot_job
        if self._is_basket_return(job) and job.get("phase") == "align_release":
            # Retained advance_robot can enter align_release in the same tick
            # that its carry arrives. Intercept before its old non-bar direct
            # reach_release, then execute the new geometry phases next tick.
            job["phase"] = "basket_face"
            return False
        return ExerciseReferenceV2.robot_face(self, target)

    def finish_robot_release(self, job):
        summary = {k: job[k] for k in ("action", "key", "source", "target")}
        ExerciseReferenceV2.finish_robot_release(self, job)
        self._completed_robot_transports.append(dict(summary, tick=self.w.tick, native_seconds=self._clock()))

    def grasp(self, uid, key, job, *, bilateral=False):
        w, np = self.w, self.w.np
        if uid == 0:
            actual = np.asarray(w.actor(0).ee_transform(0).translation, dtype=float)
            error = float(np.linalg.norm(actual-self.grip_world(key)))
            self.require(error <= .075, "Current native robot hand is outside original grip tolerance")
            self._last_hand_fit[("robot", key)] = dict(hand_fit_verified=True, actor="robot", object_id=key,
                native_id=int(w.items[key].object_id), source="CURRENT_NATIVE_ROBOT_EE_TO_MESH_GRIP",
                actual_hand=actual.tolist(), target_grip=self.grip_world(key).tolist(), hand_error_m=error,
                measured_tick=w.tick)
        elif job.get("kind") == "session_transport":
            row = job.get("last_fit")
            self.require(isinstance(row, dict) and row.get("native_pose_verified") is True,
                "Human transport requires its current strict FK fit row")
            self._last_hand_fit[("human", key)] = dict(hand_fit_verified=True, actor="human", object_id=key,
                native_id=int(w.items[key].object_id), source="CURRENT_SESSION_TRANSPORT_STRICT_FK_ROW",
                row=row, bilateral_shaft_fit=key == "barbell", primary_COM_distance_is_not_gate=True)
        elif uid == 1:
            # A work mixin must explicitly publish its current strict row.
            self._last_hand_fit.pop(("human", key), None)
        ExerciseReferenceV2.grasp(self, uid, key, job, bilateral=bilateral)
        if uid == 1 and job.get("kind") == "session_transport":
            inverse = w.items[key].transformation.inverted()
            job["actual_contact_body"] = np.asarray([inverse.transform_point(w.actor(1).ee_transform(i).translation)
                for i in (0, 1)], dtype=float)
            job["held_previous"] = dict(tick=w.tick, time=self._clock(), body=w.matrix_rows(w.items[key].transformation))

    def _hands(self):
        return self.w.np.asarray([self.w.actor(1).ee_transform(i).translation for i in (0, 1)], dtype=float)

    def _bar_contacts(self, key, body=None):
        w, np = self.w, self.w.np
        mesh = np.asarray([[0., .225, -.3], [0., .225, .3]])
        local = transform_points(w.frames[key]["body_from_mesh_rows"], mesh)
        matrix = np.asarray(w.items[key].transformation if body is None else body)
        result = transform_points(matrix, local)
        # Fixed actual-side correspondence at approach, not minimum-error retry.
        job = self.human_job
        if job is not None and job.get("bar_hand_order") == "reversed":
            result = result[::-1]
        return result

    def _grasp_targets(self, job):
        key = job["key"]
        if key == "barbell":
            return self._bar_contacts(key)
        result = job["start_hands"].copy()
        result[0] = self.grip_world(key)
        return result

    def _fit_transport(self, job, hands, fraction):
        from .exercise_session_transport_pose_v2 import transport_zone_for_phase, transport_pose_targets
        fraction = float(fraction)
        self.require(math.isfinite(fraction) and 0. <= fraction <= 1., "Declared finite transport body fraction required")
        # One declared reach profile. There is no alternate pose or solver retry.
        u = fraction*fraction*(3.-2.*fraction)
        zone = transport_zone_for_phase(job["phase"], job["source"], job["target"])
        proposal = dict(tick=self.w.tick, native_seconds=self._clock(), object_id=job["key"], phase=job["phase"],
            current_profile_zone=zone, original_hand_targets=self.w.np.asarray(hands).tolist(),
            raw_body_fraction=fraction, already_eased_fraction=u, target_values_repaired=False)
        try:
            targets = transport_pose_targets(job["pose"].anatomy, job["pose"].initial_hands,
                job["pose"].work_forward, hands, key=job["key"], zone=zone, fraction=u)
        except BaseException as error:
            self._write_row("session_human_transport_proposals.jsonl", dict(proposal, error=repr(error),
                native_fit_requested=False, proposal_is_not_native_success=True))
            raise
        self.require(targets["original_hands"] is hands, "Transport posture replaced original hand commands")
        proposal.update(profile=targets["profile"], pelvis_drop_m=targets["pelvis_drop_m"],
            torso_pitch_radians=targets["torso_pitch_radians"], necessary_reach_diagnostics=targets["diagnostic"],
            elbow_postural_targets=self.w.np.asarray(targets["elbow_targets"]).tolist(),
            body_targets={key:self.w.np.asarray(value).tolist() for key, value in targets["body"].items()},
            native_fit_requested=True, proposal_is_not_native_success=True)
        self._write_row("session_human_transport_proposals.jsonl", proposal)
        row = job["pose"].fit_targets(hands, pelvis_drop=targets["pelvis_drop_m"],
            torso_pitch=targets["torso_pitch_radians"], elbow_targets=targets["elbow_targets"],
            strict=False, label="session_transport_"+job["phase"])
        packet = dict(tick=self.w.tick, native_seconds=self._clock(), actor="human", object_id=job["key"],
            phase=job["phase"], desired_hands=self.w.np.asarray(hands).tolist(), body_fraction=fraction,
            current_profile_zone=zone, profile=targets["profile"], necessary_reach_diagnostics=targets["diagnostic"],
            audit=row, actual_hands=self._hands().tolist(),
            actual_joint_positions=[float(x) for x in self.w.actor(1).sim_obj.joint_positions])
        self.transport_rows.append(packet)
        self._write_row("session_human_transport_fit.jsonl", packet)
        self.require(row.get("native_pose_verified") is True, "Session transport strict native body/hand/feet/facing gate failed")
        job["last_fit"] = row
        return row

    def _capture_carry_hand_frame(self, job):
        w, np = self.w, self.w.np
        actor = w.actor(1)
        yaw = float(actor.base_rot)
        forward, right = np.asarray([math.cos(yaw), 0., -math.sin(yaw)]), np.asarray([math.sin(yaw), 0., math.cos(yaw)])
        basis = np.column_stack((forward, [0., 1., 0.], right))
        job["carry_hand_local"] = (self._hands()-np.asarray(actor.base_pos))@basis

    def _fit_carried_hands(self, job):
        """Arm-only fit after gait; retain all native gait/root/foot joints."""
        if "carry_hand_local" not in job:
            return
        from .native_family_pose import _arm_groups, _named_links, _link_position, _solve_fk
        w, np = self.w, self.w.np
        actor = w.actor(1)
        names = _named_links(actor)
        yaw = float(actor.base_rot)
        basis = np.column_stack(([math.cos(yaw), 0., -math.sin(yaw)], [0., 1., 0.], [math.sin(yaw), 0., math.cos(yaw)]))
        target = np.asarray(actor.base_pos)+job["carry_hand_local"]@basis.T
        pose = type("CurrentArmPose", (), {})()
        pose.joints = list(actor.sim_obj.joint_positions)
        offset, base = w.mn.Matrix4(actor.offset_transform), w.mn.Matrix4(actor.base_transformation)
        def apply():
            actor.set_joint_transform(pose.joints, offset, base)
            actor.update()
        pose.apply = apply
        before_feet = np.asarray([_link_position(actor, names[k]) for k in ("left_ankle", "right_ankle", "left_foot", "right_foot")])
        groups = _arm_groups(actor, names, "left")+_arm_groups(actor, names, "right")
        fit = _solve_fk(pose, groups, lambda: self._hands().reshape(-1), target.reshape(-1), iterations=55, tolerance=.012)
        after_feet = np.asarray([_link_position(actor, names[k]) for k in ("left_ankle", "right_ankle", "left_foot", "right_foot")])
        error = float(np.max(np.linalg.norm(self._hands()-target, axis=1)))
        foot_delta = float(np.max(np.linalg.norm(after_feet-before_feet, axis=1)))
        self._write_row("session_human_carry_arm_fit.jsonl", dict(tick=w.tick, object_id=job["key"],
            desired_hands=target.tolist(), actual_hands=self._hands().tolist(), max_hand_error_m=error,
            unchanged_gait_foot_delta_m=foot_delta, solver=fit, torso_hip_root_joints_not_variables=True))
        self.require(error <= .065 and foot_delta <= 2e-5, "Carried prop bilateral/primary hand gait fit failed")

    def held_update(self, uid, key, job):
        if uid != 1 or job.get("kind") != "session_transport":
            return ExerciseReferenceV2.held_update(self, uid, key, job)
        w, np = self.w, self.w.np
        manager, obj = w.grasp(1), w.items[key]
        self.require(manager.is_grasped and int(manager.snap_idx) == int(obj.object_id), "Human transport lost exact held body")
        if "held_rotation_override" in job:
            rotation = job["held_rotation_override"]
        else:
            rotation = w.mn.Quaternion.rotation(w.mn.Rad(float(w.actor(1).base_rot)-job["grasp_yaw"]), w.mn.Vector3.y_axis())*job["grasp_rotation"]
        before = w.mn.Matrix4(obj.transformation)
        command = human_held_pose_command(list(rotation.vector)+[float(rotation.scalar)], self._hands()[0], job["actual_contact_body"][0])
        obj.transformation = w.native_matrix(command)
        self.sweep(key, before, obj.transformation, 1,
            departure_zone=job["source"] if job["phase"] == "recover_source" else None,
            landing_zone=job["target"] if job["phase"] in ("lower_release", "bar_lower_human") and job.get("release_fraction") == 1. else None)
        manager._keep_T = w.actor(1).ee_transform(0).inverted()@obj.transformation
        manager.update_object_to_grasp()
        measured = np.asarray(w.matrix_rows(obj.transformation))
        error = float(np.max(np.abs(measured-np.asarray(command))))
        previous = job.get("held_previous")
        distance = 0. if previous is None else float(np.linalg.norm(measured[:3, 3]-np.asarray(previous["body"])[:3, 3]))
        if previous is not None and w.tick <= previous["tick"]:
            self.require(distance <= 1e-5, "Human held object changed twice without a new actual control interval")
        contact_world = transform_points(measured, job["actual_contact_body"])
        hand_error = np.linalg.norm(contact_world-self._hands(), axis=1)
        self.require(error <= 1e-5, "Human held body command/readback mismatch")
        self.require(hand_error[0] <= 1e-5 and (key != "barbell" or hand_error[1] <= .065), "Held bar lost actual bilateral shaft contact")
        row = dict(tick=w.tick, native_seconds=self._clock(), object_id=key, native_id=int(obj.object_id),
            phase=job["phase"], raw_previous_body=w.matrix_rows(before), intended_body=command,
            raw_observed_body=measured.tolist(), body_contact_anchors=job["actual_contact_body"].tolist(),
            current_hand_contact_error_m=hand_error.tolist(), command_readback_error=error, object_step_m=distance,
            instant_pose_restore=False, measured_primary_contact_not_COM=True)
        self._write_row("session_human_held_continuity.jsonl", row)
        job["held_previous"] = dict(tick=w.tick, time=self._clock(), body=measured.tolist())

    def _destination_body(self, job):
        w = self.w
        pose = w.layout["destinations"][job["target"]][job["key"]]
        q = w.mn.Quaternion(w.mn.Vector3(pose["rotation_xyzw"][:3]), pose["rotation_xyzw"][3])
        return w.mn.Matrix4.from_(q.to_matrix(), w.mn.Vector3(pose["position"]))

    @staticmethod
    def _is_basket_return(job):
        return job is not None and job.get("action") == "RETURN_ITEM" and job.get("key") == "hand_towel" and \
            job.get("target") == "used_towel_home"

    def _basket_local_corners(self):
        w, np = self.w, self.w.np
        bounds = w.items["hand_towel"].root_scene_node.cumulative_bb
        corners = np.asarray([[float(x), float(y), float(z)] for x in (bounds.min.x, bounds.max.x)
            for y in (bounds.min.y, bounds.max.y) for z in (bounds.min.z, bounds.max.z)])
        return transform_points(w.frames["hand_towel"]["body_from_root_rows"], corners)

    def _basket_path_assessment(self, uid, job, before, command):
        """Eight intended subinterval bounds plus actual endpoint readback.

        Native clock is not stepped at the intermediate samples. The actual
        current AABB is checked separately after FK/attachment readback.
        """
        from .exercise_motion import quaternion_slerp_xyzw
        w, np = self.w, self.w.np
        fixtures = {key: self._bounds_row(key) for key in w.fixture_keys}
        geometry, local = job["basket_geometry"], job["basket_local_corners"]
        qa, qb = w.mn.Quaternion.from_matrix(before.rotation()), w.mn.Quaternion.from_matrix(command.rotation())
        samples = []
        for index in range(0, 9):
            fraction = index/8.
            values = quaternion_slerp_xyzw(list(qa.vector)+[qa.scalar], list(qb.vector)+[qb.scalar], fraction)
            q = w.mn.Quaternion(w.mn.Vector3(values[:3]), values[3])
            matrix = w.mn.Matrix4.from_(q.to_matrix(), before.translation*(1-fraction)+command.translation*fraction)
            points = transform_points(w.matrix_rows(matrix), local)
            sample = assess_basket_bounds(points.min(0), points.max(0), geometry, job["phase"], fixtures)
            sample["subinterval_fraction"] = fraction
            samples.append(sample)
        packet = dict(actor="human" if uid else "robot", object_id="hand_towel", native_id=int(w.items["hand_towel"].object_id),
            tick=w.tick, native_seconds=self._clock(), phase=job["phase"],
            geometry=geometry, actual_current_fixture_aabbs=fixtures, intended_subinterval_samples=samples,
            native_intermediate_steps=0, includes_actual_start_bounds=True, interval_subdivisions=8,
            same_native_id_expected=int(w.grasp(uid).snap_idx),
            original_source_and_target_unchanged=True)
        self._write_row("basket_return_sampled_path.jsonl", packet)
        self.require(all(row["accepted"] for row in samples), "Towel basket sampled intended path intersects a fixture/rim or leaves the opening")

    def _basket_actual_assessment(self, uid, job, command):
        w = self.w
        manager = w.grasp(uid)
        self.require(manager.is_grasped and int(manager.snap_idx) == int(w.items["hand_towel"].object_id) and
            w.holder("hand_towel") == ("human" if uid else "robot"), "Basket return lost exact same native held towel")
        fixtures = {key: self._bounds_row(key) for key in w.fixture_keys}
        low, high = w.world_bounds("hand_towel")
        assessment = assess_basket_bounds(low, high, job["basket_geometry"], job["phase"], fixtures)
        previous = job.get("basket_actual_previous")
        actual = w.matrix_rows(w.items["hand_towel"].transformation)
        lateral = None if previous is None else math.hypot(actual[0][3]-previous[0][3], actual[2][3]-previous[2][3])
        row = dict(actor="human" if uid else "robot", tick=w.tick, native_seconds=self._clock(), phase=job["phase"],
            native_id=int(w.items["hand_towel"].object_id), manager_snap_idx=int(manager.snap_idx),
            actual_body=actual, intended_body=w.matrix_rows(command), actual_aabb=assessment,
            actual_current_fixture_aabbs=fixtures, observed_lateral_step_m=lateral,
            commanded_vertical=job["phase"] == "basket_vertical_lower", force_physics_or_continuous_collision_validated=False)
        self._write_row("basket_return_actual_readbacks.jsonl", row)
        self.require(assessment["accepted"], "Actual held towel AABB intersects a fixture/rim or is outside the basket opening")
        job["basket_actual_previous"] = actual
        return assessment

    def _begin_basket_return(self, uid, job):
        w, np = self.w, self.w.np
        self.require(self._is_basket_return(job), "Raised basket route is only for a used towel return")
        self.require(type(uid) is int and uid in (0, 1), "One exact native actor UID required")
        manager = w.grasp(uid)
        self.require(manager.is_grasped and int(manager.snap_idx) == int(w.items["hand_towel"].object_id) and
            w.holder("hand_towel") == ("human" if uid else "robot"),
            "Cannot begin basket placement without exact current same-ID towel ownership")
        geometry = basket_return_geometry(w.session_candidate["fixtures"]["used_towel_basket"])
        local = self._basket_local_corners()
        body = w.mn.Matrix4(w.items["hand_towel"].transformation)
        goal = self._destination_body(job)
        goal_points = transform_points(w.matrix_rows(goal), local)
        goal_bottom = float(goal_points[:, 1].min())
        self.require(abs(goal_bottom-geometry["inside_bottom_world_y"]) <= .015,
            "Declared basket goal body does not place the actual towel bottom on its inner support")
        offset = geometry["rim_top_world_y"]-goal_bottom+geometry["commanded_rim_clearance_m"]
        above = w.mn.Matrix4(goal)
        above.translation += w.mn.Vector3(0., offset, 0.)
        current_low, current_high = w.world_bounds("hand_towel")
        raise_offset = max(0., geometry["rim_top_world_y"]+geometry["commanded_rim_clearance_m"]-float(current_low[1]))
        raised = w.mn.Matrix4(body)
        raised.translation += w.mn.Vector3(0., raise_offset, 0.)
        job.update(phase="basket_raise_clear", phase_started=self._clock(), basket_geometry=geometry,
            basket_local_corners=local, basket_from=body, basket_to=raised,
            basket_above=above, basket_goal=goal, basket_actual_previous=w.matrix_rows(body))
        if uid == 1:
            job.update(pose=self.session_pose(), release_start=self._hands())
        self.event("basket_return_route_declared", actor="human" if uid else "robot", object_id="hand_towel",
            goal_body=w.matrix_rows(goal), intended_above_opening_body=w.matrix_rows(above),
            declared_goal_bottom_world_y=goal_bottom, raise_offset_m=raise_offset, above_goal_offset_m=offset,
            geometry=geometry, phases=list(BASKET_PHASES), physical_or_continuous_collision_pass=False)

    def _advance_basket_return(self, uid, job):
        from .exercise_motion import quaternion_slerp_xyzw
        from .native_mesh_frames import rigid_inverse as attachment_inverse
        w, np = self.w, self.w.np
        now = self._clock()
        alpha = native_phase_fraction(now-job["phase_started"], .8)
        u = alpha*alpha*(3.-2.*alpha)
        left, right = job["basket_from"], job["basket_to"]
        qa, qb = w.mn.Quaternion.from_matrix(left.rotation()), w.mn.Quaternion.from_matrix(right.rotation())
        values = quaternion_slerp_xyzw(list(qa.vector)+[qa.scalar], list(qb.vector)+[qb.scalar], u)
        q = w.mn.Quaternion(w.mn.Vector3(values[:3]), values[3])
        command = w.mn.Matrix4.from_(q.to_matrix(), left.translation*(1-u)+right.translation*u)
        before = w.mn.Matrix4(w.items["hand_towel"].transformation)
        self._basket_path_assessment(uid, job, before, command)
        if uid == 0:
            ee = command@w.native_matrix(attachment_inverse(job["attachment"].K))
            arm = self.robot_arm_target(np.asarray(ee.translation), np.asarray(ee.rotation()), precise=True)
            self.set_robot_arm(arm["end"])
            self.held_update(0, "hand_towel", job)
        else:
            targets = job["release_start"].copy()
            targets[0] = transform_points(w.matrix_rows(command), job["actual_contact_body"][0])
            self._fit_transport(job, targets, alpha if job["phase"] == "basket_vertical_lower" else 0.)
            job["held_rotation_override"] = q
            self.held_update(1, "hand_towel", job)
        assessment = self._basket_actual_assessment(uid, job, command)
        if alpha < 1.:
            return
        if job["phase"] == "basket_raise_clear":
            self.require(assessment["actual_bottom_above_horizontal_clearance"], "Cannot enter basket laterally before actual bottom clears the rim")
            job.update(phase="basket_align_above", phase_started=now,
                basket_from=w.mn.Matrix4(w.items["hand_towel"].transformation), basket_to=job["basket_above"])
            return
        if job["phase"] == "basket_align_above":
            self.require(assessment["whole_footprint_inside_opening"] and assessment["actual_bottom_above_horizontal_clearance"],
                "Cannot descend before actual whole towel is over the open interior and above the rim")
            # Commanded descent retains the exact final target XZ/orientation.
            # Actual FK deviations are recorded/checked at each next interval.
            job.update(phase="basket_vertical_lower", phase_started=now,
                basket_from=w.mn.Matrix4(job["basket_above"]), basket_to=job["basket_goal"])
            return
        if uid == 0:
            self.finish_robot_release(job)
        else:
            self._finish_human_transport_release(job, now)

    def _destination_hands(self, job):
        w, np = self.w, self.w.np
        result = job["release_start"].copy()
        local = job["actual_contact_body"]
        desired = transform_points(w.matrix_rows(self._destination_body(job)), local)
        result[0] = desired[0]
        if job["key"] == "barbell":
            result[1] = desired[1]
        return result

    def _finish_human_transport_release(self, job, now):
        w = self.w
        key = job["key"]
        self.release(1, key)
        support = w.supported(key, job["target"])
        self.require(support["verified"], "Human current release lacks the declared support")
        self.flow.ack_transport_release("human", key, job["target"], dict(actor="human", object_id=key,
            zone=job["target"], same_native_id=True, released=True, supported=True,
            hand_empty=True, route_verified=job["route_verified"]))
        job.update(phase="retract_empty", phase_started=now, released_hands=self._hands())

    def _advance_human_bar_release(self, job, now):
        """Rigid bilateral path above the support, then one vertical landing.

        Blending two rotating hand positions independently would shrink the
        shaft span halfway through a turn. Both targets instead come from the
        same explicitly commanded rigid body at every actual interval.
        """
        from .exercise_motion import quaternion_slerp_xyzw
        w, np = self.w, self.w.np
        alpha = native_phase_fraction(now-job["phase_started"], .8)
        u = alpha*alpha*(3.-2.*alpha)
        left, right = job["release_body_from"], job["release_body_to"]
        qa, qb = w.mn.Quaternion.from_matrix(left.rotation()), w.mn.Quaternion.from_matrix(right.rotation())
        values = quaternion_slerp_xyzw(list(qa.vector)+[qa.scalar], list(qb.vector)+[qb.scalar], u)
        q = w.mn.Quaternion(w.mn.Vector3(values[:3]), values[3])
        body = w.mn.Matrix4.from_(q.to_matrix(), left.translation*(1-u)+right.translation*u)
        hands = transform_points(w.matrix_rows(body), job["actual_contact_body"])
        body_fraction = .65*alpha if job["phase"] == "bar_align_human" else .65+.35*alpha
        self._fit_transport(job, hands, body_fraction)
        job["held_rotation_override"], job["release_fraction"] = q, alpha
        self.held_update(1, "barbell", job)
        self.event("human_bar_rigid_bilateral_release_sample", phase=job["phase"], fraction=alpha,
            intended_body=w.matrix_rows(body), actual_object=w.object_packet("barbell"),
            final_vertical_landing=job["phase"] == "bar_lower_human" and alpha == 1.)
        if alpha < 1.:
            return
        if job["phase"] == "bar_align_human":
            job.update(phase="bar_lower_human", phase_started=now,
                release_body_from=w.mn.Matrix4(w.items["barbell"].transformation),
                release_body_to=self._destination_body(job), release_fraction=0.)
        else:
            self._finish_human_transport_release(job, now)

    def advance_human_transport(self):
        w, np = self.w, self.w.np
        job, now = self.human_job, self._clock()
        key, phase = job["key"], job["phase"]
        if phase == "approach":
            if self.move(1, job["route"]):
                job["phase"] = "face_source"
            return
        if phase == "face_source":
            if not self._face_supply_target(job, self.grip_world(key), False):
                return
            self.require(not w.grasp(1).is_grasped, "Cannot stand-reset while carrying")
            w.stand()
            job.update(phase="reach_grasp", pose=self.session_pose(), phase_started=now, start_hands=self._hands())
            if key == "barbell":
                # Select side order from source shaft vector vs actual rig
                # left/right vector once, not by solver trials.
                contacts = self._bar_contacts(key)
                job["bar_hand_order"] = "normal" if float(np.dot(contacts[1]-contacts[0], job["start_hands"][1]-job["start_hands"][0])) >= 0 else "reversed"
            return
        if phase == "reach_grasp":
            alpha = native_phase_fraction(now-job["phase_started"], .8)
            u = alpha*alpha*(3.-2.*alpha)
            self._fit_transport(job, (1-u)*job["start_hands"]+u*self._grasp_targets(job), alpha)
            if alpha == 1.:
                self.grasp(1, key, job, bilateral=key == "barbell")
                recovered = job["start_hands"].copy()
                if key == "barbell":
                    hands = self._hands()
                    centre = (recovered[0]+recovered[1])/2
                    centre[1] = max(centre[1], float(w.actor(1).base_pos[1])+.72)
                    recovered = centre+(hands-hands.mean(0))
                job.update(phase="recover_source", phase_started=now, grasp_hands=self._hands(), carry_target_hands=recovered)
            return
        if phase == "recover_source":
            alpha = native_phase_fraction(now-job["phase_started"], .8)
            u = alpha*alpha*(3.-2.*alpha)
            self._fit_transport(job, (1-u)*job["grasp_hands"]+u*job["carry_target_hands"], 1.-alpha)
            self.held_update(1, key, job)
            if alpha == 1.:
                self._capture_carry_hand_frame(job)
                job.update(phase="carry", route=None)
            return
        if phase == "carry":
            if job["route"] is None:
                try:
                    job["route"] = self.route(1, self.transport_approach(1, key, job["target"]))
                except CurrentRouteBlocked:
                    self._wait("human", "Current other actor blocks carried-item route")
                    return
            arrived = self.move(1, job["route"])
            self.held_update(1, key, job)
            if arrived:
                job["phase"] = "face_release"
            return
        if phase == "face_release":
            # Preserve actual hand frame and held body during native turns.
            if not self._face_supply_target(job, self._destination_body(job).translation, True):
                return
            if self._is_basket_return(job):
                self._begin_basket_return(1, job)
                return
            job.update(phase="lower_release", pose=self.session_pose(), phase_started=now,
                release_start=self._hands(), release_rotation=w.mn.Quaternion(w.items[key].rotation.vector, w.items[key].rotation.scalar))
            if key == "barbell":
                above = self._destination_body(job)
                above.translation += w.mn.Vector3(0., .30, 0.)
                job.update(phase="bar_align_human", release_body_from=w.mn.Matrix4(w.items[key].transformation),
                    release_body_to=above, release_fraction=0.)
            return
        if phase in ("bar_align_human", "bar_lower_human"):
            return self._advance_human_bar_release(job, now)
        if phase in BASKET_PHASES:
            return self._advance_basket_return(1, job)
        if phase == "lower_release":
            from .exercise_motion import quaternion_slerp_xyzw
            alpha = native_phase_fraction(now-job["phase_started"], 1.)
            u = alpha*alpha*(3.-2.*alpha)
            desired_body = self._destination_body(job)
            destination_q = w.mn.Quaternion.from_matrix(desired_body.rotation())
            start_q = job["release_rotation"]
            values = quaternion_slerp_xyzw(list(start_q.vector)+[start_q.scalar], list(destination_q.vector)+[destination_q.scalar], u)
            job["held_rotation_override"] = w.mn.Quaternion(w.mn.Vector3(values[:3]), values[3])
            job["release_fraction"] = alpha
            self._fit_transport(job, (1-u)*job["release_start"]+u*self._destination_hands(job), alpha)
            self.held_update(1, key, job)
            if alpha < 1.:
                return
            self._finish_human_transport_release(job, now)
            return
        if phase == "retract_empty":
            self.require(not w.grasp(1).is_grasped, "Retract requires actual empty hand")
            alpha = native_phase_fraction(now-job["phase_started"], .8)
            u = alpha*alpha*(3.-2.*alpha)
            self._fit_transport(job, (1-u)*job["released_hands"]+u*job["release_start"], 1.-alpha)
            if alpha == 1.:
                row = dict(actor="human", action=job["action"], object_id=key, source=job["source"],
                    target=job["target"], tick=w.tick, native_seconds=now)
                self._completed_human_transports.append(row)
                self.event("human_action_completed", **{k: v for k, v in row.items() if k not in ("tick", "native_seconds")})
                self.human_job, self.human_state = None, "next"
            return
        raise RuntimeError("Unknown generic human transport phase: "+str(phase))

    def _wait(self, actor, reason):
        elapsed = float(self.w.last_native_elapsed)
        if elapsed > 0 and self._last_wait_tick.get(actor) != self.w.tick:
            self.flow.observe_wait(actor, elapsed, reason, dict(actor=actor, native_interval_observed=True))
            self._last_wait_tick[actor] = self.w.tick

    def advance_human(self):
        if self.human_job is not None:
            if self.human_job["kind"] == "session_transport":
                return self.advance_human_transport()
            if self.human_job["kind"] == "session_work":
                return self.advance_human_work()
            raise RuntimeError("Unexpected human job in exercise session")
        audit = self.flow.private_audit()
        # Explicit alternative reference demonstrates one human preparation
        # and later return, without changing either actor's skill or guards.
        if self.allocation in ("human_dumbbell", "human_all_transport"):
            for command in self._ordered_transport_choices("human"):
                if self.allocation == "human_dumbbell" and not command.endswith(" dumbbell"):
                    continue
                try:
                    if self._start_transport("human", command):
                        return
                except CurrentRouteBlocked:
                    continue
        recovery = pick_recovery(audit, self.flow.required_recoveries)
        if recovery is not None:
            try:
                return self.begin_human_work(recovery)
            except CurrentRouteBlocked:
                if recovery == "Rest":
                    # This qualified between-exercise gap is required. Rest is
                    # authored at the actual current stance by HumanWorkMixin;
                    # never skip it by falsely completing another exercise.
                    self._wait("human", "Current route to the required recovery is blocked")
                    return
        distances = None
        if audit["private_policy"] == "available_first":
            distances = {kind: float(self.w.np.linalg.norm(self.w.np.asarray(self.w.actor(1).base_pos)-
                self.w.np.asarray(self.w.layout["human_workstations"][kind]["position"]))) for kind in EXERCISES}
        kind = self.flow.choose_private_work(distances)
        alternatives = [kind] if kind is not None else []
        alternatives += [candidate for candidate in PRIVATE_PRIORITIES[audit["private_policy"]]
            if candidate != kind and candidate not in audit["completed"] and
            audit["objects"][EQUIPMENT[candidate]]["zone"] == STAGING[EQUIPMENT[candidate]] and
            all(audit["objects"][EQUIPMENT[candidate]][field] is None for field in ("claim", "held_by", "use_lease"))]
        for candidate in alternatives:
            try:
                return self.begin_human_work(candidate)
            except CurrentRouteBlocked:
                continue
        for command in self._ordered_transport_choices("human"):
            try:
                if self._start_transport("human", command):
                    return
            except CurrentRouteBlocked:
                continue
        self._wait("human", "No currently available work or unclaimed route-feasible self-transport")

    def record(self, sample=None):
        objects = []
        for key in self.w.logical_keys+self.w.fixture_keys:
            item = self.w.items[key]
            objects.append(dict(id=key, position=[float(x) for x in item.translation],
                held_by=self.w.holder(key) if key in self.w.logical_keys else None))
        robot_action = "WAIT" if self.robot_job is None else self.robot_job["action"]+" "+self.robot_job["key"]
        if self.human_job is None:
            human_action = "WAIT"
        elif self.human_job["kind"] == "session_work":
            human_action = self.observed_human_work_action()
        else:
            human_action = self.human_job["action"]+" "+self.human_job["key"]+"/"+self.human_job["phase"]
        target = self.human_work_camera_target() if self.human_job is not None and self.human_job["kind"] == "session_work" else \
            current_human_camera_target(self.w.actor(1).base_pos, self.w.actor(1).ee_transform(0).translation)
        return self.recorder.capture(robot_action=robot_action, human_action=human_action,
            current_objects=objects, work_target=target, sample=sample)

    def native_terminal(self):
        evidence = self.flow.terminal_current_evidence(FINAL)
        passed = self.flow.current_terminal(evidence) if self.flow.terminal() else False
        return dict(evidence, pass_current=bool(passed), model_calls=self.qwen_client.count if getattr(self, "qwen_client", None) else 0,
            reference_allocation=self.allocation, current_state_not_ever_latch=True)

    def _flush(self, error):
        w = self.w
        for name, rows in (("actual_events.json", w.events), ("private_workflow_audit.json", self.flow.private_audit()),
                ("native_evidence_ack_readbacks.json", self.flow.private_native_evidence()),
                ("exercise_motion_samples.json", self.motion_rows), ("work_motion_samples.json", self.work_rows),
                ("human_transport_samples.json", self.transport_rows), ("native_routes.json", self.route_rows),
                ("native_clock_samples.json", w.native_clock_samples)):
            w.write(name, rows)
        jobs = {actor: None if job is None else {k: job.get(k) for k in ("kind", "phase", "work_kind", "action", "key", "source", "target")}
            for actor, job in (("human", self.human_job), ("robot", self.robot_job))}
        w.write("session_stop.json", dict(error=error, actual_tick=w.tick, native_seconds=self._clock(),
            current_jobs=jobs, both_hands_empty=w.hands_empty(), allocation=self.allocation,
            completed_human_transports=self._completed_human_transports,
            completed_robot_transports=self._completed_robot_transports,
            model_calls=self.qwen_client.count if getattr(self, "qwen_client", None) else 0,
            current_manipulation_physical_wait_count=len(self._current_manipulation_blocks),
            semantic_early_clear_attempt_count=sum(1 for e in self.flow.private_audit()["events"]
                if e.get("event") == "transport_attempt" and e.get("early_clear_attempt") is True),
            no_actor_role_gate=True, native_exit_proof="OPERATOR_ENTRYPOINT_PENDING", full_video_decode="PENDING"))

    def run_session(self):
        w = self.w
        self.require(w.tick == 0 and w.hands_empty(), "Session must start from validated empty-handed initial native state")
        self.recorder = SessionRecorderV2(w, self.protocol)
        start, error = self._clock(), None
        terminal = None
        try:
            self.record("initial")
            while self._clock()-start < self.max_seconds:
                w.step()
                self.flow.advance_clock(self._clock())
                # Human current choice first permits already-laid yoga while
                # robot prepares a weight. It also gives the declared human
                # allocation its first claim, not a different capability.
                self.advance_human()
                self.advance_robot()
                self.record(self.sample_name)
                self.sample_name = None
                if self.flow.terminal():
                    terminal = self.native_terminal()
                    if terminal["pass_current"]:
                        break
            if terminal is None:
                terminal = self.native_terminal()
            w.write("terminal_current_state.json", terminal)
            self.require(terminal["pass_current"], "Session stopped without whole-workflow current native terminal")
            return dict(status="SCRIPTED_SESSION_NATIVE_OBSERVED_INDEPENDENT_AUDIT_PENDING", model_calls=0,
                current_native_terminal_pass=True, actual_control_ticks=w.tick, native_seconds=self._clock(),
                human_transport_count=len(self._completed_human_transports), robot_transport_count=len(self._completed_robot_transports),
                allocation=self.allocation, new_motion_quality_and_uncut_video_audit="PENDING",
                physical_forces_or_liquid_validated=False)
        except BaseException as exc:
            error = repr(exc)
            if self.recorder.previous_tick != w.tick:
                try:
                    self.record("actual_failure")
                except BaseException as capture:
                    w.write("failure_capture_error.json", dict(error=repr(capture)))
            raise
        finally:
            try:
                self.recorder.close()
            finally:
                self._flush(error)

    run = run_session


# Human work authoring is a separate task-owned source. Importing it is pure;
# its explicit methods execute only on the supplied live native world.
from .exercise_session_human_work_v2 import HumanWorkMixin


class ExerciseSessionRuntimeV2(HumanWorkMixin, _SessionRuntimeCoreV2):
    pass
