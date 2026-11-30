"""Native geometry and motor execution for state-completion household tasks.

PACK is an explicitly authored oracle motor skill: native navigation and
grasping, followed by a reachable, nonoverlapping placement inside a real open
bin.  Contents use Habitat's existing KinematicRelationshipManager.  Success
is recomputed from native transforms and raycasts, never from action labels.
"""
import itertools
import math

import magnum as mn
import numpy as np
import habitat_sim

from habitat.sims.habitat_simulator.sim_utilities import (
    above, get_ao_link_id_map, get_bb_corners, get_obj_from_handle, get_obj_from_id,
)
from habitat_llm.agent.env.evaluation.predicate_wrappers import SimBasedPredicates

SUCCESS = "Successful execution!"


def parse_command(text, object_ids, container_ids, destination_ids):
    parts = text.strip().split()
    if len(parts) == 1 and parts[0] in {"WAIT", "FINISH"}:
        return parts[0], None, None
    if len(parts) != 3 or parts[0] not in {"MOVE", "PACK", "PLACE", "UNPACK"}:
        raise ValueError("Expected MOVE/PACK/PLACE/UNPACK object target, WAIT, or FINISH")
    verb, obj, target = parts
    if obj not in object_ids:
        raise ValueError("Unknown object: " + obj)
    if verb == "PACK":
        if target not in container_ids or obj in container_ids:
            raise ValueError("PACK requires a portable item and an open packing bin")
    elif target not in destination_ids:
        raise ValueError("MOVE/PLACE/UNPACK requires a furniture destination")
    return verb, obj, target


class StateWorld:
    def __init__(self, env, task):
        self.env, self.sim, self.task = env, env.sim, task
        self.defs = {r.get("id", r.get("key")): r for r in task["objects"]}
        self.objects = {oid: get_obj_from_handle(self.sim, row["object_handle"]) for oid, row in self.defs.items()}
        if any(obj is None for obj in self.objects.values()):
            raise ValueError("An authored object is missing from the native scene")
        self.by_handle = {o.handle: oid for oid, o in self.objects.items()}
        self.by_native_id = {o.object_id: oid for oid, o in self.objects.items()}
        self.names = {oid: env.full_world_graph.get_node_from_sim_handle(o.handle).name for oid, o in self.objects.items()}
        self.rotations = {oid: o.rotation for oid, o in self.objects.items()}
        self.containers = {r["id"]: r for r in task.get("containers", [])}
        self.destinations = {r["id"]: r for r in task["destinations"]}
        self.furniture = {}
        self.destination_names = {}
        self.target_by_handle = {}
        for did, row in self.destinations.items():
            handle = row.get("handle") or row.get("handles", row.get("destination_handles", []))[0]
            self.furniture[did] = get_obj_from_handle(self.sim, handle)
            self.destination_names[did] = env.full_world_graph.get_node_from_sim_handle(handle).name
            self.target_by_handle[handle] = did
        self.link_map = get_ao_link_id_map(self.sim)
        self.geometry_events = []
        self.packed_transforms = {}
        self.carried_corrections = 0
        assert self.sim._kinematic_mode, "Packed contents require the native kinematic relationship manager"

    def held(self, uid):
        ident = self.sim.agents_mgr[uid].grasp_mgr.snap_idx
        return self.by_native_id.get(ident)

    def corners_local(self, object_id, container_id):
        obj, box = self.objects[object_id], self.objects[container_id]
        transform = box.transformation.inverted() @ obj.transformation
        return np.asarray([transform.transform_point(p) for p in get_bb_corners(obj.aabb)], dtype=float)

    def bounds(self, container_id):
        row = self.containers[container_id]
        bounds = row.get("interior_bounds", row.get("local_bounds"))
        if bounds is None:
            raise ValueError("Missing authored bin interior bounds")
        return np.asarray(bounds, dtype=float)

    def inside_detail(self, object_id, container_id):
        if object_id == container_id or object_id in self.containers:
            return dict(inside=False, bounds_fit=False, native_inside=False)
        corners = self.corners_local(object_id, container_id)
        bounds = self.bounds(container_id)
        low, high = corners.min(axis=0), corners.max(axis=0)
        fits = bool(np.all(low >= bounds[0] - .006) and np.all(high <= bounds[1] + .006))
        native = bool(fits and SimBasedPredicates.is_inside(self.sim,
            [self.objects[object_id].handle], [self.objects[container_id].handle]).is_satisfied)
        held = object_id in [self.held(0), self.held(1)]
        return dict(inside=bool(fits and native and not held), bounds_fit=fits, native_inside=native,
            local_min=low.tolist(), local_max=high.tolist(), held=held)

    def supports(self, object_id):
        obj = self.objects[object_id]
        # `above` and upstream is_on_top report ALL downward intersections,
        # including a chair underneath a dining table. Check the nearest
        # collision surface close to the object's lowest world-space bound.
        # 6 cm is an explicit tolerance for scan meshes / oracle placement.
        parent = self.sim.kinematic_relationship_manager.relationship_graph.obj_to_parents.get(obj.object_id)
        points = np.asarray([obj.transformation.transform_point(p) for p in get_bb_corners(obj.aabb)])
        low, high = points.min(axis=0), points.max(axis=0)
        center = (low + high) / 2
        samples = [(center[0], center[2])]
        samples += [(x, z) for x in (low[0]+.003, high[0]-.003) for z in (low[2]+.003, high[2]-.003)]
        samples += [(center[0], low[2]+.003), (center[0], high[2]-.003),
                    (low[0]+.003, center[2]), (high[0]-.003, center[2])]
        ignore = {obj.object_id}
        for uid in (0, 1):
            data = self.sim.agents_mgr[uid]
            body = data.articulated_agent.sim_obj
            ignore.update([body.object_id, *body.link_object_ids.keys()])
        result = set()
        for x, z in samples:
            ray = habitat_sim.geo.Ray(mn.Vector3(float(x), float(low[1]+.025), float(z)), mn.Vector3(0, -1, 0))
            hits = self.sim.cast_ray(ray, max_distance=.085).hits
            hit = next((h for h in hits if h.object_id not in ignore), None)
            if hit is None:
                continue
            other = get_obj_from_id(self.sim, hit.object_id, self.link_map)
            if other is not None:
                ident = self.by_handle.get(other.handle, self.target_by_handle.get(other.handle))
                if ident is not None:
                    result.add(ident)
        if parent is not None:
            other = get_obj_from_id(self.sim, parent, self.link_map)
            ident = None if other is None else self.by_handle.get(other.handle, self.target_by_handle.get(other.handle))
            if ident in result:
                return [ident]
        return sorted(result)

    def observations(self, tick, active):
        held = {self.held(uid): uid for uid in (0, 1) if self.held(uid) is not None}
        objects, contains, geometry = [], {cid: [] for cid in self.containers}, []
        for oid, obj in self.objects.items():
            container_id = None
            for cid in self.containers:
                if oid in self.containers:
                    continue
                detail = self.inside_detail(oid, cid)
                if detail["inside"]:
                    contains[cid].append(oid); container_id = cid
                geometry.append(dict(object_id=oid, container_id=cid, **detail))
            support_ids = self.supports(oid) if oid not in held else []
            row = self.defs[oid]
            objects.append(dict(id=oid, handle=obj.handle, native_object_id=int(obj.object_id),
                name_en=row.get("object_en", row.get("label_en", oid)),
                name_ko=row.get("object_ko", row.get("label_ko", oid)),
                position=[float(x) for x in obj.translation], transformation=np.asarray(obj.transformation).tolist(),
                local_aabb=[list(obj.aabb.min), list(obj.aabb.max)],
                support_ids=support_ids, container_id=container_id, held_by=held.get(oid)))
        agents = []
        for uid in (0, 1):
            actor = self.sim.agents_mgr[uid].articulated_agent
            oid = self.held(uid)
            current = active.get(uid)
            primitive = None if current is None else current.get("primitive")
            agents.append(dict(uid=uid, base_position=[float(x) for x in actor.base_pos],
                base_rotation_y=float(actor.base_rot), held_object_id=oid,
                held_object_handle=None if oid is None else self.objects[oid].handle,
                is_grasped=bool(self.sim.agents_mgr[uid].grasp_mgr.is_grasped),
                action=None if primitive is None else dict(skill=primitive[0], argument=primitive[1])))
        by_id = {r["id"]: r for r in objects}
        containers = [dict(id=cid, contents=sorted(contains[cid]), support_ids=by_id[cid]["support_ids"],
            interior_bounds=self.bounds(cid).tolist()) for cid in self.containers]
        destinations = [dict(id=did, position=[float(x) for x in obj.translation]) for did, obj in self.furniture.items()]
        state = dict(t=tick, tick=tick, objects=objects, agents=agents, containers=containers,
            destinations=destinations, containment_geometry_for_audit_only=geometry)
        state["goals"] = [dict(goal, satisfied=self.goal_satisfied(goal, state)) for goal in self.task["goals"]]
        state["goal_flags"] = [r["satisfied"] for r in state["goals"]]
        state["success"] = bool(all(state["goal_flags"]) and not held)
        state["claims_for_audit_only"] = {str(uid): sorted(self.claims(current)) for uid, current in active.items() if current}
        return state

    @staticmethod
    def goal_satisfied(goal, state):
        relation = goal["relation"]
        objects = {r["id"]: r for r in state["objects"]}
        if relation == "empty_hands":
            return all(r["held_object_id"] is None for r in state["agents"])
        row = objects[goal["object_id"]]
        if relation == "inside":
            return bool(row["container_id"] == goal["target_id"] and row["held_by"] is None)
        if relation == "on":
            # A packed item is not a loose item on the supporting furniture.
            return bool(goal["target_id"] in row["support_ids"] and row["held_by"] is None and row["container_id"] is None)
        if relation == "contents_exact":
            actual = next(r["contents"] for r in state["containers"] if r["id"] == goal["object_id"])
            return sorted(actual) == sorted(goal.get("member_ids", goal.get("contents", [])))
        raise ValueError("Unknown final-state predicate: " + relation)

    @staticmethod
    def claims(macro):
        if not macro:
            return set()
        _, obj, target = macro["parsed"]
        return {x for x in (obj, target if macro["parsed"][0] == "PACK" else None) if x}

    def action_satisfied(self, text, state):
        verb, obj, target = parse_command(text, self.objects, self.containers, self.destinations)
        if verb in {"WAIT", "FINISH"}:
            return False
        relation = "inside" if verb == "PACK" else "on"
        return self.goal_satisfied(dict(relation=relation, object_id=obj, target_id=target), state)

    def make_macro(self, uid, text, tick):
        verb, obj, target = parse_command(text, self.objects, self.containers, self.destinations)
        if verb in {"WAIT", "FINISH"}:
            return None
        held, other = self.held(uid), self.held(1 - uid)
        if held is not None and held != obj:
            raise ValueError(f"Hands occupied by {held}; first MOVE/PLACE/PACK that held object")
        if other == obj:
            raise ValueError(f"Object {obj} is currently held by the other actor")
        if verb == "PACK" and target in (held, other):
            raise ValueError("Cannot pack into a currently carried bin")
        sequence = []
        if held is None:
            sequence += [("Navigate", self.names[obj]), ("Pick", self.names[obj])]
        if verb == "PACK":
            sequence += [("Navigate", self.names[target]), ("PackRelease", obj + " " + target)]
        else:
            sequence += [("Navigate", self.destination_names[target]),
                ("Place", f"{self.names[obj]}, on, {self.destination_names[target]}, None, None")]
        return dict(uid=uid, action=text, parsed=(verb, obj, target), start_tick=tick,
            sequence=sequence, primitive_index=0, primitive=sequence[0], primitive_start_tick=tick,
            attempts=0, result=None)

    def pack_release(self, uid, object_id, container_id, tick):
        """Place a held rigid object into a reachable, geometrically free interior."""
        grasp = self.sim.agents_mgr[uid].grasp_mgr
        if self.held(uid) != object_id:
            return "Failed PACK: requested object is not held"
        if container_id in (self.held(0), self.held(1)):
            return "Failed PACK: destination bin is moving in another actor's hand"
        obj, box = self.objects[object_id], self.objects[container_id]
        actor = self.sim.agents_mgr[uid].articulated_agent
        ee = np.asarray(actor.ee_transform().translation)
        center = np.asarray(box.translation)
        if np.linalg.norm(ee - center) > 2.0:
            return "Failed PACK: destination bin is out of oracle manipulation reach"
        original = mn.Matrix4(obj.transformation)
        bounds = self.bounds(container_id)
        existing = []
        for other in self.objects:
            if other != object_id and other not in self.containers and self.inside_detail(other, container_id)["inside"]:
                corners = self.corners_local(other, container_id)
                existing.append((corners.min(axis=0), corners.max(axis=0), other))
        chosen = None
        for yaw in (0, math.pi / 2, math.pi, math.pi * 1.5):
            obj.rotation = box.rotation * mn.Quaternion.rotation(mn.Rad(yaw), mn.Vector3.y_axis()) * self.rotations[object_id]
            obj.translation = box.translation
            local = self.corners_local(object_id, container_id)
            low, high = local.min(axis=0), local.max(axis=0)
            size = high - low
            if np.any(size > bounds[1] - bounds[0] - .008):
                continue
            lo, hi = bounds[0] - low + .005, bounds[1] - high - .005
            xs = np.linspace(lo[0], hi[0], max(2, int((hi[0]-lo[0])/.045)+1))
            zs = np.linspace(lo[2], hi[2], max(2, int((hi[2]-lo[2])/.045)+1))
            for x, z in itertools.product(xs, zs):
                offset = np.asarray([x, lo[1], z])
                trial_low, trial_high = low + offset, high + offset
                if any(np.all(trial_low < b + .006) and np.all(trial_high > a - .006) for a, b, _ in existing):
                    continue
                obj.translation = box.transformation.transform_point(mn.Vector3(offset))
                detail = self.inside_detail(object_id, container_id)
                if detail["bounds_fit"] and detail["native_inside"]:
                    chosen = (detail, offset.tolist()); break
            if chosen:
                break
        if chosen is None:
            obj.transformation = original
            return "Failed PACK: no nonoverlapping geometric placement fits inside the open bin"
        # Native grasp release and native containment propagation, with no
        # hidden goal checking or object-to-goal teleport in this motor skill.
        grasp.desnap(True)
        krm = self.sim.kinematic_relationship_manager
        krm.relationship_graph.add_relation(box.object_id, obj.object_id, "inside")
        krm.update_snapshots()
        self.packed_transforms[object_id] = (container_id, box.transformation.inverted() @ obj.transformation)
        detail = self.inside_detail(object_id, container_id)
        if not detail["inside"]:
            raise RuntimeError("Oracle PACK produced a non-contained placement")
        self.geometry_events.append(dict(t=tick, uid=uid, kind="pack_release", object_id=object_id,
            container_id=container_id, position=[float(x) for x in obj.translation],
            local_offset=chosen[1], geometry=detail, native_parent_id=int(box.object_id),
            native_child_id=int(obj.object_id), oracle_skill=True))
        return SUCCESS

    def maintain_packed_contents(self):
        """Preserve native local transforms across oracle placement sampling.

        Upstream OraclePlace changes a parent's transform and calls
        KRM.update_snapshots before its children have followed that change.
        Retain the measured placement-relative transform across this boundary.
        This is rigid kinematic carrying, not a goal-state correction: every
        packed item follows every destination, including incorrect ones.
        Picking an item detaches it through the native KRM parent removal.
        """
        krm = self.sim.kinematic_relationship_manager
        changed = False
        held = {self.held(0), self.held(1)}
        for oid, (cid, relative) in list(self.packed_transforms.items()):
            obj, box = self.objects[oid], self.objects[cid]
            if oid in held or krm.relationship_graph.obj_to_parents.get(obj.object_id) != box.object_id:
                del self.packed_transforms[oid]
                continue
            target = box.transformation @ relative
            if not np.allclose(np.asarray(obj.transformation), np.asarray(target), atol=1e-6):
                obj.transformation = target
                self.carried_corrections += 1
                changed = True
        if changed:
            krm.update_snapshots()


class StateEngine:
    def __init__(self, env, executor, task, deadline, record):
        self.env, self.executor, self.task = env, executor, task
        self.world = StateWorld(env, task)
        self.deadline, self.record = deadline, record
        self.tick = 0
        self.active = {0: None, 1: None}
        self.actions, self.primitive_events, self.human_events, self.trace = [], [], [], []
        self.human_completed, self.human_attempts = set(), {}
        self.human_retry_after, self.human_failed_signature = {}, {}
        self.done, self.stop_reason = False, None
        self.last_holds = {0: None, 1: None}
        self.grasps = []
        self._snapshot = None
        self.start_human()
        self.initial = self.snapshot()
        self.trace.append(self.initial)
        self.record(self.initial, boundary=True)

    def snapshot(self):
        if self._snapshot is None:
            self._snapshot = self.world.observations(self.tick, self.active)
        return self._snapshot

    def invalidate(self):
        self._snapshot = None

    @staticmethod
    def physical_signature(state):
        # Retrying a failed human operation becomes useful when another actor
        # changes object placement/occupancy, not merely because time passed.
        return tuple((r["id"], r["held_by"], r["container_id"], tuple(r["support_ids"]),
            tuple(round(x, 3) for x in r["position"]) if r["held_by"] is None else ()) for r in state["objects"])

    def start_human(self):
        if self.active[1] is not None or self.done:
            return
        state = self.snapshot()
        if state["success"]:
            return
        robot_claims = self.world.claims(self.active[0])
        for index, row in enumerate(self.task["human_plan"]):
            if index in self.human_completed:
                continue
            text = row if isinstance(row, str) else row["action"]
            if isinstance(row, dict) and self.tick < row.get("not_before_tick", 0):
                return
            if self.tick < self.human_retry_after.get(index, 0):
                continue
            if self.world.action_satisfied(text, state):
                self.human_completed.add(index)
                self.human_events.append(dict(t=self.tick, kind="skip_achieved", index=index, action=text))
                continue
            parts = parse_command(text, self.world.objects, self.world.containers, self.world.destinations)
            claims = {parts[1], parts[2] if parts[0] == "PACK" else None} - {None}
            if claims.intersection(robot_claims):
                continue
            if self.human_attempts.get(index, 0) >= 4:
                if self.human_failed_signature.get(index) == self.physical_signature(state):
                    continue
                self.human_attempts[index] = 0
                self.human_events.append(dict(t=self.tick, kind="retry_after_world_change", index=index, action=text))
            if isinstance(row, dict) and any(not self.world.goal_satisfied(g, state) for g in row.get("requires", [])):
                continue
            try:
                macro = self.world.make_macro(1, text, self.tick)
            except ValueError:
                continue
            if macro is None:
                continue
            macro["human_index"] = index
            self.human_attempts[index] = self.human_attempts.get(index, 0) + 1
            self.active[1] = macro
            self.human_events.append(dict(t=self.tick, kind="dispatch", index=index, action=text))
            self.invalidate()
            return

    def finish_macro(self, uid, result):
        macro = self.active[uid]
        if macro is None:
            return
        event = dict(uid=uid, action=macro["action"], start_tick=macro["start_tick"], end_tick=self.tick,
            t=macro["start_tick"], duration=self.tick-macro["start_tick"], result=result,
            executed_primitives=macro.get("executed_primitives", []))
        self.actions.append(event)
        if uid == 1:
            index = macro["human_index"]
            self.human_events.append(dict(kind="completed", index=index, completed_tick=self.tick, **event))
            if result == SUCCESS:
                self.human_completed.add(index)
            else:
                self.human_retry_after[index] = self.tick + 120
                self.human_failed_signature[index] = self.physical_signature(self.snapshot())
        self.active[uid] = None
        self.invalidate()

    def acknowledge(self, uid, result):
        macro = self.active[uid]
        primitive = macro["primitive"]
        event = dict(uid=uid, skill=primitive[0], argument=primitive[1], started_at=macro["primitive_start_tick"],
            finished_at=self.tick, response=result, parent_action=macro["action"])
        self.primitive_events.append(event)
        macro.setdefault("executed_primitives", []).append(event)
        self.invalidate()
        if result != SUCCESS:
            self.finish_macro(uid, result)
            return
        macro["primitive_index"] += 1
        if macro["primitive_index"] >= len(macro["sequence"]):
            self.finish_macro(uid, SUCCESS)
            return
        macro["primitive"] = macro["sequence"][macro["primitive_index"]]
        macro["primitive_start_tick"] = self.tick

    def observe_grasps(self):
        for uid in (0, 1):
            held = self.world.held(uid)
            if self.last_holds[uid] != held:
                self.grasps.append(dict(t=self.tick, uid=uid, before=self.last_holds[uid], after=held))
                self.last_holds[uid] = held

    def advance(self):
        self.start_human()
        # Cancel a human pickup if the robot completed or now owns that item
        # while the human was navigating. This is a declared fixed policy.
        human = self.active[1]
        if human and human["primitive"][0] == "Pick" and self.world.held(1) is None:
            state = self.snapshot()
            if self.world.action_satisfied(human["action"], state):
                self.finish_macro(1, "Skipped: already achieved before picking")
                self.start_human()
            elif human["parsed"][1] in self.world.claims(self.active[0]):
                index = human["human_index"]
                self.finish_macro(1, "Deferred before picking: robot currently handling this object")
                self.human_attempts[index] = max(0, self.human_attempts[index]-1)
                self.start_human()
        for uid in (0, 1):
            macro = self.active[uid]
            if macro and macro["primitive"][0] == "PackRelease":
                _, obj, target = macro["parsed"]
                self.acknowledge(uid, self.world.pack_release(uid, obj, target, self.tick))
        actions = {uid: (*macro["primitive"], "") for uid, macro in self.active.items()
            if macro is not None and macro["primitive"][0] != "PackRelease"}
        self.executor.last_high_level_actions = actions.copy()
        low, replies = self.executor.process_high_level_actions(actions, self.env.get_observations()) if actions else ({}, {})
        self.invalidate(); self.observe_grasps()
        for uid, result in replies.items():
            if result and self.active.get(uid) is not None:
                self.acknowledge(uid, result)
        if not low:
            low = {0: np.zeros(self.env.action_space.shape, dtype=np.float32)}
        obs, _, native_done, _ = self.env.step(low)
        self.world.maintain_packed_contents()
        self.env.batch = self.env.parse_observations(obs)
        self.tick += 1
        self.invalidate(); self.observe_grasps()
        state = self.snapshot()
        self.trace.append(state)
        self.record(state)
        if state["success"]:
            # A successful native Place can make the goal true on its release
            # tick, one callback poll before its acknowledgement. Poll only;
            # do not invent an extra physical transition or a success reply.
            pending = {uid: (*m["primitive"], "") for uid, m in self.active.items()
                if m and m["primitive"][0] == "Place" and self.world.held(uid) is None}
            if pending:
                self.executor.last_high_level_actions = pending.copy()
                _, replies = self.executor.process_high_level_actions(pending, self.env.get_observations())
                for uid, result in replies.items():
                    if result and self.active.get(uid) is not None:
                        self.acknowledge(uid, result)
            self.done, self.stop_reason = True, "goal_complete"
        elif bool(np.asarray(native_done).any()):
            self.done, self.stop_reason = True, "native_terminated"
        elif self.tick >= self.deadline:
            self.done, self.stop_reason = True, "simulation_budget"
        for uid, macro in list(self.active.items()):
            if macro and self.tick-macro["primitive_start_tick"] >= 1500:
                self.finish_macro(uid, "Failed execution: primitive time budget exceeded")
                # The failure is recorded; no hidden release or replacement is
                # applied. The next public MOVE/PACK can recover held objects.

    def step(self, text, wait_ticks=120):
        if self.done:
            raise ValueError("Episode already terminated")
        start, initial_count = self.tick, len(self.actions)
        parse_error = None
        try:
            verb, _, _ = parse_command(text, self.world.objects, self.world.containers, self.world.destinations)
            self.active[0] = self.world.make_macro(0, text, self.tick)
            self.invalidate()
        except ValueError as error:
            verb, parse_error = "WAIT", str(error)
        if verb == "FINISH" and parse_error is None:
            # FINISH is a terminal declaration, not a hidden 120-tick grace
            # period in which the resident can finish the remaining work.
            self.done, self.stop_reason = True, "robot_finish"
            self.invalidate()
            state = self.snapshot()
            self.record(state, boundary=True)
            event = dict(uid=0, action=text, t=start, start_tick=start, end_tick=self.tick,
                duration=0, result="Robot declared FINISH; simulation stopped immediately", parse_error=None)
            return dict(state=state, event=event, done=True, stop_reason=self.stop_reason)
        limit = 12 if parse_error else max(1, min(120, int(wait_ticks))) if verb in {"WAIT", "FINISH"} else 6000
        while not self.done and self.tick-start < limit:
            self.advance()
            if verb not in {"WAIT", "FINISH"} and self.active[0] is None:
                break
        own = [row for row in self.actions[initial_count:] if row["uid"] == 0]
        result = ("Invalid action: " + parse_error if parse_error else own[-1]["result"] if own else
            "Robot declared FINISH" if verb == "FINISH" else "Waited for native simulation steps")
        if verb == "FINISH" and not self.done:
            self.done, self.stop_reason = True, "robot_finish"
        if self.active[0] and not self.done:
            self.finish_macro(0, "Failed execution: macro time budget exceeded")
            result = "Failed execution: macro time budget exceeded"
        event = dict(uid=0, action=text, t=start, start_tick=start, end_tick=self.tick,
            duration=self.tick-start, result=result, parse_error=parse_error)
        self.invalidate()
        state = self.snapshot()
        self.record(state, boundary=True)
        return dict(state=state, event=event, done=self.done, stop_reason=self.stop_reason)

    def finish(self, reason):
        self.invalidate()
        state = self.snapshot()
        self.record(state, boundary=True)
        return dict(ticks=self.tick, steps=self.tick, initial=self.initial, final=state, trace=self.trace,
            actions=self.actions, human_events=self.human_events, primitive_events=self.primitive_events,
            grasps=self.grasps, geometry_events=self.world.geometry_events,
            carried_content_transform_corrections=self.world.carried_corrections,
            pending_actions=[dict(uid=uid, action=m["action"], current_primitive=m["primitive"],
                start_tick=m["start_tick"]) for uid, m in self.active.items() if m],
            stop_reason=self.stop_reason or reason, success=state["success"],
            protocol="household_final_state_native_v1",
            manipulation_abstraction="Native oracle motor skills; authored geometry-checked PACK release; native kinematic carried contents",
            human_policy="Fixed declared action list, skip achieved/claimed; failures back off 120 ticks, four attempts per unchanged physical state; same policy in reference and model")
