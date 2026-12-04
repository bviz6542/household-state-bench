"""Native-FK seated static packing pose; no simulator/model is launched here.

Leg and arm rotations use each native spherical joint's xyzw position slice.
No standing reach-mocap root is copied over the seated body. This is a pose
authoring helper, not a sit/stand animation or contact/comfort validation.
NumPy and Magnum are imported lazily when the helper is actually called.

The quaternion increment and bounded arm-FK refinement approach are adapted
from the project's earlier partnr_bridge/dinner_visuals_v2.py helpers
_quaternion_increment/_refine_native_hands. Those helpers are not imported or
required at runtime. Native spherical-joint names were checked against the
root-provided female_0.urdf; no fixed local-axis sign is presumed.
"""
from __future__ import annotations

import math
from pathlib import Path


def _xyz(value, name):
    result = tuple(float(x) for x in value)
    if len(result) != 3 or not all(math.isfinite(x) for x in result):
        raise ValueError(name + " must contain three finite world coordinates")
    return result


def _q_increment(q, axis, angle):
    """Postmultiply a native xyzw quaternion by a local-axis increment."""
    import numpy as np
    q = np.asarray(q, dtype=float)
    norm = float(np.linalg.norm(q))
    if norm < 1e-10 or axis not in (0, 1, 2):
        raise ValueError("Invalid native quaternion/axis")
    q = q/norm
    v = np.zeros(3)
    v[axis] = math.sin(angle/2)
    s = math.cos(angle/2)
    out = np.r_[q[3]*v+s*q[:3]+np.cross(q[:3], v), q[3]*s-np.dot(q[:3], v)]
    return out/np.linalg.norm(out)


def _world_transform(node):
    value = node.absolute_transformation
    return value() if callable(value) else value


def _link_position(human, link):
    import numpy as np
    return np.asarray(_world_transform(human.sim_obj.get_link_scene_node(link)).translation,
                      dtype=float)


def _named_links(human):
    return {human.sim_obj.get_link_name(link).lower(): int(link)
            for link in human.sim_obj.get_link_ids()}


def _find_link(names, side, part, required=True):
    candidates = [name for name in names
                  if name in (side+"_"+part, side+part, side[0]+"_"+part)]
    if len(candidates) != 1:
        if not required:
            return None
        raise ValueError("Expected one actual native " + side + " " + part + " link")
    return names[candidates[0]]


def _joint_groups(human, links):
    groups = []
    for link in dict.fromkeys(links):
        count = int(human.sim_obj.get_link_num_joint_pos(link))
        if count != 4:
            raise ValueError("Expected native spherical xyzw joint: " + human.sim_obj.get_link_name(link))
        groups.append({"name": human.sim_obj.get_link_name(link), "link_id": link,
                       "start": int(human.sim_obj.get_link_joint_pos_offset(link)), "count": count})
    return groups


def dangling_leg_targets(hip, thigh_length, shin_length, forward):
    """One measured-length seated target: horizontal thigh, vertical lower leg."""
    import numpy as np
    hip=np.asarray(_xyz(hip,'hip'));direction=np.asarray(_xyz(forward,'forward'))
    upper,lower=float(thigh_length),float(shin_length)
    if (not all(math.isfinite(x) and x>0 for x in (upper,lower))
            or direction[1]!=0 or np.linalg.norm(direction)==0):
        raise ValueError('Measured positive leg lengths and horizontal facing required')
    knee=hip+direction/np.linalg.norm(direction)*upper
    return knee,knee+np.asarray([0.,-lower,0.])


def reachable_knee_target(hip, ankle, thigh_length, shin_length, forward):
    """Exact two-link knee, selecting the forward-bending sphere intersection.

    The hip and floor-constrained ankle are fixed. This never extends a bone,
    moves the floor, or hides an unreachable seat by changing a fit threshold.
    """
    import numpy as np
    hip = np.asarray(_xyz(hip, "hip"))
    ankle = np.asarray(_xyz(ankle, "ankle"))
    forward = np.asarray(_xyz(forward, "forward"))
    upper, lower = float(thigh_length), float(shin_length)
    if not all(math.isfinite(x) and x > 0 for x in (upper, lower)):
        raise ValueError("Actual leg segment lengths must be positive and finite")
    delta = ankle-hip
    distance = float(np.linalg.norm(delta))
    if distance < 1e-8 or distance > upper+lower+1e-6 or distance < abs(upper-lower)-1e-6:
        raise ValueError("Unreachable seated hip/ankle: separation=%.4fm thigh=%.4fm shin=%.4fm"
                         % (distance, upper, lower))
    direction = delta/distance
    bend = forward-direction*float(np.dot(forward, direction))
    if np.linalg.norm(bend) < 1e-8:
        up = np.asarray([0., 1., 0.])
        bend = up-direction*float(np.dot(up, direction))
    if np.linalg.norm(bend) < 1e-8:
        raise ValueError("A finite knee-bending plane is required")
    bend /= np.linalg.norm(bend)
    along = (upper**2-lower**2+distance**2)/(2*distance)
    height = math.sqrt(max(0., upper**2-along**2))
    return hip+direction*along+bend*height


def _arm_groups(human, names, side):
    # Named native metadata is deliberately used instead of mocap-array offsets.
    links = [_find_link(names, side, part, required=False)
             for part in ("collar", "shoulder", "elbow", "wrist")]
    if any(_find_link(names, side, part, required=False) is None
           for part in ("shoulder", "elbow")):
        raise ValueError("Native shoulder/elbow metadata unavailable")
    return _joint_groups(human, [x for x in links if x is not None])


def _solve_fk(pose, groups, measure, targets, *, iterations=70, tolerance=.015):
    """Bounded damped positional IK; only the supplied joint slices may change."""
    import numpy as np
    targets = np.asarray(targets, dtype=float).reshape(-1)
    variables = [(g["start"], axis) for g in groups for axis in range(3)]
    if not variables:
        raise ValueError("No native joints available for FK fitting")
    joints = np.asarray(pose.joints, dtype=float).copy()
    epsilon, damping = .008, .035
    history = []
    for _ in range(int(iterations)):
        pose.joints = joints.tolist()
        pose.apply()
        actual = np.asarray(measure(), dtype=float).reshape(-1)
        error = targets-actual
        distance = float(np.linalg.norm(error))
        history.append(distance)
        if distance <= tolerance:
            break
        columns = []
        for start, axis in variables:
            candidate = joints.copy()
            candidate[start:start+4] = _q_increment(candidate[start:start+4], axis, epsilon)
            pose.joints = candidate.tolist()
            pose.apply()
            columns.append((np.asarray(measure()).reshape(-1)-actual)/epsilon)
        pose.joints = joints.tolist()
        pose.apply()
        jac = np.stack(columns, axis=1)
        step = jac.T @ np.linalg.solve(jac@jac.T+np.eye(len(error))*damping**2, error)
        largest = max(float(np.linalg.norm(step[i:i+3])) for i in range(0, len(step), 3))
        if largest > .22:
            step *= .22/largest
        accepted = False
        for fraction in (1., .5, .25, .1):
            candidate = joints.copy()
            for (start, axis), amount in zip(variables, step*fraction):
                candidate[start:start+4] = _q_increment(candidate[start:start+4], axis, float(amount))
            pose.joints = candidate.tolist()
            pose.apply()
            if float(np.linalg.norm(targets-np.asarray(measure()).reshape(-1))) < distance-1e-7:
                joints, accepted = candidate, True
                break
        if not accepted:
            break
    pose.joints = joints.tolist()
    pose.apply()
    return {"method": "native_FK_finite_difference_quaternion_IK",
            "joint_names": [g["name"] for g in groups], "iterations": len(history),
            "initial_error_m": history[0] if history else None,
            "final_error_m": float(np.linalg.norm(targets-np.asarray(measure()).reshape(-1)))}


def _urdf_visual_boxes(path):
    """Read actual URDF box corners with origin Rz(yaw) Ry(pitch) Rx(roll)."""
    import hashlib
    import xml.etree.ElementTree as ET
    import numpy as np
    path = Path(path)
    document = ET.parse(path).getroot()
    boxes = {}
    for link in document.findall("link"):
        name = link.attrib["name"].lower()
        if not any(part in name for part in ("ankle", "foot", "toe")):
            continue
        for visual in link.findall("visual"):
            box = visual.find("geometry/box")
            if box is None:
                continue
            size = np.asarray(_xyz(box.attrib["size"].split(), "URDF box size"))
            if np.any(size <= 0):
                raise ValueError("URDF box dimensions must be positive")
            origin = visual.find("origin")
            attrs = {} if origin is None else origin.attrib
            offset = np.asarray(_xyz(attrs.get("xyz", "0 0 0").split(), "URDF visual origin"))
            roll, pitch, yaw = _xyz(attrs.get("rpy", "0 0 0").split(), "URDF visual rpy")
            cr, sr = math.cos(roll), math.sin(roll)
            cp, sp = math.cos(pitch), math.sin(pitch)
            cy, sy = math.cos(yaw), math.sin(yaw)
            rx = np.asarray([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
            ry = np.asarray([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            rz = np.asarray([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            rotation = rz@ry@rx
            corners = [(rotation@np.asarray([x, y, z])+offset).tolist()
                       for x in (-size[0]/2, size[0]/2)
                       for y in (-size[1]/2, size[1]/2)
                       for z in (-size[2]/2, size[2]/2)]
            boxes.setdefault(name, []).append(corners)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "boxes": boxes}


def _feet_geometry(human, names, urdf_geometry=None):
    """Actual scene-node or URDF visual boxes through native FK, not skin."""
    import numpy as np
    import magnum as mn
    rows = []
    getter = getattr(human.sim_obj, "get_link_visual_scene_nodes", None)
    for name, link in names.items():
        if not any(part in name for part in ("ankle", "foot", "toe")):
            continue
        points = []
        source = "native_visual_scene_node_bounds"
        for node in (getter(link) if getter is not None else []):
            box = getattr(node, "cumulative_bb", None)
            if callable(box):
                box = box()
            if box is None:
                continue
            low, high = np.asarray(box.min), np.asarray(box.max)
            if not np.isfinite(np.r_[low, high]).all() or np.any(high < low):
                continue
            matrix = _world_transform(node)
            points.extend(np.asarray(matrix.transform_point(mn.Vector3(float(x), float(y), float(z))))
                          for x in (low[0], high[0]) for y in (low[1], high[1])
                          for z in (low[2], high[2]))
        if not points and urdf_geometry is not None:
            matrix = _world_transform(human.sim_obj.get_link_scene_node(link))
            for corners in urdf_geometry["boxes"].get(name, []):
                points.extend(np.asarray(matrix.transform_point(mn.Vector3(p))) for p in corners)
            source = "actual_URDF_skeleton_visual_box_via_native_link_FK"
        if points:
            values = np.asarray(points)
            rows.append({"link": name, "min_world": values.min(0).tolist(),
                         "max_world": values.max(0).tolist(), "geometry_source": source,
                         "full_skin_geometry": False})
    return rows


class SeatedPose:
    def apply(self):
        self.human.set_joint_transform(list(self.joints), self.offset, self.base)
        self.human.update()
        return self

    def restore(self):
        joints, offset, base = self.original
        self.human.set_joint_transform(list(joints), offset, base)
        self.human.update()

    def audit(self):
        import numpy as np
        hips = [_link_position(self.human, leg["hip"]) for leg in self.legs]
        pelvis = np.mean(hips, axis=0)
        hands = [np.asarray(self.human.ee_transform(i).translation) for i in (0, 1)]
        hand_errors = [float(np.linalg.norm(p-t)) for p, t in zip(hands, self.hand_targets)]
        feet = _feet_geometry(self.human, self.names, self.urdf_geometry)
        feet_min = min((x["min_world"][1] for x in feet), default=None)
        leg_rows = []
        for side, leg in zip(("left", "right"), self.legs):
            hip, knee, ankle = [_link_position(self.human, leg[x]) for x in ("hip", "knee", "ankle")]
            a, b = hip-knee, ankle-knee
            cosine = float(np.dot(a, b)/max(np.linalg.norm(a)*np.linalg.norm(b), 1e-12))
            leg_rows.append({"side": side, "hip_world": hip.tolist(), "knee_world": knee.tolist(),
                             "ankle_world": ankle.tolist(),
                             "knee_angle_degrees": math.degrees(math.acos(max(-1., min(1., cosine)))),
                             "knee_forward_of_hip_m": float(np.dot(knee-hip, self.forward))})
        feet_clear = feet_min is not None and feet_min >= self.floor_y-.003
        lower_fit = all(55 <= x["knee_angle_degrees"] <= 135
                        and x["knee_forward_of_hip_m"] >= .20
                        and abs(x["hip_world"][1]-x["knee_world"][1]) < .20 for x in leg_rows)
        gap = float(pelvis[1]-self.seat_world[1])
        return {"method": "native_seated_lower_body_and_fixed_root_arm_FK_IK",
                "human_uid": self.human_uid, "static_pose": True, "visual_only": True,
                "sit_stand_transition_implemented": False, "physical_contact_validated": False,
                "seat_world": list(self.seat_world), "floor_y": self.floor_y,
                "pelvis_reference": "midpoint of actual left/right hip joint world origins; not buttock mesh contact",
                "pelvis_world": pelvis.tolist(), "pelvis_above_seat_m": gap,
                "requested_pelvis_above_seat_m": self.pelvis_above_seat,
                "root_floor_correction_m": self.root_floor_correction,
                "legs": leg_rows, "foot_visual_world_bounds": feet,
                "foot_geometry_scope": "Native/URDF skeleton visual boxes, not the full skinned body or contact validation",
                "foot_URDF_source": None if self.urdf_geometry is None else {
                    "path": self.urdf_geometry["path"], "sha256": self.urdf_geometry["sha256"]},
                "lowest_foot_visual_y": feet_min, "feet_nonpenetrating": bool(feet_clear),
                "hands_world": [p.tolist() for p in hands],
                "hand_fitting_requested": getattr(self,"hand_fitting_requested",True),
                "foot_support_mode": getattr(self,"foot_support_mode",'floor'),
                "hand_targets_world": [t.tolist() for t in self.hand_targets],
                "hand_target_errors_m": hand_errors, "hand_target_distances_m": hand_errors,
                "lower_body_fit": bool(lower_fit),
                "packing_work_pose_fit": bool(lower_fit and feet_clear and max(hand_errors) <= self.hand_tolerance
                                              and abs(gap-self.pelvis_above_seat) <= .045),
                "joint_metadata": self.joint_metadata, "fitting": self.fitting}


class StandingReachPose(SeatedPose):
    """Refinement of an already applied reach pose; restores that input pose."""
    def audit(self):
        import numpy as np
        actual = np.asarray(self.human.ee_transform(self.hand).translation, dtype=float)
        error = float(np.linalg.norm(actual-self.target))
        root_error = float(np.max(np.abs(np.asarray(self.human.base_transformation)-np.asarray(self.base))))
        return {"method": "mocap_seeded_fixed_root_native_FK_reach_refinement",
                "human_uid": self.human_uid, "hand": self.hand,
                "target_world": self.target.tolist(), "actual_hand_world": actual.tolist(),
                "hand_target_distance_m": error, "hand_target_errors_m": [error],
                "initial_hand_target_distance_m": self.initial_error,
                "tolerance_m": self.tolerance, "reach_fit": error <= self.tolerance,
                "base_transform_max_error": root_error, "root_or_target_shifted": False,
                "spine_refinement_used": self.spine_used,
                "static_pose": True, "physical_contact_validated": False,
                "fitting": self.fitting, "joint_metadata": self.joint_metadata,
                "restore_scope": "Pose immediately before refinement; restore outer mocap helper separately if needed."}


def refine_standing_reach(env, target, human_uid=1, hand=0, *, tolerance=.12,
                          allow_spine=True, arm_iterations=65, spine_iterations=70,
                          strict=True):
    """Fit the current native reach; never shift its target, base or pelvis.

    Call after applying the original reach-mocap helper. Arm-only fitting is
    attempted first. If necessary, native spherical spine joints are included
    with the same finite-difference FK solver. This produces no physics tick.
    """
    import numpy as np
    import magnum as mn
    if hand not in (0, 1) or not 0 < float(tolerance) <= .25:
        raise ValueError("Invalid hand or reach tolerance")
    sim = getattr(env, "sim", env)
    human = sim.agents_mgr[int(human_uid)].articulated_agent
    pose = StandingReachPose()
    pose.human, pose.human_uid, pose.hand = human, int(human_uid), int(hand)
    pose.original = (list(human.sim_obj.joint_positions), mn.Matrix4(human.offset_transform),
                     mn.Matrix4(human.base_transformation))
    pose.joints, pose.offset, pose.base = pose.original
    pose.joints = list(pose.joints)
    pose.target, pose.tolerance = np.asarray(_xyz(target, "reach target")), float(tolerance)
    pose.fitting, pose.joint_metadata, pose.spine_used = [], [], False
    pose.initial_error = float(np.linalg.norm(np.asarray(human.ee_transform(hand).translation)-pose.target))
    try:
        names = _named_links(human)
        arms = _arm_groups(human, names, "left" if hand == 0 else "right")
        measure = lambda: np.asarray(human.ee_transform(hand).translation, dtype=float)
        pose.fitting.append(_solve_fk(pose, arms, measure, pose.target,
                                      iterations=arm_iterations, tolerance=min(.02, pose.tolerance)))
        pose.joint_metadata = list(arms)
        if np.linalg.norm(measure()-pose.target) > pose.tolerance and allow_spine:
            links = [names[n] for n in ("spine1", "spine2", "spine3") if n in names]
            if links:
                groups = _joint_groups(human, links)+arms
                pose.fitting.append(_solve_fk(pose, groups, measure, pose.target,
                                              iterations=spine_iterations, tolerance=min(.025, pose.tolerance)))
                pose.joint_metadata, pose.spine_used = groups, True
        pose.apply()
        audit = pose.audit()
        if strict and not audit["reach_fit"]:
            raise RuntimeError("Native standing reach fit failed: error=%.4fm tolerance=%.4fm target=%s actual=%s"
                               % (audit["hand_target_distance_m"], pose.tolerance,
                                  audit["target_world"], audit["actual_hand_world"]))
        return pose
    except BaseException:
        pose.restore()
        raise


def set_seated_pose(env, human_uid, seat_world, table_target, *, hand_targets=None,
                    facing_yaw=None, floor_y=None, pelvis_above_seat=.10,
                    hand_tolerance=.08, leg_iterations=70, arm_iterations=65,
                    urdf_path=None, fit_hands=True, foot_support='floor'):
    """Author/apply a seated native pose and return apply/audit/restore object.

    seat_world is the actual seat-top centre, in world metres. floor_y defaults
    to the humanoid's original base ground height. Both hands fit world targets
    without copying a standing mocap root, spine, hip or leg pose. Always inspect
    audit()['packing_work_pose_fit'] and the rendered native probe before use.
    Supply the actual humanoid urdf_path for old bindings without native visual
    scene-node access. No foot clearance is assumed when geometry is missing.
    This function samples native FK only; it does not advance physics or tasks.
    """
    import numpy as np
    import magnum as mn
    if type(fit_hands) is not bool:raise ValueError('Explicit hand-fitting switch required')
    if foot_support not in ('floor','dangling'):raise ValueError('Unknown seated foot-support mode')
    seat, table = np.asarray(_xyz(seat_world, "seat_world")), np.asarray(_xyz(table_target, "table_target"))
    if not .02 <= float(pelvis_above_seat) <= .25 or not 0 < float(hand_tolerance) <= .25:
        raise ValueError("Invalid pelvis clearance or hand tolerance")
    sim = getattr(env, "sim", env)
    human = sim.agents_mgr[int(human_uid)].articulated_agent
    original = (list(human.sim_obj.joint_positions), mn.Matrix4(human.offset_transform),
                mn.Matrix4(human.base_transformation))
    pose = SeatedPose()
    pose.human, pose.human_uid, pose.original = human, int(human_uid), original
    pose.floor_y = float(human.base_pos[1] if floor_y is None else floor_y)
    if not math.isfinite(pose.floor_y):
        raise ValueError("floor_y must be finite")
    pose.seat_world, pose.pelvis_above_seat = seat, float(pelvis_above_seat)
    pose.hand_tolerance, pose.root_floor_correction, pose.fitting = float(hand_tolerance), 0., []
    pose.foot_support_mode=foot_support
    try:
        if urdf_path is None:
            config = getattr(sim, "habitat_config", None)
            try:
                agent_name = config.agents_order[int(human_uid)]
                candidate = Path(config.agents[agent_name].articulated_agent_urdf)
                if candidate.is_file():
                    urdf_path = candidate
            except (AttributeError, KeyError, TypeError):
                pass
        pose.urdf_geometry = _urdf_visual_boxes(urdf_path) if urdf_path is not None else None
        forward = table-seat
        forward[1] = 0
        if np.linalg.norm(forward) < 1e-5:
            raise ValueError("Seat and table target need a horizontal facing direction")
        forward /= np.linalg.norm(forward)
        yaw = math.atan2(-forward[2], forward[0]) if facing_yaw is None else float(facing_yaw)
        if not math.isfinite(yaw):
            raise ValueError("Facing yaw must be finite")
        human.base_rot = yaw
        human.update()
        pose.forward = np.asarray([math.cos(yaw), 0., -math.sin(yaw)])
        right = np.cross(pose.forward, [0., 1., 0.])
        targets = hand_targets if hand_targets is not None else [table-right*.10, table+right*.10]
        if len(targets) != 2:
            raise ValueError("Exactly two hand targets are required")
        pose.hand_targets = [np.asarray(_xyz(x, "hand target")) for x in targets]
        pose.offset, pose.base = mn.Matrix4(), mn.Matrix4(human.base_transformation)
        pose.joints = list(human.rest_joints if human.rest_joints is not None else original[0])
        pose.names = _named_links(human)
        pose.legs = [{part: _find_link(pose.names, side, part) for part in ("hip", "knee", "ankle")}
                     for side in ("left", "right")]
        for side, leg in zip(("left", "right"), pose.legs):
            leg["foot"] = _find_link(pose.names, side, "foot", required=False)
        pose.apply()
        pelvis = np.mean([_link_position(human, leg["hip"]) for leg in pose.legs], axis=0)
        desired = seat+np.asarray([0., pose.pelvis_above_seat, 0.])
        pose.base.translation += mn.Vector3(desired-pelvis)
        pose.apply()
        all_groups = []
        for side, leg in zip(("left", "right"), pose.legs):
            hip, knee, ankle = [_link_position(human, leg[p]) for p in ("hip", "knee", "ankle")]
            thigh, shin = np.linalg.norm(knee-hip), np.linalg.norm(ankle-knee)
            foot_rows = [x for x in _feet_geometry(human, pose.names, pose.urdf_geometry) if side in x["link"]]
            sole_offset = (ankle[1]-min(x["min_world"][1] for x in foot_rows)) if foot_rows else .085
            if foot_support=='dangling':
                knee_target,ankle_target=dangling_leg_targets(hip,thigh,shin,pose.forward)
            else:
                ankle_y = pose.floor_y+.004+max(.025, float(sole_offset))
                ankle_target = hip+pose.forward*(thigh*.90)
                ankle_target[1] = ankle_y
                knee_target = reachable_knee_target(hip, ankle_target, thigh, shin, pose.forward)
            observed_links, goals = [leg["knee"], leg["ankle"]], [knee_target, ankle_target]
            if leg["foot"] is not None:
                foot = _link_position(human, leg["foot"])
                foot_delta = foot-ankle
                length = float(np.linalg.norm(foot_delta[[0, 2]]))
                foot_target = ankle_target+pose.forward*length
                foot_target[1] += float(foot_delta[1])
                observed_links.append(leg["foot"])
                goals.append(foot_target)
            groups = _joint_groups(human, [leg[x] for x in ("hip", "knee", "ankle")])
            all_groups.extend(groups)
            measure = lambda links=observed_links: np.concatenate([_link_position(human, x) for x in links])
            fit = _solve_fk(pose, groups, measure, np.concatenate(goals), iterations=leg_iterations, tolerance=.02)
            fit.update(side=side, stage="seated_leg_fit", target_links=observed_links,
                       foot_support_mode=foot_support,measured_thigh_m=float(thigh),measured_shin_m=float(shin),
                       fixed_knee_target_world=knee_target.tolist(),fixed_ankle_target_world=ankle_target.tolist())
            pose.fitting.append(fit)
        feet = _feet_geometry(human, pose.names, pose.urdf_geometry)
        if feet and foot_support=='floor':
            deficit = pose.floor_y+.002-min(x["min_world"][1] for x in feet)
            # A small render-geometry clearance adjustment is explicit and audited.
            # Large errors remain failed-fit evidence; do not float the whole body.
            if 0 < deficit <= .03:
                pose.base.translation += mn.Vector3(0., float(deficit), 0.)
                pose.root_floor_correction = float(deficit)
                pose.apply()
        body_joints = list(pose.joints)
        for hand, side in enumerate(("left", "right") if fit_hands else ()):
            groups = _arm_groups(human, pose.names, side)
            all_groups.extend(groups)
            measure = lambda index=hand: np.asarray(human.ee_transform(index).translation)
            fit = _solve_fk(pose, groups, measure, pose.hand_targets[hand],
                            iterations=arm_iterations, tolerance=.012)
            fit.update(hand=hand, stage="seated_fixed_body_hand_fit")
            pose.fitting.append(fit)
        leg_indices = [i for leg in pose.legs for g in _joint_groups(human, [leg[x] for x in ("hip", "knee", "ankle")])
                       for i in range(g["start"], g["start"]+4)]
        if any(pose.joints[i] != body_joints[i] for i in leg_indices):
            raise RuntimeError("Arm fitting unexpectedly changed seated leg joints")
        pose.joint_metadata = all_groups
        pose.hand_fitting_requested = fit_hands
        pose.apply()
        return pose
    except BaseException:
        pose.restore()
        raise
