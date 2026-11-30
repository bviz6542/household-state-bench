"""Static bimanual work poses and a procedural cutting station for dinner v2.

The poses, knife and food placement are scripted presentation helpers, not a
learned controller, contact simulation or evidence of a completed wash/cut.
Reach samples are combined using the native skeleton's two exclusive arm
chains.  Call ``pose.audit()`` to inspect both actual hand errors.  Importing
this module requires no Habitat installation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

from partnr_bridge.dinner_visuals import (
    _sim, _human, _vec, set_human_work_pose,
)


def _object(env, obj_or_handle):
    if isinstance(obj_or_handle, str):
        obj = _sim(env).get_rigid_object_manager().get_object_by_handle(obj_or_handle)
        if obj is None:
            raise KeyError(obj_or_handle)
        return obj
    return obj_or_handle


def _right_axis(human):
    import numpy as np
    import magnum as mn

    forward = np.asarray(human.base_transformation.transform_vector(
        mn.Vector3(1, 0, 0)), dtype=float)
    forward[1] = 0
    if np.linalg.norm(forward) < 1e-6:
        raise ValueError("Human has no finite horizontal forward direction")
    forward /= np.linalg.norm(forward)
    # +X forward and +Y up imply +Z toward the actor's right.
    return np.cross(forward, np.array([0., 1., 0.]))


def _arm_slices(human, urdf_path=None):
    """Use native parentage, excluding joints shared by the two EE chains."""
    obj = human.sim_obj
    ee_links = list(human.params.ee_links)
    if len(ee_links) < 2:
        raise RuntimeError("Native humanoid needs two end-effector links")

    parent = getattr(obj, "get_link_parent", None)
    parent_source = "native_link_parent_API"
    if parent is None and urdf_path is not None:
        import xml.etree.ElementTree as ET

        document = ET.parse(str(urdf_path)).getroot()
        parents = {joint.find("child").attrib["link"]: joint.find("parent").attrib["link"]
                   for joint in document.findall("joint")
                   if joint.find("child") is not None and joint.find("parent") is not None}
        native_names = {obj.get_link_name(link): link for link in obj.get_link_ids()}
        parent_ids = {link: native_names.get(parents.get(name), -1)
                      for name, link in native_names.items()}
        parent = lambda link: parent_ids[link]
        parent_source = "native_link_names_plus_actual_URDF_parentage"

    def chain(link):
        result, seen = [], set()
        while link >= 0:
            if link in seen:
                raise RuntimeError("Cycle in humanoid link parent chain")
            seen.add(link)
            result.append(link)
            if parent is None:
                raise AttributeError("No native/URDF parentage available")
            link = parent(link)
        return result

    try:
        paths = [chain(int(link)) for link in ee_links[:2]]
        shared = set(paths[0]) & set(paths[1])
        side_links = [[link for link in path if link not in shared] for path in paths]
        method = "exclusive_native_EE_ancestor_chains"
    except AttributeError:
        # Older bindings may lack get_link_parent. Names are audited explicitly.
        side_links = [[], []]
        for link in obj.get_link_ids():
            name = obj.get_link_name(link).lower()
            if not any(part in name for part in ("collar", "shoulder", "elbow", "wrist", "hand")):
                continue
            if "left" in name or name.startswith("l_"):
                side_links[0].append(link)
            elif "right" in name or name.startswith("r_"):
                side_links[1].append(link)
        method = "named_arm_joint_fallback"
    slices, names, joint_slices = [], [], []
    for links in side_links:
        group, group_names, joints = [], [], []
        for link in links:
            count = int(obj.get_link_num_joint_pos(link))
            if count:
                start = int(obj.get_link_joint_pos_offset(link))
                group.extend(range(start, start + count))
                group_names.append(obj.get_link_name(link))
                joints.append(dict(start=start, count=count,
                                   name=obj.get_link_name(link)))
        if not group:
            raise RuntimeError("Could not resolve both native arm joint chains")
        slices.append(group)
        names.append(group_names)
        joint_slices.append(joints)
    return slices, dict(method=method, parent_source=parent_source, arm_links=names,
                        position_indices=[list(x) for x in slices],
                        joint_slices=joint_slices)


def _measure_hands(human):
    import numpy as np
    return [np.asarray(human.ee_transform(hand).translation, dtype=float)
            for hand in (0, 1)]


def _quaternion_increment(quaternion, axis, angle):
    """Postmultiply a native xyzw quaternion by a local-axis increment."""
    import numpy as np

    q = np.asarray(quaternion, dtype=float)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    vector = np.zeros(3)
    vector[axis] = math.sin(angle*.5)
    scalar = math.cos(angle*.5)
    result = np.concatenate((q[3]*vector + scalar*q[:3] + np.cross(q[:3], vector),
                             [q[3]*scalar - float(np.dot(q[:3], vector))]))
    return result / max(float(np.linalg.norm(result)), 1e-12)


def _refine_native_hands(static, targets, chain_info, *, iterations=48,
                          epsilon=.008, tolerance=.009):
    """Damped positional IK through actual native FK, with the root frozen.

    No simulator ticks, physics or rewards are evaluated. Numerical Jacobians
    use native joint-position offsets and actual ee_transform outputs, avoiding
    any assumption that the mocap array order maps to anatomical arm names.
    """
    import numpy as np

    joints = np.asarray(static.human.sim_obj.joint_positions, dtype=float).copy()
    result = []

    def apply(values):
        static.human.set_joint_transform(list(values), static.offset, static.base)
        static.human.update()

    for hand in (0, 1):
        target = np.asarray(targets[hand], dtype=float)
        variables = []
        joint_groups = []
        for joint in chain_info["joint_slices"][hand]:
            if joint["count"] != 4:
                continue
            name = joint["name"].lower()
            # Rotating the EE's finger joint cannot move its own origin.
            if any(part in name for part in ("index", "middle", "ring", "pinky", "thumb")):
                continue
            start = joint["start"]
            weight = .22 if "collar" in name else .65 if "wrist" in name else 1.0
            joint_groups.append((start, name))
            variables += [(start, axis, weight) for axis in range(3)]
        if not variables:
            raise RuntimeError("No spherical native arm joints available for static IK")
        history = []
        apply(joints)
        for iteration in range(int(iterations)):
            actual = _measure_hands(static.human)[hand]
            error = target - actual
            distance = float(np.linalg.norm(error))
            history.append(distance)
            if distance <= tolerance:
                break
            columns = []
            for start, axis, _weight in variables:
                perturbed = joints.copy()
                perturbed[start:start+4] = _quaternion_increment(
                    joints[start:start+4], axis, epsilon)
                apply(perturbed)
                columns.append((_measure_hands(static.human)[hand] - actual) / epsilon)
            apply(joints)
            jacobian = np.stack(columns, axis=1)
            weights = np.asarray([value[2] for value in variables])
            weighted = jacobian * weights[np.newaxis, :]
            step = weights * (weighted.T @ np.linalg.solve(
                weighted @ weighted.T + np.eye(3)*(.025**2), error))
            # Scale the WHOLE update to limit every joint to <=0.20rad. Scaling
            # joints separately can destroy the Jacobian descent direction when
            # shoulder and elbow increments compensate one another.
            largest = max(float(np.linalg.norm(step[[
                i for i, variable in enumerate(variables) if variable[0] == start
            ]])) for start, _name in joint_groups)
            if largest > .20:
                step *= .20 / largest
            improved = False
            for fraction in (1., .5, .25, .1):
                candidate = joints.copy()
                for (start, axis, _weight), amount in zip(variables, step*fraction):
                    candidate[start:start+4] = _quaternion_increment(
                        candidate[start:start+4], axis, float(amount))
                apply(candidate)
                new_distance = float(np.linalg.norm(target - _measure_hands(static.human)[hand]))
                if new_distance < distance - 1e-6:
                    joints = candidate
                    improved = True
                    break
            if not improved:
                apply(joints)
                break
        apply(joints)
        result.append(dict(hand=hand, method="native_FK_finite_difference_damped_IK",
                           errors_m=history, iterations=len(history),
                           adjusted_native_joints=[name for _, name in joint_groups],
                           final_error_m=float(np.linalg.norm(
                               target-_measure_hands(static.human)[hand]))))
    static.joints = list(joints)
    static.apply()
    return result


def _merge_pose(env, center, hand_targets, *, human_uid=1,
                face_target=True, correction_rounds=4):
    """Combine independent reach samples while keeping one shared root pose."""
    import numpy as np
    import magnum as mn

    static = set_human_work_pose(env, center, human_uid=human_uid,
                                 face_target=face_target,
                                 allow_manual_fallback=False)
    human, controller = static.human, static.controller
    try:
        hand_data = getattr(controller, "hand_processed_data", {})
        if any(hand_data.get(name) is None for name in ("left_hand", "right_hand")):
            raise RuntimeError("Both native hand reach motions are required")
        sim = _sim(env)
        agent_name = sim.habitat_config.agents_order[human_uid]
        urdf_path = sim.habitat_config.agents[agent_name].articulated_agent_urdf
        indices, chain_info = _arm_slices(human, urdf_path)
        targets = [np.asarray(x, dtype=float) for x in hand_targets]
        requested = [x.copy() for x in targets]
        merged = list(static.joints)
        history = []
        best = None
        for iteration in range(int(correction_rounds) + 1):
            for hand in (0, 1):
                controller.reset(static.base)
                controller.calculate_stop_pose()
                controller.calculate_reach_pose(mn.Vector3(requested[hand]), index_hand=hand)
                sample = list(controller.joint_pose)
                for index in indices[hand]:
                    merged[index] = sample[index]
            static.joints = list(merged)
            static.apply()
            actual = _measure_hands(human)
            errors = [targets[h] - actual[h] for h in (0, 1)]
            distances = [float(np.linalg.norm(error)) for error in errors]
            history.append(dict(iteration=iteration, hand_distances_m=distances))
            score = max(distances)
            if best is None or score < best[0]:
                best = (score, list(merged))
            if score <= .015:
                break
            for hand in (0, 1):
                requested[hand] += errors[hand] * .8
                # Bounded compensation for shared-root differences, not a search
                # over robot actions or task success.
                offset = requested[hand] - targets[hand]
                length = float(np.linalg.norm(offset))
                if length > .20:
                    requested[hand] = targets[hand] + offset * (.20 / length)
        static.joints = best[1]
        static.apply()
        ik_result = _refine_native_hands(static, targets, chain_info)
        static.method = "native_reach_samples_plus_static_native_FK_arm_IK"
        static.details = dict(chain_info=chain_info, correction_history=history,
                              native_FK_IK=ik_result,
                              shared_root="midpoint_reach_pose")
        static.apply()
        return static
    except BaseException:
        static.restore()
        raise


@dataclass
class TwoHandWorkPose:
    pose: object = field(repr=False)
    food: object = field(repr=False)
    targets: list
    mode: str
    food_fixed_position: object = field(default=None, repr=False)
    knife: object = field(default=None, repr=False)
    knife_target_food: object = field(default=None, repr=False)
    basin_surface_y: float | None = None

    def apply(self):
        import numpy as np
        import magnum as mn

        self.pose.apply()
        hands = _measure_hands(self.pose.human)
        food_position = ((hands[0] + hands[1]) * .5
                         if self.food_fixed_position is None
                         else np.asarray(self.food_fixed_position, dtype=float))
        self.food.translation = mn.Vector3(food_position)
        if self.knife is not None:
            # Knife origin is its grip center; +X points along the blade.
            direction = np.asarray(self.knife_target_food) - hands[1]
            yaw = math.atan2(-float(direction[2]), float(direction[0]))
            rotation = mn.Quaternion.rotation(mn.Rad(yaw), mn.Vector3.y_axis())
            self.knife.transformation = mn.Matrix4.from_(rotation.to_matrix(), mn.Vector3(hands[1]))
        return self

    def restore(self):
        """Restore human only. Runner owns desnap/release and object placement."""
        self.pose.restore()

    def audit(self):
        import numpy as np

        hands = _measure_hands(self.pose.human)
        targets = [np.asarray(t, dtype=float) for t in self.targets]
        midpoint = (hands[0] + hands[1]) * .5
        food = np.asarray(self.food.translation, dtype=float)
        result = dict(mode=self.mode, visual_only=True, static_pose=True,
                      physical_contact_simulated=False, human_uid=self.pose.uid,
                      actual_hand_world=[_vec(x) for x in hands],
                      target_hand_world=[_vec(x) for x in targets],
                      hand_target_distances_m=[float(np.linalg.norm(hands[h]-targets[h]))
                                               for h in (0, 1)],
                      actual_hand_separation_m=float(np.linalg.norm(hands[1]-hands[0])),
                      food_handle=self.food.handle, food_world=_vec(food),
                      food_to_hand_midpoint_m=float(np.linalg.norm(food-midpoint)),
                      pose_details=self.pose.details)
        if self.basin_surface_y is not None:
            result["basin_counter_surface_y"] = float(self.basin_surface_y)
            result["hands_below_counter_surface"] = [float(x[1]) < self.basin_surface_y for x in hands]
            result["water_or_immersion_simulated"] = False
        if self.knife is not None:
            result["knife_world"] = _vec(self.knife.translation)
            result["knife_grip_to_right_hand_m"] = float(np.linalg.norm(
                np.asarray(self.knife.translation) - hands[1]))
        return result


def set_two_hand_wash_pose(env, targetobj, sink_target, *, human_uid=1,
                           hand_separation=.12, basin_counter_y=.9,
                           face_target=True, correction_rounds=4):
    """Hold a released/native-owned food prop between two static hands.

    ``sink_target`` is the desired food/hand midpoint in world coordinates. Use
    the measured basin interior height (e.g. .78), not the .9m counter rim. This
    helper does not invent water or claim immersion. The runner may maintain a
    native grasp owner separately and should desnap before restoring the pose.
    """
    import numpy as np

    if not .04 <= hand_separation <= .30:
        raise ValueError("hand_separation must be between .04 and .30 metres")
    food = _object(env, targetobj)
    human = _human(_sim(env), human_uid)
    center = np.asarray(_vec(sink_target), dtype=float)
    if len(center) != 3 or not np.isfinite(center).all():
        raise ValueError("sink_target must be a finite world 3-vector")
    # Face first so desired left/right hand positions match the actor's side.
    provisional = set_human_work_pose(env, center, human_uid=human_uid,
                                      face_target=face_target,
                                      allow_manual_fallback=False)
    right = _right_axis(human)
    provisional.restore()
    targets = [center - right*hand_separation*.5,
               center + right*hand_separation*.5]
    pose = _merge_pose(env, center, targets, human_uid=human_uid,
                       face_target=face_target, correction_rounds=correction_rounds)
    return TwoHandWorkPose(pose, food, [_vec(x) for x in targets],
                           "two_hand_sink_work_pose",
                           basin_surface_y=basin_counter_y).apply()


def _write_box_mesh(path, boxes):
    """boxes: (lo, hi, material_name, diffuse_rgb) with outward quad faces."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    material_path = path.with_suffix(".mtl")
    materials, vertices, faces = {}, [], []
    for lo, hi, name, color in boxes:
        materials[name] = color
        start = len(vertices) + 1
        vertices += [(hi[0] if x else lo[0], hi[1] if y else lo[1],
                      hi[2] if z else lo[2])
                     for x, y, z in ((0,0,0),(1,0,0),(1,1,0),(0,1,0),
                                      (0,0,1),(1,0,1),(1,1,1),(0,1,1))]
        for face in ((0,3,2,1),(4,5,6,7),(0,1,5,4),
                     (3,7,6,2),(0,4,7,3),(1,2,6,5)):
            faces.append((name, tuple(start+i for i in face)))
    material_path.write_text("\n".join(
        "newmtl %s\nKa %.4f %.4f %.4f\nKd %.4f %.4f %.4f\nKs .12 .12 .12\nNs 24" %
        (name, *rgb, *rgb) for name, rgb in materials.items()) + "\n", encoding="utf-8")
    lines = ["mtllib " + material_path.name]
    lines += ["v %.7f %.7f %.7f" % vertex for vertex in vertices]
    previous = None
    for name, face in faces:
        if name != previous:
            lines.append("usemtl " + name)
            previous = name
        lines.append("f " + " ".join(str(x) for x in face))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path.resolve()


def _rigid_prop(env, mesh, name, *, collidable):
    import habitat_sim

    sim = _sim(env)
    attributes = habitat_sim.attributes.ObjectAttributes(name)
    attributes.render_asset_handle = str(mesh)
    attributes.collision_asset_handle = str(mesh)
    attributes.mass = .05  # Positive mass permits Bullet KINEMATIC conversion.
    attributes.is_collidable = bool(collidable)
    template = sim.get_object_template_manager().register_template(attributes)
    obj = sim.get_rigid_object_manager().add_object_by_template_id(template)
    if obj is None:
        raise RuntimeError("Could not instantiate dinner work prop " + name)
    obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
    obj.collidable = bool(collidable)
    return obj


@dataclass
class CuttingStation:
    board: object = field(repr=False)
    knife: object = field(repr=False)
    size: tuple

    @property
    def top_world(self):
        import magnum as mn
        return self.board.transformation.transform_point(mn.Vector3(0, self.size[2]/2, 0))

    def audit(self):
        return dict(board_handle=self.board.handle, knife_handle=self.knife.handle,
                    board_center_world=_vec(self.board.translation),
                    board_top_world=_vec(self.top_world), size_width_depth_thickness_m=list(self.size),
                    procedural_props=True, knife_visual_only=True)


def create_cutting_board(env, asset_dir, position, *, size=(.42, .28, .018)):
    """Create board + knife. ``position`` is the supporting counter surface.

    Size is (width X, depth Z, thickness Y). The board's center is lifted by half
    its thickness so its bottom rests on the supplied counter point. The knife
    starts flat on the board and becomes upright in set_chop_work_pose.
    """
    import magnum as mn

    width, depth, thick = (float(x) for x in size)
    if min(width, depth, thick) <= 0:
        raise ValueError("Positive cutting board dimensions required")
    root = Path(asset_dir)
    board_mesh = _write_box_mesh(root / "cutting_board.obj", [
        ((-width/2, -thick/2, -depth/2), (width/2, thick/2, depth/2),
         "light_wood", (.68, .45, .25))])
    knife_mesh = _write_box_mesh(root / "kitchen_knife.obj", [
        ((-.09, -.012, -.012), (-.004, .012, .012), "handle", (.16, .10, .055)),
        ((-.004, -.046, -.002), (.135, .006, .002), "blade", (.72, .75, .78))])
    board = _rigid_prop(env, board_mesh, "dinner_cutting_board", collidable=True)
    knife = _rigid_prop(env, knife_mesh, "dinner_kitchen_knife", collidable=False)
    p = _vec(position)
    p[1] += thick/2 + .001
    board.translation = mn.Vector3(p)
    # Flat default presentation, blade faces upward when resting unused.
    knife.rotation = mn.Quaternion.rotation(mn.Rad(math.pi/2), mn.Vector3.x_axis())
    knife.translation = mn.Vector3(p[0] + .04, p[1] + thick/2 + .014, p[2] + depth*.25)
    return CuttingStation(board, knife, (width, depth, thick))


def set_chop_work_pose(env, targetobj, station, knife=None, *, human_uid=1,
                       food_position=None, face_target=True, correction_rounds=4):
    """Static left-food/right-knife pose; no cutting motion or cut-state update.

    ``station`` may be CuttingStation or an actual board rigid object. For the
    latter pass its knife separately and explicitly supply food_position.
    """
    import numpy as np

    food = _object(env, targetobj)
    if isinstance(station, CuttingStation):
        knife = station.knife if knife is None else knife
        top = np.asarray(station.top_world, dtype=float)
    else:
        top = None
        if food_position is None:
            raise ValueError("Explicit food_position required with a raw board object")
    if knife is None:
        raise ValueError("A native knife prop is required")
    if food_position is None:
        # Keep the real ingredient's collision lower extent above the board.
        low = float(food.collision_shape_aabb.min[1])
        food_position = top + np.array([-.025, -low + .003, 0.])
    food_position = np.asarray(_vec(food_position), dtype=float)
    human = _human(_sim(env), human_uid)
    provisional = set_human_work_pose(env, food_position, human_uid=human_uid,
                                      face_target=face_target,
                                      allow_manual_fallback=False)
    right = _right_axis(human)
    provisional.restore()
    left = food_position + np.array([0., .018, 0.])
    right_target = food_position + right*.10 + np.array([0., .085, 0.])
    center = (left + right_target)*.5
    pose = _merge_pose(env, center, [left, right_target], human_uid=human_uid,
                       face_target=face_target, correction_rounds=correction_rounds)
    return TwoHandWorkPose(pose, food, [_vec(left), _vec(right_target)],
                           "left_food_right_knife_static_pose",
                           food_fixed_position=_vec(food_position),
                           knife=_object(env, knife),
                           knife_target_food=_vec(food_position)).apply()
