"""Task-owned standing two-hand native FK adapter.

Adapted from preserved dinner_visuals_v2.py SHA
ff923504cdc2f96baa3d8954cae516116a32512456f3159d1c66443588dcdbbf.
No kitchen props or native imports at module import time.
"""
import importlib.util
import math
from pathlib import Path
from functools import lru_cache

@lru_cache(maxsize=1)
def _reach_module():
    path = Path(__file__).resolve().parents[2] / 'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py'
    spec = importlib.util.spec_from_file_location('workspace_archived_reach', path)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

def _sim(env):
    return getattr(env, 'sim', env)

def set_human_work_pose(*args, **kwargs):
    return _reach_module().set_human_work_pose(*args, **kwargs)

def controller(env, uid):
    return _reach_module()._controller(env, uid)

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
