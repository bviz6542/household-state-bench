"""Native Habitat presentation helpers for the proposed dinner workflow.

This module is deliberately importable without Habitat/NumPy.  Objects made here
are non-colliding visual props; their existence, color and pose never constitute
task success or reward evidence.  The runner owns all workflow state and must
call ``PotMealVisual.update`` after every native step while a pot is carried.
"""

from dataclasses import dataclass, field
import math
from pathlib import Path


def _sim(env):
    return env.sim if hasattr(env, "sim") else env


def _task(env):
    """Resolve the known Habitat wrappers without assuming only one nesting."""
    pending, seen = [env], set()
    while pending:
        current = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        for name in ("task", "_task"):
            value = getattr(current, name, None)
            if value is not None and hasattr(value, "actions"):
                return value
        for name in ("env", "_env"):
            value = getattr(current, name, None)
            if value is not None:
                pending.append(value)
    return None


def _human(sim, uid):
    return sim.agents_mgr[uid].articulated_agent


def _controller(env, uid):
    from habitat.articulated_agent_controllers import HumanoidRearrangeController

    task = _task(env)
    controller = getattr(task, "humanoid_controller", None)
    if controller is not None:
        return controller
    if task is not None:
        for action in task.actions.values():
            candidate = getattr(action, "humanoid_controller", None)
            if candidate is not None and getattr(action, "_agent_index", uid) == uid:
                return candidate
    sim = _sim(env)
    name = sim.habitat_config.agents_order[uid]
    controller = HumanoidRearrangeController(
        sim.habitat_config.agents[name].motion_data_path
    )
    if task is not None:
        task.humanoid_controller = controller
    return controller


def _vec(value):
    return [float(x) for x in value]


def _manual_arm_pose(human, original):
    """Explicit visual-only fallback, using named spherical joints, never IK."""
    import magnum as mn

    joints = list(original)
    changed = []
    obj = human.sim_obj
    for link in obj.get_link_ids():
        name = obj.get_link_name(link).lower().replace("-", "_")
        compact = name.replace("_", "")
        if "elbow" in compact:
            angle = math.radians(65)
        elif "shoulder" in compact and "blade" not in compact:
            angle = math.radians(25)
        else:
            continue
        if obj.get_link_num_joint_pos(link) != 4:
            continue
        offset = obj.get_link_joint_pos_offset(link)
        raw = joints[offset:offset + 4]
        if len(raw) != 4:
            continue
        base = mn.Quaternion(mn.Vector3(raw[:3]), raw[3])
        sign = -1 if ("right" in compact or compact.startswith("r")) else 1
        delta = mn.Quaternion.rotation(mn.Rad(angle * sign), mn.Vector3.z_axis())
        result = base * delta
        joints[offset:offset + 4] = list(result.vector) + [result.scalar]
        changed.append(name)
    return joints, changed


@dataclass
class HumanWorkPose:
    """Frozen native joint pose; apply after idle steps, restore before walking."""
    human: object = field(repr=False)
    controller: object = field(repr=False)
    uid: int
    target: list
    method: str
    joints: list = field(repr=False)
    offset: object = field(repr=False)
    base: object = field(repr=False)
    original_joints: list = field(repr=False)
    original_offset: object = field(repr=False)
    original_base: object = field(repr=False)
    hand: int = 0
    details: dict = field(default_factory=dict)

    def apply(self):
        self.human.set_joint_transform(self.joints, self.offset, self.base)
        self.human.update()
        return self

    def restore(self):
        self.human.set_joint_transform(
            self.original_joints, self.original_offset, self.original_base
        )
        self.controller.reset(self.human.base_transformation)
        self.controller.calculate_stop_pose()
        self.human.update()

    def audit(self):
        result = dict(human_uid=self.uid, method=self.method,
                      target_world=self.target, visual_only=True,
                      static_pose=True, details=self.details)
        try:
            tip = _vec(self.human.ee_transform(self.hand).translation)
            result["actual_hand_world"] = tip
            result["hand_target_distance_m"] = math.dist(tip, self.target)
        except (AttributeError, TypeError, IndexError) as error:
            result["hand_measurement_error"] = str(error)
        return result


def set_human_work_pose(env, target_world, *, human_uid=1, hand=0,
                        face_target=False, allow_manual_fallback=True):
    """Apply a native reach pose once; no walking, grasp, task or clock update.

    Reach mocap interpolation is Habitat's built-in controller, not live IK.
    ``face_target`` rotates the human in place and should only be used after the
    runner has placed/navigated them at a valid workspace.  A missing hand motion
    produces an explicitly labeled named-joint fallback, never a success claim.
    """
    import magnum as mn

    if hand not in (0, 1):
        raise ValueError("hand must be 0 or 1")
    target = _vec(target_world)
    if len(target) != 3 or not all(math.isfinite(x) for x in target):
        raise ValueError("target_world must be a finite 3-vector")
    human = _human(_sim(env), human_uid)
    controller = _controller(env, human_uid)
    original_joints = list(human.sim_obj.joint_positions)
    original_offset = mn.Matrix4(human.offset_transform)
    original_base = mn.Matrix4(human.base_transformation)
    if face_target:
        ground = _vec(human.base_pos)
        human.base_rot = math.atan2(-(target[2] - ground[2]), target[0] - ground[0])
        human.base_pos = mn.Vector3(ground)
    controller.reset(human.base_transformation)
    controller.calculate_stop_pose()
    details = {}
    hand_name = ("left_hand", "right_hand")[hand]
    hand_data = getattr(controller, "hand_processed_data", {}).get(hand_name)
    if hand_data is not None:
        controller.calculate_reach_pose(mn.Vector3(target), index_hand=hand)
        method = "native_reach_mocap_interpolation"
    elif allow_manual_fallback:
        changed_joints, names = _manual_arm_pose(human, controller.joint_pose)
        controller.joint_pose = changed_joints
        method = "manual_named_joint_static_pose" if names else "standing_fallback"
        details = dict(reason="Native hand reach data unavailable", changed_joints=names)
    else:
        human.set_joint_transform(original_joints, original_offset, original_base)
        raise RuntimeError("Native hand reach data unavailable")
    pose = HumanWorkPose(
        human=human, controller=controller, uid=human_uid, target=target,
        method=method, joints=list(controller.joint_pose),
        offset=mn.Matrix4(controller.obj_transform_offset),
        base=mn.Matrix4(controller.obj_transform_base),
        original_joints=original_joints, original_offset=original_offset,
        original_base=original_base, hand=hand, details=details,
    )
    return pose.apply()


@dataclass
class HiddenIngredient:
    """Reversible native visual removal, only after logical consumption."""
    obj: object = field(repr=False)
    original_transform: object = field(repr=False)
    original_motion: object = field(repr=False)
    original_collidable: bool
    hidden: bool = True

    def restore(self):
        self.obj.transformation = self.original_transform
        self.obj.motion_type = self.original_motion
        self.obj.collidable = self.original_collidable
        self.hidden = False

    def audit(self):
        return dict(handle=self.obj.handle, object_id=int(self.obj.object_id),
                    hidden=self.hidden, position=_vec(self.obj.translation),
                    visual_only=True, primitive="below_world_kinematic_hide")


def hide_ingredient(env, handle, *, hidden_y=-1000.0):
    """Hide a released ingredient; caller, not rendering, decides consumption."""
    import habitat_sim
    import magnum as mn

    sim = _sim(env)
    obj = sim.get_rigid_object_manager().get_object_by_handle(handle)
    if obj is None:
        raise KeyError(handle)
    for uid in range(len(sim.habitat_config.agents_order)):
        grasp = sim.agents_mgr[uid].grasp_mgr
        if grasp.is_grasped and grasp.snap_idx == obj.object_id:
            raise ValueError("Cannot visually consume an object still held by an agent")
    original = HiddenIngredient(obj, mn.Matrix4(obj.transformation),
                                obj.motion_type, bool(obj.collidable))
    obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
    obj.collidable = False
    position = _vec(obj.translation)
    position[1] = float(hidden_y)
    obj.translation = mn.Vector3(position)
    return original


def _write_ellipsoid(path, radii, color, *, opacity=1.0, rings=12, slices=20):
    """Small colored mesh with no external graphics/mesh package dependency."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    material = path.with_suffix(".mtl")
    material.write_text(
        "newmtl dinner_visual\nKa %.4f %.4f %.4f\nKd %.4f %.4f %.4f\n"
        "Ks 0.05 0.05 0.05\nNs 8\nd %.4f\n" %
        (*color, *color, opacity), encoding="utf-8")
    vertices, normals, faces = [], [], []
    for ring in range(rings + 1):
        theta = math.pi * ring / rings
        for column in range(slices):
            phi = 2 * math.pi * column / slices
            unit = (math.sin(theta) * math.cos(phi), math.cos(theta),
                    math.sin(theta) * math.sin(phi))
            vertices.append(tuple(unit[i] * radii[i] for i in range(3)))
            normal = tuple(unit[i] / radii[i] for i in range(3))
            norm = math.sqrt(sum(x*x for x in normal))
            normals.append(tuple(x / norm for x in normal))
    for ring in range(rings):
        for column in range(slices):
            a = ring * slices + column + 1
            b = ring * slices + (column + 1) % slices + 1
            c, d = b + slices, a + slices
            # Y-up surface, outward winding.
            faces.extend(((a, c, d), (a, b, c)))
    lines = ["mtllib " + material.name, "usemtl dinner_visual"]
    lines += ["v %.7f %.7f %.7f" % v for v in vertices]
    lines += ["vn %.7f %.7f %.7f" % n for n in normals]
    lines += ["f " + " ".join(f"{v}//{v}" for v in face) for face in faces]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path.resolve()


def _visual_object(sim, mesh_path, name):
    import habitat_sim

    attributes = habitat_sim.attributes.ObjectAttributes(name)
    attributes.render_asset_handle = str(mesh_path)
    attributes.collision_asset_handle = str(mesh_path)
    attributes.mass = 0.01
    attributes.is_collidable = False
    manager = sim.get_object_template_manager()
    template_id = manager.register_template(attributes)
    obj = sim.get_rigid_object_manager().add_object_by_template_id(template_id)
    if obj is None:
        raise RuntimeError("Cannot create dinner visual " + name)
    obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
    obj.collidable = False
    return obj


def _write_open_pot(path, radius, height, *, segments=64):
    """Open cookware mesh: visible inner wall/bottom and two side handles."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    material = path.with_suffix(".mtl")
    material.write_text(
        "newmtl pot_body\nKa .075 .082 .088\nKd .18 .20 .22\n"
        "Ks .45 .45 .45\nNs 40\n"
        "newmtl pot_rim\nKa .18 .18 .18\nKd .52 .54 .56\n"
        "Ks .65 .65 .65\nNs 70\n", encoding="utf-8")
    inner = radius - .012
    bottom, top = -height/2, height/2
    vertices, faces = [], []

    def vertex(point):
        vertices.append(point)
        return len(vertices)

    rings = []
    for r, y in ((radius, bottom), (radius, top),
                 (inner, top), (inner, bottom+.014)):
        rings.append([vertex((r*math.cos(2*math.pi*i/segments), y,
                              r*math.sin(2*math.pi*i/segments)))
                      for i in range(segments)])
    for i in range(segments):
        j = (i+1) % segments
        # Outer, rim, inner; each wall has its own outward-facing winding.
        faces += [("pot_body", (rings[0][i], rings[1][i], rings[1][j], rings[0][j])),
                  ("pot_rim", (rings[1][i], rings[2][i], rings[2][j], rings[1][j])),
                  ("pot_body", (rings[2][i], rings[3][i], rings[3][j], rings[2][j]))]
    lower_center = vertex((0, bottom, 0))
    inner_center = vertex((0, bottom+.014, 0))
    for i in range(segments):
        j = (i+1) % segments
        faces += [("pot_body", (lower_center, rings[0][i], rings[0][j])),
                  ("pot_body", (inner_center, rings[3][j], rings[3][i]))]

    def box(lo, hi):
        ids = [vertex((hi[0] if x else lo[0], hi[1] if y else lo[1],
                       hi[2] if z else lo[2]))
               for x, y, z in ((0,0,0),(1,0,0),(1,1,0),(0,1,0),
                                (0,0,1),(1,0,1),(1,1,1),(0,1,1))]
        for face in ((0,3,2,1),(4,5,6,7),(0,1,5,4),
                     (3,7,6,2),(0,4,7,3),(1,2,6,5)):
            faces.append(("pot_rim", tuple(ids[index] for index in face)))

    handle_y = top - .035
    for sign in (-1, 1):
        a, b = sorted((sign*(radius-.025), sign*(radius+.065)))
        for z in (-.047, .047):
            box((a, handle_y-.008, z-.008),
                (b, handle_y+.008, z+.008))
        x = sign*(radius+.057)
        box((x-.008, handle_y-.008, -.047),
            (x+.008, handle_y+.008, .047))
    lines = ["mtllib " + material.name]
    lines += ["v %.7f %.7f %.7f" % value for value in vertices]
    previous = None
    for mat, face in faces:
        if mat != previous:
            lines.append("usemtl " + mat)
            previous = mat
        lines.append("f " + " ".join(str(index) for index in face))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path.resolve()


def create_open_pot(env, asset_dir, *, radius=.15, height=.24,
                    position=None, name="dinner_open_pot"):
    """Create an explicitly procedural open pot, not a claimed HSSD asset.

    The visible body is hollow, but the native convex collision approximation
    may fill the interior.  Food/steam props deliberately have no collisions.
    This is a kinematic rigid payload suitable for the scripted native PoC;
    it is not a fluid container or deformable cooking simulation.
    """
    import habitat_sim
    import magnum as mn

    if not (.04 < radius < 1 and .04 < height < 1):
        raise ValueError("Pot dimensions must be between .04 and 1 metre")
    mesh = _write_open_pot(Path(asset_dir) / "open_pot.obj", radius, height)
    attributes = habitat_sim.attributes.ObjectAttributes(name)
    attributes.render_asset_handle = str(mesh)
    attributes.collision_asset_handle = str(mesh)
    attributes.mass = 1.5
    attributes.is_collidable = True
    sim = _sim(env)
    template_id = sim.get_object_template_manager().register_template(attributes)
    obj = sim.get_rigid_object_manager().add_object_by_template_id(template_id)
    if obj is None:
        raise RuntimeError("Cannot create procedural pot")
    obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
    obj.collidable = True
    if position is not None:
        obj.translation = mn.Vector3(_vec(position))
    return obj


class PotMealVisual:
    """Non-physical soup/food cue that follows the real pot's full transform.

    radius/surface_y are explicitly in the pot's local model frame.  Inspect the
    selected pot first: this helper does not remove a closed lid or prove that
    the asset can contain food.  Steam is a schematic translucent mesh cue,
    not particle simulation; disable it when the runner's state is not hot.
    """

    def __init__(self, env, pot_handle, asset_dir, *, radius=0.105,
                 surface_y=0.08, steam=True):
        self.sim = _sim(env)
        self.pot = self.sim.get_rigid_object_manager().get_object_by_handle(pot_handle)
        if self.pot is None:
            raise KeyError(pot_handle)
        self.radius = float(radius)
        self.surface_y = float(surface_y)
        if not (0 < self.radius < 1 and math.isfinite(self.surface_y)):
            raise ValueError("Finite local pot dimensions required")
        self.filled, self.hot = False, False
        self.props, self.steam_props = [], []
        root = Path(asset_dir)
        soup = _write_ellipsoid(root / "soup.obj", (radius, .008, radius),
                               (.78, .28, .035))
        self.props.append((_visual_object(self.sim, soup, "dinner_visual_soup"),
                           (0.0, self.surface_y, 0.0)))
        for index, (x, z, color) in enumerate((
                (-.35, -.23, (.94, .62, .13)),
                (.34, -.27, (.32, .50, .10)),
                (.08, .35, (.93, .43, .08)))):
            mesh = _write_ellipsoid(root / f"food_{index}.obj",
                                   (.018, .011, .014), color)
            self.props.append((_visual_object(self.sim, mesh, f"dinner_visual_food_{index}"),
                               (x*radius, self.surface_y+.007, z*radius)))
        if steam:
            for index in range(3):
                mesh = _write_ellipsoid(root / f"steam_{index}.obj",
                                       (.017, .042, .017), (.87, .89, .91), opacity=.22)
                self.steam_props.append(_visual_object(
                    self.sim, mesh, f"dinner_visual_steam_{index}"))
        self.update(0)

    def set_filled(self, filled=True, *, hot=None):
        self.filled = bool(filled)
        if hot is not None:
            self.hot = bool(hot)
        self.update(0)

    def update(self, tick=0):
        import magnum as mn

        transform = self.pot.transformation
        for obj, offset in self.props:
            obj.transformation = transform @ mn.Matrix4.translation(
                mn.Vector3(offset if self.filled else (0, -1000, 0)))
        for index, obj in enumerate(self.steam_props):
            if self.filled and self.hot:
                phase = (float(tick) / 150.0 + index / 3) % 1.0
                offset = (math.sin(phase*math.pi*2 + index)*.024,
                          self.surface_y+.065+phase*.13,
                          math.cos(phase*math.pi*2 + index)*.024)
            else:
                offset = (0, -1000, 0)
            obj.transformation = transform @ mn.Matrix4.translation(mn.Vector3(offset))

    def audit(self):
        return dict(pot_handle=self.pot.handle, pot_object_id=int(self.pot.object_id),
                    filled_visual=self.filled, hot_visual=self.hot,
                    visual_only=True, fluid_physics=False,
                    local_radius_m=self.radius, local_surface_y_m=self.surface_y,
                    attachment="full_pot_transform_updated_each_native_step",
                    prop_ids=[int(obj.object_id) for obj, _ in self.props],
                    steam_prop_ids=[int(obj.object_id) for obj in self.steam_props])

    def close(self):
        manager = self.sim.get_rigid_object_manager()
        for obj in [p[0] for p in self.props] + self.steam_props:
            manager.remove_object_by_id(obj.object_id)
        self.props, self.steam_props = [], []
