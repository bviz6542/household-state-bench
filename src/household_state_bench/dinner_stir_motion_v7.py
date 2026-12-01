"""Actual-drawable ladle grip and immersion in the rendered soup surface.

V6 measured authored vertices in the rigid-body frame. Native OBJ import may
recenter a drawable, so that is not necessarily the visible mesh frame. V7
binds native drawable-to-body transforms for both ladle and soup, then checks
the real transformed bowl against the generated soup's upper triangle mesh.
This is kinematic visual geometry, not fluid or cutting/contact simulation.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math

from .dinner_cooking_motion import (
    _legacy, _v3, _add, _sub, _mul, _norm, _dot, _cross,
    _native_transform, interpolate_joints, BOWL_CENTER_LOCAL,
    STIR_PERIOD_SECONDS, STIR_RADIUS_M, BOWL_RADIUS_M, BOWL_DEPTH_M, stir_work_valid,
)
from .dinner_cooking_motion_v6 import PALM_GRIP_WRIST_LOCAL, _refine_right_wrist, _finger_curl
from .dinner_stir_motion_v6 import LADLE_IN_WRIST_ROTATION, ladle_grip_geometry, _point

SOUP_HALF_HEIGHT_M = .008
BOWL_CENTER_IMMERSION_M = .045
IMMERSION_MARGIN_M = .003


def bowl_mesh_vertices():
    """Both actual bowl shells, in original ladle OBJ model coordinates."""
    return tuple(_add(BOWL_CENTER_LOCAL, (
        (BOWL_RADIUS_M - (.0025 if inner else 0.)) * math.sin(math.pi * ring / 16.) * math.cos(2 * math.pi * segment / 24.),
        -(BOWL_DEPTH_M - (.0025 if inner else 0.)) * math.cos(math.pi * ring / 16.),
        (BOWL_RADIUS_M - (.0025 if inner else 0.)) * math.sin(math.pi * ring / 16.) * math.sin(2 * math.pi * segment / 24.)))
        for inner in (False, True) for ring in range(9) for segment in range(24))


def soup_upper_triangles(radius=.125, half_height=SOUP_HALF_HEIGHT_M, *, rings=12, slices=20):
    """Exact upper-half triangles of the preserved _write_ellipsoid helper."""
    if not all(math.isfinite(v) and v > 0 for v in (radius, half_height)):
        raise ValueError('Positive finite soup mesh dimensions required')
    if rings != 12 or slices != 20:
        raise ValueError('Only the actual archived soup tessellation is supported')
    vertices = [(radius * math.sin(math.pi * ring / rings) * math.cos(2 * math.pi * column / slices),
                 half_height * math.cos(math.pi * ring / rings),
                 radius * math.sin(math.pi * ring / rings) * math.sin(2 * math.pi * column / slices))
                for ring in range(rings + 1) for column in range(slices)]
    triangles = []
    for ring in range(rings // 2):
        for column in range(slices):
            a = ring * slices + column; b = ring * slices + (column + 1) % slices
            c, d = b + slices, a + slices
            triangles += [(vertices[a], vertices[c], vertices[d]), (vertices[a], vertices[b], vertices[c])]
    return tuple(triangles)


def soup_surface_height(x, z, triangles):
    """Vertical hit on the actual polygonal upper surface, in soup mesh frame."""
    if not math.isfinite(x) or not math.isfinite(z):
        raise ValueError('Finite soup X/Z required')
    hits = []
    for a, b, c in triangles:
        denominator = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2])
        if abs(denominator) < 1e-15:
            continue
        u = ((b[2] - c[2]) * (x - c[0]) + (c[0] - b[0]) * (z - c[2])) / denominator
        v = ((c[2] - a[2]) * (x - c[0]) + (a[0] - c[0]) * (z - c[2])) / denominator
        w = 1. - u - v
        if min(u, v, w) >= -1e-9:
            hits.append(u * a[1] + v * b[1] + w * c[1])
    return max(hits) if hits else None


def immersed_bowl_target(phase, triangles, *, radius=STIR_RADIUS_M, depth=BOWL_CENTER_IMMERSION_M):
    if not math.isfinite(phase) or not .005 <= radius <= .06 or not .035 <= depth <= .060:
        raise ValueError('Finite phase, small circle and 3.5..6cm immersion required')
    angle = 2. * math.pi * (phase % 1.)
    x, z = radius * math.cos(angle), radius * math.sin(angle)
    surface = soup_surface_height(x, z, triangles)
    if surface is None:
        raise RuntimeError('Stirring target is outside the actual soup mesh')
    return (x, surface - depth, z)


def bowl_liquid_evidence(points_in_soup, center_in_soup, triangles, *, margin=IMMERSION_MARGIN_M):
    """Depth refers to the rendered upper surface, not the shallow skin volume."""
    points = tuple(_v3(p) for p in points_in_soup); center = _v3(center_in_soup)
    if not points:
        raise ValueError('Actual transformed bowl vertices required')
    depths = []
    for p in points:
        surface = soup_surface_height(p[0], p[2], triangles)
        depths.append(None if surface is None else surface - p[1])
    center_surface = soup_surface_height(center[0], center[2], triangles)
    center_depth = None if center_surface is None else center_surface - center[1]
    fraction = sum(d is not None and d >= margin for d in depths) / len(depths)
    finite = [d for d in depths if d is not None]
    return dict(bowl_submerged_fraction=fraction, bowl_mesh_sample_count=len(points),
                bowl_surface_covered_fraction=len(finite) / len(points),
                center_depth_below_surface_m=center_depth,
                bowl_surface_depth_range_m=[min(finite), max(finite)] if finite else None,
                liquid_contact_valid=bool(fraction >= .98 and len(finite) == len(points)
                                          and center_depth is not None and .030 <= center_depth <= .075))


def _transform_distance(a, b):
    return max(_norm(_sub(_point(a, p), _point(b, p)))
               for p in ((0., 0., 0.), (.1, 0., 0.), (0., .1, 0.), (0., 0., .1)))


def _matrix_rows(transform):
    origin = _point(transform, (0., 0., 0.))
    axes = [_sub(_point(transform, p), origin) for p in ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))]
    if (any(abs(_norm(a) - 1.) > 1e-5 for a in axes)
            or any(abs(_dot(axes[i], axes[j])) > 1e-5 for i in range(3) for j in range(i))
            or _dot(axes[0], _cross(axes[1], axes[2])) < .99999):
        raise RuntimeError('The ladle/soup drawable must have a proper rigid native mesh frame')
    return [[axes[column][row] for column in range(3)] + [origin[row]] for row in range(3)] + [[0., 0., 0., 1.]]


def bind_native_drawable_frame(obj):
    """Read native visual nodes; reject distinct frames instead of guessing one.

    The procedural OBJ has no authored node hierarchy. Material drawables may
    repeat one mesh frame; multiple different frames need explicit inspection.
    """
    nodes = tuple(obj.visual_scene_nodes)
    if not nodes:
        raise RuntimeError('Native visual drawable frame is unavailable')
    frames = tuple(obj.transformation.inverted() @ node.absolute_transformation() for node in nodes)
    first = frames[0]; rows = _matrix_rows(first)
    if any(_transform_distance(first, other) > 1e-6 for other in frames[1:]):
        raise RuntimeError('Procedural native visual nodes have ambiguous model frames')
    return first, dict(native_object_id=int(obj.object_id), visual_node_count=len(nodes),
                       model_to_body_rows=rows, model_frame_source='native_visual_scene_nodes_absolute_transform')


@dataclass
class ImmersedLadleStirPose:
    env: object = field(repr=False)
    pose: object = field(repr=False)
    pot: object = field(repr=False)
    ladle: object = field(repr=False)
    soup: object = field(repr=False)
    grasp_manager: object = field(repr=False)
    keyframes: tuple = field(repr=False)
    spherical_starts: tuple
    left_target: tuple
    actor_right: tuple
    start_time: float
    keep_transform: object = field(repr=False)
    ladle_mesh_to_body: object = field(repr=False)
    soup_mesh_to_body: object = field(repr=False)
    soup_triangles: tuple = field(repr=False)
    frame_receipts: dict = field(repr=False)
    finger_channels: tuple = field(default=(), repr=False)
    ik_receipts: tuple = field(default=(), repr=False)
    period: float = STIR_PERIOD_SECONDS
    pot_radius: float = .15
    pot_height: float = .24
    immersion_depth: float = BOWL_CENTER_IMMERSION_M
    palm_grip_local: tuple = PALM_GRIP_WRIST_LOCAL
    _sample: dict = field(default_factory=dict, init=False, repr=False)
    _last_time: object = field(default=None, init=False, repr=False)
    _last_hand: object = field(default=None, init=False, repr=False)
    _recent_hands: list = field(default_factory=list, init=False, repr=False)
    _kinematic_keep_adapter: bool = field(default=False, init=False, repr=False)

    def _soup_frame(self):
        return self.soup.transformation @ self.soup_mesh_to_body

    def _bowl_target(self, phase):
        return _point(self._soup_frame(), immersed_bowl_target(phase, self.soup_triangles, depth=self.immersion_depth))

    def apply(self, native_time_seconds=None):
        legacy = _legacy(); sim = legacy._sim(self.env)
        now = float(sim.get_world_time() if native_time_seconds is None else native_time_seconds)
        if not math.isfinite(now) or now < self.start_time - 1e-7 or (self._last_time is not None and now < self._last_time - 1e-7):
            raise RuntimeError('Stir motion requires the actual monotone native clock')
        gm = self.grasp_manager
        if int(gm.ee_index) != 1 or not gm.is_grasped or gm.snap_idx != self.ladle.object_id:
            raise RuntimeError('Runner must install the actual right EE1 ladle grasp before apply')
        phase = ((now - self.start_time) / self.period) % 1.
        position = phase * len(self.keyframes); index = int(position) % len(self.keyframes)
        self.pose.joints = interpolate_joints(self.keyframes[index], self.keyframes[(index + 1) % len(self.keyframes)],
                                              position - math.floor(position), self.spherical_starts)
        self.pose.apply()
        if getattr(gm, '_kinematic_mode', False) is True:
            if not hasattr(gm, '_keep_T'):
                raise RuntimeError('Unsupported native kinematic grasp keep-transform layout')
            gm._keep_T = self.keep_transform; self._kinematic_keep_adapter = True
        gm.update_object_to_grasp()
        hands = tuple(_v3(p) for p in legacy._measure_hands(self.pose.human))
        dt = 0. if self._last_time is None else now - self._last_time
        instant = 0. if self._last_hand is None else _norm(_sub(hands[1], self._last_hand))
        delta = instant
        if self._last_time is not None and abs(dt) < 1e-7:
            delta = self._sample.get('right_hand_delta_m', 0.); dt = self._sample.get('motion_sample_dt_seconds', 0.)
        else:
            self._recent_hands = [(t, p) for t, p in self._recent_hands if 0 <= now - t <= .35]
            delta = max([instant] + [_norm(_sub(hands[1], p)) for _, p in self._recent_hands])
            self._recent_hands.append((now, hands[1])); self._last_time, self._last_hand = now, hands[1]
        bowl = self._bowl_target(phase)
        geometry = ladle_grip_geometry(bowl, self.actor_right, palm_grip=self.palm_grip_local)
        self._sample = dict(mode='actual_mesh_immersed_right_palm_ladle_stir_v7', native_time_seconds=now,
                            motion_phase=phase, period_seconds=self.period, keyframe_count=len(self.keyframes),
                            target_hand_world=[list(self.left_target), list(geometry['right'])],
                            bowl_target_world=list(bowl), right_hand_delta_m=delta,
                            instantaneous_hand_delta_m=instant, motion_evidence_window_seconds=.35,
                            motion_sample_dt_seconds=dt)
        return self

    def audit(self):
        result = deepcopy(self._sample)
        if not result:
            return result
        legacy = _legacy(); sim = legacy._sim(self.env); human = self.pose.human; gm = self.grasp_manager
        hands = tuple(_v3(v) for v in legacy._measure_hands(human))
        mesh_world = self.ladle.transformation @ self.ladle_mesh_to_body
        world_points = [_point(mesh_world, p) for p in bowl_mesh_vertices()]
        pot_inverse = self.pot.transformation.inverted()
        pot_points = [_point(pot_inverse, p) for p in world_points]
        radial = max(math.hypot(p[0], p[2]) for p in pot_points)
        low, high = min(p[1] for p in pot_points), max(p[1] for p in pot_points)
        inside = radial <= self.pot_radius - .015 and low >= -self.pot_height / 2 + .014 and high <= self.pot_height / 2 + .002
        soup_inverse = self._soup_frame().inverted(); bowl_world = _point(mesh_world, BOWL_CENTER_LOCAL)
        liquid = bowl_liquid_evidence([_point(soup_inverse, p) for p in world_points],
                                     _point(soup_inverse, bowl_world), self.soup_triangles)
        palm = _point(human.ee_transform(1), self.palm_grip_local); grip = _point(mesh_world, (0., 0., 0.))
        grip_error = _norm(_sub(palm, grip))
        errors = [_norm(_sub(hands[i], result['target_hand_world'][i])) for i in (0, 1)]
        ee_index = int(gm.ee_index)
        grasped = bool(ee_index == 1 and gm.is_grasped and gm.snap_idx == self.ladle.object_id)
        at_stove = math.hypot(*(_sub(_v3(human.base_pos), _v3(self.pot.translation))[i] for i in (0, 2))) < 1.2
        fresh = abs(float(sim.get_world_time()) - result['native_time_seconds']) < .01
        actual_keep = getattr(gm, '_keep_T', None)
        keep_error = None if actual_keep is None else _transform_distance(actual_keep, self.keep_transform)
        keep_matches = keep_error is not None and keep_error < 1e-5
        # Detect changes to the imported graphic frame as well as body motion.
        live_ladle, _ = bind_native_drawable_frame(self.ladle)
        live_soup, _ = bind_native_drawable_frame(self.soup)
        frames_match = (_transform_distance(live_ladle, self.ladle_mesh_to_body) < 1e-5
                        and _transform_distance(live_soup, self.soup_mesh_to_body) < 1e-5)
        result.update(liquid)
        result.update(human_uid=self.pose.uid, actual_hand_world=[list(p) for p in hands],
                      hand_target_distances_m=errors, right_hand_grip_distance_m=grip_error,
                      right_hand_grip_world=list(palm), ladle_grip_world=list(grip),
                      palm_grip_wrist_local=list(self.palm_grip_local), ladle_handle=self.ladle.handle,
                      ladle_native_id=int(self.ladle.object_id), ladle_grasped=grasped,
                      human_ee_index=ee_index, grasped_native_id=gm.snap_idx,
                      bowl_inside_pot=bool(inside), bowl_world=list(bowl_world),
                      bowl_radial_extent_m=radial, bowl_local_height_range_m=[low, high], human_at_stove=at_stove,
                      native_clock_matches_sample=fresh, actual_keep_transform_matches=keep_matches,
                      actual_drawable_frames_match_binding=frames_match, drawable_frame_bindings=deepcopy(self.frame_receipts),
                      soup_native_id=int(self.soup.object_id), soup_surface_source='actual_drawable_archived_12x20_upper_triangles',
                      requested_center_immersion_m=self.immersion_depth, keep_transform_probe_error_m=keep_error,
                      kinematic_keep_transform_adapter=self._kinematic_keep_adapter,
                      finger_channels=deepcopy(list(self.finger_channels)), finger_pose_authored=bool(self.finger_channels),
                      native_gripper_channels=list(getattr(human.params, 'gripper_joints', [])),
                      finger_contact_simulated=False, physical_contact_simulated=False, fluid_simulated=False,
                      visual_only=True, static_pose=False, original_archive_modified=False,
                      stir_motion_valid=fresh and frames_match and keep_matches and grip_error < .025
                          and liquid['liquid_contact_valid'] and stir_work_valid(errors,
                              grasped=grasped, bowl_inside=inside, at_stove=at_stove,
                              hand_delta=result['right_hand_delta_m'], delta_seconds=result['motion_sample_dt_seconds']))
        return result

    def restore(self):
        self.pose.restore()


def set_immersed_ladle_stir_pose(env, pot, ladle, native_time_seconds, grasp_manager, *, soup_object,
                                human_uid=1, soup_radius=.125, soup_half_height=SOUP_HALF_HEIGHT_M,
                                keyframes=4, period_seconds=STIR_PERIOD_SECONDS,
                                pot_radius=.15, pot_height=.24, immersion_depth=BOWL_CENTER_IMMERSION_M,
                                palm_grip_local=PALM_GRIP_WRIST_LOCAL):
    """Select right-wrist EE1 first; snap with pose.keep_transform, then apply."""
    legacy = _legacy(); sim = legacy._sim(env); human = legacy._human(sim, human_uid)
    pot, ladle, soup = (legacy._object(env, obj) for obj in (pot, ladle, soup_object))
    now = float(native_time_seconds)
    if not math.isfinite(now) or now < 0 or keyframes != 4 or not math.isfinite(period_seconds) or period_seconds < 1.5:
        raise ValueError('Actual native time, four keyframes and period >=1.5 seconds required')
    if int(grasp_manager.ee_index) != 1 or grasp_manager.is_grasped:
        raise RuntimeError('Prepare ladle IK with empty anatomical right-wrist EE1 manager')
    palm_grip_local = _v3(palm_grip_local)
    ladle_frame, ladle_receipt = bind_native_drawable_frame(ladle)
    soup_frame, soup_receipt = bind_native_drawable_frame(soup)
    triangles = soup_upper_triangles(soup_radius, soup_half_height)
    target_local = immersed_bowl_target(0., triangles, depth=immersion_depth)
    soup_world = soup.transformation @ soup_frame
    origin = _v3(pot.translation); soup_center = _point(soup_world, (0., 0., 0.))
    soup_in_pot = _point(pot.transformation.inverted(), soup_center)
    if (math.hypot(soup_in_pot[0], soup_in_pot[2]) > .01
            or not -pot_height / 2 < soup_in_pot[1] < pot_height / 2):
        raise RuntimeError('Actual soup drawable must be visible and centred inside this pot')
    provisional = legacy.set_human_work_pose(env, _add(soup_center, (0., .12, 0.)),
                                            human_uid=human_uid, face_target=True, allow_manual_fallback=False)
    right = _v3(legacy._right_axis(human)); provisional.restore()
    left = _add(_add(origin, _mul(right, -pot_radius)), (0., soup_center[1] - origin[1] + .035, 0.))
    initial = ladle_grip_geometry(_point(soup_world, target_local), right, palm_grip=palm_grip_local)
    center = _mul(_add(left, initial['right']), .5)
    first, frames, receipts, finger_channels = None, [], [], []
    try:
        first = legacy._merge_pose(env, center, [left, initial['right']], human_uid=human_uid,
                                  face_target=True, correction_rounds=4)
        for index in range(keyframes):
            bowl = _point(soup_world, immersed_bowl_target(index / keyframes, triangles, depth=immersion_depth))
            geometry = ladle_grip_geometry(bowl, right, palm_grip=palm_grip_local)
            first.apply()
            receipts.append(_refine_right_wrist(first, geometry['right'], geometry['wrist_rotation'], first.details['chain_info']))
            values, finger_channels = _finger_curl(first.joints, human.sim_obj, legacy._quaternion_increment)
            frames.append(tuple(float(v) for v in values))
        starts = tuple(int(human.sim_obj.get_link_joint_pos_offset(link)) for link in human.sim_obj.get_link_ids()
                       if int(human.sim_obj.get_link_num_joint_pos(link)) == 4)
        first.joints = list(frames[0]); first.apply()
        # GM stores body frame, while the palm grips model origin in the actual
        # render frame. Compensate native mesh recentering exactly once here.
        keep = _native_transform(LADLE_IN_WRIST_ROTATION, palm_grip_local) @ ladle_frame.inverted()
        ladle.transformation = human.ee_transform(1) @ keep
        return ImmersedLadleStirPose(env, first, pot, ladle, soup, grasp_manager, tuple(frames), starts,
                                    left, right, now, keep, ladle_frame, soup_frame, triangles,
                                    dict(ladle=ladle_receipt, soup=soup_receipt), tuple(finger_channels), tuple(receipts),
                                    period_seconds, pot_radius, pot_height, immersion_depth, palm_grip_local)
    except BaseException:
        if first is not None:
            first.restore()
        raise
