"""Distance-synchronised native walking for the authored Dinner reference.

The path follower still owns root position/yaw, navigation and grasp lifetime.
Human legs use Habitat's existing walk mocap. Spot uses a small authored trot,
fitted once through native leg FK. Neither is a learned locomotion controller or
force/contact simulation. This module never steps physics or chooses a route.
"""
from __future__ import annotations

from copy import deepcopy
import math


def _point(value):
    result = tuple(float(v) for v in value)
    if len(result) != 3 or not all(math.isfinite(v) for v in result):
        raise ValueError('A finite three-vector is required')
    return result


def horizontal_distance(previous, current):
    a, b = _point(previous), _point(current)
    return math.hypot(b[0]-a[0], b[2]-a[2])


def wrapped_angle(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('Finite angle required')
    return (value+math.pi) % (2*math.pi)-math.pi


def bounded_heading(previous_yaw, desired_yaw, dt_seconds, *, max_yaw_rate=2.4):
    """Optional path-follower helper; the caller decides when to translate."""
    if not math.isfinite(dt_seconds) or not 0 < dt_seconds <= .25 or not math.isfinite(max_yaw_rate) or max_yaw_rate <= 0:
        raise ValueError('Positive bounded dt and angular rate required')
    delta=wrapped_angle(desired_yaw-previous_yaw)
    return wrapped_angle(previous_yaw+max(-max_yaw_rate*dt_seconds,min(max_yaw_rate*dt_seconds,delta)))


def trot_foot_offset(phase, *, stride_distance=.60, clearance=.045):
    """One foot's fore/aft displacement and lift; stance cancels root travel.

    Phase advances by actual root distance / stride_distance, not by time.
    The first half is planted stance, the second half is a lifted swing.
    """
    if not all(math.isfinite(v) for v in (phase, stride_distance, clearance)) or not .20 <= stride_distance <= .70 or not .01 <= clearance <= .08:
        raise ValueError('Bounded finite stride and foot clearance required')
    p = phase % 1.
    if p < .5:
        return (stride_distance*(.25-p), 0., 'stance')
    u = (p-.5)*2.
    return (stride_distance*(u-.5)*.5, clearance*math.sin(math.pi*u), 'swing')


def lower_body_slices(native_object):
    """Only actual named leg/foot channels, never assume mocap array order."""
    rows = []
    for link in native_object.get_link_ids():
        name = native_object.get_link_name(link).lower()
        if any(part in name for part in ('hip', 'knee', 'ankle', 'toe', 'heel', 'foot')):
            count = int(native_object.get_link_num_joint_pos(link))
            if count:
                rows.append(dict(link=int(link), name=native_object.get_link_name(link),
                    start=int(native_object.get_link_joint_pos_offset(link)), count=count))
    if not rows:
        raise RuntimeError('No native lower-body joint channels were discovered')
    return rows


def merge_lower_body(current, walking, slices):
    """Retain every carrying arm/finger channel byte-for-byte as floats."""
    if len(current) != len(walking) or not current:
        raise ValueError('Matching full native joint arrays required')
    result = [float(v) for v in current]
    for row in slices:
        start, count = row['start'], row['count']
        if type(start) is not int or type(count) is not int or start < 0 or count < 1 or start+count > len(result):
            raise ValueError('Lower-body joint slice escaped the native joint array')
        result[start:start+count] = [float(v) for v in walking[start:start+count]]
    if not all(math.isfinite(v) for v in result):
        raise ValueError('Native joint arrays must be finite')
    return result


def _world(node):
    value = node.absolute_transformation
    return value() if callable(value) else value


def _matrix_snapshot(matrix):
    """Immutable native-column values: the SDK reset retains its input alias."""
    return tuple(tuple(float(matrix[column][row]) for row in range(4))
                 for column in range(4))


def _matrix_from_snapshot(mn, snapshot):
    return mn.Matrix4(*(mn.Vector4(column) for column in snapshot))


def _assert_path_root(uid, expected, actual):
    expected, actual = _point(expected), _point(actual)
    if horizontal_distance(actual, expected) > .002:
        raise RuntimeError('Walking pose changed the authoritative path root: '
                           'uid='+str(uid)+' expected='+str(expected)+' actual='+str(actual))


def _sole_marker(native_object, link):
    """Freeze a real mesh-bounds bottom point in its native link frame."""
    import magnum as mn
    node = native_object.get_link_scene_node(link)
    box = node.cumulative_bb
    local = [mn.Vector3(x, y, z) for x in (box.min[0], box.max[0])
             for y in (box.min[1], box.max[1]) for z in (box.min[2], box.max[2])]
    transform = _world(node)
    points = [transform.transform_point(p) for p in local]
    low = min(float(p[1]) for p in points)
    chosen = [p for p, q in zip(local, points) if float(q[1])-low < 1e-5]
    if not chosen or max(math.dist(_point(points[0]), _point(p)) for p in points) < .005:
        raise RuntimeError('Native foot bounds are absent/degenerate')
    return tuple(sum(float(p[i]) for p in chosen)/len(chosen) for i in range(3))


def _marker_world(native_object, link, marker):
    import magnum as mn
    return _point(_world(native_object.get_link_scene_node(link)).transform_point(mn.Vector3(marker)))


def _leg_label(names):
    text = ' '.join(names).lower().replace('-', '_').replace('.', '_')
    for label, variants in (('fl', ('fl_', 'front_left', 'left_front')),
                            ('fr', ('fr_', 'front_right', 'right_front')),
                            ('hl', ('hl_', 'rl_', 'rear_left', 'left_rear', 'hind_left', 'back_left')),
                            ('hr', ('hr_', 'rr_', 'rear_right', 'right_rear', 'hind_right', 'back_right'))):
        if any(v in text for v in variants):
            return label
    raise RuntimeError('Cannot identify native Spot leg names: '+text)


class NativeDinnerLocomotion:
    """Call step after setting the path root, then update the held payload.

    ``stop`` is for transport stops only. Do not call it over an active cooking
    pose. ``audit`` reads actual FK; it does not certify contact or navigation.
    """
    def __init__(self, env, *, human_uid=1, robot_uid=0, stride_distance=.60,
                 spot_clearance=.045, spot_keyframes=16):
        import magnum as mn
        from habitat.articulated_agent_controllers import HumanoidRearrangeController
        self.sim = env.sim if hasattr(env, 'sim') else env
        self.human_uid, self.robot_uid = human_uid, robot_uid
        self.mn = mn
        human = self._actor(human_uid)
        name = self.sim.habitat_config.agents_order[human_uid]
        self.controller = HumanoidRearrangeController(self.sim.habitat_config.agents[name].motion_data_path)
        self.human_lower = lower_body_slices(human.sim_obj)
        self.human_foot_links={human.sim_obj.get_link_name(link):int(link)for link in human.sim_obj.get_link_ids()
            if human.sim_obj.get_link_name(link).lower()in('left_foot','right_foot','left_ankle','right_ankle')}
        if type(spot_keyframes) is not int or spot_keyframes < 8 or spot_keyframes > 32:
            raise ValueError('Eight to32 fixed Spot keyframes required')
        trot_foot_offset(0., stride_distance=stride_distance, clearance=spot_clearance)
        self.stride, self.clearance, self.frame_count = stride_distance, spot_clearance, spot_keyframes
        self.distance = {human_uid:0., robot_uid:0.}
        self.gait_distance = {human_uid:0., robot_uid:0.}
        self.moving = {human_uid:False, robot_uid:False}
        self.last_yaw = {uid:float(self._actor(uid).base_rot) for uid in (human_uid, robot_uid)}
        self.last = {}
        self.spot_frames = None
        robot = self._actor(robot_uid)
        self.leg_ids = [int(v) for v in robot.params.leg_joints]
        self.leg_rest = tuple(float(v) for v in robot.params.leg_init_params)
        if len(self.leg_ids) != len(self.leg_rest) or len(self.leg_ids) != 12:
            raise RuntimeError('Expected four native three-joint Spot legs')
        self.initial_spot_legs=tuple(float(v) for v in robot.leg_joint_pos)
        robot.leg_joint_pos=list(self.leg_rest);robot.update()
        if max(abs(float(a)-b) for a,b in zip(robot.leg_joint_pos,self.leg_rest))>1e-5:
            raise RuntimeError('Native Spot standing leg initialization did not apply')
        self.leg_groups, self.spot_feet = self._spot_leg_groups(robot)
        self.fit_receipt = None

    def _actor(self, uid):
        return self.sim.agents_mgr[uid].articulated_agent

    def _spot_leg_groups(self, robot):
        obj = robot.sim_obj; rows, feet = {}, {}
        links = list(obj.get_link_ids())
        for offset in range(0, 12, 3):
            ids = self.leg_ids[offset:offset+3]
            names = [obj.get_link_name(link) for link in ids]
            label = _leg_label(names)
            if label in rows:
                raise RuntimeError('Duplicated native Spot leg group')
            descendants = []
            parent=getattr(obj,'get_link_parent',None)
            if callable(parent):
                for link in links:
                    ancestry, cursor = set(), int(link)
                    while cursor >= 0 and cursor not in ancestry:
                        ancestry.add(cursor); cursor = int(parent(cursor))
                    if ids[-1] in ancestry:
                        descendants.append(int(link))
            else:
                # This runtime can omit get_link_parent. Spot's actual named
                # leg chains are fl/fr/hl/hr, recorded rather than inferred by
                # arbitrary link order. No missing hierarchy is claimed known.
                for link in links:
                    try:same=_leg_label([obj.get_link_name(link)])==label
                    except RuntimeError:same=False
                    if same:descendants.append(int(link))
            preferred = [link for link in descendants if any(s in obj.get_link_name(link).lower() for s in ('foot', 'toe'))]
            foot_link = preferred[-1] if preferred else ids[-1]
            feet[label] = dict(link=foot_link, name=obj.get_link_name(foot_link), marker=_sole_marker(obj, foot_link),
                marker_scope='named_foot_bounds_proxy'if preferred else'native_last_leg_link_bounds_proxy',
                hierarchy_api_available=callable(parent))
            rows[label] = dict(indices=list(range(offset, offset+3)), links=ids, names=names)
        if set(rows) != {'fl', 'fr', 'hl', 'hr'}:
            raise RuntimeError('All four anatomical Spot legs must be identified')
        return rows, feet

    def _fit_spot(self):
        """One bounded setup-time FK fit, never a world step or route change."""
        import numpy as np
        robot = self._actor(self.robot_uid); obj = robot.sim_obj
        original = list(robot.leg_joint_pos); before = float(self.sim.get_world_time())
        frames, errors = [], []
        try:
            robot.leg_joint_pos = list(self.leg_rest); robot.update()
            rests = {key:np.asarray(_marker_world(obj, row['link'], row['marker'])) for key,row in self.spot_feet.items()}
            yaw = float(robot.base_rot); forward = np.asarray([math.cos(yaw), 0., -math.sin(yaw)])
            for frame in range(self.frame_count):
                values = np.asarray(self.leg_rest, dtype=float).copy(); phase = frame/self.frame_count
                for key, group in self.leg_groups.items():
                    foot = self.spot_feet[key]; indices = group['indices']
                    shift, height, _ = trot_foot_offset(phase+(0. if key in ('fl','hr') else .5), stride_distance=self.stride, clearance=self.clearance)
                    target = rests[key]+forward*shift+np.asarray([0.,height,0.])
                    for _ in range(18):
                        robot.leg_joint_pos = values.tolist(); robot.update()
                        actual = np.asarray(_marker_world(obj, foot['link'], foot['marker'])); error = target-actual
                        if float(np.linalg.norm(error)) < .004:
                            break
                        columns=[]
                        for index in indices:
                            candidate=values.copy();candidate[index]+=.006
                            robot.leg_joint_pos=candidate.tolist();robot.update()
                            columns.append((np.asarray(_marker_world(obj,foot['link'],foot['marker']))-actual)/.006)
                        jacobian=np.stack(columns,axis=1)
                        step=np.linalg.solve(jacobian.T@jacobian+np.eye(3)*.012**2,jacobian.T@error)
                        step=np.clip(step,-.12,.12)
                        for index,amount in zip(indices,step):
                            values[index]=np.clip(values[index]+amount,self.leg_rest[index]-.70,self.leg_rest[index]+.70)
                    robot.leg_joint_pos=values.tolist();robot.update()
                    error=float(np.linalg.norm(target-np.asarray(_marker_world(obj,foot['link'],foot['marker']))))
                    errors.append(dict(frame=frame,leg=key,error_m=error))
                    if error>.025:
                        raise RuntimeError('Spot native foot keyframe failed25mm fit: '+str(errors[-1]))
                frames.append(tuple(float(v) for v in values))
            self.spot_frames=tuple(frames)
            self.fit_receipt=dict(method='authored_diagonal_trot_native_FK_DLS',keyframes=self.frame_count,
                stride_distance_m=self.stride,clearance_m=self.clearance,maximum_foot_target_error_m=max(r['error_m']for r in errors),
                sampled_errors=errors,physical_contact_validated=False)
        finally:
            robot.leg_joint_pos=original;robot.update()
            if abs(float(self.sim.get_world_time())-before)>1e-7:
                raise RuntimeError('Gait fitting advanced native time')

    def step(self, uid, previous_position, current_position, dt_seconds, *, carrying=False):
        if uid not in self.distance or not math.isfinite(dt_seconds) or not 0 < dt_seconds <= .25:
            raise ValueError('Known actor and bounded positive control dt required')
        distance=horizontal_distance(previous_position,current_position)
        if distance > 2.5*dt_seconds+.01:
            raise RuntimeError('A teleport is not a walking step')
        actor=self._actor(uid);yaw=float(actor.base_rot)
        delta_yaw=wrapped_angle(yaw-self.last_yaw[uid])
        if distance < 1e-6 and abs(delta_yaw)<1e-5:
            self.stop(uid, carrying=carrying)
            return self.audit(uid)
        before=float(self.sim.get_world_time());base=_matrix_snapshot(actor.base_transformation)
        self.distance[uid]+=distance
        # Turning is actual root motion too. It can animate a turn, while a
        # blocked root with neither displacement nor yaw never runs in place.
        self.gait_distance[uid]+=distance+.18*abs(delta_yaw)
        if uid==self.human_uid:
            if not self.moving[uid]:
                self.controller.reset(_matrix_from_snapshot(self.mn,base))
            # The SDK advances its mocap frame only for nonzero forward_delta.
            # Sampling an angular arc animates an actual in-place root turn;
            # its internal translation is discarded in favour of ``base``.
            self.controller.translate_and_rotate_with_gait(distance+.18*abs(delta_yaw),delta_yaw)
            walking=list(self.controller.joint_pose)
            joints=merge_lower_body(list(actor.sim_obj.joint_positions),walking,self.human_lower) if carrying else walking
            # reset stores the supplied Matrix4 by reference, and translate
            # mutates its translation in-place. Rebuild from immutable values,
            # never apply that controller-owned (now translated) root.
            actor.set_joint_transform(joints,self.controller.obj_transform_offset,
                                      _matrix_from_snapshot(self.mn,base));actor.update()
        else:
            if self.spot_frames is None:self._fit_spot()
            phase=(self.gait_distance[uid]/self.stride)%1.;position=phase*self.frame_count;index=int(position)%self.frame_count
            alpha=position-math.floor(position)
            actor.leg_joint_pos=[a*(1-alpha)+b*alpha for a,b in zip(self.spot_frames[index],self.spot_frames[(index+1)%self.frame_count])]
            actor.update()
        self.last_yaw[uid]=yaw;self.moving[uid]=True
        _assert_path_root(uid,current_position,actor.base_pos)
        if abs(float(self.sim.get_world_time())-before)>1e-7:
            raise RuntimeError('Walking pose advanced native time')
        self.last[uid]=dict(actual_step_distance_m=distance,actual_yaw_delta_radians=delta_yaw,
                           dt_seconds=float(dt_seconds),carrying=bool(carrying))
        return self.audit(uid)

    def stop(self, uid, *, carrying=False):
        if uid not in self.distance:raise ValueError('Unknown actor')
        actor=self._actor(uid)
        expected=_point(actor.base_pos);before=float(self.sim.get_world_time())
        if uid==self.human_uid:
            base=_matrix_snapshot(actor.base_transformation)
            self.controller.reset(_matrix_from_snapshot(self.mn,base));self.controller.calculate_stop_pose()
            joints=merge_lower_body(list(actor.sim_obj.joint_positions),list(self.controller.joint_pose),self.human_lower) if carrying else list(self.controller.joint_pose)
            actor.set_joint_transform(joints,self.controller.obj_transform_offset,
                                      _matrix_from_snapshot(self.mn,base));actor.update()
        else:
            actor.leg_joint_pos=list(self.leg_rest);actor.update()
        _assert_path_root(uid,expected,actor.base_pos)
        if abs(float(self.sim.get_world_time())-before)>1e-7:
            raise RuntimeError('Stopping pose advanced native time')
        self.moving[uid]=False;self.last_yaw[uid]=float(actor.base_rot)
        self.last[uid]=dict(actual_step_distance_m=0.,carrying=bool(carrying))

    def audit(self, uid):
        actor=self._actor(uid);obj=actor.sim_obj
        result=dict(actor_uid=uid,native_time_seconds=float(self.sim.get_world_time()),
            base_position=list(_point(actor.base_pos)),base_yaw=float(actor.base_rot),moving=self.moving[uid],
            actual_path_distance_m=self.distance[uid],distance_driven=True,physical_contact_validated=False,
            gait_sample_distance_with_turn_arc_m=self.gait_distance[uid],turn_arc_radius_m=.18,
            gait_kind='native_humanoid_walk_mocap'if uid==self.human_uid else'authored_native_FK_diagonal_trot',
            scope='Authored kinematic presentation; not a learned policy or locomotion benchmark',**deepcopy(self.last.get(uid,{})))
        if uid==self.robot_uid:
            ground=float(actor.base_pos[1])
            result.update(gait_phase=(self.gait_distance[uid]/self.stride)%1.,gait_distance_with_turn_arc_m=self.gait_distance[uid],
                turn_arc_radius_m=.18,leg_joint_positions=list(float(v)for v in actor.leg_joint_pos),
                original_leg_joint_positions=list(self.initial_spot_legs),standing_leg_joint_positions=list(self.leg_rest),
                foot_plane_reference_y=ground,foot_plane_reference='Current path-root/navmesh height; not a ray-certified contact surface',
                native_leg_groups=deepcopy(self.leg_groups),native_feet={key:dict(link=row['link'],name=row['name'],
                    marker_scope=row['marker_scope'],hierarchy_api_available=row['hierarchy_api_available'],
                    world_point=list(_marker_world(obj,row['link'],row['marker'])),
                    height_above_path_root_m=_marker_world(obj,row['link'],row['marker'])[1]-ground)for key,row in self.spot_feet.items()},
                setup_fit=None if self.fit_receipt is None else{k:self.fit_receipt[k]for k in
                    ('method','keyframes','stride_distance_m','clearance_m','maximum_foot_target_error_m','physical_contact_validated')})
        else:
            result['native_lower_body_channels']=deepcopy(self.human_lower)
            result['native_walk_mocap_frame']=int(self.controller.walk_mocap_frame)
            result['native_feet_and_ankles']={name:dict(link=link,
                joint_origin_world=list(_point(_world(obj.get_link_scene_node(link)).translation)),
                joint_origin_height_above_path_root_m=float(_world(obj.get_link_scene_node(link)).translation[1])-float(actor.base_pos[1]),
                sole_or_contact_point=False)for name,link in self.human_foot_links.items()}
        return result
