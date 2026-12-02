"""Scripted native kinematic family reference; never a learned/VLM result.

Native navmesh paths, force grasps and authored seated joint interpolation are
explicit engineering abstractions. Closed-bag packing is semantic membership
after verified human work/release, not cloth or physical interior simulation.
Imports are native/CPU-safe until run_reference is explicitly called.
"""
import json
import math


class FamilyReference:
    def __init__(self, world, private_policy, max_seconds):
        import imageio.v2 as imageio
        from .family_workflow import FamilyWorkflow, BAG_MEMBERS
        self.w, self.flow, self.members = world, FamilyWorkflow(private_policy=private_policy), BAG_MEMBERS
        self.max_seconds, self.jobs, self.events, self.pose_records = float(max_seconds), {}, [], []
        self.packed, self.finished, self.delivered, self.supplied = set(), set(), set(), set()
        self.member_ids = {bag: [] for bag in self.members}
        self.initial_ids = {key: int(obj.object_id) for key, obj in world.items.items()}
        self.work_target, self.last_frame = None, None
        self.frame_records, self.walk_samples = [], []
        self.input_samples = set()
        self.writer = imageio.get_writer(str(world.out / 'family_reference.mp4'), fps=10,
                                         codec='libx264', quality=7, macro_block_size=1)
        self.metadata = (world.out / 'frame_metadata.jsonl').open('w', encoding='utf-8')
        self.native_start = float(world.sim.get_world_time())
        self.source_surface = {item: surface for bag, surface in
            (('backpack', 'activity'), ('suitcase', 'clothing'), ('lunch_cooler', 'snacks'), ('toiletry_bag', 'care'))
            for item in self.members[bag]}
        self.error = None
        self.terminal_native = None

    def event(self, event, **fields):
        row = dict(event=event, tick=self.w.tick, native_time_seconds=float(self.w.sim.get_world_time()), **fields)
        self.events.append(row)
        self.w.events.append(row)

    def require(self, valid, message):
        if not valid:
            raise RuntimeError(message)

    def holder(self, key):
        obj = self.w.items[key]
        for uid, name in ((0, 'robot'), (1, 'human')):
            gm = self.w.grasp(uid)
            if gm.is_grasped and int(gm.snap_idx) == int(obj.object_id):
                return name
        return None

    def local_grip(self, key):
        lo, hi = self.w.bounds(self.w.items[key])
        center = (lo + hi) * .5
        center[1] = lo[1] + (hi[1] - lo[1]) * .70
        return center

    def grip_world(self, key):
        return self.w.np.asarray(self.w.items[key].transformation.transform_point(self.w.mn.Vector3(self.local_grip(key))), dtype=float)

    def route(self, uid, target, candidate_guard=None):
        import heapq
        from .family_navigation import path_clear, obstacle_waypoints
        w, np = self.w, self.w.np
        target = np.asarray(target, dtype=float)
        start, best = w.sim.pathfinder.snap_point(w.actor(uid).base_pos), None
        boxes=[]
        for obj in (w.ready_table,w.chair):
            lo,hi=w.rotated_bounds(obj);position=np.asarray(obj.translation)
            boxes.append({'min_world':(position+lo).tolist(),'max_world':(position+hi).tolist()})
        radius=.25
        def route_clear(points):
            for index,box in enumerate(boxes):
                if path_clear(points,[box],radius):continue
                # A seated person starts within the packing chair's bounds.
                # Permit only the initial, bounded egress, never re-entry.
                if uid!=1 or index!=1 or np.linalg.norm(np.asarray(points[0])-np.asarray(start))>.01:return False
                outside=next((i for i,p in enumerate(points)if path_clear([p],[box],radius)),None)
                if outside is None:return False
                travelled=sum(float(np.linalg.norm(points[i+1]-points[i]))for i in range(outside))
                if travelled>1.5 or not path_clear(points[outside:],[box],radius):return False
            return True
        def native_path(a,b):
            path=w.hs.ShortestPath();path.requested_start=w.mn.Vector3(a);path.requested_end=w.mn.Vector3(b)
            if not w.sim.pathfinder.find_path(path):return None
            points=[np.asarray(x,dtype=float)for x in path.points]
            return (float(path.geodesic_distance),points)if route_clear(points)else None
        candidates=[]
        for approach_radius in (.48, .65, .85, 1.05):
            for angle in np.linspace(0, 2 * math.pi, 16, endpoint=False):
                point = w.sim.pathfinder.snap_point(w.mn.Vector3(float(target[0] + approach_radius * math.cos(angle)),
                    float(w.floor_y + .15), float(target[2] + approach_radius * math.sin(angle))))
                p = np.asarray(point, dtype=float)
                if not np.isfinite(p).all():
                    continue
                distance = float(np.linalg.norm(p[[0, 2]] - target[[0, 2]]))
                if distance > 1.4:
                    continue
                if candidate_guard is not None and not candidate_guard(p):
                    continue
                candidates.append((distance,p))
                direct=native_path(start,p)
                if direct is not None:
                    score = (distance,direct[0])
                    if best is None or score < best[0]:
                        points = direct[1][1:]
                        best = score, (points or [p])
        if best is None:
            # Added props are not in the shipped navmesh. Join native paths
            # around their inflated actual AABBs instead of walking through them.
            nodes=[np.asarray(start,dtype=float)]
            for x,z in obstacle_waypoints(boxes,radius=radius,margin=.07):
                point=np.asarray(w.sim.pathfinder.snap_point(w.mn.Vector3(x,w.floor_y,z)),dtype=float)
                if np.isfinite(point).all() and np.linalg.norm(point[[0,2]]-[x,z])<.15 and path_clear([point],boxes,radius):nodes.append(point)
            edges={i:[]for i in range(len(nodes))}
            for i,a in enumerate(nodes):
                for j,b in enumerate(nodes):
                    if i==j:continue
                    edge=native_path(a,b)
                    if edge is not None:edges[i].append((j,*edge))
            costs={0:0.};routes={0:[]};queue=[(0.,0)]
            while queue:
                cost,i=heapq.heappop(queue)
                if cost>costs[i]+1e-8:continue
                for j,length,points in edges[i]:
                    if cost+length<costs.get(j,float('inf')):
                        costs[j]=cost+length;routes[j]=routes[i]+points[1:];heapq.heappush(queue,(cost+length,j))
            for distance,p in candidates:
                for i in costs:
                    edge=native_path(nodes[i],p)
                    if edge is None:continue
                    score=(distance,costs[i]+edge[0])
                    if best is None or score<best[0]:best=score,(routes[i]+edge[1][1:] or [p])
        self.require(best is not None, 'No native navmesh route for actor ' + str(uid))
        self.require(route_clear([np.asarray(start)]+best[1]),'Added furniture path clearance failed')
        self.event('native_route_clearance',actor_uid=uid,context_count=len(boxes),inflated_radius_m=radius,
                   path_clear=True,native_geodesic_segments=True,
                   initial_chair_egress_allowed=uid==1 and not path_clear([np.asarray(start)],[boxes[1]],radius),
                   points=[p.tolist()for p in best[1]])
        return best[1]

    def move(self, uid, points):
        w, np, actor = self.w, self.w.np, self.w.actor(uid)
        position = np.asarray(actor.base_pos, dtype=float)
        before, yaw, budget = position.copy(), float(actor.base_rot), 1.1 * w.dt
        while points and budget > 1e-8:
            delta = points[0] - position
            distance = float(np.linalg.norm(delta))
            if np.linalg.norm(delta[[0, 2]]) > .001:
                yaw = math.atan2(-float(delta[2]), float(delta[0]))
            if distance <= budget:
                position, budget = points.pop(0), budget - distance
            else:
                position, budget = position + delta * budget / distance, 0.
        actor.base_rot, actor.base_pos = yaw, w.mn.Vector3(position)
        actor.update()
        travelled = float(np.linalg.norm(position - before))
        if uid == 1 and travelled > 1e-6:
            base = w.mn.Matrix4(actor.base_transformation)
            w.walk.reset(base)
            w.walk.translate_and_rotate_with_gait(travelled, 0.)
            actor.set_joint_transform(list(w.walk.joint_pose), w.walk.obj_transform_offset, base)
            actor.update()
            if len(self.walk_samples) < 20:
                self.walk_samples.append(dict(tick=w.tick, base_pos=list(actor.base_pos), mocap_frame=int(w.walk.walk_mocap_frame)))
        return not points

    def reach(self, target):
        pose = self.w.reach_helper(self.w.env, target, human_uid=1, hand=0, face_target=True,
                                   allow_manual_fallback=False)
        audit = pose.audit()
        self.pose_records.append(dict(tick=self.w.tick, kind='standing_native_reach', audit=audit))
        from .native_family_pose import refine_standing_reach
        fitted=refine_standing_reach(self.w.env,target,human_uid=1,hand=0,tolerance=.12,allow_spine=True)
        fitted_audit=fitted.audit()
        self.pose_records.append(dict(tick=self.w.tick,kind='standing_native_reach_FK_refinement',audit=fitted_audit))
        return fitted

    def grasp(self, uid, key, job):
        w, actor, obj, gm = self.w, self.w.actor(uid), self.w.items[key], self.w.grasp(uid)
        self.require(not gm.is_grasped and self.holder(key) is None, 'Native grasp ownership conflict')
        rotation = obj.rotation
        authored_rotation = w.mn.Quaternion(rotation.vector, rotation.scalar)
        gm.snap_to_obj(obj.object_id, force=True)
        actual = bool(gm.is_grasped and int(gm.snap_idx) == int(obj.object_id))
        self.require(actual, 'Native same-object snap_idx verification failed')
        evidence = dict(object_id=key, actor='robot' if uid == 0 else 'human', grasp_verified=actual)
        if key in self.finished:
            evidence.update(committed_member_ids=list(self.member_ids[key]), contents_retained=self.contents_retained(key))
        self.flow.ack_grasp(key, evidence['actor'], evidence)
        job.update(held=True, carry_rotation=authored_rotation, carry_yaw=float(actor.base_rot))
        self.update_held(uid, job)
        self.event('native_force_grasp', actor=evidence['actor'], object_id=key, native_id=int(obj.object_id),
                   same_id_verified=actual, force_grasp=True, contact_force_validated=False)

    def update_held(self, uid, job):
        if not job.get('held'):
            return
        w, key = self.w, job['key']
        gm = w.grasp(uid)
        self.require(gm.is_grasped and int(gm.snap_idx) == int(w.items[key].object_id), 'Native held object identity was lost')
        yaw = float(w.actor(uid).base_rot) - job['carry_yaw']
        rotation = w.mn.Quaternion.rotation(w.mn.Rad(yaw), w.mn.Vector3.y_axis()) * job['carry_rotation']
        obj = w.items[key]
        obj.rotation = rotation
        obj.translation = w.actor(uid).ee_transform(0).translation - rotation.transform_vector(w.mn.Vector3(self.local_grip(key)))

    def desnap(self, uid, key):
        gm, native_id = self.w.grasp(uid), int(self.w.items[key].object_id)
        self.require(gm.is_grasped and int(gm.snap_idx) == native_id, 'Releasing wrong native object')
        gm.desnap(force=True)
        released = not gm.is_grasped and self.holder(key) is None
        self.require(released and int(self.w.items[key].object_id) == native_id, 'Native same-object release failed')
        return released

    def contents_retained(self, bag):
        return (set(self.member_ids[bag]) == set(self.members[bag])
                and all(item in self.packed and float(self.w.items[item].translation[1]) < -20
                        and self.holder(item) is None for item in self.member_ids[bag]))

    def start_transport(self, purpose, key, slot=None):
        self.flow.claim_transport(key, purpose)
        self.jobs[0] = dict(kind=purpose, key=key, phase='approach', held=False, slot=slot,
                            points=self.route(0, self.grip_world(key)))
        if slot is not None and purpose == 'SupplyItem':
            self.w.input_slots[slot] = key
        self.event('robot_transport_started', purpose=purpose, object_id=key, reserved_slot=slot)

    def start_human_transport(self, kind, bag):
        self.jobs[1] = dict(kind=kind, key=bag, bag=bag, phase='approach', held=False,
                            points=self.route(1, self.grip_world(bag)))

    def standing_reset(self):
        human = self.w.actor(1)
        self.w.walk.reset(human.base_transformation)
        self.w.walk.calculate_stop_pose()
        human.set_joint_transform(list(self.w.walk.joint_pose), self.w.walk.obj_transform_offset, self.w.walk.obj_transform_base)
        human.update()

    def seated_pack(self, item, bag):
        from .native_family_pose import set_seated_pose
        w, np, human = self.w, self.w.np, self.w.actor(1)
        self.require(w.supported(item, 'work') and w.supported(bag, 'work'), 'Packing inputs need actual work-table support')
        original = (list(human.sim_obj.joint_positions), w.mn.Matrix4(human.offset_transform), w.mn.Matrix4(human.base_transformation))
        target, start = w.packing_target(bag), self.grip_world(item)
        yaw = math.atan2(-float(target[2] - w.seat_world[2]), float(target[0] - w.seat_world[0]))
        pose_a = set_seated_pose(w.env, 1, w.seat_world, target,
            hand_targets=[start, target + np.asarray([0., 0., .055])], facing_yaw=yaw, floor_y=w.floor_y,
            urdf_path=w.runtime['humanoid_urdf'])
        audit_a = pose_a.audit()
        pose_b = set_seated_pose(w.env, 1, w.seat_world, target,
            hand_targets=[target + np.asarray([0., 0., -.035]), target + np.asarray([0., 0., .055])],
            facing_yaw=yaw, floor_y=w.floor_y, urdf_path=w.runtime['humanoid_urdf'])
        audit_b = pose_b.audit()
        self.pose_records.append(dict(tick=w.tick, kind='seated_pack_endpoints', item=item, bag=bag, start=audit_a, end=audit_b))
        self.require(audit_a['packing_work_pose_fit'] and audit_b['packing_work_pose_fit'], 'Native seated packing endpoint fit failed')
        self.require(np.max(np.abs(np.asarray(pose_a.base) - np.asarray(pose_b.base))) < .005,
                     'Seated endpoints unexpectedly move the fixed root')
        pose_a.apply()
        self.flow.start_pack(item, dict(item_id=item, bag_id=bag, item_released_at_station=w.supported(item, 'work'),
            bag_released_at_station=w.supported(bag, 'work'), work_pose_valid=True, packing_started_observed=True))
        job = dict(kind='PackItem', key=item, bag=bag, phase='packing', held=False, elapsed=0.,
                   pose=pose_a, joints_a=np.asarray(pose_a.joints), joints_b=np.asarray(pose_b.joints), original=original,
                   target=target + np.asarray([0., 0., -.035]))
        self.grasp(1, item, job)
        self.jobs[1], self.work_target = job, target
        self.event('seated_pack_started', object_id=item, bag_id=bag, duration_seconds=self.flow.pack_seconds,
                   native_pose_fit=True, kinematic_pose_transition=True, physical_contact_validated=False)

    def interpolate_pack(self, job, alpha):
        np = self.w.np
        a, b = job['joints_a'].copy(), job['joints_b'].copy()
        self.require(len(a) == len(b) and len(a) % 4 == 0, 'Expected native spherical quaternion joint array')
        a, b = a.reshape(-1, 4), b.reshape(-1, 4)
        b[np.sum(a * b, axis=1) < 0] *= -1
        joints = (1 - alpha) * a + alpha * b
        norms = np.linalg.norm(joints, axis=1)
        self.require(bool(np.all(norms > 1e-8)), 'Invalid native quaternion interpolation')
        job['pose'].joints = (joints / norms[:, None]).reshape(-1).tolist()
        job['pose'].apply()
        self.update_held(1, job)

    def advance_pack(self, job):
        w, item, bag = self.w, job['key'], job['bag']
        job['elapsed'] += w.dt
        self.interpolate_pack(job, min(1., job['elapsed'] / self.flow.pack_seconds))
        self.flow.tick(w.dt)
        if job['elapsed'] + 1e-8 < self.flow.pack_seconds:
            return False
        hand_error = float(w.np.linalg.norm(w.np.asarray(w.actor(1).ee_transform(0).translation) - job['target']))
        self.require(hand_error <= .12, 'Packing final native hand error exceeds .12m')
        self.require(w.supported(bag, 'work'), 'Active bag lost actual table support')
        before = list(w.items[item].translation)
        released = self.desnap(1, item)
        job['held'] = False
        self.flow.commit_pack(item, bag, dict(item_id=item, bag_id=bag, packing_motion_verified=hand_error <= .12,
            human_release_verified=released, bag_released_at_station=w.supported(bag, 'work'), work_pose_valid=True))
        self.packed.add(item)
        self.member_ids[bag].append(item)
        # Explicit representation change AFTER work+release+semantic commit.
        w.items[item].collidable = False
        w.items[item].translation = w.mn.Vector3(0., -1000. - int(w.items[item].object_id), 0.)
        slot = w.input_slots.index(item)
        w.input_slots[slot] = None
        self.event('packing_committed_then_hidden', object_id=item, bag_id=bag, native_id=int(w.items[item].object_id),
                   released_position=before, hidden_position=list(w.items[item].translation), hand_error_m=hand_error,
                   semantic_membership=True, physical_bag_interior_simulated=False, freed_slot=slot)
        w.actor(1).set_joint_transform(*job['original'])
        w.actor(1).update()
        self.work_target = None
        return True

    def destination(self, job):
        w, kind, key = self.w, job['kind'], job['key']
        if kind == 'SelectBag':
            return w.np.asarray(w.work_transform(key).transform_point(w.mn.Vector3(self.local_grip(key))),dtype=float)
        if kind == 'FinishBag':
            return w.centers['completed'] + w.np.asarray([w.ready_offsets[key][0], 0., w.ready_offsets[key][1]])
        if kind == 'SupplyItem':
            return w.centers['work'] + w.np.asarray([w.input_offsets[job['slot']][0], 0., w.input_offsets[job['slot']][1]])
        if kind == 'ReturnItem':
            return w.np.asarray(w.source_placements[key].translation)
        x, z = w.entry_centers[key]
        return w.np.asarray([x, w.entry_floor_y[key], z])

    def place_entry(self, key):
        w, obj = self.w, self.w.items[key]
        lo, hi = w.rotated_bounds(obj)
        x, z = w.entry_centers[key]
        obj.translation = w.mn.Vector3(float(x - (lo[0] + hi[0]) * .5), float(w.entry_floor_y[key] - lo[1] + .002),
                                      float(z - (lo[2] + hi[2]) * .5))
        obj.collidable = True

    def floor_audit(self, key):
        w, obj = self.w, self.w.items[key]
        floor_y=w.entry_floor_y[key]
        lo, hi = w.rotated_bounds(obj)
        low, high = w.np.asarray(obj.translation) + lo, w.np.asarray(obj.translation) + hi
        center = (low + high) * .5
        ray = w.hs.geo.Ray(w.mn.Vector3(float(center[0]), float(floor_y + .03), float(center[2])), w.mn.Vector3(0., -1., 0.))
        hits = [h for h in w.sim.cast_ray(ray).hits if int(h.object_id) != int(obj.object_id)
                and abs(float(h.point[1]) - floor_y) <= .04]
        target=w.np.asarray(w.entry_centers[key])
        entry_error=float(w.np.linalg.norm(center[[0,2]]-target))
        valid = bool(abs(float(low[1]) - floor_y) <= .04 and hits and self.holder(key) is None and entry_error<=.04)
        return dict(object_id=key, native_id=int(obj.object_id), native_floor_ray_hit=bool(hits),
                    bottom_y=float(low[1]), floor_y=floor_y, floor_supported=valid,
                    position=list(obj.translation), min_world=low.tolist(), max_world=high.tolist(),
                    entrance_target_xz=target.tolist(), entrance_center_error_m=entry_error)

    def release_transport(self, uid, job):
        w, key, kind = self.w, job['key'], job['kind']
        before = w.np.asarray(w.items[key].translation, dtype=float).copy()
        released = self.desnap(uid, key)
        job['held'] = False
        if kind == 'SelectBag':
            w.items[key].transformation = w.work_transform(key)
            supported = w.supported(key, 'work')
            self.require(supported, 'Selected native bag lacks work-table support')
            self.flow.select_bag(key, dict(object_id=key, actor='human', zone='pack_station', released=released,
                                           supported=supported, work_pose_valid=True))
        elif kind == 'FinishBag':
            w.place_center(key, 'completed', w.ready_offsets[key], rotation=w.mn.Quaternion())
            supported = w.supported(key, 'completed')
            self.require(supported, 'Finished native bag lacks completed-table support')
            self.flow.finish_bag(key, dict(object_id=key, actor='human', zone='completed_area', released=released,
                supported=supported, committed_member_ids=list(self.member_ids[key]), contents_retained=self.contents_retained(key)))
            self.finished.add(key)
        else:
            zone = {'SupplyItem': 'pack_station', 'ReturnItem': 'source', 'DeliverBag': 'entrance'}[kind]
            if kind == 'SupplyItem':
                w.place_center(key, 'work', w.input_offsets[job['slot']], rotation=w.mn.Quaternion())
                supported = w.supported(key, 'work')
                self.supplied.add(key)
            elif kind == 'ReturnItem':
                w.items[key].transformation = w.source_placements[key]
                supported = w.supported(key, self.source_surface[key])
                w.input_slots[w.input_slots.index(key)] = None
                self.supplied.discard(key)
            else:
                self.place_entry(key)
                supported = self.floor_audit(key)['floor_supported']
            self.require(supported, 'Native released object lacks verified destination support: ' + key)
            evidence = dict(object_id=key, actor='robot', zone=zone, released=released, supported=supported)
            if kind == 'DeliverBag':
                evidence.update(committed_member_ids=list(self.member_ids[key]), contents_retained=self.contents_retained(key))
            self.flow.ack_release(key, 'robot', zone, evidence)
            if kind == 'DeliverBag':
                self.delivered.add(key)
        self.event('native_transport_release', kind=kind, object_id=key, native_id=int(w.items[key].object_id),
                   position=list(w.items[key].translation), same_id_released=released, native_support=supported,
                   rotation_xyzw=list(w.items[key].rotation.vector)+[float(w.items[key].rotation.scalar)],
                   motion_type=str(w.items[key].motion_type),
                   kinematic_endpoint_placement=True,
                   endpoint_translation_correction_m=float(w.np.linalg.norm(w.np.asarray(w.items[key].translation) - before)))
        if uid == 1:
            self.standing_reset()

    def advance_transport(self, uid, job):
        w, key, kind = self.w, job['key'], job['kind']
        arrived = self.move(uid, job['points'])
        self.update_held(uid, job)
        if not arrived:
            return False
        if job['phase'] == 'approach':
            if uid == 1:
                self.reach(self.grip_world(key))
                if kind == 'SelectBag':
                    self.flow.start_select(key, dict(bag_id=key, work_pose_valid=True, selection_started_observed=True))
                else:
                    self.flow.start_finish(key, dict(bag_id=key, work_pose_valid=True, finish_started_observed=True))
            self.grasp(uid, key, job)
            job.update(phase='carry', points=self.route(uid, self.destination(job)))
            return False
        if uid == 1 and job['phase'] == 'carry':
            if kind == 'SelectBag':
                transform = w.work_transform(key)
            else:
                obj = w.items[key]
                rotation = w.mn.Quaternion()
                lo, hi = w.rotated_bounds(obj, rotation)
                position = self.destination(job).copy()
                position[0] -= (lo[0] + hi[0]) * .5
                position[1] = w.tops['completed'] - lo[1] + .002
                position[2] -= (lo[2] + hi[2]) * .5
                transform = w.mn.Matrix4.from_(rotation.to_matrix(), w.mn.Vector3(position))
            target = w.np.asarray(transform.transform_point(w.mn.Vector3(self.local_grip(key))), dtype=float)
            self.reach(target)
            self.update_held(uid, job)
            job['phase'] = 'release_ready'
            # Retain one actual captured native tick of the destination reach.
            return False
        if kind == 'FinishBag' and self.flow._activity['elapsed'] + 1e-8 < self.flow.finish_seconds:
            return False
        self.release_transport(uid, job)
        return True

    def schedule(self):
        if 1 not in self.jobs:
            choice = self.flow.private_next_step()
            if choice.get('kind') in ('SelectBag', 'FinishBag'):
                self.standing_reset()
                self.start_human_transport(choice['kind'], choice['bag_id'])
            elif choice.get('kind') == 'PackItem':
                self.seated_pack(choice['item_id'], choice['bag_id'])
        if 0 in self.jobs:
            return
        ready = [bag for bag in self.members if bag in self.finished and bag not in self.delivered]
        if ready:
            self.start_transport('DeliverBag', ready[0])
            return
        human_job = self.jobs.get(1, {})
        bag = human_job.get('bag') or self.flow._active_bag
        if bag is None:
            return
        if None in self.w.input_slots:
            for item in self.members[bag]:
                if item not in self.packed and item not in self.supplied and item not in self.w.input_slots:
                    self.start_transport('SupplyItem', item, self.w.input_slots.index(None))
                    return
        # Recovery capability: physically return an irrelevant released item.
        if not self.flow.available_for_human() and all(x is not None for x in self.w.input_slots):
            for item in self.w.input_slots:
                if item not in self.members[bag] and self.holder(item) is None:
                    self.start_transport('ReturnItem', item)
                    return

    def capture(self, snapshot=None, final_hold=False, record=True):
        w = self.w
        capture = w.capture_now(self.work_target)
        progress = self.flow.current_progress()
        current = dict(tick=int(w.tick), native_time_seconds=float(w.sim.get_world_time()), frame_id=int(w.frames),
            ack_id=len(self.events), robot_action=self.action(0), human_action=self.action(1), final_hold=bool(final_hold),
            captions=['Actual native scripted kinematic reference; no VLM or learned policy.',
                      'Closed-bag contents are explicit semantic packing; contact forces/cloth are not simulated.'], current_objects=[])
        sample = 'initial' if w.tick == 0 else None
        human_job = self.jobs.get(1, {})
        if human_job.get('kind') == 'PackItem':
            sample = 'packing_' + human_job['bag']
        if snapshot == 'final':
            sample = 'final'
        if sample is not None and sample not in self.input_samples:
            from .family_visualization import export_model_input_sample
            export_model_input_sample(w.out / 'model_input_samples' / sample, capture, current,
                frame_provenance={'source_run_id':w.out.name,'source_frame_id':w.frames,
                                  'camera_metadata':capture['cameras'],'ack_record_path':'events.json'},
                font_path=w.font)
            self.input_samples.add(sample)
        demo = dict(bags=[dict(id=bag, label=bag, packed_count=progress['committed_counts'][bag],
                    required_count=3, ready=bag in self.finished, released_at_entrance=bag in self.delivered)
                    for bag in self.members], both_hands_free=all(not w.grasp(uid).is_grasped for uid in (0, 1)),
                    pending_transport=bool(self.jobs))
        image = w.compose(capture, current, demo, size=(1600, 1200), font_path=w.font)
        if record:
            self.writer.append_data(w.np.asarray(image))
            metadata = dict(current, cameras=capture['cameras'], view_names=list(capture['frames']), same_tick_native_time=True,
                            contains_demo_overlay=True, model_input=False)
            self.metadata.write(json.dumps(metadata, ensure_ascii=False) + '\n')
            self.metadata.flush()
            self.frame_records.append({key: current[key] for key in ('tick', 'native_time_seconds', 'frame_id', 'ack_id', 'final_hold')})
            w.frames += 1
        self.last_frame = image
        if snapshot:
            image.save(w.out / 'snapshots' / (snapshot + '.png'))
            for name, raw in capture['frames'].items():
                raw.save(w.out / 'snapshots' / (snapshot + '_raw_' + name + '.png'))
        return image

    def action(self, uid):
        job = self.jobs.get(uid)
        if not job:
            return 'WAIT | current idle state'
        return job['kind'] + ' ' + job['key'] + ' | ' + job['phase']

    def native_final(self):
        bags={bag:self.floor_audit(bag)for bag in self.members}
        overlaps=[]
        keys=list(bags)
        for i,a in enumerate(keys):
            for b in keys[i+1:]:
                extent=self.w.np.minimum(bags[a]['max_world'],bags[b]['max_world'])-self.w.np.maximum(bags[a]['min_world'],bags[b]['min_world'])
                if self.w.np.all(extent>.003):overlaps.append([a,b])
        return dict(bags=bags, bag_pair_overlaps=overlaps,
            exact_semantic_membership={bag: self.contents_retained(bag) for bag in self.members},
            native_hands_empty=all(not self.w.grasp(uid).is_grasped for uid in (0, 1)),
            live_native_object_ids={key: int(obj.object_id) for key, obj in self.w.items.items()},
            source_object_ids_preserved=all(int(obj.object_id) == self.initial_ids[key]
                                            for key, obj in self.w.items.items()))

    def run(self):
        self.capture('initial')
        while self.w.tick * self.w.dt < self.max_seconds and not self.flow.current_progress()['complete']:
            self.schedule()
            before_wait = self.flow.private_next_step() if 1 not in self.jobs else {}
            for uid, job in list(self.jobs.items()):
                if job['kind'] != 'PackItem' and self.advance_transport(uid, job):
                    del self.jobs[uid]
            self.w.sim.step_physics(self.w.dt)
            self.w.tick += 1
            for uid, job in list(self.jobs.items()):
                if job['kind'] == 'PackItem':
                    if self.advance_pack(job):
                        del self.jobs[uid]
                else:
                    self.update_held(uid, job)
                    if uid == 1 and job['kind'] == 'FinishBag' and job.get('held'):
                        self.flow.tick(self.w.dt)
            if 1 not in self.jobs and before_wait.get('kind') == 'Wait':
                choice = self.flow.private_next_step()
                if choice.get('kind') == 'Wait' and choice.get('reason') == before_wait.get('reason'):
                    self.flow.observe_wait(self.w.dt, choice['reason'], dict(wait_observed=True, native_ticks=1))
            self.capture()
            if self.w.tick % 10 == 0:
                self.w.write('progress.json', dict(tick=self.w.tick, native_time_seconds=float(self.w.sim.get_world_time()),
                    progress=self.flow.current_progress(), robot_action=self.action(0), human_action=self.action(1)))
        self.require(self.flow.current_progress()['complete'], 'Native reference exceeded maximum simulation seconds')
        final = self.native_final()
        self.terminal_native = final
        self.w.write('terminal_native_audit.json', final)
        self.require(final['native_hands_empty'] and final['source_object_ids_preserved']
                     and all(x['floor_supported'] for x in final['bags'].values())
                     and all(final['exact_semantic_membership'].values()) and not final['bag_pair_overlaps'], 'Final native audit failed')
        self.capture('final', record=False)
        # Presentation-only trailing holds; no simulator step or new action.
        for _ in range(20):
            self.capture(final_hold=True)
        return final

    def close(self):
        cleanup = dict(environment_close_responsibility='caller', environment_close_observed=False,
                       process_exit_verified=False, lingering_grasps=[])
        try:
            for uid in (0, 1):
                gm = self.w.grasp(uid)
                if gm.is_grasped:
                    cleanup['lingering_grasps'].append(dict(uid=uid, native_id=int(gm.snap_idx)))
                    gm.desnap(force=True)
            cleanup['native_hands_empty_after_cleanup'] = all(not self.w.grasp(uid).is_grasped for uid in (0, 1))
        finally:
            self.writer.close()
            self.metadata.close()
            self.w.write('events.json', self.events)
            self.w.write('private_actual_sequence.json', self.flow.private_audit_log())
            self.w.write('human_pose_audit.json', self.pose_records)
            self.w.write('native_walk_samples.json', self.walk_samples)
            self.w.write('cleanup.json', cleanup)


def run_reference(world, private_policy='private_priority_01', max_seconds=500.0):
    """Run one explicitly authorized native reference; caller closes the Env."""
    from .family_visualization import audit_frame_sequence
    driver = FamilyReference(world, private_policy, max_seconds)
    final = None
    try:
        final = driver.run()
        return final
    except BaseException as error:
        driver.error = repr(error)
        raise
    finally:
        try:
            continuity = audit_frame_sequence(driver.frame_records) if driver.frame_records else None
            world.write('result.json', dict(status='ERROR' if driver.error else 'COMPLETE', error=driver.error,
                success=bool(final is not None and driver.flow.current_progress()['complete']), mode='scripted_kinematic_native_reference',
                model_calls=0, optimizer_steps=0, reward_learning=False, cloth_or_physical_bag_interior_simulated=False,
                seated_packing=True, sit_stand_transition='authored_kinematic_posture_change_not_contact_validated',
                pack_seconds=driver.flow.pack_seconds, finish_seconds=driver.flow.finish_seconds,
                tick=world.tick, dt=world.dt, native_time_seconds=float(world.sim.get_world_time()),
                frames=world.frames, continuity=continuity, progress=driver.flow.current_progress(),
                final_native=final if final is not None else driver.terminal_native,
                input_slots=world.input_slots, private_policy_in_model_inputs=False,
                raw_model_inputs_generated=bool(driver.input_samples), input_sample_ids=sorted(driver.input_samples),
                reference_policy='scripted privileged reference; not a vision-only policy evaluation',
                return_item_capability='implemented; see actual events for whether exercised'))
        finally:
            driver.close()
