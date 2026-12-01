"""One-barbell experimental component; no workflow or frame authority.

All native imports are inside explicit runtime functions. The private manager
offset is a pinned installed-source shim, not a public keep_T/force-closure API.
"""
import copy
import hashlib
import inspect
import json
import marshal
import math
import numbers
import os
from pathlib import Path
import sys
import types

from .geometry_inspection import bounds, identity, multiply, transform
from .native_mesh_frames import rigid_inverse

GRASP_SHA = '8c42536450fef1aefc4e8f6b816eaa4e8ccfd923bc1df1d73bc08daf4dbfcb0b'
AGENTS_SHA = '0bb334978626c8d206149bbd54e02a68a920e2c61c15182eb5f45006439f2e00'
KRM_SHA = 'd5b7af86a6a025502450c6ce57f6a3487bdd3d5cc1541df2e42395883e12a163'
METHODS = ('snap_to_obj', 'update_object_to_grasp', 'desnap', 'update')
BUDGET = dict(dt=.1, total_steps=600, departure_steps=150, transfer_steps=400,
              settle_steps=20, reach_m=.08, acquisition_m=.02, acquisition_deg=5.,
              held_m=.03, held_deg=5., release_m=.08, release_deg=5., drift_m=.01,
              drift_deg=2., wall_seconds=600.)


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def proper(matrix):
    value = [[float(x) for x in row] for row in matrix]
    inverse = rigid_inverse(value)
    require(all(math.isfinite(v) for row in inverse for v in row), 'Nonfinite rigid inverse')
    return value


def matrix_error(a, b):
    return max(abs(a[r][c]-b[r][c]) for r in range(4) for c in range(4))


def pose_error(a, b):
    a, b = proper(a), proper(b)
    translation = math.sqrt(sum((a[i][3]-b[i][3])**2 for i in range(3)))
    trace = sum(a[r][c]*b[r][c] for r in range(3) for c in range(3))
    angle = math.degrees(math.acos(max(-1., min(1., (trace-1.)/2.))))
    return dict(translation_m=translation, rotation_deg=angle)


def pose_within(a, b, metres, degrees):
    error = pose_error(a, b)
    return error['translation_m'] <= metres and error['rotation_deg'] <= degrees


def stored_joint_values(values):
    """A JSON copy only; original native restoration values are retained."""
    return [float(value) for value in values]


def _failure_json(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        return number if math.isfinite(number) else repr(number)
    if isinstance(value, dict):
        return {str(key):_failure_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_failure_json(item) for item in value]
    if type(value).__module__.split('.')[0] == 'numpy' and hasattr(value, 'tolist'):
        return _failure_json(value.tolist())
    return dict(unserialized_type=type(value).__module__+'.'+type(value).__qualname__, representation=repr(value))


def fit_sample_preserving_failure(world, retarget, index):
    """Persist the failed pose before any caller finally restores it.

    No render, actor update, step or new fit occurs here. A recording failure
    never replaces the original fit exception; the caller still restores.
    """
    try:
        return retarget.fit(index)
    except BaseException as original_error:
        try:
            from .native_family_pose import _link_position
            human = world.actor(1)
            packet = dict(kind='FAILED_STATIC_FIT_BEFORE_RESTORE', source_index=index,
                exception=repr(original_error), retarget_history=_failure_json(retarget.history),
                current_native_pose={}, FRAME_BOUND=False, anchor_ready=False, native_ready=False)
            current = packet['current_native_pose']
            def capture(name, getter):
                try:
                    current[name] = _failure_json(getter())
                except BaseException as error:
                    current[name] = dict(capture_error=repr(error))
            capture('tick', lambda:int(world.tick))
            capture('native_time', lambda:float(world.sim.get_world_time()))
            capture('joint_positions', lambda:stored_joint_values(human.sim_obj.joint_positions))
            capture('native_root', lambda:world.matrix_rows(human.sim_obj.transformation))
            capture('base', lambda:world.matrix_rows(human.base_transformation))
            capture('offset', lambda:world.matrix_rows(human.offset_transform))
            capture('bar_BODY', lambda:world.matrix_rows(world.items['barbell'].transformation))
            for ee in (0, 1):
                capture('hand_EE'+str(ee), lambda ee=ee:[float(v) for v in human.ee_transform(ee).translation])
            for name in ('left_ankle', 'right_ankle', 'left_foot', 'right_foot',
                         'left_knee', 'right_knee', 'spine3', 'neck', 'head'):
                capture(name, lambda name=name:_link_position(human, retarget.names[name]))
            path = world.out/'component_static_fit_failure_before_restore.json'
            with path.open('x', encoding='utf-8') as stream:
                json.dump(packet, stream, indent=2, allow_nan=False)
                stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        except BaseException as record_error:
            world.component_static_failure_write_error = repr(record_error)
        raise


def compiled_class(raw, filename, name):
    module = compile(raw, filename, 'exec', dont_inherit=True, optimize=0)
    return next(value for value in module.co_consts if isinstance(value, types.CodeType) and value.co_name == name)


class InstalledManagers:
    """Actual class/method identities plus exact source; never a frame token."""
    def __init__(self, grasp_link, agents_link, krm_link):
        import habitat.tasks.rearrange.rearrange_grasp_manager as gm
        import habitat.tasks.rearrange.articulated_agent_manager as am
        import habitat.sims.habitat_simulator.kinematic_relationship_manager as km
        self.gm, self.am, self.km = gm, am, km
        self.classes = (gm.RearrangeGraspManager, am.ArticulatedAgentManager, am.ArticulatedAgentData,
                        km.KinematicRelationshipManager, km.RelationshipGraph)
        self.methods = []
        self.report = dict(scope='Installed source/class/method binding only; no Env or operation proof', modules=[])
        for module, link, digest, selections in (
            (gm, grasp_link, GRASP_SHA, {'RearrangeGraspManager': METHODS}),
            (am, agents_link, AGENTS_SHA, {'ArticulatedAgentManager': ('__getitem__', '__len__')}),
            (km, krm_link, KRM_SHA, {'KinematicRelationshipManager': ('get_root_parents_snapshot',),
                                   'RelationshipGraph': ('get_root_parents', 'remove_obj_relations', 'remove_relation')}),
        ):
            path = Path(module.__file__).resolve()
            require(path == Path(link['path']).resolve() and sha(path) == digest == link['sha256'], 'Installed manager source differs')
            row = dict(module=module.__name__, path=str(path), sha256=digest, methods=[])
            for name, methods in selections.items():
                cls = getattr(module, name)
                for method in methods:
                    function = inspect.getattr_static(cls, method)
                    require(type(function) is types.FunctionType and function.__globals__ is module.__dict__, 'Nonoriginal manager method')
                    # File aliases may differ in co_filename; compare against a
                    # compile of the same pinned file at its loaded filename.
                    require(Path(function.__code__.co_filename).resolve() == path, 'Manager code filename differs')
                    codes = compiled_class(path.read_bytes(), function.__code__.co_filename, name)
                    target = next(x for x in codes.co_consts if isinstance(x, types.CodeType) and x.co_name == method)
                    require(marshal.dumps(function.__code__) == marshal.dumps(target), 'Loaded manager code differs from pinned source')
                    self.methods.append((cls, method, function, function.__code__))
                    row['methods'].append(dict(class_name=name, method=method,
                        compiled_code_sha256=hashlib.sha256(marshal.dumps(function.__code__)).hexdigest()))
            self.report['modules'].append(row)
        self.check()

    def check(self):
        require(all(sys.modules.get(module.__name__) is module for module in (self.gm, self.am, self.km)), 'Manager module replaced')
        require((self.gm.RearrangeGraspManager, self.am.ArticulatedAgentManager, self.am.ArticulatedAgentData,
                 self.km.KinematicRelationshipManager, self.km.RelationshipGraph) == self.classes, 'Manager class replaced')
        for cls, name, function, code in self.methods:
            require(inspect.getattr_static(cls, name) is function and function.__code__ is code, 'Manager method replaced')

    def slots(self, sim):
        self.check()
        container = sim.agents_mgr
        require(type(container) is self.classes[1] and container._sim is sim, 'Actual manager container differs')
        require(type(container._all_agent_data) is list and len(container) == len(container._all_agent_data) == 2, 'Two complete actor rows required')
        result = []
        for uid, data in enumerate(container._all_agent_data):
            require(type(data) is self.classes[2] and container[uid] is data, 'Actual agent data differs')
            managers = data.grasp_mgrs  # Exact installed dataclass list, not first-manager convenience.
            count = data.cfg.grasp_managers
            require(type(managers) is list and type(count) is int and count > 0 and len(managers) == count, 'All configured EE manager slots required')
            for slot, manager in enumerate(managers):
                require(type(manager) is self.classes[0] and manager._sim is sim and
                        manager._managed_articulated_agent is data.articulated_agent and type(manager.ee_index) is int and manager.ee_index == slot,
                        'Grasp manager owner/EE binding differs')
                result.append((uid, slot, manager))
        require(len({id(m) for _, _, m in result}) == len(result), 'Aliased manager slots')
        return result

    def krm_state(self, sim, native_id):
        """Only the new bar's immediate registered relationships; no graph edits."""
        self.check()
        manager = sim.kinematic_relationship_manager
        require(type(manager) is self.classes[3] and manager.sim is sim, 'Actual KRM binding differs')
        graph = manager.relationship_graph
        require(type(graph) is self.classes[4] and type(graph.obj_to_children) is dict and
                type(graph.obj_to_parents) is dict and type(graph.relation_types) is dict, 'Actual relationship maps unavailable')
        children = graph.obj_to_children.get(native_id, [])
        require(type(children) is list and all(type(value) is int for value in children), 'Malformed bar children')
        parent = graph.obj_to_parents.get(native_id)
        require(parent is None or type(parent) is int, 'Malformed bar parent')
        incoming = [int(key) for key, values in graph.obj_to_children.items() if native_id in values]
        require(incoming == ([] if parent is None else [parent]), 'Bar parent/children maps disagree')
        relations = [dict(parent=key[0], child=key[1], type=value) for key, value in graph.relation_types.items()
                     if native_id in key]
        snapshot = manager.prev_root_obj_state
        require(snapshot is None or isinstance(snapshot, dict), 'Malformed KRM cached root state')
        return dict(parent=parent, children=list(children), relevant_relation_types=relations,
                    cached_root_ids=None if snapshot is None else sorted(int(key) for key in snapshot))


class KinematicAttachment:
    """Task-owned measured BODY offset; source-only CPU doubles are nonnative."""
    def __init__(self, world, contract, obj, anchor_body):
        self.w, self.contract, self.obj = world, contract, obj
        self.anchor_body = list(anchor_body)
        require(len(self.anchor_body) == 3 and all(math.isfinite(v) for v in self.anchor_body), 'Finite experimental body anchor required')
        self.manager = next(m for uid, slot, m in contract.slots(world.sim) if (uid, slot) == (0, 0))
        self.object_id = int(obj.object_id)
        self.K, self.attempted = None, False
        self.rows = []

    def body(self):
        return proper(self.w.matrix_rows(self.obj.transformation))

    def ee(self):
        return proper(self.w.matrix_rows(self.w.actor(0).ee_transform(0)))

    def owners(self, held=False):
        self.contract.check()
        rows = []
        for uid, slot, manager in self.contract.slots(self.w.sim):
            row = dict(uid=uid, slot=slot, snapped_object_id=manager.snap_idx,
                       marker=manager.snapped_marker_id, grasped=bool(manager.is_grasped))
            rows.append(row)
            if manager is self.manager and held:
                require(row['grasped'] and row['snapped_object_id'] == self.object_id and row['marker'] is None, 'Lost exact intended ownership')
            else:
                require(not row['grasped'] and row['snapped_object_id'] is None and row['marker'] is None, 'Unexpected foreign manager ownership')
        return rows

    def snapshot(self, label):
        row = dict(label=label, tick=self.w.tick, native_time=float(self.w.sim.get_world_time()),
                   body=self.body(), ee=self.ee(), slots=[dict(uid=u, slot=i, snapped_object_id=m.snap_idx,
                   marker=m.snapped_marker_id, grasped=bool(m.is_grasped)) for u, i, m in self.contract.slots(self.w.sim)])
        row['krm'] = self.contract.krm_state(self.w.sim, self.object_id)
        self.rows.append(row)
        self.w.write('attachment_raw.json', self.rows)
        return row

    def grip_error(self, K):
        return math.sqrt(sum(v*v for v in transform(self.anchor_body, K)))

    def cleanup(self):
        """No step/render/update before removing an unset/stale owned offset."""
        manager = self.manager
        if manager.snap_idx == self.object_id and manager.snapped_marker_id is None:
            manager.desnap(force=True)
        require(manager.snap_idx is None and manager.snapped_marker_id is None and not manager.is_grasped
                and not manager._snap_constraints, 'Cannot clear offset for unowned/foreign manager state')
        manager._keep_T = None
        self.K = None

    def acquire(self):
        require(not self.attempted, 'One acquisition attempt only')
        self.attempted = True
        self.owners(False)
        manager = self.manager
        require(manager._kinematic_mode is True and self.w.sim.habitat_config.kinematic_mode is True and
                manager._automatically_update_snapped_object is True and not manager._snap_constraints and
                manager._keep_T is None and manager._leave_info is None, 'Clean installed kinematic manager required')
        before = self.snapshot('before_snap')
        require(not before['krm']['children'], 'Bar has registered dependent children; no implicit child transport')
        if before['krm']['parent'] is not None:
            require(before['krm']['parent'] in self.w.layout['support_ids']['lift_zone'], 'Bar parent is not its declared source support')
        require(self.grip_error(multiply(rigid_inverse(before['ee']), before['body'])) <= BUDGET['reach_m'], 'Actual EE is not near the experimental body grip')
        try:
            manager.snap_to_obj(self.object_id, force=False)
            after = self.snapshot('after_snap_before_offset')
            self.owners(True)
            require(after['krm']['parent'] is None and not after['krm']['children'], 'Native snap did not isolate intended bar relationships')
            require(after['native_time'] == before['native_time'], 'Snap critical section advanced time')
            require(pose_within(before['body'], after['body'], BUDGET['acquisition_m'], BUDGET['acquisition_deg']) and
                    pose_within(before['ee'], after['ee'], BUDGET['acquisition_m'], BUDGET['acquisition_deg']), 'Raw acquisition jump exceeded budget')
            K = proper(multiply(rigid_inverse(after['ee']), after['body']))
            require(matrix_error(multiply(after['ee'], K), after['body']) <= 1e-5 and self.grip_error(K) <= BUDGET['reach_m'], 'Measured BODY K/grip residual invalid')
            manager._keep_T = self.w.native_matrix(K)
            self.K = proper(self.w.matrix_rows(manager._keep_T))
            manager.update_object_to_grasp()
            updated = self.snapshot('after_offset_update')
            self.owners(True)
            require(updated['native_time'] == before['native_time'], 'Offset update advanced time')
            require(pose_within(after['body'], updated['body'], BUDGET['acquisition_m'], BUDGET['acquisition_deg']), 'Initial native update jumped')
            self.check_held()
            return copy.deepcopy(self.K)
        except BaseException:
            # Direct state reads only. Never render/step/update an acquired
            # object with None offset before intended-ID cleanup.
            try:
                self.snapshot('acquisition_failure_raw')
            finally:
                self.cleanup()
            raise

    def check_held(self):
        self.owners(True)
        graph = self.contract.krm_state(self.w.sim, self.object_id)
        require(graph['parent'] is None and not graph['children'], 'Held bar gained a registered relation')
        require(self.K is not None and self.w.matrix_rows(self.manager._keep_T) == self.K, 'Held offset changed')
        actual_K = proper(multiply(rigid_inverse(self.ee()), self.body()))
        require(pose_within(self.K, actual_K, BUDGET['held_m'], BUDGET['held_deg']) and
                self.grip_error(actual_K) <= BUDGET['reach_m'], 'Actual held-relative/grip residual failed')

    def update(self):
        self.owners(True)
        require(self.K is not None and self.w.matrix_rows(self.manager._keep_T) == self.K, 'Cannot update a missing/retuned offset')
        self.manager.update_object_to_grasp()
        self.check_held()

    def release(self):
        self.check_held()
        before = self.snapshot('before_release')
        self.manager.desnap(force=True)
        after = self.snapshot('after_release_before_offset_clear')
        self.owners(False)
        self.cleanup()
        require(pose_within(before['body'], after['body'], BUDGET['acquisition_m'], BUDGET['acquisition_deg']), 'Release changed object pose')
        self.snapshot('after_release_offset_cleared')
        return after['body']


def create_world(repo, runtime, layout, output, seed, descriptor_binding, manager_contract):
    """Old layout constructor with only task-owned observation/box overrides."""
    from .exercise_native_world import ExerciseWorld
    from .native_mesh_frames import collect_native_mesh_observation
    from .native_visual_candidate_v1 import evaluate_provisional_visual_candidate

    class ComponentWorld(ExerciseWorld):
        def calibrate_mesh_frame(self, key):
            observation = collect_native_mesh_observation(self.items[key], descriptor_binding=descriptor_binding)
            if not hasattr(self, 'component_raw_observations'):
                self.component_raw_observations = {}
            self.component_raw_observations[key] = observation
            self.write('component_raw_template_observations.json', self.component_raw_observations)
            candidate = evaluate_provisional_visual_candidate(observation,
                (self.repo/self.rows[key]['mesh']).read_bytes(), template_attributes=self.template_metadata[key])
            candidate['initial_authoring_motion_type'] = str(self.items[key].motion_type)
            self.frame_diagnostics[key] = candidate
            self.write('component_template_candidates.json', self.frame_diagnostics)
            if key == 'barbell':
                require(candidate['status'] == 'PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE', 'No unique provisional bar authoring candidate')
                self.initial_bar_candidate = candidate
            # Do not fabricate old frame_verified/body_from_mesh capability.
            return dict(FRAME_BOUND=False, anchor_ready=False, native_ready=False,
                        scope='Initial authoring candidate only; other templates are not operationally attempted')

        def world_bounds(self, key):
            node = self.items[key].root_scene_node
            value = node.absolute_transformation
            world = self.matrix_rows(value() if callable(value) else value)
            bb = node.cumulative_bb
            box = bounds(transform([x, y, z], world) for x in (bb.min.x, bb.max.x)
                         for y in (bb.min.y, bb.max.y) for z in (bb.min.z, bb.max.z))
            return self.np.asarray(box['bounds_min']), self.np.asarray(box['bounds_max'])

        def hands_empty(self):
            return all(not m.is_grasped and m.snap_idx is None and m.snapped_marker_id is None
                       for _, _, m in manager_contract.slots(self.sim))

        def outside_lift(self):
            # Observe the native humanoid body root, not only a cached base getter.
            point = self.actor(1).sim_obj.transformation.translation
            region = self.layout['lift_region_xz']
            return not (region['min'][0]-.35 <= point[0] <= region['max'][0]+.35 and
                        region['min'][1]-.35 <= point[2] <= region['max'][1]+.35)

    # Return allocated instance before init so a caller's finally can close a
    # partially initialized owned Env even when an asset/read gate fails.
    world = ComponentWorld.__new__(ComponentWorld)
    return world, lambda: ComponentWorld.__init__(world, repo, runtime, layout, output, seed)


class ComponentRecorder:
    def __init__(self, world):
        import imageio.v2 as imageio
        self.w, self.previous, self.count = world, None, 0
        self.writer = imageio.get_writer(str(world.out/'component_uncut.mp4'), fps=10,
                                        codec='libx264', quality=7, macro_block_size=1)
        self.stream = (world.out/'component_frames.jsonl').open('x', encoding='utf-8')
        (world.out/'component_raw_views').mkdir()

    def capture(self, stage):
        from .family_visualization import compose_frame
        w = self.w
        require(w.tick == (0 if self.previous is None else self.previous+1), 'Every native tick must be recorded')
        before = float(w.sim.get_world_time())
        views = w.capture_now(w.items['barbell'].translation)
        require(float(w.sim.get_world_time()) == before, 'Capture advanced native time')
        files = {}
        for key in ('bird', 'human', 'robot'):
            path = w.out/'component_raw_views'/('%06d_%s.png' % (w.tick, key))
            views['frames'][key].save(path)
            files[key] = dict(path=path.relative_to(w.out).as_posix(), sha256=sha(path))
        current = dict(tick=w.tick, native_time_seconds=before, robot_action=stage,
                       human_action='walking' if stage == 'human_departure' else 'stationary',
                       captions=[], final_hold=False,
                       current_objects=[dict(id=k, **w.object_packet(k)) for k in w.items])
        frame = compose_frame(views, current, demo_progress={}, font_path=w.font,
                              title='EXERCISE | OPERATIONAL PREREQUISITE, NOT FULL WORK')
        self.writer.append_data(w.np.asarray(frame))
        self.stream.write(json.dumps(dict(tick=w.tick, native_time=before, stage=stage,
            raw_views=files, cameras=views['cameras'], viewer_is_model_input=False,
            model_calls=0), allow_nan=False)+'\n')
        self.stream.flush()
        self.previous, self.count = w.tick, self.count+1

    def close(self):
        try:
            self.writer.close()
        finally:
            self.stream.close()


class ComponentTrial:
    def __init__(self, world, contract):
        from .exercise_native_reference import ExerciseReference
        from .exercise_motion import Timeline
        self.w, self.contract, self.base_methods = world, contract, ExerciseReference
        self.timeline = Timeline.load(world.repo/'assets/payloads/home_exercise_v1/motions/barbell_deadlift_positions.npz')
        self.M = proper(world.initial_bar_candidate['provisional_body_from_source_rows'])
        self.anchor_body = transform(world.layout['grip_anchors_mesh']['barbell'], self.M)
        self.attachment = KinematicAttachment(world, contract, world.items['barbell'], self.anchor_body)
        self.recorder = None
        self.stages = {key:'NOT_ATTEMPTED' for key in ('six_static', 'departure', 'acquire', 'carry', 'release')}
        self.route_rows, self.fk_rows, self.sweep_rows = [], [], []
        self._fitting, self.departed = False, False
        self.other_baseline = self.other_props()
        self.root_to_body = self.root_body()
        self.wall_start = __import__('time').monotonic()
        self.tick_stream = (world.out/'component_native_ticks.jsonl').open('x', encoding='utf-8')
        world.write('component_other_props_baseline.json', self.other_baseline)

    def require(self, condition, message):
        require(condition, message)

    def event(self, kind, **fields):
        row = dict(event=kind, tick=self.w.tick, native_time=float(self.w.sim.get_world_time()), **fields)
        self.w.events.append(row)
        self.w.write('component_events.json', self.w.events)
        return row

    def other_props(self):
        result = {}
        for key, obj in self.w.items.items():
            if key == 'barbell':
                continue
            current = self.w.rom.get_object_by_id(int(obj.object_id))
            require(current is not None, 'Original unrelated prop disappeared')
            result[key] = dict(native_id=int(obj.object_id), body=proper(self.w.matrix_rows(current.transformation)))
        return result

    def unchanged_others(self):
        current = self.other_props()
        require(set(current) == set(self.other_baseline), 'Other prop set changed')
        for key, row in current.items():
            expected = self.other_baseline[key]
            require(row['native_id'] == expected['native_id'] and matrix_error(row['body'], expected['body']) <= 1e-5,
                    'KRM/operation moved an unrelated original prop')

    def root_body(self):
        node = self.w.items['barbell'].root_scene_node
        value = node.absolute_transformation
        root_world = proper(self.w.matrix_rows(value() if callable(value) else value))
        return proper(multiply(rigid_inverse(self.attachment.body()), root_world))

    def set_robot_arm(self, values):
        before = self.attachment.body()
        self.base_methods.set_robot_arm(self, values)
        if self._fitting:
            after = self.attachment.body()
            self.fk_rows.append(dict(joints=[float(v) for v in values], ee=self.attachment.ee(),
                                     bar_before=before, bar_after=after, tick=self.w.tick))
            self.w.write('component_FK_probes.json', self.fk_rows)
            if matrix_error(before, after) > 1e-5:
                # Cleanup before a solver finally can issue another actor
                # command; never restore an object pose to hide this motion.
                self.attachment.cleanup()
                raise RuntimeError('Native FK probe unexpectedly moved the held bar')
            self.unchanged_others()

    def arm_fit(self, target):
        self._fitting = True
        try:
            return self.base_methods.robot_arm_target(self, self.w.np.asarray(target))
        finally:
            self._fitting = False

    def route(self, uid, target):
        w, np = self.w, self.w.np
        start = np.asarray(w.actor(uid).base_pos, dtype=float)
        snapped = np.asarray(w.sim.pathfinder.snap_point(w.mn.Vector3(target)), dtype=float)
        require(np.isfinite(snapped).all() and np.linalg.norm(snapped-np.asarray(target)) <= .08,
                'One declared route goal is not on navmesh; no alternatives')
        path = w.hs.ShortestPath()
        path.requested_start, path.requested_end = w.mn.Vector3(start), w.mn.Vector3(snapped)
        require(w.sim.pathfinder.find_path(path), 'No path to declared goal')
        points = [np.asarray(point, dtype=float) for point in path.points]
        self.route_rows.append(dict(uid=uid, start=start.tolist(), target=list(target),
            points=[p.tolist() for p in points], distance=float(path.geodesic_distance)))
        w.write('component_routes.json', self.route_rows)
        return points[1:] or [snapped]

    def step(self, stage):
        import time
        require(self.w.tick < BUDGET['total_steps'] and time.monotonic()-self.wall_start <= BUDGET['wall_seconds'], 'Component total budget reached')
        before = self.attachment.body()
        self.w.step()
        packet = dict(stage=stage, tick=self.w.tick, native_time=float(self.w.sim.get_world_time()))
        try:
            packet.update(bar_body=self.attachment.body(), robot_EE=self.attachment.ee(),
                retained_BODY_K=self.attachment.K, slots=[dict(uid=u, slot=i, native_id=m.snap_idx,
                marker=m.snapped_marker_id, grasped=bool(m.is_grasped)) for u, i, m in self.contract.slots(self.w.sim)],
                bar_relationships=self.contract.krm_state(self.w.sim, self.attachment.object_id),
                other_props=self.other_props(), actors={str(uid):dict(
                    native_root=self.w.matrix_rows(self.w.actor(uid).sim_obj.transformation),
                    actual_joints=[float(v) for v in self.w.actor(uid).sim_obj.joint_positions],
                    base_getter=list(self.w.actor(uid).base_pos)) for uid in (0, 1)})
        except BaseException as error:
            packet['direct_observation_error'] = repr(error)
            raise
        finally:
            self.tick_stream.write(json.dumps(packet, allow_nan=False)+'\n'); self.tick_stream.flush()
        if self.attachment.K is not None:
            self.attachment.check_held()
            self.sweep(before, self.attachment.body())
        else:
            self.attachment.owners(False)
        self.unchanged_others()
        self.recorder.capture(stage)

    def walk(self, uid, target, stage, maximum):
        require(maximum > 0, 'No native walking budget remains')
        points = self.route(uid, target)
        for unused in range(maximum):
            before = self.attachment.body()
            done = self.base_methods.move(self, uid, points)
            if uid == 1 and done:
                self.w.stand()
            if self.attachment.K is not None:
                self.attachment.update()
                self.sweep(before, self.attachment.body())
            self.step(stage)
            if done:
                return
        raise RuntimeError('Declared walking budget reached without retry')

    def six_static(self):
        from .exercise_motion import NativeDeadliftRetarget, PREREQUISITE_FRAMES
        w, human, obj = self.w, self.w.actor(1), self.w.items['barbell']
        require(w.hands_empty(), 'Static calibration starts empty')
        original = (list(human.sim_obj.joint_positions), w.mn.Matrix4(human.offset_transform), w.mn.Matrix4(human.base_transformation))
        body = w.mn.Matrix4(obj.transformation)
        saved = dict(joints=stored_joint_values(original[0]), offset=w.matrix_rows(original[1]), base=w.matrix_rows(original[2]),
                     native_root=w.matrix_rows(human.sim_obj.transformation), bar=self.attachment.body())
        clock = float(w.sim.get_world_time())
        retarget, rows = None, []
        self.stages['six_static'] = 'FAILED_OR_PARTIAL'
        try:
            row = w.layout['human_lift']
            human.base_rot, human.base_pos = float(row['yaw']), w.mn.Vector3(row['position'])
            human.update(); w.stand()
            expected = multiply(multiply(w.layout['scene_transform_rows'], self.timeline.bar[0].tolist()), rigid_inverse(self.M))
            require(matrix_error(expected, saved['bar']) <= .01, 'Single initial authored bar pose disagrees with source frame0 candidate')
            require(w.supported('barbell', 'lift_zone')['verified'], 'Initial bar is unsupported')
            support = {key:w.supported(key, zone) for key, zone in (
                ('barbell', 'lift_zone'), ('yoga_block', 'equipment_storage'),
                ('yoga_mat', 'next_station'), ('hand_towel', 'linen_home'))}
            w.write('component_initial_supports.json', support)
            require(all(row['verified'] for row in support.values()), 'One of four retained initial props is unsupported')
            retarget = NativeDeadliftRetarget(human, self.timeline, w.layout['scene_transform_rows'], w.floor_y, w.runtime['humanoid_urdf'])
            for index in PREREQUISITE_FRAMES:
                # Authored static placement only, never operational carry.
                pose = multiply(multiply(w.layout['scene_transform_rows'], self.timeline.bar[index].tolist()), rigid_inverse(self.M))
                obj.transformation = w.native_matrix(pose)
                audit = fit_sample_preserving_failure(w, retarget, index)
                audit.update(candidate_only=True, semantic_grip_validated=False, FRAME_BOUND=False)
                rows.append(audit)
                w.write('component_static_six.json', rows)
                views = w.capture_now(obj.translation)
                folder = w.out/'static_pose_views'; folder.mkdir(exist_ok=True)
                for name, image in views['frames'].items():
                    image.save(folder/('%03d_%s.png' % (index, name)))
                require(float(w.sim.get_world_time()) == clock, 'Static fit advanced time')
        finally:
            restore_error = None
            try:
                try:
                    if retarget is not None:
                        retarget.restore()
                except BaseException as error:
                    restore_error = error
                try:
                    human.set_joint_transform(*original); human.update()
                except BaseException as error:
                    restore_error = restore_error or error
                finally:
                    obj.transformation = body  # Declared calibration restore, before acquisition.
                after = dict(joints=stored_joint_values(human.sim_obj.joint_positions), offset=w.matrix_rows(human.offset_transform),
                    base=w.matrix_rows(human.base_transformation), native_root=w.matrix_rows(human.sim_obj.transformation), bar=self.attachment.body())
                restore = dict(before=saved, after=after, native_time_before=clock, native_time_after=float(w.sim.get_world_time()))
                w.write('component_calibration_restore.json', restore)
                require(len(after['joints']) == len(saved['joints']) and max(abs(a-b) for a, b in zip(after['joints'], saved['joints'])) <= 1e-5 and
                        all(matrix_error(saved[key], after[key]) <= 1e-5 for key in ('offset', 'base', 'native_root', 'bar')) and
                        restore['native_time_after'] == clock, 'Numeric calibration restore failed')
                self.unchanged_others()
                if restore_error is not None:
                    raise restore_error
            finally:
                require(float(w.sim.get_world_time()) == clock, 'Calibration/restore advanced time')
        require(w.supported('barbell', 'lift_zone')['verified'], 'Restored initial bar support failed')
        self.stages['six_static'] = 'OBSERVED'

    def sweep(self, before, after):
        """Existing8interval/8corner+17shaft sampled kinematic ray contract."""
        from .exercise_motion import quaternion_slerp_xyzw
        w, np = self.w, self.w.np
        require(matrix_error(self.root_body(), self.root_to_body) <= 1e-5, 'Bar root/body relationship changed')
        bb = w.items['barbell'].root_scene_node.cumulative_bb
        points = [transform([x, y, z], self.root_to_body) for x in (bb.min.x, bb.max.x)
                  for y in (bb.min.y, bb.max.y) for z in (bb.min.z, bb.max.z)]
        points += [transform([0., .225, float(z)], self.M) for z in np.linspace(-1.1, 1.1, 17)]
        actor = w.actor(0).sim_obj
        ignored = {int(w.items['barbell'].object_id), int(actor.object_id)} | {int(i) for i in getattr(actor, 'link_object_ids', {})}
        qa = w.mn.Quaternion.from_matrix(w.native_matrix(before).rotation())
        qb = w.mn.Quaternion.from_matrix(w.native_matrix(after).rotation())
        matrices, rays = [], 0
        for alpha in np.linspace(0., 1., 9):
            q = quaternion_slerp_xyzw(list(qa.vector)+[qa.scalar], list(qb.vector)+[qb.scalar], float(alpha))
            rotation = w.mn.Quaternion(w.mn.Vector3(q[:3]), float(q[3])).to_matrix()
            start, end = w.native_matrix(before).translation, w.native_matrix(after).translation
            matrices.append(w.mn.Matrix4.from_(rotation, start*(1-float(alpha))+end*float(alpha)))
        for a, b in zip(matrices, matrices[1:]):
            for point in points:
                p, q = np.asarray(a.transform_point(w.mn.Vector3(point))), np.asarray(b.transform_point(w.mn.Vector3(point)))
                delta = q-p; length = float(np.linalg.norm(delta))
                if length < 1e-8:
                    continue
                hits = w.sim.cast_ray(w.hs.geo.Ray(w.mn.Vector3(p), w.mn.Vector3(delta/length))).hits
                rays += 1
                require(not any(float(hit.ray_distance) <= length+.002 and int(hit.object_id) not in ignored for hit in hits), 'Full-size bar sampled sweep blocked')
        self.sweep_rows.append(dict(tick=w.tick, rays=rays, subdivisions=8, points=len(points),
                                   retained_shaft_m=2.2, continuous_collision_proof=False))
        w.write('component_sampled_sweep.json', self.sweep_rows)

    def run(self):
        w = self.w
        self.six_static()
        self.recorder = ComponentRecorder(w)
        self.recorder.capture('restored_before_operation')
        require(not w.outside_lift(), 'Single component layout must start human in the declared lift region')
        self.walk(1, w.layout['human_next']['position'], 'human_departure', BUDGET['departure_steps'])
        require(w.outside_lift() and w.hands_empty(), 'Human has not actually departed empty-handed')
        self.departed, self.stages['departure'] = True, 'OBSERVED'
        transfer_start = w.tick
        self.walk(0, w.layout['robot_approaches']['lift_zone'], 'robot_approach', BUDGET['transfer_steps'])
        target = transform(self.anchor_body, self.attachment.body())
        fit = self.arm_fit(target)
        self.interpolate(fit, 'reach_grasp', transfer_start)
        require(w.tick-transfer_start < BUDGET['transfer_steps'], 'Transfer budget reached before acquisition')
        self.attachment.acquire(); self.stages['acquire'] = 'OBSERVED'
        self.unchanged_others()
        self.step('acquired_same_ID')
        self.walk(0, w.layout['robot_approaches']['equipment_storage'], 'robot_carry', BUDGET['transfer_steps']-(w.tick-transfer_start))
        goal = w.layout['destinations']['equipment_storage']['barbell']
        q = w.mn.Quaternion(w.mn.Vector3(goal['rotation_xyzw'][:3]), goal['rotation_xyzw'][3])
        goal_body = proper(w.matrix_rows(w.mn.Matrix4.from_(q.to_matrix(), w.mn.Vector3(goal['position']))))
        w.write('component_goal_BODY_and_measured_K.json', dict(goal_BODY=goal_body, measured_K=self.attachment.K,
            goal_EE=proper(multiply(goal_body, rigid_inverse(self.attachment.K))), FRAME_BOUND=False,
            semantic_grip_validated=False))
        # Reuse bounded base-yaw control only. No general orientation planner or
        # object rotation setter is introduced; unreachable roll/pitch refuses.
        while True:
            delta = q*w.items['barbell'].rotation.inverted()
            require(abs(float(delta.vector.x)) < .01 and abs(float(delta.vector.z)) < .01, 'Target needs unsupported non-yaw wrist orientation')
            angle = (2*math.atan2(float(delta.vector.y), float(delta.scalar))+math.pi)%(2*math.pi)-math.pi
            if abs(angle) <= .015:
                break
            require(w.tick-transfer_start < BUDGET['transfer_steps'], 'Transfer budget reached')
            before = self.attachment.body()
            w.actor(0).base_rot = float(w.actor(0).base_rot)+max(-.15, min(.15, angle)); w.actor(0).update()
            self.attachment.update(); self.sweep(before, self.attachment.body()); self.step('align_release_yaw')
        goal_ee = proper(multiply(goal_body, rigid_inverse(self.attachment.K)))
        fit = self.arm_fit([goal_ee[i][3] for i in range(3)])
        self.interpolate(fit, 'reach_release', transfer_start)
        require(pose_within(self.attachment.body(), goal_body, BUDGET['release_m'], BUDGET['release_deg']), 'Full target BODY pose residual failed')
        self.stages['carry'] = 'OBSERVED'
        released = self.attachment.release()
        self.unchanged_others()
        require(w.supported('barbell', 'equipment_storage')['verified'], 'Released bar lacks current intended support')
        for unused in range(BUDGET['settle_steps']):
            self.step('released_observation')
            require(pose_within(released, self.attachment.body(), BUDGET['drift_m'], BUDGET['drift_deg']) and
                    pose_within(self.attachment.body(), goal_body, BUDGET['release_m'], BUDGET['release_deg']) and
                    w.supported('barbell', 'equipment_storage')['verified'], 'Released support/pose/drift failed; no correction')
        self.stages['release'] = 'OBSERVED'
        return dict(status='EXPERIMENTAL_BAR_OPERATION_OBSERVED', stages=self.stages,
            native_steps=w.tick, world_time=float(w.sim.get_world_time()), all_slots_empty=w.hands_empty(),
            workflow_commits=0, full_reference=False, native_ready=False, FRAME_BOUND=False,
            anchor_ready=False, force_closure_or_contact_validated=False, other_operational_templates='NOT_ATTEMPTED')

    def interpolate(self, fit, stage, transfer_start=None):
        for index in range(1, 9):
            if transfer_start is not None:
                require(self.w.tick-transfer_start < BUDGET['transfer_steps'], 'Transfer budget reached')
            before = self.attachment.body()
            fraction = index/8.
            self.set_robot_arm((1-fraction)*fit['start']+fraction*fit['end'])
            if self.attachment.K is not None:
                self.attachment.update(); self.sweep(before, self.attachment.body())
            self.step(stage)
