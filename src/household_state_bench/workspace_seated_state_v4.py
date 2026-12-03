"""V4 typed seated-workspace planning transaction, versioned from V15.
Original workspace_transition_state remains unchanged.

Native objects stay owned by their existing adapter.  No pickle/deepcopy of SDK
handles, cache factory, simulator step, reset-to-stop shortcut or hidden pose
correction is used.  Unknown controller fields fail closed.
"""
import hashlib
import json
import math

from .workspace_transitions import TOL, rigid
from .workspace_seated_flow_v4 import SeatedWorkspaceWorkflow as WorkspaceWorkflow

MUTABLE_FIELDS = {'obj_transform_offset', 'obj_transform_base', 'joint_pose',
                  'prev_orientation', 'walk_mocap_frame'}
CONSTANT_FIELDS = {'base_offset', 'motion_fps', 'dist_per_step_size',
                   'min_angle_turn', 'turning_step_amount', 'threshold_rotate_not_move',
                   '_hand_names', 'vpose_info', 'walk_motion', 'stop_pose', 'hand_processed_data'}
FLOW_FIELDS = {'policy', 'durations', 'native_ids', 'claims', 'events', 'completed_work', 'work', 'time'}


def content(value):
    """Known numeric/cache schema, with opaque SDK types rejected."""
    import numpy as np
    if value is None or type(value) in (str, bool, int): return value
    if isinstance(value, (float, np.floating, np.integer)):
        result = float(value)
        if not math.isfinite(result): raise ValueError('Nonfinite snapshot value')
        return result
    if isinstance(value, np.ndarray):
        return dict(array_dtype=str(value.dtype), shape=list(value.shape), values=content(value.tolist()))
    if type(value) in (list, tuple): return dict(container=type(value).__name__, values=[content(x) for x in value])
    if type(value) is dict: return {str(k): content(v) for k, v in sorted(value.items(), key=lambda row: str(row[0]))}
    # These are explicit archived Motion/Pose cache records, not arbitrary SDK
    # traversal. Check their full known schema before reading its numeric data.
    keys = set(vars(value)) if hasattr(value, '__dict__') else set()
    if keys == {'joints', 'root_transform'}:
        return dict(cache='Pose', joints=content(value.joints), root=content(value.root_transform))
    if keys == {'num_poses', 'poses', 'fps', 'displacement'}:
        return dict(cache='Motion', num_poses=content(value.num_poses), poses=content(value.poses),
                    fps=content(value.fps), displacement=content(value.displacement))
    if type(value).__module__.split('.')[0] in ('magnum', '_magnum'):
        if type(value).__name__ == 'Quaternion':
            import magnum as mn
            if type(value) is not mn.Quaternion:
                raise ValueError('Actual exported Magnum Quaternion type required')
            vector = np.asarray(value.vector, dtype=float)
            scalar = float(value.scalar)
            if vector.shape != (3,) or not np.isfinite(vector).all() or not math.isfinite(scalar):
                raise ValueError('Finite native Quaternion vector3/scalar required')
            # Preserve exact xyzw values/sign/type. No normalization, matrix
            # conversion or fallback hides a changed snapshot/job rotation.
            return dict(native_numeric_type='Quaternion', component_order='xyzw',
                        values=content(vector.tolist()+[scalar]))
        numeric = np.asarray(value, dtype=float)
        if numeric.shape not in ((3,), (4,), (4, 4)): raise ValueError('Unclassified Magnum snapshot shape')
        return dict(native_numeric_type=type(value).__name__, values=content(numeric.tolist()))
    raise ValueError('Unclassified mutable controller/cache value: ' + str(type(value)))


def digest(value):
    return hashlib.sha256(json.dumps(content(value), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def adapter_reference_digest(key, value):
    if key != 'pose' or value is None: return digest(value)
    from .native_family_pose import SeatedPose
    if type(value) is not SeatedPose:
        raise RuntimeError('Only actual typed seated pose can be retained in V4')
    expected = {'human','human_uid','original','floor_y','seat_world','pelvis_above_seat','hand_tolerance','root_floor_correction','fitting','urdf_geometry','forward','hand_targets','offset','base','joints','names','legs','joint_metadata','method'}
    if set(vars(value)) != expected:
        raise RuntimeError('Unknown seated-pose field inventory: '+repr(set(vars(value))^expected))
    return digest(dict(human_identity=id(value.human), fields={k:v for k,v in vars(value).items() if k!='human'}))


def flow_digest(flow):
    """Typed pure workflow inventory, including its explicit sorted-set view.

    WorkspaceWorkflow.snapshot covers native_ids/claims/work/time/completed_work;
    policy, durations and complete event history are additionally fingerprinted.
    Generic set/opaque serialization is deliberately still unsupported.
    """
    from .workspace_flow_v6 import InterdependentWorkspaceWorkflow
    if type(flow) not in (WorkspaceWorkflow, InterdependentWorkspaceWorkflow) or set(vars(flow)) != FLOW_FIELDS:
        raise RuntimeError('Unknown workspace workflow type/field inventory')
    if type(flow.completed_work) is not set or any(type(kind) is not str for kind in flow.completed_work):
        raise RuntimeError('Explicit workspace completed-work set required')
    return digest(dict(snapshot=flow.snapshot(), policy=flow.policy, durations=flow.durations, events=flow.events))


def jobs_digest(world):
    """Exact job semantics plus one explicit private retained-snapshot slot.

    A PlanningSnapshot is never passed to the generic numeric/cache serializer
    or traversed through its world. Its exact owner/job identity and immutable
    native target are checked instead. Every other opaque job value still fails.
    """
    packet = {}
    for uid, job in world.jobs.items():
        if type(job) is not dict: raise ValueError('Explicit job dictionary required')
        semantic = {key: value for key, value in job.items() if key != 'entry_snapshot'}
        if 'entry_snapshot' in job:
            saved = job['entry_snapshot']
            if (uid != 1 or job.get('type') != 'work_transition'
                    or type(saved) is not PlanningSnapshot or saved.world is not world
                    or saved.human_job is not job or saved.human_job_key != job.get('key')
                    or saved.human_job_kind != job.get('work_kind')
                    or id(saved.native) != saved.native_identity or digest(saved.native) != saved.native_digest):
                raise RuntimeError('Retained entry snapshot owner/job/native target binding changed')
            semantic['entry_snapshot'] = dict(kind='private_PlanningSnapshot_identity',
                identity=id(saved), world_identity=id(world), job_identity=id(job),
                native_identity=saved.native_identity, native_sha256=saved.native_digest)
        packet[uid] = semantic
    return digest(packet)


def copy_typed(value):
    import numpy as np
    if value is None or type(value) in (str, bool, int, float): return value
    if isinstance(value, (np.floating, np.integer)): return type(value)(value)
    if isinstance(value, np.ndarray): return value.copy()
    if type(value) is list: return [copy_typed(x) for x in value]
    if type(value) is tuple: return tuple(copy_typed(x) for x in value)
    if type(value).__module__.split('.')[0] in ('magnum', '_magnum'): return type(value)(value)
    raise ValueError('Unsupported restorable controller value')


def controllers(world):
    from .workspace_pose import _reach_module
    task = _reach_module()._task(world.env)
    aliases = [('self.walk', world.walk)]
    if task is not None:
        if getattr(task, 'humanoid_controller', None) is not None:
            aliases.append(('task.humanoid_controller', task.humanoid_controller))
        for name, action in task.actions.items():
            candidate = getattr(action, 'humanoid_controller', None)
            if candidate is not None and getattr(action, '_agent_index', 1) == 1:
                aliases.append(('action.'+str(name)+'.humanoid_controller', candidate))
    cached = aliases[1:]
    if not cached or cached[0][1] is not world.walk:
        raise RuntimeError('Endpoint factory would resolve a different/missing cache; no creation/rebinding')
    return aliases


def sensor_nodes(world):
    actor = world.actor(1); result = {}
    if actor._cameras is not None and actor._auto_update_sensor_transforms:
        for names in actor._cameras.values():
            for name in names:
                result[name] = world.sim._sensors[name]._sensor_object.node
    return result


def native_state(world):
    import numpy as np
    from .native_family_pose import _world_transform
    actor = world.actor(1); obj = actor.sim_obj
    groups = []; feet = {}; foot_matrices = {}
    for link in obj.get_link_ids():
        count = int(obj.get_link_num_joint_pos(link))
        if count:
            row = dict(link=int(link), offset=int(obj.get_link_joint_pos_offset(link)), count=count,
                       name=obj.get_link_name(link))
            if count == 1:
                # Scalar unit/limits are not established for this SMPL-X source.
                # The mathematical helper supports explicit known scalar limits;
                # this binding deliberately refuses one instead of guessing units.
                raise RuntimeError('Native scalar joint mapping/units not reviewed for workspace')
            groups.append(row)
        name = obj.get_link_name(link).lower()
        if any(part in name for part in ('ankle', 'foot', 'toe')):
            matrix = rigid(_world_transform(obj.get_link_scene_node(link)))
            feet[str(int(link))] = matrix[:3, 3].tolist(); foot_matrices[str(int(link))] = matrix.tolist()
    if len(feet) < 2: raise RuntimeError('Native two-sided foot/ankle mapping unavailable')
    result = dict(F=rigid(obj.transformation).tolist(), B=rigid(actor.base_transformation).tolist(),
                  O=rigid(actor.offset_transform).tolist(), C=rigid(actor.offset_transform_base).tolist(),
                  q=[float(v) for v in obj.joint_positions], groups=groups,
                  hands={str(i): [float(v) for v in actor.ee_transform(i).translation] for i in (0, 1)},
                  feet=feet, foot_matrices=foot_matrices,
                  base_anchor=[float(v) for v in actor.base_pos],
                  offset_rot=float(actor.offset_rot), params_base_offset=[float(v) for v in actor.params.base_offset],
                  fixed=None if actor._fix_joint_values is None else [float(v) for v in actor._fix_joint_values],
                  awake=bool(obj.awake), held=[None if world.grasp(i).snap_idx is None else int(world.grasp(i).snap_idx) for i in (0, 1)],
                  native_time=float(world.sim.get_world_time()),
                  sensors={name: rigid(node.transformation).tolist() for name, node in sensor_nodes(world).items()},
                  foot_contact='UNVALIDATED', anatomical_limits='UNVALIDATED', whole_pose='UNVALIDATED')
    for field in ('joint_velocities', 'root_linear_velocity', 'root_angular_velocity'):
        if hasattr(obj, field): result[field] = np.asarray(getattr(obj, field), dtype=float).tolist()
    for field in ('q', 'base_anchor', 'offset_rot', 'params_base_offset',
                  'joint_velocities', 'root_linear_velocity', 'root_angular_velocity'):
        if field in result and not np.isfinite(np.asarray(result[field], dtype=float)).all():
            raise RuntimeError('Nonfinite actual native field: '+field)
    if any(not np.isfinite(np.asarray(point, dtype=float)).all() for point in result['hands'].values()):
        raise RuntimeError('Nonfinite actual native hand FK')
    return result


class PlanningSnapshot:
    WORLD_FIELDS = ('pose', 'work_targets', 'work_motion', 'work_motion_links', 'work_actual_motion',
                    'diagnostic_pose_kind', 'pose_gate_capture_active')

    def __init__(self, world):
        self.world = world; self.native = native_state(world)
        self.native_identity = id(self.native); self.native_digest = digest(self.native)
        self.human_job = world.jobs.get(1)
        self.human_job_key = self.human_job.get('key') if self.human_job is not None else None
        self.human_job_kind = self.human_job.get('work_kind') if self.human_job is not None else None
        actor = world.actor(1)
        self.native_original = (list(actor.sim_obj.joint_positions),
                                world.mn.Matrix4(actor.offset_transform),
                                world.mn.Matrix4(actor.base_transformation))
        if self.native['fixed'] is not None: raise RuntimeError('Existing fixed-arm owner cannot be cleared for planning')
        self.aliases = [(p, id(c)) for p, c in controllers(world)]
        self.controller_records = []
        seen = set()
        for _, controller in controllers(world):
            if id(controller) in seen: continue
            seen.add(id(controller)); keys = set(vars(controller))
            if not MUTABLE_FIELDS <= keys or keys - MUTABLE_FIELDS - CONSTANT_FIELDS:
                raise RuntimeError('Unclassified controller fields: '+repr(sorted(keys-MUTABLE_FIELDS-CONSTANT_FIELDS)))
            original_fields = {key: getattr(controller, key) for key in MUTABLE_FIELDS}
            self.controller_records.append(dict(controller=controller, keys=keys,
                originals=original_fields,
                numeric={key: copy_typed(value) for key, value in original_fields.items()},
                digests={key: digest(value) for key, value in original_fields.items()},
                constants={key: (id(getattr(controller, key)), digest(getattr(controller, key))) for key in keys & CONSTANT_FIELDS}))
        self.sensor_ids = {name: id(node) for name, node in sensor_nodes(world).items()}
        self.refs = {key: getattr(world, key) for key in self.WORLD_FIELDS}
        self.ref_digests = {key: adapter_reference_digest(key, value) for key, value in self.refs.items()}
        self.adapter = self.adapter_packet()

    def adapter_packet(self):
        w = self.world
        return dict(flow=flow_digest(w.flow), jobs=jobs_digest(w),
                    leases=digest(w.interactions.items), pending=digest(w.interactions.pending),
                    items={k: rigid(o.transformation).tolist() for k, o in {**w.items, **w.context}.items()},
                    actor0=rigid(w.actor(0).sim_obj.transformation).tolist(),
                    actor0_joints=[float(v) for v in w.actor(0).sim_obj.joint_positions],
                    held=[None if w.grasp(i).snap_idx is None else int(w.grasp(i).snap_idx) for i in (0, 1)],
                    native_time=float(w.sim.get_world_time()), tick=w.tick,
                    events=len(w.events), work_samples=len(w.work_samples))

    def verify_constants(self):
        if [(p, id(c)) for p, c in controllers(self.world)] != self.aliases:
            raise RuntimeError('Controller owner aliases changed during paused planning')
        for record in self.controller_records:
            controller = record['controller']
            if set(vars(controller)) != record['keys']: raise RuntimeError('Controller field inventory changed')
            for key, (identity, value) in record['constants'].items():
                if id(getattr(controller, key)) != identity or digest(getattr(controller, key)) != value:
                    raise RuntimeError('Controller immutable configuration/cache changed: '+key)

    def restore_controllers(self, clock):
        import numpy as np
        for record in self.controller_records:
            for key, original in record['originals'].items():
                clock.check('restore_controller_'+key, restoration=True)
                saved = record['numeric'][key]
                if type(original) is list: original[:] = copy_typed(saved)
                elif isinstance(original, np.ndarray): original[...] = saved
                # Restore typed original handle and joint_pose cache alias.
                elif type(original).__module__.split('.')[0] in ('magnum', '_magnum'):
                    try: original[:] = saved
                    except (TypeError, AttributeError, ValueError):
                        if digest(original) != digest(saved): raise RuntimeError('Native typed field cannot be restored: '+key)
                setattr(record['controller'], key, original)

    def restore_native(self, clock):
        w = self.world; actor = w.actor(1); state = self.native
        clock.check('restore_native_pose_before', restoration=True)
        actor.set_joint_transform(list(self.native_original[0]), self.native_original[1], self.native_original[2])
        actor.update()
        actor.sim_obj.awake = state['awake']
        clock.check('restore_native_pose_after', restoration=True)

    def verify_native_controller(self, *, require_clock=False):
        import numpy as np
        self.verify_constants()
        for record in self.controller_records:
            for key, original in record['originals'].items():
                current = getattr(record['controller'], key)
                if current is not original or digest(current) != record['digests'][key]:
                    # Interned numeric values are not mutable ownership.
                    if type(original) not in (int, float, bool, type(None)) or current != original:
                        raise RuntimeError('Controller value/type/cache alias readback failed: '+key)
        current = native_state(self.world)
        for key in ('F', 'B', 'O', 'C', 'q', 'base_anchor', 'offset_rot', 'params_base_offset', 'sensors', 'fixed', 'awake', 'held',
                    'joint_velocities', 'root_linear_velocity', 'root_angular_velocity'):
            if key not in self.native: continue
            before, after = self.native[key], current.get(key)
            if key == 'held' and not require_clock:
                # Unrelated robot transport is allowed during real work/exit;
                # paused transactions still compare both actors' held IDs.
                if before[1] != after[1]: raise RuntimeError('Human holder changed during exit/resume')
            elif key in ('fixed', 'awake', 'held'):
                if before != after: raise RuntimeError('Native restore exact readback failed: '+key)
            elif key == 'sensors':
                if set(before) != set(after) or {k: id(v) for k, v in sensor_nodes(self.world).items()} != self.sensor_ids:
                    raise RuntimeError('Sensor owner/keys changed')
                if any(np.max(np.abs(np.asarray(before[k])-after[k])) > TOL for k in before):
                    raise RuntimeError('Native sensor restoration failed')
            elif np.asarray(before).shape != np.asarray(after).shape or np.max(np.abs(np.asarray(before)-after), initial=0) > TOL:
                raise RuntimeError('Native numeric restore failed: '+key)
        if require_clock and current['native_time'] != self.native['native_time']:
            raise RuntimeError('Paused planning advanced native time')
        return current

    def restore(self, clock):
        self.restore_native(clock)
        self.restore_controllers(clock)
        for key, original in self.refs.items(): setattr(self.world, key, original)
        if any(adapter_reference_digest(key, getattr(self.world, key)) != expected
               for key, expected in self.ref_digests.items()):
            raise RuntimeError('Adapter pose/work-motion reference content changed during planning')
        readback = self.verify_native_controller(require_clock=True)
        if self.adapter_packet() != self.adapter: raise RuntimeError('Other actor/item/workflow/claim/job state changed during planning')
        clock.check('restoration_readback_complete', restoration=True)
        return readback
