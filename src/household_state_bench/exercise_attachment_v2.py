"""Task-local measured robot BODY attachment; permits unrelated human work. No force-contact claim."""
import copy
import hashlib
import inspect
import json
import math
import marshal
from pathlib import Path
import struct
import sys
import types
from .exercise_operational_prerequisite_v1 import require, proper, pose_within, matrix_error, BUDGET
from .exercise_operational_prerequisite_v1 import InstalledManagers, compiled_class, GRASP_SHA, AGENTS_SHA, KRM_SHA, METHODS
from .geometry_inspection import multiply,transform
from .native_mesh_frames import rigid_inverse


def rigid_offset_command(measured):
    """Construct an SO3 command from an already accepted raw native offset.

    Keep the measured input untouched. Native float matrices are accepted by
    their existing1e-5 contract first; larger scale/shear/reflection is rejected.
    Only the new manager command is projected, within a1e-5 elementwise budget.
    """
    import numpy as np
    raw=proper(measured);value=np.asarray(raw,dtype=float)
    u,_,vt=np.linalg.svd(value[:3,:3]);rotation=u@vt
    require(float(np.linalg.det(rotation))>0,'A reflected measurement cannot form a rigid command')
    command=value.copy();command[:3,:3]=rotation
    require(float(np.max(np.abs(command-value)))<=1e-5,'Native offset is outside the fixed command-roundoff budget')
    return command.tolist()


def code_semantics(code):
    """Complete CodeType content, independent of marshal's intern/ref encoding.

    This is code-object equivalence, not permission to execute arbitrary code.
    Installed module bytes, filename, class/method/global identities are checked
    separately. Line/exception tables stay exact within the actual interpreter.
    """
    require(type(code) is types.CodeType, 'Actual CodeType required')
    def constant(value):
        if value is None: return {'type':'None'}
        if value is Ellipsis: return {'type':'Ellipsis'}
        if type(value) in (bool, int, str): return {'type':type(value).__name__, 'value':value}
        if type(value) is bytes: return {'type':'bytes', 'hex':value.hex()}
        if type(value) is float: return {'type':'float64', 'bits':struct.pack('>d', value).hex()}
        if type(value) is complex:
            return {'type':'complex', 'real':constant(value.real), 'imag':constant(value.imag)}
        if type(value) is tuple: return {'type':'tuple', 'values':[constant(v) for v in value]}
        if type(value) is frozenset:
            values=[constant(v) for v in value]
            return {'type':'frozenset', 'values':sorted(values, key=lambda v:json.dumps(v,sort_keys=True))}
        if type(value) is types.CodeType: return {'type':'code', 'value':code_semantics(value)}
        raise TypeError('Unsupported immutable code constant: '+type(value).__name__)
    result={name:getattr(code,name) for name in (
        'co_argcount','co_kwonlyargcount','co_nlocals','co_stacksize','co_flags',
        'co_firstlineno','co_name')}
    for name in ('co_posonlyargcount','co_qualname'):
        if hasattr(code,name): result[name]=getattr(code,name)
    result['co_filename']=str(Path(code.co_filename).resolve())
    for name in ('co_code','co_lnotab','co_linetable','co_exceptiontable'):
        if hasattr(code,name): result[name]=getattr(code,name).hex()
    for name in ('co_names','co_varnames','co_freevars','co_cellvars'):
        result[name]=list(getattr(code,name))
    result['co_consts']=[constant(value) for value in code.co_consts]
    return result


def compare_code_objects(actual, expected):
    a,b=code_semantics(actual),code_semantics(expected)
    differences={name:{'actual':a.get(name),'expected':b.get(name)}
                 for name in sorted(set(a)|set(b)) if a.get(name)!=b.get(name)}
    def digest(value):
        return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(equivalent=not differences, actual=a, expected=b, differences=differences,
        actual_filename_raw=actual.co_filename, expected_filename_raw=expected.co_filename,
        actual_semantic_sha256=digest(a), expected_semantic_sha256=digest(b),
        actual_marshal_sha256=hashlib.sha256(marshal.dumps(actual)).hexdigest(),
        expected_marshal_sha256=hashlib.sha256(marshal.dumps(expected)).hexdigest(),
        marshal_bytes_are_diagnostic_only=True)


class InstalledManagersV2(InstalledManagers):
    """Task-scoped semantic code binding; old6415 source remains frozen."""
    def __init__(self, grasp_link, agents_link, krm_link, diagnostic_path=None):
        import habitat.tasks.rearrange.rearrange_grasp_manager as gm
        import habitat.tasks.rearrange.articulated_agent_manager as am
        import habitat.sims.habitat_simulator.kinematic_relationship_manager as km
        self.gm,self.am,self.km=gm,am,km
        self.classes=(gm.RearrangeGraspManager,am.ArticulatedAgentManager,am.ArticulatedAgentData,
                      km.KinematicRelationshipManager,km.RelationshipGraph)
        self.methods=[]
        self.report=dict(scope='TASK_SCOPED_CODE_SEMANTICS_V2_NO_ENV',modules=[],
                         FRAME_BOUND=False,anchor_ready=False,native_ready=False)
        def preserve():
            if diagnostic_path is not None:
                Path(diagnostic_path).write_text(json.dumps(self.report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        for module,link,digest,selections in (
            (gm,grasp_link,GRASP_SHA,{'RearrangeGraspManager':METHODS}),
            (am,agents_link,AGENTS_SHA,{'ArticulatedAgentManager':('__getitem__','__len__')}),
            (km,krm_link,KRM_SHA,{'KinematicRelationshipManager':('get_root_parents_snapshot',),
                                'RelationshipGraph':('get_root_parents','remove_obj_relations','remove_relation')})):
            path=Path(module.__file__).resolve()
            require(path==Path(link['path']).resolve() and hashlib.sha256(path.read_bytes()).hexdigest()==digest==link['sha256'],
                    'Installed manager source differs')
            row=dict(module=module.__name__,path=str(path),sha256=digest,methods=[])
            self.report['modules'].append(row);preserve()
            for name,methods in selections.items():
                cls=getattr(module,name)
                for method in methods:
                    function=inspect.getattr_static(cls,method)
                    require(type(function) is types.FunctionType and function.__globals__ is module.__dict__,
                            'Nonoriginal manager method')
                    require(Path(function.__code__.co_filename).resolve()==path,'Manager code filename differs')
                    codes=compiled_class(path.read_bytes(),function.__code__.co_filename,name)
                    target=next(x for x in codes.co_consts if type(x) is types.CodeType and x.co_name==method)
                    comparison=compare_code_objects(function.__code__,target)
                    row['methods'].append(dict(class_name=name,method=method,comparison=comparison));preserve()
                    require(comparison['equivalent'],'Loaded manager code semantic fields differ: '+name+'.'+method)
                    self.methods.append((cls,method,function,function.__code__))
        self.check();self.report['status']='INSTALLED_CODE_SEMANTICS_PASS_NO_ENV';preserve()

class TaskAttachmentV2:
    """Task-owned measured BODY offset; source-only CPU doubles are nonnative."""
    def __init__(self, world, contract, obj, anchor_body, source_support_ids):
        self.w, self.contract, self.obj = world, contract, obj
        self.source_support_ids = list(source_support_ids)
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
                if manager is self.manager:
                    require(not row['grasped'] and row['snapped_object_id'] is None and row['marker'] is None, 'Robot manager already owned')
                else:
                    require(row['snapped_object_id'] != self.object_id and row['marker'] is None, 'Duplicate intended object ownership')
        return rows

    def snapshot(self, label):
        row = dict(label=label, tick=self.w.tick, native_time=float(self.w.sim.get_world_time()),
                   body=self.body(), ee=self.ee(), slots=[dict(uid=u, slot=i, snapped_object_id=m.snap_idx,
                   marker=m.snapped_marker_id, grasped=bool(m.is_grasped)) for u, i, m in self.contract.slots(self.w.sim)])
        row['krm'] = self.contract.krm_state(self.w.sim, self.object_id)
        self.rows.append(row)
        self.w.write('attachment_'+str(self.object_id)+'.json', self.rows)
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
            require(before['krm']['parent'] in self.source_support_ids, 'Bar parent is not its declared source support')
        require(self.grip_error(multiply(rigid_inverse(before['ee']), before['body'])) <= BUDGET['reach_m'], 'Actual EE is not near the experimental body grip')
        try:
            manager.snap_to_obj(self.object_id, force=False)
            after = self.snapshot('after_snap_before_offset')
            self.owners(True)
            require(after['krm']['parent'] is None and not after['krm']['children'], 'Native snap did not isolate intended bar relationships')
            require(after['native_time'] == before['native_time'], 'Snap critical section advanced time')
            require(pose_within(before['body'], after['body'], BUDGET['acquisition_m'], BUDGET['acquisition_deg']) and
                    pose_within(before['ee'], after['ee'], BUDGET['acquisition_m'], BUDGET['acquisition_deg']), 'Raw acquisition jump exceeded budget')
            measured_K = proper(multiply(rigid_inverse(after['ee']), after['body']))
            require(matrix_error(multiply(after['ee'], measured_K), after['body']) <= 1e-5 and self.grip_error(measured_K) <= BUDGET['reach_m'], 'Measured BODY K/grip residual invalid')
            K=rigid_offset_command(measured_K)
            require(self.grip_error(K)<=BUDGET['reach_m'],'Rigid command cannot bypass the native grip gate')
            self.w.write('attachment_control_'+str(self.object_id)+'.json',dict(
                raw_measured_K=measured_K,command_K=K,command_max_element_delta=matrix_error(K,measured_K),
                delta_budget=1e-5,raw_measurement_not_projected=True,
                construction='SO3_CONTROL_ONLY_AFTER_EXISTING_NATIVE_RAW_RIGIDITY_GATE',asset_geometry_edited=False))
            manager._keep_T = self.w.native_matrix(K)
            self.K = proper(self.w.matrix_rows(manager._keep_T))
            manager.update_object_to_grasp()
            updated = self.snapshot('after_offset_update')
            self.owners(True)
            require(updated['native_time'] == before['native_time'], 'Offset update advanced time')
            require(pose_within(after['body'], updated['body'], BUDGET['acquisition_m'], BUDGET['acquisition_deg']), 'Initial native update jumped')
            require(matrix_error(after['body'],updated['body'])<=1e-5,'Rigid offset command changed the measured body beyond its roundoff budget')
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
        # Record actual observations before any rigidity gate, including a
        # failing interval. These matrices are never normalized for evidence.
        raw_body=self.w.matrix_rows(self.obj.transformation)
        raw_ee=self.w.matrix_rows(self.w.actor(0).ee_transform(0))
        try:raw_K=multiply(rigid_inverse(raw_ee),raw_body)
        except BaseException as error:
            self.w.write('attachment_raw_gate_error_'+str(self.object_id)+'.json',dict(
                tick=self.w.tick,raw_body=raw_body,raw_ee=raw_ee,command_K=self.K,error=repr(error)))
            raise
        with (self.w.out/'attachment_held_measurements.jsonl').open('a')as stream:
            stream.write(json.dumps(dict(tick=self.w.tick,native_time=float(self.w.sim.get_world_time()),
                object_id=self.object_id,raw_body=raw_body,raw_ee=raw_ee,raw_K=raw_K,command_K=self.K))+'\n')
        actual_K = proper(raw_K)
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

