"""Task-local measured robot BODY attachment; permits unrelated human work. No force-contact claim."""
import copy
import math
from .exercise_operational_prerequisite_v1 import require, proper, pose_within, matrix_error, BUDGET
from .geometry_inspection import multiply,transform
from .native_mesh_frames import rigid_inverse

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

