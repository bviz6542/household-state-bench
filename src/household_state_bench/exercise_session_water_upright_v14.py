"""Prospective water-home upright/heading-free goal; unchanged numeric motors.

This expands the old fixed-quaternion actuator goal and adds a shared final
upright check. It is not mesh symmetry, a solver fix or historical relabelling.
"""
import math

from .exercise_session_pregrasp_obstruction_v13 import (
    ExerciseSessionRuntimeV13, ExerciseSessionQwenV13,
    ExerciseSessionCoverageReferenceV13)
from .native_mesh_frames import rigid_inverse


PROFILE = 'water_upright_v14_layout_v8_world_v4'
UPRIGHT_FROB_TOLERANCE = .014  # Existing regular motor rotation bound.
YAW_IEEE_TIE = 1e-12           # Numerical tie, never a physical tolerance.


def _body(value):
    import numpy as np
    value = np.asarray(value, dtype=float).copy()
    if value.shape != (4, 4) or not np.isfinite(value).all() or not np.allclose(
            value[3], [0., 0., 0., 1.], atol=1e-7, rtol=0.):
        raise ValueError('Finite actual/canonical native body matrix required')
    rotation = value[:3, :3]
    if not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-5, rtol=0.) or \
            abs(float(np.linalg.det(rotation))-1.) > 1e-5:
        raise ValueError('Proper raw rotation required; no hidden SO3 projection or repair')
    return value


def water_upright_goal_binding_v14(canonical_body, actual_body):
    """One closed-form LEFT world-Y yaw, retaining exact canonical position."""
    import numpy as np
    canonical, actual = (_body(value) for value in (canonical_body, actual_body))
    relative = actual[:3, :3]@canonical[:3, :3].T
    a = float(relative[0, 0]+relative[2, 2])
    b = float(relative[0, 2]-relative[2, 0])
    rho = math.hypot(a, b)
    tie = rho <= YAW_IEEE_TIE
    theta = 0. if tie else math.atan2(b, a)
    c, s = math.cos(theta), math.sin(theta)
    world_yaw = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    selected = canonical.copy()
    if not tie and theta != 0.:
        selected[:3, :3] = world_yaw@canonical[:3, :3]
    return dict(profile=PROFILE, original_canonical_body=canonical.tolist(),
                actual_body_at_selection=actual.tolist(), selected_body=selected.tolist(),
                relative_matrix=relative.tolist(), a=a, b=b, rho=rho,
                theta_radians=theta, IEEE_tie_canonical_selected=tie,
                IEEE_tie_threshold=YAW_IEEE_TIE, selection_count=1,
                canonical_operational_body_up=(canonical[:3, :3].T@np.array([0., 1., 0.])).tolist(),
                position_exactly_preserved=bool(np.array_equal(selected[:3, 3], canonical[:3, 3])),
                canonical_world_Y_row_exactly_preserved=bool(np.array_equal(selected[1], canonical[1])),
                prospective_fixed6D_goal_set_expansion=True,
                mesh_or_texture_symmetry_claim=False, strict_native_mesh_body_up_binding_claim=False)


def water_upright_membership_v14(canonical_body, actual_body):
    """Fresh raw native orientation against the common family, not job choice."""
    import numpy as np
    binding = water_upright_goal_binding_v14(canonical_body, actual_body)
    binding.pop('selection_count')  # Metric minimizer, never a new actuator bind.
    error = float(np.linalg.norm(np.asarray(actual_body)[:3, :3]-
                                 np.asarray(binding['selected_body'])[:3, :3]))
    return dict(binding, minimum_rotation_matrix_error_frob=error,
                tolerance_frob=UPRIGHT_FROB_TOLERANCE,
                at_upright_family=error <= UPRIGHT_FROB_TOLERANCE,
                metric_only_no_actuator_rebinding=True,
                new_common_terminal_strengthening=True,
                native_position_membership_m=.08, regular_FK_position_acceptance_m=.075)


class _WaterUprightV14:
    @staticmethod
    def _water_home_return(job):
        return job is not None and job.get('kind') == 'session_transport' and \
            job.get('key') == 'water_bottle' and job.get('action') == 'RETURN_ITEM' and \
            job.get('target') == 'bottle_home'

    def _canonical_water_body_v14(self):
        # Independent of any actor's selected representative or live job.
        return super()._destination_body(dict(key='water_bottle', target='bottle_home'))

    def _frame_context_v14(self):
        w = self.w; frame = w.frames['water_bottle']; item = w.items['water_bottle']
        self.require(frame.get('operational_mapping_verified') is True and
                     int(frame.get('native_object_id', -1)) == int(item.object_id),
                     'Same native bottle and retained operational frame required')
        return dict(retained_body_from_mesh_rows=frame['body_from_mesh_rows'],
                    retained_runtime_frame_flags={name: frame.get(name) for name in
                        ('operational_mapping_verified', 'frame_verified', 'FRAME_BOUND',
                         'anchor_ready', 'native_authority', 'semantic_anchor_validated',
                         'physical_contact_validated')},
                    body_up_scope='CANONICAL_OPERATIVE_UP_NOT_VERIFIED_NATIVE_MESH_UP',
                    strict_native_mesh_body_binding='UNKNOWN')

    def _bind_water_after_facing_v14(self, uid, job):
        w, np = self.w, self.w.np
        self.require(job is (self.human_job if uid else self.robot_job) and
                     self._water_home_return(job) and
                     job['phase'] == ('face_release' if uid else 'align_release'),
                     'Water representative may bind only at the completed facing hook')
        if 'water_upright_binding_v14' in job:
            return
        manager = w.grasp(uid); item = w.items['water_bottle']
        self.require(manager.is_grasped and int(manager.snap_idx) == int(item.object_id),
                     'Water goal binding requires the exact currently held bottle')
        if uid:
            contacts = np.asarray(job['actual_contact_body'], dtype=float)
            self.require(contacts.shape == (2, 3) and np.isfinite(contacts).all(),
                         'Original measured human body contacts required')
            job['water_original_human_contacts_v14'] = contacts.copy()
        else:
            attachment = job['attachment']
            self.require(attachment.manager is manager and int(attachment.object_id) == int(item.object_id),
                         'Original robot attachment manager/ID required')
            attachment.check_held()
            job['water_original_robot_K_v14'] = np.asarray(attachment.K).copy()
        canonical = self._canonical_water_body_v14()
        binding = water_upright_goal_binding_v14(w.matrix_rows(canonical), w.matrix_rows(item.transformation))
        binding.update(self._frame_context_v14(), actor='human' if uid else 'robot',
                       facing_completed_before_selection=True,
                       original_robot_K_unchanged=True if uid == 0 else None,
                       human_contacts_and_existing_keep_T_law_unchanged=True if uid == 1 else None,
                       original_robot_K_at_selection=job['water_original_robot_K_v14'].tolist() if uid == 0 else None,
                       human_body_contacts_at_selection=job['water_original_human_contacts_v14'].tolist() if uid == 1 else None,
                       attachment_contract='ROBOT_EXACT_K' if uid == 0 else 'HUMAN_ORIGINAL_BODY_CONTACTS_AND_KEEP_T_LAW')
        job['water_upright_binding_v14'] = binding
        self._write_row('water_upright_goal_binding_v14.jsonl', dict(
            tick=w.tick, native_seconds=self._clock(), binding=binding,
            old_fixed6D_goal_contract_unchanged=False,
            no_body_pose_setter_regrasp_or_failed_fit_reselection=True))

    def _destination_body(self, job):
        if job is getattr(self, 'human_job', None) and self._water_home_return(job) and \
                job.get('phase') in ('lower_release', 'retract_empty'):
            self.require('water_upright_binding_v14' in job,
                         'Human water release requires the completed-facing goal binding')
        if (job is getattr(self, 'human_job', None) or job is getattr(self, 'robot_job', None)) and \
                self._water_home_return(job) and 'water_upright_binding_v14' in job:
            if job is self.human_job:
                self.require(self.w.np.array_equal(self.w.np.asarray(job['actual_contact_body']),
                             job['water_original_human_contacts_v14']), 'Original human body contacts changed')
            return self.w.native_matrix(job['water_upright_binding_v14']['selected_body'])
        return super()._destination_body(job)  # Getter never selects a yaw.

    def robot_face(self, target):
        faced = super().robot_face(target)
        job = self.robot_job
        if faced and self._water_home_return(job) and job.get('phase') == 'align_release':
            self._bind_water_after_facing_v14(0, job)
        return faced

    def _face_supply_target(self, job, target, carried):
        faced = super()._face_supply_target(job, target, carried)
        if faced and carried and job is self.human_job and self._water_home_return(job) and \
                job.get('phase') == 'face_release':
            self._bind_water_after_facing_v14(1, job)
        return faced

    def robot_arm_target(self, target, orientation=None, *, precise=False):
        job = self.robot_job
        if precise or orientation is None or not self._water_home_return(job) or job.get('phase') != 'align_release':
            return super().robot_arm_target(target, orientation, precise=precise)
        self.require('water_upright_binding_v14' in job,
                     'Water regular fit requires the once-bound actually-faced representative')
        w, np = self.w, self.w.np; attachment = job['attachment']
        self.require(np.array_equal(np.asarray(attachment.K), job['water_original_robot_K_v14']),
                     'Original robot attachment K changed after goal binding')
        selected = w.native_matrix(job['water_upright_binding_v14']['selected_body'])
        inverse_K = w.native_matrix(rigid_inverse(np.asarray(attachment.K, dtype=float).tolist()))
        supplied = selected@inverse_K
        canonical_supplied = self._canonical_water_body_v14()@inverse_K
        self.require(np.array_equal(np.asarray(target), np.asarray(canonical_supplied.translation)) and
                     np.array_equal(np.asarray(orientation), np.asarray(canonical_supplied.rotation())),
                     'Water adapter received a different legacy canonical target')
        # Old ReferenceV2 reads the canonical layout directly in this branch.
        # Its unchanged V9 solver receives this explicit job-local goal instead.
        self._write_row('water_upright_robot_goal_adapter_v14.jsonl', dict(
            tick=w.tick, native_seconds=self._clock(), profile=PROFILE,
            canonical_old_body_goal=job['water_upright_binding_v14']['original_canonical_body'],
            selected_allowed_body_goal=w.matrix_rows(selected), derived_EE_goal=w.matrix_rows(supplied),
            legacy_incoming_EE_target=np.asarray(target).tolist(),
            legacy_incoming_EE_rotation=np.asarray(orientation).tolist(),
            old_fixed6Dcanonical_unchanged=False,
            numerical_solver_supplied_target_and_gates_unchanged=True,
            legacy_V9_flag_scope='Hardcoded canonical_target_and_regular_gates_unchanged does NOT attest old fixed6D goal in V14; use this outer goal adapter record.',
            original_robot_K=np.asarray(attachment.K).tolist()))
        return super().robot_arm_target(np.asarray(supplied.translation), np.asarray(supplied.rotation()), precise=False)

    def native_terminal(self):
        evidence = super().native_terminal()
        if evidence.get('strict_native_snapshot_deferred') is True:
            return evidence  # Keep V13 pending-job drain; no fake attestation.
        w = self.w; canonical = self._canonical_water_body_v14()
        upright = water_upright_membership_v14(w.matrix_rows(canonical),
                                              w.matrix_rows(w.items['water_bottle'].transformation))
        upright.update(self._frame_context_v14())
        row = evidence['objects']['water_bottle']; original_position = bool(row['at_final_target'])
        self.require(int(row['native_id']) == int(w.items['water_bottle'].object_id),
                     'Current strict water row has a different native identity')
        row.update(position_membership_before_V14=original_position, upright_membership=upright,
                   at_final_target=bool(original_position and upright['at_upright_family']))
        evidence['current_geometry_and_ownership_pass'] = bool(
            evidence['current_geometry_and_ownership_pass'] and upright['at_upright_family'])
        evidence['current_native_terminal_pass'] = bool(
            evidence['current_geometry_and_ownership_pass'] and evidence['workflow_terminal'])
        evidence['pass_current'] = bool(self.flow.current_terminal(evidence)) if self.flow.terminal() else False
        evidence['water_goal_protocol'] = 'V14_WORLD_Y_UPRIGHT_FAMILY_EXPANSION_AND_COMMON_TERMINAL_STRENGTHENING'
        if evidence['workflow_terminal'] and not upright['at_upright_family']:
            w.write('water_upright_backend_terminal_violation_v14.json', evidence)
            self.require(False, 'UNSCORED_NATIVE_WATER_UPRIGHT_BACKEND_VIOLATION')
        return evidence


class ExerciseSessionRuntimeV14(_WaterUprightV14, ExerciseSessionRuntimeV13):
    pass


class ExerciseSessionQwenV14(_WaterUprightV14, ExerciseSessionQwenV13):
    pass


class ExerciseSessionCoverageReferenceV14(_WaterUprightV14, ExerciseSessionCoverageReferenceV13):
    pass
