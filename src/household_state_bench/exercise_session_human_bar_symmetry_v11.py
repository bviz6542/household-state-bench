"""Bind one grip-compatible member of the fixed bar-home mesh C2 orbit.

The authored bar has identical ends under mesh-Y pi. Only human RETURN to its
home resolves a representative after facing completes; robot and SUPPLY retain
the canonical member. V10 motor gates remain; a new shared terminal orientation
gate strengthens the previous position/support-only predicate prospectively.
"""
import hashlib
import math

from .exercise_session_human_bar_release_v10 import (
    ExerciseSessionRuntimeV10,ExerciseSessionQwenV10,ExerciseSessionCoverageReferenceV10,
    human_bar_release_plan,
)


PROFILE='HUMAN_BAR_HOME_MESH_C2_SINGLE_BINDING_V11'
BAR_MESH_SHA256='a822f197ec1198e14a3061eda2901aa806cf21012830933895ae06ad3d1b7e9a'
MESH_C2_PEER_PROOF_SHA256='81f0da1446cd25d4ceceb3b3b28f0dbc6617282c80a460730ccf82979acd5400'
BAR_HOME_ROTATION_FROB_TOLERANCE=.0002  # Existing V7 precise bar endpoint value.


def _original_rigid_frame(value):
    import numpy as np
    value=np.asarray(value,dtype=float).copy()
    if value.shape!=(4,4)or not np.isfinite(value).all()or not np.allclose(value[3],[0,0,0,1],atol=1e-7):
        raise ValueError('Finite original rigid body/mesh frames required')
    R=value[:3,:3]
    if not np.allclose(R.T@R,np.eye(3),atol=1e-5)or abs(float(np.linalg.det(R))-1.)>1e-5:
        raise ValueError('Actual proper rigid frame required; no scale/reflection/frame repair')
    return value


def bar_home_goal_orbit(canonical_body,body_from_mesh,mesh_sha256,mesh_symmetry=None):
    """The shared physical orbit; this does not choose an actuator member."""
    import numpy as np
    if mesh_sha256!=BAR_MESH_SHA256:raise ValueError('Pinned symmetric bar mesh bytes required')
    canonical,B=(_original_rigid_frame(v)for v in (canonical_body,body_from_mesh))
    S=np.diag([-1.,1.,-1.,1.])
    if mesh_symmetry is not None and not np.array_equal(np.asarray(mesh_symmetry),S):
        raise ValueError('Only the pinned mesh-Y pi C2 symmetry is authorized')
    body_symmetry=B@S@np.linalg.inv(B)
    if not np.array_equal(body_symmetry[:3,3],np.zeros(3)):
        raise ValueError('This fixed bar C2 must preserve the original body translation exactly')
    equivalent=canonical@body_symmetry
    if not np.array_equal(equivalent[:3,3],canonical[:3,3]):
        raise ValueError('Physical home position must remain exactly unchanged')
    candidates=[canonical,equivalent]
    return dict(profile=PROFILE,mesh_sha256=mesh_sha256,mesh_C2_proof_sha256=MESH_C2_PEER_PROOF_SHA256,
        actual_body_from_mesh=B.tolist(),mesh_symmetry=S.tolist(),body_symmetry=body_symmetry.tolist(),
        original_canonical_body=canonical.tolist(),physical_goal_candidates=[v.tolist()for v in candidates],
        target_body_translation_exactly_preserved=True,physical_goal_set_common_to_both_actors=True,
        robot_and_supply_keep_canonical_member=True,prospective_protocol_change_not_old_result_relabelling=True,
        body_frame_scope='RETAINED_OPERATIONAL_NUMERIC_MAP_FROM_EXISTING_CONTROLLER_NOT_STRICT_FRAME_BOUND',
        strict_frame_or_anchor_authority_claimed=False,native_C2_qualification_pending=True)


def bar_home_goal_binding(canonical_body,held_body,body_from_mesh,mesh_sha256,mesh_symmetry=None):
    """Select least rotation once, without pose/contact repair or sampling."""
    import numpy as np
    orbit=bar_home_goal_orbit(canonical_body,body_from_mesh,mesh_sha256,mesh_symmetry)
    held=_original_rigid_frame(held_body)
    angles=[]
    for value in orbit['physical_goal_candidates']:
        candidate=np.asarray(value)
        cosine=(float(np.trace(np.linalg.inv(held[:3,:3])@candidate[:3,:3]))-1.)/2.
        # Domain guard for rotation-distance arithmetic, never pose projection.
        angles.append(math.acos(max(-1.,min(1.,cosine))))
    selected=0 if angles[0]<=angles[1]else 1
    return dict(orbit,actual_held_body_at_binding=held.tolist(),rotation_distances_rad=angles,
        selected_member=selected,selected_body=orbit['physical_goal_candidates'][selected],selection_count=1)


def bar_home_orientation_membership(canonical_body,actual_body,body_from_mesh,mesh_sha256):
    """New V11 current-state gate, shared by both actors/ref/model.

    The old terminal predicate did not check orientation. This is a protocol
    strengthening, using the existing precise-bar2e-4Frob bound without edits.
    """
    import numpy as np
    orbit=bar_home_goal_orbit(canonical_body,body_from_mesh,mesh_sha256)
    actual=np.asarray(actual_body,dtype=float).copy()
    if actual.shape!=(4,4)or not np.isfinite(actual).all():
        raise ValueError('Finite raw current body readback required')
    errors=[float(np.linalg.norm(actual[:3,:3]-np.asarray(v)[:3,:3]))for v in orbit['physical_goal_candidates']]
    return dict(orbit,actual_body=actual.tolist(),rotation_matrix_errors_frob=errors,
        minimum_rotation_matrix_error_frob=min(errors),tolerance_frob=BAR_HOME_ROTATION_FROB_TOLERANCE,
        at_physical_goal_orientation=min(errors)<=BAR_HOME_ROTATION_FROB_TOLERANCE,
        new_V11_common_terminal_strengthening=True,old_rotation_unchecked_predicate_not_retroactively_rewritten=True)


class _SingleBoundHumanBarHome:
    def _bar_C2_current_context(self):
        w=self.w;frame=w.frames['barbell'];item=w.items['barbell']
        self.require(frame.get('operational_mapping_verified')is True and
            int(frame.get('native_object_id',-1))==int(item.object_id),
            'C2 binding requires this same native bar body-from-mesh frame')
        digest=hashlib.sha256((w.repo/w.rows['barbell']['mesh']).read_bytes()).hexdigest()
        return frame,digest

    @staticmethod
    def _is_human_bar_home_return(job):
        return job is not None and job.get('kind')=='session_transport'and job.get('key')=='barbell'and \
            job.get('action')=='RETURN_ITEM'and job.get('target')=='barbell_storage'

    def _destination_body(self,job):
        if job is getattr(self,'human_job',None)and self._is_human_bar_home_return(job)and \
                'human_bar_home_C2_binding'in job:
            return self.w.native_matrix(job['human_bar_home_C2_binding']['selected_body'])
        return super()._destination_body(job)

    def _advance_human_bar_release(self,job,now):
        if job is not getattr(self,'human_job',None)or not self._is_human_bar_home_return(job):
            return super()._advance_human_bar_release(job,now)
        w,np=self.w,self.w.np;manager=w.grasp(1);item=w.items['barbell']
        self.require(manager.is_grasped and int(manager.snap_idx)==int(item.object_id),
            'C2 home binding requires exact currently human-held native bar')
        frame=w.frames['barbell']
        self.require(frame.get('operational_mapping_verified')is True and
            int(frame.get('native_object_id',-1))==int(item.object_id),
            'C2 binding requires this same native bar body-from-mesh frame')
        contacts=np.asarray(job['actual_contact_body'],dtype=float)
        self.require(contacts.shape==(2,3)and np.isfinite(contacts).all(),'Original measured bilateral contacts required')
        if 'human_bar_home_C2_binding'not in job:
            self.require(job['phase']=='bar_align_human'and 'bar_release_v10_plan'not in job,
                'Bind C2 exactly once after facing and before the first V10 alignment command')
            frame,digest=self._bar_C2_current_context()
            canonical=super()._destination_body(job)
            binding=bar_home_goal_binding(w.matrix_rows(canonical),w.matrix_rows(item.transformation),
                frame['body_from_mesh_rows'],digest)
            binding['retained_runtime_frame_flags']={name:frame.get(name)for name in
                ('operational_mapping_verified','frame_verified','FRAME_BOUND','anchor_ready','native_authority',
                 'semantic_anchor_validated','physical_contact_validated')}
            job['human_bar_home_C2_binding']=binding
            job['human_bar_home_original_contacts']=contacts.copy()
            selected=w.native_matrix(binding['selected_body'])
            above=w.mn.Matrix4(selected);above.translation+=w.mn.Vector3(0.,.30,0.)
            job['release_body_to']=above
            self._write_row('session_human_bar_home_C2_binding_v11.jsonl',dict(tick=w.tick,
                native_seconds=self._clock(),binding=binding,actual_contact_body=contacts.tolist(),
                fixed_human_forward=np.asarray(job['pose'].work_forward).tolist(),
                V10_canonical_field_names_now_hold_selected_physical_goal_representative=True,
                no_body_pose_write_or_regrasp_or_new_keep_T_retune=True))
            # Initialize and record the prospective selected goal before any
            # command. Do not let the inherited V10 full-unchanged flag describe
            # this new protocol, and never rewrite an already-emitted raw plan.
            plan=human_bar_release_plan(w.matrix_rows(job['release_body_from']),
                w.matrix_rows(above),binding['selected_body'])
            plan.update(original_authored_canonical_body=binding['original_canonical_body'],
                selected_physical_goal_body=binding['selected_body'],
                canonical_actuator_representative_changed=binding['selected_member']!=0,
                source_goal_contacts_posture_profile_and_numeric_gates_unchanged=False,
                source169_and_motion_asset_unchanged=True,immutable_contact_identity_unchanged=True,
                posture_profile_and_existing_motor_numeric_gates_unchanged=True,
                new_V11_goal_orbit_and_shared_terminal_protocol=True)
            job.update(bar_release_v10_plan=plan,bar_release_v10_stage=0,
                bar_release_v10_original_contacts=contacts.copy())
            self._write_row('session_human_bar_release_v10_plan.jsonl',dict(tick=w.tick,
                native_seconds=self._clock(),plan=plan,actual_contact_body=contacts.tolist(),
                fixed_human_forward=np.asarray(job['pose'].work_forward).tolist(),
                original_phase_started=job['phase_started'],
                human_native_keep_T_law='UNCHANGED_EXISTING_HELD_UPDATE_RECOMPUTES_FROM_ACTUAL_EE_AND_BODY',
                no_new_K_retuning_or_grip_reassignment=True,V11_prospective_representative_explicit=True))
        self.require(np.array_equal(contacts,job['human_bar_home_original_contacts']),
            'Original body contacts changed after C2 binding')
        self.require(np.array_equal(np.asarray(frame['body_from_mesh_rows']),
            np.asarray(job['human_bar_home_C2_binding']['actual_body_from_mesh'])),
            'Original body-from-mesh frame changed after C2 binding')
        return super()._advance_human_bar_release(job,now)

    def native_terminal(self):
        evidence=super().native_terminal()
        w=self.w;frame,digest=self._bar_C2_current_context()
        canonical=super()._destination_body(dict(key='barbell',target='barbell_storage'))
        orientation=bar_home_orientation_membership(w.matrix_rows(canonical),
            w.matrix_rows(w.items['barbell'].transformation),frame['body_from_mesh_rows'],digest)
        orientation['retained_runtime_frame_flags']={name:frame.get(name)for name in
            ('operational_mapping_verified','frame_verified','FRAME_BOUND','anchor_ready','native_authority',
             'semantic_anchor_validated','physical_contact_validated')}
        row=evidence['objects']['barbell'];old_position=bool(row['at_final_target'])
        row.update(position_at_final_target_before_C2=old_position,orientation_membership=orientation,
            at_final_target=bool(old_position and orientation['at_physical_goal_orientation']))
        evidence['current_geometry_and_ownership_pass']=bool(evidence['current_geometry_and_ownership_pass']and
            orientation['at_physical_goal_orientation'])
        evidence['current_native_terminal_pass']=bool(evidence['current_geometry_and_ownership_pass']and evidence['workflow_terminal'])
        evidence['pass_current']=bool(self.flow.current_terminal(evidence))if self.flow.terminal()else False
        evidence['physical_goal_protocol']='V11_SHARED_FIXED_MESH_C2_ORIENTATION_GATE_ADDED'
        if evidence['workflow_terminal']and not orientation['at_physical_goal_orientation']:
            w.write('bar_home_C2_backend_terminal_violation_v11.json',evidence)
            self.require(False,'UNSCORED_NATIVE_BAR_HOME_C2_ORIENTATION_BACKEND_VIOLATION')
        return evidence


class ExerciseSessionRuntimeV11(_SingleBoundHumanBarHome,ExerciseSessionRuntimeV10):
    pass


class ExerciseSessionQwenV11(_SingleBoundHumanBarHome,ExerciseSessionQwenV10):
    pass


class ExerciseSessionCoverageReferenceV11(_SingleBoundHumanBarHome,ExerciseSessionCoverageReferenceV10):
    pass
