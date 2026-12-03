"""Separate bilateral bar rotation from destination translation.

The original canonical body goals, measured contact anchors, posture profile,
native fitter, held update/sweep, and vertical lowering remain authoritative.
An added .8-second translation phase makes the nominal release2.4s instead of
1.6s for both reference and model. No actor capability or action priority changes.
"""
import math

from .exercise_motion import quaternion_slerp_xyzw,transform_points
from .exercise_reference_v2 import native_phase_fraction
from .exercise_session_held_placement_v9 import ExerciseSessionRuntimeV9,ExerciseSessionQwenV9


PROFILE='HUMAN_BILATERAL_BAR_ROTATE_THEN_TRANSLATE_RELEASE_V10'
STAGES=('ROTATE_AT_CURRENT_CARRY_XZ','TRANSLATE_CANONICAL_ABOVE','ORIGINAL_VERTICAL_LOWER')
PHASE_SECONDS=.8
CONTROLLED_REFERENCE_PROFILE='CONTROLLED_SCRIPTED_REFERENCE_DEFER_BAR_RETURN_TO_HUMAN'


def human_bar_release_plan(carry_body,canonical_above,canonical_goal):
    """Three fixed stages, preserving the original matrices and above-height."""
    import numpy as np
    values=[np.asarray(v,dtype=float).copy()for v in (carry_body,canonical_above,canonical_goal)]
    if any(v.shape!=(4,4)or not np.isfinite(v).all()for v in values):
        raise ValueError('Finite current and canonical original4x4 body transforms required')
    carry,above,goal=values
    if not np.allclose(above[:3,:3],goal[:3,:3],atol=1e-6)or not np.allclose(
            above[:3,3]-goal[:3,3],[0.,.30,0.],atol=1e-6):
        raise ValueError('Retain exact original canonical above-goal and .30m clearance')
    rotate=above.copy();rotate[[0,2],3]=carry[[0,2],3]
    return dict(profile=PROFILE,current_carry_body=carry.tolist(),rotation_target_body=rotate.tolist(),
        canonical_above_body=above.tolist(),canonical_goal_body=goal.tolist(),
        stage_names=list(STAGES),stage_seconds=[PHASE_SECONDS]*3,
        prior_nominal_release_seconds=1.6,nominal_release_seconds=2.4,added_nominal_native_seconds=.8,
        source_goal_contacts_posture_profile_and_numeric_gates_unchanged=True,
        native_clearance_or_FK_pass=False)


def human_bar_release_phase(plan,stage,elapsed,actual_stage_from=None):
    """Pure phase command; no scene reading, fitting, contact repair or search."""
    if type(stage)is not int or stage not in (0,1,2)or not math.isfinite(float(elapsed)):
        raise ValueError('One declared stage0/1/2 and finite elapsed time required')
    starts=(plan['current_carry_body'],plan['rotation_target_body'],plan['canonical_above_body'])
    ends=(plan['rotation_target_body'],plan['canonical_above_body'],plan['canonical_goal_body'])
    u=native_phase_fraction(float(elapsed),PHASE_SECONDS)
    return dict(stage=stage,stage_name=STAGES[stage],duration_seconds=PHASE_SECONDS,
        from_body=starts[stage]if actual_stage_from is None else actual_stage_from,
        to_body=ends[stage],fraction=u,eased_fraction=u*u*(3.-2.*u),
        body_fraction=.65*u if stage==0 else(.65 if stage==1 else .65+.35*u),
        constant_canonical_rotation=stage==1,use_original_vertical_lower=stage==2)


class _SeparatedHumanBarRelease:
    def _advance_human_bar_release(self,job,now):
        w,np=self.w,self.w.np
        # A pre-existing isolated lower call retains its original behavior.
        if 'bar_release_v10_plan'not in job and job['phase']=='bar_lower_human':
            return super()._advance_human_bar_release(job,now)
        manager=w.grasp(1)
        self.require(manager.is_grasped and int(manager.snap_idx)==int(w.items['barbell'].object_id),
            'Bilateral bar release requires the original current native human grasp')
        contacts=np.asarray(job['actual_contact_body'],dtype=float)
        self.require(contacts.shape==(2,3)and np.isfinite(contacts).all(),
            'Both original measured native bar contacts required')
        if 'bar_release_v10_plan'not in job:
            self.require(job['phase']=='bar_align_human','Begin separated bar release at original alignment phase')
            plan=human_bar_release_plan(w.matrix_rows(job['release_body_from']),
                w.matrix_rows(job['release_body_to']),w.matrix_rows(self._destination_body(job)))
            job.update(bar_release_v10_plan=plan,bar_release_v10_stage=0,
                bar_release_v10_original_contacts=contacts.copy())
            self._write_row('session_human_bar_release_v10_plan.jsonl',dict(tick=w.tick,
                native_seconds=self._clock(),plan=plan,actual_contact_body=contacts.tolist(),
                fixed_human_forward=np.asarray(job['pose'].work_forward).tolist(),
                original_phase_started=job['phase_started'],
                human_native_keep_T_law='UNCHANGED_EXISTING_HELD_UPDATE_RECOMPUTES_FROM_ACTUAL_EE_AND_BODY',
                no_new_K_retuning_or_grip_reassignment=True))
        self.require(np.array_equal(contacts,job['bar_release_v10_original_contacts']),
            'Original bilateral native bar contact identity changed')
        stage=job['bar_release_v10_stage']
        if stage==2:
            # Exact retained interpolation, posture, support and release code.
            return super()._advance_human_bar_release(job,now)
        phase=human_bar_release_phase(job['bar_release_v10_plan'],stage,now-job['phase_started'],
            w.matrix_rows(job['release_body_from']))
        left=w.native_matrix(phase['from_body']);right=w.native_matrix(phase['to_body'])
        qa=w.mn.Quaternion.from_matrix(left.rotation());qb=w.mn.Quaternion.from_matrix(right.rotation())
        if phase['constant_canonical_rotation']:
            q=qb
        else:
            values=quaternion_slerp_xyzw(list(qa.vector)+[qa.scalar],list(qb.vector)+[qb.scalar],phase['eased_fraction'])
            q=w.mn.Quaternion(w.mn.Vector3(values[:3]),values[3])
        v=phase['eased_fraction']
        body=w.mn.Matrix4.from_(q.to_matrix(),left.translation*(1-v)+right.translation*v)
        hands=transform_points(w.matrix_rows(body),contacts)
        self._fit_transport(job,hands,phase['body_fraction'])
        job['held_rotation_override'],job['release_fraction']=q,phase['fraction']
        self.held_update(1,'barbell',job)
        self.event('human_bar_rigid_bilateral_release_sample',phase=job['phase'],
            fraction=phase['fraction'],release_stage=phase['stage_name'],profile=PROFILE,
            intended_body=w.matrix_rows(body),actual_object=w.object_packet('barbell'),
            final_vertical_landing=False,nominal_release_seconds=2.4,added_nominal_native_seconds=.8)
        if phase['fraction']<1.:return
        next_stage=stage+1
        job.update(bar_release_v10_stage=next_stage,phase_started=now,release_fraction=0.,
            release_body_from=w.mn.Matrix4(w.items['barbell'].transformation),
            release_body_to=w.native_matrix(job['bar_release_v10_plan'][
                'canonical_above_body'if next_stage==1 else'canonical_goal_body']))
        if next_stage==2:job['phase']='bar_lower_human'
        self.event('human_bar_release_v10_stage_transition',from_stage=STAGES[stage],to_stage=STAGES[next_stage],
            native_seconds=self._clock(),actual_from_body=w.matrix_rows(job['release_body_from']),
            original_bilateral_contacts=contacts.tolist(),existing_native_held_update_unchanged=True)


class ExerciseSessionRuntimeV10(_SeparatedHumanBarRelease,ExerciseSessionRuntimeV9):
    pass


class ExerciseSessionQwenV10(_SeparatedHumanBarRelease,ExerciseSessionQwenV9):
    pass


class ExerciseSessionCoverageReferenceV10(ExerciseSessionRuntimeV10):
    """One reference action sequence, not an environment/model capability mask.

    The default RuntimeV10 and QwenV10 remain unchanged. The human keeps its
    original current-choice ordering/fallback and may return the released bar.
    """
    def _ordered_transport_choices(self,actor):
        choices=super()._ordered_transport_choices(actor)
        if actor!='robot':return choices
        return [command for command in choices if command!='RETURN_ITEM barbell']

    def run_session(self):
        result=super().run_session()
        returns=[dict(row)for row in self._completed_human_transports
            if row.get('action')=='RETURN_ITEM'and row.get('object_id')=='barbell'and row.get('target')=='barbell_storage']
        windows=[]
        for completed in returns:
            attempts=[row for row in self.w.events if row['event']=='human_action_attempt'and
                row.get('action')=='RETURN_ITEM'and row.get('object_id')=='barbell'and
                row.get('target')=='barbell_storage'and row['tick']<=completed['tick']]
            if not attempts:continue
            start=max(row['tick']for row in attempts)
            observed=[row for row in self.w.events if start<=row['tick']<=completed['tick']]
            transitions=[dict(row)for row in observed if row['event']=='human_bar_release_v10_stage_transition']
            landings=[dict(row)for row in observed if row['event']=='human_bar_rigid_bilateral_release_sample'and
                row.get('phase')=='bar_lower_human'and row.get('fraction')==1. and row.get('final_vertical_landing')is True]
            covered=bool(any(row.get('from_stage')==STAGES[0]and row.get('to_stage')==STAGES[1]for row in transitions)and
                any(row.get('from_stage')==STAGES[1]and row.get('to_stage')==STAGES[2]for row in transitions)and landings)
            windows.append(dict(actual_attempt_tick=start,actual_completed_transport=completed,
                actual_v10_human_bar_stage_transitions=transitions,
                actual_final_vertical_landing_samples=landings,covered=covered))
        covered=any(row['covered']for row in windows)
        evidence=dict(reference_controller=CONTROLLED_REFERENCE_PROFILE,
            controlled_reference_human_bar_return_covered=covered,
            actual_completed_human_bar_returns=returns,actual_return_attempt_to_completion_coverage=windows,
            reference_choice_filter_only='Exclude RETURN_ITEM barbell from robot scripted choices only',
            environment_capabilities_public_actions_model_inputs_and_human_policy_unchanged=True,
            optimal_GT_or_unchanged_default_reference_policy=False)
        self.w.write('controlled_reference_human_bar_return_coverage.json',evidence)
        self.require(covered,'Controlled reference did not complete the new human bar return branch')
        result.update(evidence)
        return result

    run=run_session
