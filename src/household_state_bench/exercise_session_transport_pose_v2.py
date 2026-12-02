"""Declared human transport posture targets; no native execution or hand repair.

Both partners keep transport capabilities. This module only supplies the human
FK posture while the existing robot primitive keeps its own actual arm path.
The caller smooths its control fraction once. ``fraction`` here is that already
eased body-command fraction, and is never eased a second time.
"""
import math

from .exercise_session_motion_v2 import (
    _array,_elbow,work_frame,SHOULDER_POSITION_TOLERANCE_M,
)
from .exercise_session_motion_v5 import work_body_targets,relative_chest_anatomy_targets

PROFILE='HUMAN_TRANSPORT_NATIVE_PARENT_POSTURE_V2'
UNCHANGED_HAND_TOLERANCE_M=.065
SOURCE_PHASES=('reach_grasp','recover_source')
TARGET_PHASES=('lower_release','retract_empty','bar_align_human','bar_lower_human',
    'basket_raise_clear','basket_align_above','basket_vertical_lower')


def transport_zone_for_phase(phase,source,target):
    """Use the actual source during pickup/recovery and target during release."""
    if phase in SOURCE_PHASES:return source
    if phase in TARGET_PHASES:return target
    raise ValueError('No declared human transport body profile for phase '+str(phase))


def transport_profile(key,zone):
    if not isinstance(key,str)or not key or not isinstance(zone,str)or not zone:
        raise ValueError('Explicit current object and zone required')
    floor_bar=key=='barbell'and zone=='deadlift_station'
    return dict(profile=PROFILE,selection='FLOOR_BAR_DECLARED_CROUCH'if floor_bar else'DEFAULT_DECLARED_REACH',
        pelvis_drop_m=.35 if floor_bar else .24,
        torso_pitch_radians=math.radians(40. if floor_bar else 30.),
        target_values_are_commands_not_current_FK_evidence=True)


def transport_pose_targets(anatomy,initial_hands,forward,hands,*,key,zone,fraction):
    """Prepare finite elbow postural hints without moving either hand target.

    Exact two-link hints apply within the nominal sphere. Beyond its maximum,
    a fully extended actual native upper bone points at the original hand
    command. It is a soft postural target, never geometric or native success.
    Commands beyond the sum of the *unchanged* shoulder .055m and hand .065m
    acceptance envelopes are rejected before fitting. All accepted proposals
    still require the unchanged V5 native FK/hand/feet/head/shoulder gates.
    Too-close commands below the minimum radius are explicitly unsupported;
    an extended arm toward such a hand would be the wrong folded-arm posture.
    """
    import numpy as np
    amount=float(fraction)
    if not math.isfinite(amount)or not 0.<=amount<=1.:
        raise ValueError('Already-eased finite transport fraction in [0,1] required')
    values=_array(hands,(2,3),'original transport hand commands')
    rest=_array(initial_hands,(2,3),'actual admitted initial hands')
    before=values.copy()
    profile=transport_profile(key,zone)
    drop=profile['pelvis_drop_m']*amount;pitch=profile['torso_pitch_radians']*amount
    body=work_body_targets(anatomy,forward,pelvis_drop=drop,torso_pitch=pitch)
    shoulders,frame=relative_chest_anatomy_targets(anatomy,body,forward)
    elbows=[];diagnostic=[]
    envelope=SHOULDER_POSITION_TOLERANCE_M+UNCHANGED_HAND_TOLERANCE_M
    for index,side in enumerate(('left','right')):
        shoulder=shoulders[side+'_shoulder']
        upper=float(np.linalg.norm(_array(anatomy[side+'_elbow'],(3,),'actual elbow')-
            _array(anatomy[side+'_shoulder'],(3,),'actual shoulder')))
        lower=float(np.linalg.norm(_array(anatomy[side+'_wrist'],(3,),'actual wrist')-
            _array(anatomy[side+'_elbow'],(3,),'actual elbow'))+
            np.linalg.norm(rest[index]-_array(anatomy[side+'_wrist'],(3,),'actual wrist')))
        if upper<=0. or lower<=0.:raise ValueError('Positive actual native arm lengths required')
        delta=values[index]-shoulder;distance=float(np.linalg.norm(delta))
        minimum,maximum=abs(upper-lower),upper+lower
        if distance<1e-8:raise ValueError('Hand coincides with nominal shoulder; explicit posture direction is undefined')
        miss=max(minimum-distance,distance-maximum,0.)
        if miss>envelope+1e-12:
            raise ValueError('Original '+side+' hand command exceeds unchanged shoulder+hand error envelope')
        if distance<minimum-1e-6:
            raise ValueError('UNSUPPORTED_NEAR_FOLDED_TRANSPORT_TARGET: original '+side+' hand is below the nominal native minimum radius')
        nominal=minimum-1e-6<=distance<=maximum+1e-6
        if nominal:
            hint=-frame['up']+frame['right']*(-.35 if index==0 else .35)-frame['forward']*.15
            elbow=_elbow(shoulder,values[index],upper,lower,hint)
            mode='EXACT_TWO_LINK_POSTURAL_HINT'
        else:
            elbow=shoulder+(delta/distance)*upper
            mode='NATIVE_UPPER_BONE_FULL_EXTENSION_SOFT_HINT'
        elbows.append(elbow)
        diagnostic.append(dict(side=side,nominal_target_shoulder_world=shoulder.tolist(),
            original_hand_target_world=values[index].tolist(),native_upper_m=upper,
            native_forearm_plus_wrist_to_EE_triangle_bound_m=lower,
            nominal_minimum_reach_m=minimum,nominal_maximum_reach_m=maximum,
            nominal_shoulder_to_hand_m=distance,nominal_exact_reach=nominal,
            nominal_sphere_miss_m=miss,posture_hint=mode,
            unchanged_shoulder_tolerance_m=SHOULDER_POSITION_TOLERANCE_M,
            unchanged_hand_tolerance_m=UNCHANGED_HAND_TOLERANCE_M,
            proposal_inside_necessary_error_envelope=True,
            native_FK_geometry_contact_or_success_verified=False))
    if not np.array_equal(before,values):raise RuntimeError('Transport posture changed a supplied hand command')
    return dict(profile=profile,body=body,elbow_targets=np.asarray(elbows),diagnostic=diagnostic,
        original_hands=hands,pelvis_drop_m=drop,torso_pitch_radians=pitch,
        already_eased_fraction=amount,hand_target_input_identity_preserved=True,
        hand_target_values_preserved=True,native_pose_verified=False)
