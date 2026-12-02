"""Deadlift-only elbow targets consistent with the unchanged hand commands.

V5 parent-aware body commands and its native solver/weights/gates are inherited.
The source-relative upper arm now chooses an elbow bend plane only. Within
nominal two-link reach the elbow satisfies both native segment lengths. Beyond
nominal maximum reach a declared fully extended upper-arm soft hint is used;
the unchanged actual FK gates still decide whether the pose is acceptable.
"""
import math

from .exercise_session_motion_v2 import _array,SHOULDER_POSITION_TOLERANCE_M
from .exercise_session_motion_v5 import NativeSessionRetargetV5,relative_chest_anatomy_targets

PROFILE='DEADLIFT_ENDPOINT_CONSISTENT_NATIVE_ELBOW_V6'
UNCHANGED_HAND_TOLERANCE_M=.065
STRAIGHT_GEOMETRY_EPSILON_M=1e-6


def deadlift_elbow_targets(anatomy,initial_hands,body,hands,source_bend_plane_hints,forward):
    """Keep original hands/body; return elbow commands plus honest diagnostics."""
    import numpy as np
    values=_array(hands,(2,3),'unchanged deadlift hands')
    rest=_array(initial_hands,(2,3),'actual admitted hands')
    hints=_array(source_bend_plane_hints,(2,3),'source upper-arm plane hints')
    before=values.copy()
    shoulders,_=relative_chest_anatomy_targets(anatomy,body,forward)
    elbows=[];rows=[]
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
        if distance<=minimum+STRAIGHT_GEOMETRY_EPSILON_M:
            raise ValueError('UNSUPPORTED_NEAR_FOLDED_DEADLIFT_TARGET: nominal hand/shoulder distance is at or below the folded-arm radius')
        miss=max(0.,distance-maximum)
        if miss>SHOULDER_POSITION_TOLERANCE_M+UNCHANGED_HAND_TOLERANCE_M+1e-12:
            raise ValueError('Original deadlift hand command exceeds unchanged shoulder+hand error envelope')
        line=delta/distance
        bend=hints[index]-shoulder
        bend=bend-line*float(np.dot(bend,line))
        bend_norm=float(np.linalg.norm(bend))
        if distance>=maximum:
            elbow=shoulder+line*upper
            mode='MAXIMUM_NATIVE_UPPER_EXTENSION_SOFT_POSTURE_HINT'
            height=0.;both_links_exact=distance==maximum
        else:
            along=(upper*upper-lower*lower+distance*distance)/(2.*distance)
            height=math.sqrt(max(0.,upper*upper-along*along))
            if height<=STRAIGHT_GEOMETRY_EPSILON_M:
                elbow=shoulder+line*upper
                mode='NEAR_STRAIGHT_NATIVE_UPPER_EXTENSION_POSTURE_HINT'
                both_links_exact=False
            else:
                if bend_norm<1e-10:
                    raise ValueError('UNSUPPORTED_DEADLIFT_BEND_PLANE: nonstraight exact two-link pose has no source bend-plane direction')
                elbow=shoulder+line*along+(bend/bend_norm)*height
                mode='EXACT_TWO_LINK_SOURCE_BEND_PLANE_POSTURE_HINT'
                both_links_exact=True
        elbows.append(elbow)
        rows.append(dict(side=side,mode=mode,native_upper_m=upper,
            native_forearm_plus_wrist_to_EE_triangle_bound_m=lower,
            nominal_hand_to_shoulder_m=distance,nominal_minimum_m=minimum,nominal_maximum_m=maximum,
            nominal_maximum_reach_miss_m=miss,source_hint_projected_plane_norm_m=bend_norm,
            elbow_height_above_shoulder_hand_line_m=height,
            target_upper_bone_error_m=abs(float(np.linalg.norm(elbow-shoulder))-upper),
            target_forearm_to_original_hand_error_m=abs(float(np.linalg.norm(values[index]-elbow))-lower),
            both_nominal_arm_links_exact=both_links_exact,
            unchanged_hand_tolerance_m=UNCHANGED_HAND_TOLERANCE_M,
            unchanged_shoulder_tolerance_m=SHOULDER_POSITION_TOLERANCE_M,
            actual_FK_or_grasp_success_verified=False))
    if not np.array_equal(before,values):raise RuntimeError('Elbow target construction modified the original deadlift hand command')
    return np.asarray(elbows),rows


class NativeSessionRetargetV6(NativeSessionRetargetV5):
    """Deadlift source elbow-only revision; other body/work logic stays V5."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.profile=PROFILE
        self.native_metadata.update(motion_profile=PROFILE,
            source_elbow_posture='ENDPOINT_CONSISTENT_TWO_LINK_OR_MAXIMUM_UPPER_EXTENSION_SOURCE_HINT_SELECTS_BEND_PLANE_ONLY',
            v5_parent_aware_body_and_original_hand_bar_time_unchanged=True,
            original_solver_weights_and_all_numeric_gates_unchanged=True)

    def _targets(self,sample):
        body=super()._targets(sample)
        original_hands=body['hands']
        hints=body['source_elbow_targets']
        elbows,diagnostic=deadlift_elbow_targets(self.anatomy,self.initial_hands,body,original_hands,hints,self.work_forward)
        body['source_elbow_targets']=elbows
        body['_v6_elbow_target_diagnostics']=diagnostic
        if body['hands']is not original_hands:raise RuntimeError('Original deadlift hand target identity changed')
        return body

    def _fit_target_bundle(self,hands,body,*,elbow_targets=None,strict=True,label=None):
        diagnostic=body.get('_v6_elbow_target_diagnostics')
        fit_body={k:v for k,v in body.items()if k!='_v6_elbow_target_diagnostics'}
        row=super()._fit_target_bundle(hands,fit_body,elbow_targets=elbow_targets,strict=False,label=label)
        row['motion_profile']=PROFILE
        if diagnostic is not None:
            row['source_relative_native_upper_arm_postural_target']=False
            row['deadlift_source_hint_selects_bend_plane_only']=True
            row['deadlift_elbow_target_diagnostics']=diagnostic
        if strict and not row['native_pose_verified']:
            raise RuntimeError('Deadlift endpoint-consistent native pose gate failed: '+str(label))
        return row

    def fit(self,index,*,strict=True):
        row=super().fit(index,strict=strict)
        row['motion_profile']=PROFILE;row['pose_contract']=PROFILE
        return row
