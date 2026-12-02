"""V3 full native transverse anatomy offsets; frozen V2 targets remain intact.

The only numerical fitting change is how commanded collar/shoulder targets
are formed. All weights, solvers, gates and measured readbacks are copied
unchanged from the pinned V2 method. No native measurement is repaired.
"""
import math

from .exercise_motion import torso_segment_alignment
from .exercise_session_motion_v2 import (
    NativeSessionRetargetV2, _array, _unit, work_frame, _elbow,
    head_target_frame, shoulder_twist_audit, head_facing_audit,
    SHOULDER_POSITION_TOLERANCE_M, ELBOW_POSITION_TOLERANCE_M,
)

PROFILE = 'EXERCISE_SESSION_FULL_NATIVE_TRANSVERSE_OFFSETS_V3'
V2_SOURCE_SHA256 = 'b2f20514d0bd2d3a482e01288c4dbdcf2f79f4ec383310ab4841a77dc5b27263'


def _transverse_frame(body, forward):
    import numpy as np
    up = _unit(_array(body['head'],(3,),'head')-_array(body['pelvis'],(3,),'pelvis'),'torso axis')
    lateral = work_frame(forward)['right']
    right = _unit(lateral-up*float(np.dot(lateral,up)),'fixed transverse command')
    face = _unit(np.cross(up,right),'fixed forward command')
    return {'forward':face,'up':up,'right':right}


def full_native_transverse_targets(anatomy, torso_targets, forward):
    """Rigidly carry each full actual anatomical offset into the target frame.

    V2 retained a symmetric span and only a mean centre's along-torso offset.
    V3 preserves each named point's individual forward/up/right offset from
    initial spine3. Neutral command reproduces native asymmetry exactly; a
    bend rotates that existing anatomy without rescaling or averaging it.
    """
    import numpy as np
    original = _transverse_frame(anatomy,forward)
    desired = _transverse_frame(torso_targets,forward)
    b0 = np.column_stack([original[k]for k in ('forward','up','right')])
    bt = np.column_stack([desired[k]for k in ('forward','up','right')])
    command_rotation = bt@b0.T
    if not np.allclose(command_rotation.T@command_rotation,np.eye(3),atol=1e-9)or abs(float(np.linalg.det(command_rotation))-1.)>1e-9:
        raise ValueError('Proper anatomical command frame required')
    initial_chest = _array(anatomy['spine3'],(3,),'initial spine3')
    target_chest = _array(torso_targets['spine3'],(3,),'target spine3')
    targets = {}
    for name in ('left_collar','right_collar','left_shoulder','right_shoulder'):
        offset = _array(anatomy[name],(3,),name)-initial_chest
        targets[name] = target_chest+command_rotation@offset
    return targets,desired


class NativeSessionRetargetV3(NativeSessionRetargetV2):
    """Opt-in mapping replacement with byte-audited V2 solver/gate copy."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.profile=PROFILE
        self.native_metadata.update(motion_profile=PROFILE,
            transverse_target_mapping='FULL_INDIVIDUAL_NATIVE_FORWARD_UP_RIGHT_OFFSETS',
            prior_fitter_source_sha256=V2_SOURCE_SHA256,
            original_solver_weights_and_all_numeric_gates_unchanged=True)

    def fit(self,index,*,strict=True):
        row=super().fit(index,strict=strict)
        row['motion_profile']=PROFILE;row['pose_contract']=PROFILE
        return row

    def _fit_target_bundle(self, hands, body, *, elbow_targets=None, strict=True, label=None):
        import numpy as np
        from .native_family_pose import _link_position, _world_transform, _solve_fk, _feet_geometry
        hands = _array(hands, (2,3), 'hands')
        transverse, frame = full_native_transverse_targets(self.anatomy, body, self.work_forward)
        body = dict(body, **transverse)
        head_frame = head_target_frame(body,self.work_forward)
        marker_frames = {'spine3':frame,'head':head_frame}
        if elbow_targets is None:
            elbow_targets = []
            for i, side in enumerate(('left','right')):
                upper = float(np.linalg.norm(self.initial[side+'_elbow']-self.initial[side+'_shoulder']))
                lower = (float(np.linalg.norm(self.initial[side+'_wrist']-self.initial[side+'_elbow'])) +
                         float(np.linalg.norm(self.initial_hands[i]-self.initial[side+'_wrist'])))
                hint = -frame['up'] + frame['right'] * (-.35 if i==0 else .35) - frame['forward']*.15
                elbow_targets.append(_elbow(body[side+'_shoulder'], hands[i], upper, lower, hint))
        elbows = _array(elbow_targets,(2,3),'elbows')
        centre_names = ('left_knee','right_knee','spine3','neck','head')
        transverse_names = ('left_collar','right_collar','left_shoulder','right_shoulder')
        def marker():
            values=[]
            for name, axes in self._marker_local.items():
                transform=_world_transform(self.human.sim_obj.get_link_scene_node(self.names[name]))
                for axis in ('right','forward'):
                    values.extend(np.asarray(transform.transform_vector(self.mn.Vector3(axes[axis])),dtype=float)*.35)
            return values
        def measured():
            feet=[_link_position(self.human,self.names[x])for x in ('left_ankle','right_ankle','left_foot','right_foot')]
            values=[np.asarray(feet).reshape(-1)*self.objective_weights['feet'],
                    np.asarray([_link_position(self.human,self.names[x])for x in centre_names]).reshape(-1)*self.objective_weights['body'],
                    np.asarray([_link_position(self.human,self.names[x])for x in transverse_names]).reshape(-1)*3.,
                    np.asarray([_link_position(self.human,self.names[x])for x in ('left_elbow','right_elbow')]).reshape(-1)*1.5,
                    np.asarray([self.human.ee_transform(i).translation for i in (0,1)]).reshape(-1)*4.,
                    np.asarray(marker())]
            return np.concatenate(values)
        desired_marker=[]
        for name in self._marker_local:
            for axis in ('right','forward'):desired_marker.extend(marker_frames[name][axis]*.35)
        desired=np.r_[np.asarray(self.initial_feet).reshape(-1)*self.objective_weights['feet'],
                      np.asarray([body[x]for x in centre_names]).reshape(-1)*self.objective_weights['body'],
                      np.asarray([body[x]for x in transverse_names]).reshape(-1)*3.,
                      elbows.reshape(-1)*1.5,hands.reshape(-1)*4.,desired_marker]
        fit=_solve_fk(self,self.groups,measured,desired,iterations=self.iterations,tolerance=.015)
        quaternions=np.asarray(self.joints).reshape(-1,4)
        quaternions[np.sum(quaternions*self.previous_quaternions,axis=1)<0]*=-1
        self.joints=quaternions.reshape(-1).tolist();self.apply();self.previous_quaternions=quaternions.copy()
        actual_feet=[_link_position(self.human,self.names[x])for x in ('left_ankle','right_ankle','left_foot','right_foot')]
        drift=max(float(np.linalg.norm(a-b))for a,b in zip(actual_feet,self.initial_feet))
        actual_hands=np.asarray([self.human.ee_transform(i).translation for i in (0,1)])
        hand_errors=np.linalg.norm(actual_hands-hands,axis=1)
        geometry=_feet_geometry(self.human,self.names,self.urdf_geometry)
        sole=min((float(x['min_world'][1])for x in geometry),default=float('-inf'))
        feet_ok=drift<=self.feet_tolerance and self.floor_y-.015<=sole<=self.floor_y+.08
        actual_body={x:_link_position(self.human,self.names[x])for x in centre_names+transverse_names}
        actual_body['pelvis']=(_link_position(self.human,self.names['left_hip'])+_link_position(self.human,self.names['right_hip']))/2
        alignment=torso_segment_alignment(actual_body,body)
        body_errors={x:float(np.linalg.norm(actual_body[x]-body[x]))for x in centre_names+transverse_names}
        twist=shoulder_twist_audit(actual_body['left_shoulder'],actual_body['right_shoulder'],frame)
        head_transform=_world_transform(self.human.sim_obj.get_link_scene_node(self.names['head']))
        head_readback={axis:np.asarray(head_transform.transform_vector(self.mn.Vector3(self._marker_local['head'][axis])),dtype=float)
                       for axis in ('forward','right')}
        head_facing=head_facing_audit(head_readback['forward'],head_readback['right'],head_frame)
        actual_elbows=np.asarray([_link_position(self.human,self.names[x])for x in ('left_elbow','right_elbow')])
        elbow_errors=np.linalg.norm(actual_elbows-elbows,axis=1)
        body_ok=(alignment['pelvis->head']>=math.cos(math.radians(45.))and
                 max(body_errors[x]for x in ('left_knee','right_knee'))<=.18)
        transverse_ok=(twist['verified']and max(body_errors[x]for x in transverse_names)<=SHOULDER_POSITION_TOLERANCE_M)
        elbows_ok=max(elbow_errors)<=ELBOW_POSITION_TOLERANCE_M
        row=dict(motion_profile=PROFILE,label=label,work_hand_targets_world=hands.tolist(),
                 actual_hands_world=actual_hands.tolist(),hand_errors_m=hand_errors.tolist(),
                 foot_anchor_max_drift_m=drift,foot_visual_min_y=sole,floor_y=self.floor_y,
                 feet_verified=bool(feet_ok),body_target_errors_m=body_errors,
                 body_targets_world={k:np.asarray(v).tolist()for k,v in body.items()},
                 actual_body_links_world={k:np.asarray(v).tolist()for k,v in actual_body.items()},
                 torso_segment_cosines=alignment,transverse_frame={k:v.tolist()for k,v in frame.items()},
                 shoulder_twist=twist,elbow_targets_world=elbows.tolist(),actual_elbows_world=actual_elbows.tolist(),
                 head_target_frame={k:v.tolist()for k,v in head_frame.items()},head_facing=head_facing,
                 elbow_errors_m=elbow_errors.tolist(),transverse_pose_verified=bool(transverse_ok),
                 elbows_verified=bool(elbows_ok),native_joint_positions=list(self.joints),
                 native_pose_verified=bool(feet_ok and body_ok and max(hand_errors)<=self.hand_tolerance and transverse_ok and elbows_ok and head_facing['verified']),
                 solver=fit,original_hand_tolerance_m=self.hand_tolerance,original_feet_tolerance_m=self.feet_tolerance,
                 force_contact_or_biomechanics_validated=False,measured_pose_corrected=False)
        if strict and not row['native_pose_verified']:
            raise RuntimeError('Session fixed-frame native pose gate failed: '+str(label))
        return row
