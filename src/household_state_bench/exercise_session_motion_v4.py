"""V4 rest-relative native body and orientation commands; prior runs untouched.

All source motion timestamps, hand trajectories, weights, solver and gates
remain. Only target construction now retains the actual initial native anatomy
and transports the calibrated chest/head facing by the same relative bend.
"""
import math

from .exercise_motion import NativeDeadliftRetarget,torso_segment_alignment
from .exercise_session_motion_v2 import (
    NativeSessionRetargetV2,_array,_unit,work_frame,_elbow,
    shoulder_twist_audit,head_facing_audit,
    SHOULDER_POSITION_TOLERANCE_M,ELBOW_POSITION_TOLERANCE_M,
)
from .exercise_session_motion_v3 import NativeSessionRetargetV3

PROFILE='EXERCISE_SESSION_REST_RELATIVE_NATIVE_ANATOMY_V4'


def relative_direction_rotation(initial_direction,current_direction):
    """Shortest proper command rotation, identity for an unchanged direction.

    This rotates source commands, never a measured native matrix. Opposite
    source directions have no unique shortest bend and are rejected.
    """
    import numpy as np
    a=_unit(initial_direction,'initial source segment')
    b=_unit(current_direction,'current source segment')
    cosine=float(np.clip(np.dot(a,b),-1.,1.))
    if cosine < -1.+1e-8:raise ValueError('Antipodal source bend is ambiguous')
    v=np.cross(a,b)
    skew=np.asarray([[0.,-v[2],v[1]],[v[2],0.,-v[0]],[-v[1],v[0],0.]])
    return np.eye(3)+skew+(skew@skew)/(1.+cosine)


def source_relative_body_targets(initial_native,source_initial,source_current,pelvis_target,scene_rotation):
    """Apply source rest->current rotations to full actual native bone vectors."""
    import numpy as np
    r=_array(scene_rotation,(3,3),'scene rotation')
    if not np.allclose(r.T@r,np.eye(3),atol=1e-6)or abs(float(np.linalg.det(r))-1.)>1e-6:
        raise ValueError('Proper scene command rotation required')
    initial_pelvis=_array(initial_native['pelvis'],(3,),'initial pelvis')
    target=_array(pelvis_target,(3,),'target pelvis')
    out={'pelvis':target.copy()}
    prev_native,prev_source='pelvis','pelvis'
    for name,key in (('spine3','chest'),('neck','neck'),('head','head')):
        initial_source=_array(source_initial[key],(3,),key)-_array(source_initial[prev_source],(3,),prev_source)
        current_source=_array(source_current[key],(3,),key)-_array(source_current[prev_source],(3,),prev_source)
        relative=r@relative_direction_rotation(initial_source,current_source)@r.T
        native_segment=_array(initial_native[name],(3,),name)-_array(initial_native[prev_native],(3,),prev_native)
        out[name]=out[prev_native]+relative@native_segment
        prev_native,prev_source=name,key
    delta=target-initial_pelvis
    for side in ('left','right'):
        hip,knee=side+'_hip',side+'_knee'
        source_a=_array(source_initial[knee],(3,),knee)-_array(source_initial[hip],(3,),hip)
        source_b=_array(source_current[knee],(3,),knee)-_array(source_current[hip],(3,),hip)
        relative=r@relative_direction_rotation(source_a,source_b)@r.T
        out[knee]=_array(initial_native[hip],(3,),hip)+delta+relative@(
            _array(initial_native[knee],(3,),knee)-_array(initial_native[hip],(3,),hip))
    return out


def _segment_basis(points,lower,upper,forward):
    import numpy as np
    up=_unit(_array(points[upper],(3,),upper)-_array(points[lower],(3,),lower),'anatomical segment')
    lateral=work_frame(forward)['right']
    right=_unit(lateral-up*float(np.dot(lateral,up)),'anatomical lateral')
    face=_unit(np.cross(up,right),'anatomical forward')
    return np.column_stack([face,up,right])


def relative_segment_frame(initial_native,targets,lower,upper,forward):
    """Transport known initial facing with the initial->target anatomical bend."""
    import numpy as np
    b0=_segment_basis(initial_native,lower,upper,forward)
    bt=_segment_basis(targets,lower,upper,forward)
    rotation=bt@b0.T
    initial_facing=work_frame(forward)
    return rotation,{k:rotation@initial_facing[k]for k in ('forward','up','right')}


def relative_chest_anatomy_targets(initial_native,targets,forward):
    """Collars/shoulders and chest marker share the actual spine3->neck bend."""
    rotation,frame=relative_segment_frame(initial_native,targets,'spine3','neck',forward)
    original=_array(initial_native['spine3'],(3,),'initial spine3')
    chest=_array(targets['spine3'],(3,),'target spine3')
    out={name:chest+rotation@(_array(initial_native[name],(3,),name)-original)
         for name in ('left_collar','right_collar','left_shoulder','right_shoulder')}
    return out,frame


def relative_head_marker_frame(initial_native,targets,forward):
    return relative_segment_frame(initial_native,targets,'neck','head',forward)[1]


def work_body_targets(initial_native,forward,*,pelvis_drop=0.,torso_pitch=0.,head_offset=(0.,0.,0.)):
    """Rest-relative authored work; preserve bone lengths and a neutral stance."""
    import numpy as np
    from .native_family_pose import reachable_knee_target
    drop,pitch=float(pelvis_drop),float(torso_pitch)
    if not math.isfinite(drop)or not 0<=drop<=.35 or not math.isfinite(pitch)or abs(pitch)>math.radians(40.):
        raise ValueError('Bounded explicit pelvis drop and torso pitch required')
    frame=work_frame(forward);axis=frame['right'];c,s=math.cos(-pitch),math.sin(-pitch)
    skew=np.asarray([[0.,-axis[2],axis[1]],[axis[2],0.,-axis[0]],[-axis[1],axis[0],0.]])
    rotation=np.eye(3)+s*skew+(1.-c)*(skew@skew)
    delta=-frame['up']*drop
    out={'pelvis':_array(initial_native['pelvis'],(3,),'pelvis')+delta}
    previous='pelvis'
    for name in ('spine3','neck','head'):
        out[name]=out[previous]+rotation@(_array(initial_native[name],(3,),name)-_array(initial_native[previous],(3,),previous))
        previous=name
    offset=_array(head_offset,(3,),'head offset')
    if float(np.linalg.norm(offset))>1e-10:
        # An authored look/position anchor supplies direction only; retain the
        # actual neck->head length instead of commanding incompatible anatomy.
        anchor=_array(initial_native['head'],(3,),'head')+offset
        length=float(np.linalg.norm(_array(initial_native['head'],(3,),'head')-_array(initial_native['neck'],(3,),'neck')))
        out['head']=out['neck']+_unit(anchor-out['neck'],'authored head anchor direction')*length
    for side in ('left','right'):
        hip,knee,ankle=(side+'_'+part for part in ('hip','knee','ankle'))
        h,k,a=(_array(initial_native[name],(3,),name)for name in (hip,knee,ankle))
        if drop==0.:out[knee]=k.copy();continue
        line=_unit(a-h,'initial leg line')
        bend=k-h-line*float(np.dot(k-h,line))
        if float(np.linalg.norm(bend))<1e-8:bend=frame['forward']
        out[knee]=reachable_knee_target(h+delta,a,float(np.linalg.norm(k-h)),float(np.linalg.norm(a-k)),bend)
    return out


class NativeSessionRetargetV4(NativeSessionRetargetV3):
    """New commands, identical V3 numerical fitting method and acceptance gates."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.profile=PROFILE
        self.native_metadata.update(motion_profile=PROFILE,
            source_body_mapping='SOURCE_INITIAL_TO_CURRENT_RELATIVE_BENDS_ON_FULL_NATIVE_VECTORS',
            chest_and_head_markers='TRANSPORT_INITIAL_KNOWN_FACING_BY_SAME_RELATIVE_ANATOMICAL_FRAME',
            generic_work_neutral_reproduces_actual_initial_anatomy=True,
            original_solver_weights_and_all_numeric_gates_unchanged=True)

    def _targets(self,sample):
        # Preserve original hand targets/paths exactly, replacing only the old
        # body absolute-direction commands.
        original=super()._targets(sample)
        current={key:sample['positions'][self.timeline.names.index(key)]for key in self.timeline.names}
        delta=self.scene[:3,:3]@(current['pelvis']-self.source_pelvis0)
        body=source_relative_body_targets(self.anatomy,self.source0,current,self.pelvis0+delta,self.scene[:3,:3])
        body['hands']=original['hands']
        return body

    def fit(self,index,*,strict=True):
        row=NativeSessionRetargetV2.fit(self,index,strict=strict)
        row['motion_profile']=PROFILE;row['pose_contract']=PROFILE
        return row

    def fit_targets(self,hand_targets,*,pelvis_drop=0.,torso_pitch=0.,head_offset=(0.,0.,0.),elbow_targets=None,strict=True,label=None):
        body=work_body_targets(self.anatomy,self.work_forward,pelvis_drop=pelvis_drop,torso_pitch=torso_pitch,head_offset=head_offset)
        delta=body['pelvis']-self.pelvis0
        self.base=self.mn.Matrix4(self.original[2]);self.base.translation+=self.mn.Vector3(delta);self.apply()
        row=self._fit_target_bundle(hand_targets,body,elbow_targets=elbow_targets,strict=strict,label=label)
        row['head_anchor_scope']='AUTHORING_DIRECTION_WITH_NATIVE_NECK_HEAD_LENGTH_NOT_MEASURED_MOUTH'
        return row

    def _fit_target_bundle(self, hands, body, *, elbow_targets=None, strict=True, label=None):
        import numpy as np
        from .native_family_pose import _link_position, _world_transform, _solve_fk, _feet_geometry
        hands = _array(hands, (2,3), 'hands')
        transverse, frame = relative_chest_anatomy_targets(self.anatomy, body, self.work_forward)
        body = dict(body, **transverse)
        head_frame = relative_head_marker_frame(self.anatomy,body,self.work_forward)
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
