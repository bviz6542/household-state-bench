"""Parent-aware torso target construction on the unchanged native V4 fitter.

The spine1 joint origin belongs to the fixed pelvis/root transform. Rotating
its offset around the hip midpoint asks for an impossible native chain. V5
rotates only edges whose parent spherical joint can actually rotate them.
Historical V2--V4 motion, failures, solver and numerical gates stay unchanged.
"""
import math

from .exercise_motion import NativeDeadliftRetarget
from .exercise_session_motion_v2 import NativeSessionRetargetV2,_array,_unit,work_frame
from .exercise_session_motion_v4 import (
    NativeSessionRetargetV4,relative_direction_rotation,
    relative_chest_anatomy_targets,
    work_body_targets as previous_work_body_targets,
)

PROFILE='EXERCISE_SESSION_PARENT_AWARE_NATIVE_TORSO_V5'


def native_parent_torso_targets(initial_native,pelvis_target,spine_rotation,neck_rotation,head_rotation):
    """URDF pelvis->spine1 fixed origin, then individually rotatable edges.

    Rotations are authored proper command rotations in world coordinates;
    nothing projects/normalizes an observed native joint/link matrix.
    """
    import numpy as np
    rotations=[]
    for value in (spine_rotation,neck_rotation,head_rotation):
        r=_array(value,(3,3),'authored parent-edge rotation')
        if not np.allclose(r.T@r,np.eye(3),atol=1e-7)or abs(float(np.linalg.det(r))-1.)>1e-7:
            raise ValueError('Proper parent-edge command rotations required')
        rotations.append(r)
    target=_array(pelvis_target,(3,),'pelvis target')
    delta=target-_array(initial_native['pelvis'],(3,),'initial pelvis')
    out={'pelvis':target,'spine1':_array(initial_native['spine1'],(3,),'initial spine1')+delta}
    for lower,upper,rotation in (
        ('spine1','spine2',rotations[0]),('spine2','spine3',rotations[0]),
        ('spine3','neck',rotations[1]),('neck','head',rotations[2]),
    ):
        out[upper]=out[lower]+rotation@(
            _array(initial_native[upper],(3,),upper)-_array(initial_native[lower],(3,),lower))
    return out


def source_relative_body_targets(initial_native,source_initial,source_current,pelvis_target,scene_rotation):
    """Original source bends command the actual native parent edge chain."""
    import numpy as np
    r=_array(scene_rotation,(3,3),'scene command rotation')
    if not np.allclose(r.T@r,np.eye(3),atol=1e-7)or abs(float(np.linalg.det(r))-1.)>1e-7:
        raise ValueError('Proper scene command rotation required')
    bends=[]
    for lower,upper in (('pelvis','chest'),('chest','neck'),('neck','head')):
        initial=_array(source_initial[upper],(3,),upper)-_array(source_initial[lower],(3,),lower)
        current=_array(source_current[upper],(3,),upper)-_array(source_current[lower],(3,),lower)
        bends.append(r@relative_direction_rotation(initial,current)@r.T)
    out=native_parent_torso_targets(initial_native,pelvis_target,*bends)
    delta=out['pelvis']-_array(initial_native['pelvis'],(3,),'pelvis')
    for side in ('left','right'):
        hip,knee=side+'_hip',side+'_knee'
        a=_array(source_initial[knee],(3,),knee)-_array(source_initial[hip],(3,),hip)
        b=_array(source_current[knee],(3,),knee)-_array(source_current[hip],(3,),hip)
        rotation=r@relative_direction_rotation(a,b)@r.T
        out[knee]=_array(initial_native[hip],(3,),hip)+delta+rotation@(
            _array(initial_native[knee],(3,),knee)-_array(initial_native[hip],(3,),hip))
    return out


def source_relative_elbow_targets(initial_native,source_initial,source_current,body,scene_rotation,forward):
    """A physical-length native upper-arm postural target, not hand repair.

    Fixed original hand targets can lie outside the *nominal commanded*
    shoulder's exact two-link sphere while final unchanged FK tolerances admit
    a valid pose. Do not reject that pose before solving. The elbow command is
    instead the source-relative upper-arm bend on the actual native upper bone.
    """
    import numpy as np
    r=_array(scene_rotation,(3,3),'scene rotation')
    shoulders,_=relative_chest_anatomy_targets(initial_native,body,forward)
    targets=[]
    for side in ('left','right'):
        shoulder,elbow=side+'_shoulder',side+'_elbow'
        a=_array(source_initial[elbow],(3,),elbow)-_array(source_initial[shoulder],(3,),shoulder)
        b=_array(source_current[elbow],(3,),elbow)-_array(source_current[shoulder],(3,),shoulder)
        rotation=r@relative_direction_rotation(a,b)@r.T
        targets.append(shoulders[shoulder]+rotation@(
            _array(initial_native[elbow],(3,),elbow)-_array(initial_native[shoulder],(3,),shoulder)))
    return np.asarray(targets)


def work_body_targets(initial_native,forward,*,pelvis_drop=0.,torso_pitch=0.,head_offset=(0.,0.,0.)):
    """Same V4 work commands and knees, now bending at native spine1 origin."""
    import numpy as np
    # Reuse the exact validation, neutral/drop-continuous knees and command
    # caps from V4. Its aggregate torso output is intentionally not retained.
    previous=previous_work_body_targets(initial_native,forward,pelvis_drop=pelvis_drop,
        torso_pitch=torso_pitch,head_offset=(0.,0.,0.))
    axis=work_frame(forward)['right'];c,s=math.cos(-float(torso_pitch)),math.sin(-float(torso_pitch))
    skew=np.asarray([[0.,-axis[2],axis[1]],[axis[2],0.,-axis[0]],[-axis[1],axis[0],0.]])
    rotation=np.eye(3)+s*skew+(1.-c)*(skew@skew)
    out=native_parent_torso_targets(initial_native,previous['pelvis'],rotation,rotation,rotation)
    for key in ('left_knee','right_knee'):out[key]=previous[key]
    offset=_array(head_offset,(3,),'head offset')
    if float(np.linalg.norm(offset))>1e-10:
        anchor=_array(initial_native['head'],(3,),'head')+offset
        length=float(np.linalg.norm(_array(initial_native['head'],(3,),'head')-_array(initial_native['neck'],(3,),'neck')))
        out['head']=out['neck']+_unit(anchor-out['neck'],'authored head anchor direction')*length
    return out


class NativeSessionRetargetV5(NativeSessionRetargetV4):
    """Replace only target construction; inherit V4 solver/weights/all gates."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.profile=PROFILE
        self.native_metadata.update(motion_profile=PROFILE,
            source_body_mapping='FIXED_ROOT_SPINE1_ORIGIN_THEN_NATIVE_PARENT_EDGES_RELATIVE_SOURCE_BENDS',
            native_parent_chain=dict(spine1='pelvis',spine2='spine1',spine3='spine2',neck='spine3',head='neck',
                left_collar='spine3',right_collar='spine3'),
            solver_implementation='UNCHANGED_NATIVE_SESSION_RETARGET_V4_FIT_TARGET_BUNDLE',
            source_elbow_posture='ACTUAL_NATIVE_UPPER_BONE_WITH_SOURCE_RELATIVE_SHOULDER_ELBOW_BEND_NOT_EXACT_HAND_ENDPOINT_CONSTRUCTION',
            original_solver_weights_and_all_numeric_gates_unchanged=True)

    def _targets(self,sample):
        original=NativeDeadliftRetarget._targets(self,sample)
        current={key:sample['positions'][self.timeline.names.index(key)]for key in self.timeline.names}
        delta=self.scene[:3,:3]@(current['pelvis']-self.source_pelvis0)
        body=source_relative_body_targets(self.anatomy,self.source0,current,self.pelvis0+delta,self.scene[:3,:3])
        body['hands']=original['hands']
        body['source_elbow_targets']=source_relative_elbow_targets(self.anatomy,self.source0,current,
            body,self.scene[:3,:3],self.work_forward)
        return body

    def _fit_target_bundle(self,hands,body,*,elbow_targets=None,strict=True,label=None):
        # No numerical solver or acceptance logic is copied or overridden.
        source_elbow=elbow_targets is None and 'source_elbow_targets'in body
        if source_elbow:elbow_targets=body['source_elbow_targets']
        row=super()._fit_target_bundle(hands,body,elbow_targets=elbow_targets,strict=False,label=label)
        row['motion_profile']=PROFILE
        row['parent_aware_torso_target']=True
        row['source_relative_native_upper_arm_postural_target']=source_elbow
        row['original_hand_targets_unchanged']=True
        if strict and not row['native_pose_verified']:
            raise RuntimeError('Session parent-aware native pose gate failed: '+str(label))
        return row

    def fit(self,index,*,strict=True):
        row=NativeSessionRetargetV2.fit(self,index,strict=strict)
        row['motion_profile']=PROFILE;row['pose_contract']=PROFILE
        return row

    def fit_targets(self,hand_targets,*,pelvis_drop=0.,torso_pitch=0.,head_offset=(0.,0.,0.),elbow_targets=None,strict=True,label=None):
        body=work_body_targets(self.anatomy,self.work_forward,pelvis_drop=pelvis_drop,
            torso_pitch=torso_pitch,head_offset=head_offset)
        delta=body['pelvis']-self.pelvis0
        self.base=self.mn.Matrix4(self.original[2]);self.base.translation+=self.mn.Vector3(delta);self.apply()
        row=self._fit_target_bundle(hand_targets,body,elbow_targets=elbow_targets,strict=strict,label=label)
        row['head_anchor_scope']='AUTHORING_DIRECTION_WITH_NATIVE_NECK_HEAD_LENGTH_NOT_MEASURED_MOUTH'
        return row
