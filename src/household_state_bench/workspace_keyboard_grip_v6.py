"""Authored thin-case pinch using actual native finger-box end proxies.

The URDF visual boxes are presentation proxies, not certified skin contact
or force closure. No object, root, bone length or anatomical arm guard changes.
"""
import math
import xml.etree.ElementTree as ET
from functools import lru_cache


@lru_cache(None)
def box_end(path,name):
    import numpy as np
    link=next(x for x in ET.parse(str(path)).getroot().findall('link')if x.get('name')==name)
    visual=link.find('visual');origin=visual.find('origin');box=visual.find('geometry/box')
    if box is None:raise ValueError('Declared native finger box required')
    p=np.array([float(x)for x in origin.get('xyz').split()]);r,pitch,y=map(float,origin.get('rpy','0 0 0').split())
    Rx=np.array([[1,0,0],[0,math.cos(r),-math.sin(r)],[0,math.sin(r),math.cos(r)]])
    Ry=np.array([[math.cos(pitch),0,math.sin(pitch)],[0,1,0],[-math.sin(pitch),0,math.cos(pitch)]])
    Rz=np.array([[math.cos(y),-math.sin(y),0],[math.sin(y),math.cos(y),0],[0,0,1]])
    R=Rz@Ry@Rx;half=np.array([float(x)/2 for x in box.get('size').split()])
    axis=p/np.linalg.norm(p);extent=sum(abs(float(axis@R[:,i]))*half[i]for i in range(3))
    return tuple(p+extent*axis)


def tip(w,pose,name):
    from .dinner_arm_pose_v9 import _names,_world
    a=pose.human;node=a.sim_obj.get_link_scene_node(_names(a)[name])
    return w.np.asarray(_world(node).transform_point(w.mn.Vector3(box_end(w.runtime['humanoid_urdf'],name))))


def targets_local(w,key="keyboard"):
    b=w.items[key].aabb;x=float(b.max[0]);y=float(b.max[1])+.005
    z=max(float(b.min[2])+.005,min(.02,float(b.max[2])-.005))
    return [[x-.013,y,z],[x+.007,y,z]]


def authored_fingers(w,pose,key="keyboard"):
    from .dinner_arm_pose_v9 import _names,urdf_hand_axes,_axis_q,_qm,_q,bounded_thumb_opposition,natural_palm_frame
    np=w.np;a=pose.human;obj=a.sim_obj;names=_names(a)
    axes=urdf_hand_axes(w.runtime['humanoid_urdf'],'right')
    for f in('index','middle','ring','pinky'):
        for number,angle in enumerate((1.,.65,.35)if f=='index'else(.45,.65,.35),1):
            name='right_'+f+str(number);start=int(obj.get_link_joint_pos_offset(names[name]))
            pose.joints[start:start+4]=list(_axis_q(axes['flexion_axes'][name],angle))
    pose.apply()
    from .native_family_pose import _world_transform
    wrist=w.mn.Matrix4(_world_transform(obj.get_link_scene_node(names['right_wrist'])))
    normal=np.asarray(natural_palm_frame(a,'right',urdf_path=w.runtime['humanoid_urdf'])['palmar_normal_world'])
    goal=tip(w,pose,'right_index3')-normal*.020
    local=wrist.inverted().transform_point(w.mn.Vector3(goal))
    caps=(.9,.55,.35);seed=bounded_thumb_opposition(axes,list(local),maximum_angles=caps)
    starts=[int(obj.get_link_joint_pos_offset(names['right_thumb'+str(i)]))for i in(1,2,3)]
    for st,row in zip(starts,seed['channels']):pose.joints[st:st+4]=row['quaternion']
    pose.apply();history=[];epsilon=.006
    def apply(q):pose.joints=list(q);pose.apply();return tip(w,pose,'right_thumb3')
    def increment(q,k,amount):
        out=list(q);st=starts[k//3];axis=[0.,0.,0.];axis[k%3]=1.
        out[st:st+4]=_qm(_q(out[st:st+4]),_axis_q(axis,amount));return out
    def admitted(q):
        return all(2*math.acos(min(1.,abs(float(_q(q[st:st+4])[3]))))<=cap+1e-7 for st,cap in zip(starts,caps))
    q=list(pose.joints)
    for _ in range(24):
        actual=apply(q);error=actual-goal;score=float(np.linalg.norm(error));history.append(score)
        if score<.003:break
        columns=[]
        for k in range(9):columns.append((apply(increment(q,k,epsilon))-actual)/epsilon)
        apply(q);J=np.stack(columns,axis=1);step=-np.linalg.solve(J.T@J+np.eye(9)*.0001,J.T@error)
        if np.max(np.abs(step))>.1:step*=.1/np.max(np.abs(step))
        accepted=False
        for scale in(1.,.5,.25,.125):
            candidate=list(q)
            for k,amount in enumerate(step*scale):candidate=increment(candidate,k,float(amount))
            if admitted(candidate)and np.linalg.norm(apply(candidate)-goal)<score-1e-8:
                q=candidate;accepted=True;break
        if not accepted:break
    apply(q);gap=float(np.linalg.norm(tip(w,pose,'right_thumb3')-tip(w,pose,'right_index3')))
    receipt=dict(method='URDF_finger_box_end_pinch',thumb_error_history_m=history,actual_tip_gap_m=gap,
        thumb_joint_caps_radians=list(caps),physical_skin_or_force_contact=False,
        index_box_end_world=tip(w,pose,'right_index3').tolist(),thumb_box_end_world=tip(w,pose,'right_thumb3').tolist(),
        target_thumb_box_end_world=goal.tolist(),paused_finger_seed_only=True)
    w.write(key+'_pinch_finger_seed_latest.json',receipt)
    if abs(gap-.020)>.016:raise RuntimeError('Authored thumb/index proxy gap '+str(gap)+' cannot meet original8mm paired targets')
    return receipt


def finger_values(pose):
    obj=pose.human.sim_obj;result={}
    for link in obj.get_link_ids():
        name=obj.get_link_name(link)
        if name.startswith('right_')and any(f in name for f in('index','middle','ring','pinky','thumb')):
            start=int(obj.get_link_joint_pos_offset(link))
            for i in range(start,start+int(obj.get_link_num_joint_pos(link))):result[i]=float(pose.joints[i])
    return result


def open_fingers(w,pose):
    from .dinner_arm_pose_v9 import _names,urdf_hand_axes,_axis_q
    a=pose.human;names=_names(a);axes=urdf_hand_axes(w.runtime['humanoid_urdf'],'right')
    for finger in('index','middle','ring','pinky'):
        for number,angle in enumerate((.12,.12,.08),1):
            name='right_'+finger+str(number);st=int(a.sim_obj.get_link_joint_pos_offset(names[name]))
            pose.joints[st:st+4]=list(_axis_q(axes['flexion_axes'][name],angle))
    pose.apply()


def attachment_specs(w,pose,desired,key="keyboard"):
    from .dinner_cooking_motion import alignment_rotation
    np=w.np;E=pose.human.ee_transform(1);inverse=E.inverted()
    actual=[tip(w,pose,n)for n in('right_index3','right_thumb3')]
    wanted=[np.asarray(desired.transform_point(w.mn.Vector3(p)))for p in targets_local(w,key)]
    R=np.asarray(alignment_rotation(actual[1]-actual[0],wanted[1]-wanted[0]))
    target=np.mean(wanted,axis=0)-R@(np.mean(actual,axis=0)-np.asarray(E.translation))
    specs=[dict(local_point=list(inverse.transform_point(w.mn.Vector3(a))),target_world=b.tolist(),
        weight=3.,tolerance_m=.008)for a,b in zip(actual,wanted)]
    return target,specs
