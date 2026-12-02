"""Workspace-only face/hand camera candidates from current measured geometry."""
import math
from .family_visualization import camera_candidates


def candidates(actor, *, kind, work_target=None):
    old=camera_candidates(actor,kind=kind,work_target=work_target)
    if kind!='human' or work_target is None:return old
    head=actor.get('current_native_head')
    if head is None or len(head)!=3 or not all(math.isfinite(float(x)) for x in head):
        raise ValueError('Current measured native head required for workspace work camera')
    base=actor['position'];f=actor['forward'];n=math.hypot(f[0],f[2])
    if n<1e-8:raise ValueError('Current horizontal forward required')
    forward=[f[0]/n,0.,f[2]/n];right=[-forward[2],0.,forward[0]]
    target=[.5*head[i]+.5*work_target[i] for i in range(3)]
    result=[]
    # Explicit fixed list, selected solely by unchanged current native rays.
    # Keep camera below the chandelier, with head and hands in the same view.
    for distance in (1.6,1.2,2.,2.4,3.2):
        for side in (1.,-1.,0.):
            eye=[base[i]+distance*forward[i]+side*.56*distance*right[i] for i in range(3)]
            eye[1]=float(head[1])+.08
            result.append(dict(eye=eye,target=target,up=[0.,1.,0.],candidate=len(result),
                distance_m=distance,mode='workspace_current_face_and_hands',
                source='Current native head plus current active work target; no future policy'))
    for row in old:
        row=dict(row);row['candidate']=len(result);result.append(row)
    return result
