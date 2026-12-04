"""Real bed generator and real interpolation; fake native getters only."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest

import numpy as np

from household_state_bench.hygiene_v2_motions import execute_bed_transition,UnsupportedMotion
from household_state_bench.workspace_transitions import interpolate_joints
import test_hygiene_bed_edge_seated_v1 as fixture


class Matrix:
    """Native Matrix4 column indexing and numpy row conversion double."""
    def __init__(self,columns=None):
        self.rows=(columns.rows.copy() if isinstance(columns,Matrix) else
            np.eye(4) if columns is None else np.asarray(columns,dtype=float).T.copy())
    def __getitem__(self,column):return self.rows[:,column]
    def __array__(self,dtype=None):return np.asarray(self.rows,dtype=dtype)


def setup(*,invalidate_last_rest=False):
    clock={'time':5.};saved=[];applied=[];audit_ticks=[];sync=[]
    names={0:'head',1:'left_hip',2:'right_hip',3:'left_ankle',4:'right_ankle',7:'controlled_joint'}
    markers={0:[1,1.4,1],1:[1,.6,.9],2:[1,.6,1.1],3:[1,.1,.9],4:[1,.1,1.1]}
    class Human:
        def __init__(self):
            self.offset_transform=Matrix();self.base_transformation=Matrix()
            self.sim_obj=NS(joint_positions=[0.,0.,0.,1.],object_id=20,
                transformation=Matrix(),link_object_ids={100+i:i for i in names},
                get_link_ids=lambda:list(names),get_link_name=lambda link:names[link],
                get_link_num_joint_pos=lambda link:4 if link==7 else 0,
                get_link_joint_pos_offset=lambda link:0,
                get_link_scene_node=lambda link:NS(absolute_transformation=NS(translation=np.asarray(markers[link]))))
        def set_joint_transform(self,joints,offset,base):
            applied.append(deepcopy(joints));self.sim_obj.joint_positions=list(joints)
            self.offset_transform=Matrix(offset);self.base_transformation=Matrix(base)
            self.sim_obj.transformation=Matrix((self.base_transformation.rows@self.offset_transform.rows).T)
        def update(self):pass
    human=Human();w=NS(np=np,mn=NS(Matrix4=Matrix,Vector3=lambda *p:np.asarray(p[0] if len(p)==1 else p,dtype=float)),
        hs=NS(geo=NS(Ray=lambda origin,direction:NS(origin=origin,direction=direction))),
        actor=lambda uid:human,tick=0,
        sim=NS(get_world_time=lambda:clock['time'],cast_ray=lambda ray:NS(hits=[NS(object_id=9,ray_distance=.12)])),
        write=lambda name,row:saved.append((name,deepcopy(row))))
    d=NS(w=w,all_grasps=lambda:[],actions={1:'WAIT'},sync_held=lambda:sync.append(w.tick),work_acks=[])
    endq=[0.,0.,2**-.5,2**-.5]
    def audit():
        audit_ticks.append(w.tick);a=fixture.body_audit()
        if not np.allclose(human.sim_obj.joint_positions,endq) or (invalidate_last_rest and len(audit_ticks)==3):
            a['legs'][0]['knee_angle_degrees']=180.
        return a
    d.bed_seated_pose=NS(human=human,audit=audit)
    offset=np.eye(4);offset[:3,3]=[.1,.2,.3]
    base=np.eye(4);base[:3,3]=[1.,0.,1.]
    endpoint=dict(kind='sit_on_bed',native_pose_fit_verified=True,joints=endq,
        offset=offset.tolist(),base=base.tolist())
    garment=NS(active=True,sync=lambda:None)
    return d,human,clock,saved,applied,audit_ticks,sync,endpoint,garment


class BedTransitionListBoundary(unittest.TestCase):
    def _advance(self,d,clock,endpoint,garment):
        job=execute_bed_transition(d,[endpoint],fixture.contract(),rest_samples=3,garment=garment)
        yields=0
        while True:
            try:next(job)
            except StopIteration as end:return end.value,yields
            yields+=1;d.w.tick+=1;clock['time']+=.1
            self.assertLess(yields,100)

    def test_real_list_interpolation_executes_entire_seated_generator_and_measured_hold(self):
        self.assertIsInstance(interpolate_joints([0,0,0,1],[0,0,0,1],[dict(offset=0,count=4)],.5),list)
        d,h,c,saved,applied,ticks,sync,end,g=setup()
        result,yields=self._advance(d,c,end,g)
        self.assertGreater(len(applied),8);self.assertTrue(all(type(q) is list for q in applied))
        np.testing.assert_allclose(h.sim_obj.joint_positions,end['joints'])
        np.testing.assert_allclose(h.offset_transform.rows,np.asarray(end['offset']))
        np.testing.assert_allclose(h.base_transformation.rows,np.asarray(end['base']))
        self.assertEqual(len(ticks),3);self.assertEqual(yields,len(applied)+3)
        self.assertEqual(len(sync),len(applied));self.assertEqual(d.work_acks,[])
        self.assertTrue(result['native_seated_pose_verified']);self.assertFalse(result['native_lying_pose_verified'])
        self.assertFalse(result['workflow_committed_here']);self.assertEqual(saved[0][0],'motion_v2_sleep.json')
        self.assertEqual(d.actions[1],'REST seated at bed edge')
        self.assertTrue(all(b>a for a,b in zip(ticks,ticks[1:])))

    def test_current_rest_body_failure_after_valid_transition_is_not_written_as_success(self):
        d,h,c,saved,applied,ticks,sync,end,g=setup(invalidate_last_rest=True)
        with self.assertRaisesRegex(UnsupportedMotion,'bent-knee'):
            self._advance(d,c,end,g)
        self.assertGreater(len(applied),8);self.assertEqual(len(ticks),3)
        self.assertEqual(saved,[]);self.assertEqual(d.work_acks,[])


if __name__=='__main__':unittest.main()
