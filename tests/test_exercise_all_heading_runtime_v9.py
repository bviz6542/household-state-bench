import ast
import inspect
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from household_state_bench.exercise_all_heading_runtime_v9 import ExerciseAllHeadingRuntimeV9
from household_state_bench.exercise_heading_binding_v6 import ExerciseHeadingRuntimeV6

class Actor:
    def __init__(self,position,yaw):self._position=np.array(position,dtype=float);self._yaw=yaw
    @property
    def base_rot(self):return self._yaw
    @base_rot.setter
    def base_rot(self,value):raise AssertionError('Partial SDK yaw setter is forbidden in runtime paths')
    @property
    def base_pos(self):return self._position.copy()
    @property
    def base_transformation(self):return np.eye(4)

def world(actor):
    calls=[]
    def command(yaw,ground,callsite):
        calls.append(('heading',yaw,np.asarray(ground).copy(),callsite));actor._yaw=yaw;actor._position=np.asarray(ground).copy()
    w=SimpleNamespace(actor=lambda uid:actor,np=np,dt=.1,command_human_heading=command,
        stand=lambda:calls.append(('stand',)),mn=SimpleNamespace(Matrix4=lambda x:np.array(x)),
        walk=SimpleNamespace(reset=lambda x:None,translate_and_rotate_with_gait=lambda *x:None,
                             joint_pose=[],obj_transform_offset=np.eye(4)),apply_human_motion=lambda *x:None)
    return w,calls

class NewHeadingCallsites(unittest.TestCase):
    def test_workstation_face_reuses_rigid_binding_before_unchanged_stand(self):
        actor=Actor([-5.2,.18,-2.65],1.);w,calls=world(actor)
        t=object.__new__(ExerciseAllHeadingRuntimeV9);t.w=w;t.human_state='face_work'
        t.human_job=dict(target=dict(position=[-5.2,.18,-2.65],yaw=0.),selected_work='BlockStretch')
        t.event=lambda *a,**k:None;t.advance_work_approach()
        self.assertEqual(calls[0][3],'work_station_face');self.assertAlmostEqual(calls[0][1],.85)
        np.testing.assert_array_equal(calls[0][2],[-5.2,.18,-2.65]);self.assertEqual(calls[1],('stand',))
        self.assertEqual(t.human_state,'face_work')
    def test_human_walk_preserves_step_cap_and_turn_before_translate(self):
        for target,expected_yaw,expected_distance in (([.4,0.,0.],0.,.1),([0.,0.,-1.],.15,0.)):
            actor=Actor([0.,0.,0.],0.);w,calls=world(actor)
            t=object.__new__(ExerciseAllHeadingRuntimeV9);t.w=w;t.event=lambda *a,**k:None
            self.assertFalse(t.move(1,[np.array(target)]));self.assertEqual(calls[0][3],'human_move')
            self.assertAlmostEqual(calls[0][1],expected_yaw)
            self.assertAlmostEqual(float(np.linalg.norm(actor.base_pos)),expected_distance)
    def test_runtime_yaw_callsites_do_not_reintroduce_partial_setters(self):
        for name in ('move','begin_set','advance_work_approach','prerequisites'):
            tree=ast.parse(textwrap.dedent(inspect.getsource(getattr(ExerciseAllHeadingRuntimeV9,name))))
            self.assertFalse(any(isinstance(n,ast.Attribute)and n.attr=='base_rot'and isinstance(n.ctx,ast.Store)
                                 for n in ast.walk(tree)),name)
            self.assertTrue(any(isinstance(n,ast.Attribute)and n.attr=='command_human_heading'for n in ast.walk(tree)),name)
    def test_model_mode_delegates_without_scripted_coverage(self):
        t=object.__new__(ExerciseAllHeadingRuntimeV9);seen=[]
        with patch.object(ExerciseHeadingRuntimeV6,'start_robot',lambda self:seen.append('original model dispatcher')):
            t.start_robot()
        self.assertEqual(seen,['original model dispatcher'])

if __name__=='__main__':unittest.main()
