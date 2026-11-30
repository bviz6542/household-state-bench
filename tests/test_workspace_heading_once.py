"""Synthetic matrices/call budgets only. No native SDK import or FK proof."""
import ast
import copy
from contextlib import ExitStack
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from household_state_bench import workspace_pose as pose


class Matrix:
    def __init__(self,value=None):self.v=np.eye(4)if value is None else np.asarray(value,dtype=float).copy()
    def __array__(self,dtype=None,copy=None):return np.asarray(self.v,dtype=dtype)
    def __matmul__(self,other):return Matrix(self.v@np.asarray(other))
    def inverted(self):return Matrix(np.linalg.inv(self.v))
    def rotation(self):return self.v[:3,:3].copy()
    def transform_vector(self,v):return self.v[:3,:3]@v
    @classmethod
    def from_(cls,r,t):
        m=cls();m.v[:3,:3]=r;m.v[:3,3]=t;return m
    @classmethod
    def rotation_y(cls,a):
        c,s=math.cos(a),math.sin(a);return cls.from_(np.asarray([[c,0,s],[0,1,0],[-s,0,c]]),np.zeros(3))


class HeadingOnceTests(unittest.TestCase):
    def setUp(self):
        contexts=ExitStack()
        self.addCleanup(contexts.close)
        mn=SimpleNamespace(Matrix4=Matrix,Vector3=lambda *v:np.asarray(v[0]if len(v)==1 else v,dtype=float),Rad=float)
        contexts.enter_context(patch.dict(sys.modules,{'magnum':mn}))
        self.a=np.asarray([1.,.2,2.]);B=Matrix.from_(Matrix.rotation_y(.9).rotation(),self.a+[0,.9,0])
        C=Matrix.from_(np.asarray([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]]),np.zeros(3))@Matrix.rotation_y(-math.pi/2)
        F=Matrix.from_(Matrix.rotation_y(.3).rotation(),self.a+[.04,.85,-.04])
        O=C@B.inverted()@F
        obj=SimpleNamespace(object_id=17,transformation=F,joint_positions=[0.,0.,.3,.4],
            rotation=SimpleNamespace(vector=np.zeros(3),scalar=1.))
        obj.get_link_ids=lambda:[4,5]
        obj.get_link_name=lambda link:'left_ankle'if link==4 else'right_ankle'
        obj.get_link_scene_node=lambda link:SimpleNamespace(absolute_transformation=obj.transformation)
        class Human:
            @property
            def base_transformation(s):return obj.transformation@s.offset_transform.inverted()@C
            @property
            def base_pos(s):return np.asarray(s.base_transformation)[:3,3]-[0,.9,0]
        h=Human();h.sim_obj=obj;h.offset_transform=O;h.offset_transform_base=C;h.base_rot=.3-math.pi/2
        controller=SimpleNamespace(hand_processed_data={'left_hand':object(),'right_hand':object()},joint_pose=list(obj.joint_positions))
        controller.reset=lambda base:None;controller.calculate_stop_pose=lambda:None
        controller.calculate_reach_pose=lambda target,index_hand:None
        self.saved=(Matrix(F),Matrix(O),list(obj.joint_positions));self.restored=[]
        static=SimpleNamespace(human=h,controller=controller,base=B,offset=O,joints=list(obj.joint_positions),
            original_joints=list(obj.joint_positions),original_base=Matrix(B),original_offset=Matrix(O))
        def apply():h.offset_transform=static.offset;obj.transformation=static.base@C.inverted()@static.offset;obj.joint_positions=list(static.joints)
        def restore():
            obj.transformation=Matrix(self.saved[0]);h.offset_transform=Matrix(self.saved[1]);obj.joint_positions=list(self.saved[2]);self.restored.append(True)
        static.apply=apply;static.restore=restore
        self.env=SimpleNamespace(sim=SimpleNamespace(get_world_time=lambda:0.,pathfinder=SimpleNamespace(snap_point=lambda p:np.asarray(p)),
            habitat_config=SimpleNamespace(agents_order=['r','h'],agents={'h':SimpleNamespace(articulated_agent_urdf='CPU_ONLY')})))
        self.h,self.static=h,static;self.center=self.a+np.asarray([0,.6,-.5]);self.targets=[self.center+[-.1,0,0],self.center+[.1,0,0]]
        contexts.enter_context(patch.object(pose,'_measure_hands',lambda human:self.targets))
        contexts.enter_context(patch.object(pose,'set_human_work_pose',lambda *a,**k:static))
        contexts.enter_context(patch.object(pose,'_arm_slices',lambda *a:([[0],[1]],{'joint_slices':[[],[]]})))
        self.logs=[]

    def emit(self,r):self.logs.append(copy.deepcopy(r))
    def merge(self):return pose._merge_pose_heading_aligned_v1(self.env,self.center,self.targets,diagnostic_sink=self.emit)

    def test_single_calculated_correction_persists_offset_and_base_anchor(self):
        beforeB=np.asarray(self.h.base_transformation).copy();beforeO=np.asarray(self.static.offset).copy();record={}
        pose._align_root_heading_once(self.static,self.env,self.center,record,self.emit)
        self.assertEqual(record['correction_count'],1)
        self.assertGreater(np.max(np.abs(np.asarray(self.static.offset)-beforeO)),.1)
        np.testing.assert_allclose(self.h.base_pos,self.a,atol=1e-12)
        np.testing.assert_allclose(np.asarray(self.h.base_transformation),beforeB,atol=1e-12)
        self.assertAlmostEqual(record['after_alignment']['root_cosine'],1.)
        after=np.asarray(self.h.sim_obj.transformation).copy();self.static.apply()
        np.testing.assert_allclose(np.asarray(self.h.sim_obj.transformation),after,atol=1e-12)
        self.assertFalse(record['after_alignment']['foot_plant_verified'])

    def test_same_final_48_iteration_budget_is_called_once_after_new_offset(self):
        def refine(static,targets,chain,**kwargs):
            self.assertEqual(kwargs,dict(iterations=48));self.assertEqual(self.logs[-1]['correction_count'],1)
            self.assertEqual(self.logs[-1]['stage'],'FINAL_FK_RUNNING')
            np.testing.assert_allclose(np.asarray(static.offset),self.logs[-1]['stored_offset'])
            return []
        with patch.object(pose,'_refine_native_hands',side_effect=refine)as fn:
            result=self.merge();self.assertIs(result,self.static);self.assertEqual(fn.call_count,1)
        self.assertEqual(self.logs[-1]['final_FK_calls'],1)
        self.assertEqual(self.logs[-1]['nonarm_before'],self.logs[-1]['nonarm_after'])
        self.assertFalse(self.logs[-1]['transition_implemented'])

    def test_FK_exception_preserves_attempt_and_restores_actual_pose(self):
        with patch.object(pose,'_refine_native_hands',side_effect=RuntimeError('FK_CPU_FAILURE'))as fn:
            with self.assertRaisesRegex(RuntimeError,'FK_CPU_FAILURE'):self.merge()
            self.assertEqual(fn.call_count,1)
        self.assertEqual(self.logs[-1]['stage'],'REJECTED');self.assertEqual(self.restored,[True])
        self.assertIn('before_restore_on_failure',self.logs[-1]);self.assertIn('after_restore_on_failure',self.logs[-1])
        np.testing.assert_allclose(np.asarray(self.h.sim_obj.transformation),np.asarray(self.saved[0]))

    def test_nonarm_mutation_cannot_pass_and_no_second_correction(self):
        def refine(*a,**k):self.h.sim_obj.joint_positions[2]+=.01;return []
        with patch.object(pose,'_refine_native_hands',side_effect=refine)as fn:
            with self.assertRaisesRegex(RuntimeError,'non-arm'):self.merge()
        self.assertEqual(fn.call_count,1);self.assertEqual(self.logs[-1]['correction_count'],1)
        self.assertEqual(self.restored,[True])

    def test_successful_endpoint_release_preserves_restoration_measurement(self):
        with patch.object(pose,'_refine_native_hands',return_value=[]):result=self.merge()
        from household_state_bench.workspace_native import WorkspaceWorld
        world=SimpleNamespace(pose=result,env=self.env,record_pose_alignment=self.emit,
            work_targets=self.targets,work_motion=object())
        WorkspaceWorld.release_pose(world)
        self.assertTrue(self.logs[-1]['restoration_within_1e5'])
        self.assertIn('after_release_restore',self.logs[-1]);self.assertIsNone(world.pose)

    def test_missing_actual_foot_identity_refuses_before_any_root_or_FK_change(self):
        self.h.sim_obj.get_link_name=lambda link:'unidentified'
        with patch.object(pose,'_refine_native_hands')as fn:
            with self.assertRaisesRegex(RuntimeError,'foot FK identities'):self.merge()
            fn.assert_not_called()
        self.assertEqual(self.logs[-1]['correction_count'],0);self.assertEqual(self.restored,[True])

    def test_nonrigid_consistent_scale_refused_before_one_yaw_and_final_FK(self):
        scaled=Matrix(np.diag([2.,2.,2.,1.]))
        self.h.sim_obj.transformation=scaled
        self.static.offset=self.h.offset_transform_base@self.static.base.inverted()@scaled
        self.h.offset_transform=self.static.offset
        with patch.object(pose,'_refine_native_hands')as fn:
            with self.assertRaisesRegex(RuntimeError,'Proper rigid4x4'):self.merge()
            fn.assert_not_called()
        self.assertEqual(self.logs[-1]['correction_count'],0)
        failed=self.logs[-1]['before_alignment']['rigid_transform_validation']['F']
        self.assertAlmostEqual(failed['rotation_determinant'],8.)
        self.assertEqual(failed['status'],'UNSUPPORTED_NONRIGID')
        self.assertTrue(self.logs[-1]['restoration_within_1e5'])

    def test_zero_direction_is_unsupported_not_a_guessed_angle(self):
        with self.assertRaisesRegex(RuntimeError,'unavailable'):
            pose._align_root_heading_once(self.static,self.env,self.a,{},self.emit)
        self.assertNotIn('correction_count',self.logs[-1])

    def test_actual_snapshot_arrays_are_strict_numeric_JSON(self):
        row=pose._heading_pose_snapshot(self.static,self.env,self.center)
        json.dumps(row,allow_nan=False)
        self.assertEqual(len(row['foot_links']),2);np.testing.assert_allclose(row['ground_navmesh_at_anchor'],self.a,atol=1e-12)
        self.assertTrue(all(type(x)is float for row_ in row['F']for x in row_))

    def test_aligned_runtime_is_explicit_setup_only_and_source_is_native39_grammar(self):
        repo=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location('workspace_heading_flag',repo/'scripts/run_workspace_reference.py')
        entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
        entry.pose_method_gate('original',False);entry.pose_method_gate('root_heading_once_v1',True)
        with self.assertRaises(ValueError):entry.pose_method_gate('root_heading_once_v1',False)
        from household_state_bench.workspace_native import WorkspaceWorld
        with self.assertRaisesRegex(RuntimeError,'paused setup prerequisite only'):
            WorkspaceWorld.run(SimpleNamespace(pose_method='root_heading_once_v1'))
        for rel in ['scripts/run_workspace_reference.py','src/household_state_bench/workspace_pose.py','src/household_state_bench/workspace_native.py']:
            ast.parse((repo/rel).read_text(encoding='utf-8'),feature_version=(3,9))


class RigidTransformGuardTests(unittest.TestCase):
    def test_scale_reflection_projective_shape_and_nonfinite_are_not_rigid(self):
        shear=np.eye(4);shear[0,1]=.1
        projective=np.eye(4);projective[3,0]=.1
        nan=np.eye(4);nan[1,2]=float('nan')
        for name,value in [('scale',np.diag([2.,2.,2.,1.])),('reflection',np.diag([-1.,1.,1.,1.])),
                           ('shear',shear),('projective',projective),('shape',np.eye(3)),('nan',nan)]:
            with self.subTest(name=name):
                diagnostic={}
                with self.assertRaisesRegex(RuntimeError,'Proper rigid4x4'):
                    pose._require_rigid_transform(value,name,diagnostic)
                self.assertEqual(diagnostic[name]['status'],'UNSUPPORTED_NONRIGID')

    def test_fixed_float32_safe_tolerance_accepts_roundoff_but_not_larger_bottom_error(self):
        value=np.asarray(Matrix.rotation_y(.317),dtype=np.float32)
        row=pose._require_rigid_transform(value,'float32_rotation')
        self.assertEqual(row['status'],'PROPER_RIGID_WITHIN_FLOAT32_TOLERANCE')
        self.assertEqual(row['tolerance'],1e-5)
        value[3,3]=np.float32(1.+pose.HEADING_RIGID_TOLERANCE*.5)
        pose._require_rigid_transform(value,'float32_small_bottom_roundoff')
        value[3,3]=np.float32(1.+pose.HEADING_RIGID_TOLERANCE*2.)
        with self.assertRaisesRegex(RuntimeError,'Proper rigid4x4'):
            pose._require_rigid_transform(value,'larger_bottom_error')


if __name__=='__main__':unittest.main()
