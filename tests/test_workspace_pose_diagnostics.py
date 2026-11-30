"""CPU-only boundary checks for the paused facing-gate instrumentation."""
import ast
import contextlib
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from household_state_bench.workspace_native import WorkspaceWorld
from test_workspace_inputs import temporary_directory


ORIGINAL_ERROR='Human/device work facing or upright gate failed; no angle/layout correction'


class Matrix:
    def __init__(self):self.values=np.eye(4)
    def __array__(self,dtype=None,copy=None):return np.asarray(self.values,dtype=dtype)
    def transform_vector(self,vector):return self.values[:3,:3]@np.asarray(vector)


class WorkspacePoseDiagnosticTests(unittest.TestCase):
    def fixture(self,out):
        world=WorkspaceWorld.__new__(WorkspaceWorld)
        world.np=np;world.mn=SimpleNamespace(Vector3=lambda *v:np.asarray(v))
        world.out=out;(out/'snapshots').mkdir()
        world.tick=0;world.frames=0;world.pose_gate_records=[]
        world.pose_gate_capture_active=False;world.diagnostic_pose_kind='previous_marker'
        world.sim=SimpleNamespace(get_world_time=lambda:0.)
        rotation=SimpleNamespace(vector=np.zeros(3),scalar=1.)
        root=SimpleNamespace(object_id=7,transformation=Matrix(),rotation=rotation)
        human=SimpleNamespace(sim_obj=root,base_pos=np.asarray([-1.,0.,0.]),
            base_transformation=Matrix(),offset_transform=Matrix(),offset_transform_base=Matrix(),offset_rot=-math.pi/2)
        world.actor=lambda uid:human
        world.measure_hands=lambda actor:[np.asarray([-.1,1.,0.]),np.asarray([.1,1.,0.])]
        world.pose=SimpleNamespace(base=Matrix(),offset=Matrix())
        item=SimpleNamespace(object_id=31,transformation=Matrix(),rotation=rotation)
        calls=[]
        def render(tag,**kwargs):
            # The raw measurements must already exist before any camera call.
            saved=json.loads((out/'pose_gate_samples.json').read_text())[-1]
            self.assertTrue(saved['original_gate_rejected'])
            self.assertEqual(kwargs,dict(record=False,export_sample=False))
            self.assertTrue(world.pose_gate_capture_active)
            self.assertEqual(world.diagnostic_pose_kind,'prepare_laptop')
            calls.append(tag)
            for suffix in ('','_raw_bird','_raw_human','_raw_robot'):
                (out/'snapshots'/(tag+suffix+'.png')).write_bytes(b'CPU_FIXTURE_NOT_A_NATIVE_IMAGE')
        world.render=render
        def check(front=1.,body=1.,up=1.):
            return world.check_pose_facing_gate('prepare_laptop',True,np.zeros(3),
                [np.asarray([-.1,1.,0.]),np.asarray([.1,1.,0.])],'laptop',item,np.asarray([-1.,0.,0.]),1.,
                np.asarray([0.,0.,1.]),np.asarray([0.,up,0.]),front,math.pi,
                np.asarray([-1.,0.,0.]),body)
        return world,human,calls,check

    def test_original_three_disjuncts_and_equality_boundaries_are_unchanged(self):
        with temporary_directory()as out:
            world,human,calls,check=self.fixture(out)
            for front in (.199999,.2,1.):
                for body in (.799999,.8,1.):
                    for up in (.949999,.95,1.):
                        rejected=front<.2 or body<.8 or up<.95
                        if rejected:
                            with self.assertRaisesRegex(RuntimeError,ORIGINAL_ERROR):check(front,body,up)
                        else:self.assertIsNone(check(front,body,up))
                        row=json.loads((out/'pose_gate_samples.json').read_text())[-1]
                        self.assertEqual(row['disjuncts'],dict(front=front<.2,body=body<.8,up=up<.95))
                        self.assertEqual(row['original_gate_rejected'],rejected)
            self.assertEqual(len(world.pose_gate_records),27)
            self.assertEqual(len(calls),19)

    def test_stable_base_heading_is_recorded_but_cannot_rescue_failed_original_heading(self):
        with temporary_directory()as out:
            world,human,calls,check=self.fixture(out)
            with self.assertRaisesRegex(RuntimeError,ORIGINAL_ERROR):check(body=-1.)
            row=json.loads((out/'pose_gate_samples.json').read_text())[0]
            self.assertEqual(row['human_forward_cosine_to_target'],-1.)
            self.assertEqual(row['getter_body_forward_world'],[-1.,0.,0.])
            self.assertEqual(row['stable_base_forward_comparison']['cosine_to_target'],1.)
            self.assertFalse(row['stable_base_forward_comparison']['used_for_gate'])
            for key in ('actual_EE_world','human_root_transform','human_root_rotation_xyzw',
                        'human_base_transform','human_offset_transform','human_offset_transform_base',
                        'device_transform','device_rotation_xyzw','pose_shared_base_transform','pose_shared_offset_transform'):
                self.assertIn(key,row)
            self.assertEqual(len(row['diagnostic_capture']['existing_images']),4)
            self.assertTrue(row['diagnostic_capture']['native_time_unchanged'])
            self.assertTrue(row['diagnostic_capture']['control_and_frames_unchanged'])

    def test_success_persists_measurements_without_diagnostic_capture_or_state_change(self):
        with temporary_directory()as out:
            world,human,calls,check=self.fixture(out)
            before=np.asarray(human.sim_obj.transformation).copy()
            check(front=.2,body=.8,up=.95)
            row=json.loads((out/'pose_gate_samples.json').read_text())[0]
            self.assertFalse(row['original_gate_rejected'])
            self.assertEqual(row['diagnostic_capture']['status'],'NOT_ATTEMPTED')
            self.assertEqual(calls,[])
            self.assertEqual((world.tick,world.frames),(0,0))
            np.testing.assert_array_equal(before,np.asarray(human.sim_obj.transformation))

    def test_camera_error_is_separate_and_never_masks_original_gate_or_flags(self):
        with temporary_directory()as out:
            world,human,calls,check=self.fixture(out)
            def camera_error(*args,**kwargs):raise ValueError('camera fixture failure')
            world.render=camera_error
            with self.assertRaisesRegex(RuntimeError,ORIGINAL_ERROR):check(front=-1.)
            row=json.loads((out/'pose_gate_samples.json').read_text())[0]
            self.assertEqual(row['diagnostic_capture']['status'],'CAMERA_ERROR')
            self.assertIn('camera fixture failure',row['diagnostic_capture']['error'])
            self.assertFalse(world.pose_gate_capture_active)
            self.assertEqual(world.diagnostic_pose_kind,'previous_marker')
            self.assertFalse((out/'model_input_samples').exists())
            self.assertEqual((world.tick,world.frames),(0,0))

    def test_optional_measurement_error_is_preserved_without_changing_gate(self):
        with temporary_directory()as out:
            world,human,calls,check=self.fixture(out)
            human.base_transformation=None
            with self.assertRaisesRegex(RuntimeError,ORIGINAL_ERROR):check(up=.94)
            row=json.loads((out/'pose_gate_samples.json').read_text())[0]
            self.assertIn('stable_base_forward_comparison',row['diagnostic_measurement_errors'])
            self.assertTrue(row['disjuncts']['up'])
            self.assertEqual(row['native_id'],31)

    def test_failed_record_is_captured_once_and_remains_before_cleanup(self):
        with temporary_directory()as out:
            world,human,calls,check=self.fixture(out)
            with self.assertRaisesRegex(RuntimeError,ORIGINAL_ERROR):check(body=.7)
            row=world.pose_gate_records[0]
            world.capture_failed_pose_gate(row)
            self.assertEqual(len(calls),1)
            self.assertTrue((out/'pose_gate_samples.json').is_file())
            self.assertEqual(world.diagnostic_pose_kind,'previous_marker')
            self.assertFalse(world.pose_gate_capture_active)

    def test_persistence_error_falls_back_to_operator_log_and_preserves_gate_exception(self):
        with temporary_directory()as out:
            world,human,calls,check=self.fixture(out)
            def storage_error(*args,**kwargs):raise OSError('storage fixture failure')
            world.write=storage_error
            world.render=lambda *args,**kwargs:None
            log=io.StringIO()
            with contextlib.redirect_stdout(log):
                with self.assertRaisesRegex(RuntimeError,ORIGINAL_ERROR):check(front=.1)
            self.assertIn('WORKSPACE_POSE_GATE_PERSIST_ERROR',log.getvalue())
            self.assertIn('"original_gate_rejected": true',log.getvalue())

    def test_same_original_boolean_gate_and_diagnostic_only_viewer_are_present(self):
        repo=Path(__file__).resolve().parents[1]
        source=(repo/'src/household_state_bench/workspace_native.py').read_text(encoding='utf-8')
        ast.parse(source,feature_version=(3,9))
        self.assertIn('if front_cosine<.2 or body_target_cosine<.8 or float(up[1])<.95:',source)
        self.assertIn('HYPOTHETICAL DIAGNOSTIC / NO WORK COMMIT',source)
        self.assertIn('self.render(tag,record=False,export_sample=False)',source)

    def test_float32_raw_vectors_are_finite_json_numbers_not_default_str_strings(self):
        with temporary_directory()as out:
            world,human,calls,check=self.fixture(out)
            vector=lambda values:np.asarray(values,dtype=np.float32)
            human.base_pos=vector([-1.,0.,0.]);human.sim_obj.rotation.vector=vector([0.,0.,0.])
            world.measure_hands=lambda actor:[vector([-.1,1.,0.]),vector([.1,1.,0.])]
            item=SimpleNamespace(object_id=31,transformation=Matrix(),rotation=human.sim_obj.rotation)
            world.check_pose_facing_gate('prepare_laptop',True,vector([0.,0.,0.]),
                [vector([-.1,1.,0.]),vector([.1,1.,0.])],'laptop',item,vector([-1.,0.,0.]),1.,
                vector([0.,0.,1.]),vector([0.,1.,0.]),1.,math.pi,vector([-1.,0.,0.]),1.)
            row=json.loads((out/'pose_gate_samples.json').read_text())[0]
            for field in ('center_target','to_person','device_front_world','device_up_world',
                          'getter_body_forward_world','human_base_pos','human_root_rotation_xyzw','device_rotation_xyzw'):
                self.assertTrue(all(type(v)is float and math.isfinite(v)for v in row[field]),field)
            for field in ('hand_targets','actual_EE_world'):
                self.assertTrue(all(type(v)is float and math.isfinite(v)for vector_ in row[field]for v in vector_),field)
            json.dumps(row,allow_nan=False)


if __name__=='__main__':unittest.main()
