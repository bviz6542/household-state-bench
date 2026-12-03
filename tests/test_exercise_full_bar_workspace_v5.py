"""Held-turn/endpoint and rigid-workspace countertests; no native execution."""
from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from household_state_bench.exercise_reference_v2 import ExerciseReferenceV2
from household_state_bench.exercise_session_bar_workspace_v5 import (
    terminal_plan, ExerciseSessionRuntimeV5, ExerciseSessionQwenV5,
)
from household_state_bench.exercise_session_qwen_v3 import ExerciseSessionRuntimeV3
from household_state_bench.exercise_session_world_v4 import (
    translated_source_frame, declared_stage_start_contact, ExerciseSessionWorldV4,
    validated_hits,
)
from household_state_bench.exercise_session_world_v3 import ExerciseSessionWorldV3

ROOT = Path(__file__).resolve().parents[1]


class TerminalPlanning(unittest.TestCase):
    def test_supply_and_cleanup_have_explicit_heading_independent_of_navmesh_last_leg(self):
        for base, body, yaw, end, goal, expected in (
            ([-5.5, 0, -4.7], [-6.225, .65, -4.7], math.pi,
             [-5.45, .18, -4.95], [-4.725, .0002, -4.95], 0.),
            ([-5.45, 0, -4.95], [-4.725, .65, -4.95], 0.,
             [-5.5, .18, -4.7], [-6.225, .35, -4.7], -math.pi),
        ):
            row = terminal_plan(base, body, yaw, end, goal)
            self.assertTrue(row['accepted'])
            self.assertAlmostEqual(row['target_yaw'], expected)
            self.assertAlmostEqual(abs(row['declared_preapproach'][0]-end[0]), .10)
            self.assertAlmostEqual(row['declared_preapproach'][2], end[2])
            # The planned actual held radius puts the body over the same goal.
            x, z = row['measured_body_offset_base_heading_xz']; a = row['target_yaw']
            self.assertAlmostEqual(end[0]+math.cos(a)*x+math.sin(a)*z, goal[0])
            self.assertAlmostEqual(end[2]-math.sin(a)*x+math.cos(a)*z, goal[2])

    def test_wrong_radius_nonfinite_and_zero_radius_reject_without_adjustment(self):
        inputs = [[0, 0, 0], [.7, .6, .02], 0., [0, 0, 1], [2., 0., 1]]
        before = deepcopy(inputs)
        row = terminal_plan(*inputs)
        self.assertFalse(row['accepted']); self.assertEqual(inputs, before)
        for bad in (float('nan'), float('inf')):
            with self.assertRaises(ValueError): terminal_plan([0, 0, 0], [1, 0, 0], bad, [0, 0, 0], [1, 0, 0])
        with self.assertRaises(ValueError): terminal_plan([0, 0, 0], [0, .6, 0], 0, [0, 0, 0], [1, 0, 0])


class ActualPhaseDispatch(unittest.TestCase):
    def trial(self, phase):
        self.actor = SimpleNamespace(base_pos=np.array([-5.45, 0., -4.95]), base_rot=0.)
        self.body = SimpleNamespace(translation=np.array([-4.725, .65, -4.95]), object_id=417)
        self.manager = SimpleNamespace(is_grasped=True, snap_idx=417)
        trial = ExerciseSessionRuntimeV5.__new__(ExerciseSessionRuntimeV5)
        trial.w = SimpleNamespace(np=np, tick=4, dt=.1, robot_navmesh_floor_delta=.18,
            actor=lambda uid:self.actor, items={'barbell':self.body}, grasp=lambda uid:self.manager)
        trial.robot_job = dict(key='barbell', phase=phase, action='SUPPLY_ITEM', source='barbell_storage',
            target='deadlift_station', route=[np.array([-5.45, .18, -4.95])],
            bar_terminal_plan=dict(target_yaw=0.,declared_preapproach=[-5.45,.18,-4.95]), terminal_turn_started=0.)
        trial.events = []; trial._clock = lambda:1.
        trial.event = lambda name, **row:trial.events.append((name, row))
        trial._write_row = lambda name, row:trial.events.append((name, row))
        trial._wait = lambda *args:trial.events.append(('WAIT', args))
        trial.held_update = lambda *args:trial.events.append(('ACTUAL_ATTACHMENT_AND_SWEEP', args))
        return trial

    def test_new_carry_stops_before_release_and_requires_next_actual_held_turn(self):
        t = self.trial('carry'); t.move = lambda *args:True
        with patch.object(ExerciseReferenceV2, 'advance_robot', side_effect=AssertionError('must not release')):
            t.advance_robot()
        self.assertEqual(t.robot_job['phase'], 'bar_terminal_face')
        self.assertEqual(t.events[0][0], 'ACTUAL_ATTACHMENT_AND_SWEEP')

    def test_terminal_turn_calls_actual_native_face_then_attachment_sweep_and_preserves_base(self):
        t = self.trial('bar_terminal_face')
        with patch.object(ExerciseReferenceV2, 'robot_face', return_value=False) as turn:
            t.advance_robot()
        turn.assert_called_once()
        self.assertEqual(t.robot_job['phase'], 'bar_terminal_face')
        self.assertEqual(t.events[0][0], 'ACTUAL_ATTACHMENT_AND_SWEEP')
        def moving_turn(*args): self.actor.base_pos[0] += .01; return False
        with patch.object(ExerciseReferenceV2, 'robot_face', side_effect=moving_turn), self.assertRaises(RuntimeError):
            t.advance_robot()

    def test_fixed_short_leg_waits_for_real_current_obstacle_without_replan(self):
        t = self.trial('bar_terminal_approach'); original = deepcopy(t.robot_job['route'])
        t._route_obstacles = lambda uid:[{'current':True}]
        with patch('household_state_bench.exercise_session_bar_workspace_v5.path_clear', return_value=False), \
                patch.object(ExerciseReferenceV2, 'move', side_effect=AssertionError('blocked locomotion')):
            t.advance_robot()
        np.testing.assert_array_equal(t.robot_job['route'][0], original[0])
        self.assertEqual(t.robot_job['phase'], 'bar_terminal_approach')
        self.assertEqual([r[0] for r in t.events], ['ACTUAL_ATTACHMENT_AND_SWEEP', 'WAIT'])

    def test_fixed_short_arrival_checks_actual_body_before_release_and_missing_grasp_rejects(self):
        t = self.trial('bar_terminal_approach'); t._route_obstacles = lambda uid:[]
        t._destination_body = lambda job:SimpleNamespace(translation=np.array([-4.725, 0., -4.95]))
        with patch('household_state_bench.exercise_session_bar_workspace_v5.path_clear', return_value=True), \
                patch.object(ExerciseReferenceV2, 'move', return_value=True): t.advance_robot()
        self.assertEqual(t.robot_job['phase'], 'align_release')
        t = self.trial('bar_terminal_approach'); t._route_obstacles=lambda uid:[]
        t._destination_body=lambda job:SimpleNamespace(translation=np.array([-4., 0., -4.95]))
        with patch('household_state_bench.exercise_session_bar_workspace_v5.path_clear', return_value=True), \
                patch.object(ExerciseReferenceV2, 'move', return_value=True), self.assertRaises(RuntimeError): t.advance_robot()
        t = self.trial('bar_terminal_face'); self.manager.snap_idx = 999
        with self.assertRaises(RuntimeError):t.advance_robot()

    def test_payload_route_targets_declared_preapproach_not_raw_last_leg_prediction(self):
        t = self.trial('carry')
        t._destination_body=lambda job:SimpleNamespace(translation=np.array([-4.725, 0., -4.95]))
        with patch.object(ExerciseSessionRuntimeV3, 'route', return_value=['NATIVE_POINTS']) as route:
            result=t.route(0, [-5.45, .18, -4.95])
        self.assertEqual(result, ['NATIVE_POINTS'])
        np.testing.assert_allclose(route.call_args.args[2], [-5.55, .18, -4.95])
        self.assertEqual(t.robot_job['bar_terminal_plan']['final_approach_m'], .10)

    def test_terminal_native_leg_rejects_a_bend_instead_of_replacing_it(self):
        t=self.trial('bar_terminal_face');self.actor.base_pos[0]= -5.55
        t.w.mn=SimpleNamespace(Vector3=lambda x:np.asarray(x))
        t.w.sim=SimpleNamespace(pathfinder=SimpleNamespace(snap_point=lambda x:x))
        t.robot_job['bar_terminal_plan']['declared_end_base']=[-5.45,.18,-4.95]
        start=np.array([-5.55,.18,-4.95]);end=np.array([-5.45,.18,-4.95])
        t._native_leg=lambda *args:[start,(start+end)/2+np.array([0,0,.02]),end]
        with self.assertRaises(RuntimeError):t._begin_terminal_approach(t.robot_job)
        t._native_leg=lambda *args:[start,end]
        t._begin_terminal_approach(t.robot_job)
        self.assertEqual(t.robot_job['phase'],'bar_terminal_approach')
        t.w.sim.pathfinder.snap_point=lambda x:x+np.array([.004,0,0])
        with self.assertRaises(RuntimeError):t._begin_terminal_approach(t.robot_job)

    def test_nonconverging_terminal_turn_is_execution_error_not_wait_forever(self):
        t=self.trial('bar_terminal_face');t._clock=lambda:5.
        with self.assertRaises(RuntimeError):t.advance_robot()


class WorkspaceAuthoring(unittest.TestCase):
    def test_source_frame_and_all_505_samples_translate_rigidly_without_rotation_or_time_change(self):
        from household_state_bench.exercise_motion import Timeline
        frame=np.eye(4);frame[:3,3]=[-4.8,.0002,-4.7]
        shifted=np.asarray(translated_source_frame(frame, [0,0,-.25]))
        motion=Timeline.load(ROOT/'assets/payloads/home_exercise_v1/motions/barbell_deadlift_positions.npz')
        self.assertEqual(len(motion.bar), 505)
        for original in motion.bar:
            before, after=frame@original, shifted@original
            np.testing.assert_array_equal(before[:3,:3], after[:3,:3])
            np.testing.assert_allclose(after[:3,3]-before[:3,3], [0,0,-.25], atol=1e-15)
        np.testing.assert_array_equal(frame[:3,3], [-4.8,.0002,-4.7])
        with self.assertRaises(ValueError):translated_source_frame(np.zeros((4,4)),[0,0,0])

    def test_layout_translates_only_whole_deadlift_workspace_not_home_or_other_work(self):
        folder=ROOT/'benchmark/scenarios/home_exercise_v2'
        old=json.loads((folder/'layout_candidate_v6.json').read_text())
        new=json.loads((folder/'layout_candidate_v7.json').read_text())
        restored=deepcopy(new);restored.pop('deadlift_workspace_translation')
        restored['authoring_revision']=old['authoring_revision'];restored['previous_layout_preserved']=old['previous_layout_preserved']
        for p in [restored['objects']['barbell']['staging']['position'],restored['zones']['deadlift_station']['robot'],
                  restored['zones']['deadlift_station']['human'],restored['human_workstations']['DeadliftSet']['position']]:p[2]+=.25
        for p in [restored['use_regions']['deadlift']['min_xz'],restored['use_regions']['deadlift']['max_xz']]:p[1]+=.25
        self.assertEqual(restored, old)
        info=new['deadlift_workspace_translation']
        self.assertGreater(info['rug_visual_min_z']-info['candidate_bar_footprint_z'][1], .09)
        self.assertTrue(info['visual_bounds_are_not_collider_proof'])
        self.assertEqual((folder/'layout_candidate_v7.json').read_bytes(),
            (ROOT/'src/household_state_bench/data/scenarios/home_exercise_v2/layout_candidate_v7.json').read_bytes())

    def test_same_motor_reference_and_qwen_keep_retained_safety_and_human_retarget(self):
        for name in ('advance_robot','route','sweep','held_update','robot_arm_target','set_robot_arm','session_pose'):
            self.assertIs(getattr(ExerciseSessionRuntimeV5,name), getattr(ExerciseSessionQwenV5,name))

    def test_envelope_contact_exception_is_exact_stage_start_never_rug(self):
        self.assertTrue(declared_stage_start_contact(-1,.001,[0,.0002,0],[0,.3,0],-1,.0002,[0,.0002,0],[0,1,0]))
        self.assertFalse(declared_stage_start_contact(92,.001,[0,.0002,0],[0,.3,0],-1,.0002,[0,.0002,0],[0,1,0]))
        self.assertFalse(declared_stage_start_contact(-1,.01,[0,.0002,0],[0,.3,0],-1,.0002,[0,.0002,0],[0,1,0]))
        self.assertFalse(declared_stage_start_contact(-1,.001,[0,.4,0],[0,.3,0],-1,.0002,[0,.0002,0],[0,1,0]))
        self.assertFalse(declared_stage_start_contact(-1,.001,[0,.0002,0],[0,.3,0],-1,.0002,[0,.0002,0],[1,0,0]))
        self.assertFalse(declared_stage_start_contact(-1,-.001,[0,.0002,0],[0,.3,0],-1,.0002,[0,.0002,0],[0,1,0]))

    def test_native_hits_are_explicit_nearest_sorted_and_invalid_raw_values_reject(self):
        def hit(distance,point=None):return SimpleNamespace(object_id=92,ray_distance=distance,
            point=[0,0,0] if point is None else point,normal=[0,1,0])
        self.assertEqual([h.ray_distance for h in validated_hits([hit(.6),hit(.2)])],[.2,.6])
        for bad in (hit(float('nan')),hit(-.1),hit(.1,[0,float('inf'),0])):
            with self.assertRaises(ValueError):validated_hits([bad])

    def test_full_declared_footprint_rejects_rug_and_preserves_all_raw_probes(self):
        class Quaternion:
            def __init__(self,*args):pass
            def to_matrix(self):return np.eye(3)
        def matrix(rotation,translation):
            result=np.eye(4);result[:3,:3]=rotation;result[:3,3]=translation;return result
        for hit_id in (-1,92):
            w=ExerciseSessionWorldV4.__new__(ExerciseSessionWorldV4)
            w.tick=0;w.np=np;w.stage_id=-1;w.records={}
            w.actor=lambda uid:SimpleNamespace(sim_obj=SimpleNamespace(object_id=1000+uid,link_object_ids={1010+uid:0}))
            w.write=lambda name,row:w.records.update({name:row})
            w.mn=SimpleNamespace(Vector3=lambda *x:np.asarray(x[0] if len(x)==1 else x),Quaternion=Quaternion,
                Matrix4=SimpleNamespace(from_=matrix))
            w.hs=SimpleNamespace(geo=SimpleNamespace(Ray=lambda origin,direction:SimpleNamespace(origin=origin,direction=direction)))
            def ray(r):
                hits=[SimpleNamespace(object_id=hit_id,point=[r.origin[0],0.,r.origin[2]],normal=[0,1,0],ray_distance=.5),
                    SimpleNamespace(object_id=1001,point=[r.origin[0],.2,r.origin[2]],normal=[0,1,0],ray_distance=.3)] if r.direction[1]<-.99 else []
                return SimpleNamespace(hits=hits)
            w.sim=SimpleNamespace(get_world_time=lambda:0.,cast_ray=ray)
            w.items={'barbell':SimpleNamespace(object_id=417,root_scene_node=SimpleNamespace(cumulative_bb=SimpleNamespace(
                min=SimpleNamespace(x=-.225,y=0.,z=-1.1),max=SimpleNamespace(x=.225,y=.45,z=1.1))))}
            w.frames={'barbell':{'body_from_root_rows':np.eye(4)}}
            w.layout={'destinations':{'deadlift_station':{'barbell':dict(position=[-4.725,0.,-4.95],rotation_xyzw=[0,0,0,1])}}}
            w.support_plane_heights={'deadlift_station':0.};w.matrix_rows=lambda m:np.asarray(m).tolist()
            with patch.object(ExerciseSessionWorldV3,'validate_session_setup',return_value={}):
                if hit_id==-1:
                    self.assertEqual(w.validate_session_setup()['declared_full_bar_footprint_rays'],15)
                else:
                    with self.assertRaises(RuntimeError):w.validate_session_setup()
            raw=w.records['session_declared_full_bar_workspace_gate.json']
            self.assertEqual(len(raw['footprint_stage_rays']),15)
            self.assertEqual(len(raw['fixed_envelope_edge_rays']),12)
            self.assertFalse(raw['object_pose_changed']);self.assertTrue(raw['same_native_clock'])
            self.assertTrue(raw['actual_transport_actor_and_collider_guards_unchanged'])
            self.assertEqual(raw['status']=='FAIL',hit_id==92)


if __name__ == '__main__':unittest.main()
