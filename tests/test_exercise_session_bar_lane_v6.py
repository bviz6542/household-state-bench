"""Fixed-heading bar lane and reciprocal-arc CPU boundaries, no native proof."""
from copy import deepcopy
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from household_state_bench.exercise_session_bar_lane_v6 import (
    held_lane_plan, corner_turn_envelope, ExerciseSessionRuntimeV6,
    ExerciseSessionQwenV6, wrapped_angle,
)
from household_state_bench.exercise_session_bar_workspace_v5 import ExerciseSessionRuntimeV5
from household_state_bench.exercise_session_runtime_v2 import CurrentRouteBlocked
from household_state_bench.exercise_reference_v2 import ExerciseReferenceV2


def ry(angle):
    c,s=math.cos(angle),math.sin(angle)
    return np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])


class Body:
    def __init__(self):self.transformation=np.eye(4)
    @property
    def translation(self):return self.transformation[:3,3]


class Fixture:
    def __init__(self, supply=True, yaw=None):
        self.supply=supply;self.time=1.;self.records=[];self.events=[];self.held_calls=0;self.native_legs=[]
        initial=math.pi if supply else 0.
        if yaw is not None:initial=yaw
        self.actor=SimpleNamespace(base_pos=np.array([-5.5 if supply else -5.45,0.,-4.7 if supply else -4.95]),
            base_rot=initial,arm_joint_pos=np.array([.1,.2,.3]),update=lambda:None)
        self.body=Body();self.sync()
        self.goal=np.array([-4.725 if supply else -6.225,0. if supply else .35,-4.95 if supply else -4.7])
        self.end=np.array([-5.45 if supply else -5.5,.18,-4.95 if supply else -4.7])
        self.corners=np.array([[x,y,z]for x in (-.225,.225)for y in (0.,.45)for z in (-1.1,1.1)])
        self.t=ExerciseSessionRuntimeV6.__new__(ExerciseSessionRuntimeV6)
        self.manager=SimpleNamespace(is_grasped=True,snap_idx=417)
        self.w=SimpleNamespace(np=np,mn=SimpleNamespace(Vector3=lambda v:np.asarray(v,dtype=float)),
            sim=SimpleNamespace(pathfinder=SimpleNamespace(snap_point=lambda v:np.asarray(v).copy())),
            actor=lambda uid:self.actor,grasp=lambda uid:self.manager,items={'barbell':self.body},
            frames={'barbell':{'body_from_root_rows':np.eye(4).tolist()}},
            robot_navmesh_floor_delta=.18,dt=.1,last_native_elapsed=.096,tick=1,
            matrix_rows=lambda m:np.asarray(m).tolist(),
            layout={'robot_approaches':{'barbell_storage':[-5.5,.18,-4.7]}})
        self.body.object_id=417;self.t.w=self.w
        lifted=self.body.transformation.copy();lifted[1,3]-=.30 if supply else .65
        self.job=dict(key='barbell',phase='lift_carry',action='SUPPLY_ITEM'if supply else'RETURN_ITEM',
            source='barbell_storage'if supply else'deadlift_station',
            target='deadlift_station'if supply else'barbell_storage',
            attachment=SimpleNamespace(K=np.eye(4).tolist()),lift_body=lifted,
            payload_lift_plan={'lift_delta_y':.30 if supply else .65})
        self.t.robot_job=self.job
        self.t._clock=lambda:self.time
        self.t._destination_body=lambda job:SimpleNamespace(translation=self.goal)
        self.t._bar_local_corners=lambda:self.corners.copy()
        self.t._route_obstacles=lambda uid,dynamic=True:[]
        def native_leg(start,end):
            self.native_legs.append((start.copy(),end.copy()));return[start.copy(),end.copy()]
        self.t._native_leg=native_leg
        self.t._write_row=lambda name,row:self.records.append((name,deepcopy(row)))
        self.t.event=lambda name,**row:self.events.append((name,deepcopy(row)))
        self.t._wait=lambda *args:self.events.append(('WAIT',args))
        def held(*args):self.held_calls+=1;self.sync()
        self.t.held_update=held

    def sync(self):
        self.body.transformation[:3,:3]=ry(self.actor.base_rot)
        self.body.transformation[:3,3]=self.actor.base_pos+ry(self.actor.base_rot)@np.array([.725,.65,0.])

    def begin(self):
        self.job['route']=self.t.route(0,self.end)
        self.job['phase']='carry'

    def step(self):
        self.time+=.1;self.w.tick+=1;self.t.advance_robot()

    def finish(self):
        self.begin()
        with patch.object(ExerciseReferenceV2,'move',side_effect=AssertionError('auto-yaw move forbidden')):
            for _ in range(90):
                if self.job['phase']=='align_release':return
                self.step()
        raise AssertionError('Fixture did not reach endpoint')


class LanePlanning(unittest.TestCase):
    def test_both_pi_representations_choose_same_explicit_north_supply_arc(self):
        for yaw in (math.pi,-math.pi):
            f=Fixture(yaw=yaw)
            row=held_lane_plan(f.actor.base_pos,f.body.translation,yaw,f.end,f.goal,[-5.5,.18,-4.7],'deadlift_station')
            self.assertEqual(row['turn_direction'],1)
            self.assertAlmostEqual(row['source_yaw_unwrapped'],-math.pi)
            self.assertAlmostEqual(row['target_yaw_unwrapped'],0.)
            self.assertEqual(row['declared_storage_turnpoint'],[-5.5,.18,-4.7])
        f=Fixture(supply=False)
        row=held_lane_plan(f.actor.base_pos,f.body.translation,0.,f.end,f.goal,[-5.5,.18,-4.7],'barbell_storage')
        self.assertEqual(row['turn_direction'],-1)
        self.assertAlmostEqual(row['target_yaw_unwrapped'],-math.pi)

    def test_nonzero_lateral_offset_derives_target_yaw_instead_of_hardcoding(self):
        row=held_lane_plan([0,0,0],[.725,.65,.005],0.,[-5.5,.18,-4.7],[-6.225,.35,-4.7],[-5.5,.18,-4.7],'barbell_storage')
        self.assertNotEqual(row['target_yaw_unwrapped'],-math.pi)
        self.assertAlmostEqual(row['target_yaw_unwrapped'],-math.pi+math.atan2(.005,.725))

    def test_unexpected_source_facing_radius_or_nonfinite_geometry_rejects(self):
        f=Fixture()
        with self.assertRaises(ValueError):held_lane_plan(f.actor.base_pos,f.body.translation,math.pi/2,f.end,f.goal,[-5.5,.18,-4.7],'deadlift_station')
        with self.assertRaises(ValueError):held_lane_plan([0,0,0],[3,.65,0],0.,[-5.5,.18,-4.7],[-6.225,.35,-4.7],[-5.5,.18,-4.7],'barbell_storage')
        with self.assertRaises(ValueError):held_lane_plan(f.actor.base_pos,f.body.translation,math.pi,f.end,f.goal,[0,.18,float('nan')],'deadlift_station')

    def test_all_native_corners_not_centre_define_turn_envelope(self):
        f=Fixture();world=f.corners@ry(math.pi).T+f.body.translation
        row=corner_turn_envelope(f.actor.base_pos,world,math.pi,f.actor.base_pos,-math.pi,0.)
        self.assertAlmostEqual(row['horizontal_full_corner_radius_m'],math.hypot(.725+.225,1.1))
        self.assertGreater(row['horizontal_full_corner_radius_m'],1.45)
        low,high=np.asarray(row['analytic_corner_arc_aabb'])
        local=np.asarray(row['measured_base_heading_local_corners'])
        for angle in np.linspace(-math.pi,0.,301):
            points=local@ry(angle).T+f.actor.base_pos
            self.assertTrue(np.all(points>=low-1e-12));self.assertTrue(np.all(points<=high+1e-12))


class FixedNativeLegs(unittest.TestCase):
    def test_bent_path_or_horizontal_snap_shift_fails_before_movement(self):
        f=Fixture(supply=False);before=f.actor.base_pos.copy()
        f.t._native_leg=lambda a,b:[a,(a+b)/2+[.02,0,0],b]
        with self.assertRaises(RuntimeError):f.t.route(0,f.end)
        np.testing.assert_array_equal(f.actor.base_pos,before)
        f=Fixture(supply=False)
        f.w.sim.pathfinder.snap_point=lambda p:np.asarray(p)+[.004,0,0]
        with self.assertRaises(RuntimeError):f.t.route(0,f.end)
        self.assertEqual(f.native_legs,[])

    def test_dynamic_leg_blockage_is_not_replaced_by_corner_graph(self):
        f=Fixture(supply=False)
        box=dict(min_world=[-5.7,0,-4.9],max_world=[-5.2,2,-4.8],current_only=True)
        f.t._route_obstacles=lambda uid,dynamic=True:[box]if dynamic else[]
        with self.assertRaises(CurrentRouteBlocked):f.t.route(0,f.end)
        self.assertEqual(len(f.native_legs),1)
        self.assertEqual(f.job['bar_lane_plan']['declared_storage_turnpoint'],[-5.5,.18,-4.7])


class NativePhaseBoundaries(unittest.TestCase):
    def test_supply_and_return_use_original_face_sweep_without_auto_yaw_translation(self):
        for supply in (True,False):
            f=Fixture(supply=supply);arm=f.actor.arm_joint_pos.copy();keep=deepcopy(f.job['attachment'].K)
            f.finish()
            np.testing.assert_allclose(f.actor.base_pos[[0,2]],f.end[[0,2]],atol=1e-8)
            np.testing.assert_allclose(f.body.translation[[0,2]],f.goal[[0,2]],atol=1e-8)
            np.testing.assert_array_equal(f.actor.arm_joint_pos,arm);self.assertEqual(f.job['attachment'].K,keep)
            rows=[r for n,r in f.events if n=='bar_lane_actual_held_turn']
            values=[r['actual_unwrapped_yaw']for r in rows]
            delta=np.diff(values)
            self.assertTrue(np.all(delta>=-1e-8)if supply else np.all(delta<=1e-8))
            self.assertTrue(all(-math.pi-.015<=v<=.015 for v in values))
            steps=[r for n,r in f.records if n=='bar_lane_translation_steps.jsonl']
            self.assertTrue(all(r['actual_step_m']<=.096+2e-5 for r in steps))
            self.assertTrue(all(abs(wrapped_angle(r['actual_after_yaw']-r['actual_before_yaw']))<=1e-5 for r in steps))
            if not supply:self.assertFalse(any(r['phase']=='bar_lane_to_end'for r in steps))
            self.assertGreater(f.held_calls,0)

    def test_current_interval_blockage_waits_same_pose_phase_route_and_attachment(self):
        f=Fixture(supply=False);f.begin();f.job['phase']='bar_lane_entry'
        original_route=f.job['route'];before=f.actor.base_pos.copy();yaw=f.actor.base_rot
        box=dict(min_world=[-5.7,0,-4.9],max_world=[-5.2,2,-4.8],current_only=True)
        f.t._route_obstacles=lambda *args,**kwargs:[box]
        f.step()
        self.assertIs(f.job['route'],original_route);self.assertEqual(f.job['phase'],'bar_lane_entry')
        np.testing.assert_array_equal(f.actor.base_pos,before);self.assertEqual(f.actor.base_rot,yaw)
        self.assertEqual(f.held_calls,1);self.assertEqual(f.events[-1][0],'WAIT')

    def test_missing_grasp_or_unplanned_heading_change_stops_without_repair(self):
        f=Fixture(supply=False);f.begin();f.job['phase']='bar_lane_entry'
        f.manager.snap_idx=9
        with self.assertRaises(RuntimeError):f.step()
        f=Fixture(supply=False);f.begin();f.job['phase']='bar_lane_entry';f.actor.base_rot=.02
        with self.assertRaises(RuntimeError):f.step()

    def test_failed_actual_endpoint_cannot_begin_release(self):
        f=Fixture(supply=False);f.finish();f.job['phase']='bar_lane_to_end'
        f.body.transformation[0,3]+=.09
        with self.assertRaises(RuntimeError):f.t._lane_finish_endpoint(f.job)
        self.assertNotEqual(f.job['phase'],'align_release')

    def test_original_face_cannot_mutate_arm_or_attachment_and_be_accepted(self):
        for component in ('arm','attachment'):
            f=Fixture();f.begin()
            f.job.update(phase='bar_lane_turn',bar_lane_turn_unwrapped=-math.pi,bar_lane_turn_active_seconds=0.)
            def changed_face(runtime,target):
                if component=='arm':f.actor.arm_joint_pos[0]+=.01
                else:f.job['attachment'].K[0][3]+=.01
                return False
            with patch.object(ExerciseReferenceV2,'robot_face',changed_face),self.assertRaises(RuntimeError):
                f.step()
            self.assertEqual(f.job['phase'],'bar_lane_turn')
            self.assertEqual(f.held_calls,0)

    def test_reference_and_qwen_share_native_lane_and_retained_fk_sweep(self):
        for name in ('advance_robot','route','_lane_turn','_lane_translate','_lane_native_leg'):
            self.assertIs(getattr(ExerciseSessionRuntimeV6,name),getattr(ExerciseSessionQwenV6,name))
        for name in ('held_update','sweep','robot_arm_target','set_robot_arm','_advance_bar_lift'):
            self.assertIs(getattr(ExerciseSessionRuntimeV6,name),getattr(ExerciseSessionRuntimeV5,name))


if __name__=='__main__':unittest.main()
