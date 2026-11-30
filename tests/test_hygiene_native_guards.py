"""Measurement/cleanup boundary tests with CPU doubles, never a simulator."""
import unittest
from household_state_bench.hygiene_gestures import validate_motion_rows,audit_pose_restore
from household_state_bench.hygiene_native_world import HygieneWorld,in_declared_region


class NativeGuardTests(unittest.TestCase):
    def test_same_furniture_wrong_region_does_not_count_as_target(self):
        self.assertFalse(in_declared_region([.3,1,0],[0,1,0],.04)[0])
        self.assertTrue(in_declared_region([.01,1.2,.01],[0,1,0],.04)[0])
    def test_distinct_tool_source_offsets_survive_return_resolution(self):
        try:import numpy as np
        except ImportError:self.skipTest('Optional CPU NumPy unavailable')
        world=HygieneWorld.__new__(HygieneWorld);world.np=np
        world.layout=dict(source_item_offsets_m={'toothbrush':[-.05,0,0],'toothpaste':[.05,0,0]})
        world.region={'care_storage_oral_shelf':{'anchor':np.asarray([1.,1.,1.])},
                      'oral_prep_stage':{'anchor':np.asarray([2.,1.,1.])}}
        self.assertAlmostEqual(world.region_target('toothpaste','care_storage_oral_shelf')[0],1.05)
        self.assertAlmostEqual(world.region_target('toothbrush','care_storage_oral_shelf')[0],.95)
        self.assertAlmostEqual(world.region_target('toothpaste','oral_prep_stage')[0],2.)
    def rows(self,moving):
        return [dict(hands_world=[[i*.01 if moving else 0.,0,0],[0,0,0]],actual=[0,0,0],target=[0,0,0]) for i in range(6)]
    def test_static_hand_inside_error_tolerance_is_not_work(self):
        with self.assertRaisesRegex(ValueError,'static'):validate_motion_rows(self.rows(False),.025)
    def test_actual_hand_path_recomputed_from_samples(self):
        result=validate_motion_rows(self.rows(True),.025)
        self.assertAlmostEqual(result['hand_path_length_m'],.05)
        self.assertTrue(result['nonstatic_gate_pass'])
    def test_nonfinite_motion_rejected(self):
        rows=self.rows(True);rows[1]['hands_world'][0][0]=float('nan')
        with self.assertRaises(ValueError):validate_motion_rows(rows,.025)
    def test_owned_gym_closes_even_when_grasp_and_logging_fail(self):
        class Gym:
            closed=False
            def close(self):self.closed=True
        class Interface:pass
        world=HygieneWorld.__new__(HygieneWorld);world.env=Interface();world.env.env=Gym();world.events=[]
        world.grasp=lambda uid:(_ for _ in ()).throw(RuntimeError('broken grasp accessor'))
        world.write=lambda *a:(_ for _ in ()).throw(RuntimeError('broken disk writer'))
        receipt=world.close()
        self.assertTrue(world.env.env.closed);self.assertTrue(receipt['owned_environment_closed'])
        self.assertTrue(receipt['errors'])
    def test_actual_native_delta_not_tick_counter_is_authority(self):
        class Sim:
            def get_world_time(self):return 0.
            def step_physics(self,dt):pass
        world=HygieneWorld.__new__(HygieneWorld);world.sim=Sim();world.dt=.1;world.tick=0
        with self.assertRaisesRegex(RuntimeError,'delta'):world.step()
        self.assertEqual(world.tick,0)
    def test_restoration_records_numeric_failure_including_nan(self):
        try:import numpy as np
        except ImportError:self.skipTest('Optional CPU NumPy unavailable')
        class World:pass
        class Pose:
            world=World()
            def restore(self):pass
            def snapshot(self):return {'joints':[0.,float('nan')],'base':[[1.,0.],[0.,1.]]}
        pose=Pose();pose.world.np=np
        result=audit_pose_restore(pose,dict(joints=[0.,0.],base=[[1.,0.],[0.,1.]]))
        self.assertFalse(result['restore_verified']);self.assertIn('Nonfinite',result['error'])
        self.assertIsNotNone(result['after'])
    def test_restoration_requires_actual_roundtrip_arrays(self):
        try:import numpy as np
        except ImportError:self.skipTest('Optional CPU NumPy unavailable')
        class World:pass
        class Pose:
            world=World()
            def restore(self):self.state={'joints':[0.,0.],'base':[[1.,0.],[0.,1.]]}
            def snapshot(self):return self.state
        pose=Pose();pose.world.np=np;before=dict(joints=[0.,0.],base=[[1.,0.],[0.,1.]])
        result=audit_pose_restore(pose,before)
        self.assertTrue(result['restore_verified']);self.assertEqual(max(result['max_abs_difference'].values()),0.)


if __name__=='__main__':unittest.main()
