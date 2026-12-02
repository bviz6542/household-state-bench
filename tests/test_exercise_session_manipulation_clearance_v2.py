"""Two CPU boundaries for current other-body exclusion, no native execution."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from household_state_bench.exercise_session_runtime_v2 import ExerciseSessionRuntimeV2
from household_state_bench.exercise_session_workflow_v2 import ExerciseSessionError, ExerciseSessionWorkflowV2


# Exact bar bounds from preserved motion04 initial_geometry; other-body bounds
# below are explicit CPU fixtures, not a newly observed native body box.
BAR_LOW = [-4.950000286102295, .00020003318786621094, -5.799999713897705]
BAR_HIGH = [-4.499999523162842, .45020002126693726, -3.5999999046325684]


class SourceManipulationClearance(unittest.TestCase):
    def make_runtime(self):
        runtime=ExerciseSessionRuntimeV2.__new__(ExerciseSessionRuntimeV2)
        bounds={'barbell':(BAR_LOW,BAR_HIGH), 'dumbbell':([-6.3,.46,-3.05],[-6.1,.8,-2.85])}
        runtime.w=SimpleNamespace(np=np,tick=10,sim=SimpleNamespace(get_world_time=lambda:1.),events=[],
            items={key:SimpleNamespace(object_id=372+i)for i,key in enumerate(bounds)},
            world_bounds=lambda key:tuple(np.asarray(x)for x in bounds[key]))
        runtime.flow=ExerciseSessionWorkflowV2(initial_zones={'barbell':'deadlift_station'})
        runtime.flow._objects['barbell']['used']=True
        runtime._current_manipulation_blocks=[];runtime.rows=[];runtime.read_actor_uids=[]
        runtime.robot_job=runtime.human_job=None
        runtime._write_row=lambda name,row:runtime.rows.append((name,deepcopy(row)))
        runtime.transport_approach=lambda uid,key,zone:[-3.9,.18,-4.7]if uid==0 else[-4.8,.18,-4.7]
        runtime.route_calls=[]
        runtime.route=lambda uid,target:runtime.route_calls.append((uid,target))or[]
        def body(uid):
            runtime.read_actor_uids.append(uid)
            if uid==1:
                return dict(actor_uid=1,native_id=501,actor='human',current_base=[-4.8,.1802,-4.7],
                    min_world=[-4.95,.003,-4.95],max_world=[-4.65,1.6,-4.4],footprint_radius_m=.22)
            return dict(actor_uid=0,native_id=401,actor='robot',current_base=[-3.9,.18,-4.7],
                min_world=[-4.1,.003,-4.9],max_world=[-3.7,.9,-4.5],footprint_radius_m=.30)
        runtime._actor_manipulation_bounds=body
        return runtime

    def test_robot_defers_overlapping_bar_source_without_claim_and_prepares_another_prop(self):
        runtime=self.make_runtime()
        runtime._ordered_transport_choices=lambda actor:['RETURN_ITEM barbell','SUPPLY_ITEM dumbbell']
        self.assertTrue(runtime.start_robot())
        self.assertEqual(runtime.robot_job['key'],'dumbbell')
        self.assertIsNone(runtime.flow.private_audit()['objects']['barbell']['claim'])
        self.assertEqual(len(runtime._current_manipulation_blocks),1)
        blocked=runtime._current_manipulation_blocks[0]
        self.assertTrue(blocked['current_body_aabb_intersects'])
        self.assertTrue(blocked['current_other_footprint_intersects'])
        self.assertEqual(blocked['other_actor_native_id'],501)
        self.assertFalse(blocked['semantic_claim_issued']);self.assertFalse(blocked['native_action_issued'])
        self.assertFalse(blocked['semantic_early_return_veto'])
        self.assertEqual(len(runtime.route_calls),1,'Blocked bar source must not even start its approach route')
        attempts=[e for e in runtime.flow.private_audit()['events']if e['event']=='transport_attempt']
        self.assertEqual([e['object_id']for e in attempts],['dumbbell'])
        self.assertFalse(any(e['early_clear_attempt']for e in attempts))
        # An unfinished exercise is a semantic early-return attempt even when
        # the same other-human body also overlaps the source right now.
        early=self.make_runtime()
        early.flow._objects['barbell']['use_lease']=dict(actor='human',kind='DeadliftSet')
        with self.assertRaises(ExerciseSessionError)as caught:
            early._start_transport('robot','RETURN_ITEM barbell')
        self.assertEqual(caught.exception.code,'ACTIVE_USE_LEASE')
        self.assertEqual(early._current_manipulation_blocks,[])
        self.assertEqual(early.read_actor_uids,[])
        self.assertTrue(early.flow.private_audit()['events'][-1]['early_clear_attempt'])

    def test_human_self_clear_excludes_own_body_and_semantic_use_lease_remains_separate(self):
        runtime=self.make_runtime()
        self.assertTrue(runtime._start_transport('human','RETURN_ITEM barbell'))
        self.assertEqual(runtime.read_actor_uids,[0],'Only the other robot body is read; own human body is excluded')
        self.assertEqual(runtime.human_job['key'],'barbell')
        self.assertEqual(runtime._current_manipulation_blocks,[])
        second=self.make_runtime()
        second.flow._objects['barbell']['use_lease']=dict(actor='human',kind='DeadliftSet')
        with self.assertRaises(ExerciseSessionError)as caught:
            second._start_transport('human','RETURN_ITEM barbell')
        self.assertEqual(caught.exception.code,'ACTIVE_USE_LEASE')
        self.assertEqual(second._current_manipulation_blocks,[])
        attempt=second.flow.private_audit()['events'][-1]
        self.assertTrue(attempt['early_clear_attempt'])
        self.assertEqual(attempt['enforcement'],'semantic_guard_only')


if __name__=='__main__':unittest.main()
