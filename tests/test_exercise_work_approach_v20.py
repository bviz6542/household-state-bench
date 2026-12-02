"""Current observed motion labels and fixed human foot-support authority."""
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
from household_state_bench.exercise_reference_v2 import human_observed_action
from household_state_bench.exercise_world_v2 import ExerciseWorldV2

class HumanApproachContract(unittest.TestCase):
    def test_selected_future_work_is_not_the_current_observation(self):
        poisoned=dict(kind='TOP_SECRET_NEXT_WORK',selected_work='TowelWipe')
        self.assertEqual(human_observed_action('approach_work',poisoned),'WALK')
        self.assertEqual(human_observed_action('face_work',poisoned),'TURN')
        self.assertEqual(human_observed_action('work',dict(kind='TowelWipe')),'TowelWipe')
    def world(self,obstruct=False):
        w=ExerciseWorldV2.__new__(ExerciseWorldV2);w.declared_floor_y=0.
        w.layout=dict(support_ids=dict(next_station=[0,193]),human_workstations={
            'BlockStretch':dict(position=[-5.2,.18,-2.65],yaw=0),
            'TowelWipe':dict(position=[-5.2,.18,-1.8],yaw=0)})
        w.floor_heights={};w.mn=SimpleNamespace(Vector3=lambda *v:list(v[0])if len(v)==1 else list(v));w.hs=SimpleNamespace(geo=SimpleNamespace(Ray=lambda p,d:(p,d)))
        w.actor=lambda uid:SimpleNamespace(sim_obj=SimpleNamespace(object_id=100+uid,link_object_ids={}))
        calls=[]
        def ray(value):
            calls.append(value);height=.5 if obstruct else (.026 if len(calls)==1 else .0002)
            return SimpleNamespace(hits=[SimpleNamespace(object_id=7 if obstruct else (193 if len(calls)==1 else 0),point=[value[0][0],height,value[0][2]])])
        w.sim=SimpleNamespace(cast_ray=ray);w.write=lambda *a:None
        return w,calls
    def test_each_fixed_pose_uses_its_actual_support_height(self):
        w,calls=self.world();w.bind_human_work_floors()
        self.assertEqual(len(calls),2)
        self.assertAlmostEqual(w.layout['human_workstations']['BlockStretch']['position'][1],.206)
        self.assertAlmostEqual(w.layout['human_workstations']['TowelWipe']['position'][1],.1802)
        self.assertEqual(w.floor_heights['work_TowelWipe'],.0002)
    def test_furniture_blocks_the_pose_without_a_floor_search(self):
        w,calls=self.world(True)
        with self.assertRaisesRegex(RuntimeError,'no verified floor'):w.bind_human_work_floors()
        self.assertEqual(len(calls),1)
        self.assertEqual(w.floor_heights,{})

if __name__=='__main__':unittest.main()
