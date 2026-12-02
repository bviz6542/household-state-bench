"""New v2 CPU boundaries only. No SDK/Env/network/Popen."""
import importlib.util
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from household_state_bench.exercise_attachment_v2 import TaskAttachmentV2
from household_state_bench.exercise_reference_v2 import ExerciseReferenceV2
from household_state_bench.exercise_workflow_v2 import ExerciseWorkflowV2, parse_action

ROOT=Path(__file__).resolve().parents[1]

class ExerciseV2Boundaries(unittest.TestCase):
    def test_one_layout_preserves_original_relative_bar_frame0(self):
        layout=json.loads((ROOT/'benchmark/scenarios/home_exercise_v1/layout_candidate_v2.json').read_text(encoding='utf-8'))
        self.assertEqual(layout['scene_transform_rows'][0][3]+.075,layout['object_initials']['barbell']['position'][0])
        self.assertEqual(layout['scene_transform_rows'][2][3],layout['object_initials']['barbell']['position'][2])
        self.assertEqual(set(layout['object_initials']),{'barbell','yoga_mat','yoga_block','hand_towel'})
        self.assertTrue(all(v==[-1] for v in layout['support_ids'].values())) # declaration, NOT measured
        self.assertEqual(parse_action('RETURN_ITEM barbell'),('RETURN_ITEM','barbell'))
        with self.assertRaises(ValueError):parse_action('RETURN_ITEM barbell\nWAIT')
    def test_unrelated_human_grasp_does_not_block_robot_parallel_preparation(self):
        robot=SimpleNamespace(snap_idx=None,snapped_marker_id=None,is_grasped=False)
        human=SimpleNamespace(snap_idx=41,snapped_marker_id=None,is_grasped=True)
        attachment=TaskAttachmentV2.__new__(TaskAttachmentV2)
        attachment.manager=robot;attachment.object_id=42
        attachment.w=SimpleNamespace(sim=object())
        attachment.contract=SimpleNamespace(check=lambda:None,slots=lambda sim:[(0,0,robot),(1,0,human)])
        self.assertEqual(len(attachment.owners(False)),2)
        human.snap_idx=42
        with self.assertRaises(RuntimeError):attachment.owners(False)
    def test_initial_floor_uses_one_ray_per_fixed_point_and_preserves_rejection(self):
        from household_state_bench.exercise_world_v2 import ExerciseWorldV2
        layout=json.loads((ROOT/'benchmark/scenarios/home_exercise_v1/layout_candidate_v2.json').read_text(encoding='utf-8'))
        world=ExerciseWorldV2.__new__(ExerciseWorldV2);world.layout=copy.deepcopy(layout)
        world.mn=SimpleNamespace(Vector3=lambda *args:list(args[0]) if len(args)==1 else list(args))
        world.hs=SimpleNamespace(stage_id=-1,geo=SimpleNamespace(Ray=lambda origin,direction:(origin,direction)))
        world.actor=lambda uid:SimpleNamespace(sim_obj=SimpleNamespace(object_id=uid+100,link_object_ids={}))
        calls=[];records=[]
        world.write=lambda name,value:records.append(copy.deepcopy(value))
        world.sim=SimpleNamespace(cast_ray=lambda ray:(calls.append(ray) or SimpleNamespace(hits=[SimpleNamespace(object_id=-1,point=[ray[0][0],.01,ray[0][2]])])))
        world.bind_declared_floor_once()
        self.assertEqual(len(calls),5);self.assertEqual(world.layout['floor_y'],.01)
        self.assertEqual(records[-1]['status'],'MEASURED_INITIAL_FLOOR_ONLY')
        world.layout=copy.deepcopy(layout);calls.clear();records.clear()
        world.sim.cast_ray=lambda ray:(calls.append(ray) or SimpleNamespace(hits=[SimpleNamespace(object_id=-1,point=[0,.30,0])]))
        with self.assertRaises(RuntimeError):world.bind_declared_floor_once()
        self.assertEqual(len(calls),1);self.assertEqual(records[-1]['status'],'PARTIAL')
        self.assertEqual(records[-1]['zones']['lift_zone']['actual_point'][1],.30)
    def test_native_navmesh_xz_and_human_measured_support_height_are_distinct(self):
        import numpy as np
        import uuid
        folder=ROOT/'build'/('route_height_'+uuid.uuid4().hex);folder.mkdir(parents=True)
        try:
            snapped=np.array([-5.2,.1776,-2.65]);start=np.array([-5.2,.18,-3.8])
            def find(path):
                path.points=[start.copy(),snapped.copy()];path.geodesic_distance=1.15;return True
            world=SimpleNamespace(np=np,tick=0,out=folder,robot_navmesh_floor_delta=.1774,
                actor=lambda uid:SimpleNamespace(base_pos=start.copy()),
                mn=SimpleNamespace(Vector3=lambda v:np.asarray(v,dtype=float)),
                hs=SimpleNamespace(ShortestPath=SimpleNamespace),
                sim=SimpleNamespace(pathfinder=SimpleNamespace(snap_point=lambda target:snapped.copy(),find_path=find)))
            trial=ExerciseReferenceV2.__new__(ExerciseReferenceV2);trial.w=world;trial.route_rows=[]
            trial.flow=SimpleNamespace(private_audit=lambda:dict(departed=True))
            human=trial.route(1,[-5.2,.2062,-2.65]);robot=trial.route(0,[-5.2,.2062,-2.65])
            self.assertEqual(human[-1].tolist(),[-5.2,.2062,-2.65])
            self.assertEqual(robot[-1].tolist(),snapped.tolist())
            self.assertEqual(trial.route_rows[0]['points'][-1],snapped.tolist())
        finally:
            for file in folder.iterdir():file.unlink()
            folder.rmdir()

    def test_qwen_wait_never_falls_back_to_private_reference_action(self):
        reference=ExerciseReferenceV2.__new__(ExerciseReferenceV2)
        reference.w=SimpleNamespace(tick=2)
        objects={k:dict(used=False,zone='equipment_storage',claim=None) for k in ('barbell','yoga_block','hand_towel')}
        reference.flow=SimpleNamespace(private_audit=lambda:dict(objects=objects,departed=False),claim_transport=lambda *a:(_ for _ in ()).throw(AssertionError('No reference action fallback')))
        reference.robot_policy='qwen';reference.next_decision_tick=0;reference.qwen_client=SimpleNamespace(count=0)
        reference.qwen_action=lambda:('WAIT',None);reference.robot_job=None
        reference.start_robot()
        self.assertIsNone(reference.robot_job);self.assertEqual(reference.next_decision_tick,12)

if __name__=='__main__':unittest.main()
