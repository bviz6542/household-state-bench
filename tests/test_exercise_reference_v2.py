"""New v2 CPU boundaries only. No SDK/Env/network/Popen."""
import importlib.util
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
