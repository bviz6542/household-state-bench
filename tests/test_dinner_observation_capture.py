"""Raw transition samples and static planning only; no native readability claim."""
import ast
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import uuid
from unittest.mock import patch

from household_state_bench.dinner_visualization import (
    DinnerRecorder, PUBLIC_DINNER_STATIONS, public_station_camera_plan, audit_public_station_projection,
)


class DinnerObservationCapture(unittest.TestCase):
    def recorder(self):
        root = Path(__file__).parents[1]/'build/test-dinner-observation'/uuid.uuid4().hex
        root.mkdir(parents=True)
        recorder = DinnerRecorder(SimpleNamespace(), {}, {}, SimpleNamespace(), root, root,
                                  ingredients=(), settings=(), containers={})
        self.addCleanup(recorder.close)
        return recorder, root

    def capture(self, color):
        from PIL import Image
        return dict(frames={key:Image.new('RGB', (20, 12), color) for key in ('bird','human','robot')},
                    cameras={key:dict(eye=[0,3,0],target=[0,0,.01])for key in ('bird','human','robot')})

    def test_actual_last_recorded_pre_and_first_post_are_preserved_without_frame_changes(self):
        from PIL import Image
        recorder, root = self.recorder()
        pre = self.capture((12,34,56))
        recorder.observe_ready_boundary(pre, tick=39, native_time_seconds=3.9, frame_id=39,
                                       ready=False, record=True, final_hold=False)
        # Reuse/mutate input objects to prove the buffered previous pixels freeze.
        pre['frames']['bird'].paste((250,0,0),(0,0,20,12))
        recorder.observe_ready_boundary(self.capture((0,255,0)), tick=39, native_time_seconds=3.9, frame_id=40,
                                       ready=False, record=False, final_hold=False)
        recorder.observe_ready_boundary(self.capture((76,54,32)), tick=40, native_time_seconds=4., frame_id=40,
                                       ready=True, record=True, final_hold=False)
        qa = json.loads((root/'meal_ready_triplet_qa.json').read_text())
        self.assertEqual((qa['before']['tick'],qa['after']['tick']),(39,40))
        self.assertEqual(Image.open(root/'raw_view_samples/before_meal_ready/bird.png').getpixel((0,0)),(12,34,56))
        self.assertEqual(Image.open(root/'raw_view_samples/after_meal_ready/human.png').getpixel((0,0)),(76,54,32))
        self.assertFalse(qa['model_input'] or qa['readiness_used_for_camera_selection'] or qa['public_camera_plan_applied'])
        self.assertEqual(recorder.frame_id,0)
        self.assertEqual(recorder.records,[])
        frozen = (root/'meal_ready_triplet_qa.json').read_bytes()
        recorder.observe_ready_boundary(self.capture((0,0,0)), tick=41,native_time_seconds=4.1,frame_id=41,
                                       ready=True,record=True,final_hold=True)
        self.assertEqual((root/'meal_ready_triplet_qa.json').read_bytes(),frozen)

    def test_missing_pre_frame_is_reported_not_synthesized(self):
        recorder,root=self.recorder()
        recorder.observe_ready_boundary(self.capture((1,2,3)),tick=8,native_time_seconds=.8,frame_id=8,
                                       ready=True,record=True,final_hold=False)
        qa=json.loads((root/'meal_ready_triplet_qa.json').read_text())
        self.assertEqual(qa['status'],'MISSING_PRE_READY_RECORDED_FRAME')
        self.assertIsNone(qa['before'])
        self.assertFalse((root/'raw_view_samples/before_meal_ready').exists())

    def test_capture_never_changes_bird_for_hidden_ready_transition(self):
        from PIL import Image
        recorder,root=self.recorder()
        clock=[3.9]
        recorder.sim.get_world_time=lambda:clock[0]
        recorder.actor=lambda uid:{}
        recorder.flow=SimpleNamespace(washing_object=None,chopping_object=None,cooking=True,
            washed=set(),chopped=set(),locations={},meal_ready=False,meal_served=False)
        capture=self.capture((1,2,3));capture['visualizers']={};capture['projected_labels']=[]
        original=deepcopy(recorder.overhead)
        with patch('household_state_bench.family_visualization.capture_native_views',return_value=capture) as native_capture, \
                patch('household_state_bench.family_visualization.compose_frame',return_value=Image.new('RGB',(1600,1200))):
            recorder.capture(tick=39)
            recorder.flow.meal_ready=True;recorder.flow.cooking=False;clock[0]=4.
            recorder.capture(tick=40)
        self.assertEqual([call.kwargs['overhead']for call in native_capture.call_args_list],[original,original])
        self.assertEqual(recorder.overhead,original)
        self.assertTrue((root/'raw_view_samples/after_meal_ready/metadata.json').is_file())

    def test_static_candidate_uses_only_frozen_public_geometry_and_is_not_applied(self):
        stations={name:[i,.8,-i]for i,name in enumerate(PUBLIC_DINNER_STATIONS)}
        original=deepcopy(stations)
        plan=public_station_camera_plan(stations)
        stations['stove'][0]=999
        self.assertEqual(plan['public_station_anchors']['stove'],original['stove'])
        self.assertEqual(plan['status'],'UNVALIDATED_CANDIDATE_PLAN_NOT_APPLIED')
        self.assertFalse(plan['selected_at_setup'] or plan['native_occlusion_tested'] or plan['full_dining_surface_bounds_supplied'])
        with self.assertRaises(ValueError):
            public_station_camera_plan(dict(original, selected_private_policy=[0,0,0]))

    def test_actual_projection_reports_out_of_frame_and_does_not_certify_hood_visibility(self):
        # Valid perspective matrices looking down -Z. One anchor lies outside.
        camera=dict(width=100,height=100,view=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
                    projection=[[1,0,0,0],[0,1,0,0],[0,0,-1,-.2],[0,0,-1,0]])
        audit=audit_public_station_projection({'stove':[0,0,-1],'dining_table':[10,0,-1]},camera)
        self.assertTrue(audit['station_anchors']['stove']['on_screen'])
        self.assertFalse(audit['all_station_anchors_in_frame'])
        self.assertFalse(audit['native_occlusion_tested'])
        self.assertIsNone(audit['full_dining_surface_in_frame'])
        self.assertIn('UNVALIDATED',audit['pot_contents_readability'])
        absent=audit_public_station_projection({'stove':[0,0,-1]}, {})
        self.assertIsNone(absent['all_station_anchors_in_frame'])

    def test_recording_source_and_one_native_constructor_call_parse_as_python39(self):
        root=Path(__file__).parents[1]
        for name in ('dinner_visualization.py','native_dinner_reference.py'):
            ast.parse((root/'src/household_state_bench'/name).read_text(encoding='utf-8'),feature_version=(3,9))


if __name__=='__main__':unittest.main()
