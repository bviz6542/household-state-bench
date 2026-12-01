"""Current raw handoff, no hidden state, no encoded-frame or native-time advance."""
import ast
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from household_state_bench.dinner_visualization import DinnerRecorder


class CurrentPoseOnly:
    washing_object=None
    chopping_object=None
    def __getattr__(self,name):
        raise AssertionError('Model raw capture read hidden/progress field '+name)


class DinnerModelCaptureTests(unittest.TestCase):
    def recorder(self,flow=None,mode='scripted_reference'):
        root=Path(__file__).parents[1]/'build/test-dinner-model-capture'/uuid.uuid4().hex;root.mkdir(parents=True)
        clock=[1.2]
        objects={'meal_pot':SimpleNamespace(translation=[1.,1.,2.]),'hidden_consumed':SimpleNamespace(translation=[1.,-1000.,2.])}
        flow=CurrentPoseOnly()if flow is None else flow
        recorder=DinnerRecorder(SimpleNamespace(get_world_time=lambda:clock[0]),objects,{},flow,root,root,
                                ingredients=(),settings=(),containers={},robot_controller=mode)
        recorder.actor=lambda uid:{}
        self.addCleanup(recorder.close)
        return recorder,root,clock

    def raw(self):
        from PIL import Image
        return dict(frames={key:Image.new('RGB',(100,60),(10,20,30))for key in ('bird','human','robot')},
                    cameras={key:{'eye':[1,2,3],'target':[0,0,.01]}for key in ('bird','human','robot')},
                    projected_labels=[],visualizers={})

    def test_model_handoff_has_no_gt_caption_progress_or_encoded_frame_side_effect(self):
        recorder,root,clock=self.recorder();raw=self.raw();recorder.frame_id=7
        with patch('household_state_bench.family_visualization.capture_native_views',return_value=raw), \
                patch('household_state_bench.family_visualization.compose_frame',side_effect=AssertionError('Model capture composed viewer')):
            result=recorder.capture_for_model(12)
        self.assertEqual(set(result),{'frames','cameras','identity_positions','operator_stove_closeup','tick','native_time_seconds','frame_id'})
        self.assertEqual((result['tick'],result['native_time_seconds'],result['frame_id']),(12,1.2,7))
        self.assertEqual(result['identity_positions'],[{'key':'meal_pot','world_point':[1.,1.,2.]}])
        self.assertIsNone(result['operator_stove_closeup'])
        self.assertEqual(recorder.frame_id,7);self.assertEqual(recorder.records,[]);self.assertEqual(recorder.samples,set())
        self.assertIsNone(recorder._previous_recorded_raw)
        self.assertFalse((root/'raw_view_samples').exists())
        self.assertEqual((root/'frame_metadata.jsonl').read_bytes(),b'')
        result['frames']['bird'].paste((255,0,0),(0,0,100,60))
        result['cameras']['bird']['eye'][0]=999
        self.assertEqual(raw['frames']['bird'].getpixel((0,0)),(10,20,30))
        self.assertEqual(raw['cameras']['bird']['eye'][0],1)

    def test_current_human_work_camera_is_allowed_without_reading_readiness(self):
        flow=CurrentPoseOnly();flow.washing_object='meal_pot'
        recorder,_,_=self.recorder(flow);raw=self.raw()
        with patch('household_state_bench.family_visualization.capture_native_views',return_value=raw)as capture, \
                patch.object(recorder,'frame_current_work')as work:
            result=recorder.capture_for_model(12)
        self.assertEqual(capture.call_args.kwargs['human_work_target'],[1.,1.,2.])
        work.assert_called_once_with(raw,'meal_pot')
        self.assertNotIn('human_action',result)

    def test_fourth_source_stays_separate_frozen_and_same_instant(self):
        from PIL import Image
        recorder,_,_=self.recorder();raw=self.raw()
        stove=dict(image=Image.new('RGB',(600,600),(40,50,60)),camera={'eye':[2,2,2]},tick=12,
                   native_time_seconds=1.2,frame_id=0,operator_only=True,model_input=False)
        def attach(capture,**kw):capture['operator_stove_closeup']=stove
        with patch('household_state_bench.family_visualization.capture_native_views',return_value=raw), \
                patch.object(recorder,'capture_operator_stove',side_effect=attach):
            result=recorder.capture_for_model(12)
        self.assertEqual(len(result['frames']),3);self.assertEqual(len(result['cameras']),3)
        self.assertTrue(result['operator_stove_closeup']['operator_only'])
        self.assertFalse(result['operator_stove_closeup']['model_input'])
        result['operator_stove_closeup']['image'].paste((0,0,0),(0,0,600,600))
        self.assertEqual(stove['image'].getpixel((0,0)),(40,50,60))
        stove['tick']=13
        with patch('household_state_bench.family_visualization.capture_native_views',return_value=raw), \
                patch.object(recorder,'capture_operator_stove',side_effect=attach),self.assertRaises(RuntimeError):
            recorder.capture_for_model(12)

    def test_native_time_advance_or_extra_main_camera_fails_closed(self):
        recorder,_,clock=self.recorder();raw=self.raw()
        def moving(*args,**kwargs):clock[0]=1.3;return raw
        with patch('household_state_bench.family_visualization.capture_native_views',side_effect=moving),self.assertRaises(RuntimeError):
            recorder.capture_for_model(12)
        raw=self.raw();raw['cameras']['oracle_progress']={}
        with patch('household_state_bench.family_visualization.capture_native_views',return_value=raw),self.assertRaises(RuntimeError):
            recorder.capture_for_model(13)

    def test_default_viewer_title_metadata_and_sampling_stay_scripted(self):
        from PIL import Image
        flow=SimpleNamespace(washing_object=None,chopping_object=None,cooking=False,washed=set(),chopped=set(),
                             locations={},meal_ready=False,meal_served=False)
        for mode,title in (('scripted_reference','Dinner preparation | SCRIPTED REFERENCE'),
                           ('frozen_qwen27b','Dinner preparation | FROZEN QWEN27B')):
            recorder,root,_=self.recorder(deepcopy(flow),mode);raw=self.raw()
            with patch('household_state_bench.family_visualization.capture_native_views',return_value=raw), \
                    patch('household_state_bench.family_visualization.compose_frame',return_value=Image.new('RGB',(1600,1200)))as compose:
                recorder.capture(tick=0)
            self.assertEqual(compose.call_args.kwargs['title'],title)
            metadata=json.loads((root/'frame_metadata.jsonl').read_text())
            self.assertEqual(metadata['frame_id'],0);self.assertEqual(recorder.frame_id,1)
            self.assertTrue((root/'raw_view_samples/initial/metadata.json').is_file())
            if mode=='scripted_reference':
                self.assertNotIn('mode',metadata)
                self.assertEqual(metadata['captions'][1],'Kinematic native transport; no VLM or RL result.')
            else:
                self.assertEqual(metadata['robot_controller'],'frozen_qwen27b')
                self.assertIn('Frozen Qwen27B',metadata['captions'][1])
            self.assertFalse(metadata['model_input'])

    def test_invalid_mode_tick_and_python39_source(self):
        with self.assertRaises(ValueError):self.recorder(mode='unknown_controller')
        recorder,_,_=self.recorder()
        for tick in (-1,True,1.2):
            with self.subTest(tick=tick),self.assertRaises(ValueError):recorder.capture_for_model(tick)
        path=Path(__file__).parents[1]/'src/household_state_bench/dinner_visualization.py'
        ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,9))


if __name__=='__main__':unittest.main()
