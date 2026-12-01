"""Meaningful paused bridge/own-feedback regressions without native/model startup."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import uuid

from household_state_bench.dinner_native_model import DinnerNativeModelLoop


class Dispatcher:
    def __init__(self):self.pending=None;self.rows=[];self.calls=[]
    @property
    def feedback(self):return deepcopy(self.rows)
    def dispatch(self,text,**kwargs):
        self.calls.append((text,kwargs));return dict(status='INVALID_OUTPUT',feedback=None)


class NativeModelBridgeTests(unittest.TestCase):
    def fixture(self):
        out=Path(__file__).resolve().parents[1]/'build'/'test-dinner-native-model'/uuid.uuid4().hex
        out.mkdir(parents=True);self.addCleanup(__import__('shutil').rmtree,out)
        self.clock=[2.];self.dispatcher=Dispatcher();self.exported=[];self.queried=[]
        camera=dict(view=[[0]*4]*4,projection=[[0]*4]*4,width=1200,height=900,
                    private_future_human_plan='POISON',progress=3)
        self.packet=dict(tick=20,native_time_seconds=2.,frame_id=21,
            frames=dict(bird='raw-bird',human='raw-human',robot='raw-robot'),
            cameras={key:deepcopy(camera)for key in ('bird','human','robot')},
            identity_positions=[dict(key='meal_pot',world_point=[0.,1.,0.])],
            operator_stove_closeup=dict(image='raw-stove',camera=deepcopy(camera),tick=20,
                native_time_seconds=2.,frame_id=21,operator_only=True,model_input=False),
            private_future_human_plan='POISON')
        def capture(**kwargs):return deepcopy(self.packet)
        self.recorder=SimpleNamespace(capture_for_model=capture)
        def exporter(sample,capture,info,**kwargs):
            Path(sample).mkdir();self.exported.append(deepcopy((capture,info,kwargs)))
        def choose(sample,feedback,protocol):
            self.queried.append(deepcopy(feedback))
            return dict(status='RESPONSE_RECEIVED',model_request_sent=True,image_groups=3,
                        raw_text='```WAIT```',parse_error='invalid',wall_seconds=.2)
        self.model=SimpleNamespace(choose=choose)
        loop=DinnerNativeModelLoop(out,port=8851,model_root='unused',region_anchors={'stove':[0,1,0]},
            native_clock=lambda:self.clock[0],max_decisions=1,model=self.model,
            protocol={'public_protocol_version':'v2'},exporter=exporter)
        return loop

    def invoke(self,loop):
        return loop.choose(tick=20,recorder=self.recorder,dispatcher=self.dispatcher,
                           event_prefix_length=7,dispatch_kwargs={'actual_locations':{}})

    def test_exact_raw_line_no_repair_and_private_operator_fields_not_exported(self):
        loop=self.fixture();self.invoke(loop)
        capture,info,kwargs=self.exported[0]
        self.assertEqual(self.dispatcher.calls[0][0],'```WAIT```')
        self.assertEqual(set(capture),{'frames','cameras','identity_positions'})
        self.assertNotIn('private_future_human_plan',json.dumps(capture))
        self.assertEqual(set(kwargs['stove_capture']),{'frame','camera','tick','native_time_seconds','frame_id'})
        self.assertEqual(info['ack_id'],7)
        self.assertTrue(loop.exhausted)
        with self.assertRaises(RuntimeError):self.invoke(loop)
        self.assertEqual(len(self.queried),1)

    def test_full_prefix_is_copied_before_capture_even_same_tick_later_feedback(self):
        loop=self.fixture();self.dispatcher.rows=[{'old':'completed-own-ACK'}]
        def capture(**kwargs):
            self.dispatcher.rows.append({'new':'same-tick-post-capture'})
            return deepcopy(self.packet)
        self.recorder.capture_for_model=capture;self.invoke(loop)
        self.assertEqual(self.exported[0][2]['own_ack_prefix'],[{'old':'completed-own-ACK'}])
        self.assertEqual(self.queried,[[{'old':'completed-own-ACK'}]])

    def test_capture_clock_movement_rejects_before_export_or_query(self):
        loop=self.fixture()
        def capture(**kwargs):self.clock[0]+=.1;return deepcopy(self.packet)
        self.recorder.capture_for_model=capture
        with self.assertRaisesRegex(RuntimeError,'capture changed'):self.invoke(loop)
        self.assertEqual((self.exported,self.queried,self.dispatcher.calls),([],[],[]))

    def test_inference_clock_movement_preserves_response_boundary_without_dispatch(self):
        loop=self.fixture();previous=self.model.choose
        def choose(*args):
            result=previous(*args);self.clock[0]+=.1;return result
        self.model.choose=choose
        with self.assertRaisesRegex(RuntimeError,'Inference advanced'):self.invoke(loop)
        self.assertEqual(len(self.queried),1);self.assertEqual(self.dispatcher.calls,[])
        self.assertEqual(loop.decisions,[])

    def test_missing_fourth_source_is_infrastructure_error_before_model_call(self):
        loop=self.fixture();self.packet['operator_stove_closeup']=None
        with self.assertRaisesRegex(RuntimeError,'no selected fixed stove'):self.invoke(loop)
        self.assertEqual(self.queried,[])

    def test_explicit_head_saves_classifier_decisions_and_rejects_generated_answer(self):
        for invalid in(False,True):
            with self.subTest(invalid=invalid):
                original=self.fixture();out=original.output/'head';out.mkdir()
                def exporter(*args,**kwargs):Path(args[0]).mkdir()
                exporter.public_protocol_version='v3'
                record=dict(status='RESPONSE_RECEIVED',model_request_sent=True,image_groups=3,raw_text='WAIT',
                    policy_kind='frozen_mlp_head',generation_mode='NONE_CLASSIFIER_ARGMAX',generated_tokens=1 if invalid else 0,
                    backbone_forward_calls=1,head_forward_calls=1,head_predictions=1,head_checkpoint_sha256='a'*64,head_config_sha256='b'*64)
                model=SimpleNamespace(head_sha='a'*64,config_sha='b'*64,choose=lambda *args:record)
                loop=DinnerNativeModelLoop(out,port=8851,model_root='unused',region_anchors={},native_clock=lambda:self.clock[0],
                    max_decisions=1,model=model,protocol={'public_protocol_version':'v3'},exporter=exporter,
                    protocol_version='v3',policy_kind='frozen_mlp_head')
                if invalid:
                    with self.assertRaisesRegex(RuntimeError,'not a generated Qwen'):self.invoke(loop)
                    self.assertEqual(self.dispatcher.calls,[])
                else:
                    self.invoke(loop);self.assertTrue((out/'head_decisions.json').is_file())
                    self.assertFalse((out/'model_decisions.json').exists());self.assertEqual(loop.decisions[0]['generated_tokens'],0)


if __name__=='__main__':unittest.main()
