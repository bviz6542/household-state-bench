"""Real exporter + native-facts adapter integration; synthetic CPU world only."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import uuid

from household_state_bench.family_qwen_policy import build_request
from household_state_bench.family_visualization import load_inference_protocol
from household_state_bench.native_family_qwen import export_decision_input

ROOT=Path(__file__).resolve().parents[1]


class World:
    items={'toiletry_bag':SimpleNamespace(object_id=11,translation=[1.,.8,2.]),
           'snack_cup':SimpleNamespace(object_id=12,translation=[2.,.8,3.])}
    def grasp(self,uid):return SimpleNamespace(is_grasped=False)
    def supported(self,key,surface):return surface=='work'
    def __getattr__(self,key):raise AssertionError('Private or undeclared world access: '+key)


class ForbiddenWorld:
    def __getattr__(self,key):raise AssertionError('Baseline must not read native state: '+key)


class NativeInputIntegrationTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.out=ROOT/'build/native-input-integration-tests'/uuid.uuid4().hex;self.out.mkdir(parents=True)
        self.capture=dict(frames={name:Image.new('RGB',(480,320),(i*50,50,50))for i,name in enumerate(('bird','human','robot'))},
            cameras={'bird':{}},projected_labels=[dict(key=key,x=x,y=y,on_screen=True)for key,x,y in
                [('pack_station',60,50),('ready_station',300,50),('entrance',360,270),('toiletry_bag',200,100)]])
        self.current=dict(tick=7,native_time_seconds=.7,frame_id=7,ack_id=0,current_objects=[],
                          robot_action='idle',human_action='SECRET_NEXT_BAG',captions=['SECRET_FUTURE_POLICY'])
        self.provenance=dict(source_run_id='CPU_FIXTURE',source_frame_id=7,camera_metadata=self.capture['cameras'],
                             ack_record_path='robot_feedback.json')

    def test_actual_v3_export_accepts_base_provenance_and_saves_native_sidecar(self):
        before=deepcopy(self.current);sample=self.out/'diagnostic'
        export_decision_input(sample,self.capture,self.current,World(),condition='native_state_diagnostic',
                              protocol_version='v3',frame_provenance=self.provenance)
        metadata=json.loads((sample/'metadata.json').read_text(encoding='utf-8'))
        sidecar=json.loads((sample/'native_state_provenance.json').read_text(encoding='utf-8'))
        self.assertEqual(metadata['current_source_provenance'],self.provenance)
        self.assertNotIn('state_assistance',metadata['current_source_provenance'])
        self.assertTrue(metadata['privileged_current_state']);self.assertEqual(metadata['protocol_version'],'v3')
        self.assertEqual(sidecar['kind'],'PRIVILEGED_NATIVE_CURRENT_STATE_ASSISTANCE')
        self.assertFalse(sidecar['future_human_plan_included'])
        self.assertEqual(self.current,before)
        payload,_=build_request(sample,[],load_inference_protocol('v3'))
        text=json.dumps(payload)
        self.assertNotIn('SECRET',text);self.assertNotIn('state_assistance',text)
        self.assertNotIn('PRIVILEGED_NATIVE_CURRENT_STATE_ASSISTANCE',text)
        self.assertIn('PRIVILEGED NATIVE CURRENT STATE',payload['messages'][0]['content'][-1]['text'])
        self.assertEqual(len(payload['messages'][0]['content']),4)

    def test_exporter_whitelist_stays_strict_and_sidecar_follows_valid_export(self):
        sample=self.out/'bad'
        with self.assertRaisesRegex(ValueError,'Provenance'):
            export_decision_input(sample,self.capture,self.current,World(),condition='native_state_diagnostic',
                protocol_version='v3',frame_provenance={**self.provenance,'state_assistance':{'secret':'forbidden'}})
        self.assertFalse(sample.exists())

    def test_baseline_gets_no_native_state_or_sidecar_and_images_match_diagnostic(self):
        baseline=self.out/'baseline';diagnostic=self.out/'diagnostic'
        export_decision_input(baseline,self.capture,self.current,ForbiddenWorld(),condition='identity_captioned',
                              protocol_version='v2',frame_provenance=self.provenance)
        export_decision_input(diagnostic,self.capture,self.current,World(),condition='native_state_diagnostic',
                              protocol_version='v3',frame_provenance=self.provenance)
        self.assertFalse((baseline/'native_state_provenance.json').exists())
        for name in ('bird.png','human.png','robot.png','model_bird.png'):
            self.assertEqual((baseline/name).read_bytes(),(diagnostic/name).read_bytes())


if __name__=='__main__':unittest.main()
