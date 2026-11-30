"""CPU-only public region grounding, preserved V1 and no private action mask."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import uuid

from household_state_bench.family_qwen_policy import action_catalog, build_request
from household_state_bench.family_visualization import export_model_input_sample, load_inference_protocol
from household_state_bench.native_family_qwen import add_public_region_anchors

ROOT=Path(__file__).resolve().parents[1]
V1_SHA='fd682c425056d65a4718198a0d54af74626aed4bd6be927f8f8f01d2126f2762'
REGIONS={'pack_station','ready_station','entrance'}


class FamilyPublicRegionsTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.out=ROOT/'build/family-region-tests'/uuid.uuid4().hex;self.out.mkdir(parents=True)
        self.raw={name:Image.new('RGB',(480,320),(i*60,60,30))for i,name in enumerate(('bird','human','robot'))}
        self.capture=dict(frames=self.raw,projected_labels=[
            dict(key='backpack',label='SECRET_READY_FLAG',current_state='SECRET_FUTURE',x=200,y=100,on_screen=True),
            *[dict(key=key,label='SECRET_NEXT_HUMAN',current_state='SECRET_READY',x=x,y=y,on_screen=True)
              for key,x,y in [('pack_station',80,60),('ready_station',300,60),('entrance',360,270)]],
            dict(key='private_next_target',label='SECRET_PLAN',x=30,y=30,on_screen=True)])
        self.current={'tick':1,'native_time_seconds':.1,'frame_id':1,'ack_id':0,
                      'robot_action':'idle','human_action':'moving','captions':[],'current_objects':[]}

    def test_v1_bytes_and_default_behavior_remain_preserved(self):
        a=ROOT/'benchmark/scenarios/family_travel_packing_v2/inference_protocol.json'
        b=ROOT/'src/household_state_bench/data/scenarios/family_travel_packing_v2/inference_protocol.json'
        self.assertEqual(a.read_bytes(),b.read_bytes())
        self.assertEqual(hashlib.sha256(a.read_bytes()).hexdigest(),V1_SHA)
        export_model_input_sample(self.out/'v1',self.capture,self.current)
        record=json.loads((self.out/'v1/metadata.json').read_text(encoding='utf-8'))
        self.assertEqual([r['id']for r in record['identity_captions']],['backpack'])
        self.assertNotIn('protocol_version',record)

    def test_v2_only_adds_three_static_region_names_and_keeps_actions(self):
        v1,v2=load_inference_protocol(),load_inference_protocol('v2')
        self.assertEqual(v1['object_ids'],v2['object_ids']);self.assertEqual(len(v2['object_ids']),16)
        self.assertEqual(action_catalog(v1),action_catalog(v2));self.assertEqual(len(action_catalog(v2)),29)
        self.assertEqual(set(v2['public_region_ids']),REGIONS)
        self.assertFalse(any('SUPPLY_ITEM '+key in action_catalog(v2)for key in REGIONS))
        before={key:image.tobytes()for key,image in self.raw.items()}
        export_model_input_sample(self.out/'v2',self.capture,self.current,protocol_version='v2')
        record=json.loads((self.out/'v2/metadata.json').read_text(encoding='utf-8'))
        self.assertEqual(record['protocol_version'],'v2')
        self.assertEqual({r['id']for r in record['public_region_captions']},REGIONS)
        self.assertEqual(record['model_image_order'],['bird','human','robot'])
        self.assertEqual([r['path']for r in record['model_images']],['model_bird.png','human.png','robot.png'])
        self.assertEqual(before,{key:image.tobytes()for key,image in self.raw.items()})
        text=(self.out/'v2/prompt.txt').read_text(encoding='utf-8')+(self.out/'v2/metadata.json').read_text(encoding='utf-8')
        self.assertNotIn('SECRET',text);self.assertNotIn('private_next_target',text)
        payload,info=build_request(self.out/'v2',[],v2)
        self.assertEqual(info['static_action_count'],29)
        self.assertEqual(len(payload['messages'][0]['content']),4)

    def test_missing_or_duplicate_region_is_rejected_before_export(self):
        for mode in ('missing','duplicate'):
            capture=deepcopy(self.capture)
            if mode=='missing':capture['projected_labels']=[r for r in capture['projected_labels']if r['key']!='entrance']
            else:capture['projected_labels'].append(dict(key='entrance',x=380,y=250,on_screen=True))
            with self.assertRaisesRegex(ValueError,'three'):
                export_model_input_sample(self.out/mode,capture,self.current,protocol_version='v2')
            self.assertFalse((self.out/mode).exists())

    def test_v2_raw_ablation_keeps_exact_three_raws_without_region_overlay(self):
        export_model_input_sample(self.out/'raw',self.raw,self.current,protocol_version='v2',condition='raw_vision')
        record=json.loads((self.out/'raw/metadata.json').read_text(encoding='utf-8'))
        self.assertEqual(record['raw_images'],record['model_images'])
        self.assertEqual(record['public_region_captions'],[])
        self.assertFalse((self.out/'raw/model_bird.png').exists())

    def test_actual_geometry_anchor_projection_never_reads_private_human(self):
        class Forbidden:
            def __getattr__(self,key):raise AssertionError('Private human/evaluator access: '+key)
        identity=[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]
        capture=deepcopy(self.capture)
        capture['cameras']={'bird':{'view':identity,'projection':identity,'width':480,'height':320}}
        world=SimpleNamespace(centers={'work':[-.5,.1,0.],'completed':[.5,.1,0.]},
            tops={'work':.3,'completed':.4},entry_centers={'bagA':[-.2,.5],'bagB':[.2,.5]},
            entry_floor_y={'bagA':0.,'bagB':.02},flow=Forbidden(),jobs=Forbidden(),private_policy=Forbidden())
        before=deepcopy(capture['projected_labels'])
        result=add_public_region_anchors(capture,world)
        rows={r['key']:r for r in result['projected_labels']if r['key']in REGIONS}
        self.assertEqual(rows['pack_station']['world_point'],[-.5,.32,0.])
        self.assertEqual(rows['ready_station']['world_point'],[.5,.42000000000000004,0.])
        self.assertEqual(rows['entrance']['world_point'],[0.,.03,.5])
        self.assertTrue(all(row['on_screen']for row in rows.values()))
        self.assertEqual(capture['projected_labels'],before)
        self.assertEqual(rows,{r['key']:r for r in add_public_region_anchors(capture,world)['projected_labels']if r['key']in REGIONS})

    def test_v2_source_and_packaged_protocol_bytes_match(self):
        a=ROOT/'benchmark/scenarios/family_travel_packing_v2/inference_protocol_v2.json'
        b=ROOT/'src/household_state_bench/data/scenarios/family_travel_packing_v2/inference_protocol_v2.json'
        self.assertEqual(a.read_bytes(),b.read_bytes())


if __name__=='__main__':unittest.main()
