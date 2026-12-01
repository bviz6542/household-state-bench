"""Fixed crop pixel/source/privacy checks with CPU image fixtures only."""
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import uuid

from household_state_bench.dinner_qwen_policy import digest
from household_state_bench.dinner_stove_crop import build_crop_probe_sample, SCHEMA

ROOT = Path(__file__).resolve().parents[1]


class DinnerStoveCropTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image, ImageDraw
        self.base=ROOT/'build/dinner-stove-crop-tests'/uuid.uuid4().hex
        self.original=self.base/'original';self.original.mkdir(parents=True)
        self.stove=Image.new('RGB',(600,600),'orange')
        draw=ImageDraw.Draw(self.stove)
        for xy,color in [((280,280,290,290),'yellow'),((310,280,320,290),'green'),((295,310,305,320),'yellow')]:
            draw.ellipse(xy,fill=color)
        canvas=Image.new('RGB',(1200,800),(20,30,40));canvas.paste(self.stove,(600,100))
        canvas.save(self.original/'model_bird.png')
        rows=[]
        for view,name,color in [('bird','model_bird.png',None),('human','human.png','green'),('robot','robot.png','blue')]:
            if color:Image.new('RGB',(128,128),color).save(self.original/name)
            rows.append(dict(view=view,path=name,sha256=digest((self.original/name).read_bytes()),tick=7))
        buf=io.BytesIO();self.stove.save(buf,format='PNG');self.native_stove_bytes=buf.getvalue()
        stove_sha=digest(self.native_stove_bytes)
        native_rows=[dict(view=v,path=v+'.png',sha256='0'*64)for v in ('bird','human','robot')]
        native_rows.append(dict(view='stove',path='stove.png',sha256=stove_sha,width=600,height=600,
            tick=7,native_time_seconds=.7,frame_id=8,rgb_pixel_sha256=digest(self.stove.tobytes())))
        self.metadata=dict(schema='dinner_model_input_sample_v2',scenario_id='dinner_preparation_v4',
            protocol_version='v2',condition='identity_captioned',native_source_count=4,tick=7,
            native_time_seconds=.7,frame_id=8,viewer_progress_in_model_inputs=False,future_human_plan_included=False,
            model_image_order=['bird','human','robot'],model_images=rows,raw_images=native_rows,
            native_source_cameras={v:dict(width=600,height=600)for v in ('bird','human','robot','stove')},
            composition=dict(schema='dinner_overview_stove_composite_v2',canvas_size=[1200,800],single_projection=False,
                composite_sha256=rows[0]['sha256'],panes=[dict(source_view='bird',destination_rect=[0,175,600,450]),
                    dict(source_view='stove',destination_rect=[600,100,600,600],source_sha256=stove_sha,
                         resampling='NONE',affine=[[1,0,600],[0,1,100],[0,0,1]])]))
        self.save_metadata()

    def save_metadata(self):
        (self.original/'metadata.json').write_text(json.dumps(self.metadata),encoding='utf-8')

    def test_crop_only_changes_right_pane_preserves_originals_and_tracking_bytes(self):
        from PIL import Image
        before={p.name:digest(p.read_bytes())for p in self.original.iterdir()}
        out=self.base/'derived';m=build_crop_probe_sample(out,self.original)
        self.assertEqual(m['schema'],SCHEMA);self.assertIsNone(m['native_input_protocol_version'])
        self.assertEqual(m['model_requests_sent'],0);self.assertEqual(m['native_sources_added'],0)
        with Image.open(out/'model_bird.png')as image,Image.open(self.original/'model_bird.png')as source:
            self.assertEqual(image.crop((0,0,600,800)).tobytes(),source.crop((0,0,600,800)).tobytes())
            self.assertEqual(image.crop((600,0,1200,100)).tobytes(),source.crop((600,0,1200,100)).tobytes())
            self.assertEqual(image.crop((600,700,1200,800)).tobytes(),source.crop((600,700,1200,800)).tobytes())
            expected=self.stove.crop((200,200,400,400)).resize((600,600),Image.Resampling.LANCZOS)
            self.assertEqual(image.crop((600,100,1200,700)).tobytes(),expected.tobytes())
        for view in ('human','robot'):
            self.assertEqual((out/(view+'.png')).read_bytes(),(self.original/(view+'.png')).read_bytes())
        self.assertEqual(before,{p.name:digest(p.read_bytes())for p in self.original.iterdir()})
        self.assertFalse(m['original_source_binding']['actual_native_stove_png_available_in_original'])
        self.assertFalse(m['original_source_binding']['extracted_full_stove_png_is_original_native_png'])
        self.assertEqual(m['transform']['raw_stove_pixel_to_derived_canvas_affine'],[[3,0,0],[0,3,-500],[0,0,1]])

    def test_original_stove_pixel_evidence_must_match_before_output(self):
        self.metadata['raw_images'][-1]['rgb_pixel_sha256']='0'*64;self.save_metadata()
        out=self.base/'derived'
        with self.assertRaisesRegex(ValueError,'native stove RGB'):
            build_crop_probe_sample(out,self.original)
        self.assertFalse(out.exists())

    def test_available_native_png_hash_is_verified(self):
        (self.original/'stove.png').write_bytes(self.native_stove_bytes)
        m=build_crop_probe_sample(self.base/'first',self.original)
        self.assertTrue(m['original_source_binding']['actual_native_stove_png_available_in_original'])
        (self.original/'stove.png').write_bytes((self.original/'human.png').read_bytes())
        with self.assertRaisesRegex(ValueError,'native stove PNG'):
            build_crop_probe_sample(self.base/'second',self.original)

    def test_fixed_transform_ignores_private_state_and_makes_no_network_call(self):
        self.metadata['private_policy']='SECRET_A';self.metadata['meal_ready']=False;self.save_metadata()
        with patch('urllib.request.urlopen',side_effect=AssertionError('No model/network calls')):
            first=build_crop_probe_sample(self.base/'first',self.original)
            self.metadata['private_policy']='SECRET_B';self.metadata['meal_ready']=True;self.save_metadata()
            second=build_crop_probe_sample(self.base/'second',self.original)
        self.assertEqual(first['model_images'][0]['sha256'],second['model_images'][0]['sha256'])
        self.assertFalse(first['transform']['uses_color_segmentation_or_object_search'])
        self.assertFalse(first['transform']['uses_policy_or_semantic_state'])

    def test_no_overwrite_or_wrong_native_pane_evidence(self):
        with self.assertRaisesRegex(ValueError,'fresh separate'):
            build_crop_probe_sample(self.original,self.original)
        self.metadata['composition']['panes'][1]['resampling']='LANCZOS';self.save_metadata()
        with self.assertRaisesRegex(ValueError,'pixel-preserved'):
            build_crop_probe_sample(self.base/'bad',self.original)

    def test_crop_plan_keeps_question_model_cases_and_frozen_original_references(self):
        original=json.loads((ROOT/'configs/dinner_surface_probe_v1.plan.json').read_text(encoding='utf-8'))
        crop=json.loads((ROOT/'configs/dinner_surface_crop_probe_v1.plan.json').read_text(encoding='utf-8'))
        self.assertEqual(crop['question'],original['question']);self.assertEqual(crop['generation'],original['generation'])
        self.assertEqual(crop['model'],original['model']);self.assertEqual(crop['model_requests_sent'],0)
        self.assertEqual(crop['transform']['fixed_stove_center_crop_box'],[200,200,400,400])
        self.assertEqual([c['case_id']for c in crop['cases']],[c['case_id']for c in original['cases']])
        self.assertEqual([c['assistant_reference']for c in crop['cases']],
                         [c['assistant_reference']for c in original['cases']])


if __name__=='__main__':unittest.main()
