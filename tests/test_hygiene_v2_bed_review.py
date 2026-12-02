"""Synthetic CPU boundary fixtures, never actual geometry/review evidence."""
import copy
import hashlib
import json
from pathlib import Path
import unittest
import uuid

from household_state_bench.hygiene_v2_bed_review import (
    BedReviewBlocked, build_reviewed_bed_geometry, write_reviewed_bed_geometry)
from household_state_bench.hygiene_v2_native_scene import reviewed_bed_evidence


class BedReviewBoundaryTests(unittest.TestCase):
    def setUp(self):
        workspace_tmp=Path(__file__).resolve().parents[1]/'build/hygiene-v2/cpu-boundary-temp'
        # Retain tiny clearly synthetic fixtures. Windows sandbox TemporaryDirectory
        # private ACLs are inaccessible here; no recursive permission edits/deletes.
        self.root = (workspace_tmp/('bed_review_'+uuid.uuid4().hex)).resolve()
        self.assertTrue(self.root.is_relative_to(workspace_tmp.resolve()))
        self.root.mkdir(parents=True,exist_ok=False)
        self.raw = dict(status='RAW_BED_GEOMETRY_NOT_REVIEWED', scene_id='102817140', object_id='bed_45',
            native_id=45, handle='CPU_SYNTHETIC_BED_NOT_ACTUAL', translation_world_m=[0., .7, 0.],
            world_transform_rows=[[1,0,0,0],[0,1,0,.7],[0,0,1,0],[0,0,0,1]],
            actual_world_bounds_min=[-1., 0., -1.2], actual_world_bounds_max=[1., 1., 1.2],
            read_native_time_seconds=0., center_support_ray=dict(query_count=1,direction_world=[0,-1,0],
                first_named_upward_hit_world_m=[0,.9,0],
                hits=[dict(object_id=45,point_world_m=[0,.9,0],normal=[0,1,0],distance=.2)]))
        folder=self.root/'geometry_images';folder.mkdir()
        images=[]
        from PIL import Image
        for view in ('overhead','side'):
            p=folder/('bed_'+view+'.png');Image.new('RGB',(2,2),(15,25,35)).save(p)
            images.append(dict(view=view,path=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                diagnostic_only_not_model_input=True,cameras={'bird':{'synthetic':True,'width':2,'height':2}},native_time_seconds=0.))
        self.metadata=self.write('geometry_images/metadata.json',dict(status='FIXED_RAW_BED_CAMERAS_NOT_POSE_VALIDATION',images=images))
        self.raw_pin=self.write('bed_geometry_raw.json',self.raw)
        self.review=dict(kind='EXPLICIT_BED_GEOMETRY_REVIEW_V1',status='REVIEWED_EXPLICIT_CANDIDATE_NOT_NATIVE_FIT',
            reviewer='CPU_TEST_FIXTURE_NOT_HUMAN_REVIEW',raw_geometry_sha256=self.raw_pin['sha256'],
            scene_id='102817140',bed_handle=self.raw['handle'],geometry_images=self.metadata,
            mattress_support_selection=dict(raw_field='center_support_ray.first_named_upward_hit_world_m',point_world_m=[0,.9,0]),
            head_choice=dict(selected=True,selection_basis='ACTUAL_FIXED_BED_IMAGES_AND_RAW_GEOMETRY',direction_world=[0,0,1]),
            mattress_usable_world_bounds=dict(min=[-.8,.9,-1.],max=[.8,.9,1.]),human_entry_floor_xz_m=[1.2,0.])

    def write(self,name,value):
        p=self.root/name;p.write_text(json.dumps(value),encoding='utf-8')
        return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

    def build(self):
        return build_reviewed_bed_geometry(self.raw_pin,self.write('review.json',self.review))

    def test_complete_explicit_fixture_links_current_world_and_never_claims_fit(self):
        proof=self.build()
        self.assertFalse(proof['native_motion_fit_verified']);self.assertFalse(proof['native_ready'])
        geometry=reviewed_bed_evidence(self.raw,proof)
        self.assertEqual(geometry['mattress_support_world_m'],[0.,.9,0.])
        changed=copy.deepcopy(self.raw);changed['world_transform_rows'][0][3]=.01
        with self.assertRaisesRegex(ValueError,'differs'):reviewed_bed_evidence(changed,proof)

    def test_unknown_head_or_body_com_support_is_blocked(self):
        self.review['head_choice']['selected']=False
        with self.assertRaisesRegex(BedReviewBlocked,'head is unknown'):self.build()
        self.review['head_choice']['selected']=True
        self.review['mattress_support_selection']['point_world_m']=[0,.7,0]
        with self.assertRaisesRegex(BedReviewBlocked,'actual center ray'):self.build()

    def test_occluding_foreign_ray_cannot_qualify_a_lower_named_plane(self):
        self.raw['center_support_ray']['hits'].insert(0,dict(object_id=99,point_world_m=[0,1,0],normal=[0,1,0],distance=.1))
        self.raw_pin=self.write('bed_geometry_raw.json',self.raw);self.review['raw_geometry_sha256']=self.raw_pin['sha256']
        with self.assertRaisesRegex(BedReviewBlocked,'occluding'):self.build()

    def test_mattress_bounds_or_floor_entry_cannot_be_invented(self):
        self.review['mattress_usable_world_bounds']['max'][0]=1.5
        with self.assertRaisesRegex(BedReviewBlocked,'exceeds'):self.build()
        self.review['mattress_usable_world_bounds']['max'][0]=.8
        self.review['human_entry_floor_xz_m']=[0,0]
        with self.assertRaisesRegex(BedReviewBlocked,'inside the mattress'):self.build()

    def test_changed_input_bytes_and_output_overwrite_are_rejected(self):
        pin=self.write('review.json',self.review)
        target=self.root/'fresh_proof.json'
        write_reviewed_bed_geometry(self.raw_pin,pin,target)
        with self.assertRaises(FileExistsError):write_reviewed_bed_geometry(self.raw_pin,pin,target)
        (self.root/'geometry_images/bed_side.png').write_bytes(b'changed')
        with self.assertRaisesRegex(BedReviewBlocked,'image bytes changed'):
            build_reviewed_bed_geometry(self.raw_pin,pin)

    def test_text_bytes_and_camera_dimension_mismatch_are_not_image_evidence(self):
        metadata=json.loads((self.root/'geometry_images/metadata.json').read_text(encoding='utf-8'))
        p=self.root/'geometry_images/bed_overhead.png';p.write_bytes(b'CPU_SYNTHETIC_IMAGE_NOT_NATIVE')
        metadata['images'][0]['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
        self.review['geometry_images']=self.write('geometry_images/metadata.json',metadata)
        with self.assertRaisesRegex(BedReviewBlocked,'PNG decode failed'):self.build()
        from PIL import Image
        Image.new('RGB',(2,2),(15,25,35)).save(p)
        metadata['images'][0]['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
        metadata['images'][0]['cameras']['bird']['width']=3
        self.review['geometry_images']=self.write('geometry_images/metadata.json',metadata)
        with self.assertRaisesRegex(BedReviewBlocked,'dimensions differ'):self.build()


if __name__=='__main__':unittest.main()
