"""Nine-camera/source-buffer contracts on CPU doubles; no native readability claim."""
import ast
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
import uuid

from household_state_bench.dinner_fixed_bird_camera import STATION_NAMES,public_pot_plane
from household_state_bench.dinner_stove_camera import build_stove_candidates,select_stove_closeup
from household_state_bench.dinner_visualization import DinnerRecorder


def geometry():
    stations={key:[0.,.9,0.]for key in STATION_NAMES};stations['input_counter']=[1.,.9,0.]
    return dict(station_anchors=stations,pot_contents_points=public_pot_plane((0.,1.,0.)),pot_native_id=383,
        dining_receptacles=[dict(id='actual_table_support',world_corners=[[x,y,z]for x in (-1.,1.)for y in (.7,.8)for z in (-2.,-1.)])])


def camera_metadata(camera):
    def normalize(v):
        length=math.sqrt(sum(x*x for x in v));return[x/length for x in v]
    def cross(a,b):return[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
    eye,target=camera['eye'],camera['target'];f=normalize([target[i]-eye[i]for i in range(3)])
    r=normalize(cross(f,(0,1,0)));u=cross(r,f)
    view=[axis+[-sum(axis[i]*eye[i]for i in range(3))]for axis in (r,u,[-v for v in f])]+[[0,0,0,1]]
    return dict(camera,width=600,height=600,view=view,
                projection=[[1,0,0,0],[0,1,0,0],[0,0,-1.00002,-.0200002],[0,0,-1,0]])


def render(camera,color=(10,20,30)):
    from PIL import Image
    return Image.new('RGB',(600,600),color),camera_metadata(camera)


def raw_triplet():
    from PIL import Image
    return dict(frames={key:Image.new('RGB',(20,12),(1,2,3))for key in ('bird','human','robot')},
                cameras={key:{}for key in ('bird','human','robot')},projected_labels=[])


class DinnerStoveCameraTests(unittest.TestCase):
    def recorder(self):
        root=Path(__file__).parents[1]/'build/test-dinner-stove'/uuid.uuid4().hex;root.mkdir(parents=True)
        clock=[0.];sim=SimpleNamespace(get_world_time=lambda:clock[0]);closed=[]
        recorder=DinnerRecorder(sim,{}, {},SimpleNamespace(),root,root,ingredients=(),settings=(),containers={},
                                stove_closeup_geometry=geometry())
        recorder._stove_visualizer=SimpleNamespace(remove_dbv_agent=lambda:closed.append(True))
        renders=[]
        def current_render(camera):
            renders.append(deepcopy(camera));return render(camera,(int(clock[0]*100)%255,20,30))
        recorder._render_stove=current_render
        recorder._stove_ray_hits=lambda eye,target:[dict(object_id=383,ray_distance=.05)]
        self.addCleanup(recorder.close)
        return recorder,root,clock,renders,closed

    def test_exact_nine_public_candidates_and_immutable_initial_footprint(self):
        public=geometry();candidates=build_stove_candidates(public)
        self.assertEqual(len(candidates),9)
        self.assertEqual({c['setup_distance_m']for c in candidates},{.5,.9,1.4})
        self.assertEqual({c['eye'][1]for c in candidates},{1.8,2.,2.2})
        self.assertTrue(all(c['target']==[0.,1.,0.]and c['eye'][2]==0. for c in candidates))
        public['station_anchors']['input_counter']=[-10,0,10]
        self.assertEqual(candidates[0]['eye'],[.5,1.8,0.])
        invalid=geometry();invalid['station_anchors']['input_counter']=[0,2,0]
        with self.assertRaises(ValueError):build_stove_candidates(invalid)

    def test_actual_projection_600_square_nine_rays_and_only_own_proxy_exclusion(self):
        rays=[]
        def hits(eye,target):rays.append((eye,target));return[dict(object_id=383,ray_distance=.05)]
        result=select_stove_closeup(geometry(),render_candidate=render,ray_hits=hits)
        self.assertEqual(len(rays),81)
        self.assertEqual(result['audit']['status'],'GEOMETRY_SELECTED_READABILITY_UNVALIDATED')
        self.assertEqual(result['audit']['candidate_count'],9)
        row=result['audit']['candidates'][result['audit']['selected_candidate']]
        self.assertGreaterEqual(row['projection']['minimum_pot_plane_span_px'],24)
        self.assertTrue(row['projection']['pot_plane_padded'])
        self.assertEqual(row['content_rays']['excluded_native_ids'],[383])
        self.assertFalse(row['content_rays']['hood_stage_and_actors_excluded'])

    def test_stage_hood_and_actor_block_all_without_fail_open_or_source(self):
        for block in (0,114,456):
            with self.subTest(block=block):
                result=select_stove_closeup(geometry(),render_candidate=render,
                    ray_hits=lambda e,t:[dict(object_id=383,ray_distance=.05),dict(object_id=block,ray_distance=.1)])
                self.assertIsNone(result['camera']);self.assertIsNone(result['image'])
                self.assertEqual(result['audit']['status'],'NOT_SELECTED_NO_CLOSEUP_SOURCE')
                self.assertEqual(result['audit']['failed_gate_counts']['all_nine_content_rays_clear'],9)

    def test_recorder_keeps_three_sources_and_saves_separate_candidate_and_source_files(self):
        recorder,root,clock,renders,_=self.recorder();capture=raw_triplet()
        frames=deepcopy(capture['frames']);cameras=deepcopy(capture['cameras'])
        recorder.capture_operator_stove(capture,tick=0,native_time_seconds=0.,frame_id=0)
        self.assertEqual(set(capture['frames']),{'bird','human','robot'})
        self.assertEqual(capture['cameras'],cameras)
        for key in frames:self.assertEqual(capture['frames'][key].tobytes(),frames[key].tobytes())
        self.assertEqual(len(renders),10)  # Nine setup images, then actual selected source.
        recorder.save_raw_triplet('with',capture,tick=0,native_time_seconds=0.,frame_id=0)
        bare={key:value for key,value in capture.items()if key!='operator_stove_closeup'}
        recorder.save_raw_triplet('without',bare,tick=0,native_time_seconds=0.,frame_id=0)
        a=root/'raw_view_samples/with';b=root/'raw_view_samples/without'
        self.assertEqual((a/'metadata.json').read_bytes(),(b/'metadata.json').read_bytes())
        metadata=json.loads((a/'operator_stove_closeup_metadata.json').read_text())
        self.assertFalse(metadata['model_input']or metadata['composite_created'])
        self.assertEqual(metadata['native_source_view_count'],4)
        audit=json.loads((root/'dinner_stove_closeup_selection.json').read_text())
        self.assertEqual(len(list((root/'operator_stove_candidates').glob('*.png'))),9)
        for row in audit['candidates']:
            receipt=row['operator_candidate_image'];self.assertEqual(hashlib.sha256((root/receipt['path']).read_bytes()).hexdigest(),receipt['sha256'])
        clock[0]=.1;after=raw_triplet()
        recorder.capture_operator_stove(after,tick=1,native_time_seconds=.1,frame_id=1)
        self.assertEqual(len(renders),11)
        self.assertEqual(capture['operator_stove_closeup']['camera']['eye'],after['operator_stove_closeup']['camera']['eye'])

    def test_pre_ready_stove_pixels_are_buffered_at_original_time_not_retrospectively_rendered(self):
        from PIL import Image
        recorder,root,clock,renders,_=self.recorder();clock[0]=.1;pre=raw_triplet()
        recorder.capture_operator_stove(pre,tick=1,native_time_seconds=.1,frame_id=1)
        recorder.observe_ready_boundary(pre,tick=1,native_time_seconds=.1,frame_id=1,ready=False,record=True,final_hold=False)
        pre['operator_stove_closeup']['image'].paste((255,0,0),(0,0,600,600))
        clock[0]=.2;after=raw_triplet()
        recorder.capture_operator_stove(after,tick=2,native_time_seconds=.2,frame_id=2);count=len(renders)
        recorder.observe_ready_boundary(after,tick=2,native_time_seconds=.2,frame_id=2,ready=True,record=True,final_hold=False)
        self.assertEqual(len(renders),count)
        self.assertEqual(Image.open(root/'raw_view_samples/before_meal_ready/operator_stove_closeup.png').getpixel((0,0)),(10,20,30))
        self.assertEqual(Image.open(root/'raw_view_samples/after_meal_ready/operator_stove_closeup.png').getpixel((0,0)),(20,20,30))
        p=json.loads((root/'raw_view_samples/before_meal_ready/operator_stove_closeup_metadata.json').read_text())
        self.assertEqual((p['tick'],p['native_time_seconds']),(1,.1))

    def test_none_selected_still_preserves_all_failed_candidate_pixels_without_fake_source(self):
        recorder,root,clock,_,_=self.recorder();recorder._stove_ray_hits=lambda e,t:[dict(object_id=114,ray_distance=.1)]
        capture=raw_triplet();recorder.capture_operator_stove(capture,tick=0,native_time_seconds=0.,frame_id=0)
        self.assertNotIn('operator_stove_closeup',capture)
        self.assertEqual(len(list((root/'operator_stove_candidates').glob('*.png'))),9)
        audit=json.loads((root/'dinner_stove_closeup_selection.json').read_text())
        self.assertEqual(audit['status'],'NOT_SELECTED_NO_CLOSEUP_SOURCE')
        recorder.save_raw_triplet('initial',capture,tick=0,native_time_seconds=0.,frame_id=0)
        self.assertFalse((root/'raw_view_samples/initial/operator_stove_closeup.png').exists())

    def test_setup_or_standalone_render_clock_change_and_footprint_mutation_are_rejected(self):
        recorder,root,clock,_,_=self.recorder()
        def moves_clock(camera):clock[0]+=.01;return render(camera)
        recorder._render_stove=moves_clock
        with self.assertRaises(RuntimeError):recorder.capture_operator_stove(raw_triplet(),tick=0,native_time_seconds=0.,frame_id=0)
        self.assertFalse(recorder._stove_setup_done)
        recorder2,_,clock2,_,_=self.recorder();recorder2.capture_operator_stove(raw_triplet(),tick=0,native_time_seconds=0.,frame_id=0)
        def late_clock(camera):clock2[0]=1.;return render(camera)
        recorder2._render_stove=late_clock
        with self.assertRaises(RuntimeError):recorder2.capture_operator_stove(raw_triplet(),tick=1,native_time_seconds=0.,frame_id=1)
        clock2[0]=0.;recorder2._stove_camera['target'][0]+=1
        with self.assertRaises(RuntimeError):recorder2.capture_operator_stove(raw_triplet(),tick=1,native_time_seconds=0.,frame_id=1)

    def test_python39_source_and_wrong_resolution_fail_without_native_import(self):
        root=Path(__file__).parents[1]
        for name in ('dinner_stove_camera.py','dinner_visualization.py'):
            ast.parse((root/'src/household_state_bench'/name).read_text(encoding='utf-8'),feature_version=(3,9))
        def bad(camera):
            image,meta=render(camera);meta['width']=384;return image,meta
        result=select_stove_closeup(geometry(),render_candidate=bad,ray_hits=lambda e,t:[])
        self.assertIsNone(result['camera'])
        self.assertTrue(all(row['status']=='REJECTED_AUDIT_ERROR'for row in result['audit']['candidates']))


if __name__=='__main__':unittest.main()
