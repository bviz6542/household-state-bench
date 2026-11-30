"""CPU perspective/ray/recorder regressions; no native or pixel-readability claim."""
import ast
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from household_state_bench.dinner_fixed_bird_camera import (
    STATION_NAMES, public_pot_plane, validate_public_geometry, fixed_camera_candidates,
    select_fixed_bird_camera, _projection_audit,
)


def geometry():
    anchors={name:[(i%3-1)*.5,.75,(i//3-1)*.5]for i,name in enumerate(sorted(STATION_NAMES))}
    corners=[[x,y,z]for x in (-.6,.6)for y in (.72,.78)for z in (-.6,.6)]
    return dict(station_anchors=anchors,dining_receptacles=[dict(id='actual_dining_receptacle',world_corners=corners)],
                pot_contents_points=public_pot_plane((0,.9,0)),pot_native_id=383)


def actual_perspective(camera):
    def norm(v):
        length=math.sqrt(sum(x*x for x in v));return [x/length for x in v]
    def cross(a,b):return[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
    eye,target=camera['eye'],camera['target']
    forward=norm([target[i]-eye[i]for i in range(3)])
    right=norm(cross(forward,(0,1,0)));up=cross(right,forward)
    view=[axis+[-sum(axis[i]*eye[i]for i in range(3))]for axis in (right,up,[-v for v in forward])]+[[0,0,0,1]]
    return dict(camera,view=view,projection=[[1,0,0,0],[0,4/3,0,0],[0,0,-1.00002,-.0200002],[0,0,-1,0]],
                width=1200,height=900)


def render(camera):
    from PIL import Image
    return Image.new('RGB',(1200,900),(10,20,30)),actual_perspective(camera)


FALLBACK=dict(eye=[1,13,2],target=[0,0,.01])


class DinnerFixedBirdCameraTests(unittest.TestCase):
    def test_one_actual_support_is_valid_48_grid_is_deterministic_and_private_keys_rejected(self):
        public=geometry();self.assertEqual(len(validate_public_geometry(public)['dining_receptacles']),1)
        self.assertEqual(len(fixed_camera_candidates(public)),48)
        self.assertEqual(fixed_camera_candidates(public),fixed_camera_candidates(deepcopy(public)))
        changed=deepcopy(public);changed['dining_receptacles'][0]['world_corners'][7][0]=20.
        self.assertNotEqual(fixed_camera_candidates(public)[0]['target'],fixed_camera_candidates(changed)[0]['target'])
        with self.assertRaises(ValueError):validate_public_geometry(dict(public,meal_ready=True))
        changed=deepcopy(public);changed['dining_receptacles'][0]['world_corners'].pop()
        with self.assertRaises(ValueError):validate_public_geometry(changed)

    def test_same_convex_pot_hull_excluded_but_all_actual_projection_and_nine_rays_recorded(self):
        public=geometry();before=deepcopy(public);calls=[]
        def hits(eye,target):
            calls.append((eye,target));return[dict(object_id=383,ray_distance=.1)]
        result=select_fixed_bird_camera(public,render_candidate=render,ray_hits=hits,fallback_camera=FALLBACK,min_contents_span_px=2.)
        self.assertEqual(result['audit']['status'],'GEOMETRY_SELECTED_READABILITY_UNVALIDATED')
        self.assertEqual(len(result['audit']['candidates']),48)
        self.assertEqual(len(calls),48*9)
        chosen=result['audit']['candidates'][result['audit']['selected_candidate']]
        self.assertTrue(chosen['projection']['all_dining_bounds_padded'])
        self.assertEqual(len(chosen['projection']['dining_receptacles'][0]['corners']),8)
        self.assertEqual(chosen['content_rays']['excluded_native_ids'],[383])
        self.assertFalse(chosen['content_rays']['hood_stage_and_actors_excluded'])
        self.assertIn('convex',chosen['content_rays']['exclusion_reason'])
        self.assertEqual(public,before)

    def test_hood_stage_or_actor_blocks_cannot_be_ignored_or_forced_to_pass(self):
        for blocking_id in (777,-1,456):
            with self.subTest(blocking_id=blocking_id):
                hits=lambda eye,target:[dict(object_id=383,ray_distance=.1),dict(object_id=blocking_id,ray_distance=.2)]
                result=select_fixed_bird_camera(geometry(),render_candidate=render,ray_hits=hits,
                                                fallback_camera=FALLBACK,min_contents_span_px=2.)
                self.assertEqual(result['camera'],FALLBACK)
                self.assertIsNone(result['image'])
                self.assertEqual(result['audit']['status'],'NOT_SELECTED_ORIGINAL_CAMERA_RETAINED')
                self.assertTrue(all(not row['content_rays']['all_nine_rays_clear']for row in result['audit']['candidates']))

    def test_whole_dining_corner_gate_catches_outside_surface_despite_center_inside(self):
        public=geometry();public['station_anchors']={k:[0,0,-5]for k in STATION_NAMES}
        public['pot_contents_points']=public_pot_plane((0,0,-5),axis_x=(1,0,0),axis_z=(0,1,0))
        public['dining_receptacles'][0]['world_corners']=[[0,0,-5]]*7+[[100,0,-5]]
        camera=dict(width=1200,height=900,view=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
                    projection=[[1,0,0,0],[0,4/3,0,0],[0,0,-1,-.02],[0,0,-1,0]])
        audit=_projection_audit(validate_public_geometry(public),camera,.04,2.)
        self.assertTrue(audit['all_station_anchors_padded'])
        self.assertFalse(audit['all_dining_bounds_padded'])

    def test_threshold_or_missing_real_camera_matrices_keeps_honest_fallback(self):
        result=select_fixed_bird_camera(geometry(),render_candidate=render,ray_hits=lambda e,t:[],
                                       fallback_camera=FALLBACK,min_contents_span_px=10000.)
        self.assertIsNone(result['audit']['selected_candidate'])
        self.assertGreater(result['audit']['maximum_recorded_contents_min_span_px'],0)
        self.assertEqual(result['audit']['min_contents_span_px'],10000.)
        result=select_fixed_bird_camera(geometry(),render_candidate=lambda c:(None,c),ray_hits=lambda e,t:[],fallback_camera=FALLBACK)
        self.assertTrue(all(row['status']=='REJECTED_AUDIT_ERROR'for row in result['audit']['candidates']))
        self.assertEqual(result['camera'],FALLBACK)

    def test_recorder_replaces_actual_bird_and_reprojects_labels_then_freezes_once(self):
        from PIL import Image
        from household_state_bench.dinner_visualization import DinnerRecorder
        from household_state_bench.family_visualization import project_world
        root=Path(__file__).parents[1]/'build/test-dinner-fixed-bird'/uuid.uuid4().hex;root.mkdir(parents=True)
        sim=SimpleNamespace(get_world_time=lambda:0.)
        flow=SimpleNamespace(washing_object=None,chopping_object=None,cooking=False,washed=set(),chopped=set(),
                             locations={},meal_ready=False,meal_served=False)
        recorder=DinnerRecorder(sim,{}, {},flow,root,root,ingredients=(),settings=(),containers={},fixed_bird_geometry=geometry())
        self.addCleanup(recorder.close);recorder.actor=lambda uid:{}
        selection=select_fixed_bird_camera(geometry(),render_candidate=render,ray_hits=lambda e,t:[],
                                           fallback_camera=FALLBACK,min_contents_span_px=2.)
        labels=[dict(key='meal_pot',label='meal_pot',world_point=[0,.9,0])]
        raw=dict(frames={key:Image.new('RGB',(1200,900))for key in ('bird','human','robot')},
                 cameras={key:{}for key in ('bird','human','robot')},projected_labels=[dict(x=-999)],visualizers={})
        recorder._accept_fixed_bird_selection(raw,labels,selection)
        expected=project_world(labels[0]['world_point'],selection['metadata'])
        self.assertEqual(raw['projected_labels'][0]['x'],expected['x'])
        self.assertIs(raw['frames']['bird'],selection['image'])
        self.assertEqual(recorder.overhead,selection['camera'])
        self.assertTrue((root/'fixed_bird_selected_setup.png').is_file())
        # Subsequent ready changes cannot trigger the setup selector or mutate
        # the frozen eye/target. Unexpected mutation fails before capture.
        with patch.object(recorder,'_setup_fixed_bird',wraps=recorder._setup_fixed_bird)as setup, \
                patch('household_state_bench.family_visualization.capture_native_views',return_value=raw), \
                patch('household_state_bench.family_visualization.compose_frame',return_value=Image.new('RGB',(1600,1200))):
            flow.meal_ready=True;recorder.capture(tick=1)
            self.assertEqual(setup.call_count,1)  # Early return, no native import/render.
        recorder.overhead['eye'][0]+=1
        with self.assertRaises(RuntimeError):recorder.capture(tick=2)

    def test_source_is_native_import_free_and_python39_grammar(self):
        root=Path(__file__).parents[1]
        path=root/'src/household_state_bench/dinner_fixed_bird_camera.py'
        tree=ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,9))
        self.assertFalse(any(isinstance(node,ast.Import)and any(x.name in ('habitat_sim','magnum')for x in node.names)for node in tree.body))

    def test_setup_clock_change_aborts_before_selection_is_accepted_or_saved(self):
        from household_state_bench.dinner_visualization import DinnerRecorder
        root=Path(__file__).parents[1]/'build/test-dinner-fixed-bird'/uuid.uuid4().hex;root.mkdir(parents=True)
        clock=[0.];sim=SimpleNamespace(get_world_time=lambda:clock[0])
        recorder=DinnerRecorder(sim,{}, {},SimpleNamespace(),root,root,ingredients=(),settings=(),containers={},fixed_bird_geometry=geometry())
        self.addCleanup(recorder.close)
        def bad_clock(*args,**kwargs):
            clock[0]=1.
            return {}
        with patch.dict(sys.modules,{'habitat_sim':SimpleNamespace(),'magnum':SimpleNamespace()}), \
                patch('household_state_bench.dinner_fixed_bird_camera.select_fixed_bird_camera',side_effect=bad_clock):
            with self.assertRaises(RuntimeError):recorder._setup_fixed_bird({},[],0.)
        self.assertFalse(recorder._fixed_bird_done)
        self.assertFalse((root/'dinner_fixed_bird_selection.json').exists())


if __name__=='__main__':unittest.main()
