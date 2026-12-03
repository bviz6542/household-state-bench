"""Focused scene boundary doubles; no SDK import/Env/model execution."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

from household_state_bench.hygiene_v2_native_scene import (
    PROFILE, EveningCareWorld, asset_rows, reviewed_bed_evidence, validate_scene_inputs,
    read_current_native_world_bounds,read_v2_native_range)
from household_state_bench.hygiene_v2_workflow import ITEMS


ROOT=Path(__file__).resolve().parents[1]


def inventory():
    rows=[dict(id=i,root='repository',mesh='m',object_config='c',mesh_sha256='a'*64,
               config_sha256='b'*64) for i in ITEMS]
    rows.append(dict(rows[0],id='mirror_fixture'))
    alias=dict(instance_id='dry_vanity_mirror',template_asset_id='mirror_fixture',
               source_mesh_sha256='a'*64,source_config_sha256='b'*64)
    return dict(reused_assets=rows,generated_assets=[],logical_movable_count=9,
                reused_instance_bindings=[alias])


class NativeSceneBoundaryTests(unittest.TestCase):
    def test_import_does_not_load_sdk_or_model_runtime(self):
        self.assertFalse(any(n in sys.modules for n in ('habitat_sim','torch','transformers','magnum')))

    def test_alias_keeps_original_mesh_config_and_logical_count(self):
        rows=asset_rows(inventory())
        self.assertEqual(rows['dry_vanity_mirror']['mesh_sha256'],rows['mirror_fixture']['mesh_sha256'])
        self.assertEqual(rows['dry_vanity_mirror']['unchanged_template_id'],'mirror_fixture')
        self.assertTrue(set(ITEMS)<=set(rows))

    def test_alias_digest_change_or_duplicate_id_is_rejected(self):
        a=inventory();a['reused_instance_bindings'][0]['source_mesh_sha256']='c'*64
        with self.assertRaisesRegex(ValueError,'altered'):asset_rows(a)
        a=inventory();a['generated_assets']=[copy.deepcopy(a['reused_assets'][0])]
        with self.assertRaisesRegex(ValueError,'Duplicate'):asset_rows(a)

    def test_geometry_mode_cannot_instantiate_model_scope(self):
        p=dict(profile=PROFILE,physical_gpu=0,geometry_survey_mode=True,mode='qwen')
        with self.assertRaisesRegex(ValueError,'never runs a model'):
            validate_scene_inputs(ROOT,p,True)

    def test_missing_source_closure_fails_before_env_and_output(self):
        p=dict(profile=PROFILE,physical_gpu=0,geometry_survey_mode=True,mode='component')
        target=ROOT/'build/hygiene-v2/SHOULD_NOT_BE_CREATED_BY_FILE_FAILURE'
        self.assertFalse(target.exists())
        with self.assertRaisesRegex(ValueError,'source closure'):
            EveningCareWorld(ROOT,p,target,geometry_survey_mode=True)
        self.assertFalse(target.exists())

    def test_bed_never_guesses_body_com_as_mattress(self):
        raw=dict(handle='bed',native_id=7,translation_world_m=[0,.7,0])
        with self.assertRaisesRegex(ValueError,'geometry review'):
            reviewed_bed_evidence(raw,{})

    def test_changed_current_bed_transform_invalidates_review(self):
        raw=dict(handle='bed',native_id=7,translation_world_m=[0,.7,0],
            world_transform_rows=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
            actual_world_bounds_min=[-1,0,-1],actual_world_bounds_max=[1,1,1],
            center_support_ray=dict(first_named_upward_hit_world_m=[0,.9,0]))
        proof=dict(status='REVIEWED_BED_GEOMETRY_FOR_V2_INITIAL_AUTHORING',reviewed_surface_not_body_COM=True,
            scene_id='102817140',bed_handle='bed',world_transform_rows=copy.deepcopy(raw['world_transform_rows']),
            actual_world_bounds_min=raw['actual_world_bounds_min'],actual_world_bounds_max=raw['actual_world_bounds_max'],
            bed_geometry=dict(mattress_support_world_m=[0,.9,0]))
        proof['world_transform_rows'][0][3]=.01
        with self.assertRaisesRegex(ValueError,'differs'):reviewed_bed_evidence(raw,proof)

    def test_current_bed_first_foreign_hit_cannot_reuse_a_named_lower_point(self):
        raw=dict(handle='bed',native_id=7,translation_world_m=[0,.7,0],
            world_transform_rows=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
            actual_world_bounds_min=[-1,0,-1],actual_world_bounds_max=[1,1,1],
            center_support_ray=dict(first_named_upward_hit_world_m=[0,.9,0],hits=[
                dict(object_id=99,point_world_m=[0,1,0],normal=[0,1,0],distance=.1),
                dict(object_id=7,point_world_m=[0,.9,0],normal=[0,1,0],distance=.2)]))
        proof=dict(status='REVIEWED_BED_GEOMETRY_FOR_V2_INITIAL_AUTHORING',reviewed_surface_not_body_COM=True,
            scene_id='102817140',bed_handle='bed',world_transform_rows=raw['world_transform_rows'],
            actual_world_bounds_min=raw['actual_world_bounds_min'],actual_world_bounds_max=raw['actual_world_bounds_max'],
            bed_geometry=dict(mattress_support_world_m=[0,.9,0]))
        with self.assertRaisesRegex(ValueError,'first unoccluded'):reviewed_bed_evidence(raw,proof)
        raw['center_support_ray']['hits'][0]['distance']=.3
        self.assertEqual(reviewed_bed_evidence(raw,proof)['native_id'],7)

    def test_lower_shelf_surface_callback_uses_one_declared_height_ray(self):
        w=EveningCareWorld.__new__(EveningCareWorld);calls=[]
        obj=SimpleNamespace(object_id=42)
        hit=SimpleNamespace(object_id=42,point=[1,.50,2],normal=[0,1,0],ray_distance=.05)
        w.fixtures={'shelf':obj};w.furniture={}
        w.mn=SimpleNamespace(Vector3=lambda *args:list(args))
        w.hs=SimpleNamespace(geo=SimpleNamespace(Ray=lambda start,direction:(start,direction)))
        def cast(ray):calls.append(ray);return SimpleNamespace(hits=[hit])
        w.sim=SimpleNamespace(cast_ray=cast,get_world_time=lambda:0.)
        result=w.surface_callback('shelf',1,2,'lower_shelf',.50)
        self.assertEqual(len(calls),1);self.assertEqual(calls[0][0],[1,.55,2])
        self.assertEqual(result['height_y_world_m'],.50)
        hit.object_id=99
        with self.assertRaisesRegex(RuntimeError,'named-parent'):w.surface_callback('shelf',1,2,'lower_shelf',.50)

    def test_named_support_cannot_hide_behind_a_nearer_foreign_hit(self):
        w=EveningCareWorld.__new__(EveningCareWorld)
        w.fixtures={'shelf':SimpleNamespace(object_id=42)};w.furniture={}
        w.mn=SimpleNamespace(Vector3=lambda *args:list(args))
        w.hs=SimpleNamespace(geo=SimpleNamespace(Ray=lambda start,direction:(start,direction)))
        named=SimpleNamespace(object_id=42,point=[1,.50,2],normal=[0,1,0],ray_distance=.05)
        foreign=SimpleNamespace(object_id=99,point=[1,.54,2],normal=[0,1,0],ray_distance=.01)
        hits=[named,foreign]  # SDK enumeration order is not a visibility guarantee.
        w.sim=SimpleNamespace(cast_ray=lambda ray:SimpleNamespace(hits=hits),get_world_time=lambda:0.)
        with self.assertRaisesRegex(RuntimeError,'First unexcluded'):
            w.surface_callback('shelf',1,2,'foreign_occluder',.50)
        raw=w.support_rays['foreign_occluder']
        self.assertFalse(raw['accepted']);self.assertEqual(raw['excluded_hit_ids'],[])
        self.assertEqual(raw['first_hit']['object_id'],99)
        self.assertEqual([r['object_id'] for r in raw['ray_hits']],[42,99])
        foreign.ray_distance=.10
        self.assertTrue(w.surface_callback('shelf',1,2,'named_first',.50)['accepted'])

    def test_current_parent_local_ray_begins_below_ceiling_without_excluding_hits(self):
        w=EveningCareWorld.__new__(EveningCareWorld);calls=[]
        w.fixtures={};w.furniture={'table_37':SimpleNamespace(object_id=132)}
        w.layout=dict(declared_plane_disambiguation_m=.02)
        w.world_bounds=lambda obj,logical_id:([-1.,0.,-1.],[1.,.8128008544,1.])
        w.mn=SimpleNamespace(Vector3=lambda *args:list(args))
        w.hs=SimpleNamespace(geo=SimpleNamespace(Ray=lambda start,direction:(start,direction)))
        # This ray double obeys the ray's declared origin: the ceiling is not
        # filtered from returned hits; it is above the local segment origin.
        surfaces=[(0,2.7999997),(132,.8144922),(132,.2805),(0,0.)]
        def cast(ray):
            calls.append(ray);start=ray[0]
            return SimpleNamespace(hits=[SimpleNamespace(object_id=uid,point=[start[0],y,start[2]],
                normal=[0.,1.,0.],ray_distance=start[1]-y) for uid,y in surfaces if y<=start[1]])
        w.sim=SimpleNamespace(cast_ray=cast,get_world_time=lambda:0.)
        result=w.surface_callback('table_37',-.3,.2,'fixture:basin_fixture',None)
        self.assertEqual(len(calls),1)
        self.assertAlmostEqual(calls[0][0][1],.9128008544)
        self.assertEqual(result['first_hit']['object_id'],132)
        self.assertAlmostEqual(result['height_y_world_m'],.8144922)
        self.assertEqual(result['excluded_hit_ids'],[])
        self.assertEqual([h['object_id'] for h in result['ray_hits']],[132,132,0])
        self.assertTrue(result['first_hit_matches_expected_plane'])

    def test_local_origin_never_discards_a_closer_foreign_obstacle(self):
        w=EveningCareWorld.__new__(EveningCareWorld)
        w.fixtures={};w.furniture={'table':SimpleNamespace(object_id=132)}
        w.world_bounds=lambda obj,logical_id:([-1.,0.,-1.],[1.,.8128,1.])
        w.mn=SimpleNamespace(Vector3=lambda *args:list(args))
        w.hs=SimpleNamespace(geo=SimpleNamespace(Ray=lambda start,direction:(start,direction)))
        w.sim=SimpleNamespace(get_world_time=lambda:0.,cast_ray=lambda ray:SimpleNamespace(hits=[
            SimpleNamespace(object_id=132,point=[0,.8145,0],normal=[0,1,0],ray_distance=.0983),
            SimpleNamespace(object_id=99,point=[0,.88,0],normal=[0,1,0],ray_distance=.0328)]))
        with self.assertRaisesRegex(RuntimeError,'First unexcluded'):
            w.surface_callback('table',0,0,'blocked_local',None)
        self.assertEqual(w.support_rays['blocked_local']['first_hit']['object_id'],99)
        self.assertEqual(w.support_rays['blocked_local']['excluded_hit_ids'],[])

    def test_named_support_at_wrong_actual_height_does_not_pass_local_query(self):
        w=EveningCareWorld.__new__(EveningCareWorld)
        w.fixtures={};w.furniture={'table':SimpleNamespace(object_id=132)}
        w.world_bounds=lambda obj,logical_id:([-1.,0.,-1.],[1.,.8128,1.])
        w.mn=SimpleNamespace(Vector3=lambda *args:list(args))
        w.hs=SimpleNamespace(geo=SimpleNamespace(Ray=lambda start,direction:(start,direction)))
        w.sim=SimpleNamespace(get_world_time=lambda:0.,cast_ray=lambda ray:SimpleNamespace(hits=[
            SimpleNamespace(object_id=132,point=[0,.28,0],normal=[0,1,0],ray_distance=.6328)]))
        with self.assertRaisesRegex(RuntimeError,'plane height'):
            w.surface_callback('table',0,0,'wrong_parent_level',None)
        self.assertFalse(w.support_rays['wrong_parent_level']['accepted'])


def node(low,high,translation=(0,0,0),empty=False):
    # Native Matrix4 indexing is columns, exactly as native_rows reads it.
    matrix=[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],list(translation)+[1.]]
    box=SimpleNamespace(min=low,max=high,is_empty=empty)
    return SimpleNamespace(cumulative_bb=box,compute_cumulative_bb=lambda:box,
                           absolute_transformation=lambda:matrix)


class NativeBoundsUnionBoundaryTests(unittest.TestCase):
    def test_stale_cached_box_uses_one_explicit_compute_return_and_records_both(self):
        n=node([float('inf')]*3,[-float('inf')]*3,empty=True);calls=[]
        fresh=SimpleNamespace(min=[-1,0,-2],max=[1,1,2],is_empty=False)
        def compute():calls.append('compute');n.cumulative_bb=fresh;return fresh
        n.compute_cumulative_bb=compute
        obj=SimpleNamespace(object_id=6,handle='CPU_STALE_CACHE',root_scene_node=n)
        records=[];low,high=read_current_native_world_bounds(obj,records.append,'table_37')
        self.assertEqual(calls,['compute']);self.assertEqual(low,[-1.,0.,-2.]);self.assertEqual(high,[1.,1.,2.])
        row=records[-1]['nodes'][0]
        self.assertEqual(row['cached_range_before']['classification'],'STRUCTURAL_EMPTY')
        self.assertEqual(row['computed_range']['classification'],'GEOMETRY_BEARING')
        self.assertEqual(row['cached_range_after']['classification'],'GEOMETRY_BEARING')
        self.assertEqual(row['compute_cumulative_bb_calls'],1)

    def test_missing_explicit_compute_method_never_uses_positive_cache(self):
        n=node([0,0,0],[1,1,1]);del n.compute_cumulative_bb
        obj=SimpleNamespace(object_id=6,handle='CPU_MISSING_API',root_scene_node=n)
        records=[]
        with self.assertRaisesRegex(RuntimeError,'no cached fallback'):
            read_current_native_world_bounds(obj,records.append,'table_37')
        self.assertEqual(records[-1]['status'],'BOUNDS_READ_ERROR')

    def test_empty_articulated_root_uses_each_actual_link_world_transform(self):
        empty=node([float('inf')]*3,[-float('inf')]*3,empty=True)
        links={-1:node([-1,0,-1],[0,.2,0]),0:node([0,0,0],[1,1,1],(2,0,0)),
               1:node([-1,0,0],[0,2,1],(0,1,0))}
        links[1].absolute_transformation=lambda:[[0,0,-1,0],[0,1,0,0],[1,0,0,0],[0,1,0,1]]
        obj=SimpleNamespace(object_id=7,handle='CPU_ARTICULATED',root_scene_node=empty,
            get_link_ids=lambda:[0,1],get_link_scene_node=lambda i:links[i])
        records=[];low,high=read_current_native_world_bounds(obj,records.append,'bed_45')
        self.assertEqual(low,[-1.,0.,-1.]);self.assertEqual(high,[3.,3.,1.])
        self.assertEqual(records[-1]['nodes'][0]['range']['classification'],'STRUCTURAL_EMPTY')
        self.assertEqual(records[-1]['logical_id'],'bed_45')
        self.assertEqual([r['link_id'] for r in records[-1]['nodes'][1:]],[-1,0,1])

    def test_rigid_positive_root_stays_actual_source_without_catalog_substitution(self):
        obj=SimpleNamespace(object_id=8,handle='CPU_RIGID',root_scene_node=node([-1,-2,-3],[1,2,3],(4,5,6)))
        records=[];low,high=read_current_native_world_bounds(obj,records.append,'table_37')
        self.assertEqual(low,[3.,3.,3.]);self.assertEqual(high,[5.,7.,9.])
        self.assertFalse(records[-1]['catalog_or_zero_fallback'])

    def test_all_empty_ranges_reject_with_per_object_attempt_before_exception(self):
        empty=node([float('inf')]*3,[-float('inf')]*3,empty=True)
        obj=SimpleNamespace(object_id=9,handle='CPU_EMPTY',root_scene_node=empty,
            get_link_ids=lambda:[0],get_link_scene_node=lambda i:empty)
        w=EveningCareWorld.__new__(EveningCareWorld);saved=[]
        w.write=lambda name,value:saved.append((name,copy.deepcopy(value)))
        with self.assertRaisesRegex(RuntimeError,'No actual geometry-bearing'):
            w.native_identity(obj,logical_id='unknown_furniture')
        self.assertEqual(saved[-1][0],'native_bounds_attempts.json')
        row=saved[-1][1][-1]
        self.assertEqual(row['native_id'],9);self.assertEqual(row['logical_id'],'unknown_furniture')
        self.assertEqual(row['status'],'BOUNDS_READ_ERROR')

    def test_ambiguous_nonfinite_root_cannot_skip_to_a_positive_link(self):
        invalid=node([float('nan'),0,0],[1,1,1],empty=False)
        obj=SimpleNamespace(object_id=10,handle='CPU_INVALID',root_scene_node=invalid,
            get_link_ids=lambda:[0],get_link_scene_node=lambda i:node([0,0,0],[1,1,1]))
        records=[]
        with self.assertRaisesRegex(RuntimeError,'Unsupported actual native node range'):
            read_current_native_world_bounds(obj,records.append,'unresolved')
        self.assertEqual(records[-1]['status'],'BOUNDS_READ_ERROR')

    def test_actual_zero_point_articulated_root_requires_positive_owned_link_geometry(self):
        zero=node([0,0,0],[0,0,0]);del zero.cumulative_bb.is_empty
        positive=node([-.2,0.,-.3],[.2,1.,.3],(2.,0.,3.));del positive.cumulative_bb.is_empty
        obj=SimpleNamespace(object_id=257,handle='CPU_CHEST_ZERO_TRANSFORM',root_scene_node=zero,
            get_link_ids=lambda:[0],get_link_scene_node=lambda link:zero if link==-1 else positive,
            visual_scene_nodes=[])
        records=[];low,high=read_current_native_world_bounds(obj,records.append,'chest_of_drawers_52')
        self.assertEqual(low,[1.8,0.,2.7]);self.assertEqual(high,[2.2,1.,3.3])
        skips=[r for r in records[-1]['nodes'] if r['status']=='ZERO_POINT_ARTICULATED_TRANSFORM_SKIPPED_NOT_GEOMETRY']
        self.assertEqual(len(skips),2)
        self.assertTrue(all(r['transformed_corner_count']==0 for r in skips))
        self.assertTrue(all(r['range']['classification']=='UNSUPPORTED' for r in skips))
        self.assertEqual(records[-1]['geometry_corner_count'],8)

    def test_zero_transform_nodes_can_only_use_actual_owned_visual_geometry(self):
        zero=node([0,0,0],[0,0,0]);del zero.cumulative_bb.is_empty
        visual=node([-1,0,-.5],[1,.8,.5],(3,1,2));del visual.cumulative_bb.is_empty
        obj=SimpleNamespace(object_id=257,handle='CPU_OWNED_VISUAL_ONLY',root_scene_node=zero,
            get_link_ids=lambda:[0],get_link_scene_node=lambda link:zero,visual_scene_nodes=[visual])
        records=[];low,high=read_current_native_world_bounds(obj,records.append)
        self.assertEqual(low,[2.,1.,1.5]);self.assertEqual(high,[4.,1.8,2.5])
        self.assertEqual(records[-1]['owned_visual_node_count'],1)
        self.assertEqual(records[-1]['nodes'][-1]['source'],'obj.visual_scene_nodes')
        self.assertEqual(records[-1]['nodes'][-1]['visual_index'],0)

    def test_all_zero_articulated_nodes_never_become_an_aggregate_zero_box(self):
        zero=node([0,0,0],[0,0,0]);del zero.cumulative_bb.is_empty
        obj=SimpleNamespace(object_id=257,handle='CPU_ALL_ZERO',root_scene_node=zero,
            get_link_ids=lambda:[0],get_link_scene_node=lambda link:zero,visual_scene_nodes=[])
        records=[]
        with self.assertRaisesRegex(RuntimeError,'No actual geometry-bearing'):
            read_current_native_world_bounds(obj,records.append)
        self.assertEqual(records[-1]['status'],'BOUNDS_READ_ERROR')
        self.assertNotIn('actual_world_bounds_min',records[-1])
        self.assertFalse(records[-1]['catalog_or_zero_fallback'])

    def test_point_rigid_root_and_nonfinite_or_inverse_articulated_root_still_fail(self):
        for low,high,articulated in (([0,0,0],[0,0,0],False),
                ([float('nan'),0,0],[1,1,1],True),([1,1,1],[0,0,0],True),
                ([1,1,1],[1,1,1],True)):
            root=node(low,high);del root.cumulative_bb.is_empty
            obj=SimpleNamespace(object_id=258,handle='CPU_NOT_ZERO_TRANSFORM',root_scene_node=root)
            if articulated:
                obj.get_link_ids=lambda:[0]
                obj.get_link_scene_node=lambda i:node([0,0,0],[1,1,1])
            with self.assertRaisesRegex(RuntimeError,'Unsupported actual native node range'):
                read_current_native_world_bounds(obj,lambda row:None)


class NativeV2RangeBoundaryTests(unittest.TestCase):
    def test_positive_actual_range_without_empty_API_preserves_measured_numbers(self):
        box=SimpleNamespace(min=[-.251,-.26665,-.25014],max=[.251,.26665,.25014])
        row=read_v2_native_range(box)
        self.assertEqual(row['classification'],'GEOMETRY_BEARING')
        self.assertFalse(row['explicit_empty_API_available']);self.assertEqual(row['min'],box.min)
        n=node([0,0,0],[1,1,1]);n.cumulative_bb=box;n.compute_cumulative_bb=lambda:box
        obj=SimpleNamespace(object_id=46,handle='CPU_TABLE46',root_scene_node=n)
        records=[];low,high=read_current_native_world_bounds(obj,records.append,'table_22')
        self.assertEqual(low,box.min);self.assertEqual(high,box.max)

    def test_explicit_empty_true_cannot_contradict_positive_or_nonliteral_bounds(self):
        positive=SimpleNamespace(min=[0,0,0],max=[1,1,1],is_empty=True)
        self.assertEqual(read_v2_native_range(positive)['classification'],'UNSUPPORTED')
        positive.is_empty=1
        self.assertEqual(read_v2_native_range(positive)['classification'],'UNSUPPORTED')

    def test_point_nan_inverse_or_infinite_unknown_range_stays_unsupported(self):
        for low,high in (([0,0,0],[0,0,0]),([float('nan'),0,0],[1,1,1]),
                         ([1,1,1],[0,0,0]),([float('inf')]*3,[-float('inf')]*3)):
            with self.subTest(low=low,high=high):
                self.assertEqual(read_v2_native_range(SimpleNamespace(min=low,max=high))['classification'],'UNSUPPORTED')


if __name__=='__main__':unittest.main()
