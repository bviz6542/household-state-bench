"""Focused V2 motion boundaries; these are not Habitat execution evidence."""
from copy import deepcopy
import math
import unittest

from household_state_bench.hygiene_v2_motions import (
    WORK_PHASES, GARMENT_PARTS, CareContext, UnsupportedMotion, bend_targets,
    care_target, phase_samples, dressing_targets, validate_clothing_evidence,
    validate_bed_samples, lying_rotation, bed_motion_contract,
    native_bed_sample,
)


class HygieneV2MotionTests(unittest.TestCase):
    def setUp(self):
        self.context=CareContext((0,1.35,0),(0,0,1),(0,.82,.25),(.12,1.0,.1),.08)

    def test_work_vocabulary_has_user_eight_works_not_shower(self):
        self.assertEqual(set(WORK_PHASES),{'WashFace','ShampooHair','BrushTeeth','TowelDry','Moisturize','BlowDryHair','ChangeClothes','Sleep'})
        self.assertNotIn('Shower',WORK_PHASES)

    def test_wash_travels_basin_to_face_with_separate_hands(self):
        a=care_target('face_wash_bent',0,self.context)
        b=care_target('face_wash_bent',1/6,self.context)
        self.assertEqual(a['mode'],'hands');self.assertEqual(len(a['points']),2)
        self.assertGreater(b['points'][0][1],a['points'][0][1]+.3)
        self.assertGreater(math.dist(a['points'][0],a['points'][1]),.08)
        self.assertEqual(a,care_target('face_wash_bent',1/3,self.context))

    def test_scalp_rub_is_bilateral_and_nonstatic(self):
        rows=phase_samples('scalp_wash_bent',self.context,19)
        self.assertTrue(all(len(x['points'])==2 for x in rows))
        self.assertGreater(max(math.dist(rows[0]['points'][0],x['points'][0]) for x in rows),.01)

    def test_face_and_hair_towel_have_different_actual_targets(self):
        face=care_target('towel_face_dry',.25,self.context)['points'][0]
        hair=care_target('towel_hair_dry',.25,self.context)['points'][0]
        self.assertGreater(hair[1],face[1]+.08)

    def test_dryer_preserves_declared_axis_and_points_toward_head(self):
        for row in phase_samples('hair_dry_sweep',self.context,25):
            tip,tail,grip=row['points'];self.assertAlmostEqual(math.dist(tip,tail),.08)
            axis=[a-b for a,b in zip(tip,tail)]
            toward=[a-b for a,b in zip(self.context.head_world,tip)]
            self.assertGreater(sum(a*b for a,b in zip(axis,toward)),0)
            self.assertLess(grip[1],tail[1])
            self.assertAlmostEqual(math.dist(tip,grip),math.sqrt(.088**2+.2**2))

    def test_shampoo_is_held_cap_down_toward_other_hand_not_a_pump(self):
        c=CareContext((0,1.5,0),(0,0,1),(0,.8,.3),(.1,1.1,.3),.06)
        row=care_target('shampoo_dispense',0,c);tip,tail,palm=row['points']
        self.assertEqual(row['mode'],'tool_axis_with_free_hand')
        self.assertAlmostEqual(math.dist(tip,tail),.06)
        self.assertGreater(tail[1],tip[1]);self.assertGreater(tip[1],palm[1])

    def test_missing_dryer_axis_length_and_bad_samples_fail(self):
        c=CareContext((0,1.3,0),(0,0,1),(0,.8,.2))
        with self.assertRaises(ValueError):care_target('hair_dry_sweep',.5,c)
        for bad in (float('nan'),-1,1.01):
            with self.assertRaises(ValueError):care_target('face_wash_bent',bad,self.context)
        with self.assertRaises(ValueError):phase_samples('face_wash_bent',self.context,2)

    def test_resident_old_tool_phases_are_sampled_without_dispatch_or_claim(self):
        for phase in ('cleanser_dispense','toothpaste_dispense','brush_strokes','rinse','moisturizer_dispense','lotion_rub'):
            self.assertEqual(len(phase_samples(phase,self.context,16)),16)

    def test_bend_candidate_lowers_both_head_and_torso_without_changing_inputs(self):
        h=(0,1.6,0);t=(0,1.2,0)
        result=bend_targets(h,t,(0,0,1),(0,.8,.4))
        self.assertLess(result['head_world'][1],h[1]-.15)
        self.assertLess(result['upper_torso_world'][1],t[1]-.04)
        self.assertGreater(result['head_world'][2],h[2])
        self.assertFalse(result['native_validated'])
        with self.assertRaises(ValueError):bend_targets(h,t,(0,0,1),(0,1.4,.4))

    def clothing(self):
        return dict(dressing_motion_verified=True,same_native_id_released=True,native_grasp_verified=True,
                    visual_before_captured=True,visual_after_captured=True,whole_garment_visible=True,
                    bundle_representation_worn=True,before_image_sha256='a'*64,after_image_sha256='b'*64,
                    native_id_before=389,native_id_after=389,visible_garment_parts=list(GARMENT_PARTS))

    def test_dressing_moves_bundle_and_requires_entire_visual_change(self):
        path=dressing_targets((0,1.3,0),(0,.9,0),(0,0,1),16)
        self.assertGreater(max(p[1] for p in path)-min(p[1] for p in path),.3)
        self.assertTrue(validate_clothing_evidence(self.clothing()))
        for field,value in [('visible_garment_parts',['torso']),('after_image_sha256','a'*64),('native_id_after',999)]:
            a=self.clothing();a[field]=value
            with self.assertRaises(UnsupportedMotion):validate_clothing_evidence(a)
        with self.assertRaises(UnsupportedMotion):validate_clothing_evidence({'elapsed_seconds':10,'changed':True})

    def bed(self):
        c=dict(bed_support_native_ids=[45],bed_min_world=[-1,.5,-2],bed_max_world=[1,1,2],mattress_surface_y_m=.5,
               maximum_head_pelvis_height_difference_m=.2,maximum_support_ray_gap_m=.4)
        markers={'head':[0,.85,-.6],'pelvis':[0,.8,0],'left_heel':[-.1,.7,.8],'right_heel':[.1,.7,.8]}
        rows=[dict(native_time_seconds=i*.1,same_native_state=True,hands_empty=True,markers=deepcopy(markers),
                   bed_ray_hits={k:dict(object_id=45,distance_m=.2,within_declared_gap=True) for k in markers}) for i in range(3)]
        return c,rows

    def test_sleep_requires_current_bed_geometry_and_real_intervals(self):
        c,rows=self.bed();result=validate_bed_samples(rows,c)
        self.assertTrue(result['native_lying_pose_verified']);self.assertFalse(result['physiological_sleep_validated'])
        for mutate in ('wrong_support','outside','standing','static_time'):
            c,a=self.bed()
            if mutate=='wrong_support':a[-1]['bed_ray_hits']['pelvis']['object_id']=1
            elif mutate=='outside':a[-1]['markers']['left_heel'][0]=3
            elif mutate=='standing':a[-1]['markers']['head'][1]=1.7
            else:a[-1]['native_time_seconds']=a[-2]['native_time_seconds']
            with self.assertRaises(UnsupportedMotion):validate_bed_samples(a,c)

    def test_rigid_lying_frame_uses_measured_body_axes(self):
        import numpy as np
        R=lying_rotation((0,1,0),(0,0,1),(0,0,-1))
        self.assertTrue(np.allclose(R@np.asarray([0,1,0]),[0,0,-1]))
        self.assertTrue(np.allclose(R@np.asarray([0,0,1]),[0,1,0]))
        self.assertAlmostEqual(float(np.linalg.det(R)),1)
        with self.assertRaises(ValueError):lying_rotation((0,1,0),(0,1,0),(0,0,-1))

    def test_bed_candidate_uses_actual_mattress_not_body_center(self):
        g=dict(native_id=45,handle='actual_bed',translation_world_m=[0,99,0],mattress_support_world_m=[0,.5,0],
               mattress_usable_world_bounds=dict(min=[-.5,.5,-1],max=[.5,.5,1]),head_direction_world=[0,0,-1])
        c=bed_motion_contract(g,[.9,0,0])
        self.assertAlmostEqual(c['bed_sit_world'][1],.5)
        self.assertAlmostEqual(c['bed_pelvis_world'][1],.6)
        self.assertFalse(c['native_validated']);self.assertGreater(c['bed_sit_world'][0],0)
        with self.assertRaises(KeyError):bed_motion_contract({'translation_world_m':[0,.5,0]},[.9,0,0])


class HygieneV2BedReviewTests(unittest.TestCase):
    """New independent-review counterexamples, kept separate from care tests."""
    def bed(self):return HygieneV2MotionTests().bed()

    def test_native_bed_rays_exclude_actual_human_root_and_link_object_ids(self):
        from types import SimpleNamespace as S
        from unittest.mock import patch
        import numpy as np
        human=S(sim_obj=S(object_id=1000,link_object_ids={1001:0}))
        positions={0:np.array([0,.85,-.6]),1:np.array([-.1,.8,0]),2:np.array([.1,.8,0]),
                   3:np.array([-.1,.7,.8]),4:np.array([.1,.7,.8])}
        names=dict(head=0,left_hip=1,right_hip=2,left_ankle=3,right_ankle=4)
        sim=S(get_world_time=lambda:0.,cast_ray=lambda ray:S(hits=[S(object_id=1000,ray_distance=.003),
               S(object_id=1001,ray_distance=.005),S(object_id=45,ray_distance=.10)]))
        world=S(np=np,mn=S(Vector3=lambda *args:np.asarray(args[0] if len(args)==1 else args)),hs=S(geo=S(Ray=lambda o,d:S(origin=o,direction=d))),
                actor=lambda uid:human,sim=sim,tick=0)
        driver=S(w=world,all_grasps=lambda:[])
        contract,unused=self.bed()
        with patch('household_state_bench.native_family_pose._named_links',return_value=names), \
             patch('household_state_bench.native_family_pose._link_position',side_effect=lambda actor,link:positions[link]):
            row=native_bed_sample(driver,contract)
            self.assertTrue(all(h['object_id']==45 and h['distance_m']==.10 for h in row['bed_ray_hits'].values()))
            human.sim_obj.link_object_ids=None
            with self.assertRaises(UnsupportedMotion):native_bed_sample(driver,contract)

    def test_below_mattress_body_markers_rejected_despite_positive_bed_ray_flags(self):
        contract,rows=self.bed()
        for row in rows:
            for p in row['markers'].values():p[1]=.10
            for h in row['bed_ray_hits'].values():h['distance_m']=.03
        with self.assertRaisesRegex(UnsupportedMotion,'penetrates'):validate_bed_samples(rows,contract)

    def test_literal_true_required_for_native_state_hand_and_gap_flags(self):
        for field in ('same_native_state','hands_empty','within_declared_gap'):
            contract,rows=self.bed()
            if field=='within_declared_gap':rows[-1]['bed_ray_hits']['pelvis'][field]='False'
            else:rows[-1][field]='False'
            with self.assertRaises(UnsupportedMotion):validate_bed_samples(rows,contract)

    def test_boolean_native_time_is_not_numeric_native_elapsed(self):
        contract,rows=self.bed()
        for row,t in zip(rows,[False,True,2.]):row['native_time_seconds']=t
        with self.assertRaises(UnsupportedMotion):validate_bed_samples(rows,contract)

    def test_negative_or_boolean_bed_ids_are_not_valid_support_ids(self):
        for identity in (-1,True):
            contract,rows=self.bed();contract['bed_support_native_ids']=[identity]
            for row in rows:
                for hit in row['bed_ray_hits'].values():hit['object_id']=identity
            with self.assertRaises(UnsupportedMotion):validate_bed_samples(rows,contract)

    def test_actual_ray_gap_cannot_be_overridden_by_positive_boolean(self):
        contract,rows=self.bed()
        for row in rows:
            for h in row['bed_ray_hits'].values():h['distance_m']=.4
        self.assertTrue(validate_bed_samples(rows,contract)['actual_bed_support_verified'])
        rows[-1]['bed_ray_hits']['pelvis']['distance_m']=.40001
        with self.assertRaises(UnsupportedMotion):validate_bed_samples(rows,contract)

    def test_y_lower_bound_has_only_explicit_existing_numeric_readback_tolerance(self):
        contract,rows=self.bed()
        for row in rows:
            for p in row['markers'].values():p[1]=.5-5e-6
        self.assertTrue(validate_bed_samples(rows,contract)['native_lying_pose_verified'])
        rows[-1]['markers']['pelvis'][1]=.5-2e-5
        with self.assertRaises(UnsupportedMotion):validate_bed_samples(rows,contract)


if __name__=='__main__':unittest.main()
