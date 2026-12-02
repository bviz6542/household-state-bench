"""Physical-hull, occupancy and determinism checks for shared bowl slots."""
from copy import deepcopy
import math
import unittest

from household_state_bench.dinner_table_placement_v9 import rotation_envelope_offsets,table_candidates


def box(half_x,half_y,half_z,*,yaw=0.,center=(0.,0.,0.)):
    cosine,sine=math.cos(yaw),math.sin(yaw)
    return [[center[0]+cosine*x+sine*z,center[1]+y,center[2]-sine*x+cosine*z]
            for x in(-half_x,half_x)for y in(-half_y,half_y)for z in(-half_z,half_z)]


class SharedTablePlacementTests(unittest.TestCase):
    def test_rotation_envelope_contains_arbitrary_yaw_pitch_roll_about_unchanged_origin(self):
        payload=box(.12,.035,.07,yaw=.7,center=(.03,.05,-.02));before=deepcopy(payload)
        envelope=rotation_envelope_offsets(payload);radius=max(math.sqrt(sum(v*v for v in p))for p in payload)
        self.assertEqual(len(envelope),8);self.assertEqual(len({tuple(p)for p in envelope}),8)
        self.assertTrue(all(abs(abs(v)-radius)<1e-12 for point in envelope for v in point))
        for pitch,yaw,roll in ((.3,1.2,.7),(-1.1,.2,2.7),(math.pi/2,math.pi,0.),(.9,-2.2,-.4)):
            for x,y,z in payload:
                y,z=math.cos(pitch)*y-math.sin(pitch)*z,math.sin(pitch)*y+math.cos(pitch)*z
                x,z=math.cos(yaw)*x+math.sin(yaw)*z,-math.sin(yaw)*x+math.cos(yaw)*z
                x,y=math.cos(roll)*x-math.sin(roll)*y,math.sin(roll)*x+math.cos(roll)*y
                self.assertTrue(all(-radius-1e-12<=v<=radius+1e-12 for v in(x,y,z)))
        self.assertEqual(payload,before)

    def test_rotation_envelope_rejects_wrong_shape_nonfinite_or_unrepresentable_radius(self):
        for invalid in ('seven','short_vector','nan','infinity','radius_overflow'):
            payload=box(.12,.035,.07)
            if invalid=='seven':payload.pop()
            elif invalid=='short_vector':payload[0]=[0.,1.]
            elif invalid=='nan':payload[0][1]=float('nan')
            elif invalid=='infinity':payload[0][2]=float('inf')
            else:payload[0]=[1.7e308,1.7e308,1.7e308]
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):rotation_envelope_offsets(payload)

    def test_rotated_table_rejects_aabb_corner_and_payload_overhang_despite_inside_centre(self):
        table=box(1.,.02,1.,yaw=math.pi/4);payload=box(.15,.04,.15)
        for nominal in ((1.2,.9,1.2),(.9,.9,.3)):
            with self.subTest(nominal=nominal):
                result=table_candidates(table,nominal,payload,[],grid_size=1)
                self.assertNotIn(list(nominal),[r['position']for r in result])
                self.assertEqual(len(result),1)
                for row in result:
                    for offset in payload:
                        x,z=row['position'][0]+offset[0],row['position'][2]+offset[2]
                        self.assertLessEqual(abs(x)+abs(z),(1.-.012)*math.sqrt(2.)+1e-9)

    def test_deterministic_bounded_grid_deduplicates_nominal_and_never_mutates_inputs(self):
        table=box(1.,.02,.8);payload=box(.1,.04,.1);nominal=[0.,.92,0.];occupied=[]
        before=deepcopy((table,payload,nominal,occupied))
        first=table_candidates(table,nominal,payload,occupied)
        self.assertEqual(first,table_candidates(table,nominal,payload,occupied))
        self.assertEqual(first[0]['position'],nominal)
        self.assertLessEqual(len(first),50)
        self.assertEqual(len({tuple(r['position'])for r in first}),len(first))
        self.assertTrue(all(r['position'][1]==.92 for r in first))
        self.assertEqual(first[0]['footprint_bounds'],[[-.1,-.1],[.1,.1]])
        self.assertEqual((table,payload,nominal,occupied),before)

    def test_placed_items_and_other_job_reservations_share_the_same_exclusion_pool(self):
        table=box(1.,.02,1.);payload=box(.1,.04,.1)
        occupied=[dict(key='fixed_plate',bounds=[[-.12,-.12],[.12,.12]]),
                  dict(key='human_bowl_job',bounds=[[.25,-.2],[.65,.2]])]
        before=deepcopy(occupied)
        result=table_candidates(table,(.4,.9,0.),payload,occupied)
        self.assertNotIn([.4,.9,0.],[r['position']for r in result])
        self.assertNotIn([0.,.9,0.],[r['position']for r in result])
        self.assertTrue(result)
        for row in result:
            lower,upper=row['footprint_bounds']
            for item in occupied:
                lo,hi=item['bounds']
                gap=max(lo[0]-upper[0],lower[0]-hi[0],lo[1]-upper[1],lower[1]-hi[1])
                self.assertGreaterEqual(gap,.012-1e-9)
        renamed=deepcopy(occupied);renamed[1]['key']='robot_bowl_job'
        self.assertEqual(result,table_candidates(table,(.4,.9,0.),payload,renamed))
        self.assertEqual(occupied,before)

    def test_observed_thin_edge_strips_are_sampled_and_can_reserve_two_slots(self):
        # Probe23 table/rotation-envelope dimensions. Extending the observed
        # napkin X range over the whole depth is a conservative synthetic strip,
        # not a claim that every actual object/actor/navigation constraint fits.
        table=[[x,y,z]for x in(-7.6216397285,-5.9988398552)for y in(.8,.85)
               for z in(-8.1267490387,-7.2151494026)]
        radius=.16742758;payload=box(radius,radius,radius)
        occupied=[dict(key='observed_napkin_x_full_depth_test_strip',
            bounds=[[-7.18524,-8.1267490387],[-6.43524,-7.2151494026]])]
        nominal=[-6.81023979185,.9,-7.67094922065]
        first=table_candidates(table,nominal,payload,occupied,margin_m=.04)
        self.assertTrue(first);self.assertLessEqual(len(first),50)
        self.assertTrue(any(abs(row['position'][0]-(-7.4142121485))<1e-8 for row in first))
        self.assertTrue(any(abs(row['position'][0]-(-6.2062674352))<1e-8 for row in first))
        selected=first[0];lo,hi=selected['footprint_bounds']
        reserved=dict(key='other_bowl_job',bounds=[[v-.025 for v in lo],[v+.025 for v in hi]])
        second=table_candidates(table,selected['position'],payload,occupied+[reserved],margin_m=.04)
        self.assertTrue(second)
        self.assertNotIn(selected['position'],[row['position']for row in second])
        for row in second:
            lower,upper=row['footprint_bounds'];rlo,rhi=reserved['bounds']
            gap=max(rlo[0]-upper[0],lower[0]-rhi[0],rlo[1]-upper[1],lower[1]-rhi[1])
            self.assertGreaterEqual(gap,.04-1e-9)

    def test_exact_margin_is_allowed_but_one_mm_less_is_rejected(self):
        table=box(1.,.02,1.);payload=box(.1,.04,.1)
        at_edge=table_candidates(table,(.888,.9,0.),payload,[],grid_size=1)
        self.assertEqual(at_edge[0]['position'],[.888,.9,0.])
        outside=table_candidates(table,(.889,.9,0.),payload,[],grid_size=1)
        self.assertNotIn([.889,.9,0.],[row['position']for row in outside])
        exact=[dict(key='reserved',bounds=[[.112,-.2],[.3,.2]])]
        self.assertEqual(len(table_candidates(table,(0.,.9,0.),payload,exact,grid_size=1)),1)
        exact[0]['bounds'][0][0]=.111
        self.assertEqual(table_candidates(table,(0.,.9,0.),payload,exact,grid_size=1),[])

    def test_no_slot_is_reported_for_payload_larger_than_physical_table(self):
        self.assertEqual(table_candidates(box(.1,.02,.1),(0.,.9,0.),box(.15,.03,.15),[]),[])
        with self.assertRaises(ValueError):table_candidates([[0.,0.,0.]]*8,(0.,.9,0.),box(.1,.03,.1),[])

    def test_invalid_geometry_or_unbounded_grid_is_rejected(self):
        for invalid in ('table_nan','payload_inf','nominal_nan','occupied_nan','reversed','margin','grid','bool_grid','corner_count'):
            table=box(1.,.02,1.);payload=box(.1,.04,.1);nominal=[0.,.9,0.]
            occupied=[dict(key='reserved',bounds=[[.4,.4],[.6,.6]])];kwargs={}
            if invalid=='table_nan':table[0][1]=float('nan')
            elif invalid=='payload_inf':payload[0][2]=float('inf')
            elif invalid=='nominal_nan':nominal[0]=float('nan')
            elif invalid=='occupied_nan':occupied[0]['bounds'][0][0]=float('nan')
            elif invalid=='reversed':occupied[0]['bounds']=[[.6,.6],[.4,.4]]
            elif invalid=='margin':kwargs['margin_m']=-.01
            elif invalid=='grid':kwargs['grid_size']=8
            elif invalid=='bool_grid':kwargs['grid_size']=True
            else:table.pop()
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):table_candidates(table,nominal,payload,occupied,**kwargs)


if __name__=='__main__':unittest.main()
