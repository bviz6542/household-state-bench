import unittest
from types import SimpleNamespace as NS
import numpy as np

from household_state_bench.hygiene_actor_routes import (
    detour_vertices,segment_clear,plan_actor_detour,actor_motion_state,connected_floor_approach,static_fixture_route,
)


class CurrentActorRoutes(unittest.TestCase):
    def test_only_world_fixed_pump_reaching_can_bend_spine(self):
        from household_state_bench.hygiene_standing_care import care_fit_groups
        keys=('pelvis','spine1','spine2','spine3','left_collar','left_shoulder','left_elbow','left_wrist','right_collar','right_shoulder','right_elbow','right_wrist','left_hip','left_foot')
        names={k:i for i,k in enumerate(keys)};reverse={v:k for k,v in names.items()}
        human=NS(sim_obj=NS(get_link_num_joint_pos=lambda i:4,get_link_joint_pos_offset=lambda i:4*i,get_link_name=lambda i:reverse[i]))
        for phase in ('cleanser_dispense','moisturizer_dispense'):
            chosen=[g['name'] for g in care_fit_groups(human,names,phase)]
            self.assertEqual(chosen[:3],['spine1','spine2','spine3']);self.assertNotIn('left_hip',chosen)
        for phase in ('face_rub','lotion_rub'):
            chosen=[g['name'] for g in care_fit_groups(human,names,phase,True)]
            self.assertEqual(len(chosen),8);self.assertFalse(any('spine' in x or 'foot' in x for x in chosen))

    def test_feasible_reference_does_not_mask_the_common_model_grammar(self):
        from household_state_bench.hygiene_task_driver import reference_choice,GRAMMAR
        options=[('RETURN_ITEM','toothpaste'),('RETURN_ITEM','face_towel'),('SUPPLY_ITEM','moisturizer')]
        self.assertEqual(reference_choice(options),'SUPPLY_ITEM moisturizer')
        self.assertIsNone(reference_choice([('RETURN_ITEM','face_towel')]))
        self.assertIn('RETURN_ITEM face_towel',GRAMMAR)
        self.assertEqual(len(options),3)

    def test_spatial_release_keeps_owner_until_clear_and_aftercare_is_explicit(self):
        from unittest.mock import patch
        from household_state_bench.hygiene_task_driver import HygieneTaskDriver
        from household_state_bench.hygiene_reference import HygieneReference
        from household_state_bench.hygiene_spatial_access_v1 import SpatialAccess
        from household_state_bench.hygiene_workflow import WORKS
        d=HygieneTaskDriver.__new__(HygieneTaskDriver);d.aftercare_cleared=False
        actor=NS(base_pos=[1,0,3])
        d.flow=NS(completed=set(WORKS),human_work=None)
        d.w=NS(work_center=[1,0,2],actor=lambda uid:actor,tick=0,
               sim=NS(get_world_time=lambda:0.))
        observed=[]
        def nav(uid,target,region):
            observed.append((uid,region));yield 'real_standing_transition';yield 'real_walking_interval'
            actor.base_pos=[1,0,5]
        def transfer(*args):yield 'same_ID_release'
        d.nav=nav;d.event=lambda *args,**kw:observed.append((args,kw))
        with patch.object(HygieneReference,'transport',transfer):
            g=d.transport(1,'RETURN_ITEM','face_towel','used_towel_receiver')
            self.assertEqual(next(g),'same_ID_release');self.assertFalse(d.aftercare_cleared)
            with self.assertRaises(StopIteration):next(g)
        # The primitive ends at release. V24's spatial owner, rather than the
        # primitive, must remain live through the actual post-release walk.
        self.assertEqual(observed,[])
        spatial=SpatialAccess.__new__(SpatialAccess);spatial.d=d;spatial.w=d.w
        ticket=NS(uid=1,seq=0,parent=None,depth=1,points=[[1,0,3]],
                  item='face_towel',operation='RETURN_ITEM')
        spatial.owners={1:ticket};spatial.queue=[];spatial.clearing=set()
        spatial.radius=.45;spatial.held=lambda:[]
        g=spatial.release(ticket)
        for expected in ('real_standing_transition','real_walking_interval'):
            self.assertEqual(next(g),expected)
            self.assertIs(spatial.owners[1],ticket)
            self.assertIn(1,spatial.clearing)
            self.assertFalse(d.aftercare_cleared)
        with self.assertRaises(StopIteration):next(g)
        self.assertEqual(spatial.owners,{})
        self.assertEqual(spatial.clearing,set())
        self.assertFalse(d.aftercare_cleared)
        self.assertIn((1,'internal_after_care_standby'),observed)
        clear_ack=next(kw for args,kw in observed if isinstance(args,tuple)
                       and args==('spatial_clear_ack',))
        self.assertFalse(clear_ack['task_credit'])
        self.assertFalse(clear_ack['aftercare_flag_changed'])
        self.assertEqual(clear_ack['actual_base'],[1,0,5])
        # The semantic aftercare flag belongs only to the explicit final
        # leave-care-area operation, and is set after its navigation completes.
        g=d.leave_care_area()
        for expected in ('real_standing_transition','real_walking_interval'):
            self.assertEqual(next(g),expected);self.assertFalse(d.aftercare_cleared)
        with self.assertRaises(StopIteration):next(g)
        self.assertTrue(d.aftercare_cleared)
        self.assertEqual(observed[-1][0],('human_aftercare_workstation_cleared',))
        self.assertFalse(observed[-1][1]['task_credit'])

    def test_transport_spine_assist_excludes_pelvis_and_legs(self):
        from household_state_bench.hygiene_human_reach_v5 import transport_fit_groups
        names={name:i for i,name in enumerate(('pelvis','spine1','spine2','spine3','left_collar','left_shoulder','left_elbow','left_wrist','left_hip','left_knee','left_foot'))}
        reverse={v:k for k,v in names.items()}
        human=NS(sim_obj=NS(get_link_num_joint_pos=lambda i:4,get_link_joint_pos_offset=lambda i:4*i,get_link_name=lambda i:reverse[i]))
        groups=transport_fit_groups(human,names)
        self.assertEqual([g['name'] for g in groups],['spine1','spine2','spine3','left_collar','left_shoulder','left_elbow','left_wrist'])
        with self.assertRaises(ValueError):transport_fit_groups(human,{k:v for k,v in names.items() if k!='spine2'})

    def test_spot_motion_reads_just_one_actual_effector(self):
        calls=[]
        def ee(index):
            calls.append(index)
            if index!=0:raise ValueError('No such Spot effector')
            return NS(translation=[4,5,6])
        actor=NS(base_pos=[1,2,3],params=NS(ee_links=[17]),ee_transform=ee)
        self.assertEqual(actor_motion_state(actor),[1,2,3,4,5,6])
        self.assertEqual(calls,[0])

    def test_human_motion_includes_both_actual_effectors(self):
        actor=NS(base_pos=[1,2,3],params=NS(ee_links=[17,21]),ee_transform=lambda i:NS(translation=[4+i,5,6]))
        self.assertEqual(actor_motion_state(actor),[1,2,3,4,5,6,5,5,6])

    def test_nonfinite_motion_is_not_silent_wait(self):
        actor=NS(base_pos=[1,2,3],params=NS(ee_links=[17]),ee_transform=lambda i:NS(translation=[4,float('nan'),6]))
        with self.assertRaises(ValueError):actor_motion_state(actor)

    def world(self,snap_error=0.):
        def snap(p,island=-1):return np.asarray(p)+[snap_error,0,0]
        def find(path):
            path.points=[path.requested_start,path.requested_end]
            return True
        world=NS(np=np,mn=NS(Vector3=lambda p:np.asarray(p,dtype=float)),
            hs=NS(ShortestPath=lambda:NS()),sim=NS(get_world_time=lambda:17.5,
                pathfinder=NS(snap_point=snap,find_path=find,get_island=lambda p:0)))
        return NS(w=world)

    def test_object_height_never_selects_a_disconnected_bed_island(self):
        calls=[]
        def snap(p,island=-1):
            calls.append((list(p),island))
            return np.asarray(p) if island==0 else np.asarray([p[0],.78,p[2]])
        pf=NS(get_island=lambda p:0 if p[1]<.3 else 2,snap_point=snap)
        request,actual,island=connected_floor_approach(pf,np.asarray,[-3.85,.57,6.22],[-9,.177,-8])
        self.assertEqual(request,[-3.85,.177,6.22]);self.assertEqual(island,0)
        self.assertEqual(calls,[([-3.85,.177,6.22],0)])
        self.assertEqual(actual[1],.177)

    def test_no_current_walking_island_rejects_without_fallback(self):
        pf=NS(get_island=lambda p:-1)
        with self.assertRaises(ValueError):connected_floor_approach(pf,np.asarray,[1,.8,2],[0,.177,0])

    def test_fixed_fixture_path_uses_clear_native_segments_without_goal_edit(self):
        from household_state_bench.family_navigation import path_clear
        boxes=[dict(min_world=[-.1,0,-.1],max_world=[.1,.5,.1])]
        result=static_fixture_route(self.world(),[-1,0,0],[1,0,0],boxes)
        self.assertIsNotNone(result['points']);self.assertEqual(result['points'][-1],[1.,0.,0.])
        self.assertTrue(path_clear([[-1,0,0]]+result['points'],boxes,.25))
        self.assertEqual(result['actual_native_seconds'],17.5)

    def test_fixture_endpoint_inside_clearance_is_rejected(self):
        boxes=[dict(min_world=[-.1,0,-.1],max_world=[.1,.5,.1])]
        self.assertIsNone(static_fixture_route(self.world(),[-1,0,0],[0,0,0],boxes)['points'])

    def test_declared_sides_clear_near_boundary_without_changing_goal(self):
        start=[-.46,0,0];goal=[1,0,0];other=[0,0,0]
        self.assertFalse(segment_clear(start,goal,other,.45))
        for side in (1,-1):
            route=[start]+detour_vertices(start,goal,other,.45,side)+[goal]
            self.assertTrue(all(segment_clear(a,b,other,.45) for a,b in zip(route,route[1:])))
        self.assertEqual(goal,[1,0,0])

    def test_actual_path_choice_retains_all_candidate_evidence(self):
        result=plan_actor_detour(self.world(),[-.46,0,0],[1,0,0],[0,0,0],[])
        self.assertEqual(result['selected_index'],0)
        self.assertEqual(len(result['trials']),2)
        self.assertTrue(all(r['accepted'] for r in result['trials']))
        self.assertEqual(result['points'][-1],[1.,0.,0.])
        self.assertFalse(result['pose_changed'])
        self.assertEqual(result['actual_native_seconds'],17.5)

    def test_far_native_snap_rejects_both_sides_without_fallback(self):
        result=plan_actor_detour(self.world(snap_error=2.),[-.46,0,0],[1,0,0],[0,0,0],[])
        self.assertIsNone(result['points'])
        self.assertIsNone(result['selected_index'])
        self.assertTrue(all(not r['accepted'] for r in result['trials']))

    def test_wall_rejects_rear_vertices_but_open_side_still_connects(self):
        driver=self.world()
        def snap(p,island=-1):
            p=np.asarray(p).copy()
            # A counter wall clips both rectangular rear corners. Independently
            # valid lateral vertices must remain usable without moving the goal.
            p[0]=max(p[0],-.5)
            return p
        driver.w.sim.pathfinder.snap_point=snap
        start=[-.46,0,0];goal=[1,0,0];other=[0,0,0]
        result=plan_actor_detour(driver,start,goal,other,[])
        self.assertEqual(result['selected_method'],'eight_radial_native_graph')
        self.assertEqual(result['points'][-1],goal)
        route=[start]+result['points']
        self.assertTrue(all(segment_clear(a,b,other,.45) for a,b in zip(route,route[1:])))
        self.assertEqual(len(result['radial_candidates']),8)
        self.assertTrue(all(not r['accepted'] for r in result['trials']))

    def test_occupied_final_goal_is_not_replaced_by_a_free_radial_point(self):
        result=plan_actor_detour(self.world(),[-1,0,0],[.1,0,0],[0,0,0],[])
        self.assertIsNone(result['points'])
        self.assertEqual(result['fixed_final_destination'],[.1,0,0])


if __name__=='__main__':unittest.main()
