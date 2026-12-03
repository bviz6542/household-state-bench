"""New static admission/motor boundaries with fake native pathfinding only."""
import copy
from types import SimpleNamespace as NS
import unittest

import numpy as np

from household_state_bench.hygiene_actor_routes import plan_static_nav_route,route_geometry
from household_state_bench.hygiene_v2_spatial_access import EveningCareSpatialAccess
from household_state_bench.hygiene_task_driver import HygieneTaskDriver


def world(start=(-1,0,0),goal=(1,0,0),other=(0,0,2),boxes=(),find=None):
    clock={'time':17.5};calls=[];events=[];nav=[]
    vec=lambda p:np.asarray(p,dtype=np.float32)
    actors={1:NS(base_pos=vec(start)),0:NS(base_pos=vec(other))}
    for actor in actors.values():actor.update=lambda:None
    def path_query(path):
        calls.append((list(path.requested_start),list(path.requested_end)))
        if find is not None:return find(path)
        path.points=[vec(path.requested_start),vec(path.requested_end)]
        return True
    pf=NS(find_path=path_query,snap_point=lambda p,island=-1:vec(p),get_island=lambda p:0)
    w=NS(np=np,mn=NS(Vector3=vec),hs=NS(ShortestPath=lambda:NS()),tick=0,dt=.1,
         actor=lambda uid:actors[uid],sim=NS(get_world_time=lambda:clock['time'],pathfinder=pf),
         plan={'spatial_standby_floor_world_m':{'room':{'0':list(other),'1':list(start)}}})
    d=HygieneTaskDriver.__new__(HygieneTaskDriver);d.w=w
    d.jobs={};d.actions={0:'WAIT',1:'WAIT'};d.access={0:None,1:None}
    d.flow=NS(claims={},active_work=None)
    d.added_fixture_boxes=lambda:copy.deepcopy(list(boxes));d.all_grasps=lambda:[]
    d.event=lambda kind,**fields:events.append(dict(kind=kind,**copy.deepcopy(fields)))
    d.sync_held=lambda:None
    def navigation(uid,target,region):
        nav.append((uid,list(target),region));actors[uid].base_pos=vec(target);yield
    d.nav=navigation
    spatial=EveningCareSpatialAccess(d)
    ticket=spatial.request(1,[list(goal)],list(goal),'work','room',work='Sleep')
    return d,spatial,ticket,actors,clock,calls,events,nav


def snapshot(d,actors,clock):
    return dict(bases={str(k):list(v.base_pos) for k,v in actors.items()},clock=clock['time'],
                tick=d.w.tick,claims=copy.deepcopy(d.flow.claims),jobs=dict(d.jobs),
                standbys=copy.deepcopy(d.w.plan['spatial_standby_floor_world_m']))


class StaticRouteParityBoundaries(unittest.TestCase):
    def test_real_admission_uses_existing_fixture_detour_without_idle_yield(self):
        boxes=[dict(min_world=[-.1,0,-.1],max_world=[.1,.5,.1])]
        d,s,t,a,c,q,e,n=world(boxes=boxes)
        before=snapshot(d,a,c)
        planned=plan_static_nav_route(d,a[1].base_pos,t.goal,d.added_fixture_boxes())
        measured=s.route_assessment(t,0)
        self.assertFalse(planned['direct_fixture_clear'])
        self.assertEqual(planned['status'],'PASS_STATIC_ROUTE')
        self.assertEqual(planned['path'],measured['static_route']['path'])
        self.assertEqual(measured['status'],'CLEAR')
        self.assertTrue(s.route_clear(t,0))
        self.assertEqual(snapshot(d,a,c),before)
        s.pump();self.assertTrue(t.granted);self.assertFalse(s.clear_jobs);self.assertEqual(n,[])
        self.assertTrue(all(row.get('not_model_input') is True for row in e if row['kind']=='v2_spatial_current_route_assessment'))

    def test_no_path_with_stale_points_is_not_an_actor_yield(self):
        def failed(path):path.points=[path.requested_start,path.requested_end];return False
        d,s,t,a,c,q,e,n=world(find=failed)
        before=snapshot(d,a,c)
        self.assertEqual(s.route_assessment(t,0)['status'],'NO_NAVMESH_PATH')
        self.assertFalse(s.route_clear(t,0))
        with self.assertRaisesRegex(RuntimeError,'not an actor-yield cause: NO_NAVMESH_PATH'):s.pump()
        self.assertFalse(s.clear_jobs);self.assertFalse(t.granted);self.assertEqual(n,[])
        self.assertEqual(snapshot(d,a,c),before)

    def test_fixed_goal_inside_fixture_is_not_replaced_or_yielded(self):
        boxes=[dict(min_world=[-.1,0,-.1],max_world=[.1,.5,.1])]
        d,s,t,a,c,q,e,n=world(goal=(0,0,0),boxes=boxes)
        before=snapshot(d,a,c)
        row=s.route_assessment(t,0)
        self.assertEqual(row['status'],'STATIC_FIXTURE_UNSUPPORTED')
        self.assertEqual(row['static_route']['canonical_goal'],[0.,0.,0.])
        with self.assertRaisesRegex(RuntimeError,'STATIC_FIXTURE_UNSUPPORTED'):s.pump()
        self.assertEqual(snapshot(d,a,c),before);self.assertEqual(n,[]);self.assertFalse(s.clear_jobs)

    def test_empty_nonfinite_wrong_start_or_goal_native_paths_fail_closed(self):
        for shape in ('empty','nonfinite','wrong_start','wrong_goal'):
            def malformed(path):
                path.points=[path.requested_start,path.requested_end]
                if shape=='empty':path.points=[]
                elif shape=='nonfinite':path.points=[[float('nan'),0,0],path.requested_end]
                elif shape=='wrong_start':path.points=[[9,0,0],path.requested_end]
                else:path.points=[path.requested_start,[9,0,0]]
                return True
            with self.subTest(shape=shape):
                d,s,t,a,c,q,e,n=world(find=malformed);before=snapshot(d,a,c)
                self.assertEqual(s.route_assessment(t,0)['status'],'BAD_NATIVE_ROUTE')
                self.assertFalse(s.route_clear(t,0))
                with self.assertRaisesRegex(RuntimeError,'BAD_NATIVE_ROUTE'):s.pump()
                self.assertEqual(snapshot(d,a,c),before);self.assertEqual(n,[])

    def test_singleton_checks_both_actor_and_fixture_occupancy(self):
        def singleton(path):path.points=[path.requested_end];return True
        d,s,t,a,c,q,e,n=world(start=(1,0,0),goal=(1,0,0),find=singleton)
        self.assertTrue(s.route_clear(t,0))
        row=s.route_assessment(t,0)
        self.assertEqual(row['static_route']['points'],[])
        a[0].base_pos=d.w.mn.Vector3([1.1,0,0])
        self.assertEqual(s.route_assessment(t,0)['status'],'OTHER_ACTOR_BLOCKED')
        boxes=[dict(min_world=[.9,0,-.1],max_world=[1.1,.5,.1])]
        d,s,t,*_=world(start=(1,0,0),goal=(1,0,0),find=singleton,boxes=boxes)
        self.assertEqual(s.route_assessment(t,0)['status'],'STATIC_FIXTURE_UNSUPPORTED')

    def test_original_radii_and_fixture_AND_are_not_relaxed(self):
        points=[[-1,0,0],[1,0,0]]
        self.assertFalse(route_geometry(points,[0,0,.449],[])['actor_clear'])
        self.assertTrue(route_geometry(points,[0,0,.451],[])['actor_clear'])
        boundary=dict(min_world=[-.1,0,.25],max_world=[.1,.5,.3])
        clear=dict(min_world=[-.1,0,.251],max_world=[.1,.5,.3])
        row=route_geometry(points,[0,0,2],[boundary])
        self.assertTrue(row['actor_clear']);self.assertFalse(row['fixture_clear'])
        self.assertEqual(row['fixture_intersections'],[dict(index=0,fixture_id=None)])
        self.assertTrue(route_geometry(points,[0,0,2],[clear])['fixture_clear'])
        with self.assertRaises(ValueError):route_geometry([],[0,0,2],[])

    def test_actor_clearance_is_fresh_after_safe_route_observation(self):
        d,s,t,a,c,q,e,n=world()
        self.assertTrue(s.route_clear(t,0))
        a[0].base_pos=d.w.mn.Vector3([0,0,0]);before=snapshot(d,a,c)
        self.assertFalse(s.route_clear(t,0))
        self.assertEqual(s.route_assessment(t,0)['status'],'OTHER_ACTOR_BLOCKED')
        self.assertEqual(snapshot(d,a,c),before)

    def test_same_declared_standby_still_blocking_has_no_fake_clear_ack(self):
        d,s,t,a,c,q,e,n=world(start=(-2,0,0),goal=(2,0,0),other=(0,0,0))
        before=snapshot(d,a,c);s.pump()
        self.assertIn(0,s.clear_jobs);self.assertFalse(t.granted)
        with self.assertRaisesRegex(RuntimeError,'OTHER_ACTOR_BLOCKED_AT_DECLARED_STANDBY'):
            next(s.clear_jobs[0])
        self.assertEqual(n,[]);self.assertEqual(snapshot(d,a,c),before)
        self.assertFalse(any(row['kind']=='v2_spatial_real_clear_ack' for row in e))
        self.assertFalse(s.clearing)

    def test_active_work_and_FIFO_zone_guards_remain(self):
        d,s,t,a,c,q,e,n=world(other=(1,0,0))
        # The other actor in this ticket is the robot; represent its ongoing lease.
        owner=NS(points=[[1,0,0]])
        s.owners[0]=owner;s.pump()
        self.assertFalse(t.granted);self.assertFalse(s.clear_jobs);self.assertEqual(n,[])
        d,s,t,a,c,q,e,n=world(other=(0,0,2))
        second=s.request(0,[[1.1,0,0]],[1.1,0,0],'transport','room',item='face_towel')
        s.pump();self.assertTrue(t.granted);self.assertFalse(second.granted)
        self.assertEqual(d.flow.claims,{})
        d.flow.active_work='WashFace'
        with self.assertRaisesRegex(RuntimeError,'preempt'):
            next(s.clear(1,[[1,0,0]],'room'))

    def test_real_motor_initial_branch_consumes_the_shared_static_route(self):
        boxes=[dict(min_world=[-.1,0,-.1],max_world=[.1,.5,.1])]
        d,s,t,a,c,q,e,n=world(start=(0,0,2),other=(-1,0,0),boxes=boxes)
        # Exercise the real robot nav generator without a simulator/controller.
        del d.nav
        d.w.layout={'approach_offsets_m':{'CPU_fixed':{'0':[0,0,0]}}}
        planned=plan_static_nav_route(d,a[0].base_pos,[1,0,0],boxes)
        job=HygieneTaskDriver.nav(d,0,np.asarray([1.,0.,0.]),'CPU_fixed')
        count=0
        while True:
            try:next(job)
            except StopIteration:break
            count+=1;d.w.tick+=1;c['time']+=d.w.dt
            self.assertLess(count,100)
        logged=next(row for row in e if row['kind']=='native_static_route_assessment')
        self.assertEqual(logged['path'],planned['path'])
        np.testing.assert_array_equal(a[0].base_pos,d.w.mn.Vector3([1,0,0]))
        self.assertFalse(any(row['kind']=='native_current_actor_detour' for row in e))
        self.assertGreater(count,0)


if __name__=='__main__':unittest.main()
