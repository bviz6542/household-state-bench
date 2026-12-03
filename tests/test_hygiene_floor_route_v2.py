"""New floor-start representation boundaries; no SDK/native execution."""
import copy
import unittest

import numpy as np

from household_state_bench.hygiene_actor_routes import plan_static_nav_route
from household_state_bench.hygiene_task_driver import HygieneTaskDriver
from test_hygiene_static_route_v1 import world,snapshot


BODY=[-10.515589714050293,0.1775885820388794,-8.19507884979248]
FLOOR=[-10.515589714050293,0.177588552236557,-8.19507884979248]
CASE24_GOAL=[-10.21558952331543,0.177588552236557,-8.165079116821289]


def observed_floor(d):
    """The saved case23 Y delta, represented with the fixture's native float32."""
    snaps=[]
    def snap(point,island):
        snaps.append((list(point),island))
        return d.w.mn.Vector3([point[0],FLOOR[1],point[2]])
    d.w.sim.pathfinder.snap_point=snap
    return snaps


class CurrentFloorStartBoundaries(unittest.TestCase):
    def test_saved_case23_floor_and_case24_body_starts_keep_exact_physical_endpoints(self):
        for first,goal,representation in ((FLOOR,FLOOR,'CURRENT_ISLAND_FLOOR'),(BODY,CASE24_GOAL,'BODY')):
            with self.subTest(representation=representation):
                def query(path):
                    path.points=[np.asarray(first,dtype=np.float32),path.requested_end]
                    return True
                d,s,t,a,c,queries,events,nav=world(start=BODY,goal=goal,find=query)
                snaps=observed_floor(d);before=snapshot(d,a,c)
                row=plan_static_nav_route(d,a[1].base_pos,t.goal,[])
                self.assertEqual(row['status'],'PASS_STATIC_ROUTE')
                self.assertEqual(row['raw_start_representation'],representation)
                self.assertEqual(row['requested_body_start'],BODY)
                self.assertEqual(row['canonical_floor_start'],FLOOR)
                self.assertEqual(row['canonical_goal'],goal)
                self.assertEqual(row['raw_points'],[first,goal])
                self.assertEqual(row['path'],[BODY,goal])
                self.assertEqual(row['points'],[goal])
                self.assertEqual(queries,[(BODY,goal)])
                self.assertEqual(snaps,[(BODY,0)])
                self.assertEqual(snapshot(d,a,c),before);self.assertEqual(nav,[])

    def test_unsupported_or_horizontal_floor_start_fails_before_path_query(self):
        for mode in ('nonfinite','wrong_island','no_island','horizontal_shift'):
            with self.subTest(mode=mode):
                d,s,t,a,c,queries,events,nav=world(start=BODY,goal=FLOOR)
                observed_floor(d);pf=d.w.sim.pathfinder
                if mode=='nonfinite':pf.snap_point=lambda p,island:np.asarray([p[0],float('nan'),p[2]])
                elif mode=='wrong_island':pf.get_island=lambda p:0 if list(p)==BODY else 1
                elif mode=='no_island':pf.get_island=lambda p:-1
                else:pf.snap_point=lambda p,island:d.w.mn.Vector3([p[0]+.01,FLOOR[1],p[2]])
                before=snapshot(d,a,c)
                self.assertEqual(s.route_assessment(t,0)['status'],'BAD_CURRENT_FLOOR_START')
                with self.assertRaisesRegex(RuntimeError,'not an actor-yield cause: BAD_CURRENT_FLOOR_START'):s.pump()
                self.assertEqual(queries,[]);self.assertEqual(nav,[]);self.assertFalse(s.clear_jobs)
                self.assertFalse(t.granted);self.assertEqual(snapshot(d,a,c),before)

    def test_third_start_or_wrong_canonical_goal_still_fails_exact_membership(self):
        for mode in ('unsupported_third_y','different_start_xz','different_goal_y'):
            with self.subTest(mode=mode):
                def query(path):
                    first=copy.deepcopy(FLOOR);last=copy.deepcopy(FLOOR)
                    if mode=='unsupported_third_y':first[1]=float(np.nextafter(np.float32(BODY[1]),np.float32(float('inf'))))
                    elif mode=='different_start_xz':first[0]+=.01
                    else:last[1]=BODY[1]
                    path.points=[first,last];return True
                d,s,t,a,c,queries,events,nav=world(start=BODY,goal=FLOOR,find=query)
                observed_floor(d);before=snapshot(d,a,c)
                row=plan_static_nav_route(d,a[1].base_pos,t.goal,[])
                self.assertEqual(row['status'],'BAD_NATIVE_ROUTE')
                self.assertEqual(row['canonical_goal'],FLOOR)
                self.assertEqual(snapshot(d,a,c),before);self.assertEqual(nav,[])

    def test_real_motor_keeps_old_body_origin_then_consumes_exact_floor_waypoint(self):
        def query(path):
            first=np.asarray([path.requested_start[0],FLOOR[1],path.requested_start[2]],dtype=np.float32)
            path.points=[first,path.requested_end];return True
        d,s,t,a,c,queries,events,nav=world(start=(0,0,0),other=BODY,find=query)
        del d.nav
        d.w.layout={'approach_offsets_m':{'CPU_floor':{'0':[0,0,0]}}}
        observed_floor(d)
        job=HygieneTaskDriver.nav(d,0,np.asarray(FLOOR),'CPU_floor')
        count=0
        while True:
            try:next(job)
            except StopIteration:break
            count+=1;d.w.tick+=1;c['time']+=d.w.dt
            self.assertLess(count,3)
        static=next(row for row in events if row['kind']=='native_static_route_assessment')
        self.assertEqual(static['path'],[BODY,FLOOR])
        self.assertEqual(static['raw_points'],[FLOOR,FLOOR])
        self.assertEqual(count,1)
        np.testing.assert_array_equal(a[0].base_pos,d.w.mn.Vector3(FLOOR))
        self.assertFalse(any(row['kind']=='native_current_actor_detour' for row in events))


if __name__=='__main__':unittest.main()
