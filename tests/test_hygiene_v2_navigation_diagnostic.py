"""Read-only endpoint evidence boundaries; no SDK, Env, actor or model."""
import copy
from types import SimpleNamespace
import unittest

import test_hygiene_v2_layout as layout_fixture
from household_state_bench.hygiene_v2_navigation_diagnostic import (
    declared_floor_requests,query_declared_floor_requests)
from household_state_bench.hygiene_v2_native_scene import EveningCareWorld


class EndpointDiagnosticTests(unittest.TestCase):
    def test_all_station_points_match_unchanged_full_resolver_exactly(self):
        f=layout_fixture.LayoutBoundaryTests();f.setUp();fp=f.fixture_plan();resolved=f.resolve(fp)
        standby={'bedroom_1':{'0':[-7.,.177,3.],'1':[-4.7,.177,2.45]}}
        before=copy.deepcopy(resolved)
        rows=declared_floor_requests(f.layout,resolved['regions'],fp,f.furniture,
                                    resolved['bed_geometry'],standby)
        indexed={r['purpose']:r for r in rows}
        for station,value in resolved['stations'].items():
            for uid,approach in value['approaches'].items():
                name='station:'+station+':'+uid
                if approach is None:self.assertNotIn(name,indexed);continue
                actual=indexed[name]['declared_world_m'];expected=approach['floor_request_world_m']
                self.assertEqual([actual[0],actual[2]],[expected[0],expected[2]])
        self.assertEqual(rows[0]['purpose'],'station:basin:1')
        self.assertEqual(resolved,before)
        for region,offsets in f.layout['region_approach_offsets_world_m'].items():
            anchor=resolved['regions'][region]['anchor_world_m']
            for uid,offset in offsets.items():
                if offset is not None:
                    self.assertEqual(indexed['region:'+region+':'+uid]['declared_world_m'],
                                     [anchor[i]+offset[i] for i in range(3)])

    def world(self,*,offpoint=False,nonfinite=False,advance=False):
        calls=[];clock=[0.]
        def snap(p,island=None):
            calls.append((list(p),island))
            if advance:clock[0]+=.1
            return [float('nan'),float('nan'),float('nan')] if nonfinite else [p[0]+(.2 if offpoint else 0),.177,p[2]]
        pf=SimpleNamespace(snap_point=snap,get_island=lambda p:2)
        return SimpleNamespace(pathfinder=pf,get_world_time=lambda:clock[0]),calls

    def request(self):
        return [dict(purpose='station:vanity:1',declared_world_m=[-5.05,0.,3.55],uid=1,
                     kind='FULL_LAYOUT_FLOOR_REQUEST',authored_request_not_validated=True)]

    def test_offpoint_snap_is_recorded_and_never_installed_or_retried(self):
        sim,calls=self.world(offpoint=True);request=self.request();before=copy.deepcopy(request)
        out=query_declared_floor_requests(sim,list,request,{1:[-10.,.177,-8.]},tick=0)
        self.assertEqual(request,before);self.assertEqual(len(calls),2)
        self.assertEqual(calls[0][0],[-5.05,0.,3.55]);self.assertEqual(calls[1],([-5.05,.177,3.55],2))
        self.assertFalse(out['requests'][0]['global_floor_query']['within_unchanged_floor_gate'])
        self.assertFalse(out['task_success']);self.assertEqual(out['pose_assignments'],0)
        self.assertFalse(out['snap_results_reused_as_authoring_or_actions'])

    def test_nan_snap_remains_unavailable_not_a_default_floor(self):
        sim,calls=self.world(nonfinite=True)
        out=query_declared_floor_requests(sim,list,self.request(),{1:[-10.,.177,-8.]},tick=0)
        row=out['requests'][0]['global_floor_query']
        self.assertFalse(row['finite']);self.assertEqual(row['actual_snap_world_m'],[None]*3)
        self.assertIsNone(row['island']);self.assertIsNone(row['xz_distance_m'])

    def test_native_time_change_or_nonzero_tick_is_an_error(self):
        sim,_=self.world(advance=True)
        with self.assertRaisesRegex(RuntimeError,'advanced'):
            query_declared_floor_requests(sim,list,self.request(),{1:[0.,.177,0.]},tick=0)
        sim,_=self.world()
        with self.assertRaisesRegex(ValueError,'Zero-tick'):
            query_declared_floor_requests(sim,list,self.request(),{1:[0.,.177,0.]},tick=1)

    def test_real_floor_gate_records_exact_rejection_before_raising(self):
        import numpy as np
        w=EveningCareWorld.__new__(EveningCareWorld);w.np=np;written={}
        w.mn=SimpleNamespace(Vector3=lambda *p:list(p))
        w.sim=SimpleNamespace(pathfinder=SimpleNamespace(snap_point=lambda p:[p[0]+.2,.177,p[2]]),
                              get_world_time=lambda:0.)
        w.write=lambda path,record:written.update({path:copy.deepcopy(record)})
        with self.assertRaisesRegex(RuntimeError,'no floor search'):w.floor_callback(-5.05,3.55,'station:vanity:1')
        row=written['floor_queries.json'][-1]
        self.assertEqual(row['purpose'],'station:vanity:1');self.assertFalse(row['accepted'])
        self.assertEqual(row['requested_world_m'],[-5.05,0.,3.55]);self.assertEqual(row['maximum_xz_distance_m'],.04)


if __name__=='__main__':unittest.main()
