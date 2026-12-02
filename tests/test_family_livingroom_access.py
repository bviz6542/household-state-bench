"""R15 serial-chain and route callback contracts, not native path evidence."""
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import uuid

import numpy as np

from household_state_bench.native_family_reference import FamilyReference
from household_state_bench.native_family_livingroom import load_human_table_reach_model,optimistic_human_table_reach,HumanTableAccessPutdown

ROOT=Path(__file__).resolve().parents[1]
ORIGINS=[[-.004639,.094661,-.021864],[.007671,.116565,-.006639],[-.003799,.043077,.022548],[.047234,.106019,-.013225],
    [.083111,.041498,-.021713],[.264716,-.055787,-.025490],[.219188,.005863,.002282],[.094514,-.014671,.018931]]
NAMES=['spine1','spine2','spine3','left_collar','left_shoulder','left_elbow','left_wrist','left_index1']


class TableAccessBoundaries(unittest.TestCase):
    def model(self):
        return dict(spine1_origin=ORIGINS[0],spine1_horizontal_radius=math.hypot(ORIGINS[0][0],ORIGINS[0][2]),
            chain_radius_m=sum(float(np.linalg.norm(v)) for v in ORIGINS[1:]),base_offset_y=-.9,urdf_sha256='synthetic_source_contract')

    def test_exact_chain_parser_and_closed_far_stance_bound_with_no_empirical_margin(self):
        folder=ROOT/'build/test_family_access'/uuid.uuid4().hex;folder.mkdir(parents=True);path=folder/'fixture.urdf'
        xml='<robot>'+''.join('<joint name="'+name+'"><parent link="'+parent+'"/><child link="'+name+'"/><origin xyz="'+' '.join(str(v) for v in xyz)+'" rpy="0 0 0"/></joint>' for name,parent,xyz in zip(NAMES,['pelvis']+NAMES[:-1],ORIGINS))+'</robot>'
        try:
            path.write_text(xml,encoding='utf-8');model=load_human_table_reach_model(path)
            self.assertAlmostEqual(model['chain_radius_m'],.966498626020863,places=12)
            hand=[-2.7309884130954742,.920006251335144,-1.812209814786911];far=[-2.7499632835388184,.1775885820388794,-2.8622281551361084]
            rejected=optimistic_human_table_reach(model,far,hand);self.assertFalse(rejected['accepted']);self.assertGreater(rejected['optimistic_required_m'],1.05)
            closer=optimistic_human_table_reach(model,[-2.749963,.177588582,-2.412228],hand);self.assertTrue(closer['accepted']);self.assertEqual(closer['planning_margin_m'],0.)
            with self.assertRaises(ValueError):optimistic_human_table_reach(model,[float('nan'),0,0],hand)
            path.write_text(xml.replace('parent link="spine1"','parent link="wrong"'),encoding='utf-8')
            with self.assertRaises(ValueError):load_human_table_reach_model(path)
        finally:path.unlink();folder.rmdir()

    def test_shared_default_route_preserved_but_guarded_far_direct_cannot_preempt_close_detour(self):
        def context():
            ref=FamilyReference.__new__(FamilyReference);events=[];find_calls=[]
            start=np.asarray([3.,0.,0.]);close=np.asarray([.48,0.,0.]);far=np.asarray([1.05,0.,0.]);waypoint=np.asarray([2.,0.,1.])
            def snap(value):
                p=np.asarray(value)
                if p[1]>.1:return close.copy() if np.linalg.norm(p[[0,2]])<.9 else far.copy()
                return p.copy()
            def find(path):
                a,b=np.asarray(path.requested_start),np.asarray(path.requested_end);find_calls.append((a.copy(),b.copy()))
                if np.allclose(a,start) and np.allclose(b,close):return False
                path.points=[a.copy(),b.copy()];path.geodesic_distance=float(np.linalg.norm(b-a));return True
            ref.w=NS(np=np,actor=lambda uid:NS(base_pos=start),ready_table=NS(translation=np.zeros(3)),chair=NS(translation=np.zeros(3)),floor_y=0.,
                rotated_bounds=lambda obj:(np.asarray([-.1,0.,-.1]),np.asarray([.1,.1,.1])),sim=NS(pathfinder=NS(snap_point=snap,find_path=find)),
                hs=NS(ShortestPath=lambda:NS()),mn=NS(Vector3=lambda *v:np.asarray(v[0] if len(v)==1 else v)))
            ref.event=lambda *a,**kw:events.append(kw);return ref,find_calls,close,far,waypoint
        with patch('household_state_bench.family_navigation.path_clear',return_value=True),patch('household_state_bench.family_navigation.obstacle_waypoints',return_value=[(2.,1.)]):
            ref,calls,close,far,waypoint=context();unfiltered=ref.route(1,np.zeros(3));np.testing.assert_allclose(unfiltered[-1],far)
            ref,calls,close,far,waypoint=context();predicates=[]
            def guard(point):predicates.append(point.copy());return np.linalg.norm(point[[0,2]])<.9
            guarded=ref.route(1,np.zeros(3),candidate_guard=guard);np.testing.assert_allclose(guarded[-1],close);np.testing.assert_allclose(guarded[0],waypoint)
            self.assertTrue(any(np.allclose(p,far) for p in predicates));self.assertFalse(any(np.allclose(b,far) for a,b in calls))

    def test_actual_faced_stance_is_checked_before_unchanged_rigid_solver(self):
        motion=HumanTableAccessPutdown.__new__(HumanTableAccessPutdown);rows=[];model=self.model();root=np.eye(4);root[:3,3]=[-2.749963,1.0775886,-2.862228]
        motion.w=NS(np=np);motion.human=NS(sim_obj=NS(transformation=root),base_pos=root[:3,3]-[0,.9,0]);motion.target=np.eye(4);motion.target[:3,3]=[-2.749963,.355108,-1.812228]
        motion.attachment=np.eye(4);motion.attachment[:3,3]=-np.asarray([.01897487,.5648983,.00001827])
        def require(condition,message):
            if not condition:raise RuntimeError(message)
        motion.ref=NS(human_table_reach_model=lambda:model,require=require);motion._row=lambda stage,**fields:rows.append(fields)
        with patch('household_state_bench.native_family_livingroom_putdown.HumanHeldTablePutdown._plan_lower',return_value='unchanged_solver') as solver:
            root[2,3]=-3.7;motion.human.base_pos=root[:3,3]-[0,.9,0]
            with self.assertRaisesRegex(RuntimeError,'exceeds declared body reach envelope'):motion._plan_lower()
            solver.assert_not_called();self.assertFalse(rows[-1]['accepted'])
            root[2,3]=-2.862228;motion.human.base_pos=root[:3,3]-[0,.9,0]
            self.assertEqual(motion._plan_lower(),'unchanged_solver');self.assertTrue(rows[-1]['accepted']);solver.assert_called_once()


if __name__=='__main__':unittest.main()
