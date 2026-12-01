"""CPU geometry and measured-stage counter checks; not native motion proof."""
import ast
from copy import deepcopy
import importlib
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from household_state_bench import dinner_portion_motion_v8 as motion


class Matrix:
    def __init__(self, rotation=None, translation=(0.,0.,0.)):
        self.rotation=rotation or ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.));self.translation=tuple(translation)
    def transform_point(self,p):return motion._add(motion._matvec(self.rotation,p),self.translation)
    def __getitem__(self,column):
        return tuple(self.rotation[row][column]for row in range(3))+(0.,)if column<3 else self.translation+(1.,)
    def __matmul__(self,other):return Matrix(motion._matmul(self.rotation,other.rotation),self.transform_point(other.translation))
    def inverted(self):
        r=motion._transpose(self.rotation);return Matrix(r,motion._mul(motion._matvec(r,self.translation),-1.))


def matrix_columns(*columns):
    return Matrix(tuple(tuple(columns[c][r]for c in range(3))for r in range(3)),tuple(columns[3][:3]))


def native_object(identity,*,transform=None,frame=None):
    obj=SimpleNamespace(object_id=identity,handle='actual_'+str(identity),transformation=transform or Matrix())
    obj.visual_scene_nodes=[SimpleNamespace(absolute_transformation=lambda:obj.transformation@(frame or Matrix()),
        cumulative_bb=SimpleNamespace(min=(-.102,0.,-.102),max=(.102,.078,.102)))]
    return obj


class PortionGeometryTests(unittest.TestCase):
    def test_cycle_boundaries_end_exactly_at_twelve_without_third_cycle(self):
        self.assertEqual(motion.portion_clock(0.)['stage'],'dip')
        self.assertEqual(motion.portion_clock(6.)['cycle_index'],1)
        final=motion.portion_clock(12.)
        self.assertEqual((final['phase'],final['cycle_index'],final['stage']),(1.,1,'complete'))
        self.assertEqual(motion.portion_clock(12.1)['cycle_index'],1)
        with self.assertRaises(ValueError):motion.portion_clock(-1.)

    def test_ladle_tilts_about_visible_bowl_without_losing_palm_grip(self):
        target=(1.,1.1,2.)
        for angle in(0.,math.radians(60),math.radians(70)):
            g=motion.portion_grip_geometry(target,(1.,0.,0.),tilt_radians=angle)
            self.assertLess(math.dist(Matrix(g['ladle_rotation'],g['grip']).transform_point(motion.BOWL_CENTER_LOCAL),target),1e-10)
            self.assertLess(math.dist(Matrix(g['wrist_rotation'],g['right']).transform_point(motion.PALM_GRIP_WRIST_LOCAL),g['grip']),1e-10)

    def test_pour_requires_center_over_real_opening_height_and_tilt(self):
        self.assertTrue(motion.opening_pour_evidence((0.,1.065,0.),(0.,.5,.866),(0.,1.,0.))['pour_geometric'])
        for center,up in(((.08,1.065,0.),(0.,.5,.866)),((0.,.98,0.),(0.,.5,.866)),((0.,1.065,0.),(0.,1.,0.))):
            self.assertFalse(motion.opening_pour_evidence(center,up,(0.,1.,0.))['pour_geometric'])

    def test_time_stage_without_measured_geometry_never_counts_scoops_or_pours(self):
        count=motion.PortionCrossings()
        count.observe(0,'pour',valid=True,dip_geometric=False,pour_geometric=True,native_time=4.)
        self.assertEqual(len(count.poured),0)
        count.observe(0,'dip',valid=False,dip_geometric=True,pour_geometric=False,native_time=0.)
        self.assertEqual(len(count.scooped),0)
        for i in range(3):count.observe(0,'dip',valid=True,dip_geometric=True,pour_geometric=False,native_time=i*.1)
        for i in range(3):count.observe(0,'pour',valid=True,dip_geometric=False,pour_geometric=True,native_time=4+i*.1)
        self.assertEqual((len(count.scooped),len(count.poured),len(count.events)),(1,1,2))

    def test_dense_ik_targets_preserve_all_original_cartesian_knots_and_timing(self):
        points=motion.portion_key_targets((0.,1.065,0.),(-.64,.978,0.))
        self.assertEqual(len(points),37)
        self.assertEqual(tuple(p['phase']for p in points),motion.KEY_PHASES)
        old=points[::motion.IK_SUBDIVISIONS]
        self.assertEqual(tuple(p['phase']for p in old),motion.BASE_KEY_PHASES)
        self.assertEqual(tuple(round(math.degrees(p['tilt_radians']),7)for p in old),(0.,0.,0.,0.,0.,25.,60.,70.,0.,0.))
        self.assertEqual(tuple(p['bowl_world']for p in old[:3]),((0.,1.065,0.),(.008,1.065,0.),(0.,1.065,0.)))
        for i in range(len(old)-1):
            for part in range(motion.IK_SUBDIVISIONS):
                p=points[i*motion.IK_SUBDIVISIONS+part];a=part/motion.IK_SUBDIVISIONS
                self.assertLess(math.dist(p['bowl_world'],motion._lerp(old[i]['bowl_world'],old[i+1]['bowl_world'],a)),1e-12)
                self.assertAlmostEqual(p['tilt_radians'],old[i]['tilt_radians']*(1-a)+old[i+1]['tilt_radians']*a)
        self.assertEqual(motion.portion_clock(4.9)['stage'],'pour')
        self.assertEqual(motion.portion_clock(4.95)['stage'],'return')
        self.assertEqual(motion.portion_clock(12.)['duration_seconds'],12.)
        self.assertEqual(points[0]['bowl_world'],points[-1]['bowl_world'])
        self.assertGreater(max(p['tilt_radians']for p in points),math.radians(60))


class NativeFrameDoubleTests(unittest.TestCase):
    def setUp(self):
        self.native=patch.dict('sys.modules',{'magnum':SimpleNamespace(Vector3=lambda p:tuple(p),Vector4=lambda p:tuple(p),Matrix4=matrix_columns)})
        self.native.start();self.addCleanup(self.native.stop)

    def make_pose(self):
        sim=SimpleNamespace(now=0.);sim.get_world_time=lambda:sim.now
        ladle_frame=Matrix(translation=(0.,.1335,0.));soup_frame=Matrix(translation=(0.,.002,0.));bowl_frame=Matrix(translation=(0.,.03,0.))
        ladle=native_object(2,frame=ladle_frame);pot=native_object(1,transform=Matrix(translation=(0.,1.01,0.)))
        soup=native_object(3,transform=Matrix(translation=(0.,1.10,0.)),frame=soup_frame)
        bowl=native_object(4,transform=Matrix(translation=(-.64,.9,0.)),frame=bowl_frame)
        opening,_=motion._native_bowl_opening(bowl,bowl_frame)
        triangles=motion.soup_upper_triangles();dip=(soup.transformation@soup_frame).transform_point(motion.immersed_bowl_target(0.,triangles))
        targets=tuple(dict(t,right=motion.portion_grip_geometry(t['bowl_world'],(1.,0.,0.),tilt_radians=t['tilt_radians'])['right'])for t in motion.portion_key_targets(dip,opening))
        left=(-.25,1.05,0.);human=SimpleNamespace(base_transformation=Matrix(translation=(-.3,0.,.6)),base_pos=(-.3,0.,.6))
        work=SimpleNamespace(uid=1,human=human,joints=[0.,0.,0.,1.],base=human.base_transformation,offset=Matrix(),restore=lambda:None)
        def pose_apply():
            clock=motion.portion_clock(sim.now);i,a=motion._segment(clock['phase'])
            target=motion._lerp(targets[i]['bowl_world'],targets[i+1]['bowl_world'],a)
            tilt=targets[i]['tilt_radians']*(1-a)+targets[i+1]['tilt_radians']*a
            g=motion.portion_grip_geometry(target,(1.,0.,0.),tilt_radians=tilt)
            human.hands=(left,g['right']);human.right=Matrix(g['wrist_rotation'],g['right']);human.base_transformation=work.base
        work.apply=pose_apply;pose_apply();human.ee_transform=lambda i:human.right
        keep=Matrix(motion.LADLE_IN_WRIST_ROTATION,motion.PALM_GRIP_WRIST_LOCAL)@ladle_frame.inverted()
        gm=SimpleNamespace(ee_index=1,is_grasped=True,snap_idx=2,_kinematic_mode=True,_keep_T=Matrix())
        gm.update_object_to_grasp=lambda:setattr(ladle,'transformation',human.right@gm._keep_T)
        fixed=motion._matrix_snapshot(work.base)
        obj=motion.LadlePortionPose(SimpleNamespace(sim=sim),work,pot,ladle,bowl,soup,gm,
            ((0.,0.,0.,1.),)*len(motion.KEY_PHASES),targets,(0,),left,(1.,0.,0.),0.,keep,ladle_frame,soup_frame,bowl_frame,triangles,opening,{},fixed,motion._matrix_snapshot(Matrix()))
        helper=SimpleNamespace(_sim=lambda env:env.sim,_measure_hands=lambda h:h.hands)
        return obj,sim,helper

    def test_actual_opening_uses_render_bounds_not_body_COM(self):
        bowl=native_object(4,transform=Matrix(translation=(0.,.9,0.)),frame=Matrix(translation=(0.,.03,0.)))
        opening,receipt=motion._native_bowl_opening(bowl,Matrix(translation=(0.,.03,0.)))
        self.assertAlmostEqual(opening[1],1.008)
        self.assertFalse(receipt['native_body_COM_used_as_opening'])

    def test_two_actual_cycles_count_once_each_and_audit_is_read_only(self):
        obj,sim,helper=self.make_pose()
        with patch.object(motion,'_legacy',return_value=helper):
            obj.apply();first=obj.audit()
            self.assertFalse(first['portion_motion_valid']);self.assertTrue(first['dip_geometric'])
            self.assertEqual(first['scoop_count'],1)
            for n in range(1,121):sim.now=n/10.;obj.apply()
            actual=obj.audit();self.assertEqual((actual['scoop_count'],actual['pour_count']),(2,2))
            self.assertTrue(actual['complete']);events=deepcopy(obj.crossings.events)
            self.assertTrue(actual['human_at_station'])
            self.assertAlmostEqual(actual['human_to_pot_horizontal_m'],math.hypot(.3,.6))
            sim.now=12.1;obj.apply();self.assertTrue(obj.audit()['portion_motion_valid'])
            obj.apply();self.assertTrue(obj.audit()['portion_motion_valid'])
            obj.audit();obj.audit();self.assertEqual(obj.crossings.events,events)
            self.assertLess(actual['right_hand_grip_distance_m'],1e-9)
            self.assertFalse(actual['fluid_simulated']);self.assertFalse(actual['food_fill_modified_by_helper'])

    def test_actual_far_human_cannot_validate_station_or_portion(self):
        obj,sim,helper=self.make_pose()
        with patch.object(motion,'_legacy',return_value=helper):
            obj.apply();sim.now=.1;obj.apply();self.assertTrue(obj.audit()['human_at_station'])
            obj.pose.human.base_pos=(3.,0.,0.)
            evidence=obj.audit()
            self.assertFalse(evidence['human_at_station']);self.assertFalse(evidence['portion_motion_valid'])
            self.assertGreater(evidence['human_to_serving_bowl_horizontal_m'],1.5)

    def test_detached_ladle_or_skipped_native_time_cannot_validate(self):
        obj,sim,helper=self.make_pose()
        with patch.object(motion,'_legacy',return_value=helper):
            obj.apply();sim.now=.1;obj.apply();self.assertTrue(obj.audit()['portion_motion_valid'])
            obj.ladle.transformation=Matrix(translation=(9.,9.,9.))
            self.assertFalse(obj.audit()['geometry_and_grasp_valid'])
            self.assertFalse(obj.audit()['portion_motion_valid'])
            sim.now=1.
            with self.assertRaises(RuntimeError):obj.apply()

    def test_source_import_remains_native_free_python39(self):
        source=Path(importlib.import_module(motion.__name__).__file__).read_text(encoding='utf-8')
        tree=ast.parse(source,feature_version=(3,9))
        imports='\n'.join(ast.get_source_segment(source,n)for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom)))
        self.assertNotIn('import magnum',imports);self.assertNotIn('import habitat',imports)


if __name__=='__main__':unittest.main()
