"""Execute isolated runner closures without importing/starting Habitat."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


SOURCE=Path(__file__).parents[1]/'src/household_state_bench/native_dinner_reference.py'


def runner_functions(names,context):
    tree=ast.parse(SOURCE.read_text(encoding='utf-8'))
    execute=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='_execute')
    nodes=[n for n in execute.body if isinstance(n,ast.FunctionDef)and n.name in names]
    if len(nodes)!=len(names):raise AssertionError('Runner transport closure missing')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SOURCE),'exec'),context)
    return context


class NaturalTransportIntegrationTests(unittest.TestCase):
    def test_destination_preview_does_not_move_object_or_commit_last_placed(self):
        obj=SimpleNamespace(translation=(9.,9.,9.),collision_shape_aabb=SimpleNamespace(min=(0.,-.03,0.)))
        context=runner_functions({'place'},dict(stations={'dining_table':[1.,.8,2.]},grounded=True,soups=False,natural_motion=False,
            offsets={'plate_1':(.2,-.1)},last_placed={},mn=SimpleNamespace(Vector3=lambda p:tuple(p))))
        target=context['place'](obj,'dining_table','plate_1',apply=False)
        self.assertEqual(obj.translation,(9.,9.,9.));self.assertEqual(context['last_placed'],{})
        for actual,expected in zip(target,(1.2,.836,1.9)):self.assertAlmostEqual(actual,expected)
        context['place'](obj,'dining_table','plate_1')
        self.assertEqual(obj.translation,tuple(target));self.assertEqual(context['last_placed']['plate_1'],target)

    def test_natural_hold_uses_actual_native_gm_keep_without_object_pose_setter(self):
        calls=[];obj=SimpleNamespace(object_id=5)
        gm=SimpleNamespace(is_grasped=True,snap_idx=5,_kinematic_mode=True,_keep_T=None,
            update_object_to_grasp=lambda:calls.append('native_update'))
        context=runner_functions({'natural_human_transport','update_transport_hold'},dict(
            args=SimpleNamespace(human_motion_profile='natural_v9'),objects={'plate_1':obj},
            sim=SimpleNamespace(agents_mgr={1:SimpleNamespace(articulated_agent=object(),grasp_mgr=gm)})))
        context['update_transport_hold'](1,{'event':{'object_id':'plate_1'},'native_keep_transform':'actual_keep'})
        self.assertEqual(gm._keep_T,'actual_keep');self.assertEqual(calls,['native_update'])
        self.assertFalse(hasattr(obj,'translation'))
        gm.snap_idx=99
        with self.assertRaises(RuntimeError):context['update_transport_hold'](1,{'event':{'object_id':'plate_1'},'native_keep_transform':'actual_keep'})

    def test_natural_pickup_begins_facing_reach_before_any_native_snap(self):
        class Position(list):pass
        gm=SimpleNamespace(is_grasped=False,snap_to_obj=lambda *a,**k:self.fail('Premature native snap'))
        obj=SimpleNamespace(object_id=5,translation=Position([1.,1.,2.]),rotation=SimpleNamespace(vector=(0,0,0),scalar=1))
        context=runner_functions({'natural_human_transport','pickup'},dict(
            args=SimpleNamespace(human_motion_profile='natural_v9'),objects={'plate_1':obj},actual={'plate_1':'dining_table'},
            sim=SimpleNamespace(agents_mgr={1:SimpleNamespace(grasp_mgr=gm)}),
            mn=SimpleNamespace(Quaternion=lambda *a:'original_rotation'),
            np=SimpleNamespace(asarray=lambda p,**k:Position(p))))
        job={'event':{'object_id':'plate_1','actor':'human','destination':'sink'}}
        context['pickup'](1,job)
        self.assertEqual(job['phase'],'human_face_pick');self.assertEqual(job['human_pick_target'],[1.,1.,2.])
        self.assertFalse(gm.is_grasped)

    def test_natural_profile_does_not_enable_robot_or_legacy_path(self):
        context=runner_functions({'natural_human_transport'},dict(args=SimpleNamespace(human_motion_profile='natural_v9')))
        self.assertTrue(context['natural_human_transport'](1));self.assertFalse(context['natural_human_transport'](0))
        context['args']=SimpleNamespace()
        self.assertFalse(context['natural_human_transport'](1))


if __name__=='__main__':unittest.main()
