"""Execute isolated runner closures without importing/starting Habitat."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch


SOURCE=Path(__file__).parents[1]/'src/household_state_bench/native_dinner_reference.py'


def runner_functions(names,context):
    tree=ast.parse(SOURCE.read_text(encoding='utf-8'))
    execute=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='_execute')
    names=set(names)
    if 'place'in names:
        from household_state_bench.dinner_dining_layout_v11 import dining_offset, ORIGINAL
        profile=getattr(context.get('args'),'dining_layout_profile',ORIGINAL)
        context['dining_offsets']={name:dining_offset(name,value,profile)
                                  for name,value in context['offsets'].items()}
    if names.intersection({'start_native','pickup','advance'}):
        names.add('verify_v10_cleanup_source')  # Actual dependency, not a no-op stand-in.
    nodes=[n for n in execute.body if isinstance(n,ast.FunctionDef)and n.name in names]
    if len(nodes)!=len(names):raise AssertionError('Runner transport closure missing')
    nonlocal_names=sorted({name for node in nodes for item in ast.walk(node)if isinstance(item,ast.Nonlocal)for name in item.names})
    if nonlocal_names:
        enclosing=ast.parse('def isolated_closures('+','.join(nonlocal_names)+'):\n pass').body[0]
        enclosing.body=nodes+[ast.Return(value=ast.Dict(keys=[ast.Constant(n.name)for n in nodes],values=[ast.Name(id=n.name,ctx=ast.Load())for n in nodes]))]
        exec(compile(ast.fix_missing_locations(ast.Module(body=[enclosing],type_ignores=[])),str(SOURCE),'exec'),context)
        context.update(context['isolated_closures'](**{name:context[name]for name in nonlocal_names}))
    else:exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SOURCE),'exec'),context)
    return context


class RigidTransform:
    def __init__(self,translation=(0.,0.,0.),yaw=0.,rotation=None):
        self.translation=tuple(translation)
        self.rotation=rotation or ((math.cos(yaw),0.,math.sin(yaw)),(0.,1.,0.),(-math.sin(yaw),0.,math.cos(yaw)))
    def transform_point(self,p):return tuple(sum(row[i]*p[i]for i in range(3))+t for row,t in zip(self.rotation,self.translation))
    def __getitem__(self,column):
        return tuple(self.rotation[row][column]for row in range(3))+(0.,)if column<3 else self.translation+(1.,)
    def __matmul__(self,other):
        rotation=tuple(tuple(sum(self.rotation[r][k]*other.rotation[k][c]for k in range(3))for c in range(3))for r in range(3))
        return RigidTransform(self.transform_point(other.translation),rotation=rotation)
    def inverted(self):
        rotation=tuple(zip(*self.rotation))
        return RigidTransform(tuple(-sum(row[i]*self.translation[i]for i in range(3))for row in rotation),rotation=rotation)


class Vector(list):
    def __sub__(self,other):return Vector(a-b for a,b in zip(self,other))
    def copy(self):return Vector(self)
    def tolist(self):return list(self)


class NaturalTransportIntegrationTests(unittest.TestCase):
    def test_v11_target_is_dining_only_with_no_preview_object_movement(self):
        obj=SimpleNamespace(translation=(9.,9.,9.),collision_shape_aabb=SimpleNamespace(min=(0.,-.03,0.)))
        context=runner_functions({'place'},dict(stations={'dining_table':[1.,.8,2.],'storage':[3.,.8,4.]},
            grounded=True,soups=False,natural_motion=False,args=SimpleNamespace(dining_layout_profile='inset_columns_v11'),
            offsets={'plate_1':(-.23,-.18)},source_offsets={'plate_1':(0.,-.46)},last_placed={},
            mn=SimpleNamespace(Vector3=lambda p:tuple(p))))
        dining=context['place'](obj,'dining_table','plate_1',apply=False)
        storage=context['place'](obj,'storage','plate_1',apply=False)
        self.assertAlmostEqual(dining[0],.79)
        self.assertAlmostEqual(storage[0],3.)
        self.assertAlmostEqual(storage[2],3.54)
        self.assertEqual(obj.translation,(9.,9.,9.));self.assertEqual(context['last_placed'],{})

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
        context['update_transport_hold'](1,{'event':{'transport_id':'hold-plate-1','object_id':'plate_1'},'native_keep_transform':'actual_keep'})
        self.assertEqual(gm._keep_T,'actual_keep');self.assertEqual(calls,['native_update'])
        self.assertFalse(hasattr(obj,'translation'))
        gm.snap_idx=99
        with self.assertRaises(RuntimeError):context['update_transport_hold'](1,{'event':{'transport_id':'hold-plate-1','object_id':'plate_1'},'native_keep_transform':'actual_keep'})

    def test_natural_pickup_begins_facing_reach_before_any_native_snap(self):
        class Position(list):pass
        gm=SimpleNamespace(is_grasped=False,snap_to_obj=lambda *a,**k:self.fail('Premature native snap'))
        obj=SimpleNamespace(object_id=5,translation=Position([1.,1.,2.]),rotation=SimpleNamespace(vector=(0,0,0),scalar=1))
        context=runner_functions({'natural_human_transport','pickup'},dict(
            cleanup_v10=False,
            args=SimpleNamespace(human_motion_profile='natural_v9'),objects={'plate_1':obj},actual={'plate_1':'dining_table'},
            sim=SimpleNamespace(agents_mgr={1:SimpleNamespace(grasp_mgr=gm)}),
            mn=SimpleNamespace(Quaternion=lambda *a:'original_rotation'),
            np=SimpleNamespace(asarray=lambda p,**k:Position(p))))
        job={'event':{'transport_id':'pickup-plate-1','object_id':'plate_1','actor':'human','destination':'sink'}}
        context['pickup'](1,job)
        self.assertEqual(job['phase'],'human_face_pick');self.assertEqual(job['human_pick_target'],[1.,1.,2.])
        self.assertFalse(gm.is_grasped)

    def test_legacy_transport_fixture_uses_actual_disabled_V10_guard_dependency(self):
        context=runner_functions({'pickup'},dict(cleanup_v10=False))
        guard=context['verify_v10_cleanup_source']
        self.assertEqual(guard.__code__.co_filename,str(SOURCE))
        self.assertIn('verify_cleanup_pickup',guard.__code__.co_names)
        # Even an actual cleanup tool returns on the real disabled branch before
        # touching absent workflow/world dependencies; legacy tests do not stub
        # away the new guard in production or enable its profile accidentally.
        self.assertIsNone(guard({'object_id':'cutting_board'}))
        self.assertFalse(context['cleanup_v10'])

    def test_natural_profile_does_not_enable_robot_or_legacy_path(self):
        context=runner_functions({'natural_human_transport'},dict(args=SimpleNamespace(human_motion_profile='natural_v9')))
        self.assertTrue(context['natural_human_transport'](1));self.assertFalse(context['natural_human_transport'](0))
        context['args']=SimpleNamespace()
        self.assertFalse(context['natural_human_transport'](1))

    def test_natural_destination_passes_actual_rotated_offcentre_keep_without_mutation(self):
        object_transform=RigidTransform((1.12,.98,2.20),yaw=.7)
        hand_transform=RigidTransform((1.,.9,2.),yaw=-.4)
        obj=SimpleNamespace(object_id=73,transformation=object_transform)
        gm=SimpleNamespace(is_grasped=True,snap_idx=73,_keep_T='different_native_cache')
        agent=SimpleNamespace(ee_transform=lambda hand:hand_transform if hand==0 else self.fail('Wrong hand'))
        preview=Mock(return_value=[3.,.85,-1.]);route=Mock(return_value=['actual_route'])
        context=runner_functions({'natural_human_transport','transport_destination_position','destination_route'},dict(
            args=SimpleNamespace(human_motion_profile='natural_v9'),objects={'plate_1':obj},
            sim=SimpleNamespace(agents_mgr={1:SimpleNamespace(articulated_agent=agent,grasp_mgr=gm)}),
            place=preview,route=route,stations={'dining_table':[99.,99.,99.]},ingredients=set(),natural_motion=True,
            soup_bowls=('soup_bowl_1','soup_bowl_2'),dining_positions={}))
        result=context['destination_route'](1,{'transport_id':'place-plate-1','actor':'human','object_id':'plate_1','destination':'dining_table'})
        preview.assert_called_once_with(obj,'dining_table','plate_1',apply=False)
        self.assertEqual(result,['actual_route']);args,kwargs=route.call_args
        self.assertEqual(args,(1,[3.,.85,-1.]));self.assertIs(kwargs['place_object'],obj)
        self.assertEqual(set(kwargs),{'place_keep','place_object'})
        keep=kwargs['place_keep'];expected=hand_transform.inverted()@object_transform
        for point in ((0.,0.,0.),(1.,.2,-.3)):
            self.assertLess(math.dist(keep.transform_point(point),expected.transform_point(point)),1e-12)
        self.assertGreater(math.dist(keep.translation,(0.,0.,0.)),.1)
        self.assertIs(obj.transformation,object_transform)
        self.assertEqual((gm.is_grasped,gm.snap_idx,gm._keep_T),(True,73,'different_native_cache'))

    def test_robot_and_legacy_human_destination_keep_original_station_route(self):
        for uid,profile in ((0,'natural_v9'),(1,'legacy')):
            with self.subTest(uid=uid,profile=profile):
                route=Mock(return_value=['legacy_route']);preview=Mock(side_effect=AssertionError('Unexpected human place preview'))
                context=runner_functions({'natural_human_transport','destination_route'},dict(
                    args=SimpleNamespace(human_motion_profile=profile),route=route,place=preview,
                    stations={'sink':[1.,.8,2.]},natural_motion=profile=='natural_v9',
                    soup_bowls=('soup_bowl_1','soup_bowl_2'),dining_positions={}))
                self.assertEqual(context['destination_route'](uid,{'transport_id':'legacy-board','actor':'robot'if uid==0 else'human',
                    'object_id':'board','destination':'sink'}),['legacy_route'])
                route.assert_called_once_with(uid,[1.,.8,2.]);preview.assert_not_called()

    def heading_context(self,anchor_error=0.,getter_bias=0.):
        class Agent:
            def __init__(self):self.point=Vector((0.,0.,0.));self.yaw=-.1
            @property
            def base_pos(self):return self.point
            @base_pos.setter
            def base_pos(self,p):self.point=Vector((p[0]+anchor_error,p[1],p[2]))
            @property
            def base_rot(self):return self.yaw+getter_bias
            @base_rot.setter
            def base_rot(self,yaw):self.yaw=yaw;self.point=Vector((self.point[0]+.01,self.point[1],self.point[2]-.02))
            def update(self):pass
        agent=Agent();logs=[];step=Mock();stop=Mock();hold=Mock()
        context=runner_functions({'face_transport_target'},dict(
            __package__='household_state_bench',__name__='household_state_bench.native_transport_closure_test',
            sim=SimpleNamespace(agents_mgr={1:SimpleNamespace(articulated_agent=agent)},get_world_time=lambda:5.),
            np=SimpleNamespace(asarray=lambda p,**kw:Vector(p),linalg=SimpleNamespace(norm=lambda p:math.sqrt(sum(v*v for v in p)))),
            mn=SimpleNamespace(Vector3=lambda p:Vector(p)),math=math,dt=.1,grounded=True,
            locomotion=SimpleNamespace(step=step,stop=stop),update_transport_hold=hold,
            log=lambda name,**kw:logs.append((name,kw))))
        return context,agent,logs,step,stop,hold

    def test_native_yaw_ground_shift_is_anchored_before_locomotion_gate(self):
        context,agent,logs,step,stop,hold=self.heading_context()
        self.assertTrue(context['face_transport_target'](1,{'held':False},(1.,0.,0.)))
        self.assertEqual(tuple(agent.base_pos),(0.,0.,0.));self.assertEqual(len(logs),1)
        self.assertGreater(logs[0][1]['raw_yaw_ground_displacement_m'],.02)
        self.assertEqual(logs[0][1]['final_ground_error_m'],0.)
        self.assertEqual(step.call_args.args[:3],(1,Vector((0.,0.,0.)),Vector((0.,0.,0.))))
        stop.assert_called_once_with(1,carrying=False);hold.assert_not_called()

    def test_three_mm_ground_residual_still_fails_existing_two_mm_gate(self):
        context,agent,logs,step,stop,hold=self.heading_context(anchor_error=.003)
        with self.assertRaisesRegex(RuntimeError,'Walking pose changed the authoritative path root'):
            context['face_transport_target'](1,{'held':False},(1.,0.,0.))
        step.assert_not_called();stop.assert_not_called();hold.assert_not_called()

    def test_measured_sdk_heading_bias_finishes_at_physical_tolerance_and_is_recorded(self):
        bias=-.000837445
        context,agent,logs,step,stop,hold=self.heading_context(getter_bias=bias)
        job={'held':False}
        self.assertFalse(context['face_transport_target'](1,job,(1.,0.,0.),angular_tolerance=1e-6))
        self.assertAlmostEqual(job['last_face_control']['actual_error_radians'],-bias)
        self.assertEqual(tuple(agent.base_pos),(0.,0.,0.))
        self.assertTrue(context['face_transport_target'](1,job,(1.,0.,0.),angular_tolerance=.001))
        control=job['last_face_control']
        self.assertEqual(control['tolerance_radians'],.001)
        self.assertAlmostEqual(control['actual_yaw'],bias)
        self.assertAlmostEqual(control['actual_error_radians'],-bias)
        self.assertGreater(abs(control['actual_error_radians']),1e-6)
        self.assertLess(abs(control['actual_error_radians']),.001)
        self.assertEqual(tuple(agent.base_pos),(0.,0.,0.));hold.assert_not_called()

    def recovery_context(self,profile='natural_v9'):
        order=[];clock=SimpleNamespace(now=3.)
        obj=SimpleNamespace(object_id=83,translation=(1.,1.,2.),transformation=RigidTransform((1.1,1.,2.)),
            rotation=SimpleNamespace(vector=(0.,0.,0.),scalar=1.))
        agent=SimpleNamespace(ee_transform=lambda hand:RigidTransform((1.,.9,2.)))
        gm=SimpleNamespace(is_grasped=True,snap_idx=83,_kinematic_mode=True,_keep_T='original',
            snap_to_obj=Mock(side_effect=AssertionError('Recovery must not resnap')),
            desnap=Mock(side_effect=AssertionError('Recovery must not release')),
            update_object_to_grasp=lambda:order.append('native_hold_update'))
        motion=SimpleNamespace(completed=False)
        motion.apply=lambda now:order.append(('recovery_apply',now))
        motion.audit=lambda:dict(completed=motion.completed,native_object_id=83)
        factory=Mock(return_value=motion);route=Mock(side_effect=lambda uid,event:order.append('route')or['walk_after_recovery'])
        old_pose=SimpleNamespace(restore=Mock());env=object()
        context=runner_functions({'natural_human_transport','update_transport_hold','begin_upright_carry',
            'carry_after_native_pickup','start_native','advance'},dict(
            cleanup_v10=False,
            __package__='household_state_bench',__name__='household_state_bench.native_recovery_closure_test',
            args=SimpleNamespace(human_motion_profile=profile),env=env,objects={'plate_1':obj},jobs={},pose=old_pose,
            sim=SimpleNamespace(agents_mgr={1:SimpleNamespace(articulated_agent=agent,grasp_mgr=gm),
                0:SimpleNamespace(articulated_agent=agent,grasp_mgr=gm)},get_world_time=lambda:clock.now),
            mn=SimpleNamespace(Quaternion=lambda *args:'rotation_copy'),grounded=True,
            locomotion=SimpleNamespace(stop=Mock()),destination_route=route,route=Mock(return_value=['robot_legacy_approach']),
            log=lambda name,**kw:order.append(name),containers={}))
        module=SimpleNamespace(set_upright_carry_recovery=factory)
        return context,obj,gm,motion,factory,module,clock,route,order,old_pose

    def test_already_held_human_routes_only_after_upright_recovery_and_keeps_same_grasp(self):
        context,obj,gm,motion,factory,module,clock,route,order,old_pose=self.recovery_context()
        original_transform=obj.transformation;event={'transport_id':'already-held-plate-1','actor':'human','object_id':'plate_1','destination':'dining_table'}
        with patch.dict('sys.modules',{'household_state_bench.dinner_carry_recovery_v9':module}):
            context['start_native'](event);job=context['jobs'][1]
            self.assertEqual(job['phase'],'human_stand_motion');route.assert_not_called();old_pose.restore.assert_not_called()
            factory.assert_called_once_with(context['env'],obj,3.,gm,human_uid=1,hand=0)
            measured_keep=job['native_keep_transform'];clock.now=3.1
            self.assertFalse(context['advance'](1,job));route.assert_not_called()
            self.assertIs(gm._keep_T,measured_keep);self.assertIn('human_carry_recovery',job)
            motion.completed=True;clock.now=3.2
            self.assertFalse(context['advance'](1,job))
        self.assertEqual(job['phase'],'carry');self.assertEqual(job['points'],['walk_after_recovery'])
        self.assertNotIn('human_carry_recovery',job);route.assert_called_once_with(1,event)
        self.assertLess(order.index('human_native_carry_recovery_finished'),order.index('route'))
        self.assertEqual((gm.is_grasped,gm.snap_idx),(True,83));self.assertIs(gm._keep_T,measured_keep)
        self.assertIs(obj.transformation,original_transform);gm.snap_to_obj.assert_not_called();gm.desnap.assert_not_called()

    def test_completed_pickup_enters_recovery_and_lost_native_owner_blocks_progress(self):
        context,obj,gm,motion,factory,module,clock,route,order,old_pose=self.recovery_context()
        pickup=SimpleNamespace(apply=Mock(),audit=lambda:dict(ready_to_grasp=False,completed=True))
        job=dict(event={'transport_id':'picked-plate-1','actor':'human','object_id':'plate_1','destination':'dining_table'},phase='human_pick_motion',
            held=True,human_transport_motion=pickup,native_keep_transform='existing_pickup_keep')
        with patch.dict('sys.modules',{'household_state_bench.dinner_carry_recovery_v9':module}):
            self.assertFalse(context['advance'](1,job))
        self.assertEqual(job['phase'],'human_stand_motion');self.assertNotIn('human_transport_motion',job)
        self.assertIs(gm._keep_T,job['native_keep_transform']);route.assert_not_called()
        before=list(order);gm.snap_idx=99
        with self.assertRaisesRegex(RuntimeError,'Native same-ID ownership was lost'):
            context['advance'](1,job)
        self.assertEqual(order,before);route.assert_not_called();gm.snap_to_obj.assert_not_called();gm.desnap.assert_not_called()

    def test_legacy_human_and_robot_start_without_upright_recovery(self):
        for profile,actor in (('legacy','human'),('natural_v9','robot')):
            with self.subTest(profile=profile,actor=actor):
                context,obj,gm,motion,factory,module,clock,route,order,old_pose=self.recovery_context(profile)
                if actor=='robot':gm.is_grasped=False;gm.snap_idx=None
                event={'transport_id':'start-'+actor+'-plate-1','actor':actor,'object_id':'plate_1','destination':'dining_table'}
                with patch.dict('sys.modules',{'household_state_bench.dinner_carry_recovery_v9':module}):
                    context['start_native'](event)
                factory.assert_not_called()
                if actor=='human':
                    route.assert_called_once_with(1,event);self.assertEqual(context['jobs'][1]['phase'],'carry')
                    old_pose.restore.assert_called_once_with()
                else:
                    context['route'].assert_called_once_with(0,obj.translation)
                    self.assertEqual(context['jobs'][0]['phase'],'approach');route.assert_not_called()

    def test_placement_heading_timeout_records_actual_control_before_any_new_fk_or_route(self):
        context,obj,gm,motion,factory,module,clock,route,order,old_pose=self.recovery_context()
        agent=context['sim'].agents_mgr[1].articulated_agent
        agent.base_pos=(-11.8129158,.1775886,-1.33);agent.base_rot=-3.1
        write=Mock();place_fk=Mock(side_effect=AssertionError('Unfinished facing must not start placement IK'))
        context.update(write=write,tick=2150)
        def not_faced(uid,job,target,angular_tolerance):
            job['last_face_control']=dict(native_time_seconds=clock.now,desired_yaw=-3.0857933,
                actual_yaw=agent.base_rot,actual_error_radians=.0142067,tolerance_radians=angular_tolerance)
            return False
        face=Mock(side_effect=not_faced);context['face_transport_target']=face
        job=dict(event={'transport_id':'face-plate-1','actor':'human','object_id':'plate_1','destination':'dining_table'},phase='human_face_place',held=True,
            human_place_position=(1.,.9,2.),human_place_facing_target=(1.,.9,3.),human_place_angular_tolerance=.001)
        transform=obj.transformation
        with patch.dict('sys.modules',{'household_state_bench.dinner_human_transport_motion_v9':SimpleNamespace(set_human_place_motion=place_fk)}):
            self.assertFalse(context['advance'](1,job));write.assert_not_called()
            clock.now=8.;self.assertFalse(context['advance'](1,job));write.assert_not_called()
            clock.now=8.001
            with self.assertRaisesRegex(RuntimeError,'placement facing did not finish within five seconds'):
                context['advance'](1,job)
        name,receipt=write.call_args.args
        self.assertEqual(name,'human_place_facing_failure_v9.json')
        self.assertAlmostEqual(receipt['elapsed_seconds'],5.001)
        self.assertEqual(receipt['tick'],2150);self.assertEqual(receipt['actual_base_position'],list(agent.base_pos))
        self.assertEqual(receipt['last_control'],job['last_face_control'])
        self.assertEqual(receipt['last_control']['native_time_seconds'],8.001)
        self.assertEqual(receipt['last_control']['tolerance_radians'],.001)
        self.assertEqual(face.call_count,3);self.assertIs(obj.transformation,transform)
        self.assertEqual((gm.is_grasped,gm.snap_idx),(True,83))
        place_fk.assert_not_called();factory.assert_not_called();route.assert_not_called();context['route'].assert_not_called()
        gm.snap_to_obj.assert_not_called();gm.desnap.assert_not_called()


class QualifiedWashTransportIntegrationTests(unittest.TestCase):
    def fixture(self,*,owned=True,has_path=True,snap_error=0.):
        spec=SimpleNamespace(stance_world=(-11.8129158,.1775886,-1.33),target_world=(-11.4,.93,-.35),yaw_radians=-3.0857933)
        obj=SimpleNamespace(object_id=91,translation=Vector((-11.2,1.1,-.8)),transformation=RigidTransform((-11.2,1.1,-.8)))
        agent=SimpleNamespace(base_pos=Vector((-10.,.1775886,-2.)))
        gm=SimpleNamespace(is_grasped=True,snap_idx=91 if owned else 92,_keep_T='same_actual_keep')
        logs=[];route=Mock(side_effect=AssertionError('Qualified wash must not use a heuristic route'))
        def find_path(path):
            if has_path:
                middle=Vector((a+b)/2 for a,b in zip(path.requested_start,path.requested_end))
                path.points=[Vector(path.requested_start),middle,Vector(path.requested_end)]
            return has_path
        snap=Mock(side_effect=lambda p:Vector((p[0]+snap_error,p[1],p[2])))
        finder=SimpleNamespace(snap_point=snap,find_path=Mock(side_effect=find_path))
        context=runner_functions({'natural_human_transport','wash_handoff_target','transport_destination_position','destination_route'},dict(
            args=SimpleNamespace(human_motion_profile='natural_v9'),objects={'potato':obj},ingredients={'potato'},
            natural_motion=True,soup_bowls=('soup_bowl_1','soup_bowl_2'),dining_positions={},
            wash_approach=SimpleNamespace(materials={'potato':spec}),
            sim=SimpleNamespace(agents_mgr={1:SimpleNamespace(articulated_agent=agent,grasp_mgr=gm)},pathfinder=finder,get_world_time=lambda:22.),
            np=SimpleNamespace(asarray=lambda p,**kw:Vector(p),isfinite=lambda p:SimpleNamespace(all=lambda:all(math.isfinite(v)for v in p)),
                linalg=SimpleNamespace(norm=lambda p:math.sqrt(sum(v*v for v in p)))),
            mn=SimpleNamespace(Vector3=lambda p:Vector(p)),habitat_sim=SimpleNamespace(ShortestPath=lambda:SimpleNamespace()),
            route=route,place=Mock(side_effect=AssertionError('Wash handoff must not use the surface placement target')),
            log=lambda name,**kw:logs.append((name,kw))))
        return context,obj,agent,gm,spec,finder,logs,route

    def test_qualified_sink_route_returns_exact_walk_path_without_actor_or_object_teleport(self):
        context,obj,agent,gm,spec,finder,logs,route=self.fixture()
        original_root=tuple(agent.base_pos);original_transform=obj.transformation
        points=context['destination_route'](1,dict(transport_id='wash-potato',actor='human',object_id='potato',destination='sink'))
        self.assertEqual(tuple(points[-1]),spec.stance_world);self.assertEqual(len(points),2)
        path=finder.find_path.call_args.args[0]
        self.assertEqual(tuple(path.requested_start),original_root);self.assertEqual(tuple(path.requested_end),spec.stance_world)
        self.assertEqual(tuple(agent.base_pos),original_root);self.assertIs(obj.transformation,original_transform)
        self.assertEqual((gm.is_grasped,gm.snap_idx,gm._keep_T),(True,91,'same_actual_keep'))
        self.assertEqual(logs[0][0],'native_qualified_wash_route')
        self.assertTrue(logs[0][1]['actual_walk_required']);self.assertFalse(logs[0][1]['object_or_actor_teleported'])
        route.assert_not_called();context['place'].assert_not_called()

    def test_wrong_owner_unreachable_or_off_navmesh_stance_cannot_start_wash_route(self):
        for kwargs,error in (({'owned':False},'same-ID native grasp'),({'has_path':False},'No native path'),
                             ({'snap_error':.003},'no longer matches the current navmesh')):
            with self.subTest(kwargs=kwargs):
                context,obj,agent,gm,spec,finder,logs,route=self.fixture(**kwargs)
                before=tuple(agent.base_pos);transform=obj.transformation
                with self.assertRaisesRegex(RuntimeError,error):
                    context['destination_route'](1,dict(transport_id='wash-potato',actor='human',object_id='potato',destination='sink'))
                self.assertEqual(tuple(agent.base_pos),before);self.assertIs(obj.transformation,transform)
                self.assertEqual(logs,[]);route.assert_not_called()

    def test_wash_centre_override_is_only_human_sink_food_and_surface_return_stays_distinct(self):
        box=SimpleNamespace(min=(-.04,-.03,-.05),max=(.04,.03,.05))
        obj=SimpleNamespace(translation=Vector((9.,9.,9.)),collision_shape_aabb=box,
            rotation=SimpleNamespace(to_matrix=lambda:RigidTransform()))
        tool=SimpleNamespace();target=(-1.,.88,2.)
        context=runner_functions({'natural_human_transport','wash_handoff_target','transport_destination_position','place'},dict(
            args=SimpleNamespace(human_motion_profile='natural_v9'),objects={'potato':obj,'cutting_board':tool},ingredients={'potato'},
            wash_approach=SimpleNamespace(materials={'potato':SimpleNamespace(target_world=target)}),
            np=SimpleNamespace(asarray=lambda p,**kw:Vector(p)),
            stations={'sink':Vector((-1.,.9,2.)),'input_counter':Vector((0.,.8,0.))},
            grounded=False,soups=False,natural_motion=True,offsets={'potato':(.1,.2)},last_placed={},dining_positions={},
            mn=SimpleNamespace(Vector3=lambda p:Vector(p))))
        event=dict(transport_id='wash-centre-potato',actor='human',object_id='potato',destination='sink')
        self.assertEqual(tuple(context['transport_destination_position'](1,event)),target)
        surface=context['place'](obj,'sink','potato',apply=False)
        self.assertNotEqual(tuple(surface),target);self.assertAlmostEqual(surface[1],.936)
        preview=Mock(return_value=Vector((4.,5.,6.)));context['place']=preview
        for uid,changed in ((0,event),(1,dict(event,destination='input_counter')),(1,dict(event,object_id='cutting_board'))):
            self.assertEqual(context['transport_destination_position'](uid,changed),[4.,5.,6.])
            preview.assert_called_with(context['objects'][changed['object_id']],changed['destination'],changed['object_id'],apply=False)
        context['args']=SimpleNamespace(human_motion_profile='legacy')
        self.assertEqual(context['transport_destination_position'](1,event),[4.,5.,6.])
        self.assertEqual(obj.translation,[9.,9.,9.]);self.assertEqual(context['last_placed'],{})

    def test_natural_surface_height_uses_rotated_elongated_bounds_without_changing_legacy(self):
        rotation=RigidTransform(rotation=((0.,-1.,0.),(1.,0.,0.),(0.,0.,1.)))
        obj=SimpleNamespace(translation=Vector((9.,9.,9.)),rotation=SimpleNamespace(to_matrix=lambda:rotation),
            collision_shape_aabb=SimpleNamespace(min=(-.12,-.02,-.03),max=(.12,.02,.03)))
        context=runner_functions({'place'},dict(stations={'dining_table':Vector((1.,.8,2.))},
            grounded=False,soups=False,natural_motion=True,offsets={'carrot':(0.,0.)},last_placed={},
            mn=SimpleNamespace(Vector3=lambda p:Vector(p))))
        natural=context['place'](obj,'dining_table','carrot',apply=False)
        self.assertAlmostEqual(natural[1],.926)
        context['natural_motion']=False
        legacy=context['place'](obj,'dining_table','carrot',apply=False)
        self.assertAlmostEqual(legacy[1],.826)
        self.assertEqual(obj.translation,[9.,9.,9.]);self.assertEqual(context['last_placed'],{})


class NaturalWashEvidenceGuardTests(unittest.TestCase):
    def fixture(self,natural=True):
        clock=SimpleNamespace(now=10.)
        obj=SimpleNamespace(object_id=42,translation=Vector((1.,.8,2.)),transformation=RigidTransform((1.,.8,2.)),
            aabb=SimpleNamespace(size=lambda:(.09,.12,.11)))
        gm=SimpleNamespace(is_grasped=True,snap_idx=42)
        audit=dict(hand_target_distances_m=[.01,.02],natural_arm_pose_valid=True,work_motion_valid=False,
            native_reason={'wrist_above_rim':False,'actual_wrist_world':[1.,.7,2.]})
        pose=SimpleNamespace(work_active=True,native_wash_start_time=9.,audit=lambda:audit)
        workflow=SimpleNamespace(washing_object='potato',chopping_object=None,cooking=False,observe_work=Mock())
        write=Mock();timers={}
        context=runner_functions({'update_work_evidence'},dict(
            workflow=workflow,objects={'potato':obj},pose=pose,natural_motion=natural,interleaved=False,
            sim=SimpleNamespace(agents_mgr={1:SimpleNamespace(grasp_mgr=gm,
                articulated_agent=SimpleNamespace(base_pos=(.1,.18,.2),base_rot=.3))},get_world_time=lambda:clock.now),
            np=SimpleNamespace(asarray=lambda p,**kw:Vector(p),linalg=SimpleNamespace(norm=lambda p:math.sqrt(sum(v*v for v in p)))),
            last_placed={'potato':Vector((1.,.8,2.))},actual={'potato':'sink'},invalid_wash_since=timers,
            tick=2500,write=write))
        return context,clock,obj,gm,audit,pose,workflow,write,timers

    def test_active_invalid_wash_is_bounded_by_actual_three_seconds_and_preserves_full_audit(self):
        context,clock,obj,gm,audit,pose,workflow,write,timers=self.fixture()
        context['update_work_evidence']()
        self.assertEqual(timers,{'potato':10.});write.assert_not_called()
        clock.now=13.;context['update_work_evidence']();write.assert_not_called()
        clock.now=13.001
        with self.assertRaisesRegex(RuntimeError,'Persistent invalid native washing geometry: potato'):
            context['update_work_evidence']()
        write.assert_called_once();name,receipt=write.call_args.args
        self.assertEqual(name,'wash_work_failure_v9.json')
        self.assertEqual(receipt['scope'],'NATIVE_WASH_GEOMETRY_EXECUTION_ERROR_NOT_MODEL_TASK_FAILURE')
        self.assertEqual((receipt['object_id'],receipt['native_object_id'],receipt['tick']),('potato',42,2500))
        self.assertAlmostEqual(receipt['consecutive_invalid_seconds'],3.001)
        self.assertEqual(receipt['audit'],audit);self.assertEqual(receipt['actual_food_position'],[1.,.8,2.])
        self.assertEqual(receipt['actual_food_transform_columns'][3],[1.,.8,2.,1.])
        self.assertEqual(receipt['actual_world_aabb_size'],[.09,.12,.11])
        self.assertEqual(receipt['work_anchor'],[1.,.8,2.]);self.assertEqual(receipt['actual_food_anchor_distance_m'],0.)
        self.assertTrue(receipt['ownership_proof']['human_holds']);self.assertFalse(receipt['ownership_proof']['pose_valid'])
        self.assertEqual(workflow.observe_work.call_count,2)
        self.assertEqual((gm.is_grasped,gm.snap_idx),(True,42));self.assertEqual(obj.translation,[1.,.8,2.])

    def test_valid_observation_resets_consecutive_invalid_native_timer(self):
        context,clock,obj,gm,audit,pose,workflow,write,timers=self.fixture()
        context['update_work_evidence']()
        clock.now=12.5;audit['work_motion_valid']=True;context['update_work_evidence']()
        self.assertEqual(timers,{});self.assertTrue(workflow.observe_work.call_args.args[0]['pose_valid'])
        clock.now=15.;audit['work_motion_valid']=False;context['update_work_evidence']()
        self.assertEqual(timers,{'potato':15.});write.assert_not_called()
        clock.now=18.001
        with self.assertRaisesRegex(RuntimeError,'Persistent invalid native washing geometry'):
            context['update_work_evidence']()
        self.assertAlmostEqual(write.call_args.args[1]['consecutive_invalid_seconds'],3.001)

    def test_entry_transition_is_not_timed_and_first_zero_dt_work_sample_is_not_credited(self):
        context,clock,obj,gm,audit,pose,workflow,write,timers=self.fixture()
        pose.work_active=False
        for value in (10.,100.):
            clock.now=value;context['update_work_evidence']()
        self.assertEqual(timers,{});write.assert_not_called()
        pose.work_active=True;pose.native_wash_start_time=100.;audit['work_motion_valid']=True
        context['update_work_evidence']()
        self.assertFalse(workflow.observe_work.call_args.args[0]['pose_valid'])
        self.assertEqual(timers,{'potato':100.});write.assert_not_called()
        clock.now=100.1;context['update_work_evidence']()
        self.assertTrue(workflow.observe_work.call_args.args[0]['pose_valid'])
        self.assertEqual(timers,{});write.assert_not_called()

    def test_legacy_invalid_wash_retains_existing_behavior_without_natural_timeout(self):
        context,clock,obj,gm,audit,pose,workflow,write,timers=self.fixture(natural=False)
        audit['hand_target_distances_m']=[.09,.02]
        for value in (10.,100.):
            clock.now=value;context['update_work_evidence']()
            self.assertFalse(workflow.observe_work.call_args.args[0]['pose_valid'])
        self.assertEqual(timers,{});write.assert_not_called()


if __name__=='__main__':unittest.main()
