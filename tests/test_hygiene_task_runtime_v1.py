"""New operational/profile/public-input boundaries. No native imports or calls."""
import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
from contextlib import contextmanager
import shutil
import uuid
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from household_state_bench.hygiene_task_world import HygieneTaskWorld,hypothesis_anchor,numeric_json,approach_offsets,needs_failure_frame,measured_native_interval,measured_frame_timeline,camera_ray_clear
from household_state_bench.hygiene_task_driver import GRAMMAR,model_sample,HygieneTaskDriver,projected_approach_record,MOTOR_PROFILE
from household_state_bench.hygiene_task_plan import SOURCES
from household_state_bench.hygiene_workflow import HygieneWorkflow,ITEMS
from household_state_bench.public_scene_qwen import public_request
from household_state_bench.hygiene_human_reach_v4 import seed_hand_target
from household_state_bench.hygiene_human_reach_v5 import transition_proxy_envelope,require_transition_proxy


@contextmanager
def fixture_folder():
    # Windows sandbox rejects tempfile's Unix-0700 directory permissions.
    parent=ROOT/'build_cpu_tests';parent.mkdir(exist_ok=True)
    folder=parent/('task_'+uuid.uuid4().hex);folder.mkdir()
    try:yield folder
    finally:
        if folder.resolve().is_relative_to(parent.resolve()):shutil.rmtree(folder)


class TaskBoundaries(unittest.TestCase):
    def test_v5_transition_envelope_rejects_excess_nonfinite_and_penetration(self):
        def feet(left,right):
            return [dict(link=s+'_foot',min_world=[0.,y,0.],max_world=[.1,y+.02,.1]) for s,y in (('left',left),('right',right))]
        env=transition_proxy_envelope(feet(.25230834,.22540748),feet(.18089849,.19438404),.17758855)
        self.assertFalse(env['original_start_static_standing_gate']);self.assertTrue(env['original_end_static_standing_gate'])
        require_transition_proxy(feet(.23670399,.20959279),env)
        with self.assertRaises(RuntimeError):require_transition_proxy(feet(.26,.21),env)
        with self.assertRaises(RuntimeError):require_transition_proxy(feet(.17,.21),env)
        with self.assertRaises(ValueError):require_transition_proxy(feet(float('nan'),.21),env)
        with self.assertRaises(RuntimeError):transition_proxy_envelope(feet(.17,.2),feet(.19,.2),.17758855)

    def test_v4_current_camera_ray_rejects_wall_but_not_target_actor(self):
        self.assertTrue(camera_ray_clear(2.,[dict(object_id=42,ray_distance=.3)],{42}))
        self.assertFalse(camera_ray_clear(2.,[dict(object_id=99,ray_distance=.3)],{42}))
        self.assertTrue(camera_ray_clear(2.,[dict(object_id=99,ray_distance=2.2)],{42}))
        self.assertFalse(camera_ray_clear(0.,[],{42}))

    def test_v4_one_native_seed_preserves_same_transfer_target_and_api(self):
        import numpy as np
        actual=np.asarray([[0.,0.,0.],[.1,0.,0.],[0.,.1,0.]])
        R=np.asarray([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        goal=(R@actual.T).T+np.asarray([1.,2.,3.]);hand=np.asarray([.2,.3,.4])
        self.assertTrue(np.allclose(seed_hand_target(hand,actual,goal),R@hand+[1.,2.,3.]))
        self.assertTrue(np.allclose(seed_hand_target([0,1,0],[[0,0,0]],[[0,.4,0]]),[0,1.4,0]))
        self.assertTrue(np.allclose(seed_hand_target(hand,actual[:2],goal[:2],True),goal[0]))
        bad=goal.copy();bad[1,0]+=.5
        with self.assertRaises(ValueError):seed_hand_target(hand,actual,bad)
        tree=ast.parse((ROOT/'src/household_state_bench/hygiene_human_reach_v4.py').read_text(encoding='utf-8'),feature_version=(3,9))
        method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='human_fit')
        calls=[n for n in ast.walk(method) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='calculate_reach_pose']
        self.assertEqual(len(calls),1);self.assertEqual(next(k.value.value for k in calls[0].keywords if k.arg=='index_hand'),0)
        fk=next(n for n in ast.walk(method) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='_solve_fk')
        self.assertEqual(fk.args[3].id,'target')

    def test_v3_wait_request_cannot_masquerade_as_actual_elapsed(self):
        driver=HygieneTaskDriver.__new__(HygieneTaskDriver)
        driver.w=SimpleNamespace(tick=1,sim=SimpleNamespace(get_world_time=lambda:.096),events=[])
        driver.event('observed_wait',actor_uid=0,duration_seconds=.1)
        row=driver.w.events[-1]
        self.assertEqual(row['native_time_seconds'],.096)
        self.assertEqual(row['requested_duration_seconds'],.1)
        self.assertNotIn('duration_seconds',row)
        self.assertFalse(row['duration_is_actual_elapsed'])
        with self.assertRaises(ValueError):driver.event('observed_wait',duration_seconds=.1,requested_duration_seconds=.096)

    def test_v3_quantized_actual_time_drives_timeline_and_nonadvance_refuses(self):
        world=HygieneTaskWorld.__new__(HygieneTaskWorld);world.tick=0;world.dt=.1;world.native_intervals=[];world.native_clock_log=io.StringIO()
        actual_clock=[0.];requests=[];journal={}
        def native_step(request):requests.append(request);actual_clock[0]+=.096
        world.sim=SimpleNamespace(get_world_time=lambda:actual_clock[0],step_physics=native_step)
        world.write=lambda name,row:journal.update({name:row})
        self.assertEqual(world.step(),.096);self.assertEqual(world.tick,1);self.assertEqual(requests,[.1])
        self.assertEqual(journal['native_step_last_attempt.json']['native_after_seconds'],.096)
        interval=world.native_intervals[0]
        self.assertEqual(interval['elapsed_native_seconds'],.096)
        rows=[dict(tick=i,frame_index=i,final_hold=False,native_time_seconds=t,capture_time_before=t,capture_time_after=t,
            cameras=dict(bird={},human={},robot={}),model_images=['bird','human','robot'],same_native_state_three_images=True,
            model_input_is_viewer_frame=False,input_metadata_sha256='1'*64,viewer_png_sha256='2'*64) for i,t in enumerate((0.,.096))]
        receipt=measured_frame_timeline(rows,[interval],1)
        self.assertEqual(receipt['actual_elapsed_native_seconds'],.096)
        self.assertEqual(receipt['requested_seconds'],.1)
        bad=copy.deepcopy(rows);bad[1]['native_time_seconds']=.1;bad[1]['capture_time_before']=.1;bad[1]['capture_time_after']=.1
        with self.assertRaises(ValueError):measured_frame_timeline(bad,[interval],1)
        for after in (0.,-.01,float('nan'),float('inf')):
            with self.assertRaises(RuntimeError):measured_native_interval(0.,after,.1)

    def test_v2_canonical_endpoint_is_finite_recorded_and_not_a_reach_claim(self):
        row=projected_approach_record([1,1,1],[3,0,1])
        self.assertEqual(row['canonical_sdk_endpoint_world'],[3.,0.,1.])
        self.assertEqual(row['projection_xz_distance_m'],2.)
        self.assertEqual(row['projection_calls'],1)
        self.assertEqual(row['endpoint_semantics'],MOTOR_PROFILE)
        self.assertFalse(row['reachability_or_grasp_success_implied'])
        with self.assertRaises(RuntimeError):projected_approach_record([1,1,1],[float('nan'),0,1])
        body=ast.parse((ROOT/'src/household_state_bench/hygiene_task_driver.py').read_text())
        method=next(n for c in body.body if isinstance(c,ast.ClassDef) and c.name=='HygieneTaskDriver' for n in c.body if isinstance(n,ast.FunctionDef) and n.name=='nav')
        snaps=[n for n in ast.walk(method) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='snap_point']
        self.assertEqual(len(snaps),1)
        self.assertNotIn('super()',ast.unparse(method))

    def test_only_one_uncaptured_failure_interval_can_be_added(self):
        self.assertTrue(needs_failure_frame(0,0,[]))
        self.assertTrue(needs_failure_frame(3,3,[dict(tick=i) for i in range(3)]))
        self.assertFalse(needs_failure_frame(3,4,[dict(tick=i) for i in range(4)]))
        with self.assertRaises(ValueError):needs_failure_frame(3,2,[dict(tick=0),dict(tick=1)])
        with self.assertRaises(ValueError):needs_failure_frame(3,3,[dict(tick=0),dict(tick=2),dict(tick=3)])

    def candidate(self):
        return dict(status='PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE',FRAME_BOUND=False,anchor_ready=False,semantic_anchor_validated=False,
            provisional_body_from_source_rows=[[1,0,0,.2],[0,1,0,.3],[0,0,1,.4],[0,0,0,1]])

    def test_hypothesis_is_explicit_and_never_a_strict_capability(self):
        self.assertEqual(hypothesis_anchor(self.candidate(),[0,0,0]),[.2,.3,.4])
        for flag in ('FRAME_BOUND','anchor_ready','semantic_anchor_validated'):
            bad=self.candidate();bad[flag]=True
            with self.assertRaises(ValueError):hypothesis_anchor(bad,[0,0,0])
        bad=self.candidate();bad['provisional_body_from_source_rows'][0][0]=2
        with self.assertRaises(ValueError):hypothesis_anchor(bad,[0,0,0])

    def test_numpy_measurements_stay_numeric_json(self):
        import numpy as np
        result=numeric_json(dict(point=np.asarray([.25,.5,1.],dtype=np.float32),id=np.int64(4)))
        self.assertEqual(json.loads(json.dumps(result,allow_nan=False)),dict(point=[.25,.5,1.],id=4))
        self.assertTrue(all(type(v) is float for v in result['point']))

    def source_sample(self,root):
        saved=root/'source';saved.mkdir();names=['model_bird.png','human.png','robot.png'];hashes={}
        for name in names:
            raw=b'\x89PNG\r\n\x1a\n'+name.encode();(saved/name).write_bytes(raw);hashes[name]=hashlib.sha256(raw).hexdigest()
        (saved/'prompt.txt').write_text('static public care mission',encoding='utf-8')
        (saved/'metadata.json').write_text(json.dumps(dict(model_images=names,hashes=hashes,tick=42,native_time_seconds=4.2,contains_private_future=False)),encoding='utf-8')
        (saved/'private_evaluator.json').write_text('{"future":"NOT_FOR_MODEL"}',encoding='utf-8')
        return saved

    def test_adapter_and_client_only_copy_three_exact_current_images(self):
        with fixture_folder() as temporary:
            root=Path(temporary);saved=self.source_sample(root);target=model_sample(saved,root/'target')
            payload,receipt=public_request(target,[dict(action='WAIT',outcome='ACK',future='NEVER_SEND')],dict(neutral_prompt='care',complete_static_grammar=list(GRAMMAR)))
            self.assertEqual(len(receipt['images']),3);self.assertEqual(len(list(target.iterdir())),5)
            self.assertNotIn('NEVER_SEND',json.dumps(payload));self.assertNotIn('NOT_FOR_MODEL',json.dumps(payload))
            self.assertEqual(receipt['own_feedback_count'],1)
            (saved/'human.png').write_bytes(b'mutated')
            with self.assertRaises(ValueError):model_sample(saved,root/'altered')

    def test_full_grammar_and_single_declared_approaches(self):
        self.assertEqual(len(GRAMMAR),13)
        for action in ('SUPPLY_ITEM','RETURN_ITEM'):
            self.assertEqual({x.split()[1] for x in GRAMMAR if x.startswith(action)},set(ITEMS))
        approaches=approach_offsets({'a':dict(parent='table_37'),'b':dict(parent='bench_48'),'used_towel_receiver':dict(parent='receiver')})
        self.assertTrue(all(set(x)=={'0','1'} for x in approaches.values()))
        self.assertNotEqual(approaches['a']['0'],approaches['a']['1'])

    def test_all_native_slots_are_inspected_and_owner_bound(self):
        driver=HygieneTaskDriver.__new__(HygieneTaskDriver);actors=[object(),object()];sim=SimpleNamespace()
        slots=[]
        for uid in (0,1):slots.append(SimpleNamespace(grasp_mgrs=[SimpleNamespace(_sim=sim,_managed_articulated_agent=actors[uid],ee_index=i) for i in range(uid+1)]))
        sim.agents_mgr=slots;driver.w=SimpleNamespace(sim=sim,actor=lambda uid:actors[uid])
        self.assertEqual(len(driver.all_grasps()),3)
        slots[1].grasp_mgrs[1]._managed_articulated_agent=actors[0]
        with self.assertRaises(RuntimeError):driver.all_grasps()

    def test_illegal_action_is_an_own_negative_ack_without_fake_transport(self):
        driver=HygieneTaskDriver.__new__(HygieneTaskDriver);driver.flow=HygieneWorkflow(dict(zip(ITEMS,range(6))))
        driver.w=SimpleNamespace(tick=5,write=lambda *args:None);driver.own_feedback=[];driver.jobs={};driver.actions={};driver.access={};driver.robot_job=None
        driver.start_robot('RETURN_ITEM face_towel')
        self.assertFalse(driver.own_feedback[-1]['success']);self.assertEqual(driver.flow.transports,{})
        self.assertEqual(driver.flow.completed,set());self.assertEqual(driver.flow.phases,set())

    def test_all_frozen_sources_exist_and_native39_grammar(self):
        missing=[p for p in SOURCES if not (ROOT/p).is_file()];self.assertEqual(missing,[])
        for relative in ('src/household_state_bench/hygiene_task_world.py','src/household_state_bench/hygiene_task_driver.py','src/household_state_bench/hygiene_task_plan.py','scripts/run_hygiene_task_v1.py'):
            ast.parse((ROOT/relative).read_text(encoding='utf-8'),feature_version=(3,9))


if __name__=='__main__':
    (ROOT/'build_cpu_tests').mkdir(exist_ok=True)
    unittest.main()
