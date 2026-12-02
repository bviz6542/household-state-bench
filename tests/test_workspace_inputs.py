import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import uuid
from contextlib import contextmanager
import unittest
from unittest.mock import Mock
from types import SimpleNamespace

from PIL import Image
from household_state_bench.workspace_inputs import export_input

REPO=Path(__file__).resolve().parents[1]


@contextmanager
def temporary_directory():
    # Default mkdir inherits the workspace ACL. tempfile's private Windows ACL
    # is inaccessible to this desktop sandbox, even inside the writable tree.
    path=REPO/'build/workspace_cpu_tests'/uuid.uuid4().hex
    path.mkdir(parents=True)
    try:yield path
    finally:
        if not path.resolve().is_relative_to((REPO/'build/workspace_cpu_tests').resolve()):
            raise RuntimeError('Test cleanup escaped its workspace')
        shutil.rmtree(path)


class WorkspaceInputTests(unittest.TestCase):
    def views(self):
        return dict(frames={n:Image.new('RGB',(80,60),'white')for n in ('bird','human','robot')},
                    projected_labels=[dict(key='laptop',label='future_secret_do_not_copy',current_state='READY',
                                           on_screen=True,x=25,y=25)])

    def test_own_neutral_protocol_exact_three_images_no_family_or_dynamic_secret(self):
        with temporary_directory()as tmp:
            out=Path(tmp)/'sample'
            metadata=export_input(REPO,out,self.views(),dict(tick=4,native_time_seconds=.4,
                captions=['PRIVATE_FUTURE_SECRET'],robot_action='WAIT',human_action='WORK prepare_laptop'))
            prompt=(out/'prompt.txt').read_text()
            self.assertEqual(metadata['image_order'],['bird','human','robot'])
            self.assertEqual(len(metadata['model_images']),3)
            self.assertNotIn('PRIVATE_FUTURE_SECRET',prompt)
            self.assertNotIn('future_secret_do_not_copy',json.dumps(metadata))
            self.assertNotIn('SUPPLY_ITEM',prompt)
            self.assertIn('MOVE usb_cable cable_storage',prompt)
            self.assertFalse(metadata['model_request_sent'])
            self.assertEqual(metadata['tick'],4)

    def test_raw_vision_images_identical_and_output_cannot_overwrite(self):
        with temporary_directory()as tmp:
            out=Path(tmp)/'sample';views=self.views();current=dict(tick=0,native_time_seconds=0.)
            m=export_input(REPO,out,views,current,'raw_vision')
            self.assertEqual(m['raw_images'],m['model_images'])
            with self.assertRaises(FileExistsError):export_input(REPO,out,views,current)

    def test_private_nested_field_rejected_not_sanitized_by_name(self):
        with temporary_directory()as tmp:
            with self.assertRaises(ValueError):
                export_input(REPO,Path(tmp)/'sample',self.views(),dict(tick=0,native_time_seconds=0.,human_plan=['laptop']))

    def test_selected_asset_bytes_and_configs_match_pinned_originals(self):
        inventory=json.loads((REPO/'assets/workspace_relocation_v2.json').read_text())
        self.assertEqual(inventory['logical_instances'],9)
        self.assertEqual(len(inventory['assets']),8)
        for row in inventory['assets']:
            for field,digest in [('mesh','mesh_sha256'),('object_config','config_sha256'),('source_record','source_sha256')]:
                self.assertEqual(hashlib.sha256((REPO/row[field]).read_bytes()).hexdigest(),row[digest])
        desk=next(r for r in inventory['assets']if r['id']=='desk')
        self.assertIn('family_reference_context_v1',desk['mesh'])

    def test_new_native_sources_parse_as_native39_and_have_no_top_level_native_imports(self):
        for path in list((REPO/'src/household_state_bench').glob('workspace_*.py'))+list((REPO/'scripts').glob('run_workspace_*.py')):
            tree=ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,9))
            for node in tree.body:
                if isinstance(node,ast.Import):
                    self.assertTrue(all(n.name not in ('torch','habitat_sim','magnum')for n in node.names))
                if isinstance(node,ast.ImportFrom):self.assertNotIn(node.module,('torch','habitat_sim','magnum'))

    def test_seed_gate_rejects_wrong_sha_consumed_and_unsafe_evidence(self):
        spec=importlib.util.spec_from_file_location('workspace_entry',REPO/'scripts/run_workspace_reference.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with temporary_directory()as tmp:
            root=Path(tmp);p=root/'seed.json';p.write_text('{}')
            with self.assertRaises(ValueError):module.seed_gate(p,'0'*64,1,root)
            value=dict(kind='household_state_bench.seed_inventory',status='UNUSED_SEED_CONFIRMED',candidate_seed=1,
                       inventory_scope='local_and_remote_owned_project_records',remote_inventory_completed=True,
                       consumed_seeds=[1],protected_seeds=[],evidence={})
            p.write_text(json.dumps(value))
            with self.assertRaises(ValueError):module.seed_gate(p,hashlib.sha256(p.read_bytes()).hexdigest(),1,root)
            value['consumed_seeds']=[];value['evidence']={k:dict(path='../outside',sha256='0'*64)for k in ('local','remote')}
            p.write_text(json.dumps(value))
            with self.assertRaises(ValueError):module.seed_gate(p,hashlib.sha256(p.read_bytes()).hexdigest(),1,root)

    def test_evidence_checker_requires_cleanup_work_and_uncut_raw_frames(self):
        from household_state_bench.workspace_evidence import audit_reference
        from household_state_bench.workspace_workflow import ITEMS,WORK_ITEM,DESTINATIONS
        with temporary_directory()as root:
            def put(name,value):(root/name).write_text(json.dumps(value),encoding='utf-8')
            ids=dict(zip(ITEMS,range(10,14)))
            obs=dict(native_ids=ids,held_by=dict.fromkeys(ITEMS,None),stable=dict.fromkeys(ITEMS,True),
                     supports=dict(DESTINATIONS),both_hands_free=True)
            result=dict(status='COMPLETE',success=True,model_calls=0,optimizer_steps=0,observation=obs,
                        state=dict(claims={},work=None),current_native_ids_unchanged=True,tick=1,video_frames=22,
                        native_time_seconds=.096,native_start_seconds=0.,human_poses=[dict(kind=k,hypothetical_setup_probe=False,
                            hand_errors_m=[.01,.01],motion_endpoint_hand_errors_m=[.01,.01],device_front_cosine_to_human=1.,
                            human_forward_cosine_to_target=1.,device_up_world_y=1.)for k in WORK_ITEM])
            put('result.json',result)
            events=[dict(type=kind,item=k,native_id=ids[k],success=True,actor='robot',hand_grip_distance_m=.01,
                         authored_pose_correction_m=0.,grasp_manager_empty=True,root_anchor_error_m=.01)
                    for k in ITEMS for kind in ('grasp_ACK','release_ACK')]
            events += [dict(type='native_reach_sample',item=k,phase=phase,reverse=False,delta_m=.01)
                       for k in ITEMS for phase in('grasp','release')for _ in range(8)]
            events += [dict(type='released_support_diagnostic',item=k,authored_pose_correction_m=0.,
                support=dict(all_nine_verified=True,rays=[dict(verified=True,actual_hit_id=99,expected_support_id=99,
                              object_bottom_minus_support_y_m=.002)for _ in range(9)]))for k in ITEMS]
            identity=[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]
            events += [dict(type='work_motion_baseline',kind=k,native_joints=[0.],native_link_world_transforms={'7':identity})for k in WORK_ITEM]
            put('events.json',events)
            workflow=[]
            for i,(k,v)in enumerate(WORK_ITEM.items()):
                workflow += [dict(event='work_start',kind=k,native_time_seconds=i*.01),
                             dict(event='work_commit_ACK',kind=k,item=v,native_id=ids[v],
                                  success=True,elapsed=.01,duration=.01,native_time_seconds=(i+1)*.01,
                                  native_motion_measurement=dict(measurement_source='native_adapter',actor='human',native_id=ids[v],samples=3,
                                      max_joint_component_change=.02,max_native_link_rotation_change=math.sin(.02)))]
            put('private_workflow_events.json',workflow)
            put('native_work_samples.json',[dict(kind=k,hand_errors_m=[.01,.01],joints=[angle],
                native_link_world_transforms={'7':[[math.cos(angle),-math.sin(angle),0.,0.],
                                                  [math.sin(angle),math.cos(angle),0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]})
                for k in WORK_ITEM for angle in(0.,.01,.02)])
            put('native_step_clock.json',[dict(tick=1,before_seconds=0.,after_seconds=.096,actual_seconds=.096,requested_seconds=.1)])
            for name in ('initial_layout_audit.json','final_layout_audit.json'):put(name,dict(conservative_visual_AABB_overlaps=[]))
            put('owned_cleanup.json',dict(owned_environment_closed=True))
            rows=[]
            for name in ('bird','human','robot'):
                path=root/(name+'.png');Image.new('RGB',(4,4),'white').save(path)
                rows.append(dict(view=name,path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            records=[dict(tick=t,final_hold=False,same_tick_native_time=True,raw_images=rows)for t in (0,1)]
            records += [dict(tick=1,final_hold=True,same_tick_native_time=True,raw_images=rows)for _ in range(20)]
            (root/'frame_metadata.jsonl').write_text('\n'.join(map(json.dumps,records)))
            self.assertFalse(audit_reference(root)['failures'])
            workflow[1]['elapsed']=.02;put('private_workflow_events.json',workflow)
            self.assertIn('Work duration differs from actual start/commit clock',audit_reference(root)['failures'])
            workflow[1]['elapsed']=.01;put('private_workflow_events.json',workflow)
            # A saved successful label must not hide missing physical cleanup.
            result['observation']['supports']['usb_cable']='old_desk';put('result.json',result)
            self.assertIn('Current release/support including cable storage failed',audit_reference(root)['failures'])
            (root/'bird.png').write_bytes(b'changed')
            self.assertIn('Raw image bytes differ',audit_reference(root)['failures'])

    def test_partial_native_initialization_keeps_failure_and_closes_only_owned_env(self):
        from household_state_bench.workspace_native import WorkspaceWorld
        from household_state_bench.workspace_workflow import WorkspaceWorkflow
        with temporary_directory()as root:
            closed=[];world=WorkspaceWorld.__new__(WorkspaceWorld)
            world.out=root;world.pose=None;world.work_targets=None;world.writer=None
            world.events=[];world.work_samples=[];world.flow=WorkspaceWorkflow()
            world.error='original placement failure';world.last_placed={};world.tick=0;world.frames=0;world.jobs={}
            world.pose_records=[];world.walk_samples=[]
            world.native_steps=[];world.world_start=0.
            world.sim=SimpleNamespace(get_world_time=lambda:0.)
            world.env=SimpleNamespace(env=SimpleNamespace(close=lambda:closed.append('owned')))
            world.observation=Mock(side_effect=ValueError('partial placement has no observation'))
            world.close(setup_only=True)
            result=json.loads((root/'result.json').read_text())
            self.assertEqual(closed,['owned'])
            self.assertEqual(result['status'],'ERROR')
            self.assertFalse(result['success'])
            self.assertIn('partial placement',result['partial_observation_error'])
            self.assertEqual(result['error'],'original placement failure')

    def test_native_measured_delta_not_requested_dt_drives_work_clock(self):
        from household_state_bench.workspace_native import WorkspaceWorld,measured_native_delta
        from household_state_bench.workspace_workflow import WorkspaceWorkflow
        sim=SimpleNamespace(clock=.25)
        sim.get_world_time=lambda:sim.clock
        def step(requested):sim.clock+=.096
        sim.step_physics=step
        world=WorkspaceWorld.__new__(WorkspaceWorld);world.sim=sim;world.dt=.1;world.tick=0;world.native_steps=[]
        elapsed=world.step_native(.25)
        self.assertAlmostEqual(elapsed,.096)
        self.assertEqual(world.native_steps[0]['requested_seconds'],.1)
        self.assertAlmostEqual(world.native_steps[0]['actual_seconds'],.096)
        for after in (.25,.2,float('nan'),.6):
            with self.assertRaises((RuntimeError,ValueError)):measured_native_delta(.25,after,.1)
        with self.assertRaises(RuntimeError):world.step_native(.1)
        sim.step_physics=lambda requested:None
        with self.assertRaises(RuntimeError):world.step_native(sim.clock)
        self.assertEqual(world.native_steps[-1]['actual_seconds'],0.)
        self.assertEqual(world.native_steps[-1]['status'],'CLOCK_VALIDATION_PENDING')

    def test_scenario_packaged_copies_are_exactly_synchronized(self):
        source=REPO/'benchmark/scenarios/workspace_relocation_v2'
        package=REPO/'src/household_state_bench/data/scenarios/workspace_relocation_v2'
        paths=list(source.rglob('*.json'))
        required={'definition.json','inference_protocol.json','checklist.json',
                  'cpu_readiness.json','motion_bindings.json','private/human_policies.json'}
        source_paths={p.relative_to(source).as_posix() for p in paths}
        self.assertTrue(required <= source_paths)
        self.assertEqual(source_paths,{p.relative_to(package).as_posix() for p in package.rglob('*.json')})
        for path in paths:self.assertEqual(path.read_bytes(),(package/path.relative_to(source)).read_bytes())


if __name__=='__main__':unittest.main()
