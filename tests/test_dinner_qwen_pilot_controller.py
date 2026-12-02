"""Dinner controller/binding gates with CPU doubles; no processes or GPU run."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('dinner_pilot_controller_tests',ROOT/'scripts/run_dinner_qwen_pilot.py')
CTRL=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(CTRL)


class DinnerControllerTests(unittest.TestCase):
    def setUp(self):
        self.base=ROOT/'build/dinner-controller-tests'/uuid.uuid4().hex;self.base.mkdir(parents=True)
        self.addCleanup(lambda:shutil.rmtree(self.base))

    def save(self,name,value):
        path=self.base/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value),encoding='utf8');return path

    def test_dinner_reference_and_camera_are_separate_pinned_gates(self):
        audit=dict(status='PASS',scenario='dinner_preparation_v4',seed=104620011,native_reference_only=True,
                   model_requests=0,training_steps=0,check_count=10,checks={k:True for k in CTRL.AUDIT_CHECKS})
        path=self.save('audit.json',audit)
        camera=dict(schema='dinner_composite_camera_gate_v1',status='PASS',scenario_id='dinner_preparation_v4',protocol_version='v2',
                    model_requests=0,source_view_count=4,model_image_count=3,raw_reference_audit_sha256=CTRL.sha(path),evidence={'pair':'frozen original PNG SHA'})
        cp=self.save('camera.json',camera)
        config=dict(reference_audit=str(path),reference_audit_sha256=CTRL.sha(path),camera_gate=str(cp),camera_gate_sha256=CTRL.sha(cp))
        CTRL.reference_and_camera_gate(config)
        camera['model_image_count']=4;self.save('camera.json',camera);config['camera_gate_sha256']=CTRL.sha(cp)
        with self.assertRaisesRegex(RuntimeError,'composite camera'):CTRL.reference_and_camera_gate(config)
        self.save('camera.json',dict(camera,model_image_count=3));config['camera_gate_sha256']=CTRL.sha(cp)
        audit['checks']['owned_native_cleanup']=False;self.save('audit.json',audit);config['reference_audit_sha256']=CTRL.sha(path)
        with self.assertRaisesRegex(RuntimeError,'native reference'):CTRL.reference_and_camera_gate(config)

    def test_task_limits_are_failures_but_nonzero_or_zero_queries_are_infrastructure(self):
        good=dict(status='DECISION_LIMIT',success=False,model_calls=64,optimizer_steps=0)
        self.assertEqual(CTRL.classify_result(0,good,{'owned_environment_closed':True}),'TASK_FAILED')
        self.assertEqual(CTRL.classify_result(0,dict(good,status='TASK_TIMEOUT',model_calls=5),{'owned_environment_closed':True}),'TASK_FAILED')
        self.assertEqual(CTRL.classify_result(0,dict(good,status='complete',success=True),{'owned_environment_closed':True}),'TASK_COMPLETE')
        for rc,result,cleanup in [(1,good,{'owned_environment_closed':True}),(0,good,{}),
                                  (0,dict(good,status='complete',success=True,model_calls=0),{'owned_environment_closed':True})]:
            with self.subTest(rc=rc,result=result,cleanup=cleanup),self.assertRaises(RuntimeError):CTRL.classify_result(rc,result,cleanup)

    def test_worker_argv_binds_fixed_case_without_second_gpu_or_server(self):
        config=dict(native_python='/native/.habitat/bin/python',repo='/repo',runtime='/runtime.json',assets='/assets',
                    output='/repo/outputs/new',seed=104630001,model_root='/model')
        argv=CTRL.worker_command(config,Path('/binding.json'),'a'*64,Path('/freeze.json'),{'pid':11,'start_tick':22},17)
        self.assertEqual(argv[0],config['native_python']);self.assertIn(str(Path('/repo')/'scripts/run_dinner_qwen_worker.py'),argv)
        for key,value in [('--parent-lock-fd','17'),('--parent-pid','11'),('--parent-start-tick','22'),
                          ('--port','8851'),('--protocol-version','v2'),('--max-decisions','64'),('--max-seconds','500'),
                          ('--parent-binding-sha256','a'*64),('--private-policy',CTRL.POLICY)]:
            self.assertEqual(argv[argv.index(key)+1],value)

    def test_existing_three_private_policies_are_preserved_in_argv_with_primary_default(self):
        config=dict(native_python='/native/.habitat/bin/python',repo='/repo',runtime='/runtime.json',assets='/assets',
                    output='/repo/outputs/new',seed=104630003,model_root='/model',protocol_version='v3')
        self.assertEqual(CTRL.selected_private_policy(config),CTRL.POLICY)
        for policy in sorted(CTRL.PRIVATE_POLICIES):
            with self.subTest(policy=policy):
                argv=CTRL.worker_command(dict(config,private_policy=policy),Path('/binding.json'),'a'*64,Path('/freeze.json'),{'pid':11,'start_tick':22},17)
                self.assertEqual(argv[argv.index('--private-policy')+1],policy)
                self.assertEqual(argv[argv.index('--protocol-version')+1],'v3')
                self.assertEqual(argv[argv.index('--max-decisions')+1],'64')
        for policy in ('private_dinner_priority_04','',None,True):
            with self.subTest(policy=policy),self.assertRaisesRegex(RuntimeError,'Unknown private'):
                CTRL.worker_command(dict(config,private_policy=policy),Path('/binding.json'),'a'*64,Path('/freeze.json'),{'pid':11,'start_tick':22},17)

    def test_lock_probe_uses_only_new_fd_and_requires_contention(self):
        flags=SimpleNamespace(LOCK_EX=2,LOCK_NB=4,LOCK_UN=8,flock=Mock(side_effect=BlockingIOError))
        fake_os=SimpleNamespace(open=Mock(return_value=99),close=Mock(),O_RDWR=2)
        with patch.object(CTRL,'os',fake_os),patch.dict('sys.modules',{'fcntl':flags}):
            self.assertTrue(CTRL.prove_lock_held('/canonical/lock'))
        flags.flock.assert_called_once_with(99,6);fake_os.close.assert_called_once_with(99)
        flags.flock=Mock();fake_os.close.reset_mock()
        with patch.object(CTRL,'os',fake_os),patch.dict('sys.modules',{'fcntl':flags}):
            with self.assertRaisesRegex(RuntimeError,'not already held'):CTRL.prove_lock_held('/canonical/lock')
        self.assertEqual([c.args[0]for c in flags.flock.call_args_list],[99,99]);fake_os.close.assert_called_once_with(99)

    def binding_fixture(self):
        index=getattr(self,'binding_count',0);self.binding_count=index+1
        repo=self.base/('r%03d'%index);repo.mkdir()
        for relative in CTRL.required_sources(repo):
            p=repo/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}'if p.suffix=='.json'else'# frozen CPU fixture\n')
        pins={relative:CTRL.sha(repo/relative)for relative in CTRL.required_sources(repo)}
        group=repo/'outputs/group';group.mkdir(parents=True)
        lock=repo/'outputs/operator_records/pro6000_gpu0.lock';lock.parent.mkdir();lock.write_text('')
        stat=lock.stat()
        parent=dict(pid=101,start_tick=201,argv=['/existing/python','controller.py','--config','frozen.json'])
        server=dict(pid=102,start_tick=202,argv=['/existing/python','serve_family_qwen.py','--port','8851'])
        runtime=group/'runtime.json';runtime.write_text('{}')
        freeze=group/'launch_freeze.json';freeze.write_text(json.dumps(dict(source_sha256=pins,input_sha256={str(runtime):CTRL.sha(runtime)},parent=parent,seed=104630001,protocol_version='v2',private_policy=CTRL.POLICY)))
        health=group/'server_health_ready.json';health.write_text(json.dumps(dict(pid=102,model='MODEL',revision='REV',physical_gpu=0,gpu_uuid='GPU0')))
        claim=group/'claim.json';claim.write_text(json.dumps(dict(seed=104630001,parent=parent,episode_output=str(group/'episode'))))
        episode=dict(out=str(group/'episode'),seed=104630001,port=8851,protocol_version='v2',private_policy=CTRL.POLICY,max_decisions=64,max_seconds=500)
        binding=dict(schema='dinner_qwen_gpu_group_binding_v1',repo=str(repo),parent=parent,server=server,
            lock=dict(path=str(lock),fd=17,device=stat.st_dev,inode=stat.st_ino),episode=episode,model_root=str(repo/'model'),
            source_freeze=dict(path=str(freeze),sha256=CTRL.sha(freeze)),server_health_sha256=CTRL.sha(health),
            seed_claim=dict(path=str(claim),sha256=CTRL.sha(claim)),physical_gpu=0,gpu_uuid='GPU0')
        path=group/'gpu_group_binding.json';path.write_text(json.dumps(binding))
        args=SimpleNamespace(repo=str(repo),out=episode['out'],seed=104630001,port=8851,protocol_version='v2',private_policy=CTRL.POLICY,
            max_decisions=64,max_seconds=500,parent_pid=101,parent_start_tick=201,parent_lock_fd=17,
            parent_binding=str(path),parent_binding_sha256=CTRL.sha(path),source_freeze=str(freeze),model_root=str(repo/'model'))
        helper=SimpleNamespace(BASE=repo,UUID='GPU0',MODEL='MODEL',REVISION='REV',process=lambda pid:{101:parent,102:server}.get(pid))
        fake_os=SimpleNamespace(name='posix',environ={'CUDA_VISIBLE_DEVICES':'0'},fstat=lambda fd:stat,getppid=lambda:101)
        return args,helper,fake_os,binding,path,runtime

    def test_worker_binding_requires_live_exact_parent_server_and_frozen_inputs(self):
        args,helper,fake_os,binding,path,runtime=self.binding_fixture()
        with patch.object(CTRL,'load_helper',return_value=helper),patch.object(CTRL,'os',fake_os),patch.object(CTRL,'prove_lock_held',return_value=True)as lock_probe:
            proof=CTRL.verify_worker_binding(args);self.assertTrue(proof['verified']);lock_probe.assert_called_once()
            original=helper.process;helper.process=lambda pid:dict(binding['parent'],start_tick=999)if pid==101 else original(pid)
            with self.assertRaisesRegex(RuntimeError,'live parent'):CTRL.verify_worker_binding(args)
            helper.process=original;runtime.write_text('{"changed":true}')
            with self.assertRaisesRegex(RuntimeError,'Pinned file changed'):CTRL.verify_worker_binding(args)

    def test_worker_binding_rejects_changed_inode_episode_or_binding_sha(self):
        args,helper,fake_os,binding,path,runtime=self.binding_fixture()
        with patch.object(CTRL,'load_helper',return_value=helper),patch.object(CTRL,'os',fake_os),patch.object(CTRL,'prove_lock_held',return_value=True):
            old=fake_os.fstat;stat=old(17);fake_os.fstat=lambda fd:SimpleNamespace(st_dev=stat.st_dev,st_ino=stat.st_ino+1)
            with self.assertRaisesRegex(RuntimeError,'dev/inode'):CTRL.verify_worker_binding(args)
            fake_os.fstat=old;binding['episode']['seed']=999;path.write_text(json.dumps(binding));args.parent_binding_sha256=CTRL.sha(path)
            with self.assertRaisesRegex(RuntimeError,'episode/output/seed'):CTRL.verify_worker_binding(args)
            path.write_text('{}')
            with self.assertRaisesRegex(RuntimeError,'Pinned file changed'):CTRL.verify_worker_binding(args)

    def test_worker_binding_rejects_adoption_by_another_actual_parent(self):
        args,helper,fake_os,binding,path,runtime=self.binding_fixture()
        fake_os.getppid=lambda:303
        with patch.object(CTRL,'load_helper',return_value=helper),patch.object(CTRL,'os',fake_os),patch.object(CTRL,'prove_lock_held')as lock_probe:
            with self.assertRaisesRegex(RuntimeError,'direct child.*refusing adoption'):CTRL.verify_worker_binding(args)
            lock_probe.assert_not_called()

    def test_variant_is_bound_across_parent_freeze_episode_and_native_argv(self):
        for policy in ('private_dinner_priority_02','private_dinner_priority_03'):
            with self.subTest(policy=policy):
                args,helper,fake_os,binding,path,runtime=self.binding_fixture()
                args.private_policy=policy;binding['episode']['private_policy']=policy
                freeze=Path(args.source_freeze);record=CTRL.read(freeze);record['private_policy']=policy
                freeze.write_text(json.dumps(record));binding['source_freeze']['sha256']=CTRL.sha(freeze)
                path.write_text(json.dumps(binding));args.parent_binding_sha256=CTRL.sha(path)
                with patch.object(CTRL,'load_helper',return_value=helper),patch.object(CTRL,'os',fake_os),patch.object(CTRL,'prove_lock_held',return_value=True):
                    self.assertEqual(CTRL.verify_worker_binding(args)['episode']['private_policy'],policy)
                    record['private_policy']=CTRL.POLICY;freeze.write_text(json.dumps(record))
                    binding['source_freeze']['sha256']=CTRL.sha(freeze);path.write_text(json.dumps(binding));args.parent_binding_sha256=CTRL.sha(path)
                    with self.assertRaisesRegex(RuntimeError,'Frozen.*private-policy'):CTRL.verify_worker_binding(args)

    def test_explicit_head_argv_and_parent_freeze_bind_the_two_checkpoint_files(self):
        args,helper,fake_os,binding,path,runtime=self.binding_fixture()
        folder=Path(args.repo)/'outputs/head';folder.mkdir();(folder/'head_state.pt').write_bytes(b'CPU fixture, not Torch weights')
        self.save('unused.json',{})
        (folder/'head_config.json').write_text('{}')
        extra=dict(robot_controller='frozen_mlp_head',protocol_version='v3',head_dir=str(folder),
            head_checkpoint_sha256=CTRL.sha(folder/'head_state.pt'),head_config_sha256=CTRL.sha(folder/'head_config.json'))
        for key,value in extra.items():setattr(args,key,value)
        binding['episode'].update(extra);freeze=Path(args.source_freeze);record=CTRL.read(freeze);record.update(extra)
        freeze.write_text(json.dumps(record));binding['source_freeze']['sha256']=CTRL.sha(freeze)
        path.write_text(json.dumps(binding));args.parent_binding_sha256=CTRL.sha(path)
        config=dict(repo=args.repo,native_python='/native',runtime='/runtime',assets='/assets',output='/out',seed=1,model_root='/model',**extra)
        argv=CTRL.worker_command(config,path,args.parent_binding_sha256,freeze,binding['parent'],17)
        for key in('robot_controller','head_dir','head_checkpoint_sha256','head_config_sha256'):
            self.assertEqual(argv[argv.index('--'+key.replace('_','-'))+1],extra[key])
        with patch.object(CTRL,'load_helper',return_value=helper),patch.object(CTRL,'os',fake_os),patch.object(CTRL,'prove_lock_held',return_value=True):
            self.assertEqual(CTRL.verify_worker_binding(args)['episode']['robot_controller'],'frozen_mlp_head')
            record['head_checkpoint_sha256']='0'*64;freeze.write_text(json.dumps(record));binding['source_freeze']['sha256']=CTRL.sha(freeze)
            path.write_text(json.dumps(binding));args.parent_binding_sha256=CTRL.sha(path)
            with self.assertRaisesRegex(RuntimeError,'Frozen explicit head'):CTRL.verify_worker_binding(args)

    def test_cleanup_wait_keeps_group_unreleased_until_both_owned_children_exit(self):
        events=[]
        class Child:
            def __init__(self,name,values):self.name=name;self.values=iter(values);self.last='LIVE'
            def poll(self):
                self.last=next(self.values);events.append((self.name,self.last));return self.last
        worker=Child('worker',[None,None,0]);server=Child('server',[None,0,0])
        def sleep(seconds):
            self.assertEqual(seconds,2);self.assertNotIn('UNLOCK',events);self.assertNotIn('CLOSE',events);events.append('SLEEP')
        final=CTRL.wait_for_owned_exits(worker,server,sleep=sleep,publish=lambda state:events.append('CLEANUP_INCOMPLETE'))
        events.extend(['UNLOCK','CLOSE'])
        self.assertTrue(final['owned_worker_closed']);self.assertTrue(final['owned_server_closed'])
        self.assertEqual(final['wait_iterations'],2);self.assertIsNone(final['error'])
        self.assertEqual(events[-4:],[('worker',0),('server',0),'UNLOCK','CLOSE'])

    def test_closed_group_retains_prior_cleanup_error_and_wait_interruption(self):
        child=SimpleNamespace(poll=Mock(side_effect=[None,0]))
        final=CTRL.wait_for_owned_exits(child,None,prior_error='original worker failure',cleanup_errors=['stop_owned identity mismatch'],
            sleep=Mock(side_effect=KeyboardInterrupt),publish=Mock(side_effect=OSError('status unavailable')))
        self.assertTrue(final['owned_worker_closed']);self.assertTrue(final['owned_server_closed'])
        for text in ('original worker failure','stop_owned identity mismatch','status unavailable','KeyboardInterrupt'):
            self.assertIn(text,final['error'])
        immediate=CTRL.wait_for_owned_exits(None,None,cleanup_errors=['cleanup failed'],sleep=Mock())
        self.assertIn('cleanup failed',immediate['error']);self.assertEqual(immediate['wait_iterations'],0)


if __name__=='__main__':unittest.main()
