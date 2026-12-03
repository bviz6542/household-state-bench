"""New worker guards/lifecycle with fake owned objects; no Env/SDK/model."""
from copy import deepcopy
from dataclasses import dataclass,field
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import uuid
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('candidate2_probe',ROOT/'scripts/run_hygiene_v2_candidate2_paused_probe.py')
probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)
from household_state_bench import hygiene_v2_native_scene as scene
from household_state_bench import hygiene_v2_garment_binding as binder
from household_state_bench import hygiene_v2_garment_capture as capture_module
from household_state_bench.native_mesh_frames import native_rows

I=np.eye(4).tolist()
BONES=('spine1','left_shoulder','right_shoulder','left_hip','right_hip','left_knee','right_knee')

class Matrix:
    def __init__(self,columns):self.columns=[list(x) for x in columns]
    def __getitem__(self,index):return self.columns[index]

class Object:
    def __init__(self,world,name,native_id):
        self.w=world;self.name=name;self.object_id=native_id;self._matrix=Matrix(np.eye(4).tolist());self.joint_positions=[0.,0.,0.,1.]*54
        self.collidable=False;self.motion_type='MotionType.KINEMATIC'
    @property
    def transformation(self):return self._matrix
    @transformation.setter
    def transformation(self,value):self.w.log.append('set:'+self.name);self._matrix=value
    def get_link_ids(self):return range(7)
    def get_link_name(self,index):return BONES[index]
    def get_link_scene_node(self,index):return SimpleNamespace(absolute_transformation=Matrix(np.eye(4).tolist()))

@dataclass
class Flow:
    completed:set=field(default_factory=set)
    used:set=field(default_factory=set)
    events:list=field(default_factory=list)
    worn_representation_verified:bool=False

class World:
    instances=[];fail_init=False;mutation=None;fail_camera_close=False;fail_capture=None
    def __init__(self,repo,plan,out,geometry_survey_mode=True):
        self.out=Path(out);self.out.mkdir();self.log=[];self.env=SimpleNamespace(step=self.forbidden)
        self.closed_count=0;self.tick=0;self.clock=0.;self.np=np;self.mn=SimpleNamespace(Matrix4=Matrix)
        self.actors=[SimpleNamespace(sim_obj=Object(self,'actor'+str(i),700+i)) for i in (0,1)]
        self.sim=SimpleNamespace(get_world_time=lambda:self.clock)
        self.sim.agents_mgr=[]
        for actor in self.actors:
            g=SimpleNamespace(_sim=self.sim,_managed_articulated_agent=actor,ee_index=0,is_grasped=False,snap_idx=-1)
            self.sim.agents_mgr.append(SimpleNamespace(grasp_mgrs=[g]))
        self.items={'night_clothes_bundle':Object(self,'bundle',100)}
        self.fixtures={'fixture':Object(self,'fixture',101)};self.furniture={'furniture':Object(self,'furniture',102)}
        self.flow=Flow();self.bindings={};self.plan=plan;World.instances.append(self)
        if World.fail_init:raise RuntimeError('partial Env initialization failure')
    def actor(self,uid):return self.actors[uid]
    def forbidden(self,*a,**k):raise AssertionError('Step/driver/work API must never execute')
    step=forbidden;capture_frame=forbidden
    def write(self,name,value):
        with (self.out/name).open('w',encoding='utf-8') as stream:json.dump(value,stream,allow_nan=False)
    def close(self):
        self.closed_count+=1;self.log.append('Envclose')
        if self.closed_count!=1:raise AssertionError('Double close')
        return dict(owned_environment_closed=True,errors=[])


def prepared(world,config):
    world.log.append('factory_prepare')
    if native_rows(world.actor(1).sim_obj.transformation)!=I:raise AssertionError('Bound after saved pose')
    for i,(part,bone) in enumerate(zip(probe.PARTS,BONES)):
        obj=Object(world,'garment:'+part,1200+i)
        world.bindings[part]=dict(native_object=obj,bone=bone,bone_native_id=800+i,bone_from_visual=I,mesh_sha256=hex(i+1)[2:]*64)
    report=dict(created_parts=[dict(part=part,bone_from_visual=I,source_body_hypothesis=I) for part in probe.PARTS])
    return SimpleNamespace(bindings=world.bindings,report=report)

class Capture:
    def __init__(self,world,bindings,**kwargs):self.w=world;self.bindings=bindings;self.out=kwargs['out'];self.out.mkdir();self.n=0;self.closed=0;world.qa=self;world.log.append('constructQA')
    def current_bindings(self):
        human=self.w.actor(1).sim_obj
        return dict(state=dict(tick=self.w.tick,native_time_seconds=self.w.clock,human_native_id=human.object_id,human_world=native_rows(human.transformation),human_joints=list(human.joint_positions)),
          parts={part:dict(native_id=b['native_object'].object_id,bone=b['bone'],bone_native_id=b['bone_native_id'],mesh_sha256=b['mesh_sha256'],bone_from_visual=b['bone_from_visual'],bone_world=I,actual_world=native_rows(b['native_object'].transformation)) for part,b in self.bindings.items()})
    def capture(self,role):
        self.w.log.append('capture:'+role)
        if World.fail_capture and World.fail_capture in role:raise RuntimeError('primary capture failure')
        if 'AFTER' in role and World.mutation:
            if World.mutation=='clock':self.w.clock=.1
            elif World.mutation=='tick':self.w.tick=1
            elif World.mutation=='workflow':self.w.flow.events.append('fakeACK')
            elif World.mutation=='fixture':self.w.fixtures['fixture'].transformation=probe.matrix(self.w,[[1,0,0,2],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
            elif World.mutation=='bundle':self.w.items['night_clothes_bundle'].object_id=999
            elif World.mutation=='partID':self.bindings['left_upper_arm']['native_object'].object_id=999
        views=[];current=self.current_bindings()
        for view in range(2):
            rgb=np.zeros((8,8,3),dtype=np.uint8);ids=np.full((8,8),701,dtype=np.int32)
            if 'BEFORE' not in role:
                for i,part in enumerate(probe.PARTS):ids.reshape(-1)[i*4:i*4+4]=self.bindings[part]['native_object'].object_id;rgb.reshape(-1,3)[i*4:i*4+4]=3
            r=self.out/('%d_%d_rgb.npy'%(self.n,view));q=self.out/('%d_%d_ids.npy'%(self.n,view));np.save(r,rgb,allow_pickle=False);np.save(q,ids,allow_pickle=False)
            views.append(dict(measurement_source='native_render_object_id',id_encoding='native_object_id',sensor_uuid=str(view),state=current['state'],capture_time_before=self.w.clock,capture_time_after=self.w.clock,camera=dict(world=I,projection=I),rgb_npy=str(r),object_ids_npy=str(q)))
        self.n+=1;return dict(views=views,bindings=current)
    def close(self):
        self.closed+=1;self.w.log.append('QAclose')
        if World.fail_camera_close:raise RuntimeError('QA close failure')


class PausedCandidateGuardTests(unittest.TestCase):
    def setUp(self):
        World.instances=[];World.fail_init=False;World.mutation=None;World.fail_camera_close=False;World.fail_capture=None
        self.folder=ROOT/'build/hygiene-v2'/('candidate2_probe_CPU_'+uuid.uuid4().hex);self.folder.mkdir(parents=True)
        config=self.folder/'config.json';config.write_text('{}')
        init=self.folder/'init.json';init.write_text(json.dumps(dict(created_parts=[dict(part=part,bone_from_visual=I,source_body_hypothesis=I) for part in probe.PARTS])))
        self.p=dict(output=str(self.folder/'output'),garment_binding_config=dict(path=str(config),sha256=probe.sha(config)),source_binding_initialization=dict(path=str(init),sha256=probe.sha(init)),garment_sensor_documents=dict(path=str(config),sha256=probe.sha(config)),garment_qa_cameras={},main_commit='a'*40,seed=123,source_sha256={})
        angle=.3;c,s=np.cos(angle),np.sin(angle);root=[[c,0,s,-1.48],[0,1,0,1.03],[-s,0,c,2.31],[0,0,0,1]]
        self.pose=dict(state=dict(tick=1366,native_time_seconds=136.6,human_native_id=317,human_world=root,human_joints=[0.,0.,0.,1.]*54),measured_part_bindings=dict(parts={part:dict(bone=bone,bone_world=I) for part,bone in zip(probe.PARTS,BONES)}))
    def execute(self):
        with patch.object(scene,'EveningCareWorld',World),patch.object(binder,'prepare_native_garment',prepared),patch.object(capture_module,'NativeGarmentCapture',Capture):
            return probe.execute_owned(ROOT,self.p,self.pose,dict(pid=10))
    def test_raw_pose_nonidentity_roundtrip_and_invalid_inputs(self):
        w=World(ROOT,self.p,self.p['output']);probe.set_saved_pose(w,self.pose['state'])
        self.assertEqual(native_rows(w.actor(1).sim_obj.transformation),self.pose['state']['human_world'])
        self.assertEqual(w.actor(1).sim_obj.joint_positions,self.pose['state']['human_joints'])
        for kind in ('short','nan','nonrigid'):
            bad=deepcopy(self.pose['state'])
            if kind=='short':bad['human_joints'].pop()
            elif kind=='nan':bad['human_joints'][10]=float('nan')
            else:bad['human_world'][0][0]=3
            with self.subTest(kind=kind),self.assertRaises((ValueError,RuntimeError)):probe.validate_pose(bad)
    def test_exact_pipeline_factory_first_only_seven_placements_and_clean_restore(self):
        result=self.execute();w=World.instances[0]
        self.assertEqual(result['status'],'CANDIDATE2_ONE_POSE_PIXEL_BINDING_PASS_NOT_DRESSING_READY')
        before=next(i for i,x in enumerate(w.log) if x.startswith('capture:DIAGNOSTIC_ONLY_BEFORE'));after=next(i for i,x in enumerate(w.log) if x.startswith('capture:DIAGNOSTIC_ONLY_AFTER'))
        self.assertEqual(w.log[before+1:after],['set:garment:'+p for p in probe.PARTS])
        self.assertLess(w.log.index('factory_prepare'),w.log.index('set:actor1'));self.assertEqual(w.qa.n,3)
        self.assertEqual(w.qa.closed,1);self.assertEqual(w.closed_count,1);self.assertEqual(w.log[-2:],['QAclose','Envclose'])
        self.assertEqual(native_rows(w.actor(1).sim_obj.transformation),I)
        self.assertFalse(result['task_success']);self.assertFalse(result['dressing_ready']);self.assertFalse(result['full_reference_completed'])
        self.assertEqual(result['actual_tick'],0);self.assertEqual(result['actual_native_time_seconds_before_close'],0)
        receipt=json.loads((w.out/'diagnostic_activation_pixel_receipt.json').read_text())
        self.assertEqual({x['hit_native_id'] for x in receipt['rows']},set(range(1200,1207)))
    def test_nonvisual_or_identity_mutation_is_rejected_and_Env_still_closes(self):
        for mutation in ('clock','tick','workflow','fixture','bundle','partID'):
            with self.subTest(mutation=mutation):
                World.mutation=mutation;self.p['output']=str(self.folder/mutation)
                with self.assertRaises(RuntimeError):self.execute()
                result=json.loads((Path(self.p['output'])/'worker_exit.json').read_text())
                self.assertEqual(result['status'],'CANDIDATE2_DIAGNOSTIC_IMPLEMENTATION_OR_CLEANUP_ERROR')
                self.assertFalse(result['task_success']);self.assertTrue(result['owned_environment_closed']);self.assertEqual(World.instances[-1].closed_count,1)
    def test_partial_initializer_failure_keeps_primary_error_and_closes_once(self):
        World.fail_init=True
        with self.assertRaises(RuntimeError):self.execute()
        self.assertEqual(World.instances[0].closed_count,1)
        result=json.loads((Path(self.p['output'])/'worker_exit.json').read_text())
        self.assertIn('partial Env initialization failure',result['error']);self.assertFalse(result['source_snapshot_verified'])
    def test_capture_and_camera_cleanup_errors_preserve_partial_primary(self):
        World.fail_capture='BEFORE';World.fail_camera_close=True
        with self.assertRaises(RuntimeError):self.execute()
        result=json.loads((Path(self.p['output'])/'worker_exit.json').read_text());w=World.instances[0]
        self.assertIn('primary capture failure',result['error']);self.assertEqual(result['additional_cleanup_errors'][0]['stage'],'owned_QA_camera_close')
        self.assertTrue((w.out/'diagnostic_before_state.json').exists());self.assertTrue((w.out/'diagnostic_rollback.json').exists())
        self.assertEqual(w.qa.closed,1);self.assertEqual(w.closed_count,1)
    def test_copied_source_snapshot_mismatch_rejects_without_native(self):
        out=self.folder/'snap';(out/'source_snapshot/scripts').mkdir(parents=True)
        file=out/'source_snapshot/scripts/a.py';file.write_text('original')
        w=SimpleNamespace(out=out);p=dict(source_sha256={'scripts/a.py':probe.sha(file)})
        probe.verify_source_snapshot(w,p);file.write_text('changed')
        with self.assertRaises(ValueError):probe.verify_source_snapshot(w,p)
    def test_inventory_forbids_new_candidate_marker_or_lower_part_substitution(self):
        base=dict(generated_assets=[])
        for part,key in probe.ASSETS.items():
            base['generated_assets'].append(dict(id=key,mesh_sha256='0'*64,collision_sha256='0'*64,config_sha256='1'*64,source_markers_sha256='2'*64,scale=[1,1,1],proximal_local_m=[0,0,0],distal_local_m=[0,0,.22],reference_length_m=.22,length_axis_local=[0,0,1],front_axis_local=[0,1,0]))
        candidate=deepcopy(base);candidate['changed_asset_ids']=[probe.ASSETS[p] for p in probe.NEW_MESHES]
        for row in candidate['generated_assets']:
            for part,digest in probe.NEW_MESHES.items():
                if row['id']==probe.ASSETS[part]:row['mesh_sha256']=row['collision_sha256']=digest
        probe.validate_inventory(base,candidate)
        for mutation in ('different_newmesh','lower4','marker'):
            bad=deepcopy(candidate)
            if mutation=='different_newmesh':bad['generated_assets'][0]['mesh_sha256']='f'*64
            elif mutation=='lower4':bad['generated_assets'][3]['mesh_sha256']='f'*64
            else:bad['generated_assets'][1]['reference_length_m']=.3
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):probe.validate_inventory(base,bad)

if __name__=='__main__':unittest.main()
