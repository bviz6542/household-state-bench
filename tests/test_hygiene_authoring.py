import ast
import hashlib
import gzip
import json
from pathlib import Path
import struct
import contextlib
import shutil
import uuid
import unittest
from household_state_bench.hygiene_assets import definitions, glb
from household_state_bench.hygiene_plan import validate, REQUIRED_SOURCES


@contextlib.contextmanager
def workspace_fixture():
    # Avoid Windows' restricted Temp-directory ACL in the managed runtime.
    parent=Path(__file__).resolve().parents[1]/'build'
    parent.mkdir(exist_ok=True)
    folder=parent/('hygiene_test_'+uuid.uuid4().hex)
    folder.mkdir()
    try:yield str(folder)
    finally:
        if folder.resolve().parent!=parent.resolve():raise RuntimeError('Fixture cleanup outside workspace')
        shutil.rmtree(folder)


class AuthoringTests(unittest.TestCase):
    def test_functional_tools_have_explicit_grip_and_tip(self):
        shapes=definitions()
        self.assertEqual(len(shapes),9)
        for item in ('toothbrush','toothpaste','face_cleanser','moisturizer'):
            parts,grip,tip=shapes[item]
            self.assertEqual(len(grip),3);self.assertEqual(len(tip),3)
            self.assertNotEqual(grip,tip)
            self.assertGreater(len(parts),1)
    def test_actual_glb_geometry_accessor_and_buffer_closure(self):
        raw=glb(definitions()['toothbrush'][0]);magic,version,total=struct.unpack('<III',raw[:12])
        self.assertEqual((magic,version,total),(0x46546c67,2,len(raw)))
        length,kind=struct.unpack('<II',raw[12:20]);doc=json.loads(raw[20:20+length])
        self.assertEqual(kind,0x4e4f534a)
        for view in doc['bufferViews']:
            self.assertLessEqual(view['byteOffset']+view['byteLength'],doc['buffers'][0]['byteLength'])
        positions=[a for a in doc['accessors'] if 'min' in a]
        self.assertAlmostEqual(max(a['max'][2] for a in positions)-min(a['min'][2] for a in positions),.184,places=3)
    def test_new_sources_python39_grammar_and_native_import_delayed(self):
        repo=Path(__file__).resolve().parents[1]
        for rel in REQUIRED_SOURCES:
            if 'hygiene' not in rel or not rel.endswith('.py'):continue
            tree=ast.parse((repo/rel).read_text(encoding='utf-8'),feature_version=(3,9))
            for node in tree.body:
                if isinstance(node,(ast.Import,ast.ImportFrom)):
                    name=getattr(node,'module','') or ' '.join(a.name for a in getattr(node,'names',[]))
                    self.assertFalse(any(s in name for s in ('habitat_sim','magnum','torch','pickle')))
    def fixture(self,folder):
        repo=Path(folder);pins={}
        for rel in REQUIRED_SOURCES:
            path=repo/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('pinned')
            pins[rel]=hashlib.sha256(path.read_bytes()).hexdigest()
        for name,value in [('runtime',{}),('layout',{'stage':'REVIEWED_LAYOUT_CANDIDATE'}),
              ('seed_inventory',{'status':'UNUSED_SEED_CONFIRMED','candidate_seed':999,'local_scope_completed':True,'remote_scope_completed':True})]:
            (repo/(name+'.json')).write_text(json.dumps(value))
        plan=dict(kind='hygiene_single_native_probe',review_status='PASS',mode='layout',seed=999,physical_gpu=0,
                  gpu_uuid='GPU-87736b57-143b-db07-62c0-3ab60b4165d8',source_sha256=pins,output=str(repo/'fresh'))
        for name in ('runtime','layout','seed_inventory'):
            path=repo/(name+'.json');plan[name]=str(path);plan[name+'_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        # Synthetic CPU documents exercise linkage validation, not an actual SDK
        # import/exit. Loaded-module matching is tested in test_native_mesh_frames.
        from test_native_mesh_frames import descriptor_documents
        metadata,launch=descriptor_documents()
        for name,value in [('mesh_frame_api_metadata',metadata),('mesh_frame_api_launch',launch)]:
            path=repo/(name+'.json');path.write_text(json.dumps(value));plan[name]=str(path)
            plan[name+'_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        return repo,plan
    def test_source_closure_hole_fails_before_native(self):
        with workspace_fixture() as folder:
            repo,p=self.fixture(folder);p['source_sha256'].pop(REQUIRED_SOURCES[0])
            path=repo/'plan.json';path.write_text(json.dumps(p))
            with self.assertRaisesRegex(ValueError,'closure'):validate(repo,path,hashlib.sha256(path.read_bytes()).hexdigest())
    def test_existing_output_and_consumed_seed_are_blocked(self):
        with workspace_fixture() as folder:
            repo,p=self.fixture(folder);(repo/'fresh').mkdir()
            path=repo/'plan.json';path.write_text(json.dumps(p))
            with self.assertRaises(FileExistsError):validate(repo,path,hashlib.sha256(path.read_bytes()).hexdigest())
            (repo/'fresh').rmdir();seed=Path(p['seed_inventory']);data=json.loads(seed.read_bytes());data['consumed_seeds']=[999]
            seed.write_text(json.dumps(data));p['seed_inventory_sha256']=hashlib.sha256(seed.read_bytes()).hexdigest();path.write_text(json.dumps(p))
            with self.assertRaisesRegex(ValueError,'Consumed'):validate(repo,path,hashlib.sha256(path.read_bytes()).hexdigest())
    def test_sdk_metadata_requires_exact_raw_parent_exit_file(self):
        with workspace_fixture() as folder:
            repo,p=self.fixture(folder);launch=Path(p['mesh_frame_api_launch'])
            value=json.loads(launch.read_text());value['actual_returncode']=1;launch.write_text(json.dumps(value))
            path=repo/'plan.json';path.write_text(json.dumps(p))
            with self.assertRaisesRegex(ValueError,'raw-file pin'):validate(repo,path,hashlib.sha256(path.read_bytes()).hexdigest())
            p['mesh_frame_api_launch_sha256']=hashlib.sha256(launch.read_bytes()).hexdigest();path.write_text(json.dumps(p))
            with self.assertRaisesRegex(ValueError,'Actual parent'):validate(repo,path,hashlib.sha256(path.read_bytes()).hexdigest())
    def test_external_bytes_frozen_before_native_initialization(self):
        with workspace_fixture() as folder:
            repo,p=self.fixture(folder);data=repo/'native_data';data.mkdir()
            dataset=data/'source.json.gz'
            with gzip.open(dataset,'wt') as f:json.dump({'episodes':[{'episode_id':'9502','scene_dataset_config':'house.json'}]},f)
            for name in ('human.urdf','motion.pkl','house.json','cup.glb','cup_collision.glb','cup.json'):
                (data/name).write_text('CPU byte-integrity fixture, never native-loaded')
            (data/'cup.json').write_text(json.dumps(dict(render_asset='cup.glb',collision_asset='cup_collision.glb')))
            runtime=dict(dataset=str(dataset),humanoid_urdf=str(data/'human.urdf'),humanoid_motion=str(data/'motion.pkl'),
                         scenes_dir=str(data),upstream_handoff_root=str(data))
            Path(p['runtime']).write_text(json.dumps(runtime));p['runtime_sha256']=hashlib.sha256(Path(p['runtime']).read_bytes()).hexdigest()
            Path(p['layout']).write_text(json.dumps(dict(stage='REVIEWED_LAYOUT_CANDIDATE',source_episode_id='9502')))
            p['layout_sha256']=hashlib.sha256(Path(p['layout']).read_bytes()).hexdigest()
            row=dict(id='rinse_cup',root='upstream_handoff',mesh='cup.glb',object_config='cup.json',collision_mesh='cup_collision.glb')
            for key,dkey in [('mesh','mesh_sha256'),('object_config','config_sha256'),('collision_mesh','collision_sha256')]:
                row[dkey]=hashlib.sha256((data/row[key]).read_bytes()).hexdigest()
            manifest=repo/'assets/after_work_hygiene_v1.json';manifest.write_text(json.dumps(dict(assets=[row])))
            p['source_sha256']['assets/after_work_hygiene_v1.json']=hashlib.sha256(manifest.read_bytes()).hexdigest()
            p['runtime_file_sha256']={str(path.resolve()):hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (dataset,data/'human.urdf',data/'motion.pkl',data/'house.json')}
            path=repo/'plan.json'
            def call():
                path.write_text(json.dumps(p));return validate(repo,path,hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(call()['seed'],999)
            digest=p['runtime_file_sha256'].pop(str((data/'motion.pkl').resolve()))
            with self.assertRaisesRegex(ValueError,'motion'):call()
            p['runtime_file_sha256'][str((data/'motion.pkl').resolve())]=digest
            (data/'cup_collision.glb').write_text('modified collision bytes')
            with self.assertRaisesRegex(ValueError,'asset bytes'):call()


if __name__=='__main__':unittest.main()
