"""New CPU-only frame/status doubles; no Habitat/GL/native constructor imports."""
import ast
import contextlib
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
from types import ModuleType,SimpleNamespace
import unittest
import uuid

from household_state_bench.geometry_inspection import identity,inspect_mesh,multiply,transform
from household_state_bench.hygiene_assets import box,glb
from household_state_bench import native_mesh_frames as frames


class Matrix:
    def __init__(self,rows):self.rows=rows
    def __getitem__(self,col):return [row[col] for row in self.rows]


def rotation(angle,translation=(0,0,0)):
    c,s=math.cos(angle),math.sin(angle)
    return [[c,0,s,translation[0]],[0,1,0,translation[1]],[-s,0,c,translation[2]],[0,0,0,1]]


def box_range(lo,hi):return SimpleNamespace(min=list(lo),max=list(hi),is_empty=False)
def empty_range():return SimpleNamespace(min=[math.inf]*3,max=[-math.inf]*3,is_empty=True)


class Node:
    __module__=frames.MODULES[2]
    def __init__(self,world,mesh,cumulative=None,parent=None):
        self.absolute_transformation=Matrix(world);self.mesh_bb=mesh
        self.cumulative_bb=cumulative or mesh;self.parent=parent;self.type='EMPTY_OR_OBJECT';self.id=0


def descriptor_documents(files=None):
    docs={k:dict(available=True,docstring='') for k in frames.FIELDS}
    docs['mesh_bb']['docstring']='The axis aligned bounding box of the mesh drawables attached to this node.'
    docs['cumulative_bb']['docstring']='The approximate axis aligned bounding box of the SceneGraph sub-tree rooted at this node.'
    metadata=dict(status='NATIVE39_DESCRIPTOR_METADATA_COLLECTED',module_version='0.3.3',source_sha256=frames.PROBE_SOURCE,
        pid=41,CUDA_VISIBLE_DEVICES='',PYTHONPATH=None,PYTHONHOME=None,python='3.9.23 CPU_DOUBLE',
        LD_LIBRARY_PATH='native_only',executable='/fixture/python',descriptor_availability=docs,
        scene_node_class_module=frames.MODULES[2],FRAME_BOUND=False,anchor_ready=False,
        module_files=files or {n:dict(available=True,path='/fixture/'+n,sha256='a'*64) for n in frames.MODULES})
    launch=dict(kind='one_cpu_native39_descriptor_metadata_launch',source_sha256=frames.PROBE_SOURCE,pid=41,
        review_sha256=frames.PROBE_REVIEW,
        actual_returncode=0,owned_pid_absent=True,CUDA_VISIBLE_DEVICES='',native_executable='/fixture/python',
        LD_string='native_only',LD_string_sha256=hashlib.sha256(b'native_only').hexdigest())
    return metadata,launch


class MeshFrames(unittest.TestCase):
    def setUp(self):self.raw=glb([box((0,.025,0),(.04,.05,.10),(1,1,1,1))])
    def obj(self,m=None,root_map=None):
        m=m or rotation(math.pi/2,(.3,-.1,.2));body=rotation(.4,(1,2,3));root_map=root_map or identity()
        root_from_body=frames.rigid_inverse(root_map)
        rawbounds=inspect_mesh(self.raw,'.glb');mapped=inspect_mesh(self.raw,'.glb',transform_matrix=multiply(root_from_body,m))
        root=Node(multiply(body,root_map),empty_range(),box_range(mapped['bounds_min'],mapped['bounds_max']))
        structural=Node(multiply(body,root_map),empty_range(),parent=root)
        render=Node(multiply(body,m),box_range(rawbounds['bounds_min'],rawbounds['bounds_max']),parent=structural)
        return SimpleNamespace(object_id=77,transformation=Matrix(body),root_scene_node=root,visual_scene_nodes=[root,structural,render])
    def measure(self,obj=None,anchors=None):
        return frames.measure_native_mesh_frame(obj or self.obj(),self.raw,anchors=anchors,
            template_attributes={'scale':[1,1,1]})
    def test_structural_prefix_retained_without_all_node_equality_or_rotation_guess(self):
        result=self.measure(anchors={'tip':[0,.025,.049]})
        self.assertEqual(result['status'],'UNIQUE_BOUNDS_CONSISTENT_CANDIDATE');self.assertTrue(result['candidate_anchor_ready'])
        self.assertFalse(result['FRAME_BOUND']);self.assertFalse(result['native_authority']);self.assertFalse(result['anchor_ready'])
        self.assertEqual(result['structural_node_indices'],[0,1]);self.assertEqual(result['geometry_node_indices'],[2])
        self.assertEqual(len(result['candidates']),2)
        expected=transform([0,.025,.049],rotation(math.pi/2,(.3,-.1,.2)))
        for a,b in zip(result['candidate_anchors']['tip']['measured_body_point_m'],expected):self.assertAlmostEqual(a,b)
        with self.assertRaisesRegex(ValueError,'FRAME_BOUND'):frames.bound_anchor(result,'tip')
        self.assertFalse(result['physical_contact_validated'])
    def test_unique_bounds_without_actual_sdk_proof_is_not_actionable(self):
        result=self.measure(anchors={'tip':[0,.025,0]})
        self.assertEqual(result['status'],'UNIQUE_BOUNDS_CONSISTENT_CANDIDATE');self.assertFalse(result['FRAME_BOUND'])
        with self.assertRaisesRegex(ValueError,'FRAME_BOUND'):frames.bound_anchor(result,'tip')
    def test_sdk_namespace_fake_and_injected_tokens_cannot_mint_authority(self):
        obj=self.obj();self.assertEqual(type(obj.visual_scene_nodes[-1]).__module__,frames.MODULES[2])
        result=self.measure(obj,anchors={'tip':[0,.025,0]})
        self.assertTrue(result['candidate_consistency_verified']);self.assertFalse(frames.is_live_frame_binding(result))
        with self.assertRaises(ValueError):frames._VerifiedDescriptorBinding({'CPU_DOUBLE':True},frames.MODULES[2])
        caller_constructed=frames._VerifiedDescriptorBinding({'CPU_DOUBLE':True},frames.MODULES[2],_seal=frames._LIVE_SEAL)
        with self.assertRaises(TypeError):caller_constructed.node_class=Node
        for injected in ({'records':{}},SimpleNamespace(records={},class_module=frames.MODULES[2]),object.__new__(frames._VerifiedDescriptorBinding),caller_constructed):
            result=frames.measure_native_mesh_frame(obj,self.raw,template_attributes={'scale':[1,1,1]},descriptor_binding=injected)
            self.assertEqual(result['status'],'API_METADATA_UNSUPPORTED');self.assertFalse(result['FRAME_BOUND'])
        forged=dict(status='FRAME_BOUND',FRAME_BOUND=True,anchor_ready=True,anchors={'tip':dict(inside_native_visual_aabb=True,measured_body_point_m=[0,0,0])})
        with self.assertRaises(ValueError):frames.bound_anchor(forged,'tip')
        forged_typed=dict.__new__(frames._LiveFrameBinding);forged_typed.update(forged)
        with self.assertRaises(TypeError):forged_typed._live_sdk_binding=caller_constructed
        self.assertIs(frames.weakref.ref(forged_typed)(),forged_typed)
        with self.assertRaises(ValueError):frames.bound_anchor(forged_typed,'tip')
    def test_parsed_observation_cannot_promote_even_with_injected_live_flags(self):
        observation=frames.collect_native_mesh_observation(self.obj())
        observation.update(collection_mode='LIVE_SDK_CLASS_DESCRIPTOR_BOUND',native_authority=True,FRAME_BOUND=True)
        result=frames.evaluate_native_mesh_observation(observation,self.raw,anchors={'tip':[0,.025,0]},template_attributes={'scale':[1,1,1]})
        self.assertTrue(result['candidate_consistency_verified']);self.assertTrue(result['candidate_anchor_ready'])
        self.assertFalse(result['FRAME_BOUND']);self.assertFalse(result['anchor_ready']);self.assertFalse(result['native_authority'])
        with self.assertRaises(TypeError):frames.evaluate_native_mesh_observation(observation,self.raw,descriptor_binding=object())
    def test_missing_live_mesh_range_and_root_metadata_are_api_failures(self):
        obj=self.obj();del obj.visual_scene_nodes[1].mesh_bb
        self.assertEqual(self.measure(obj)['status'],'API_METADATA_UNSUPPORTED')
        obj.root_scene_node.cumulative_bb.max[0]+=.02
        result=self.measure(obj);self.assertEqual(result['status'],'API_METADATA_UNSUPPORTED')
        self.assertEqual(result['bounds_consistent_candidate_count'],0)
        obj=self.obj();del obj.root_scene_node.absolute_transformation
        self.assertEqual(self.measure(obj)['status'],'API_METADATA_UNSUPPORTED')
    def test_ambiguous_symmetric_bounds_never_pick_first_or_minimum_error(self):
        self.raw=glb([box((0,0,0),(.1,.1,.1),(1,1,1,1))])
        result=self.measure(self.obj(m=rotation(math.pi/2)))
        self.assertEqual(result['status'],'AMBIGUOUS_NATIVE_M');self.assertEqual(result['bounds_consistent_candidate_count'],2)
    def test_valid_comparisons_with_zero_match_keep_geometric_failure(self):
        obj=self.obj();obj.root_scene_node.cumulative_bb.max[0]+=.02
        result=self.measure(obj);self.assertEqual(result['status'],'NO_BOUNDS_CONSISTENT_M')
        self.assertEqual(result['bounds_consistent_candidate_count'],0);self.assertTrue(result['candidates'])
    def test_nonrigid_and_nonfinite_nodes_not_ignored_or_normalized(self):
        obj=self.obj();m=identity();m[0][0]=2
        obj.visual_scene_nodes[1].absolute_transformation=Matrix(multiply(rotation(.4,(1,2,3)),m))
        result=self.measure(obj);self.assertEqual(result['status'],'API_METADATA_UNSUPPORTED')
        self.assertEqual(len(result['rejected_candidates']),1)
        obj=self.obj();obj.visual_scene_nodes[1].absolute_transformation.rows[0][0]=math.nan
        result=self.measure(obj);json.dumps(result,allow_nan=False)
        self.assertFalse(result['FRAME_BOUND']);self.assertTrue(result['rejected_candidates'])
    def test_confirmed_drawable_frame_contradiction_is_not_optional(self):
        obj=self.obj();extra=copy.copy(obj.visual_scene_nodes[2]);other=rotation(math.pi/2,(.35,-.1,.2))
        extra.absolute_transformation=Matrix(multiply(rotation(.4,(1,2,3)),other));obj.visual_scene_nodes.append(extra)
        result=self.measure(obj);self.assertEqual(result['status'],'UNSUPPORTED_DRAWABLE_FRAME_BINDING')
        self.assertEqual(result['geometry_node_indices'],[2,3])
    def test_actual_drawable_aggregate_must_agree_with_native_root(self):
        obj=self.obj();obj.visual_scene_nodes[2].mesh_bb.max[0]-=.01
        result=self.measure(obj);self.assertEqual(result['status'],'UNSUPPORTED_DRAWABLE_FRAME_BINDING')
        self.assertGreater(result['aggregate_vs_root_max_error_m'],.002)
    def test_missing_empty_state_or_wrong_ownership_refuses(self):
        obj=self.obj();del obj.visual_scene_nodes[1].mesh_bb.is_empty
        self.assertEqual(self.measure(obj)['status'],'API_METADATA_UNSUPPORTED')
        obj=self.obj();obj.visual_scene_nodes[2].parent=None
        self.assertEqual(self.measure(obj)['status'],'API_METADATA_UNSUPPORTED')
        obj=self.obj();del obj.root_scene_node.parent
        self.assertEqual(self.measure(obj)['status'],'API_METADATA_UNSUPPORTED')
    def test_measured_nonidentity_root_body_map_is_used(self):
        root_map=rotation(.2,(.15,.02,-.1));m=multiply(root_map,rotation(math.pi/2,(.3,-.1,.2)))
        result=self.measure(self.obj(m,root_map),anchors={'grip':[0,.025,0]})
        self.assertEqual(result['status'],'UNIQUE_BOUNDS_CONSISTENT_CANDIDATE')
        self.assertTrue(result['candidate_consistency_verified'])
        for a,b in zip(result['candidate_anchors']['grip']['measured_body_point_m'],transform([0,.025,0],m)):self.assertAlmostEqual(a,b)
        self.assertNotEqual(result['body_from_root_rows'],identity())
    def test_unsupported_source_and_invalid_anchor_do_not_enable_action(self):
        raw=self.raw;n=struct.unpack_from('<I',raw,12)[0];doc=json.loads(raw[20:20+n]);doc['nodes'][0]['translation']=[.1,0,0]
        text=json.dumps(doc).encode();text+=b' '*(-len(text)%4);tail=raw[20+n:]
        self.raw=struct.pack('<4sII',b'glTF',2,20+len(text)+len(tail))+struct.pack('<II',len(text),0x4e4f534a)+text+tail
        result=self.measure();self.assertEqual(result['status'],'API_METADATA_UNSUPPORTED')
        self.raw=raw;result=self.measure(anchors={'tip':[0,1,0]})
        self.assertEqual(result['status'],'UNIQUE_BOUNDS_CONSISTENT_CANDIDATE');self.assertFalse(result['candidate_anchor_ready'])
        with self.assertRaises(ValueError):frames.bound_anchor(result,'tip')
    def test_static_python39_source_no_native_imports(self):
        path=Path(frames.__file__);tree=ast.parse(path.read_text(),feature_version=(3,9))
        for node in tree.body:
            if isinstance(node,(ast.Import,ast.ImportFrom)):
                text=getattr(node,'module','') or ' '.join(a.name for a in getattr(node,'names',[]))
                self.assertFalse(any(x in text for x in ('habitat_sim','magnum','torch')))


class DescriptorProof(unittest.TestCase):
    def test_required_descriptor_replacement_breaks_identity_contract(self):
        class CpuClass:
            @property
            def mesh_bb(self):return 'CPU_DOUBLE'
            cumulative_bb=mesh_bb;parent=mesh_bb;type=mesh_bb
            def absolute_transformation(self):return 'CPU_DOUBLE'
        CpuClass.__module__=frames.MODULES[2]
        snapshot=frames._descriptor_snapshot(CpuClass,frames.FIELDS)
        self.assertTrue(frames._descriptors_unchanged(CpuClass,snapshot))
        self.assertFalse(frames._native_getter(snapshot['mesh_bb']))
        CpuClass.mesh_bb=property(lambda self:'REPLACED_BUT_FILE_BYTES_UNCHANGED')
        self.assertFalse(frames._descriptors_unchanged(CpuClass,snapshot))
        self.assertFalse(frames._live_authority(SimpleNamespace(node_class=CpuClass,node_descriptors=snapshot)))
    def test_parent_actual_exit_pid_source_and_descriptor_links_are_mandatory(self):
        metadata,launch=descriptor_documents();self.assertTrue(frames.validate_descriptor_documents(metadata,launch))
        for key,value in [('actual_returncode',1),('owned_pid_absent',False),('pid',42),('source_sha256','b'*64),('review_sha256','c'*64)]:
            changed=dict(launch,**{key:value})
            with self.assertRaises(ValueError):frames.validate_descriptor_documents(metadata,changed)
        metadata['descriptor_availability']['mesh_bb']['available']=False
        with self.assertRaises(ValueError):frames.validate_descriptor_documents(metadata,launch)
    def test_loaded_module_file_version_and_bytes_must_match(self):
        parent=Path(__file__).resolve().parents[1]/'build';parent.mkdir(exist_ok=True);folder=parent/('frame_proof_'+uuid.uuid4().hex);folder.mkdir()
        try:
            files={};cache={}
            for i,name in enumerate(frames.MODULES):
                path=folder/str(i);path.write_bytes(('CPU_MODULE_'+name).encode());module=ModuleType(name);module.__file__=str(path)
                files[name]=dict(available=True,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest());cache[name]=module
            cache['habitat_sim'].__version__='0.3.3';metadata,launch=descriptor_documents(files)
            proof=frames.check_loaded_descriptor_inputs(metadata,launch,module_cache=cache,runtime_version=(3,9))
            self.assertEqual(set(proof['records']),set(frames.MODULES));self.assertFalse(proof['native_authority'])
            self.assertFalse(frames._live_authority(proof))
            with self.assertRaisesRegex(ValueError,'native3.9'):frames.check_loaded_descriptor_inputs(metadata,launch,module_cache=cache,runtime_version=(3,12))
            cache['habitat_sim'].__version__='CHANGED'
            with self.assertRaisesRegex(ValueError,'version changed'):frames.check_loaded_descriptor_inputs(metadata,launch,module_cache=cache,runtime_version=(3,9))
            cache['habitat_sim'].__version__='0.3.3';cache[frames.MODULES[-1]].__file__=str(folder/'wrong-path')
            with self.assertRaisesRegex(ValueError,'path changed'):frames.check_loaded_descriptor_inputs(metadata,launch,module_cache=cache,runtime_version=(3,9))
            cache[frames.MODULES[-1]].__file__=str(path)
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'bytes changed'):frames.check_loaded_descriptor_inputs(metadata,launch,module_cache=cache,runtime_version=(3,9))
        finally:shutil.rmtree(folder)


if __name__=='__main__':unittest.main()
