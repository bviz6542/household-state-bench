"""Focused synthetic FK/native-object doubles; no actual scene or model."""
import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
import uuid

from household_state_bench.geometry_inspection import identity,multiply,trs_matrix,transform
from household_state_bench.native_mesh_frames import native_rows,rigid_inverse
from household_state_bench.hygiene_provisional_layout import source_pose
from household_state_bench.hygiene_v2_garment_binding import (
    ASSET_IDS,GarmentBindingBlocked,fixed_segment_source_pose,prepare_native_garment,initial_stature_evidence)
from household_state_bench.hygiene_v2_motions import GARMENT_PARTS,NativeGarmentRepresentation
from household_state_bench.hygiene_v2_assets import definitions,read_glb_geometry
from household_state_bench.hygiene_assets import glb

ROOT=Path(__file__).resolve().parents[1]
def columns(rows):return [[rows[r][c] for r in range(4)] for c in range(4)]


def cpu_fixture_repo():
    """Seven tiny fresh hashed props, independent of ignored authored payloads.

    Only the tracked procedural definitions/writer are used. No full asset build,
    preview, download or existing payload is touched. Retained fixture folders
    are explicitly CPU synthetic evidence, never native scene artifacts.
    """
    repo=(ROOT/'build/hygiene-v2/cpu-boundary-temp'/('garment_repo_'+uuid.uuid4().hex)).resolve()
    repo.mkdir(parents=True,exist_ok=False);recipes=definitions();rows=[]
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    fields=('proximal_local_m','distal_local_m','reference_length_m','length_axis_local','front_axis_local')
    for key in ASSET_IDS.values():
        spec=recipes[key];folder=repo/'assets'/key;folder.mkdir(parents=True)
        mesh=folder/'mesh.glb';mesh.write_bytes(glb(spec['parts']))
        config=folder/'prop.object_config.json'
        config.write_text(json.dumps(dict(render_asset='mesh.glb',collision_asset='mesh.glb',scale=[1,1,1],
            up=[0,1,0],front=[0,0,1],mass=spec['mass_kg'],COM=[0,0,0])),encoding='utf-8')
        marker=folder/'source_markers.json'
        marker.write_text(json.dumps(dict(id=key,**{f:spec[f] for f in fields})),encoding='utf-8')
        unused,parts=read_glb_geometry(mesh);points=[p for vertices,unused_color in parts for p in vertices]
        rows.append(dict(id=key,root='repository',scale=[1,1,1],CPU_SYNTHETIC_NATIVE_DOUBLE_ONLY=True,
            mesh=mesh.relative_to(repo).as_posix(),mesh_sha256=sha(mesh),
            object_config=config.relative_to(repo).as_posix(),config_sha256=sha(config),
            source_markers=marker.relative_to(repo).as_posix(),source_markers_sha256=sha(marker),
            bounds_min_m=[min(p[i] for p in points) for i in range(3)],
            bounds_max_m=[max(p[i] for p in points) for i in range(3)],**{f:spec[f] for f in fields}))
    inventory=repo/'inventory.json'
    inventory.write_text(json.dumps(dict(stage='CPU_SYNTHETIC_TEST_FIXTURE_NOT_NATIVE',generated_assets=rows,
                                         native_Env_calls=0)),encoding='utf-8')
    return repo,inventory,rows


def fixture():
    fixture_root,inventory,asset_rows=cpu_fixture_repo()
    coords={'head':[0,1.7,0],'left_ankle':[-.1,.22,0],'right_ankle':[.1,.22,0],
        'left_eye_smplhf':[-.03,1.7,.1],'right_eye_smplhf':[.03,1.7,.1],
        'spine1':[0,1.,0],'neck':[0,1.36,0],
        'left_hip':[-.1,.9,0],'right_hip':[.1,.9,0],
        'left_shoulder':[-.2,1.4,0],'right_shoulder':[.2,1.4,0],
        'left_elbow':[-.2,1.18,0],'right_elbow':[.2,1.18,0],
        'left_knee':[-.1,.56,0],'right_knee':[.1,.56,0]}
    names=list(coords);native=SimpleNamespace(object_id=11)
    native.get_link_ids=lambda:list(range(len(names)))
    native.get_link_name=lambda i:names[i]
    native.link_object_ids={1000+i:i for i in range(len(names))}
    native.get_link_scene_node=lambda i:SimpleNamespace(absolute_transformation=lambda:columns(trs_matrix(coords[names[i]])))
    w=SimpleNamespace(repo=fixture_root,tick=0,actor=lambda uid:SimpleNamespace(sim_obj=native),
        sim=SimpleNamespace(get_world_time=lambda:0.),authored_sources={},frame_bindings={},
        hs=SimpleNamespace(physics=SimpleNamespace(MotionType=SimpleNamespace(KINEMATIC='KINEMATIC'))),
        items={str(i):SimpleNamespace(object_id=i) for i in range(1,10)})
    w.rows={r['id']:r for r in asset_rows};saved=[];spawned=[]
    w.write=lambda name,value:saved.append((name,copy.deepcopy(value)))
    M=trs_matrix([.1,.2,.3],[0,0,2**-.5,2**-.5])
    def spawn(key,target,rotation):
        row=w.rows[key];points=list(itertools.product(*zip(row['bounds_min_m'],row['bounds_max_m'])))
        A=source_pose(points,rotation,target);body=multiply(A,rigid_inverse(M))
        obj=SimpleNamespace(object_id=100+len(spawned),transformation=columns(body),collidable=True,motion_type='KINEMATIC')
        w.authored_sources[key]=A;w.frame_bindings[key]=dict(status='PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE',
            captured_template_scale=[1.,1.,1.],source_mesh_sha256=row['mesh_sha256'],provisional_body_from_source_rows=M)
        spawned.append(obj);return obj
    w.spawn_initial=spawn
    a=lambda *bones:dict(bones=list(bones))
    c=dict(kind='HYGIENE_V2_NATIVE_GARMENT_BINDING_V1',actor_uid=1,
        asset_inventory=dict(path=str(inventory),sha256=hashlib.sha256(inventory.read_bytes()).hexdigest()),
        upright_reference=dict(top_anchor=a('head'),bottom_anchor=a('left_ankle','right_ankle'),
            head_to_ankle_span_bounds_m=[1.2,1.9],maximum_lean_ratio=.1),
        front_reference=dict(tail_anchor=a('head'),tip_anchor=a('left_eye_smplhf','right_eye_smplhf')),parts={})
    for i,part in enumerate(GARMENT_PARTS):
        if part=='torso':bone='spine1';p=a('left_hip','right_hip');q=a('neck')
        else:
            side=part.split('_')[0]
            first,last=('shoulder','elbow') if part.endswith('upper_arm') else ('hip','knee') if part.endswith('thigh') else ('knee','ankle')
            bone=side+'_'+first;p=a(bone);q=a(side+'_'+last)
        c['parts'][part]=dict(asset_id=ASSET_IDS[part],bone=bone,proximal_anchor=p,distal_anchor=q,
            coverage_fraction_range=[.8,1.01],maximum_overrun_m=.01,front_standoff_m=.015,
            offscene_visual_bottom_center_world_m=[float(i),-1000.,0.],initial_source_rotation_xyzw=[0,0,0,1])
    return w,c,spawned,saved,native


class GarmentBindingBoundaryTests(unittest.TestCase):
    def test_rigid_marker_alignment_keeps_length_and_front_without_scaling(self):
        m=dict(proximal_local_m=[0,0,0],distal_local_m=[0,0,.22],reference_length_m=.22,
               length_axis_local=[0,0,1],front_axis_local=[0,1,0])
        r=fixed_segment_source_pose(m,[1,2,3],[1,1.78,3],[0,0,1],
            coverage_fraction_range=[.9,1.1],maximum_overrun_m=.01,front_standoff_m=.015)
        self.assertAlmostEqual(r['source_length_m'],.22)
        self.assertEqual(r['source_scale'],[1.,1.,1.])
        self.assertAlmostEqual(transform([0,0,.22],r['source_world_candidate'])[1],1.78)
        self.assertFalse(r['actual_worn_endpoint_fit_verified'])
        with self.assertRaisesRegex(GarmentBindingBlocked,'unsuitable'):
            fixed_segment_source_pose(m,[0,0,0],[0,.1,0],[0,0,1],
                coverage_fraction_range=[.9,1.1],maximum_overrun_m=.01,front_standoff_m=.015)

    def test_missing_bone_and_mismatched_source_bytes_block_before_spawning(self):
        w,c,spawned,unused,native=fixture();c['parts']['torso']['bone']='UNKNOWN'
        with self.assertRaisesRegex(GarmentBindingBlocked,'bone unavailable'):prepare_native_garment(w,c)
        self.assertFalse(spawned)
        w,c,spawned,unused,native=fixture();w.rows[ASSET_IDS['torso']]=dict(w.rows[ASSET_IDS['torso']],mesh_sha256='0'*64)
        with self.assertRaisesRegex(GarmentBindingBlocked,'World/inventory'):prepare_native_garment(w,c)
        self.assertFalse(spawned)

    def test_seven_offscene_objects_have_real_binding_shape_and_origin_correction(self):
        w,c,spawned,saved,native=fixture();prepared=prepare_native_garment(w,c)
        self.assertEqual(set(prepared.bindings),set(GARMENT_PARTS));self.assertEqual(len(spawned),7)
        garment=NativeGarmentRepresentation(w,prepared.bindings)
        self.assertFalse(garment.active);self.assertTrue(all(not o.collidable for o in spawned))
        self.assertFalse(prepared.report['dressing_ACK_executed'])
        self.assertEqual(len(prepared.readback_provider()),7)
        for row in prepared.report['created_parts']:
            body=multiply(row['bone_world'],row['bone_from_visual'])
            source=multiply(body,row['source_body_hypothesis'])
            self.assertLess(max(abs(source[r][s]-row['source_world_candidate'][r][s]) for r in range(4) for s in range(4)),1e-6)
            self.assertLess(row['actual_world'][1][3],-999.)
        with self.assertRaisesRegex(GarmentBindingBlocked,'duplicate preload'):prepare_native_garment(w,c)

    def test_unknown_front_or_changed_avatar_blocks_instead_of_attaching(self):
        w,c,spawned,unused,native=fixture()
        c['front_reference']['tip_anchor']=c['front_reference']['tail_anchor']
        with self.assertRaisesRegex(GarmentBindingBlocked,'degenerate'):prepare_native_garment(w,c)
        self.assertFalse(spawned)
        w,c,spawned,unused,native=fixture();prepared=prepare_native_garment(w,c)
        w.actor=lambda uid:SimpleNamespace(sim_obj=SimpleNamespace(object_id=999))
        with self.assertRaisesRegex(GarmentBindingBlocked,'avatar identity changed'):prepared.readback_provider()

    def test_rejected_initial_lean_preserves_actual_bone_fk_and_fixed_limits_before_raise(self):
        w,c,spawned,saved,native=fixture()
        original=native.get_link_scene_node
        names={native.get_link_name(i):i for i in native.get_link_ids()}
        def leaning(index):
            if index==names['head']:
                return SimpleNamespace(absolute_transformation=lambda:columns(trs_matrix([.25,1.7,0.])))
            return original(index)
        native.get_link_scene_node=leaning
        with self.assertRaisesRegex(GarmentBindingBlocked,'not declared upright'):prepare_native_garment(w,c)
        rows=[r for name,r in saved if name=='garment_binding_stature_preflight.json']
        self.assertEqual(len(rows),1);row=rows[0]
        self.assertEqual(row['stature_top']['world_m'],[.25,1.7,0.])
        self.assertGreater(row['measured_lean_ratio'],.1)
        self.assertEqual(row['declared_maximum_lean_ratio'],.1)
        self.assertFalse(row['avatar_pose_changed_by_garment_binding']);self.assertFalse(spawned)

    def test_new_initial_bind_criterion_accepts_natural_neutral_but_not_lying_sitting_or_excess_lean(self):
        spec=json.loads((ROOT/'benchmark/scenarios/after_work_hygiene_v2/garment_authoring_v2.json').read_text(encoding='utf-8'))
        bounds=spec['upright_reference'];self.assertAlmostEqual(bounds['maximum_lean_ratio'],math.tan(math.radians(10)),places=15)
        natural=initial_stature_evidence([.0523610115,1.3809955269,-.1758284569],[0.,0.,0.],bounds)
        self.assertTrue(natural['within_declared_vertical_span']);self.assertTrue(natural['within_declared_initial_lean'])
        old=initial_stature_evidence([.0523610115,1.3809955269,-.1758284569],[0.,0.,0.],dict(bounds,maximum_lean_ratio=.1))
        self.assertFalse(old['within_declared_initial_lean'])
        for name,point in [('lying',[1.38,.1,0.]),('sitting',[0.,.8,0.]),('too_tall',[0.,2.1,0.])]:
            with self.subTest(posture=name):self.assertFalse(initial_stature_evidence(point,[0.,0.,0.],bounds)['within_declared_vertical_span'])
        self.assertFalse(initial_stature_evidence([.5,1.38,0.],[0.,0.,0.],bounds)['within_declared_initial_lean'])
        self.assertEqual(natural['scope'],'INITIAL_GARMENT_BIND_ONLY_NOT_CARE_BED_FLOOR_OR_REACH_VALIDATION')


if __name__=='__main__':unittest.main()
