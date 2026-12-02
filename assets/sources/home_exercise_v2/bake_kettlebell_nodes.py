"""Bake the preserved kettle's rigid scene nodes into a separate v2 payload.

This retains its exact scene geometry/materials/scale. It does not alter an
observed native pose or relax the identity-node-only operational mapper.
"""
from pathlib import Path
import copy
import hashlib
import json
import math
import shutil
import struct

ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/'assets/sources/home_exercise_v2'
OLD=ROOT/'assets/payloads/home_exercise_v2/objects/kettlebell'
NEW=ROOT/'assets/payloads/home_exercise_v2/objects/kettlebell_baked'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def ident():return [[float(i==j)for j in range(4)]for i in range(4)]
def matmul(a,b):return [[sum(a[i][k]*b[k][j]for k in range(4))for j in range(4)]for i in range(4)]
def point(m,p):return [sum(m[i][j]*p[j]for j in range(3))+m[i][3]for i in range(3)]
def vector(m,p):return [sum(m[i][j]*p[j]for j in range(3))for i in range(3)]
def save(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def node_matrix(node):
    if 'matrix'in node:
        a=node['matrix'];assert len(a)==16
        m=[[float(a[c*4+r])for c in range(4)]for r in range(4)]
    else:
        # The exact preserved resource contains only identity TRS on its root.
        assert node.get('translation',[0,0,0])==[0,0,0]
        assert node.get('rotation',[0,0,0,1])==[0,0,0,1]
        assert node.get('scale',[1,1,1])==[1,1,1]
        m=ident()
    assert all(math.isfinite(x)for row in m for x in row)
    r=[row[:3]for row in m[:3]]
    assert max(abs(sum(r[k][i]*r[k][j]for k in range(3))-float(i==j))for i in range(3)for j in range(3))<1e-7
    det=r[0][0]*(r[1][1]*r[2][2]-r[1][2]*r[2][1])-r[0][1]*(r[1][0]*r[2][2]-r[1][2]*r[2][0])+r[0][2]*(r[1][0]*r[2][1]-r[1][1]*r[2][0])
    assert abs(det-1)<1e-7 and m[3]==[0,0,0,1]
    return m


def main():
    assert not NEW.exists(),'Preserve existing baked version; no overwrite/retry'
    manifest_path=ROOT/'assets/home_exercise_v2.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    row=next(x for x in manifest['assets']if x['id']=='kettlebell')
    assert ROOT/row['mesh']==OLD/'mesh.glb'and sha(OLD/'mesh.glb')==row['mesh_sha256']
    raw=(OLD/'mesh.glb').read_bytes();magic,version,total=struct.unpack_from('<III',raw)
    assert magic==0x46546c67 and version==2 and total==len(raw)
    size,kind=struct.unpack_from('<II',raw,12);assert kind==0x4e4f534a
    doc=json.loads(raw[20:20+size]);binsize,binkind=struct.unpack_from('<II',raw,20+size)
    assert binkind==0x004e4942 and 28+size+binsize==len(raw)
    binary=bytearray(raw[28+size:]);before=copy.deepcopy(doc)
    assert len(doc['buffers'])==1 and 'uri'not in doc['buffers'][0]
    assert not doc.get('animations')and not doc.get('skins')
    worlds={};mesh_instances={}
    def visit(index,parent):
        assert index not in worlds
        node=doc['nodes'][index];worlds[index]=matmul(parent,node_matrix(node))
        if 'mesh'in node:mesh_instances.setdefault(node['mesh'],[]).append(index)
        for child in node.get('children',[]):visit(child,worlds[index])
    for root in doc['scenes'][doc.get('scene',0)]['nodes']:visit(root,ident())
    assert len(worlds)==len(doc['nodes'])and len(mesh_instances)==1
    assert all(len(v)==1 for v in mesh_instances.values())
    original_world_points=[];baked_points=[];normal_error=0.;position_error=0.;processed=set()
    source_transform=worlds[next(iter(mesh_instances.values()))[0]]
    for mesh_index,instances in mesh_instances.items():
        transform=worlds[instances[0]]
        for primitive in doc['meshes'][mesh_index]['primitives']:
            assert not primitive.get('targets')and 'KHR_draco_mesh_compression'not in primitive.get('extensions',{})
            for attribute in ('POSITION','NORMAL','TANGENT'):
                if attribute not in primitive['attributes']:continue
                ai=primitive['attributes'][attribute]
                if ai in processed:continue
                processed.add(ai);accessor=doc['accessors'][ai];view=doc['bufferViews'][accessor['bufferView']]
                components=4 if attribute=='TANGENT'else 3
                assert accessor['componentType']==5126 and accessor['type']==('VEC4'if components==4 else'VEC3')
                assert not accessor.get('sparse')and view.get('buffer',0)==0
                stride=view.get('byteStride',components*4);offset=view.get('byteOffset',0)+accessor.get('byteOffset',0)
                values=[]
                for i in range(accessor['count']):
                    pos=offset+i*stride;old=struct.unpack_from('<'+'f'*components,binary,pos)
                    ideal=point(transform,old[:3])if attribute=='POSITION'else vector(transform,old[:3])
                    assert all(math.isfinite(x)for x in ideal)
                    packed=struct.pack('<'+'f'*components,*(ideal+list(old[3:])))
                    actual=struct.unpack('<'+'f'*components,packed);binary[pos:pos+components*4]=packed;values.append(actual)
                    error=max(abs(actual[j]-ideal[j])for j in range(3))
                    if attribute=='POSITION':
                        position_error=max(position_error,error);original_world_points.append(ideal);baked_points.append(actual[:3])
                    else:normal_error=max(normal_error,error)
                if attribute=='POSITION':accessor.update(min=[min(p[j]for p in values)for j in range(3)],max=[max(p[j]for p in values)for j in range(3)])
    assert position_error<=2e-7 and normal_error<=2e-7
    oldbounds=[[min(p[j]for p in original_world_points)for j in range(3)],[max(p[j]for p in original_world_points)for j in range(3)]]
    newbounds=[[min(p[j]for p in baked_points)for j in range(3)],[max(p[j]for p in baked_points)for j in range(3)]]
    bounds_error=max(abs(oldbounds[i][j]-newbounds[i][j])for i in range(2)for j in range(3));assert bounds_error<=2e-7
    for node in doc['nodes']:
        for field in('matrix','translation','rotation','scale'):node.pop(field,None)
    doc['asset']['generator']=doc['asset'].get('generator','')+'; exercise-v2 rigid-node baking, original scene equivalent'
    text=json.dumps(doc,separators=(',',':')).encode();text+=b' '*(-len(text)%4)
    NEW.mkdir(parents=True,exist_ok=False)
    (NEW/'mesh.glb').write_bytes(struct.pack('<III',0x46546c67,2,12+8+len(text)+8+len(binary))
        +struct.pack('<II',len(text),0x4e4f534a)+text+struct.pack('<II',len(binary),0x004e4942)+binary)
    shutil.copyfile(OLD/'kettlebell.object_config.json',NEW/'kettlebell_baked.object_config.json')
    assert sha(OLD/'kettlebell.object_config.json')==sha(NEW/'kettlebell_baked.object_config.json')
    # Original raw-accessor handle hints follow the same scene-node transform.
    # Native semantic grip and hand fit remain separate unresolved evidence.
    raw_grip=[0,.231,0];baked_grip=point(source_transform,raw_grip)
    oldmanifest=manifest_path.read_bytes();(SOURCE/'asset_manifest_before_kettle_bake.json').write_bytes(oldmanifest)
    oldrow=copy.deepcopy(row)
    row.update(mesh='assets/payloads/home_exercise_v2/objects/kettlebell_baked/mesh.glb',
        collision_asset='assets/payloads/home_exercise_v2/objects/kettlebell_baked/mesh.glb',
        object_config='assets/payloads/home_exercise_v2/objects/kettlebell_baked/kettlebell_baked.object_config.json',
        mesh_sha256=sha(NEW/'mesh.glb'),config_sha256=sha(NEW/'kettlebell_baked.object_config.json'),mesh_bytes=(NEW/'mesh.glb').stat().st_size,
        source_mesh_bytes_preserved=False,source_geometry_scene_equivalent=True,source_scale_preserved=True,
        prior_native_import_scope='Original non-baked prepared asset only; this v2 baked derivative has no native import yet.',
        asset_variant='kettlebell_rigid_nodes_baked_v2',source_record='assets/sources/home_exercise_v2/kettlebell_baked_receipt.json',
        canonical_source_bounds_xyz_m=newbounds,grip_anchor_mesh_m=baked_grip,
        commanded_upright_source_rotation_xyzw=[1,0,0,0],
        native_validated_for_this_scenario=False)
    save(manifest_path,manifest)
    layout_path=ROOT/'benchmark/scenarios/home_exercise_v2/layout_candidate.json'
    layout=json.loads(layout_path.read_text(encoding='utf-8'));oldlayout=layout_path.read_bytes()
    (SOURCE/'layout_before_kettle_bake.json').write_bytes(oldlayout)
    kettle=layout['objects']['kettlebell']
    for field in('initial','home','staging'):kettle[field]['rotation_xyzw']=[1,0,0,0]
    kettle['grip_anchor_mesh_m']=baked_grip
    kettle['grip_frame_note']='Baked source scene coordinates; actual source/body/native palm mapping pending. The declared X180 object pose restores the raw-accessor upright orientation.'
    save(layout_path,layout)
    transformed_grip=point([[1,0,0,0],[0,-1,0,newbounds[1][1]],[0,0,-1,0],[0,0,0,1]],baked_grip)
    assert max(abs(transformed_grip[i]-raw_grip[i])for i in range(3))<=2e-7
    receipt=dict(status='CPU_RIGID_SCENE_BAKE_EQUIVALENCE_PASS',independent=False,
        original_prepared_asset=oldrow,original_prepared_mesh_retained=True,
        source_mesh_sha256=sha(OLD/'mesh.glb'),baked_mesh_sha256=sha(NEW/'mesh.glb'),
        baked_config_sha256=sha(NEW/'kettlebell_baked.object_config.json'),config_bytes_unchanged=True,
        builder='assets/sources/home_exercise_v2/bake_kettlebell_nodes.py',builder_sha256=sha(Path(__file__)),
        applied_source_scene_transform_rows=source_transform,identity_nodes_after_bake=True,
        vertex_count=len(baked_points),max_world_vertex_error_m=position_error,max_normal_component_error=normal_error,
        source_world_bounds_xyz_m=oldbounds,baked_bounds_xyz_m=newbounds,max_bounds_error_m=bounds_error,
        materials_textures_indices_preserved=(doc.get('materials')==before.get('materials')and doc.get('textures')==before.get('textures')and doc.get('images')==before.get('images')),
        raw_accessor_grip_hint=raw_grip,baked_scene_grip_hint=baked_grip,
        commanded_upright_source_rotation_xyzw=[1,0,0,0],upright_grip_height_over_mesh_bottom_m=transformed_grip[1],
        grip_semantic_validation='PENDING actual native rendered handle, palm/finger placement and FK, not established by CPU point transform',
        source_license=oldrow['license'],source_url=oldrow['source_url'],
        previous_asset_manifest_sha256=hashlib.sha256(oldmanifest).hexdigest(),final_asset_manifest_sha256=sha(manifest_path),
        previous_layout_sha256=hashlib.sha256(oldlayout).hexdigest(),final_layout_sha256=sha(layout_path),
        native_or_model_execution=0,source_scale_or_geometry_shape_edited=False)
    assert receipt['materials_textures_indices_preserved']
    save(SOURCE/'kettlebell_baked_receipt.json',receipt)
    print(json.dumps({k:receipt[k]for k in('status','vertex_count','max_world_vertex_error_m','max_normal_component_error','max_bounds_error_m','baked_scene_grip_hint','baked_mesh_sha256')}))


if __name__=='__main__':main()
