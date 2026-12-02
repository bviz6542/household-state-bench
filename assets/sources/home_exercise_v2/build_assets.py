"""CPU-only exercise fixtures and source-preserving v2 asset staging.

Only stdlib is needed. No Habitat, Torch, simulator, download or model call.
The old assets and episode evidence are read-only inputs.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import shutil
import struct


REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / 'assets/sources/home_exercise_v2'
PAYLOAD = REPO / 'assets/payloads/home_exercise_v2/objects'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise FileExistsError(dst)
    shutil.copyfile(src, dst)
    assert sha(src) == sha(dst)


def box(name, size, centre, colour):
    hx, hy, hz = [v/2 for v in size]
    cx, cy, cz = centre
    corners = [(cx+x*hx, cy+y*hy, cz+z*hz)
               for x, y, z in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
                               (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
    faces = [(0,3,2,1),(4,5,6,7),(0,4,7,3),(1,2,6,5),(0,1,5,4),(3,7,6,2)]
    triangles = []
    for a,b,c,d in faces:
        triangles.extend([(corners[a],corners[b],corners[c]), (corners[a],corners[c],corners[d])])
    return dict(name=name, triangles=triangles, colour=colour)


def lathe(name, profile, colour, segments=64):
    triangles = []
    for (r0,y0),(r1,y1) in zip(profile, profile[1:]+profile[:1]):
        for i in range(segments):
            a, b = 2*math.pi*i/segments, 2*math.pi*(i+1)/segments
            v = [(r0*math.cos(a),y0,r0*math.sin(a)),(r0*math.cos(b),y0,r0*math.sin(b)),
                 (r1*math.cos(b),y1,r1*math.sin(b)),(r1*math.cos(a),y1,r1*math.sin(a))]
            # Counterclockwise radial profile gives outward external walls and
            # inward cavity walls; skip pole degeneracies.
            for ids in [(0,2,1),(0,3,2)]:
                tri = tuple(v[j] for j in ids)
                u = [tri[1][j]-tri[0][j] for j in range(3)]
                w = [tri[2][j]-tri[0][j] for j in range(3)]
                c = (u[1]*w[2]-u[2]*w[1], u[2]*w[0]-u[0]*w[2], u[0]*w[1]-u[1]*w[0])
                if sum(x*x for x in c) > 1e-18:
                    triangles.append(tri)
    return dict(name=name, triangles=triangles, colour=colour)


def geometry(key, components, *, mass, purpose, support=None, landmarks=None):
    out = PAYLOAD/key
    out.mkdir(parents=True, exist_ok=False)
    binary = bytearray()
    views, accessors, meshes, nodes, materials = [], [], [], [], []
    obj_lines = ['# Authored exercise v2 collision triangles; metres, Y-up.']
    all_vertices, offset = [], 1
    for ci, part in enumerate(components):
        positions, normals = [], []
        for tri in part['triangles']:
            a,b,c = tri
            u = [b[i]-a[i] for i in range(3)]
            v = [c[i]-a[i] for i in range(3)]
            normal = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
            length = math.sqrt(sum(x*x for x in normal))
            assert length > 1e-12
            normal = [x/length for x in normal]
            positions.extend(tri); normals.extend([normal]*3)
        assert positions and all(math.isfinite(x) for p in positions+normals for x in p)
        all_vertices.extend(positions)
        amin = [min(p[i] for p in positions) for i in range(3)]
        amax = [max(p[i] for p in positions) for i in range(3)]
        attrs = {}
        for label, values in [('POSITION',positions),('NORMAL',normals)]:
            b = b''.join(struct.pack('<fff',*p) for p in values)
            vi = len(views); views.append(dict(buffer=0,byteOffset=len(binary),byteLength=len(b)))
            binary.extend(b)
            ai = len(accessors); row = dict(bufferView=vi,componentType=5126,count=len(values),type='VEC3')
            if label == 'POSITION':row.update(min=amin,max=amax)
            accessors.append(row); attrs[label]=ai
        materials.append(dict(name=part['name'],doubleSided=False,
            pbrMetallicRoughness=dict(baseColorFactor=part['colour'],metallicFactor=.05,roughnessFactor=.82)))
        meshes.append(dict(name=part['name'],primitives=[dict(attributes=attrs,material=ci)]))
        nodes.append(dict(mesh=ci,name=part['name']))
        obj_lines.append('o '+part['name'])
        obj_lines.extend('v %.9g %.9g %.9g'%p for p in positions)
        obj_lines.extend('f %d %d %d'%(offset+i,offset+i+1,offset+i+2) for i in range(0,len(positions),3))
        offset += len(positions)
    amin = [min(p[i] for p in all_vertices) for i in range(3)]
    amax = [max(p[i] for p in all_vertices) for i in range(3)]
    gltf = dict(asset=dict(version='2.0',generator='Household State Bench authored exercise fixtures v2'),
                scene=0,scenes=[dict(nodes=list(range(len(nodes))))],nodes=nodes,meshes=meshes,
                materials=materials,buffers=[dict(byteLength=len(binary))],bufferViews=views,accessors=accessors)
    text = json.dumps(gltf,separators=(',',':')).encode(); text += b' '*(-len(text)%4)
    binary += b'\0'*(-len(binary)%4)
    (out/'mesh.glb').write_bytes(struct.pack('<III',0x46546c67,2,12+8+len(text)+8+len(binary))
        +struct.pack('<II',len(text),0x4e4f534a)+text+struct.pack('<II',len(binary),0x004e4942)+binary)
    (out/'collision.obj').write_text('\n'.join(obj_lines)+'\n',encoding='utf-8')
    config = dict(render_asset='mesh.glb',collision_asset='collision.obj',up=[0,1,0],front=[1,0,0],
                  requires_lighting=True,mass=mass,margin=.001,scale=[1,1,1],COM=[0,0,0])
    save(out/(key+'.object_config.json'),config)
    record = dict(id=key,kind='movable_equipment' if key=='water_bottle_open' else 'fixture',
        mesh=str((out/'mesh.glb').relative_to(REPO)).replace('\\','/'),
        collision_asset=str((out/'collision.obj').relative_to(REPO)).replace('\\','/'),
        object_config=str((out/(key+'.object_config.json')).relative_to(REPO)).replace('\\','/'),
        source_type='procedural_original',license='CC0-1.0',source_url=None,
        mesh_sha256=sha(out/'mesh.glb'),config_sha256=sha(out/(key+'.object_config.json')),
        collision_sha256=sha(out/'collision.obj'),mesh_bytes=(out/'mesh.glb').stat().st_size,
        bounds_xyz_m=[amin,amax],extents_xyz_m=[amax[i]-amin[i] for i in range(3)],
        units='metres',scale=[1,1,1],up_axis='Y',purpose=purpose,
        motion_type_required='KINEMATIC' if key=='water_bottle_open' else 'STATIC',
        simulation_mass_kg=mass,mass_is_placeholder_not_measured=True,
        component_count=len(components),triangle_count=len(all_vertices)//3,
        native_validated_for_this_scenario=False,CPU_geometry_finite=True)
    if support:record['support_surfaces']=support
    if landmarks:record['landmarks_mesh_m']=landmarks
    save(SOURCE/(key+'_receipt.json'),record)
    return record


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resource-bundle',type=Path,required=True)
    parser.add_argument('--equipment-bundle',type=Path,required=True)
    args=parser.parse_args()
    if (SOURCE/'build_receipt.json').exists():raise RuntimeError('Existing v2 build preserved; do not overwrite')
    resource,equipment=args.resource_bundle,args.equipment_bundle
    original=json.loads((resource/'manifest.json').read_text(encoding='utf-8'))
    addon=json.loads((equipment/'manifest.json').read_text(encoding='utf-8'))
    old=json.loads((REPO/'assets/home_exercise_v1.json').read_text(encoding='utf-8'))
    assets=[]
    for key in ['barbell','hand_towel','yoga_mat']:
        row=dict(next(x for x in old['assets'] if x['id']==key))
        assert (REPO/row['mesh']).is_file() and (REPO/row['object_config']).is_file()
        assert sha(REPO/row['mesh'])==row['mesh_sha256']
        row.update(native_validated_for_this_scenario=False,exact_existing_repository_payload_reused=True)
        assets.append(row)
    sources=[]
    for key,bundle,manifest in [('dumbbell',resource,original),('kettlebell',equipment,addon)]:
        row=dict(next(x for x in manifest['assets']if x['key']==key))
        src=bundle/'objects'/key;dst=PAYLOAD/key
        dst.mkdir(parents=True,exist_ok=False)
        for p in src.iterdir():
            if p.is_file() and p.suffix in('.glb','.obj','.json'):exact_copy(p,dst/p.name)
        mesh=dst/'mesh.glb';config=dst/(key+'.object_config.json')
        assets.append(dict(id=key,key=key,label_ko='덤벨'if key=='dumbbell'else'케틀벨',kind='movable_equipment',
            mesh=str(mesh.relative_to(REPO)).replace('\\','/'),object_config=str(config.relative_to(REPO)).replace('\\','/'),
            collision_asset=str((dst/('collision.obj'if key=='dumbbell'else'mesh.glb')).relative_to(REPO)).replace('\\','/'),
            mesh_sha256=sha(mesh),config_sha256=sha(config),mesh_bytes=mesh.stat().st_size,
            extents_xyz_m=row['extents_xyz_m'],source_url=row['source_url'],license=row['license'],
            scale=[1,1,1],source_scale_preserved=True,source_mesh_bytes_preserved=True,
            prior_native_import_scope='Individual object import/render in blank scene only',
            native_validated_for_this_scenario=False,source_record='assets/sources/home_exercise_v2/'+key+'_source_record.json'))
        save(SOURCE/(key+'_source_record.json'),dict(source_asset_record=row,source_bundle_manifest_sha256=sha(bundle/'manifest.json'),
            source_bundle_path=str(bundle),copied_files=[dict(path=p.name,sha256=sha(p),bytes=p.stat().st_size)for p in dst.iterdir()if p.is_file()],
            source_payload_unmodified=True,native_task_fit_validated=False,
            source_weight_texture_claim='Not transcribed or used as mass evidence; original template mass is a simulation parameter'))
        sources.append(dict(key=key,source=str(bundle),mesh_sha256=sha(mesh)))
    selected=[(resource/'source_records/objects_sources/dumbbell/LICENSE-CC-BY-4.0.txt','dumbbell_LICENSE_CC_BY_4.txt'),
        (resource/'source_records/objects_sources/dumbbell/download_receipt.json','dumbbell_download_receipt.json'),
        (resource/'source_records/objects_sources/dumbbell/preparation_receipt.json','dumbbell_preparation_receipt.json'),
        (equipment/'source_records/kettlebell_source/official_model_metadata.json','kettlebell_official_metadata.json'),
        (equipment/'source_records/kettlebell_source/receipt.json','kettlebell_preserved_receipt.json'),
        (resource/'source_records/mat_bottle_sources/bottle/original/LICENSE.md','closed_bottle_original_LICENSE.md'),
        (resource/'source_records/mat_bottle_sources/bottle/prepared_receipt.json','closed_bottle_original_receipt.json')]
    for src,name in selected:exact_copy(src,SOURCE/'original_records'/name)
    wood=[.48,.34,.22,1];steel=[.13,.16,.18,1];pale=[.70,.76,.73,1];blue=[.15,.35,.47,1]
    bar=geometry('barbell_rack',[box('low_flat_support',[.62,.14,2.4],[0,.07,0],steel),
        box('rear_stop',[.04,.09,2.4],[-.29,.185,0],blue)],mass=25,
        purpose='Low horizontal cradle: original 2.2m barbell rests on a visible flat plinth, not an arbitrary floor coordinate.',
        support=[dict(id='barbell_plinth',top_local_y_m=.14,min_xz=[-.25,-1.17],max_xz=[.25,1.17])])
    legs=[box('leg_%d'%i,[.04,.28,.04],[x,.14,z],steel)for i,(x,z)in enumerate([(-.24,-.50),(.24,-.50),(-.24,.50),(.24,.50)])]
    rack=geometry('equipment_rack',legs+[box('open_low_shelf',[.56,.03,1.10],[0,.285,0],wood),
        box('rear_edge',[.025,.10,1.10],[-.2675,.35,0],steel)],mass=15,
        purpose='Two separate low shelf bays for dumbbell and kettlebell; front remains open.',
        support=[dict(id='weight_shelf',top_local_y_m=.30,min_xz=[-.245,-.515],max_xz=[.245,.515])])
    legs=[box('leg_%d'%i,[.04,.43,.04],[x,.215,z],steel)for i,(x,z)in enumerate([(-.25,-.225),(.25,-.225),(-.25,.225),(.25,.225)])]
    table=geometry('refreshment_table',legs+[box('tabletop',[.60,.03,.55],[0,.445,0],wood)],mass=12,
        purpose='Clean towel and water bottle source/final shelf with side-by-side visible slots.',
        support=[dict(id='refreshment_top',top_local_y_m=.46,min_xz=[-.28,-.255],max_xz=[.28,.255])])
    basket=geometry('used_towel_basket',[box('inside_base',[.46,.035,.46],[0,.0175,0],pale),
        box('wall_left',[.025,.365,.46],[-.2175,.2175,0],pale),box('wall_right',[.025,.365,.46],[.2175,.2175,0],pale),
        box('wall_back',[.41,.365,.025],[0,.2175,-.2175],pale),box('wall_front',[.41,.365,.025],[0,.2175,.2175],pale)],
        mass=2,purpose='Open-top used-towel basket. Actual bottom support and released containment require native checks; no cloth deformation.',
        support=[dict(id='basket_inside_bottom',top_local_y_m=.035,min_xz=[-.195,-.195],max_xz=[.195,.195],
                      rim_top_local_y_m=.40,required_native_collision='STATIC concave triangle mesh; verify no convex hull closes opening')])
    pad=geometry('ready_equipment_pad',[box('ready_low_surface',[.64,.08,1.40],[0,.04,0],blue)],mass=12,
        purpose='Separate ready/used staging surface beside the exercise mat; never labels an in-use item free for clearing.',
        support=[dict(id='ready_top',top_local_y_m=.08,min_xz=[-.30,-.68],max_xz=[.30,.68])])
    profile=[(0,0),(.047,0),(.052,.008),(.052,.19),(.040,.213),(.024,.225),(.024,.26),
             (.019,.26),(.019,.228),(.035,.218),(.046,.195),(.046,.008),(0,.008)]
    bottle=geometry('water_bottle_open',[lathe('open_bottle_body_and_inner_wall',profile,[.05,.45,.56,1]),
        lathe('grip_band',[(.052,.085),(.0525,.085),(.0525,.12),(.052,.12)],[.76,.82,.83,1])],mass=.45,
        purpose='Original generic open-mouth sports bottle for a visible sip gesture; no cap mechanism, liquid or hydration physics.',
        landmarks=dict(grip_centre=[0,.12,0],long_axis=[0,1,0],mouth_centre=[0,.26,0],mouth_outward_normal=[0,1,0]))
    bottle.update(id='water_bottle',key='water_bottle',asset_variant='water_bottle_open')
    assets.extend([bottle,bar,rack,table,basket,pad])
    stations={'barbell':('barbell_storage','barbell_storage'),
              'dumbbell':('dumbbell_storage','dumbbell_storage'),
              'kettlebell':('kettlebell_storage','kettlebell_storage'),
              'yoga_mat':('yoga_station','yoga_station'),
              'hand_towel':('clean_towel_home','used_towel_home'),
              'water_bottle':('bottle_home','bottle_home')}
    for asset in assets:
        if asset['id'] in stations:
            asset['initial_station'],asset['final_station']=stations[asset['id']]
    bottle.update(label_ko='열린 입구 운동용 물병',
                  source_record='assets/sources/home_exercise_v2/water_bottle_open_receipt.json')
    (SOURCE/'LICENSE.txt').write_text('Original procedural exercise-v2 fixture and open sports-bottle geometry: CC0-1.0.\n'
        'https://creativecommons.org/publicdomain/zero/1.0/\n'
        'Imported dumbbell/kettlebell and reused barbell/towel/mat retain their individual terms and attribution.\n',encoding='utf-8')
    save(REPO/'assets/home_exercise_v2.json',dict(schema_version=2,scenario_id='home_exercise_v2',
        status='CPU_ASSETS_STAGED_NATIVE_LAYOUT_AND_MOTION_PENDING',logical_movable_objects=5,
        logical_fixed_context_objects=1,logical_fixture_objects=5,assets=assets,
        omitted_old_yoga_block='Preserved in v1; no block required by the four-exercise v2 routine.',
        source_closed_bottle=dict(used=False,reason='Original single mesh includes a closed screw cap; avoid depicting drinking through it.',
            source_url=next(x for x in original['assets']if x['key']=='water_bottle')['source_url'],
            mesh_sha256='b337e526fd6a162013c2984aeec163f5fbb4f717252724dfc3f3458bd51df94b',
            original_preserved_external_bundle=str(resource),replacement='Separately authored CC0 open-mouth sports bottle, not an edited/relicensed source model.'),
        native_validation=dict(Env=0,model=0,GPU=0,layout_or_fit=False),builder='assets/sources/home_exercise_v2/build_assets.py'))
    save(SOURCE/'build_receipt.json',dict(status='CPU_ASSET_STAGING_AND_GEOMETRY_PASS',builder_sha256=sha(Path(__file__)),
        imported_exact_payloads=sources,generated=[dict(id=x['id'],mesh_sha256=x['mesh_sha256'],triangle_count=x['triangle_count'])
            for x in [bar,rack,table,basket,pad,bottle]],
        source_geometry_modified=False,existing_repository_assets_modified=False,Env=0,model=0,GPU=0))
    print(json.dumps(dict(status='CPU_ASSET_STAGING_AND_GEOMETRY_PASS',assets=len(assets),generated=6,imports=2,Env=0)))


if __name__=='__main__':main()
