"""Metric original rigid props for the V2 evening routine; CPU authoring only.

The original six tools and five fixture templates retain their existing bytes
and rights. New GLBs are generated from explicit triangles, not downloaded or
renamed substitutes. A source marker is not a native-validated grasp/contact.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
import struct

from .hygiene_assets import box, glb

NEW_MOVABLE_IDS = ('shampoo', 'hairdryer', 'night_clothes_bundle')
EXISTING_MOVABLE_IDS = ('toothbrush', 'toothpaste', 'rinse_cup', 'face_cleanser', 'face_towel', 'moisturizer')


def _triangle(vertices, normals, a, b, c):
    u, v = [b[i]-a[i] for i in range(3)], [c[i]-a[i] for i in range(3)]
    n = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
    length = math.sqrt(sum(x*x for x in n))
    if length <= 1e-12:
        raise ValueError('Degenerate authored triangle')
    normal = [x/length for x in n]
    vertices.extend((a, b, c)); normals.extend((normal, normal, normal))


def profile_mesh(profile, color, axis=1, segments=32, cap=True):
    """Closed elliptic profile; rows=(axial, radius_a, radius_b, offset_a, offset_b)."""
    if axis not in (1, 2) or segments < 8 or len(profile) < 2:
        raise ValueError('Finite Y/Z profile with at least two rings required')
    cross = [i for i in range(3) if i != axis]
    rings = []
    for h, ra, rb, ca, cb in profile:
        if not all(math.isfinite(v) for v in (h,ra,rb,ca,cb)) or min(ra,rb) <= 0:
            raise ValueError('Invalid source profile')
        ring = []
        for i in range(segments):
            angle = 2*math.pi*i/segments; p = [0.,0.,0.]; p[axis] = h
            p[cross[0]] = ca+ra*math.cos(angle); p[cross[1]] = cb+rb*math.sin(angle)
            ring.append(p)
        rings.append(ring)
    verts, normals = [], []
    for low, high in zip(rings, rings[1:]):
        for i in range(segments):
            j=(i+1)%segments
            _triangle(verts,normals,low[i],high[i],high[j])
            _triangle(verts,normals,low[i],high[j],low[j])
    if cap:
        for index, ring in ((0,rings[0]),(-1,rings[-1])):
            h,_,_,ca,cb=profile[index]; center=[0.,0.,0.];center[axis]=h
            center[cross[0]]=ca;center[cross[1]]=cb
            for i in range(segments):
                j=(i+1)%segments
                if index==0:_triangle(verts,normals,center,ring[j],ring[i])
                else:_triangle(verts,normals,center,ring[i],ring[j])
    return verts,normals,color


def annulus(center, outer, inner, color, segments=40):
    """Horizontal source ring used for a visibly open folded-shirt collar."""
    verts,normals=[],[]
    for i in range(segments):
        a,b=2*math.pi*i/segments,2*math.pi*(i+1)/segments
        def p(r,t):return [center[0]+r[0]*math.cos(t),center[1],center[2]+r[1]*math.sin(t)]
        _triangle(verts,normals,p(outer,a),p(outer,b),p(inner,b))
        _triangle(verts,normals,p(outer,a),p(inner,b),p(inner,a))
    return verts,normals,color


def definitions():
    purple=(.30,.12,.56,1); lilac=(.72,.57,.89,1); ivory=(.96,.95,.90,1)
    navy=(.035,.07,.12,1); teal=(.02,.54,.59,1); dark=(.025,.035,.045,1)
    blue=(.28,.51,.74,1); light_blue=(.52,.73,.89,1); seam=(.16,.31,.49,1)
    shampoo=[profile_mesh([(0,.027,.020,0,0),(.006,.034,.024,0,0),(.035,.039,.026,0,0),
        (.165,.039,.026,0,0),(.190,.032,.022,0,0),(.202,.021,.017,0,0)],purple),
        profile_mesh([(.202,.022,.018,0,0),(.228,.022,.018,0,0)],lilac),
        box((0,.111,.0265),(.049,.075,.003),ivory),
        box((0,.113,.0283),(.035,.007,.001),purple),
        box((0,.096,.0283),(.030,.004,.001),purple),
        box((0,.222,.019),(.014,.005,.003),dark)]
    # An unmistakable pistol silhouette, intake grille at -Z and outlet at +Z.
    dryer=[profile_mesh([(-.100,.030,.030,0,.150),(-.092,.046,.046,0,.150),
        (.045,.044,.044,0,.150),(.085,.031,.031,0,.150)],navy,axis=2),
        profile_mesh([(.085,.031,.031,0,.150),(.145,.021,.025,0,.150)],navy,axis=2),
        profile_mesh([(.145,.022,.026,0,.150),(.160,.022,.026,0,.150)],teal,axis=2),
        profile_mesh([(.160,.017,.020,0,.150),(.161,.017,.020,0,.150)],dark,axis=2),
        profile_mesh([(0,.012,.015,0,-.050),(.012,.016,.019,0,-.050),
            (.106,.017,.020,0,-.027),(.117,.015,.018,0,-.025)],navy),
        box((0,.070,-.019),(.009,.025,.004),teal)]
    for x in (-.024,-.012,0,.012,.024):
        dryer.append(box((x,.150,-.102),(.003,.060,.003),teal))
    for y in (.130,.142,.154,.166):
        dryer.append(box((0,y,-.104),(.055,.003,.002),dark))
    # Distinct folded trousers beneath a shirt, with collar, placket, buttons,
    # folded sleeves, cuff bands and a pocket. A rigid bundle, not cloth physics.
    clothes=[box((0,.021,0),(.310,.042,.250),seam),
        box((-.079,.043,0),(.146,.004,.250),blue),box((.079,.043,0),(.146,.004,.250),blue),
        box((0,.066,.002),(.276,.042,.238),light_blue),
        box((-.111,.089,-.016),(.050,.008,.153),blue),
        box((.111,.089,-.016),(.050,.008,.153),blue),
        box((0,.088,.018),(.012,.004,.140),ivory),
        box((.070,.090,.025),(.043,.004,.045),blue),
        annulus((0,.096,.083),(.043,.033),(.029,.021),ivory)]
    for z in (-.029,.010,.049):
        clothes.append(profile_mesh([(.091,.003,.003,0,z),(.095,.003,.003,0,z)],seam,segments=16))
    # Optional torso shell for later measured avatar binding. It has an open
    # neck/waist; attachment to any actual humanoid is intentionally NOT assumed.
    overlay=[profile_mesh([(0,.175,.105,0,0),(.160,.190,.110,0,0),
        (.375,.205,.115,0,0),(.460,.090,.075,0,0)],light_blue,cap=False),
        box((0,.240,.116),(.018,.360,.003),ivory),
        box((.110,.315,.118),(.062,.064,.004),blue)]
    shelf=[box((-.290,.450,0),(.020,.900,.350),ivory),
        box((.290,.450,0),(.020,.900,.350),ivory),
        box((0,.038,0),(.560,.024,.350),ivory),
        box((0,.488,0),(.560,.024,.350),ivory),
        box((0,.788,0),(.560,.024,.350),ivory),
        box((0,.450,-.1675),(.560,.900,.015),(.77,.68,.55,1))]
    straw=(.65,.51,.34,1)
    hamper=[box((0,.035,0),(.400,.040,.350),straw)]
    for x in (-.1925,.1925):
        for z in (-.1675,.1675):hamper.append(box((x,.300,z),(.015,.600,.015),straw))
    for y in (.090,.300,.570):
        hamper.extend([box((0,y,-.1675),(.370,.025,.015),straw),box((0,y,.1675),(.370,.025,.015),straw),
            box((-.1925,y,0),(.015,.025,.320),straw),box((.1925,y,0),(.015,.025,.320),straw)])
    for x in (-.150,-.100,-.050,0,.050,.100,.150):
        for z in (-.1675,.1675):hamper.append(box((x,.310,z),(.014,.520,.015),straw))
    for z in (-.120,-.060,0,.060,.120):
        for x in (-.1925,.1925):hamper.append(box((x,.310,z),(.015,.520,.014),straw))
    vanity=[box((0,.765,0),(.900,.030,.450),(.79,.68,.53,1))]
    for x in (-.405,.405):
        for z in (-.180,.180):vanity.append(box((x,.375,z),(.045,.750,.045),(.69,.58,.44,1)))
    rows={
        'shampoo':dict(parts=shampoo,mass_kg=.30,grip_local_m=[0,.100,0],tip_local_m=[0,.230,.010],dispense_axis_tail_local_m=[0,.170,.010],
            dispensing_axis_local=[0,1,0],kind='task_movable',function='Closed flip-top shampoo bottle; purple body/lilac cap distinguishes green cleanser and peach lotion.',
            semantics='Rigid closed bottle. Flip cap is not articulated. No fluid or scalp-contact simulation.'),
        'hairdryer':dict(parts=dryer,mass_kg=.45,grip_local_m=[0,.062,-.040],tip_local_m=[0,.150,.160],
            air_axis_tail_local_m=[0,.150,.080],air_axis_local=[0,0,1],kind='task_movable',
            function='Handle below barrel, rear grille at -Z, teal outlet at +Z. Tail-to-tip gives authored blowing direction.',
            semantics='Rigid unpowered hairdryer. No electricity, airflow, cable deformation or physical hair drying.'),
        'night_clothes_bundle':dict(parts=clothes,mass_kg=.35,grip_local_m=[.130,.055,0],tip_local_m=None,
            kind='task_movable',function='One folded shirt-and-trousers bundle with collar/buttons/cuffs; not a relabeled towel.',
            semantics='Rigid folded bundle. Wearing/consumption needs a separate explicit visual/semantic change contract; moving or hiding this object alone cannot complete ChangeClothes.'),
        'night_clothes_torso_overlay':dict(parts=overlay,mass_kg=.05,grip_local_m=None,tip_local_m=None,
            kind='visual_context_candidate_not_task_movable',attachment_anchor='waist_to_neck',
            proximal_local_m=[0,0,0],distal_local_m=[0,.460,0],reference_length_m=.460,length_axis_local=[0,1,0],front_axis_local=[0,0,1],
            native_bone_name=None,binding_status='PENDING_ACTUAL_NATIVE_BONE_FRAME_AND_FIT',
            function='Open-neck/waist pajama top shell; source waist origin to neck marker, +Z front.',
            semantics='Rigid visual candidate only. No skinning/cloth/native attachment; must not alone acknowledge clothing change.'),
        'open_linen_shelf':dict(parts=shelf,mass_kg=10.,grip_local_m=None,tip_local_m=None,kind='fixture_context_candidate',
            reference_dimensions_m=[.600,.900,.350],support_surfaces_source_m=[dict(id='middle_shelf',point=[0,.500,0]),dict(id='upper_shelf',point=[0,.800,0])],
            function='Open accessible linen storage without a drawer/door transition; front is +Z.',
            semantics='Original rigid open shelf. Placement, stability, support and actor reach remain native PENDING.'),
        'open_laundry_hamper':dict(parts=hamper,mass_kg=1.5,grip_local_m=None,tip_local_m=None,kind='fixture_context_candidate',
            reference_dimensions_m=[.400,.600,.350],interior_floor_source_m=[0,.055,0],interior_bounds_source_m=[[-.180,.055,-.155],[.180,.585,.155]],
            function='Open-top slatted laundry receiver, separate from clean linen storage.',
            semantics='Original rigid slatted basket. Inside/support classification and real placement/reach remain native PENDING; no cloth dynamics.'),
        'dry_vanity_table':dict(parts=vanity,mass_kg=12.,grip_local_m=None,tip_local_m=None,kind='fixture_context_candidate',
            reference_dimensions_m=[.900,.780,.450],support_surfaces_source_m=[dict(id='vanity_top',point=[0,.780,0])],
            function='Standing-height dry care table with four legs; separate from the measured low table22.',
            semantics='Original rigid table. Initial fixed layout, stability, hand reach, camera and support remain native PENDING. Original scene furniture is not moved/hidden.')}
    for side in ('left','right'):
        for part,length,radius in (('upper_arm',.220,.060),('thigh',.340,.085),('shin',.340,.065)):
            color=light_blue if part=='upper_arm' else blue
            geometry=[profile_mesh([(0,radius,radius,0,0),(length,radius*.92,radius*.92,0,0)],color,axis=2,cap=False)]
            rows['night_clothes_'+side+'_'+part]=dict(parts=geometry,mass_kg=.025,grip_local_m=None,tip_local_m=None,
                kind='visual_context_candidate_not_task_movable',attachment_anchor=side+'_'+part+'_proximal_to_distal',
                proximal_local_m=[0,0,0],distal_local_m=[0,0,length],reference_length_m=length,length_axis_local=[0,0,1],front_axis_local=[0,1,0],
                native_bone_name=None,binding_status='PENDING_ACTUAL_NATIVE_BONE_FRAME_AND_FIT',
                function=('Short sleeve covers upper arm only; no rigid elbow bridge.' if part=='upper_arm' else 'Separate rigid trouser segment; does not bridge the knee.'),
                semantics='Candidate per-bone garment segment. Actual native attachment/scale/visibility and dressed-state transition unverified; no cloth/skin simulation.')
    return rows


def read_glb_geometry(path):
    """Read actual generated GLB positions and materials for CPU QA/preview."""
    raw=Path(path).read_bytes()
    magic,version,length=struct.unpack_from('<III',raw)
    if (magic,version,length)!=(0x46546c67,2,len(raw)):raise ValueError('Invalid GLB header')
    n,kind=struct.unpack_from('<II',raw,12)
    if kind!=0x4e4f534a:raise ValueError('Missing JSON chunk')
    doc=json.loads(raw[20:20+n]);binary_header=20+n
    size,kind=struct.unpack_from('<II',raw,binary_header)
    if kind!=0x004e4942:raise ValueError('Missing binary chunk')
    binary=raw[binary_header+8:binary_header+8+size]; parts=[]
    for primitive in doc['meshes'][0]['primitives']:
        accessor=doc['accessors'][primitive['attributes']['POSITION']]
        if accessor['componentType']!=5126 or accessor['type']!='VEC3':raise ValueError('Expected FLOAT VEC3')
        view=doc['bufferViews'][accessor['bufferView']];offset=view.get('byteOffset',0)+accessor.get('byteOffset',0)
        stride=view.get('byteStride',12)
        points=[list(struct.unpack_from('<3f',binary,offset+i*stride)) for i in range(accessor['count'])]
        color=doc['materials'][primitive['material']]['pbrMetallicRoughness']['baseColorFactor']
        parts.append((points,color))
    return doc,parts


def cpu_preview(mesh, destination, title):
    """Orthographic software projection of the written GLB, never a native view."""
    from PIL import Image, ImageDraw
    _,parts=read_glb_geometry(mesh); all_points=[p for points,_ in parts for p in points]
    def project(p):return (.866*p[0]-.500*p[2],.250*p[0]-.900*p[1]+.433*p[2],.450*p[0]+.500*p[1]+.7794*p[2])
    projected=[project(p) for p in all_points]; xmin,xmax=min(p[0] for p in projected),max(p[0] for p in projected)
    ymin,ymax=min(p[1] for p in projected),max(p[1] for p in projected)
    scale=min(530/(xmax-xmin),420/(ymax-ymin)); ox=320-scale*(xmin+xmax)/2;oy=280-scale*(ymin+ymax)/2
    image=Image.new('RGB',(640,560),(238,241,245));draw=ImageDraw.Draw(image)
    pixels=image.load();depth=[-math.inf]*(640*560)
    def edge(a,b,p):return (p[0]-a[0])*(b[1]-a[1])-(p[1]-a[1])*(b[0]-a[0])
    for points,color in parts:
        for i in range(0,len(points),3):
            a,b,c=points[i:i+3]; projected=[project(p) for p in (a,b,c)]
            u,v=[b[k]-a[k] for k in range(3)],[c[k]-a[k] for k in range(3)]
            n=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];size=math.sqrt(sum(x*x for x in n))
            shade=.58+.34*abs(sum(n[k]*(-.4,.8,.45)[k] for k in range(3))/max(size,1e-12))
            rgb=tuple(max(0,min(255,round(255*x*shade))) for x in color[:3])
            screen=[(ox+scale*p[0],oy+scale*p[1],p[2]) for p in projected]
            area=edge(screen[0],screen[1],screen[2])
            if abs(area)<1e-9:continue
            left=max(0,math.floor(min(p[0] for p in screen)));right=min(639,math.ceil(max(p[0] for p in screen)))
            top=max(0,math.floor(min(p[1] for p in screen)));bottom=min(559,math.ceil(max(p[1] for p in screen)))
            for y in range(top,bottom+1):
                for x in range(left,right+1):
                    q=(x+.5,y+.5);wa=edge(screen[1],screen[2],q)/area;wb=edge(screen[2],screen[0],q)/area;wc=1-wa-wb
                    if min(wa,wb,wc)<-1e-8:continue
                    z=wa*screen[0][2]+wb*screen[1][2]+wc*screen[2][2];index=y*640+x
                    if z>=depth[index]:depth[index]=z;pixels[x,y]=rgb
    draw.text((18,15),'CPU GLB geometry preview | NOT HABITAT',fill=(30,40,60))
    draw.text((18,38),title,fill=(30,40,60));draw.text((18,532),'Metric source geometry; native import / reach / support remain unverified.',fill=(45,55,70))
    image.save(destination)


def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(repo, output, previews=True):
    repo,output=Path(repo).resolve(),Path(output).resolve()
    if not output.is_relative_to(repo):raise ValueError('Author output must remain inside the task checkout')
    output.mkdir(parents=True,exist_ok=False)
    source=repo/'assets/after_work_hygiene_v1.json'; old=json.loads(source.read_text(encoding='utf-8'))
    reused=[]
    for original in old['assets']:
        row=copy.deepcopy(original);row['provenance_inventory']='assets/after_work_hygiene_v1.json'
        row['provenance_inventory_sha256']=_sha(source);row['native_validated_for_v2']=False
        row['reuse_status']='UNCHANGED_EXISTING_BYTES_OR_EXTERNAL_BINDING'
        row['task_role']='task_movable' if row['id'] in EXISTING_MOVABLE_IDS else 'reused_fixture_template'
        checks={}
        for kind,key in (('mesh','mesh_sha256'),('object_config','config_sha256'),('collision_mesh','collision_sha256')):
            if kind not in row:continue
            path=repo/row[kind]; exists=path.is_file(); checks[kind]=dict(local_available=exists,expected_sha256=row.get(key))
            if exists:
                actual=_sha(path);checks[kind]['actual_sha256']=actual
                if actual!=row[key]:raise ValueError('Existing source bytes differ: '+row['id']+'/'+kind)
        row['local_file_checks']=checks
        if 'bounds_min_m' in row:
            row['dimensions_m']=[row['bounds_max_m'][i]-row['bounds_min_m'][i] for i in range(3)]
            row['dimension_evidence']='Unchanged original V1 source bounds; not a new native measurement'
        elif row['id']=='face_towel':
            family_path=repo/'assets/family_travel_packing_v2.json'
            family=json.loads(family_path.read_text(encoding='utf-8'))
            family_row=next(x for x in family['objects'] if x.get('id')=='hand_towel') if 'objects' in family else None
            if family_row is None:
                family_row=next(x for value in family.values() if isinstance(value,list) for x in value if isinstance(x,dict) and x.get('id')=='hand_towel')
            row['dimensions_m']=family_row['extents_xyz_m']
            row['dimension_evidence']='Existing prepared hand_towel extents in assets/family_travel_packing_v2.json'
            record=repo/row['source_record'];source_record=json.loads(record.read_text(encoding='utf-8'))
            row['source_record_sha256']=_sha(record);row['source_url']=source_record['url'];row['license_url']=source_record['metadata']['license_url']
        else:
            row['dimensions_m']=None;row['dimension_evidence']='External original mesh unavailable on this PC; no guessed dimensions'
        if row['license']=='CC0-1.0':row['license_url']='https://creativecommons.org/publicdomain/zero/1.0/'
        if row['id']=='rinse_cup':
            row['distribution_rights_status']='BLOCKED_PENDING_ORIGINAL_ASSET_SPECIFIC_TERMS_REVIEW'
            row['source_url']=None;row['source_url_status']='Original asset-specific URL not present in supplied handoff binding'
        reused.append(row)
    generated=[]
    for key,spec in definitions().items():
        folder=output/key;folder.mkdir(); mesh=folder/'mesh.glb';mesh.write_bytes(glb(spec['parts']))
        config=folder/(key+'.object_config.json')
        config.write_text(json.dumps(dict(render_asset='mesh.glb',collision_asset='mesh.glb',scale=[1,1,1],up=[0,1,0],front=[0,0,1],requires_lighting=True,mass=spec['mass_kg'],COM=[0,0,0],margin=.001),indent=2)+'\n',encoding='utf-8')
        doc,parts=read_glb_geometry(mesh);points=[p for vertices,_ in parts for p in vertices]
        low=[min(p[i] for p in points) for i in range(3)];high=[max(p[i] for p in points) for i in range(3)]
        if not all(math.isfinite(x) for p in points for x in p):raise ValueError('Nonfinite GLB coordinates')
        preview=folder/'preview.png'
        if previews:cpu_preview(mesh,preview,key)
        row={k:v for k,v in spec.items() if k!='parts'}
        row.update(id=key,root='repository',mesh=mesh.relative_to(repo).as_posix(),object_config=config.relative_to(repo).as_posix(),collision_mesh=mesh.relative_to(repo).as_posix(),
            mesh_sha256=_sha(mesh),config_sha256=_sha(config),collision_sha256=_sha(mesh),source_original_sha256=_sha(mesh),prepared_mesh_sha256=_sha(mesh),
            source='Original explicit metric procedural triangles authored by household-state-bench',source_url=None,source_code='src/household_state_bench/hygiene_v2_assets.py',
            source_code_sha256=_sha(Path(__file__)),license='CC0-1.0',license_url='https://creativecommons.org/publicdomain/zero/1.0/',
            units='metres',scale=[1,1,1],source_node_transform='identity',up=[0,1,0],front=[0,0,1],bounds_min_m=low,bounds_max_m=high,dimensions_m=[high[i]-low[i] for i in range(3)],
            vertex_count=len(points),triangle_count=len(points)//3,mass_assumption='Authored nominal rigid prop mass, not measured',
            collision_assumption='Visual mesh referenced for candidate collision; runtime kinematic/static mode and actual import/support not validated',
            native_validated=False,native_grip_validated=False,native_support_validated=False)
        if previews:row.update(cpu_preview=preview.relative_to(repo).as_posix(),cpu_preview_sha256=_sha(preview),preview_is_native=False)
        marker=folder/'source_markers.json'
        marker.write_text(json.dumps({k:row.get(k) for k in ('id','up','front','grip_local_m','tip_local_m','air_axis_tail_local_m','air_axis_local','dispense_axis_tail_local_m','dispensing_axis_local','native_grip_validated','attachment_anchor','proximal_local_m','distal_local_m','reference_length_m','length_axis_local','front_axis_local','native_bone_name','binding_status','support_surfaces_source_m','interior_floor_source_m','interior_bounds_source_m')},indent=2)+'\n',encoding='utf-8')
        row.update(source_markers=marker.relative_to(repo).as_posix(),source_markers_sha256=_sha(marker))
        generated.append(row)
    license_path=output/'LICENSE.txt'
    license_path.write_text('New V2 procedural shampoo, hairdryer, folded night clothes, seven garment-segment candidates, open linen shelf, open laundry hamper and dry vanity table: CC0-1.0.\nhttps://creativecommons.org/publicdomain/zero/1.0/\nThis does not relicense the existing cup, towel, native scene, humanoid or any earlier payload.\n',encoding='utf-8')
    inventory=dict(schema_version=2,scenario_id='after_work_hygiene_v2',stage='CPU_ASSETS_AUTHORED',native_ready=False,
        movable_ids=list(EXISTING_MOVABLE_IDS+NEW_MOVABLE_IDS),logical_movable_count=9,reused_fixture_template_count=5,additional_visual_context_candidates=7,new_fixture_context_candidates=3,
        reused_instance_bindings=[dict(instance_id='dry_vanity_mirror',template_asset_id='mirror_fixture',
            source_inventory='assets/after_work_hygiene_v1.json',source_mesh_sha256=next(x['mesh_sha256'] for x in reused if x['id']=='mirror_fixture'),
            source_config_sha256=next(x['config_sha256'] for x in reused if x['id']=='mirror_fixture'),
            role='Additional static context instance using unchanged existing mirror template',
            destination_station='dry_vanity_table',placement_authority='Task-owned V2 layout; no pose guessed by asset builder',native_validated=False)],
        payload_storage='New generated GLBs/configs/previews remain under the external ignored build directory; reproduce with scripts/build_hygiene_v2_assets.py',
        reused_assets=reused,generated_assets=generated,license_file=license_path.relative_to(repo).as_posix(),
        rights_boundary='Only the thirteen newly authored V2 meshes are CC0. Existing towel attribution and unresolved cup terms remain intact.',
        exclusions=['No shower/body washing assets; user selected basin hair washing','No hidden garment swap/automatic changing acknowledgement','No native/model/GPU/physics run or readiness inherited from V1'])
    (output/'manifest.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return inventory


def revise_shampoo_axis_marker(repo, inventory_path, output, previous_recipe_snapshot):
    """Fresh metadata-only revision. Never rebuild/rewrite a mesh or preview."""
    repo=Path(repo).resolve();inventory_path=Path(inventory_path).resolve();output=Path(output).resolve()
    snapshot=Path(previous_recipe_snapshot).resolve()
    if not all(p.is_relative_to(repo) for p in (inventory_path,output,snapshot)):
        raise ValueError('Task-owned metadata paths required')
    original=inventory_path.read_bytes();inventory=json.loads(original);previous_sha=hashlib.sha256(original).hexdigest()
    previous_builder=_sha(snapshot)
    if any(r['source_code_sha256']!=previous_builder for r in inventory['generated_assets']):
        raise ValueError('Original recipe snapshot does not match generated asset provenance')
    mesh_before={r['id']:_sha(repo/r['mesh']) for r in inventory['generated_assets']}
    if any(mesh_before[r['id']]!=r['mesh_sha256'] for r in inventory['generated_assets']):
        raise ValueError('Generated geometry was altered before marker revision')
    shampoo=next(r for r in inventory['generated_assets'] if r['id']=='shampoo')
    original_marker=repo/shampoo['source_markers']
    if _sha(original_marker)!=shampoo['source_markers_sha256']:raise ValueError('Original shampoo marker differs')
    marker=json.loads(original_marker.read_text(encoding='utf-8'))
    tail=[0.,.170,.010];tip=marker['tip_local_m'];delta=[tip[i]-tail[i] for i in range(3)]
    length=math.sqrt(sum(x*x for x in delta))
    if not math.isclose(length,.060,abs_tol=1e-12) or [round(x/length,12) for x in delta]!=[0.,1.,0.]:
        raise ValueError('Declared bottle cap-down axis must be source +Y / 0.060m')
    marker['dispense_axis_tail_local_m']=tail
    output.mkdir(parents=True,exist_ok=False);folder=output/'shampoo';folder.mkdir()
    new_marker=folder/'source_markers.json';new_marker.write_text(json.dumps(marker,indent=2)+'\n',encoding='utf-8')
    (output/'previous_inventory.json').write_bytes(original)
    current_builder=_sha(Path(__file__))
    for row in inventory['generated_assets']:
        row['original_generation_source_code_sha256']=previous_builder
        row['original_generation_source_code_snapshot']=snapshot.relative_to(repo).as_posix()
        row['source_code_sha256']=current_builder
        row['recipe_revision_note']='Current recipe has one shampoo direction-marker addition; original geometry/preview bytes and producer snapshot are preserved.'
    shampoo['dispense_axis_tail_local_m']=tail
    shampoo['source_markers']=new_marker.relative_to(repo).as_posix();shampoo['source_markers_sha256']=_sha(new_marker)
    inventory['marker_only_revision']=dict(id='shampoo_dispense_axis_v1',previous_inventory_sha256=previous_sha,
        previous_marker_path=original_marker.relative_to(repo).as_posix(),previous_marker_sha256=_sha(original_marker),
        new_marker_path=shampoo['source_markers'],new_marker_sha256=shampoo['source_markers_sha256'],
        changed_source_field='dispense_axis_tail_local_m',mesh_or_config_or_preview_rebuilt=False,
        current_recipe_source_sha256=current_builder,original_generation_source_sha256=previous_builder)
    target=output/'inventory.json';target.write_text(json.dumps(inventory,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    mesh_after={r['id']:_sha(repo/r['mesh']) for r in inventory['generated_assets']}
    if mesh_before!=mesh_after:raise RuntimeError('Marker-only revision changed geometry')
    receipt=dict(status='SHAMPOO_MARKER_ONLY_REVISION_PASS',inventory_path=str(target),inventory_sha256=_sha(target),
        tail_local_m=tail,tip_local_m=tip,axis_unit_local=[0,1,0],axis_length_m=length,
        unchanged_mesh_sha256=mesh_after,mesh_rebuilds=0,preview_renders=0,native_runs=0,model_runs=0,
        original_inventory_sha256=previous_sha,original_marker_preserved=_sha(original_marker)==inventory['marker_only_revision']['previous_marker_sha256'],
        new_marker_path=str(new_marker),new_marker_sha256=_sha(new_marker),current_recipe_sha256=current_builder)
    (output/'revision_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    return inventory,receipt
