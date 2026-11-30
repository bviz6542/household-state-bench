"""Original CC0 rigid hygiene props. CPU stdlib authoring, never native loading."""
import hashlib
import json
from pathlib import Path
import struct


def box(center, size, color):
    vertices, normals = [], []
    for axis in range(3):
        for sign in (-1, 1):
            other = [i for i in range(3) if i != axis]
            points = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = list(center)
                p[axis] += sign * size[axis] / 2
                p[other[0]] += a * size[other[0]] / 2
                p[other[1]] += b * size[other[1]] / 2
                points.append(p)
            order = (0, 1, 2, 0, 2, 3) if sign == (-1 if axis == 1 else 1) else (0, 2, 1, 0, 3, 2)
            for i in order:
                vertices.append(points[i]); normal = [0, 0, 0]; normal[axis] = sign; normals.append(normal)
    return vertices, normals, color


def glb(parts):
    binary, views, accessors, primitives, materials = bytearray(), [], [], [], []
    for positions, normals, color in parts:
        indices = []
        for values in (positions, normals):
            offset = len(binary)
            for v in values:
                binary.extend(struct.pack('<3f', *v))
            views.append(dict(buffer=0, byteOffset=offset, byteLength=len(binary)-offset, target=34962))
            row = dict(bufferView=len(views)-1, componentType=5126, count=len(values), type='VEC3')
            if values is positions:
                row.update(min=[min(v[i] for v in values) for i in range(3)],
                           max=[max(v[i] for v in values) for i in range(3)])
            accessors.append(row); indices.append(len(accessors)-1)
        materials.append(dict(pbrMetallicRoughness=dict(baseColorFactor=list(color), metallicFactor=0,
                                                       roughnessFactor=.65), doubleSided=True))
        primitives.append(dict(attributes=dict(POSITION=indices[0], NORMAL=indices[1]), material=len(materials)-1))
    document = dict(asset=dict(version='2.0', generator='household-state-bench hygiene original CC0'),
                    scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)], meshes=[dict(primitives=primitives)],
                    materials=materials, buffers=[dict(byteLength=len(binary))], bufferViews=views, accessors=accessors)
    text = json.dumps(document, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4); binary.extend(b'\0' * (-len(binary) % 4))
    return (struct.pack('<III', 0x46546c67, 2, 12+8+len(text)+8+len(binary)) +
            struct.pack('<II', len(text), 0x4e4f534a)+text + struct.pack('<II', len(binary), 0x004e4942)+binary)


def definitions():
    white, blue, green, gray = (0.95, .97, 1, 1), (.05, .42, .8, 1), (.15, .65, .38, 1), (.6, .64, .68, 1)
    b = box
    brush = [b((0,.006,-.025),(.018,.012,.14),blue), b((0,.008,.067),(.022,.016,.044),white)]
    brush += [b((x,.023,z),(.004,.014,.008),white) for x in (-.006,0,.006) for z in (.054,.066,.078)]
    paste = [b((0,.011,0),(.032,.022,.11),white),b((0,.023,0),(.024,.002,.06),green),b((0,.010,.061),(.018,.020,.012),blue)]
    def pump(color, height):
        return [b((0,(height-.025)/2,0),(.055,height-.025,.045),color),
                b((0,height-.020,0),(.014,.020,.014),white),b((.014,height-.008,0),(.045,.012,.018),gray)]
    rest = [b((0,.005,0),(.05,.01,.21),blue),b((-.022,.012,0),(.006,.014,.21),white),b((.022,.012,0),(.006,.014,.21),white)]
    receiver = [b((0,.005,0),(.32,.01,.29),gray),b((-.155,.04,0),(.01,.07,.29),gray),b((.155,.04,0),(.01,.07,.29),gray),b((0,.04,-.14),(.30,.07,.01),gray),b((0,.04,.14),(.30,.07,.01),gray)]
    basin = [b((0,.008,0),(.46,.016,.34),white),b((-.225,.055,0),(.01,.11,.34),white),b((.225,.055,0),(.01,.11,.34),white),b((0,.055,-.165),(.44,.11,.01),white),b((0,.055,.165),(.44,.11,.01),white),b((0,.018,0),(.035,.004,.035),gray)]
    faucet = [b((0,.10,0),(.035,.20,.035),gray),b((.055,.19,0),(.11,.025,.035),gray),b((.10,.17,0),(.025,.05,.035),gray)]
    mirror = [b((0,.25,0),(.46,.50,.015),gray),b((0,.25,.010),(.42,.46,.004),(.72,.85,.90,1))]
    return {'toothbrush':(brush,[0,.006,-.025],[0,.030,.075]),
            'toothpaste':(paste,[0,.011,-.02],[0,.010,.068]),
            'face_cleanser':(pump(green,.16),[0,.065,0],[.025,.152,0]),
            'moisturizer':(pump((.92,.66,.52,1),.13),[0,.05,0],[.025,.122,0]),
            'brush_rest':(rest,None,None),'towel_receiver_fixture':(receiver,None,None),
            'basin_fixture':(basin,None,None),'faucet_fixture':(faucet,None,None),'mirror_fixture':(mirror,None,None)}


def build(repo, output):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for key, (parts, grip, tip) in definitions().items():
        folder = output/key; folder.mkdir()
        mesh = folder/'mesh.glb'; mesh.write_bytes(glb(parts))
        config = folder/(key+'.object_config.json')
        config.write_text(json.dumps(dict(render_asset='mesh.glb', collision_asset='mesh.glb', scale=[1,1,1],
            up=[0,1,0], front=[1,0,0], requires_lighting=True, mass=.1, COM=[0,0,0]),indent=2)+'\n')
        xyz = [v for part in parts for v in part[0]]
        rows.append(dict(id=key, root='repository', mesh=mesh.relative_to(repo).as_posix(),
            object_config=config.relative_to(repo).as_posix(), mesh_sha256=hashlib.sha256(mesh.read_bytes()).hexdigest(),
            config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(), grip_local_m=grip, tip_local_m=tip,
            bounds_min_m=[min(v[i] for v in xyz) for i in range(3)],
            bounds_max_m=[max(v[i] for v in xyz) for i in range(3)], native_validated=False,
            license='CC0-1.0', source='Original procedural geometry by this project',
            semantics='Rigid closed prop; no fluid, cloth, oral contact or medical efficacy.'))
    license_file = output/'LICENSE.txt'
    license_file.write_text('Original procedural hygiene geometry/textures: CC0-1.0.\nhttps://creativecommons.org/publicdomain/zero/1.0/\nDoes not relicense the reused towel, cup, native scene or motion resources.\n')
    manifest = dict(schema_version=1, scenario_id='after_work_hygiene_v1', stage='CPU_ASSETS_AUTHORED',
                    native_ready=False, builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), assets=rows,
                    rights_boundary='CC0 applies only to the nine newly authored props/fixtures, not upstream resources.')
    return manifest
