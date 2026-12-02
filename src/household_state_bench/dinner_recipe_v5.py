"""Five-ingredient soup recipe and original procedural carrot/onion assets.

CPU-safe geometry authoring; Habitat imports occur only in the native factory.
These rigid ingredients can be transported and held. Washing, cutting and soup
membership remain explicitly authored abstractions, not deformable food physics.
"""
import hashlib
import json
import math
from pathlib import Path

SCENARIO_ID = 'dinner_preparation_v5'
INGREDIENT_IDS = ('tomato_a', 'tomato_b', 'potato', 'carrot', 'onion')
TABLE_SETTING_IDS = ('plate_1', 'plate_2', 'spoon_1', 'spoon_2', 'napkin_1', 'napkin_2', 'bread_side')
FINAL_DINING_IDS = ('meal_pot',) + TABLE_SETTING_IDS
WASH_SECONDS, CHOP_SECONDS, COOK_SECONDS = 5., 4., 25.
REQUIRE_HUMAN_STIR = True
COLLISION_MARGIN_M = .002
LABELS = dict(tomato_a='토마토 1', tomato_b='토마토 2', potato='감자', carrot='당근', onion='양파',
              plate_1='앞접시 1', plate_2='앞접시 2', spoon_1='수저 1', spoon_2='수저 2',
              napkin_1='냅킨 1', napkin_2='냅킨 2', bread_side='빵', meal_pot='채소 수프 냄비')
TEMPLATE_KEYS = dict(tomato_a='tomato', tomato_b='tomato', potato='potato',
                     carrot='procedural_carrot_v5', onion='procedural_onion_v5')
# Setup-only proposals. Native shelf containment/support/non-overlap must pass.
INGREDIENT_OFFSETS = dict(tomato_a=(-.12, -.08), tomato_b=(0., -.08), potato=(.12, -.08),
                          carrot=(-.04, .08), onion=(.11, .08))
ASSET_TERMS = 'Original project-generated geometry; repository LICENSE.md applies (private research collaboration, no repository-wide open-source grant).'


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _lathe(profile, axis, material, *, slices=28):
    """Closed outward-wound rings; tuples are axial coordinate and two radii."""
    vertices, faces = [], []
    for coordinate, r1, r2 in profile:
        for i in range(slices):
            angle = 2 * math.pi * i / slices
            vertices.append((coordinate, r1*math.cos(angle), r2*math.sin(angle)) if axis == 'x'
                            else (r1*math.cos(angle), coordinate, r2*math.sin(angle)))
    for ring in range(len(profile)-1):
        for i in range(slices):
            a, b = ring*slices+i, ring*slices+(i+1) % slices
            c, d = b+slices, a+slices
            winding = (a, b, c, d) if axis == 'x' else (a, d, c, b)
            faces.append((material(ring, i), winding))
    for end, ring in ((0, 0), (1, len(profile)-1)):
        coordinate = profile[ring][0]
        center = len(vertices)
        vertices.append((coordinate, 0., 0.) if axis == 'x' else (0., coordinate, 0.))
        for i in range(slices):
            a, b = ring*slices+i, ring*slices+(i+1) % slices
            winding = (center, b, a) if (axis == 'x') == (end == 0) else (center, a, b)
            faces.append((material(ring, i), winding))
    return vertices, faces


def _append(target, part):
    vertices, faces = target
    other_vertices, other_faces = part
    offset = len(vertices)
    vertices.extend(other_vertices)
    faces.extend((material, tuple(i+offset for i in face)) for material, face in other_faces)


def _stem(start, end, radius, material):
    """Closed short green/brown cylinder, with its own harmless render seam."""
    direction = [end[i]-start[i] for i in range(3)]
    length = math.sqrt(sum(v*v for v in direction))
    unit = [v/length for v in direction]
    reference = (0., 1., 0.) if abs(unit[1]) < .9 else (1., 0., 0.)
    cross = lambda a, b: (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    side = cross(unit, reference)
    size = math.sqrt(sum(v*v for v in side))
    side = [v/size for v in side]
    up = cross(unit, side)
    vertices, faces = _lathe(((0., radius, radius), (length, radius*.45, radius*.45)), 'x', lambda r, i: material, slices=8)
    transformed = [tuple(start[j]+unit[j]*x+side[j]*y+up[j]*z for j in range(3)) for x, y, z in vertices]
    return transformed, faces


def procedural_food_geometry(kind, *, collision=False):
    """Return metric vertices/faces/materials without importing graphics libs."""
    _need(kind in ('carrot', 'onion'), 'Only the declared carrot/onion assets exist')
    if kind == 'carrot':
        materials = dict(carrot_orange=(.93, .31, .045), carrot_band=(.83, .235, .027),
                         leaf_green=(.17, .39, .07), leaf_light=(.28, .49, .09))
        profile = ((-.056, .019, .019), (-.036, .021, .021), (0., .016, .016),
                   (.037, .0095, .0095), (.074, .0018, .0018))
        shape = _lathe(profile, 'x', lambda r, i: 'carrot_band' if r == 1 else 'carrot_orange')
        if not collision:
            for index, end in enumerate(((-.099, .023, .011), (-.092, -.013, .022), (-.095, .009, -.022))):
                _append(shape, _stem((-.055, 0., 0.), end, .0032, 'leaf_light' if index == 1 else 'leaf_green'))
    else:
        materials = dict(onion_cream=(.88, .75, .47), onion_light=(.97, .89, .67),
                         onion_root=(.37, .24, .10), onion_neck=(.76, .65, .38))
        profile = ((-.034, .006, .006), (-.025, .027, .026), (-.010, .036, .035),
                   (.010, .035, .034), (.027, .022, .022), (.035, .005, .005))
        shape = _lathe(profile, 'y', lambda r, i: 'onion_light' if i % 7 in (0, 1) else 'onion_cream')
        if not collision:
            _append(shape, _stem((0., .032, 0.), (0., .044, 0.), .0045, 'onion_neck'))
            for z in (-.0025, .0025):
                _append(shape, _stem((0., -.032, z), (.003, -.043, z), .0013, 'onion_root'))
    vertices, faces = shape
    _need(vertices and faces and all(math.isfinite(v) for p in vertices for v in p), 'Nonfinite procedural food geometry')
    _need(all(len(face) >= 3 and len(set(face)) == len(face) and all(0 <= i < len(vertices) for i in face)
              for _, face in faces), 'Invalid procedural mesh indices')
    bounds = [[min(p[i] for p in vertices) for i in range(3)], [max(p[i] for p in vertices) for i in range(3)]]
    return dict(vertices=vertices, faces=faces, materials=materials, bounds=bounds,
                dimensions=[bounds[1][i]-bounds[0][i] for i in range(3)])


def _write_preserved(path, text):
    path = Path(path)
    raw = text.encode('utf-8')
    if path.exists():
        _need(path.is_file() and path.read_bytes() == raw, 'Preserve existing generated asset: '+str(path))
    else:
        path.write_bytes(raw)


def _write_geometry(path, geometry):
    path = Path(path)
    material = path.with_suffix('.mtl')
    _write_preserved(material, '\n'.join('newmtl %s\nKa %.4f %.4f %.4f\nKd %.4f %.4f %.4f\nKs .04 .04 .04\nNs 12' %
                     (name, *rgb, *rgb) for name, rgb in geometry['materials'].items())+'\n')
    lines = ['mtllib '+material.name, 's 1']
    lines += ['v %.7f %.7f %.7f' % p for p in geometry['vertices']]
    previous = None
    for name, face in geometry['faces']:
        if name != previous:
            lines.append('usemtl '+name)
            previous = name
        lines.append('f '+' '.join(str(i+1) for i in face))
    _write_preserved(path, '\n'.join(lines)+'\n')


def write_v5_extra_ingredient_assets(asset_dir):
    """Deterministic original meshes + explicit body collision/config receipts."""
    root = Path(asset_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    objects = {}
    for kind, mass in (('carrot', .08), ('onion', .14)):
        render, collider = procedural_food_geometry(kind), procedural_food_geometry(kind, collision=True)
        _write_geometry(root/(kind+'.obj'), render)
        _write_geometry(root/(kind+'_collision.obj'), collider)
        config = dict(render_asset=kind+'.obj', collision_asset=kind+'_collision.obj', mass=mass, margin=COLLISION_MARGIN_M,
                      is_collidable=True, requires_lighting=True, up=[0, 1, 0], front=[0, 0, -1])
        _write_preserved(root/(kind+'.object_config.json'), json.dumps(config, indent=2)+'\n')
        objects[kind] = dict(config=kind+'.object_config.json', render=kind+'.obj', collision=kind+'_collision.obj',
                             mass_kg=mass, collision_margin_m=COLLISION_MARGIN_M,
                             render_dimensions_m=render['dimensions'], collision_dimensions_m=collider['dimensions'])
    files = {p.name: dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
             for p in sorted(root.iterdir()) if p.suffix in ('.obj', '.mtl', '.json') and p.name not in ('manifest.json', 'native_objects.json')}
    receipt = dict(schema='dinner_v5_original_procedural_food_assets_v1', scenario_id=SCENARIO_ID,
                   source_module='src/household_state_bench/dinner_recipe_v5.py', original_project_geometry=True,
                   external_meshes_used=False, terms=ASSET_TERMS, units='metres', objects=objects, files=files,
                   collision_margin_m=COLLISION_MARGIN_M,
                   collision_scope='Closed body mesh with explicit 2 mm native margin; tiny leaf/root render decorations omitted from collision.',
                   native_layout_validated=False, native_grasp_validated=False, food_cutting_physics=False)
    _write_preserved(root/'manifest.json', json.dumps(receipt, indent=2)+'\n')
    return receipt


def create_v5_extra_ingredients(env, asset_dir):
    """Instantiate real native payloads; caller owns placement, transport and Env."""
    import habitat_sim
    sim = env.sim if hasattr(env, 'sim') else env
    root = Path(asset_dir).resolve()
    receipt = write_v5_extra_ingredient_assets(root)
    manager, rom = sim.get_object_template_manager(), sim.get_rigid_object_manager()
    objects, created, native = {}, [], {}
    try:
        for kind, row in receipt['objects'].items():
            attributes = habitat_sim.attributes.ObjectAttributes('dinner_v5_'+kind)
            attributes.render_asset_handle = str(root/row['render'])
            attributes.collision_asset_handle = str(root/row['collision'])
            attributes.mass, attributes.is_collidable = row['mass_kg'], True
            attributes.margin = row['collision_margin_m']
            template = manager.register_template(attributes)
            obj = rom.add_object_by_template_id(template)
            if obj is None:
                raise RuntimeError('Could not create native '+kind)
            created.append(obj)
            obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
            obj.collidable = True
            bounds = obj.collision_shape_aabb
            low, high = [float(v) for v in bounds.min], [float(v) for v in bounds.max]
            _need(all(math.isfinite(v) for v in low+high) and all(b > a for a, b in zip(low, high)), 'Invalid native food collision bounds')
            objects[kind] = obj
            native[kind] = dict(handle=obj.handle, native_id=int(obj.object_id), collision_min_m=low, collision_max_m=high,
                                motion_type='KINEMATIC', collidable=True, same_id_payload=True,
                                collision_margin_m=float(attributes.margin))
        _write_preserved(root/'native_objects.json', json.dumps(dict(native_instantiation_only=True,
                         native_layout_validated=False, native_grasp_validated=False, objects=native), indent=2)+'\n')
        return objects
    except BaseException:
        for obj in created:
            rom.remove_object_by_id(obj.object_id)
        raise
