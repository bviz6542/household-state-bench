"""Original concave soup bowls with stable native bodies and staged inserts.

Fill is a visual semantic abstraction: callers must separately prove real ladle
scoops before changing it. The collision hull deliberately does not simulate an
open cavity, fluids or contact. Native imports occur only when instantiated.
"""
import json
import math
from pathlib import Path

from .dinner_recipe_v8 import SOUP_BOWL_IDS, ASSET_TERMS, COLLISION_MARGIN_M
from .dinner_recipe_v5 import _write_geometry, _write_preserved

OUTER_RADIUS_M = .102
OPENING_Y_M = .078
INNER_OPENING_RADIUS_M = .092
INNER_FLOOR_Y_M = .010
LIQUID_HALF_THICKNESS_M = .002
FILL_CENTER_Y_M = {.5: .037, 1.: .061}
OUTER_PROFILE = ((0., 0.), (.045, 0.), (.050, .004), (.072, .025),
                 (.093, .055), (.102, .075), (.097, .078))
INNER_PROFILE = ((.092, .072), (.085, .052), (.065, .026), (.043, .010), (0., .010))
MATERIALS = {'ceramic': (.88, .92, .93), 'rim': (.12, .22, .32),
             'glaze': (.95, .96, .94), 'soup': (.94, .44, .10)}


def inner_radius_at_y(height):
    points = ((.010, .043), (.026, .065), (.052, .085), (.072, .092))
    if not math.isfinite(height) or not points[0][0] <= height <= points[-1][0]:
        raise ValueError('Height must lie within the actual inner wall')
    for (y0, r0), (y1, r1) in zip(points, points[1:]):
        if height <= y1:
            return r0+(r1-r0)*(height-y0)/(y1-y0)
    return points[-1][1]


def _revolve(profile, *, segments=48, materials=None):
    if type(segments) is not int or not 16 <= segments <= 128:
        raise ValueError('16..128 radial segments required')
    vertices, rings, faces = [], [], []
    for radius, height in profile:
        count = 1 if radius == 0 else segments
        ring = []
        for j in range(count):
            ring.append(len(vertices)); angle = 2*math.pi*j/segments
            vertices.append((radius*math.cos(angle), height, radius*math.sin(angle)))
        rings.append(ring)
    for i, (a, b) in enumerate(zip(rings, rings[1:])):
        material = materials[i] if materials else 'soup'
        for j in range(segments):
            k = (j+1) % segments
            face = (a[0], b[j], b[k]) if len(a) == 1 else (a[j], b[0], a[k]) if len(b) == 1 else (a[j], b[j], b[k], a[k])
            faces.append((material, face))
    dimensions = [max(p[i] for p in vertices)-min(p[i] for p in vertices) for i in range(3)]
    return dict(vertices=vertices, faces=faces, materials=MATERIALS, dimensions=dimensions)


def soup_bowl_geometry(*, collision=False, segments=48):
    if collision:
        profile = ((0., 0.), (.045, 0.), (.102, .075), (.097, .078), (0., .078))
        return _revolve(profile, segments=segments, materials=['ceramic']*4)
    profile = OUTER_PROFILE+INNER_PROFILE
    colors = ['ceramic']*5+['rim']*2+['glaze']*4
    return _revolve(profile, segments=segments, materials=colors)


def liquid_geometry(fraction, *, segments=48):
    if isinstance(fraction, bool) or fraction not in FILL_CENTER_Y_M:
        raise ValueError('Only half or full soup visual geometry is defined')
    level = FILL_CENTER_Y_M[fraction]
    radius = inner_radius_at_y(level-LIQUID_HALF_THICKNESS_M)-.002
    geometry = _revolve(((0., -.002), (radius, -.002), (radius, .002), (0., .002)), segments=segments)
    geometry.update(center_y_m=level, top_y_m=level+.002, radius_m=radius)
    return geometry


def next_fill_fraction(current, requested):
    stages = (0., .5, 1.)
    if any(isinstance(value, bool) or value not in stages for value in (current, requested)):
        raise ValueError('Fill stage must be exactly 0, .5 or 1')
    if stages.index(requested) not in (stages.index(current), stages.index(current)+1):
        raise ValueError('One actual scoop stage at a time; fill cannot regress or skip')
    return float(requested)


def write_soup_bowl_assets(asset_dir):
    root = Path(asset_dir).resolve(); root.mkdir(parents=True, exist_ok=True)
    geometry = {'soup_bowl': soup_bowl_geometry(), 'soup_bowl_collision': soup_bowl_geometry(collision=True),
                'soup_half': liquid_geometry(.5), 'soup_full': liquid_geometry(1.)}
    for name, mesh in geometry.items():
        _write_geometry(root/(name+'.obj'), mesh)
    configs = {}
    for name in ('soup_bowl', 'soup_half', 'soup_full'):
        config = dict(render_asset=name+'.obj', collision_asset=('soup_bowl_collision' if name == 'soup_bowl' else name)+'.obj',
                      mass=.18 if name == 'soup_bowl' else .001, is_collidable=name == 'soup_bowl',
                      margin=COLLISION_MARGIN_M, compute_COM_from_shape=False, COM=[0., 0., 0.],
                      requires_lighting=True, up=[0, 1, 0], front=[0, 0, -1])
        _write_preserved(root/(name+'.object_config.json'), json.dumps(config, indent=2)+'\n')
        configs[name] = config
    receipt = dict(schema='dinner_v8_original_soup_bowl_assets_v1', source_module='src/household_state_bench/dinner_bowls_v8.py',
                   original_project_geometry=True, external_meshes_used=False, units='metres', terms=ASSET_TERMS,
                   origin='bottom center; no handle/spout or ornament above opening', outer_radius_m=OUTER_RADIUS_M,
                   opening_y_m=OPENING_Y_M, inner_opening_radius_m=INNER_OPENING_RADIUS_M,
                   render_has_open_concave_interior=True, collision='closed outer grasp hull; no physical cavity/contact/fluid simulation',
                   configs=configs, insert_stages={str(f):dict(center_y_m=FILL_CENTER_Y_M[f], radius_m=liquid_geometry(f)['radius_m']) for f in (.5, 1.)},
                   insert_instances_per_bowl=2, insert_ids_precreated_and_stable=True, native_layout_validated=False)
    _write_preserved(root/'manifest.json', json.dumps(receipt, indent=2)+'\n')
    return receipt


class SoupBowlVisuals:
    def __init__(self, env, asset_dir, *, initial_positions):
        import habitat_sim as hs
        import magnum as mn
        from .dinner_stir_motion_v7 import bind_native_drawable_frame
        if set(initial_positions) != set(SOUP_BOWL_IDS):
            raise ValueError('Exact two initial bowl positions required')
        if any(len(p) != 3 or not all(math.isfinite(float(v)) for v in p) for p in initial_positions.values()):
            raise ValueError('Finite world bowl positions required')
        self.sim = env.sim if hasattr(env, 'sim') else env
        self.root = Path(asset_dir).resolve(); self.receipt = write_soup_bowl_assets(self.root)
        self.bowls, self.liquid_props, self.fractions, self._ids, self._frames = {}, {}, {}, {}, {}
        manager = self.sim.get_object_template_manager(); rom = self.sim.get_rigid_object_manager(); created = []
        try:
            for key in SOUP_BOWL_IDS:
                self.liquid_props[key] = {}
                for fraction, mesh in ((0., 'soup_bowl'), (.5, 'soup_half'), (1., 'soup_full')):
                    config = self.receipt['configs'][mesh]
                    attributes = hs.attributes.ObjectAttributes('dinner_v8_'+key+'_'+mesh)
                    attributes.render_asset_handle = str(self.root/config['render_asset'])
                    attributes.collision_asset_handle = str(self.root/config['collision_asset'])
                    attributes.mass = config['mass']; attributes.is_collidable = config['is_collidable']
                    attributes.compute_COM_from_shape = False; attributes.com = mn.Vector3.zero_init()
                    attributes.margin = COLLISION_MARGIN_M
                    obj = rom.add_object_by_template_id(manager.register_template(attributes))
                    if obj is None:raise RuntimeError('Native soup bowl/insert creation failed')
                    created.append(obj); obj.motion_type = hs.physics.MotionType.KINEMATIC
                    obj.collidable = config['is_collidable']
                    self._frames[obj.object_id] = bind_native_drawable_frame(obj)[0]
                    self._ids[(key, fraction)] = int(obj.object_id)
                    if fraction == 0:
                        bounds = obj.collision_shape_aabb
                        low, high = [float(v) for v in bounds.min], [float(v) for v in bounds.max]
                        if not all(math.isfinite(v) for v in low+high) or not all(b > a for a,b in zip(low,high)):
                            raise RuntimeError('Native bowl collision bounds must be finite and nonempty')
                        obj.translation = mn.Vector3(initial_positions[key]); self.bowls[key] = obj
                    else:self.liquid_props[key][fraction] = obj
                self.fractions[key] = 0.
            self.update()
            _write_preserved(self.root/'native_bowls.json', json.dumps(self.audit(), indent=2)+'\n')
        except BaseException:
            for obj in created:rom.remove_object_by_id(obj.object_id)
            raise

    def set_fill_fraction(self, bowl_id, fraction):
        if bowl_id not in self.bowls:raise ValueError('Unknown soup bowl ID')
        self.fractions[bowl_id] = next_fill_fraction(self.fractions[bowl_id], fraction)
        self.update(bowl_id)
        return self.audit(bowl_id)

    def fill(self, bowl_id):
        """Display the second acknowledged scoop; half stage must already exist."""
        return self.set_fill_fraction(bowl_id, 1.)

    def update(self, bowl_id=None):
        import magnum as mn
        before = float(self.sim.get_world_time())
        for key in SOUP_BOWL_IDS if bowl_id is None else (bowl_id,):
            bowl = self.bowls[key]
            if int(bowl.object_id) != self._ids[(key, 0.)]:raise RuntimeError('Soup bowl native identity changed')
            world = bowl.transformation @ self._frames[bowl.object_id]
            for stage, prop in self.liquid_props[key].items():
                if int(prop.object_id) != self._ids[(key, stage)]:raise RuntimeError('Soup insert native identity changed')
                prop.transformation = (world @ mn.Matrix4.translation(mn.Vector3(0., FILL_CENTER_Y_M[stage], 0.))
                    @ self._frames[prop.object_id].inverted()) if self.fractions[key] == stage else mn.Matrix4.translation(mn.Vector3(0., -1000., 0.))
        if float(self.sim.get_world_time()) != before:raise RuntimeError('Bowl visual update advanced native time')

    def audit(self, bowl_id=None):
        import magnum as mn
        def one(key):
            bowl = self.bowls[key]; fraction = self.fractions[key]
            bounds = bowl.collision_shape_aabb
            result = dict(bowl_id=key, bowl_native_id=int(bowl.object_id), fill_fraction=fraction,
                bowl_position=list(float(v) for v in bowl.translation), liquid_prop_id=None,
                liquid_prop_ids={str(f):int(p.object_id) for f,p in self.liquid_props[key].items()},
                collision_margin_m=COLLISION_MARGIN_M, collision_bounds_min=list(bounds.min), collision_bounds_max=list(bounds.max),
                visual_semantic_fill_not_fluid=True, physical_contact_validated=False,
                geometry_source_module='src/household_state_bench/dinner_bowls_v8.py', asset_manifest=str(self.root/'manifest.json'))
            if fraction:
                prop = self.liquid_props[key][fraction]; transform = prop.transformation @ self._frames[prop.object_id]
                inverse = (bowl.transformation @ self._frames[bowl.object_id]).inverted()
                points = [inverse.transform_point(transform.transform_point(mn.Vector3(p))) for p in liquid_geometry(fraction)['vertices']]
                margin = min(inner_radius_at_y(float(p[1]))-math.hypot(float(p[0]),float(p[2])) for p in points)
                expected = bowl.transformation @ self._frames[bowl.object_id] @ mn.Matrix4.translation(mn.Vector3(0., FILL_CENTER_Y_M[fraction], 0.))
                error = max(math.dist(list(expected.transform_point(mn.Vector3(p))), list(transform.transform_point(mn.Vector3(p))))
                            for p in ((0.,0.,0.), (.05,0.,0.), (0.,.01,0.)))
                result.update(liquid_prop_id=int(prop.object_id), bowl_internal_liquid_margin_m=margin,
                    liquid_attached_transform_error_m=error, liquid_geometry_inside_visual_bowl=margin >= .0015,
                    liquid_surface_world=list(transform.transform_point(mn.Vector3(0., LIQUID_HALF_THICKNESS_M, 0.))))
            return result
        return {key:one(key) for key in SOUP_BOWL_IDS} if bowl_id is None else one(bowl_id)
