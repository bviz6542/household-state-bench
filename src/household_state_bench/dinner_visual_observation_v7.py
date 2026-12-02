"""Fixed public kitchen source and a three-image Dinner-v7 observation.

This module supplies one composite bird image, not a hidden completion signal.
The other two images remain the caller's raw human and robot views. Candidate
selection reads public setup stations only; later capture never follows work,
people, the pot or readiness. No environment, action or model is started here.
"""
from copy import deepcopy
import json
import math
from pathlib import Path

STATION_KEYS = ('stove', 'serving_counter', 'input_counter', 'sink')
CANVAS_SIZE = (1200, 800)
PANEL_RECTS = {'global_bird': (0, 0, 600, 800), 'kitchen': (600, 100, 1200, 700)}


def _point(value):
    result = tuple(float(v) for v in value)
    if len(result) != 3 or not all(math.isfinite(v) for v in result):
        raise ValueError('Three finite public station coordinates required')
    return result


def public_stations(values):
    if set(values) != set(STATION_KEYS):
        raise ValueError('Only stove/serving_counter/input_counter/sink setup anchors are allowed')
    return {key: list(_point(values[key])) for key in STATION_KEYS}


def kitchen_candidates(values):
    stations = public_stations(values)
    stove, serving, room = (stations[k] for k in ('stove', 'serving_counter', 'input_counter'))
    center = [(stove[i] + serving[i]) * .5 for i in range(3)]
    dx, dz = room[0]-center[0], room[2]-center[2]
    length = math.hypot(dx, dz)
    if length < .05:
        raise ValueError('Public input counter must define a room-side direction')
    target = [center[0], max(stove[1], serving[1])+.16, center[2]]
    return [dict(candidate=3*i+j, eye=[center[0]+dx/length*distance,
                 max(stove[1], serving[1])+height, center[2]+dz/length*distance],
                 target=list(target), up=[0., 1., 0.], mode='fixed_public_kitchen_observation_v7')
            for i, distance in enumerate((1.9, 2.4, 2.9)) for j, height in enumerate((1.5, 1.8, 2.1))]


def _footprint(anchor):
    # An explicit nominal .32 m pot-sized patch, not a claim about full furniture bounds.
    return [[anchor[0]+x, anchor[1]+y, anchor[2]+z]
            for x in (-.16, .16) for y in (.035, .28) for z in (-.16, .16)]


def audit_station_patch(anchor, camera, ray_hits, *, target_ids=(), min_span_px=24.):
    from .family_visualization import project_world
    points = _footprint(_point(anchor))
    projected = [project_world(point, camera) for point in points]
    padded = all(p['on_screen'] and .035*camera['width'] <= p['x'] <= .965*camera['width']
                 and .035*camera['height'] <= p['y'] <= .965*camera['height'] for p in projected)
    span = [max(p[axis] for p in projected)-min(p[axis] for p in projected)
            for axis in ('x', 'y')] if all(p['on_screen'] for p in projected) else [0., 0.]
    ray_points = [[anchor[0]+x, anchor[1]+.20, anchor[2]+z]
                  for x, z in ((0., 0.), (-.12, 0.), (.12, 0.), (0., -.12), (0., .12))]
    rays = []
    for point in ray_points:
        distance = math.dist(camera['eye'], point)
        blockers = [hit for hit in ray_hits(camera['eye'], point)
                    if hit['object_id'] not in target_ids and float(hit['ray_distance']) < distance-.025]
        rays.append(dict(point=point, blockers=blockers, clear=not blockers))
    return dict(nominal_patch_m=[.32, .245, .32], projected_points=projected,
                padded=padded, span_px=span, min_span_px=min_span_px,
                pixel_span_pass=min(span) >= min_span_px, rays=rays,
                rays_clear=all(r['clear'] for r in rays), readability_validated=False)


def select_kitchen_camera(values, *, render_candidate, ray_hits, initial_pot_native_id=None):
    stations = public_stations(values)
    ignored = () if initial_pot_native_id is None else (int(initial_pot_native_id),)
    rows, best = [], None
    for candidate in kitchen_candidates(stations):
        row = dict(requested_camera=deepcopy(candidate))
        try:
            image, camera = render_candidate(deepcopy(candidate))
            if (camera['width'], camera['height']) != (600, 600) or (image.width, image.height) != (600, 600):
                raise ValueError('An actual native 600x600 kitchen source is required')
            if camera['eye'] != candidate['eye'] or camera['target'] != candidate['target']:
                raise ValueError('Rendered camera must match the setup candidate')
            patches = {key: audit_station_patch(stations[key], camera, ray_hits,
                                               target_ids=ignored if key == 'stove' else ())
                       for key in ('stove', 'serving_counter')}
            passed = all(p['padded'] and p['pixel_span_pass'] and p['rays_clear'] for p in patches.values())
            row.update(actual_camera=deepcopy(camera), patches=patches,
                       status='GEOMETRY_PASS_NOT_READABILITY' if passed else 'REJECTED_GEOMETRY_OR_OCCLUSION')
            score = min(min(p['span_px']) for p in patches.values())
            if passed and (best is None or score > best['score']):
                best = dict(score=score, camera=deepcopy(camera), image=image.copy())
        except (ValueError, KeyError, TypeError, RuntimeError) as error:
            row.update(status='REJECTED_AUDIT_ERROR', error=type(error).__name__+': '+str(error))
        rows.append(row)
    return dict(camera=None if best is None else best['camera'], image=None if best is None else best['image'],
                audit=dict(schema='dinner_fixed_kitchen_selection_v7',
                    status='GEOMETRY_SELECTED_READABILITY_UNVALIDATED' if best else 'NOT_SELECTED',
                    public_setup_stations=stations, candidates=rows, candidate_count=9,
                    initial_pot_surface_ids_ignored=list(ignored), footprint_frozen_after_setup=True,
                    state_or_readiness_used=False, human_or_pot_tracking=False, model_queries=0))


def _letterbox(image, rectangle):
    left, top, right, bottom = rectangle
    if image.width <= 0 or image.height <= 0:
        raise ValueError('Positive source image size required')
    scale = min((right-left)/image.width, (bottom-top)/image.height)
    width, height = max(1, round(image.width*scale)), max(1, round(image.height*scale))
    x, y = left+(right-left-width)//2, top+(bottom-top-height)//2
    return dict(source_size=[image.width, image.height], panel_rect=list(rectangle),
                content_rect=[x, y, x+width, y+height], resized_size=[width, height],
                source_to_composite_affine=[[width/image.width, 0., float(x)],
                                            [0., height/image.height, float(y)], [0., 0., 1.]],
                letterbox_color=[0, 0, 0])


def compose_bird_observation(global_bird, kitchen):
    """No labels/state text are drawn, and neither input image is overwritten."""
    from PIL import Image
    canvas = Image.new('RGB', CANVAS_SIZE, (0, 0, 0))
    panels = {}
    for key, source in (('global_bird', global_bird), ('kitchen', kitchen)):
        transform = _letterbox(source, PANEL_RECTS[key])
        resized = source.convert('RGB').resize(tuple(transform['resized_size']), Image.Resampling.LANCZOS)
        canvas.paste(resized, tuple(transform['content_rect'][:2]))
        panels[key] = transform
    return canvas, dict(schema='dinner_bird_composite_v7', image_size=list(CANVAS_SIZE),
                        panels=panels, has_single_world_projection=False,
                        source_view_count=2, model_image_count=1, dynamic_text=False,
                        progress_or_readiness_drawn=False, originals_overwritten=False)


class FixedKitchenObservation:
    def __init__(self, sim, out, public_setup_stations, *, initial_pot_native_id=None):
        from habitat.sims.habitat_simulator.debug_visualizer import DebugVisualizer
        self.sim, self.out = sim, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.visualizer = DebugVisualizer(sim, resolution=(600, 600))
        self.camera = None
        self.closed = False
        self.sequence = 0
        self.records = (self.out/'kitchen_capture_metadata.jsonl').open('x', encoding='utf-8')
        try:
            selection = select_kitchen_camera(public_setup_stations, render_candidate=self._render,
                ray_hits=self._rays, initial_pot_native_id=initial_pot_native_id)
            self.camera = deepcopy(selection['camera']); self._frozen = deepcopy(self.camera)
            with (self.out/'kitchen_selection.json').open('x', encoding='utf-8') as stream:
                json.dump(selection['audit'], stream, indent=2, allow_nan=False)
            if selection['image'] is not None:
                selection['image'].save(self.out/'kitchen_setup.png')
        except BaseException:
            self.close()
            raise

    def _render(self, camera):
        import magnum as mn
        from .family_visualization import _render
        before = float(self.sim.get_world_time())
        image, actual = _render(self.visualizer, camera, mn.Vector3)
        if float(self.sim.get_world_time()) != before:
            raise RuntimeError('Kitchen rendering advanced native time')
        return image, actual

    def _rays(self, eye, target):
        import magnum as mn
        import habitat_sim as hs
        delta = [target[i]-eye[i] for i in range(3)]; distance = math.sqrt(sum(v*v for v in delta))
        if distance < 1e-6:
            raise ValueError('Nonzero native ray required')
        hits = self.sim.cast_ray(hs.geo.Ray(mn.Vector3(eye), mn.Vector3([v/distance for v in delta])), max_distance=distance).hits
        return [dict(object_id=int(h.object_id), ray_distance=float(h.ray_distance)) for h in hits]

    def capture(self, *, tick, native_time, global_bird_image, global_bird_camera):
        if self.closed or type(tick) is not int or tick < 0:
            raise ValueError('Open recorder and nonnegative native tick required')
        now = float(native_time)
        if not math.isfinite(now) or abs(float(self.sim.get_world_time())-now) > 1e-6:
            raise RuntimeError('Capture must use the actual current native time')
        if (global_bird_camera.get('capture_tick') != tick or
                abs(float(global_bird_camera.get('capture_native_time_seconds', float('inf')))-now) > 1e-6):
            raise ValueError('Global source must carry the same actual capture tick/time')
        if (global_bird_camera.get('width'), global_bird_camera.get('height')) != (global_bird_image.width, global_bird_image.height):
            raise ValueError('Global raw image dimensions disagree with its camera')
        if self.camera != self._frozen:
            raise RuntimeError('Kitchen camera changed after setup')
        if self.camera is None:
            return dict(image=None, raw_global_bird=global_bird_image.copy(), raw_kitchen=None,
                        metadata=dict(status='NOT_SELECTED', tick=tick, native_time_seconds=now,
                                      model_queries=0, no_raw_source_substitution=True))
        kitchen, camera = self._render(self.camera)
        if any(camera[k] != self._frozen[k] for k in ('eye', 'target', 'view', 'projection', 'width', 'height')):
            raise RuntimeError('Actual kitchen camera drifted')
        image, composite = compose_bird_observation(global_bird_image, kitchen)
        metadata = dict(status='CAPTURED_NOT_READABILITY_VALIDATED', sequence=self.sequence,
            tick=tick, native_time_seconds=now, source_cameras=dict(global_bird=deepcopy(global_bird_camera), kitchen=deepcopy(camera)),
            composite=composite, total_proposed_model_images=3, total_policy_source_views=4,
            model_queries=0, dynamic_state_text=False)
        self.records.write(json.dumps(metadata, allow_nan=False)+'\n'); self.records.flush(); self.sequence += 1
        return dict(image=image, raw_global_bird=global_bird_image.copy(), raw_kitchen=kitchen, metadata=metadata)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.records.close()
        self.visualizer.remove_dbv_agent()


# Spelling compatibility for the initial integration note; prefer the class above.
fixedKichenObservation = FixedKitchenObservation
