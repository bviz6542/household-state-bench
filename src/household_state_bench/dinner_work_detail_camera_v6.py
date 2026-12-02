"""Fixed native hand/tool detail sources, operator QA only; never model input.

Candidate poses use public setup anchors only. Actual later work can fail the
framing/occlusion audit; the camera never follows a person, tool or task state.
Importing this module needs no native simulator, PIL or NumPy.
"""
from copy import deepcopy
import json
import math
from pathlib import Path


def _point(value):
    result = tuple(float(v) for v in value)
    if len(result) != 3 or not all(math.isfinite(v) for v in result):
        raise ValueError('Three finite world coordinates required')
    return result


def detail_candidates(stations, kind):
    """Nine fixed room-side poses; no current actor or hidden workflow input."""
    if kind not in ('chop', 'stir'):
        raise ValueError('Expected chop or stir detail kind')
    anchor = _point(stations['chopping_board' if kind == 'chop' else 'stove'])
    counter = _point(stations['input_counter'])
    dx, dz = counter[0]-anchor[0], counter[2]-anchor[2]
    length = math.hypot(dx, dz)
    if length < .01:
        raise ValueError('Public room-side direction is degenerate')
    forward, side = (dx/length, dz/length), (-dz/length, dx/length)
    target = [anchor[0], anchor[1]+.18, anchor[2]]
    return [dict(candidate=i*3+j, eye=[target[0]+forward[0]*distance+side[0]*lateral,
                 anchor[1]+.52, target[2]+forward[1]*distance+side[1]*lateral],
                 target=list(target), mode='fixed_public_operator_work_detail_v6')
            for i, distance in enumerate((.42, .55, .72)) for j, lateral in enumerate((0., -.18, .18))]


def _envelope(stations, kind):
    anchor = _point(stations['chopping_board' if kind == 'chop' else 'stove'])
    return [[anchor[0]+x, anchor[1]+y, anchor[2]+z]
            for x in (-.24, .24) for y in (.025, .39) for z in (-.21, .21)]


def audit_points(points, camera, ray_hits, *, endpoint_allowance=.018, target_ids=()):
    """All projected bounds corners and all actual unobstructed rays required.

    Only the named target's own surfaces may be ignored, never the entire actor.
    A torso, hood or fixture in front remains an occluder.
    """
    from .family_visualization import project_world
    eye = _point(camera['eye']); rows = []
    for point in points:
        point = _point(point); projected = project_world(point, camera)
        length = math.sqrt(sum((point[i]-eye[i])**2 for i in range(3)))
        hits = ray_hits(eye, point)
        blockers = [h for h in hits if h['object_id'] not in target_ids and h['ray_distance'] < length-endpoint_allowance]
        framed = bool(projected['on_screen'] and .025*camera['width'] <= projected['x'] <= .975*camera['width']
                      and .025*camera['height'] <= projected['y'] <= .975*camera['height'])
        rows.append(dict(point=list(point), projection=projected, framed=framed,
                         ray_clear=not blockers, blockers=blockers))
    return dict(points=rows, all_in_frame=bool(rows) and all(r['framed'] for r in rows),
                all_rays_clear=bool(rows) and all(r['ray_clear'] for r in rows),
                endpoint_allowance_m=endpoint_allowance, ignored_target_surface_ids=list(target_ids), readability_validated=False)


class WorkDetailRecorder:
    def __init__(self, sim, out, stations, knife_pot_ids=None):
        from habitat.sims.habitat_simulator.debug_visualizer import DebugVisualizer
        self.sim, self.out = sim, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.ids = dict(knife_pot_ids or {})
        self.stations = {k:list(_point(stations[k])) for k in ('chopping_board', 'stove', 'input_counter')}
        self.visualizers, self.cameras, self.frozen = {}, {}, {}
        self.records = (self.out/'work_detail_metadata.jsonl').open('x', encoding='utf-8')
        try:
            for kind in ('chop', 'stir'):
                self.visualizers[kind] = DebugVisualizer(sim, resolution=(400, 600))
                rows = []; selected = None
                anchor = self.stations['chopping_board' if kind == 'chop' else 'stove']
                ray_points = [[anchor[0]+x, anchor[1]+(.29 if kind == 'stir' else .16), anchor[2]+z]
                              for x, z in ((0., 0.), (-.12, 0.), (.12, 0.), (0., -.10), (0., .10))]
                for candidate in detail_candidates(self.stations, kind):
                    image, camera = self._render(kind, candidate)
                    audit = audit_points(_envelope(self.stations, kind), camera, self._rays)
                    fixture = audit_points(ray_points, camera, self._rays)
                    row = dict(camera=camera, bounds_projection=audit, open_hand_space_rays=fixture)
                    rows.append(row)
                    if selected is None and audit['all_in_frame'] and fixture['all_rays_clear']:
                        selected = camera
                        image.save(self.out/('work_detail_'+kind+'_setup.png'))
                self.cameras[kind] = selected
                self.frozen[kind] = deepcopy(selected)
                with (self.out/('work_detail_'+kind+'_selection.json')).open('x', encoding='utf-8') as stream:
                    json.dump(dict(operator_only=True, model_input=False, stations=self.stations,
                                   selected=selected, candidates=rows, footprint_fixed=True,
                                   status='SELECTED_READABILITY_UNVALIDATED' if selected else 'NOT_SELECTED'), stream, indent=2)
        except BaseException:
            self.close()
            raise

    def _render(self, kind, camera):
        import magnum as mn
        from .family_visualization import _render
        before = float(self.sim.get_world_time())
        image, metadata = _render(self.visualizers[kind], camera, mn.Vector3)
        if float(self.sim.get_world_time()) != before:
            raise RuntimeError('Detail rendering advanced native time')
        if (image.width, image.height) != (600, 400):
            raise RuntimeError('Work detail must be native 600x400')
        return image, metadata

    def _rays(self, eye, target):
        import magnum as mn
        import habitat_sim as hs
        delta = [target[i]-eye[i] for i in range(3)]
        length = math.sqrt(sum(v*v for v in delta))
        if length < 1e-6:
            return [dict(object_id=None, ray_distance=0.)]
        hits = self.sim.cast_ray(hs.geo.Ray(mn.Vector3(eye), mn.Vector3([v/length for v in delta])), max_distance=length).hits
        return [dict(object_id=int(h.object_id), ray_distance=float(h.ray_distance)) for h in hits]

    @staticmethod
    def _bounds(box, transform):
        import magnum as mn
        points = [list(transform.transform_point(mn.Vector3(x, y, z))) for x in (box.min[0], box.max[0])
                  for y in (box.min[1], box.max[1]) for z in (box.min[2], box.max[2])]
        points = [list(_point(p)) for p in points]
        if max(math.dist(points[0], p) for p in points) <= 1e-5:
            raise ValueError('Empty native bounds')
        return points

    def _current_geometry(self, kind, supplied):
        geometry, errors, target_ids = {}, {}, {}
        human = self.sim.agents_mgr[1].articulated_agent
        for index, label in enumerate(('left_hand', 'right_hand')):
            try:
                node = human.sim_obj.get_link_scene_node(human.params.ee_links[index])
                transform = node.absolute_transformation
                transform = transform() if callable(transform) else transform
                geometry[label] = self._bounds(node.cumulative_bb, transform)
                side = 'left' if index == 0 else 'right'
                target_ids[label] = [int(oid) for oid, link in human.sim_obj.link_object_ids.items()
                    if int(link) == human.params.ee_links[index] or (side in human.sim_obj.get_link_name(link).lower()
                    and any(part in human.sim_obj.get_link_name(link).lower() for part in ('finger', 'thumb', 'index', 'middle', 'ring', 'pinky', 'hand', 'wrist')))]
            except (AttributeError, ValueError, RuntimeError) as error:
                geometry[label] = [list(_point(human.ee_transform(index).translation))]
                errors[label] = 'NATIVE_HAND_BOUNDS_UNAVAILABLE: '+str(error)
        for label in (('food', 'knife') if kind == 'chop' else ('pot', 'ladle')):
            try:
                obj = supplied.get(label)
                if obj is None and label in self.ids:
                    obj = self.sim.get_rigid_object_manager().get_object_by_id(self.ids[label])
                geometry[label] = self._bounds(obj.collision_shape_aabb, obj.transformation)
                target_ids[label] = [int(obj.object_id)]
            except (AttributeError, ValueError, RuntimeError) as error:
                errors[label] = 'NATIVE_OBJECT_BOUNDS_UNAVAILABLE: '+str(error)
        return geometry, errors, target_ids

    def capture(self, kind, *, tick, native_time, object_positions=None):
        if kind not in self.cameras:
            raise ValueError('Expected chop or stir detail kind')
        if abs(float(self.sim.get_world_time())-float(native_time)) > 1e-6:
            raise RuntimeError('Detail must render the actual requested native instant')
        if self.cameras[kind] != self.frozen[kind]:
            raise RuntimeError('Fixed work-detail footprint changed')
        camera = self.cameras[kind]
        audit = dict(operator_only=True, model_input=False, tick=int(tick), native_time_seconds=float(native_time),
                     kind=kind, visibility_pass=False, readability_validated=False, camera_follows_work=False)
        image = None
        if camera is None:
            audit['status'] = 'NOT_SELECTED_AT_SETUP'
        else:
            image, actual = self._render(kind, camera)
            if any(actual[k] != camera[k] for k in ('view', 'projection', 'eye', 'target')):
                raise RuntimeError('Actual detail camera changed after setup')
            geometry, errors, target_ids = self._current_geometry(kind, object_positions or {})
            checks = {k:audit_points(points, actual, self._rays, target_ids=target_ids.get(k, ())) for k, points in geometry.items()}
            passed = not errors and all(v['all_in_frame'] and v['all_rays_clear'] for v in checks.values())
            audit.update(status='GEOMETRY_PASS_NOT_READABILITY' if passed else 'FAILED_FRAMING_BOUNDS_OR_OCCLUSION',
                         visibility_pass=passed, measured_geometry=checks, measurement_errors=errors)
        self.records.write(json.dumps(dict(audit, camera=camera), ensure_ascii=False)+'\n'); self.records.flush()
        return dict(image=image, camera=deepcopy(camera), audit=audit, operator_only=True, model_input=False)

    def close(self):
        if not self.records.closed:
            self.records.close()
        for visualizer in self.visualizers.values():
            visualizer.remove_dbv_agent()
        self.visualizers.clear()
