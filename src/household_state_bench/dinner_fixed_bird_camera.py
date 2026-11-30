"""Bounded fixed dinner-camera geometry selection, not a readability verdict.

Only public setup geometry and injected actual render/ray callbacks are read.
No Habitat import, environment construction, object/actor mutation or flow/policy
access occurs here. The caller freezes the selected camera for the whole run.
"""
from copy import deepcopy
import math


STATION_NAMES = frozenset(('fridge', 'input_counter', 'sink', 'chopping_board', 'stove', 'cupboard', 'dining_table'))
POT_HULL_EXCLUSION_REASON = ('Only the same pot native ID is excluded: its authored convex collision proxy '
    'fills the visible open bowl. This prevents false collision-hull occlusion; visible rim/contents still require raw-pixel review.')


def _point(value):
    point = tuple(float(v) for v in value)
    if len(point) != 3 or not all(math.isfinite(v) for v in point):
        raise ValueError('Three finite public world coordinates required')
    return point


def validate_public_geometry(geometry):
    if not isinstance(geometry, dict) or set(geometry) != {'station_anchors', 'dining_receptacles', 'pot_contents_points', 'pot_native_id'}:
        raise ValueError('Only explicit public fixed geometry is accepted')
    stations = geometry['station_anchors']
    if set(stations) != STATION_NAMES:
        raise ValueError('All seven public station anchors required')
    stations = {key:_point(stations[key]) for key in sorted(stations)}
    recs = geometry['dining_receptacles']
    if not isinstance(recs, (tuple, list)) or not recs:
        raise ValueError('At least one actual dining receptacle world bounds required')
    result = []
    for rec in recs:
        if not isinstance(rec, dict) or set(rec) != {'id', 'world_corners'} or not isinstance(rec['id'], str) or not rec['id']:
            raise ValueError('Named dining bounds with transformed world corners required')
        corners = tuple(_point(p) for p in rec['world_corners'])
        if len(corners) != 8:
            raise ValueError('Each dining bounds requires all eight transformed corners')
        result.append(dict(id=rec['id'], world_corners=corners))
    if len({rec['id'] for rec in result}) != len(result):
        raise ValueError('Dining receptacle IDs must be distinct')
    contents = tuple(_point(p) for p in geometry['pot_contents_points'])
    if len(contents) != 9 or len(set(contents)) != 9:
        raise ValueError('Pot content center and eight distinct ring points required')
    pot_id = geometry['pot_native_id']
    if type(pot_id) is not int or pot_id < 0:
        raise ValueError('Actual nonnegative pot native ID required')
    return dict(station_anchors=stations, dining_receptacles=result, pot_contents_points=contents, pot_native_id=pot_id)


def public_pot_plane(center, radius=.075, *, axis_x=(1,0,0), axis_z=(0,0,1)):
    """Public asset plane: center then eight points, transformed axes supplied."""
    center, x, z = _point(center), _point(axis_x), _point(axis_z)
    if not isinstance(radius, (int,float)) or not math.isfinite(radius) or not 0 < radius < 1:
        raise ValueError('Finite authored pot plane radius required')
    if abs(sum(v*v for v in x)-1) > 1e-5 or abs(sum(v*v for v in z)-1) > 1e-5 or abs(sum(a*b for a,b in zip(x,z))) > 1e-5:
        raise ValueError('Public pot-plane axes must be orthonormal')
    return (center,) + tuple(tuple(center[j] + radius*(math.cos(i*math.pi/4)*x[j] + math.sin(i*math.pi/4)*z[j])
                                  for j in range(3)) for i in range(8))


def fixed_camera_candidates(geometry):
    """Prespecified 8 azimuths × 2 radii × 3 heights = exactly 48 eyes."""
    geometry = validate_public_geometry(geometry)
    points = list(geometry['station_anchors'].values()) + list(geometry['pot_contents_points'])
    points += [p for rec in geometry['dining_receptacles'] for p in rec['world_corners']]
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    center = tuple((lo[i]+hi[i])/2 for i in range(3))
    diagonal = max(2., math.hypot(hi[0]-lo[0],hi[2]-lo[2]))
    candidates = []
    for azimuth in range(8):
        angle = azimuth*math.pi/4
        for radius_factor in (.65,.9):
            for height in (3.,5.,7.):
                radius = diagonal*radius_factor
                candidates.append(dict(candidate=len(candidates),
                    eye=[center[0]+radius*math.cos(angle),hi[1]+height,center[2]+radius*math.sin(angle)],
                    target=list(center), up=[0.,1.,0.], mode='fixed_public_dinner_setup_candidate',
                    grid=dict(azimuth_degrees=azimuth*45,radius_factor=radius_factor,height_above_public_bounds_m=height)))
    return candidates


def _projection_audit(geometry, camera, padding, minimum):
    from .family_visualization import project_world
    if not {'view','projection','width','height'} <= set(camera):
        raise ValueError('Actual rendered camera matrices/dimensions required')
    width,height = int(camera['width']),int(camera['height'])
    if width <= 0 or height <= 0:
        raise ValueError('Positive actual image dimensions required')
    def projected(point):
        p=project_world(point,camera)
        p['inside_padding'] = bool(p['on_screen'] and padding*width <= p['x'] <= (1-padding)*width
                                   and padding*height <= p['y'] <= (1-padding)*height)
        return p
    stations={key:projected(point) for key,point in geometry['station_anchors'].items()}
    dining=[dict(id=rec['id'],corners=[projected(p)for p in rec['world_corners']])for rec in geometry['dining_receptacles']]
    contents=[projected(p)for p in geometry['pot_contents_points']]
    on_screen=all(p['on_screen']for p in contents)
    spans=([max(p[axis]for p in contents)-min(p[axis]for p in contents)for axis in ('x','y')]if on_screen else [0.,0.])
    return dict(stations=stations,dining_receptacles=dining,pot_content_points=contents,
        all_station_anchors_padded=all(p['inside_padding']for p in stations.values()),
        all_dining_bounds_padded=all(p['inside_padding']for rec in dining for p in rec['corners']),
        pot_plane_padded=all(p['inside_padding']for p in contents),pot_plane_span_px=spans,
        minimum_pot_plane_span_px=min(spans),pot_span_engineering_gate=min(spans)>=minimum)


def _ray_audit(geometry, eye, ray_hits):
    rows=[]
    for index,target in enumerate(geometry['pot_contents_points']):
        distance=math.sqrt(sum((target[j]-eye[j])**2 for j in range(3)))
        if distance < 1e-6:
            raise ValueError('Camera cannot coincide with content target')
        hits=[]
        for raw in ray_hits(eye,target):
            if set(raw) != {'object_id','ray_distance'} or type(raw['object_id'])is not int:
                raise ValueError('Actual native ray hit ID/distance required')
            depth=float(raw['ray_distance'])
            if not math.isfinite(depth) or depth<0:
                raise ValueError('Finite nonnegative native ray distance required')
            own=raw['object_id']==geometry['pot_native_id']
            hits.append(dict(object_id=raw['object_id'],ray_distance=depth,excluded_own_convex_pot=own,
                             blocks_content=not own and depth < distance-1e-5))
        rows.append(dict(point=index,target=list(target),target_distance=distance,hits=hits,
                         clear=not any(hit['blocks_content']for hit in hits)))
    return dict(excluded_native_ids=[geometry['pot_native_id']],exclusion_reason=POT_HULL_EXCLUSION_REASON,
                hood_stage_and_actors_excluded=False, endpoint_tolerance_m=1e-5,
                rays=rows,all_nine_rays_clear=all(row['clear']for row in rows))


def select_fixed_bird_camera(public_geometry, *, render_candidate, ray_hits, fallback_camera,
                             min_contents_span_px=24.,padding_fraction=.04):
    """Render/audit all 48 candidates; return the best passing actual image.

    Callbacks must be read-only and keep the native clock fixed. Render returns
    (actual image, actual camera metadata); ray_hits returns native ID/distance
    dictionaries. Only geometry selection can pass, never human/VLM readability.
    """
    geometry=validate_public_geometry(public_geometry)
    minimum=float(min_contents_span_px);padding=float(padding_fraction)
    if not math.isfinite(minimum)or minimum<=0 or not math.isfinite(padding)or not 0<=padding<.4:
        raise ValueError('Positive pixel threshold and bounded padding required')
    fallback=dict(eye=list(_point(fallback_camera['eye'])),target=list(_point(fallback_camera['target'])))
    rows=[];best=None
    for candidate in fixed_camera_candidates(geometry):
        row=dict(camera=deepcopy(candidate),status='REJECTED')
        try:
            image,metadata=render_candidate(deepcopy(candidate))
            if metadata.get('eye')!=candidate['eye']or metadata.get('target')!=candidate['target']:
                raise ValueError('Rendered metadata must bind the requested actual eye/target')
            if hasattr(image,'width')and(image.width!=metadata.get('width')or image.height!=metadata.get('height')):
                raise ValueError('Actual image dimensions and camera metadata disagree')
            projection=_projection_audit(geometry,metadata,padding,minimum)
            rays=_ray_audit(geometry,candidate['eye'],ray_hits)
            row.update(actual_camera=deepcopy(metadata),projection=projection,content_rays=rays)
            gates={key:projection[key]for key in ('all_station_anchors_padded','all_dining_bounds_padded',
                                                  'pot_plane_padded','pot_span_engineering_gate')}
            gates['all_nine_content_rays_clear']=rays['all_nine_rays_clear']
            row['failed_gates']=[key for key,value in gates.items()if not value]
            passed=not row['failed_gates']
            row['status']='GEOMETRY_PASS_NOT_READABILITY_VALIDATION'if passed else'REJECTED_GEOMETRY_OR_OCCLUSION'
            if passed and(best is None or projection['minimum_pot_plane_span_px']>best['score']):
                best=dict(score=projection['minimum_pot_plane_span_px'],camera=deepcopy(candidate),metadata=deepcopy(metadata),
                          image=image.copy()if hasattr(image,'copy')else image)
        except (ValueError,TypeError,KeyError,RuntimeError)as error:
            row.update(status='REJECTED_AUDIT_ERROR',error=type(error).__name__+': '+str(error))
        rows.append(row)
    audit=dict(schema='dinner_fixed_public_bird_selection_v1',operator_only=True,model_input=False,
        status='GEOMETRY_SELECTED_READABILITY_UNVALIDATED'if best else'NOT_SELECTED_ORIGINAL_CAMERA_RETAINED',
        candidate_count=len(rows),candidates=rows,public_geometry=geometry,
        min_contents_span_px=minimum,padding_fraction=padding,authored_threshold_not_a_readability_certificate=True,
        camera_frozen_after_setup=True,flow_readiness_or_future_policy_used=False,
        native_readability_status='UNVALIDATED_REQUIRES_RAW_PIXEL_REVIEW',
        selected_candidate=best['camera']['candidate']if best else None,original_fallback_camera=fallback,
        maximum_recorded_contents_min_span_px=max((row.get('projection',{}).get('minimum_pot_plane_span_px',0.)for row in rows),default=0.),
        geometry_pass_candidates=sum(row['status']=='GEOMETRY_PASS_NOT_READABILITY_VALIDATION'for row in rows),
        failed_gate_counts={key:sum(key in row.get('failed_gates',[])for row in rows)for key in (
            'all_station_anchors_padded','all_dining_bounds_padded','pot_plane_padded',
            'pot_span_engineering_gate','all_nine_content_rays_clear')},
        same_pot_convex_hull_exclusion_reason=POT_HULL_EXCLUSION_REASON)
    return dict(camera={key:deepcopy(best['camera'][key])for key in ('eye','target')}if best else fallback,
                metadata=best['metadata']if best else None,image=best['image']if best else None,audit=audit)
