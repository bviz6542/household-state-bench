"""CPU-only, explicit review gate for a measured V2 bed geometry artifact.

This helper never determines a head end from COM/axes, creates a scene, or
claims a lying pose fits. A reviewer must inspect the two pinned actual images
and explicitly declare the head, usable mattress rectangle and floor entry.
The only support point accepted here is the actual saved center ray hit.
"""
import copy
import hashlib
import io
import json
import math
from pathlib import Path


class BedReviewBlocked(ValueError):
    """Required measured evidence or explicit reviewer choice is unavailable."""


def _require(value, message):
    if not value:
        raise BedReviewBlocked(message)


def _vector(value, size=3):
    _require(isinstance(value, (list, tuple)) and len(value) == size,
             'Explicit finite coordinate required; no COM/default fallback')
    _require(all(type(v) in (int, float) and math.isfinite(v) for v in value),
             'Nonfinite or nonnumeric reviewed coordinate')
    return [float(v) for v in value]


def _near(a, b, tolerance=1e-5):
    return len(a) == len(b) and all(abs(x-y) <= tolerance for x, y in zip(a, b))


def _read_pin(pin):
    _require(isinstance(pin, dict) and {'path', 'sha256'} <= set(pin),
             'Exact actual source path and SHA required')
    path = Path(pin['path']).resolve()
    _require(path.is_file(), 'Pinned evidence file is absent: '+str(path))
    raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == pin['sha256'], 'Pinned evidence bytes changed')
    return json.loads(raw.decode('utf-8')), dict(path=str(path), sha256=pin['sha256'])


def _actual_images(raw_path, metadata_pin, native_time):
    metadata, pin = _read_pin(metadata_pin)
    folder = Path(raw_path).parent/'geometry_images'
    _require(Path(pin['path']) == (folder/'metadata.json').resolve(),
             'Review images must belong to the same raw geometry attempt')
    _require(metadata.get('status') == 'FIXED_RAW_BED_CAMERAS_NOT_POSE_VALIDATION',
             'Actual fixed bed diagnostic images required')
    rows = metadata.get('images', [])
    _require(len(rows) == 2 and {r.get('view') for r in rows} == {'overhead', 'side'},
             'Exact overhead and side bed image evidence required')
    images = []
    for row in rows:
        path = (folder/row['path']).resolve()
        _require(path.is_relative_to(folder.resolve()) and path.is_file(),
                 'Bed image path escapes its actual geometry folder')
        payload=path.read_bytes()
        _require(hashlib.sha256(payload).hexdigest() == row['sha256'],
                 'Saved bed image bytes changed')
        _require(row.get('diagnostic_only_not_model_input') is True and bool(row.get('cameras')),
                 'Actual diagnostic camera metadata required')
        _require(type(row.get('native_time_seconds')) in (int, float) and
                 abs(row['native_time_seconds']-native_time) <= 1e-8,
                 'Bed image and geometry native times differ')
        from PIL import Image
        try:
            with Image.open(io.BytesIO(payload)) as image:
                _require(image.format=='PNG' and image.width>0 and image.height>0,
                         'Bed image must decode as a nonempty PNG')
                image.verify()
            with Image.open(io.BytesIO(payload)) as image:
                rgb=image.convert('RGB');rgb.load();size=list(rgb.size)
                _require(len(rgb.tobytes())==size[0]*size[1]*3 and bool(rgb.tobytes()),
                         'Nonempty decoded RGB pixels required')
        except (OSError,ValueError,Image.DecompressionBombError) as error:
            raise BedReviewBlocked('Saved bed image PNG decode failed: '+str(error)) from error
        camera=row['cameras'].get('bird',{})
        if 'width' in camera or 'height' in camera:
            _require([camera.get('width'),camera.get('height')]==size,
                     'Decoded bed image dimensions differ from actual camera metadata')
        images.append(dict(view=row['view'], path=str(path), sha256=row['sha256'],
                           PNG_decode_verified=True,decoded_mode='RGB',decoded_size_px=size))
    return pin, images


def build_reviewed_bed_geometry(raw_geometry_pin, review_declaration_pin):
    """Read exact artifacts and return the frozen World full-mode proof schema.

    The declaration is authored only after inspecting actual saved evidence.
    Hash equality proves byte identity, not that the review was visually correct.
    World initialization still re-reads current bed transform, bounds and center
    ray. Motion fitting, entry floor/navigation and body support remain pending.
    """
    raw, raw_pin = _read_pin(raw_geometry_pin)
    review, review_pin = _read_pin(review_declaration_pin)
    _require(raw.get('status') == 'RAW_BED_GEOMETRY_NOT_REVIEWED' and
             raw.get('scene_id') == '102817140' and raw.get('object_id') == 'bed_45',
             'Actual same-scene bed geometry artifact required')
    _require(type(raw.get('native_id')) is int and raw['native_id'] >= 0 and bool(raw.get('handle')),
             'Actual native bed identity required')
    _require(review.get('kind') == 'EXPLICIT_BED_GEOMETRY_REVIEW_V1' and
             review.get('status') == 'REVIEWED_EXPLICIT_CANDIDATE_NOT_NATIVE_FIT',
             'Explicit completed reviewer declaration required')
    _require(isinstance(review.get('reviewer'), str) and bool(review['reviewer'].strip()),
             'Named reviewer declaration required')
    _require(review.get('raw_geometry_sha256') == raw_pin['sha256'] and
             review.get('scene_id') == raw['scene_id'] and review.get('bed_handle') == raw['handle'],
             'Reviewer declaration belongs to another raw geometry/bed')
    transform = [_vector(r, 4) for r in raw['world_transform_rows']]
    _require(len(transform) == 4 and _near(transform[3], [0., 0., 0., 1.]),
             'Actual finite affine bed transform required')
    body = _vector(raw['translation_world_m'])
    _require(_near(body, [transform[i][3] for i in range(3)]), 'Body translation/transform disagree')
    low = _vector(raw['actual_world_bounds_min']); high = _vector(raw['actual_world_bounds_max'])
    _require(all(a < b for a, b in zip(low, high)), 'Positive actual bed bounds required')
    native_time = raw.get('read_native_time_seconds')
    _require(type(native_time) in (int, float) and math.isfinite(native_time), 'Actual geometry native time required')
    metadata_pin, images = _actual_images(raw_pin['path'], review['geometry_images'], native_time)
    ray = raw['center_support_ray']
    _require(ray.get('query_count') == 1 and _near(_vector(ray['direction_world']), [0., -1., 0.]),
             'One saved downward center support ray required')
    point = _vector(ray.get('first_named_upward_hit_world_m'))
    hits = ray.get('hits', [])
    _require(bool(hits), 'Actual named support ray is absent; COM is not a mattress')
    for hit in hits:
        _require(type(hit.get('distance')) in (int, float) and math.isfinite(hit['distance']) and hit['distance'] >= 0,
                 'Invalid actual bed ray hit distance')
        _vector(hit['point_world_m']); _vector(hit['normal'])
    nearest = min(hit['distance'] for hit in hits)
    front = [hit for hit in hits if abs(hit['distance']-nearest) <= 1e-8]
    _require(all(hit['object_id'] == raw['native_id'] and hit['normal'][1] > .8 for hit in front),
             'Actual bed support is behind an occluding foreign/non-upward first hit')
    _require(any(_near(_vector(hit['point_world_m']), point) for hit in front),
             'Selected bed support is not the actual first center ray point')
    selection = review.get('mattress_support_selection', {})
    _require(selection.get('raw_field') == 'center_support_ray.first_named_upward_hit_world_m' and
             _near(_vector(selection.get('point_world_m')), point),
             'Reviewer support selection must be the actual center ray, never body COM')
    head = review.get('head_choice', {})
    _require(head.get('selected') is True and
             head.get('selection_basis') == 'ACTUAL_FIXED_BED_IMAGES_AND_RAW_GEOMETRY',
             'Bed head is unknown until explicitly selected from actual evidence')
    direction = _vector(head.get('direction_world'))
    length = math.hypot(direction[0], direction[2])
    _require(abs(direction[1]) <= 1e-6 and length > 1e-8, 'Explicit nonzero horizontal bed head direction required')
    direction = [direction[0]/length, 0., direction[2]/length]
    bounds = review['mattress_usable_world_bounds']
    usable_low = _vector(bounds['min']); usable_high = _vector(bounds['max'])
    _require(usable_low[0] < usable_high[0] and usable_low[2] < usable_high[2] and
             usable_low[1] <= usable_high[1], 'Positive explicit usable mattress footprint required')
    _require(all(low[i]-1e-5 <= usable_low[i] <= usable_high[i] <= high[i]+1e-5 for i in range(3)),
             'Reviewed mattress footprint exceeds the actual bed bounds')
    _require(abs(usable_low[1]-point[1]) <= .02 and abs(usable_high[1]-point[1]) <= .02 and
             all(usable_low[i]-1e-5 <= point[i] <= usable_high[i]+1e-5 for i in (0, 2)),
             'Reviewed mattress footprint is not anchored to the measured support plane')
    entry = _vector(review.get('human_entry_floor_xz_m'), 2)
    _require(not (usable_low[0] <= entry[0] <= usable_high[0] and usable_low[2] <= entry[1] <= usable_high[2]),
             'Declared human floor entry cannot be inside the mattress footprint')
    return dict(status='REVIEWED_BED_GEOMETRY_FOR_V2_INITIAL_AUTHORING', scene_id=raw['scene_id'],
        bed_handle=raw['handle'], reviewed_surface_not_body_COM=True, source_raw_geometry=raw_pin,
        source_review_declaration=review_pin, source_geometry_image_metadata=metadata_pin,
        reviewed_actual_images=images, reviewer=review['reviewer'],
        world_transform_rows=copy.deepcopy(raw['world_transform_rows']),
        actual_world_bounds_min=copy.deepcopy(raw['actual_world_bounds_min']),
        actual_world_bounds_max=copy.deepcopy(raw['actual_world_bounds_max']),
        bed_geometry=dict(mattress_support_world_m=point,
            mattress_usable_world_bounds=dict(min=usable_low, max=usable_high),
            head_direction_world=direction, human_entry_floor_xz_m=entry),
        native_motion_fit_verified=False, entry_floor_or_route_verified=False, native_ready=False,
        limitation='Explicit visual geometry review and byte links only; full World re-reads current geometry; actual bed pose/support/entry fit remains pending')


def write_reviewed_bed_geometry(raw_geometry_pin, review_declaration_pin, out):
    """Write a fresh proof only; preserve every prior review and attempt."""
    proof = build_reviewed_bed_geometry(raw_geometry_pin, review_declaration_pin)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(proof, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    return proof
