"""CPU-only Dinner input export; no simulator, policy, model or clock access.

The caller supplies a deliberately narrow paused capture. Native identity/
position projections are assistance, not RGB-derived or occlusion-verified
recognition. Rendering/recipe cue readiness requires separate native evidence.
"""
import hashlib
import io
import json
import math
from pathlib import Path

VIEWS = ('bird', 'human', 'robot')
REGIONS = ('fridge', 'input_counter', 'sink', 'chopping_board', 'stove', 'cupboard', 'dining_table')
CAMERA_FIELDS = {'view', 'projection', 'width', 'height', 'eye', 'target', 'up', 'matrix_layout', 'view_kind'}
FRAME_FIELDS = {'tick', 'native_time_seconds', 'frame_id', 'ack_id', 'same_simulation_tick',
                'simulation_advanced', 'view_ticks', 'view_native_times'}
PROVENANCE_FIELDS = {'source_run_id', 'source_snapshot_sha256', 'ack_record_path'}


def _require(ok, message):
    if not ok: raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _point(value):
    _require(isinstance(value, (list, tuple)) and len(value) == 3, 'Three finite native coordinates required')
    _require(all(type(v) in (int, float) and math.isfinite(v) for v in value), 'Three finite native coordinates required')
    return [float(v) for v in value]


def _frame_info(info):
    _require(isinstance(info, dict) and set(info) == FRAME_FIELDS, 'Unexpected/private or missing frame-info field')
    _require(all(type(info[k]) is int and info[k] >= 0 for k in ('tick', 'frame_id', 'ack_id')), 'Nonnegative native indices required')
    seconds = info['native_time_seconds']
    _require(type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0, 'Finite native time required')
    _require(info['same_simulation_tick'] is True and info['simulation_advanced'] is False, 'Require a paused same-tick capture')
    for key, expected in (('view_ticks', info['tick']), ('view_native_times', seconds)):
        _require(isinstance(info[key], dict) and set(info[key]) == set(VIEWS), 'Exactly three view timestamps required')
        _require(all(type(v) is int and v == expected for v in info[key].values()) if key == 'view_ticks'
                 else all(type(v) in (int, float) and math.isfinite(v) and v == expected for v in info[key].values()),
                 'Mixed native ticks/times cannot be one observation')


def _raw_frame(frame):
    from PIL import Image
    if isinstance(frame, bytes):
        raw = frame
        _require(raw.startswith(b'\x89PNG\r\n\x1a\n'), 'Only supplied PNG bytes or RGB captures accepted')
        with Image.open(io.BytesIO(raw)) as opened:
            opened.load(); _require(opened.mode == 'RGB', 'Capture must already be RGB; no implicit conversion')
            image = opened.copy()
        source = 'SUPPLIED_PNG_BYTES_PRESERVED'
    else:
        _require(isinstance(frame, Image.Image) and frame.mode == 'RGB', 'Capture must be a supplied RGB frame')
        image = frame.copy(); buffer = io.BytesIO(); image.save(buffer, format='PNG'); raw = buffer.getvalue()
        source = 'LOSSLESS_PNG_ENCODING_OF_SUPPLIED_RGB_FRAME'
    _require(64 <= image.width <= 2400 and 64 <= image.height <= 2400 and len(raw) <= 16*1024**2, 'Capture dimensions/bytes out of bounds')
    return raw, image, source


def _cameras(cameras, frames):
    _require(isinstance(cameras, dict) and set(cameras) == set(VIEWS), 'Exactly three native camera records required')
    result = {}
    for view in VIEWS:
        row = cameras[view]
        _require(isinstance(row, dict) and not set(row)-CAMERA_FIELDS
                 and {'view', 'projection', 'width', 'height'} <= set(row), 'Unexpected/private or missing camera field')
        _require(type(row['width']) is int and type(row['height']) is int
                 and (row['width'], row['height']) == frames[view].size, 'Actual camera/frame dimensions differ')
        for key in ('view', 'projection'):
            matrix = row[key]
            _require(isinstance(matrix, (list, tuple)) and len(matrix) == 4
                     and all(isinstance(r, (list, tuple)) and len(r) == 4 for r in matrix)
                     and all(type(v) in (int, float) and math.isfinite(v) for r in matrix for v in r), 'Finite row-major 4x4 camera matrices required')
        for key in ('eye', 'target', 'up'):
            if key in row: _point(row[key])
        for key in ('matrix_layout', 'view_kind'):
            if key in row: _require(isinstance(row[key], str) and len(row[key]) <= 120, 'Invalid camera provenance')
        result[view] = json.loads(json.dumps(row, allow_nan=False))
    return result


def export_dinner_model_input(output_dir, capture, frame_info, *, region_anchors, own_ack_prefix,
                              provenance=None, font_path=None):
    """Archive one exact triplet and static prompt; never send inference.

    capture has exactly frames/cameras/identity_positions. Identity rows contain
    only key/world_point; project them afresh through the actual bird matrix.
    Seven region anchors are caller-attested fixed native furniture geometry,
    not current task objects, readiness flags or future human targets. Strip
    richer recorder/viewer records explicitly before calling this boundary.
    own_ack_prefix is the full completed robot ACK prefix frozen by the caller
    before taking these images. Save it now; the client may select its last
    eight rows but must never recover feedback from a later final event log.
    """
    from .dinner_qwen_policy import freeze_own_ack_prefix, load_inference_protocol, protocol_path
    from .family_visualization import caption_bird_identities, project_world
    protocol = load_inference_protocol()
    _require(protocol['scenario_id'] == 'dinner_preparation_v4' and protocol['public_protocol_version'] == 'v1'
             and protocol['public_region_ids'] == list(REGIONS) and protocol['static_action_count'] == 12,
             'Pinned public Dinner v1 protocol required')
    _require(isinstance(capture, dict) and set(capture) == {'frames', 'cameras', 'identity_positions'}, 'Unexpected/private capture fields')
    _require(isinstance(capture['frames'], dict) and set(capture['frames']) == set(VIEWS), 'Exactly bird/human/robot raw frames required')
    _frame_info(frame_info)
    ack_raw = freeze_own_ack_prefix(own_ack_prefix, tick=frame_info['tick'])
    ack_boundary = dict(schema='dinner_own_ack_boundary_v1', path='own_ack_prefix.json',
        sha256=_sha(ack_raw), prefix_count=len(own_ack_prefix), selected_count=min(8, len(own_ack_prefix)),
        event_prefix_ack_id=frame_info['ack_id'], capture_tick=frame_info['tick'],
        capture_frame_id=frame_info['frame_id'], prefix_frozen_before_capture=True,
        selection='LAST_EIGHT_FROM_FROZEN_PREFIX')
    if provenance is not None:
        _require(isinstance(provenance, dict) and not set(provenance)-PROVENANCE_FIELDS
                 and all(isinstance(v, str) and len(v) <= 1000 for v in provenance.values()), 'Unexpected/private operator provenance')
    _require(isinstance(region_anchors, dict) and set(region_anchors) == set(REGIONS), 'Exact seven fixed native Dinner region anchors required')
    anchors = {key: _point(region_anchors[key]) for key in REGIONS}
    raw, frames, origins = {}, {}, {}
    for view in VIEWS: raw[view], frames[view], origins[view] = _raw_frame(capture['frames'][view])
    cameras = _cameras(capture['cameras'], frames)
    catalog = set(protocol['object_ids']) | {'human', 'robot'}
    identities = capture['identity_positions']
    _require(isinstance(identities, list), 'Current identity-position rows required')
    projected, seen = [], set()
    for row in identities:
        _require(isinstance(row, dict) and set(row) == {'key', 'world_point'}
                 and row['key'] in catalog and row['key'] not in seen, 'Unknown/private/duplicate identity projection field')
        seen.add(row['key']); point = _point(row['world_point'])
        projected.append(dict(key=row['key'], world_point=point, **project_world(point, cameras['bird'])))
    for key, point in anchors.items():
        projected.append(dict(key=key, world_point=point, **project_world(point, cameras['bird'])))
    # Dinner has seven names, so do not invoke the Family-only three-region
    # public_region_ids whitelist. Every accepted name is still explicitly fixed.
    bird, labels = caption_bird_identities(dict(frames=frames, projected_labels=projected),
        object_ids=list(protocol['object_ids'])+list(REGIONS), font_path=font_path, public_region_ids=())
    region_rows = [row for row in labels if row['id'] in REGIONS]
    _require(all(sum(row['id'] == key for row in region_rows) == 1 for key in REGIONS), 'All seven fixed region anchors must project on screen; this does not certify visibility')
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=False)
    raw_rows = []
    for view in VIEWS:
        name = view+'.png'; (out/name).write_bytes(raw[view])
        raw_rows.append(dict(view=view, path=name, sha256=_sha(raw[view]), width=frames[view].width,
                             height=frames[view].height, tick=frame_info['tick'], raw_source=origins[view],
                             rgb_pixel_sha256=_sha(frames[view].tobytes())))
    buffer = io.BytesIO(); bird.save(buffer, format='PNG'); model_bird = buffer.getvalue()
    (out/'model_bird.png').write_bytes(model_bird)
    selected = [dict(row) for row in raw_rows]
    selected[0].update(path='model_bird.png', sha256=_sha(model_bird), rgb_pixel_sha256=_sha(bird.tobytes()))
    prompt = protocol['neutral_prompt'].encode('utf-8'); (out/'prompt.txt').write_bytes(prompt)
    (out/'own_ack_prefix.json').write_bytes(ack_raw)
    protocol_raw = protocol_path().read_bytes()
    _require(json.loads(protocol_raw) == protocol, 'Public protocol changed during sample export')
    metadata = dict(schema='dinner_model_input_sample_v1', status='INPUT_SAMPLE_ONLY_NOT_REQUEST_SENT',
        scenario_id='dinner_preparation_v4', protocol_version='v1', protocol_sha256_kind='packaged_file_bytes',
        protocol_sha256=_sha(protocol_raw), condition='identity_captioned', same_simulation_tick=True,
        tick=frame_info['tick'], native_time_seconds=frame_info['native_time_seconds'], frame_id=frame_info['frame_id'], ack_id=frame_info['ack_id'],
        own_ack_boundary=ack_boundary,
        raw_image_order=list(VIEWS), raw_images=raw_rows, model_image_order=list(VIEWS), model_images=selected,
        prompt=dict(path='prompt.txt', sha256=_sha(prompt)), identity_captions=labels, public_region_captions=region_rows,
        identity_position_assistance='NATIVE_CURRENT_PROJECTION_NOT_PURE_RGB', privileged_current_state=False,
        dynamic_caption_fields=[], viewer_progress_in_model_inputs=False, future_human_plan_included=False,
        model_request_sent=False, model_runs=0,
        projection_provenance=dict(source='CALLER_SUPPLIED_CURRENT_NATIVE_CENTERS_AND_ACTUAL_CAMERA_MATRICES',
            region_source='CALLER_ATTESTED_FIXED_NATIVE_FURNITURE_GEOMETRY', fixed_region_anchors=anchors,
            cameras=cameras, occlusion_tested=False, semantic_state_or_future_schedule_read=False,
            native_capture_truth_verified_by_exporter=False, camera_cue_readability_status='UNVALIDATED',
            same_state_attestation='Caller supplied equal per-view native ticks/times; exporter has no simulator/clock access.'),
        operator_source_provenance={} if provenance is None else dict(provenance))
    (out/'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return dict(output=str(out), metadata=str(out/'metadata.json'), image_count=3, model_request_sent=False,
                native_execution=False, camera_cue_readability_status='UNVALIDATED')
