"""Dinner v2: three model images from four explicit same-tick native sources.

No camera is invented for the composite. Its two panes retain independent raw
images, native cameras and pixel affines. This module starts no native/model run.
"""
import io
import json
from pathlib import Path

from .dinner_model_input import (
    CAMERA_FIELDS, PROVENANCE_FIELDS, REGIONS, VIEWS, _cameras, _frame_info,
    _point, _raw_frame, _require, _sha,
)

SOURCES = ('bird', 'human', 'robot', 'stove')
CANVAS = (1200, 800)
PANES = (
    dict(source_view='bird', source_size=[1200, 900], destination_rect=[0, 175, 600, 450],
         affine=[[.5, 0, 0], [0, .5, 175], [0, 0, 1]], resampling='LANCZOS'),
    dict(source_view='stove', source_size=[600, 600], destination_rect=[600, 100, 600, 600],
         affine=[[1, 0, 600], [0, 1, 100], [0, 0, 1]], resampling='NONE'),
)


def _stove_camera(camera, image):
    # Reuse the exact v1 single-record camera validation, with identical local
    # validation fixtures only. The metadata below stores one stove camera.
    return _cameras({view: camera for view in VIEWS}, {view: image for view in VIEWS})['bird']


def export_dinner_composite_input(output_dir, capture, frame_info, *, region_anchors,
                                   own_ack_prefix, stove_capture, provenance=None):
    from PIL import Image, ImageDraw
    from .dinner_qwen_policy import freeze_own_ack_prefix, load_inference_protocol, protocol_path
    from .family_visualization import caption_bird_identities, project_world, _font
    protocol = load_inference_protocol('v2')
    _require(isinstance(capture, dict) and set(capture) == {'frames', 'cameras', 'identity_positions'},
             'Unexpected/private capture fields')
    _require(isinstance(capture['frames'], dict) and set(capture['frames']) == set(VIEWS),
             'Exactly three original raw views required')
    _frame_info(frame_info)
    _require(isinstance(stove_capture, dict) and set(stove_capture) ==
             {'frame', 'camera', 'tick', 'native_time_seconds', 'frame_id'}, 'Exact narrow stove capture required')
    for key in ('tick', 'native_time_seconds', 'frame_id'):
        _require(type(stove_capture[key]) is type(frame_info[key])
                 and stove_capture[key] == frame_info[key], 'Four native source ticks/times/frame IDs must match')
    if provenance is not None:
        _require(isinstance(provenance, dict) and not set(provenance)-PROVENANCE_FIELDS
                 and all(isinstance(v, str) and len(v) <= 1000 for v in provenance.values()),
                 'Unexpected/private operator provenance')
    _require(isinstance(region_anchors, dict) and set(region_anchors) == set(REGIONS),
             'Exact seven fixed native Dinner region anchors required')
    anchors = {key: _point(value) for key, value in region_anchors.items()}
    ack_raw = freeze_own_ack_prefix(own_ack_prefix, tick=frame_info['tick'])
    raw, frames, origins = {}, {}, {}
    for view in VIEWS:
        raw[view], frames[view], origins[view] = _raw_frame(capture['frames'][view])
    cameras = _cameras(capture['cameras'], frames)
    raw['stove'], frames['stove'], origins['stove'] = _raw_frame(stove_capture['frame'])
    cameras['stove'] = _stove_camera(stove_capture['camera'], frames['stove'])
    _require(frames['bird'].size == (1200, 900) and frames['stove'].size == (600, 600),
             'V2 requires actual 1200x900 overview and 600x600 stove sources')
    identities = capture['identity_positions']
    _require(isinstance(identities, list), 'Current identity-position rows required')
    catalog = set(protocol['object_ids']) | {'human', 'robot'}
    points, seen = [], set()
    for row in identities:
        _require(isinstance(row, dict) and set(row) == {'key', 'world_point'}
                 and row['key'] in catalog and row['key'] not in seen,
                 'Unknown/private/duplicate identity projection field')
        seen.add(row['key']); points.append((row['key'], _point(row['world_point'])))
    points.extend(anchors.items())
    projections, raw_pixels = [], {}
    for key, point in points:
        projected = project_world(point, cameras['bird'])
        if projected['on_screen']:
            raw_pixels[key] = [projected['x'], projected['y']]
            projections.append(dict(key=key, x=projected['x']*.5, y=projected['y']*.5,
                                    on_screen=True, occlusion_tested=False))
    _require(set(REGIONS) <= set(raw_pixels), 'All seven region anchors must project in the overview')
    overview = frames['bird'].resize((600, 450), Image.Resampling.LANCZOS)
    labelled, captions = caption_bird_identities(
        dict(frames=dict(bird=overview, human=frames['human'], robot=frames['robot']),
             projected_labels=projections), object_ids=list(protocol['object_ids'])+list(REGIONS),
        public_region_ids=())
    canvas = Image.new('RGB', CANVAS, (0, 0, 0))
    canvas.paste(labelled, (0, 175)); canvas.paste(frames['stove'], (600, 100))
    draw = ImageDraw.Draw(canvas); font = _font(20)
    draw.text((10, 145), 'overview', fill='white', font=font)
    draw.text((610, 70), 'stove', fill='white', font=font)
    caption_rows = [dict(id=row['id'], source_view='bird',
        native_source_pixel=raw_pixels[row['id']], canvas_pixel=[row['source_pixel'][0], row['source_pixel'][1]+175],
        occlusion_tested=False) for row in captions]
    buffer = io.BytesIO(); canvas.save(buffer, format='PNG'); composite_raw = buffer.getvalue()
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=False)
    raw_rows = []
    for view in SOURCES:
        name = view+'.png'; (out/name).write_bytes(raw[view])
        raw_rows.append(dict(view=view, path=name, sha256=_sha(raw[view]),
            width=frames[view].width, height=frames[view].height, tick=frame_info['tick'],
            native_time_seconds=frame_info['native_time_seconds'], frame_id=frame_info['frame_id'],
            raw_source=origins[view], rgb_pixel_sha256=_sha(frames[view].tobytes())))
    (out/'model_bird.png').write_bytes(composite_raw)
    selected = [dict(view='bird', path='model_bird.png', sha256=_sha(composite_raw), width=1200,
                    height=800, tick=frame_info['tick'], source_views=['bird', 'stove'])]
    selected.extend(dict(row, source_views=[row['view']]) for row in raw_rows if row['view'] in ('human', 'robot'))
    panes = [dict(pane, source_path=pane['source_view']+'.png',
                  source_sha256=_sha(raw[pane['source_view']])) for pane in PANES]
    protocol_raw = protocol_path('v2').read_bytes()
    _require(json.loads(protocol_raw) == protocol, 'Public protocol changed during sample export')
    prompt = protocol['neutral_prompt'].encode('utf-8'); (out/'prompt.txt').write_bytes(prompt)
    (out/'own_ack_prefix.json').write_bytes(ack_raw)
    ack_count = len(json.loads(ack_raw))
    metadata = dict(schema='dinner_model_input_sample_v2', status='INPUT_SAMPLE_ONLY_NOT_REQUEST_SENT',
        scenario_id='dinner_preparation_v4', protocol_version='v2', protocol_sha256_kind='packaged_file_bytes',
        protocol_sha256=_sha(protocol_raw), condition='identity_captioned', same_simulation_tick=True,
        tick=frame_info['tick'], native_time_seconds=frame_info['native_time_seconds'],
        frame_id=frame_info['frame_id'], ack_id=frame_info['ack_id'],
        own_ack_boundary=dict(schema='dinner_own_ack_boundary_v1', path='own_ack_prefix.json', sha256=_sha(ack_raw),
            prefix_count=ack_count, selected_count=min(8, ack_count), event_prefix_ack_id=frame_info['ack_id'],
            capture_tick=frame_info['tick'], capture_frame_id=frame_info['frame_id'],
            prefix_frozen_before_capture=True, selection='LAST_EIGHT_FROM_FROZEN_PREFIX'),
        raw_image_order=list(SOURCES), raw_images=raw_rows, native_source_count=4,
        native_source_cameras=cameras, model_image_order=list(VIEWS), model_images=selected,
        prompt=dict(path='prompt.txt', sha256=_sha(prompt)),
        composition=dict(schema='dinner_overview_stove_composite_v2', canvas_size=list(CANVAS),
            panes=panes, composite_path='model_bird.png', composite_sha256=_sha(composite_raw),
            single_projection=False, literal_panel_labels=['overview', 'stove']),
        identity_captions=caption_rows, public_region_anchors=anchors,
        identity_position_assistance='NATIVE_CURRENT_PROJECTION_NOT_PURE_RGB', privileged_current_state=False,
        dynamic_caption_fields=[], viewer_progress_in_model_inputs=False, future_human_plan_included=False,
        model_request_sent=False, model_runs=0,
        projection_provenance=dict(source='FOUR_CALLER_SUPPLIED_SAME_TICK_NATIVE_IMAGES_AND_CAMERAS',
            region_source='CALLER_ATTESTED_FIXED_NATIVE_FURNITURE_GEOMETRY', occlusion_tested=False,
            native_capture_truth_verified_by_exporter=False, camera_cue_readability_status='UNVALIDATED'),
        operator_source_provenance={} if provenance is None else dict(provenance))
    (out/'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    validate_composite_sample(out, metadata)
    return dict(output=str(out), image_count=3, native_source_count=4, model_request_sent=False)


def validate_composite_sample(sample, metadata):
    """Fail closed on missing/mixed native sources or inconsistent pane records."""
    from PIL import Image
    sample = Path(sample)
    _require(metadata.get('native_source_count') == 4 and metadata.get('raw_image_order') == list(SOURCES),
             'V2 requires four explicit native source views')
    rows = metadata.get('raw_images', [])
    cameras = metadata.get('native_source_cameras')
    _require(len(rows) == 4 and isinstance(cameras, dict) and set(cameras) == set(SOURCES),
             'Four source PNG/camera records required')
    raw_map, frames = {}, {}
    for view, row in zip(SOURCES, rows):
        _require(row.get('view') == view and row.get('path') == view+'.png', 'Native source order/path mismatch')
        _require(type(row.get('tick')) is int and row['tick'] == metadata['tick']
                 and row.get('native_time_seconds') == metadata['native_time_seconds']
                 and type(row.get('frame_id')) is int and row['frame_id'] == metadata['frame_id'],
                 'Mixed native source ticks/times/frame IDs')
        raw = (sample/(view+'.png')).read_bytes()
        _require(_sha(raw) == row.get('sha256'), 'Native source PNG hash mismatch')
        _, frame, _ = _raw_frame(raw)
        _require([frame.width, frame.height] == [row.get('width'), row.get('height')], 'Native source dimensions mismatch')
        raw_map[view], frames[view] = raw, frame
    _cameras({v:cameras[v] for v in VIEWS}, {v:frames[v] for v in VIEWS})
    _stove_camera(cameras['stove'], frames['stove'])
    _require(frames['bird'].size == (1200, 900) and frames['stove'].size == (600, 600), 'Native pane source sizes mismatch')
    composition = metadata.get('composition', {})
    expected_panes = [dict(p, source_path=p['source_view']+'.png', source_sha256=_sha(raw_map[p['source_view']])) for p in PANES]
    _require(composition == dict(schema='dinner_overview_stove_composite_v2', canvas_size=list(CANVAS),
        panes=expected_panes, composite_path='model_bird.png', composite_sha256=composition.get('composite_sha256'),
        single_projection=False, literal_panel_labels=['overview', 'stove']), 'Declared two-pane layout/affine provenance mismatch')
    raw = (sample/'model_bird.png').read_bytes()
    _require(_sha(raw) == composition['composite_sha256'], 'Composite PNG hash mismatch')
    with Image.open(io.BytesIO(raw)) as image:
        _require(image.size == CANVAS and image.mode == 'RGB', 'Composite canvas dimensions/mode mismatch')
        _require(image.crop((600, 100, 1200, 700)).tobytes() == frames['stove'].tobytes(), 'Stove pane must preserve raw pixels')
    selected = metadata.get('model_images', [])
    _require(len(selected) == 3 and selected[0].get('sha256') == _sha(raw)
             and selected[0].get('source_views') == ['bird', 'stove'], 'Composite/model-image linkage mismatch')
    for index, view in ((1, 'human'), (2, 'robot')):
        _require(selected[index].get('sha256') == _sha(raw_map[view])
                 and selected[index].get('source_views') == [view], 'Raw tracking/model-image linkage mismatch')
