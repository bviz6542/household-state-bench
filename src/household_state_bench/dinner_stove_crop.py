"""PROBE-ONLY fixed-camera center crop; never a Dinner native input version.

This offline transform starts no simulator/model, reads no semantic work state,
and preserves all original files. It reallocates existing pixels, not information.
"""
from copy import deepcopy
import io
import json
from pathlib import Path

from .dinner_surface_probe import build_probe_request
from .dinner_qwen_policy import digest

RIGHT_PANE = (600, 100, 1200, 700)  # PIL box: left, top, right, bottom.
STOVE_CENTER_BOX = (200, 200, 400, 400)
OUTPUT_SIZE = (600, 600)
SCHEMA = 'dinner_stove_center_crop_probe_sample_v1'


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _png(image):
    buffer = io.BytesIO(); image.save(buffer, format='PNG')
    return buffer.getvalue()


def build_crop_probe_sample(out, original_sample):
    """Create a fresh crop-only diagnostic sample from one unchanged v2 sample.

    The original right pane was a pixel-preserved 600x600 native stove source.
    Validate its recorded RGB digest, even when the native PNG itself remains
    external. Never pretend that re-encoding extracted pixels preserves that
    external PNG's byte hash or that the derived crop is an original v2 image.
    """
    from PIL import Image
    source, destination = Path(original_sample).resolve(), Path(out).resolve()
    _need(not destination.exists() and destination != source,
          'A fresh separate PROBE_ONLY output directory is required')
    _, selected = build_probe_request(source)  # CPU binding only; no request is sent.
    metadata_raw = (source/'metadata.json').read_bytes()
    original = json.loads(metadata_raw.decode('utf-8'))
    rows = original.get('raw_images', [])
    stove_rows = [row for row in rows if row.get('view') == 'stove']
    _need(len(rows) == 4 and len(stove_rows) == 1, 'Original four-native-source evidence required')
    stove_row = stove_rows[0]
    _need(stove_row.get('width') == 600 and stove_row.get('height') == 600
          and stove_row.get('tick') == original['tick']
          and stove_row.get('native_time_seconds') == original['native_time_seconds']
          and stove_row.get('frame_id') == original['frame_id'], 'Original native stove source instant/size mismatch')
    panes = original['composition']['panes']
    _need(panes[1].get('source_sha256') == stove_row.get('sha256')
          and panes[1].get('resampling') == 'NONE'
          and panes[1].get('affine') == [[1, 0, 600], [0, 1, 100], [0, 0, 1]],
          'Original right pane must attest a pixel-preserved native stove source')
    cameras = original.get('native_source_cameras')
    _need(isinstance(cameras, dict) and set(cameras) == {'bird', 'human', 'robot', 'stove'},
          'Original four independent native camera records required')
    original_bytes = (source/'model_bird.png').read_bytes()
    _need(original['composition'].get('composite_sha256') == digest(original_bytes),
          'Original composite evidence/hash mismatch')
    with Image.open(io.BytesIO(original_bytes)) as opened:
        opened.load(); canvas = opened.copy()
    full_stove = canvas.crop(RIGHT_PANE)
    pixel_sha = digest(full_stove.tobytes())
    _need(pixel_sha == stove_row.get('rgb_pixel_sha256'),
          'Extracted right-pane pixels differ from original native stove RGB evidence')
    native_png_available = (source/'stove.png').is_file()
    if native_png_available:
        _need(digest((source/'stove.png').read_bytes()) == stove_row['sha256'],
              'Available original native stove PNG hash mismatch')
    cropped = full_stove.crop(STOVE_CENTER_BOX).resize(OUTPUT_SIZE, Image.Resampling.LANCZOS)
    transformed = canvas.copy(); transformed.paste(cropped, (600, 100))
    # Full outside-region equality is stronger than checking the overview alone.
    outside_original, outside_derived = canvas.copy(), transformed.copy()
    from PIL import ImageDraw
    ImageDraw.Draw(outside_original).rectangle((600, 100, 1199, 699), fill=(0, 0, 0))
    ImageDraw.Draw(outside_derived).rectangle((600, 100, 1199, 699), fill=(0, 0, 0))
    _need(outside_original.tobytes() == outside_derived.tobytes(), 'Pixels outside the right pane changed')
    derived_bytes = _png(transformed)
    originals = {row['view']:dict(row) for row in selected['model_images']}
    result_rows = [dict(view='bird', path='model_bird.png', sha256=digest(derived_bytes), size=[1200, 800])]
    result_rows.extend(dict(view=view, path=view+'.png', sha256=originals[view]['sha256'],
                            size=originals[view]['size']) for view in ('human', 'robot'))
    destination.mkdir(parents=True, exist_ok=False)
    (destination/'original_metadata.json').write_bytes(metadata_raw)
    (destination/'source_model_bird.png').write_bytes(original_bytes)
    (destination/'model_bird.png').write_bytes(derived_bytes)
    (destination/'source_stove_pane.png').write_bytes(_png(full_stove))
    for view in ('human', 'robot'):
        tracking_raw = (source/(view+'.png')).read_bytes()
        _need(digest(tracking_raw) == originals[view]['sha256'], 'Original tracking PNG changed during preparation')
        (destination/(view+'.png')).write_bytes(tracking_raw)
    metadata = dict(schema=SCHEMA, status='PROBE_ONLY_SOURCE_PREPARATION_NOT_REQUEST_SENT',
        scenario_id='dinner_preparation_v4', native_input_protocol_version=None,
        diagnostic_condition='FIXED_PUBLIC_CAMERA_CENTER_CROP_X3', model_requests_sent=0,
        task_trials_added=0, native_sources_added=0, training_steps=0,
        model_image_count=3, original_native_source_count=4,
        model_image_order=['bird', 'human', 'robot'], model_images=result_rows,
        original_source_binding=dict(metadata_path='original_metadata.json', metadata_sha256=digest(metadata_raw),
            original_sample_schema=original['schema'], selected_original_images=selected['model_images'],
            original_model_bird_path='source_model_bird.png', original_model_bird_sha256=digest(original_bytes),
            declared_native_images=deepcopy(rows), declared_native_cameras=deepcopy(cameras),
            actual_native_stove_png_available_in_original=native_png_available,
            declared_native_stove_png_sha256=stove_row['sha256'],
            verified_native_stove_rgb_pixel_sha256=pixel_sha,
            extracted_full_stove_path='source_stove_pane.png',
            extracted_full_stove_png_is_original_native_png=False),
        transform=dict(original_composite_size=[1200, 800], original_stove_size=[600, 600],
            original_right_pane_box=list(RIGHT_PANE), fixed_stove_center_crop_box=list(STOVE_CENTER_BOX),
            crop_size=[200, 200], resized_crop_size=[600, 600], scale=3, resampling='LANCZOS',
            destination_rect=[600, 100, 600, 600],
            raw_stove_pixel_to_crop_pixel_affine=[[1, 0, -200], [0, 1, -200], [0, 0, 1]],
            raw_stove_pixel_to_derived_canvas_affine=[[3, 0, 0], [0, 3, -500], [0, 0, 1]],
            selection_rule='CONSTANT_CENTER_OF_SETUP_FIXED_600X600_PUBLIC_CAMERA_TARGET',
            uses_color_segmentation_or_object_search=False, uses_policy_or_semantic_state=False,
            new_native_camera_projection=False, display_is_derived_crop=True),
        preservation=dict(outside_right_pane_pixels_unchanged=True, left_overview_pixels_unchanged=True,
            human_robot_png_bytes_unchanged=True, original_files_modified=False),
        operator_only_source_instant=dict(tick=original['tick'], native_time_seconds=original['native_time_seconds'],
            frame_id=original['frame_id']),
        scope='Offline pixel-allocation/salience diagnostic only; not a native input version, new information, task rollout, model result or cooperation improvement.')
    (destination/'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return metadata
