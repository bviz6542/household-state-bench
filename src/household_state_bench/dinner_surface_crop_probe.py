"""Strict PROBE_ONLY crop packet verification and physical-query construction.

No native environment, endpoint, clock, seed or model is started. Original
surface probes and native v2/v3 packets are not accepted as crop packets.
"""
import base64
import io
import json
from pathlib import Path

from .dinner_qwen_policy import digest, MODEL_ID, MODEL_REVISION, SERVED_MODEL
from .dinner_stove_crop import SCHEMA, RIGHT_PANE, STOVE_CENTER_BOX, OUTPUT_SIZE
from .dinner_surface_probe import PHYSICAL_QUESTION, SURFACE_LABELS, parse_surface

TRANSFORM = dict(original_composite_size=[1200, 800], original_stove_size=[600, 600],
    original_right_pane_box=list(RIGHT_PANE), fixed_stove_center_crop_box=list(STOVE_CENTER_BOX),
    crop_size=[200, 200], resized_crop_size=[600, 600], scale=3, resampling='LANCZOS',
    destination_rect=[600, 100, 600, 600],
    raw_stove_pixel_to_crop_pixel_affine=[[1, 0, -200], [0, 1, -200], [0, 0, 1]],
    raw_stove_pixel_to_derived_canvas_affine=[[3, 0, 0], [0, 3, -500], [0, 0, 1]],
    selection_rule='CONSTANT_CENTER_OF_SETUP_FIXED_600X600_PUBLIC_CAMERA_TARGET',
    uses_color_segmentation_or_object_search=False, uses_policy_or_semantic_state=False,
    new_native_camera_projection=False, display_is_derived_crop=True)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def image_from_bytes(raw, expected_size=None):
    from PIL import Image
    require(raw.startswith(b'\x89PNG\r\n\x1a\n') and len(raw) <= 16*1024**2, 'Bounded original PNG bytes required')
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        require(image.mode == 'RGB' and 64 <= image.width <= 2400 and 64 <= image.height <= 2400,
                'RGB PNG dimensions out of bounds')
        require(expected_size is None or image.size == expected_size, 'Unexpected source/crop image dimensions')
        return image.copy()


def build_probe_request(case_dir, question=PHYSICAL_QUESTION, served_model=SERVED_MODEL, max_tokens=32):
    """Verify the crop against preserved original pixels, then build one query."""
    from PIL import Image
    require(question == PHYSICAL_QUESTION and served_model == SERVED_MODEL
            and type(max_tokens) is int and max_tokens == 32, 'Frozen question/model/32-token decoding required')
    sample = Path(case_dir).resolve()
    frozen = {}
    def raw_file(name, expected=None):
        path = sample/name; raw = path.read_bytes(); actual = digest(raw)
        require(expected is None or actual == expected, 'Pinned crop/source file hash mismatch: '+name)
        frozen[str(path)] = actual
        return raw
    metadata_raw = raw_file('metadata.json'); m = json.loads(metadata_raw.decode('utf-8'))
    require(m.get('schema') == SCHEMA and m.get('status') == 'PROBE_ONLY_SOURCE_PREPARATION_NOT_REQUEST_SENT'
            and m.get('scenario_id') == 'dinner_preparation_v4'
            and 'native_input_protocol_version' in m and m['native_input_protocol_version'] is None
            and 'protocol_version' not in m and m.get('diagnostic_condition') == 'FIXED_PUBLIC_CAMERA_CENTER_CROP_X3'
            and m.get('model_image_count') == 3 and m.get('original_native_source_count') == 4
            and all(m.get(k) == 0 for k in ('model_requests_sent', 'task_trials_added', 'native_sources_added', 'training_steps')),
            'Only the unrun PROBE_ONLY crop sample schema is accepted')
    require(m.get('transform') == TRANSFORM, 'Fixed public center-crop transform changed')
    require(m.get('preservation') == dict(outside_right_pane_pixels_unchanged=True,
            left_overview_pixels_unchanged=True, human_robot_png_bytes_unchanged=True, original_files_modified=False),
            'Original source/pixel preservation declarations required')
    b = m['original_source_binding']
    require(b.get('metadata_path') == 'original_metadata.json'
            and b.get('original_model_bird_path') == 'source_model_bird.png'
            and b.get('extracted_full_stove_path') == 'source_stove_pane.png'
            and b.get('extracted_full_stove_png_is_original_native_png') is False,
            'Explicit original-source and derived-stove paths required')
    original_raw = raw_file('original_metadata.json', b['metadata_sha256'])
    original = json.loads(original_raw.decode('utf-8'))
    require(original.get('schema') == b.get('original_sample_schema') == 'dinner_model_input_sample_v2'
            and original.get('protocol_version') == 'v2' and original.get('native_source_count') == 4
            and original.get('model_image_order') == ['bird', 'human', 'robot'], 'Original four-source v2 provenance required')
    require(b.get('declared_native_images') == original.get('raw_images')
            and b.get('declared_native_cameras') == original.get('native_source_cameras')
            and isinstance(original.get('native_source_cameras'), dict)
            and set(original['native_source_cameras']) == {'bird', 'human', 'robot', 'stove'},
            'Original native-camera/source declarations changed')
    originals = original.get('model_images', [])
    recorded = b.get('selected_original_images', [])
    require(len(originals) == len(recorded) == 3, 'Original selected three-image records required')
    source_raw = raw_file('source_model_bird.png', b['original_model_bird_sha256'])
    require(digest(source_raw) == originals[0].get('sha256') == original['composition']['composite_sha256'],
            'Original composite PNG binding changed')
    canvas = image_from_bytes(source_raw, (1200, 800)); full = canvas.crop(RIGHT_PANE)
    stove_rows = [r for r in original['raw_images'] if r.get('view') == 'stove']
    require(len(stove_rows) == 1, 'Exactly one original stove source required')
    stove = stove_rows[0]
    require(digest(full.tobytes()) == stove.get('rgb_pixel_sha256') == b.get('verified_native_stove_rgb_pixel_sha256')
            and stove.get('sha256') == b.get('declared_native_stove_png_sha256'), 'Original native stove RGB/PNG binding mismatch')
    extracted = image_from_bytes(raw_file('source_stove_pane.png'), (600, 600))
    require(extracted.tobytes() == full.tobytes(), 'Preserved full stove-pane pixels changed')
    expected = canvas.copy()
    expected.paste(full.crop(STOVE_CENTER_BOX).resize(OUTPUT_SIZE, Image.Resampling.LANCZOS), (600, 100))
    require(m.get('model_image_order') == ['bird', 'human', 'robot'] and len(m.get('model_images', [])) == 3,
            'Exactly three selected crop images required')
    content, images = [], []
    for index, (view, name) in enumerate(zip(('bird', 'human', 'robot'), ('model_bird.png', 'human.png', 'robot.png'))):
        row, prior, record = m['model_images'][index], originals[index], recorded[index]
        require(row.get('view') == prior.get('view') == record.get('view') == view
                and row.get('path') == prior.get('path') == record.get('path') == name
                and record.get('sha256') == prior.get('sha256'), 'Original/derived three-image order/path linkage mismatch')
        raw = raw_file(name, row['sha256']); image = image_from_bytes(raw)
        require(row.get('size') == [image.width, image.height], 'Declared crop image size differs')
        if view == 'bird':
            require(image.size == (1200, 800) and image.tobytes() == expected.tobytes(),
                    'Derived pixels differ from fixed crop or changed outside-pane pixels')
        else:
            require(digest(raw) == prior['sha256'], 'Human/robot original PNG bytes changed')
        content.append(dict(type='image_url', image_url=dict(url='data:image/png;base64,'+base64.b64encode(raw).decode('ascii'))))
        images.append(dict(view=view, path=name, sha256=digest(raw), size=[image.width, image.height]))
    content.append(dict(type='text', text=question))
    payload = dict(model=served_model, messages=[dict(role='user', content=content)], temperature=0,
        top_p=1, repetition_penalty=1, max_tokens=32, return_token_ids=True, chat_template_kwargs=dict(enable_thinking=False))
    binding = dict(schema='dinner_surface_crop_query_binding_v1', probe_only=True, metadata_sha256=digest(metadata_raw),
        original_metadata_sha256=digest(original_raw), model_images=images,
        original_image_sha256=[r['sha256'] for r in originals], question_sha256=digest(question.encode('utf-8')),
        model=MODEL_ID, revision=MODEL_REVISION, image_count=3, native_rollouts_added=0,
        original_native_source_count=4, native_input_protocol_version=None, source_files=frozen,
        original_pixel_transform_verified=True, mission_ACK_goal_reference_or_source_paths_in_text=False)
    return payload, binding
