"""Native Dinner input v3: fixed crop of four fresh current native sources.

This is separate from PROBE_ONLY saved-frame probes. It preserves an untouched
live v2 source packet, full raw stove pixels, current ACK prefix and cameras.
Only the explicit native v3 image/prompt contract changes. No model is started.
"""
from copy import deepcopy
import io
import json
from pathlib import Path

from .dinner_composite_input import export_dinner_composite_input, validate_composite_sample

CROP = dict(source_size=[600, 600], fixed_crop_box=[200, 200, 400, 400], crop_size=[200, 200],
    resized_size=[600, 600], scale=3, resampling='LANCZOS', destination_rect=[600, 100, 600, 600],
    raw_stove_pixel_to_derived_canvas_affine=[[3, 0, 0], [0, 3, -500], [0, 0, 1]],
    selection_rule='CONSTANT_CENTER_OF_SETUP_FIXED_PUBLIC_CAMERA_NO_STATE_OR_OBJECT_TRACKING', new_native_camera=False)


def _require(ok, message):
    if not ok: raise ValueError(message)


def _sha(raw):
    import hashlib
    return hashlib.sha256(raw).hexdigest()


def _image(raw):
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as opened:
        opened.load(); _require(opened.mode == 'RGB', 'Actual RGB native images required')
        return opened.copy()


def export_dinner_native_crop_input(output_dir, capture, frame_info, *, region_anchors,
                                     own_ack_prefix, stove_capture, provenance=None):
    from PIL import Image
    from .dinner_qwen_policy import load_inference_protocol, protocol_path
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=False)
    source = out/'source_v2'
    export_dinner_composite_input(source, capture, frame_info, region_anchors=region_anchors,
        own_ack_prefix=own_ack_prefix, stove_capture=stove_capture, provenance=provenance)
    source_meta_raw = (source/'metadata.json').read_bytes()
    original = json.loads(source_meta_raw.decode('utf-8'))
    composite_raw = (source/'model_bird.png').read_bytes()
    composite = _image(composite_raw); stove = _image((source/'stove.png').read_bytes())
    display = composite.copy()
    display.paste(stove.crop((200, 200, 400, 400)).resize((600, 600), Image.Resampling.LANCZOS), (600, 100))
    buffer = io.BytesIO(); display.save(buffer, format='PNG'); derived = buffer.getvalue()
    (out/'model_bird.png').write_bytes(derived)
    for name in ('human.png', 'robot.png', 'own_ack_prefix.json'):
        (out/name).write_bytes((source/name).read_bytes())
    protocol_raw = protocol_path('v3').read_bytes(); protocol = load_inference_protocol('v3')
    _require(protocol['native_stove_crop'] == CROP and json.loads(protocol_raw) == protocol,
             'Pinned native v3 fixed-crop protocol required')
    prompt = protocol['neutral_prompt'].encode('utf-8'); (out/'prompt.txt').write_bytes(prompt)
    m = deepcopy(original)
    m.update(schema='dinner_model_input_sample_v3', protocol_version='v3', protocol_sha256=_sha(protocol_raw),
        prompt=dict(path='prompt.txt', sha256=_sha(prompt)),
        source_v2=dict(metadata_path='source_v2/metadata.json', metadata_sha256=_sha(source_meta_raw),
            composite_path='source_v2/model_bird.png', composite_sha256=_sha(composite_raw),
            protocol_sha256=original['protocol_sha256'], freshly_captured_current_native_packet=True),
        composition=dict(schema='dinner_overview_fixed_stove_crop_native_v3', canvas_size=[1200, 800],
            original_v2_composite_path='source_v2/model_bird.png', original_v2_composite_sha256=_sha(composite_raw),
            composite_path='model_bird.png', composite_sha256=_sha(derived), single_projection=False,
            overview_pane_unchanged=True, human_robot_raw_unchanged=True, fixed_stove_crop=deepcopy(CROP)),
        native_input_v3=True, probe_only=False)
    m['raw_images'] = [dict(row, path='source_v2/'+row['path']) for row in original['raw_images']]
    m['model_images'][0].update(sha256=_sha(derived))
    m['projection_provenance']['display_transform'] = 'EXPLICIT_FIXED_PUBLIC_CAMERA_CENTER_CROP_X3'
    (out/'metadata.json').write_text(json.dumps(m, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    validate_native_crop_sample(out, m)
    return dict(output=str(out), protocol_version='v3', image_count=3, native_source_count=4, model_request_sent=False)


export_dinner_native_crop_input.public_protocol_version = 'v3'


def validate_native_crop_sample(sample, metadata):
    from PIL import Image
    from .dinner_qwen_policy import load_frozen_own_ack_prefix, protocol_path
    sample = Path(sample)
    _require(metadata.get('schema') == 'dinner_model_input_sample_v3' and metadata.get('protocol_version') == 'v3'
             and metadata.get('native_input_v3') is True and metadata.get('probe_only') is False
             and metadata.get('native_source_count') == 4, 'Explicit native v3 sample required; probes are not native inputs')
    protocol_raw = protocol_path('v3').read_bytes(); protocol = json.loads(protocol_raw.decode('utf-8'))
    prompt = (sample/'prompt.txt').read_bytes()
    _require(metadata.get('protocol_sha256_kind') == 'packaged_file_bytes'
             and metadata.get('protocol_sha256') == _sha(protocol_raw) and protocol.get('native_stove_crop') == CROP
             and metadata.get('prompt') == dict(path='prompt.txt', sha256=_sha(prompt))
             and prompt == protocol['neutral_prompt'].encode('utf-8'), 'Native v3 protocol/public prompt binding mismatch')
    b = metadata.get('source_v2', {})
    _require(b.get('metadata_path') == 'source_v2/metadata.json' and b.get('composite_path') == 'source_v2/model_bird.png'
             and b.get('freshly_captured_current_native_packet') is True, 'Current native v2 source archive required')
    source = sample/'source_v2'; raw = (source/'metadata.json').read_bytes(); original = json.loads(raw.decode('utf-8'))
    _require(_sha(raw) == b.get('metadata_sha256') and original.get('schema') == 'dinner_model_input_sample_v2'
             and original.get('protocol_version') == 'v2' and original.get('protocol_sha256') == _sha(protocol_path('v2').read_bytes())
             == b.get('protocol_sha256'), 'Archived v2 native metadata/protocol binding mismatch')
    validate_composite_sample(source, original)
    for key in ('tick', 'native_time_seconds', 'frame_id', 'ack_id', 'own_ack_boundary', 'native_source_cameras',
                'raw_image_order', 'identity_captions', 'public_region_anchors', 'condition', 'privileged_current_state',
                'viewer_progress_in_model_inputs', 'future_human_plan_included', 'model_image_order', 'status',
                'same_simulation_tick', 'dynamic_caption_fields'):
        _require(metadata.get(key) == original.get(key), 'Native v3 changed current source/ACK/camera field: '+key)
    _require(metadata.get('raw_images') == [dict(row, path='source_v2/'+row['path']) for row in original['raw_images']],
             'Native v3 raw archive paths/hash mismatch')
    _require((sample/'own_ack_prefix.json').read_bytes() == (source/'own_ack_prefix.json').read_bytes(), 'Native v3 ACK archive differs')
    load_frozen_own_ack_prefix(sample, metadata, json.loads((sample/'own_ack_prefix.json').read_text(encoding='utf-8')))
    original_raw = (source/'model_bird.png').read_bytes(); derived_raw = (sample/'model_bird.png').read_bytes()
    _require(_sha(original_raw) == b.get('composite_sha256'), 'Original native v2 composite hash mismatch')
    original_image = _image(original_raw); stove = _image((source/'stove.png').read_bytes())
    expected = original_image.copy()
    expected.paste(stove.crop((200, 200, 400, 400)).resize((600, 600), Image.Resampling.LANCZOS), (600, 100))
    derived = _image(derived_raw)
    _require(derived.size == (1200, 800) and derived.tobytes() == expected.tobytes(), 'Native v3 differs from fixed crop/outside-pane preservation')
    _require(metadata.get('composition') == dict(schema='dinner_overview_fixed_stove_crop_native_v3', canvas_size=[1200, 800],
        original_v2_composite_path='source_v2/model_bird.png', original_v2_composite_sha256=_sha(original_raw),
        composite_path='model_bird.png', composite_sha256=_sha(derived_raw), single_projection=False,
        overview_pane_unchanged=True, human_robot_raw_unchanged=True, fixed_stove_crop=deepcopy(CROP)),
        'Explicit native v3 crop affine/composite provenance mismatch')
    expected_images = deepcopy(original['model_images']); expected_images[0]['sha256'] = _sha(derived_raw)
    _require(metadata.get('model_images') == expected_images, 'Native v3 selected-image linkage mismatch')
    for view in ('human', 'robot'):
        _require((sample/(view+'.png')).read_bytes() == (source/(view+'.png')).read_bytes(), 'Native v3 tracking view changed')
