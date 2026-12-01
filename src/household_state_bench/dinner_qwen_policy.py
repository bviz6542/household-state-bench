"""Pinned, three-image Dinner client; no native/model startup on import.

Endpoint identity/provenance reuse the family client; ACK boundaries are Dinner-specific.
The Dinner action catalog and input contract are independent and never change
the family parser, server or native controller. Native/camera readiness must be
validated by the operator before explicitly calling ``choose``.
"""
import base64
import json
import math
from pathlib import Path
import time
from urllib.error import HTTPError

from .family_qwen_policy import (
    IMAGE_TOKEN, MODEL_ID, MODEL_REVISION, SERVED_MODEL, LocalFamilyQwen,
    digest, write_new,
)

INGREDIENT_IDS = ('tomato_a', 'tomato_b', 'potato')
SETTING_IDS = ('plate_1', 'plate_2', 'spoon_1', 'spoon_2', 'napkin_1', 'napkin_2', 'bread_side')
VIEW_ORDER = ('bird', 'human', 'robot')
ASSISTANCE = 'NATIVE_CURRENT_PROJECTION_NOT_PURE_RGB'


def protocol_path(version='v1'):
    if version not in ('v1', 'v2', 'v3'):
        raise ValueError('Unsupported public Dinner protocol version')
    return Path(__file__).parent/('data/scenarios/dinner_preparation_v4/inference_protocol_'+version+'.json')


def load_inference_protocol(version='v1'):
    protocol = json.loads(protocol_path(version).read_text(encoding='utf-8'))
    action_catalog(protocol)
    return protocol


def action_catalog(protocol):
    expected = (['SUPPLY_INGREDIENT '+key for key in INGREDIENT_IDS]
                + ['PLACE_SETTING '+key for key in SETTING_IDS] + ['SERVE_POT', 'WAIT'])
    if (protocol.get('scenario_id') != 'dinner_preparation_v4'
            or protocol.get('public_protocol_version') not in ('v1', 'v2', 'v3')
            or protocol.get('ingredient_ids') != list(INGREDIENT_IDS)
            or protocol.get('table_setting_ids') != list(SETTING_IDS)
            or protocol.get('pot_id') != 'meal_pot'
            or protocol.get('static_action_catalog') != expected
            or protocol.get('static_action_count') != 12):
        raise ValueError('Dinner requires the complete fixed twelve-action catalog')
    return expected


def parse_action(raw, protocol):
    """Accept one exact declared line, trimming outer whitespace only."""
    if not isinstance(raw, str) or raw.strip() not in action_catalog(protocol):
        raise ValueError('Response is not exactly one declared Dinner action line')
    text = raw.strip()
    parts = text.split(' ')
    return dict(text=text, verb=parts[0], object_id=parts[1] if len(parts) == 2 else None)


def _validate_own_ack(row):
    fields = {'action', 'outcome', 'success', 'tick_start', 'tick_end', 'detail'}
    if not isinstance(row, dict) or set(row) != fields:
        raise ValueError('Only own past action/ACK feedback is accepted')
    if (type(row['success']) is not bool or type(row['tick_start']) is not int
            or type(row['tick_end']) is not int or not 0 <= row['tick_start'] <= row['tick_end']):
        raise ValueError('Invalid completed feedback interval')
    successes = {'SUCCESS', 'WAIT_COMPLETED'}
    failures = {'REJECTED_PRECONDITION', 'INVALID_OUTPUT', 'EXECUTION_FAILED'}
    if row['outcome'] not in successes | failures:
        raise ValueError('Unknown own execution outcome')
    if row['success'] != (row['outcome'] in successes):
        raise ValueError('Own ACK outcome/success mismatch')
    if any(not isinstance(row[key], str) or len(row[key]) > 1000 for key in ('action', 'detail')):
        raise ValueError('Feedback action/detail must be bounded text')


def own_feedback_prompt(rows):
    """Dinner preserves accepted-but-failed execution as EXECUTION_FAILED."""
    selected = rows[-8:]
    for row in selected:
        _validate_own_ack(row)
    return '\n\nYOUR ACTUAL PAST ACTIONS AND ACKNOWLEDGEMENTS\n'+json.dumps(selected, ensure_ascii=False)


def freeze_own_ack_prefix(rows, *, tick):
    """Validate every completed own ACK and serialize its captured full prefix.

    The caller must freeze this prefix before taking the images. A native tick
    alone cannot distinguish a later same-tick rejection from an earlier ACK.
    """
    if not isinstance(rows, list) or type(tick) is not int or tick < 0:
        raise ValueError('A full own ACK prefix and nonnegative capture tick are required')
    previous_end = 0
    for row in rows:
        _validate_own_ack(row)  # Validate all rows, not only the final eight.
        if row['tick_end'] > tick:
            raise ValueError('Future or incomplete ACK is not model input')
        if row['tick_start'] < previous_end:
            raise ValueError('Own ACK prefix must preserve completed robot action order')
        previous_end = row['tick_end']
    return (json.dumps(rows, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False)+'\n').encode('utf-8')


def load_frozen_own_ack_prefix(sample, metadata, supplied_feedback):
    """Bind own feedback to the saved pre-capture prefix, never final feedback."""
    boundary = metadata.get('own_ack_boundary')
    fields = {'schema', 'path', 'sha256', 'prefix_count', 'selected_count',
              'event_prefix_ack_id', 'capture_tick', 'capture_frame_id',
              'prefix_frozen_before_capture', 'selection'}
    if (not isinstance(boundary, dict) or set(boundary) != fields
            or boundary.get('schema') != 'dinner_own_ack_boundary_v1'
            or boundary.get('path') != 'own_ack_prefix.json'
            or boundary.get('prefix_frozen_before_capture') is not True
            or boundary.get('selection') != 'LAST_EIGHT_FROM_FROZEN_PREFIX'
            or any(type(boundary.get(key)) is not int for key in
                   ('capture_tick', 'capture_frame_id', 'event_prefix_ack_id'))
            or boundary.get('capture_tick') != metadata['tick']
            or boundary.get('capture_frame_id') != metadata['frame_id']
            or boundary.get('event_prefix_ack_id') != metadata['ack_id']):
        raise ValueError('Own ACK capture boundary mismatch')
    raw = (Path(sample)/'own_ack_prefix.json').read_bytes()
    prefix = json.loads(raw.decode('utf-8'))
    canonical = freeze_own_ack_prefix(prefix, tick=metadata['tick'])
    if (raw != canonical or digest(raw) != boundary.get('sha256')
            or type(boundary.get('prefix_count')) is not int
            or boundary['prefix_count'] != len(prefix)
            or type(boundary.get('selected_count')) is not int
            or boundary['selected_count'] != min(8, len(prefix))):
        raise ValueError('Own ACK prefix hash/count mismatch')
    supplied = freeze_own_ack_prefix(supplied_feedback, tick=metadata['tick'])
    if supplied != raw:
        raise ValueError('Supplied feedback differs from the frozen pre-capture own ACK prefix')
    return prefix


def build_request(sample_dir, feedback, protocol, served_model=SERVED_MODEL, max_tokens=192):
    """Bind a static public prompt and exactly three saved same-tick PNGs.

    Metadata is an adapter attestation, not an independent claim about image
    visibility or pixel capture. Operator metadata is never copied into text.
    """
    catalog = action_catalog(protocol)
    if type(max_tokens) is not int or max_tokens != 192:
        raise ValueError('Dinner action decoding is pinned to 192 tokens')
    sample = Path(sample_dir)
    metadata = json.loads((sample/'metadata.json').read_text(encoding='utf-8'))
    version = protocol['public_protocol_version']
    protocol_bytes = protocol_path(version).read_bytes()
    if json.loads(protocol_bytes) != protocol:
        raise ValueError('Public Dinner protocol changed after loading')
    if (metadata.get('schema') != 'dinner_model_input_sample_'+version
            or metadata.get('scenario_id') != 'dinner_preparation_v4'
            or metadata.get('protocol_version') != version
            or metadata.get('protocol_sha256_kind') != 'packaged_file_bytes'
            or metadata.get('protocol_sha256') != digest(protocol_bytes)):
        raise ValueError('Public Dinner protocol/sample mismatch')
    if (metadata.get('condition') != 'identity_captioned'
            or metadata.get('identity_position_assistance') != ASSISTANCE
            or metadata.get('privileged_current_state') is not False
            or metadata.get('viewer_progress_in_model_inputs') is not False
            or metadata.get('future_human_plan_included') is not False):
        raise ValueError('Dinner input condition/privacy declarations mismatch')
    for key in ('tick', 'frame_id', 'ack_id'):
        if type(metadata.get(key)) is not int or metadata[key] < 0:
            raise ValueError('Nonnegative current tick/frame/ACK IDs required')
    native_time = metadata.get('native_time_seconds')
    if (metadata.get('same_simulation_tick') is not True
            or not isinstance(native_time, (float, int)) or isinstance(native_time, bool)
            or not math.isfinite(native_time) or native_time < 0):
        raise ValueError('Same current native tick/time required')
    if version == 'v2':
        from .dinner_composite_input import validate_composite_sample
        validate_composite_sample(sample, metadata)
    elif version == 'v3':
        from .dinner_native_crop_input import validate_native_crop_sample
        validate_native_crop_sample(sample, metadata)
    rows = metadata.get('model_images', [])
    if metadata.get('model_image_order') != list(VIEW_ORDER) or len(rows) != 3:
        raise ValueError('Exactly three Dinner images in bird,human,robot order required')
    prompt_row = metadata.get('prompt', {})
    prompt = (sample/'prompt.txt').read_bytes()
    if (prompt_row.get('path') != 'prompt.txt' or digest(prompt) != prompt_row.get('sha256')
            or prompt != protocol['neutral_prompt'].encode('utf-8')):
        raise ValueError('Saved Dinner prompt changed or contains a dynamic suffix')
    content, image_rows = [], []
    for view, row in zip(VIEW_ORDER, rows):
        expected_path = 'model_bird.png' if view == 'bird' else view+'.png'
        if (row.get('view') != view or row.get('path') != expected_path
                or type(row.get('tick')) is not int or row['tick'] != metadata['tick']):
            raise ValueError('Dinner image identity/path/current tick mismatch')
        raw = (sample/expected_path).read_bytes()
        if not raw.startswith(b'\x89PNG\r\n\x1a\n') or digest(raw) != row.get('sha256'):
            raise ValueError('Actual Dinner PNG input/hash mismatch')
        content.append(dict(type='image_url', image_url=dict(url='data:image/png;base64,'+base64.b64encode(raw).decode('ascii'))))
        image_rows.append(dict(view=view, path=expected_path, sha256=digest(raw), tick=row['tick']))
    frozen_prefix = load_frozen_own_ack_prefix(sample, metadata, feedback)
    ack_text = own_feedback_prompt(frozen_prefix)
    text = prompt.decode('utf-8') + ack_text
    text += '\n\nChoose exactly one action line from the same complete static list:\n'+'\n'.join(catalog)
    content.append(dict(type='text', text=text))
    payload = dict(model=served_model, messages=[dict(role='user', content=content)],
                   temperature=0, top_p=1, repetition_penalty=1, max_tokens=max_tokens,
                   return_token_ids=True, chat_template_kwargs=dict(enable_thinking=False))
    return payload, dict(model_images=image_rows, public_text_sha256=digest(text.encode('utf-8')),
        protocol_sha256=digest(protocol_bytes), protocol_version=version, static_action_count=12,
        identity_position_assistance=ASSISTANCE, privileged_current_state=False,
        tick=metadata['tick'], frame_id=metadata['frame_id'], ack_id=metadata['ack_id'],
        own_ack_boundary=dict(metadata['own_ack_boundary']))


class LocalDinnerQwen(LocalFamilyQwen):
    """Reuse pinned endpoint verification, with Dinner-specific requests/parsing."""
    def choose(self, sample_dir, feedback, protocol):
        sample = Path(sample_dir)
        payload, inputs = build_request(sample, feedback, protocol, self.served_model)
        raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
        write_new(sample/'inference_request.json', payload)
        started = time.monotonic()
        try:
            response = self.request('/v1/chat/completions', payload)
            write_new(sample/'inference_response.json', response)
            if response.get('model') != self.served_model or len(response.get('choices', [])) != 1:
                raise ValueError('Unexpected model or completion count')
            choice = response['choices'][0]
            message = choice['message']
            if message.get('reasoning') or message.get('reasoning_content'):
                raise ValueError('Expected the declared non-thinking decoding mode')
            tokens = response.get('prompt_token_ids')
            if not isinstance(tokens, list):
                raise ValueError('Server must return auditable prompt token IDs')
            groups = sum(token == IMAGE_TOKEN and (i == 0 or tokens[i-1] != IMAGE_TOKEN)
                         for i, token in enumerate(tokens))
            if groups != 3:
                raise ValueError('Processor tokenization did not contain exactly three image groups')
            text = message.get('content') or ''
            if not isinstance(text, str):
                raise ValueError('Expected a text completion from the local server')
            try:
                action, parse_error = parse_action(text, protocol), None
            except ValueError as error:
                action, parse_error = None, str(error)
            record = dict(status='RESPONSE_RECEIVED', model_request_sent=True, model=MODEL_ID,
                served_model=self.served_model, revision=MODEL_REVISION, server=self.base,
                model_source=self.provenance, wall_seconds=time.monotonic()-started,
                raw_text=text, action=action, parse_error=parse_error, output_repaired=False,
                request_sha256=digest(raw), input_metadata=inputs, image_groups=groups,
                prompt_token_count=len(tokens), finish_reason=choice.get('finish_reason'))
            write_new(sample/'decision.json', record)
            return record
        except BaseException as error:
            write_new(sample/'inference_error.json', dict(status='INFERENCE_ERROR', model_request_sent=True,
                error=repr(error), wall_seconds=time.monotonic()-started, request_sha256=digest(raw),
                http_error_body=error.read(1024**2).decode('utf-8', errors='replace') if isinstance(error, HTTPError) else None))
            raise
