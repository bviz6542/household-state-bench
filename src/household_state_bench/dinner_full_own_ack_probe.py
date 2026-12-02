"""PROBE_ONLY full-own-ACK counterfactuals cloned from original native V3 wire.

No native action, model, endpoint, seed or clock is started. The only changed
payload substring is the original last-eight ACK JSON list, replaced with the
complete SAME frozen pre-capture own prefix. No summary or extra instruction.
"""
from copy import deepcopy
import base64
import io
import json
from pathlib import Path

from .dinner_qwen_policy import (
    IMAGE_TOKEN, MODEL_ID, MODEL_REVISION, SERVED_MODEL, action_catalog,
    build_request as build_original_request, digest, load_inference_protocol,
    load_frozen_own_ack_prefix, parse_action as original_parse_action,
)

ACK_HEADER = '\n\nYOUR ACTUAL PAST ACTIONS AND ACKNOWLEDGEMENTS\n'
ACTION_FOOTER_HEADER = '\n\nChoose exactly one action line from the same complete static list:\n'
ROOT_FILES = ('metadata.json', 'model_bird.png', 'human.png', 'robot.png', 'prompt.txt',
              'own_ack_prefix.json', 'inference_request.json', 'inference_response.json', 'decision.json')
ARCHIVE_FILES = ('bird.png', 'human.png', 'robot.png', 'stove.png', 'model_bird.png',
                 'prompt.txt', 'own_ack_prefix.json', 'metadata.json')
REQUIRED_FILES = ROOT_FILES + tuple('source_v2/'+name for name in ARCHIVE_FILES)


def require(ok, message):
    if not ok: raise ValueError(message)


def wire_bytes(payload):
    return json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')


def parse_action(raw):
    """Original twelve-string parser, with no repair or native acceptance claim."""
    return original_parse_action(raw, load_inference_protocol('v3'))


def build_probe_request(sample_dir):
    """Return one cloned full-prefix request and operator-only immutable binding."""
    from PIL import Image
    sample = Path(sample_dir).resolve()
    raws = {name:(sample/name).read_bytes() for name in REQUIRED_FILES}
    source_files = {name:digest(raw) for name, raw in raws.items()}
    metadata = json.loads(raws['metadata.json'].decode('utf-8'))
    require(metadata.get('schema') == 'dinner_model_input_sample_v3'
            and metadata.get('protocol_version') == 'v3' and metadata.get('probe_only') is False,
            'Complete original native V3 packet required, not a PROBE_ONLY packet')
    prefix = json.loads(raws['own_ack_prefix.json'].decode('utf-8'))
    prefix = load_frozen_own_ack_prefix(sample, metadata, prefix)
    require(len(prefix) > 8, 'Full-history condition needs a saved prefix longer than eight rows')
    protocol = load_inference_protocol('v3')
    # This validates actual four raw sources, cameras, v3 crop reconstruction,
    # original protocol/prompt and current same-tick/full-own-ACK boundary.
    expected, expected_input = build_original_request(sample, prefix, protocol)
    original = json.loads(raws['inference_request.json'].decode('utf-8'))
    require(original == expected, 'Original wire differs from exact verified native V3 last-eight request')
    source_v2 = json.loads(raws['source_v2/metadata.json'].decode('utf-8'))
    require(digest(raws['source_v2/prompt.txt']) == source_v2['prompt']['sha256'], 'Archived original v2 prompt changed')
    original_wire = wire_bytes(original)
    response = json.loads(raws['inference_response.json'].decode('utf-8'))
    decision = json.loads(raws['decision.json'].decode('utf-8'))
    require(response.get('model') == SERVED_MODEL and len(response.get('choices', [])) == 1,
            'One original completion from the pinned served model required')
    choice = response['choices'][0]; message = choice.get('message', {})
    require(isinstance(message.get('content'), str) and not message.get('reasoning')
            and not message.get('reasoning_content'), 'Original non-thinking text response required')
    tokens = response.get('prompt_token_ids')
    require(isinstance(tokens, list) and tokens and all(type(t) is int for t in tokens), 'Actual original prompt token IDs required')
    groups = sum(t == IMAGE_TOKEN and (i == 0 or tokens[i-1] != IMAGE_TOKEN) for i, t in enumerate(tokens))
    require(groups == 3, 'Original response does not attest three image groups')
    require(decision.get('status') == 'RESPONSE_RECEIVED' and decision.get('model_request_sent') is True
            and decision.get('model') == MODEL_ID and decision.get('revision') == MODEL_REVISION
            and decision.get('served_model') == SERVED_MODEL and decision.get('image_groups') == 3
            and decision.get('output_repaired') is False
            and decision.get('raw_text') == message['content']
            and decision.get('request_sha256') == digest(original_wire)
            and decision.get('input_metadata') == expected_input,
            'Original response/decision/request/input provenance differs')
    images = []
    parts = original['messages'][0]['content']
    for view, name, part in zip(('bird', 'human', 'robot'), ('model_bird.png', 'human.png', 'robot.png'), parts[:3]):
        url = part['image_url']['url']
        require(url.startswith('data:image/png;base64,'), 'Original PNG data URI required')
        raw = base64.b64decode(url.split(',', 1)[1], validate=True)
        require(raw == raws[name], 'Original wire PNG bytes differ from selected source')
        with Image.open(io.BytesIO(raw)) as image:
            image.load(); require(image.mode == 'RGB', 'Original RGB selected images required')
            size = [image.width, image.height]
        images.append(dict(view=view, path=name, sha256=digest(raw), size=size))
    processor = response.get('processor_metadata', {})
    require(len(processor.get('image_grid_thw', [])) == 3
            and processor.get('images') == [dict(sha256=row['sha256'], size=row['size']) for row in images],
            'Original processor/source PNG binding differs')
    text = parts[-1]['text']; prompt = raws['prompt.txt'].decode('utf-8')
    require(text.startswith(prompt+ACK_HEADER) and text.count(ACK_HEADER) == 1, 'Ambiguous original ACK header/span')
    start = len(prompt)+len(ACK_HEADER)
    selected, end = json.JSONDecoder().raw_decode(text, start)
    baseline_json = json.dumps(prefix[-8:], ensure_ascii=False)
    footer = ACTION_FOOTER_HEADER+'\n'.join(action_catalog(protocol))
    require(selected == prefix[-8:] and text[start:end] == baseline_json and text[end:] == footer,
            'Original ACK span is not the exact saved last-eight JSON list and static footer')
    full_json = json.dumps(prefix, ensure_ascii=False)
    changed_text = text[:start]+full_json+text[end:]
    require(len(changed_text) <= 60000, 'Full own history exceeds the unchanged endpoint text limit; exclude without truncation')
    payload = deepcopy(original)
    payload['messages'][0]['content'][-1]['text'] = changed_text
    # A reverse substitution must restore the ENTIRE original payload.
    restored = deepcopy(payload)
    restored['messages'][0]['content'][-1]['text'] = changed_text[:start]+baseline_json+changed_text[start+len(full_json):]
    require(restored == original, 'Counterfactual changed fields outside the ACK JSON span')
    require({name:digest((sample/name).read_bytes()) for name in REQUIRED_FILES} == source_files,
            'Original sources changed during CPU preparation')
    binding = dict(schema='dinner_full_own_ack_counterfactual_binding_v1', probe_only=True,
        source_sample_dir=str(sample), source_files=source_files, metadata_sha256=source_files['metadata.json'],
        original_request_sha256=source_files['inference_request.json'], original_wire_request_sha256=digest(original_wire),
        original_response_sha256=source_files['inference_response.json'], original_decision_sha256=source_files['decision.json'],
        prompt_sha256=source_files['prompt.txt'], image_sha256=[row['sha256'] for row in images], model_images=images,
        own_ack_prefix_sha256=source_files['own_ack_prefix.json'], own_ack_prefix_count=len(prefix),
        original_window_count=8, full_window_count=len(prefix), own_ack_boundary=deepcopy(metadata['own_ack_boundary']),
        original_text_sha256=digest(text.encode('utf-8')), counterfactual_text_sha256=digest(changed_text.encode('utf-8')),
        counterfactual_request_sha256=digest(wire_bytes(payload)), original_prompt_token_count=len(tokens),
        original_raw_action_text=message['content'], changed_json_span=[start, end],
        max_tokens=192, static_action_count=12, model=MODEL_ID, revision=MODEL_REVISION,
        images_goal_footer_and_other_fields_unchanged=True, prefix_extended_beyond_capture=False,
        summary_or_instruction_added=False, output_repaired=False, native_execution=False,
        task_trial=False, native_input_protocol_version=None, native_action_acceptance='NOT_EVALUATED')
    return payload, binding
