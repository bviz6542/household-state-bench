"""Public three-view inputs for the living-room successor; no simulator or model startup."""
import hashlib
import json
from pathlib import Path

from .family_qwen_policy import LocalFamilyQwen as _LegacyClient
from .family_qwen_policy import IMAGE_TOKEN, MODEL_ID, MODEL_REVISION, digest, feedback_prompt, write_new


def load_protocol():
    path = Path(__file__).parent / 'data/scenarios/family_travel_livingroom_v3/inference_protocol.json'
    return json.loads(path.read_text(encoding='utf-8'))


def action_catalog(protocol):
    return list(protocol['complete_static_grammar'])


def public_prompt(protocol):
    return protocol['neutral_prompt'] + '\n\nComplete static action list:\n' + '\n'.join(action_catalog(protocol)) + '\n'


def parse_action(raw, protocol):
    if not isinstance(raw, str) or raw.strip() not in action_catalog(protocol):
        raise ValueError('Response is not exactly one complete static action line')
    text = raw.strip()
    fields = text.split(' ')
    return dict(text=text, verb=fields[0], object_id=fields[1] if len(fields) == 2 else None)


def export_input(folder, capture, current, protocol=None, *, font_path=None, provenance=None):
    """Only images, current identity labels, static public mission. No FSM argument."""
    from .family_visualization import caption_bird_identities
    protocol = load_protocol() if protocol is None else protocol
    if set(capture['frames']) != {'bird', 'human', 'robot'}:
        raise ValueError('Exactly three simultaneous native views required')
    if type(current['tick']) is not int or current['tick'] < 0:
        raise ValueError('A current control tick is required')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for name in ('bird', 'human', 'robot'):
        path = folder / (name + '.png')
        capture['frames'][name].save(path, format='PNG')
        rows.append(dict(view=name, path=path.name, sha256=digest(path.read_bytes())))
    bird, labels = caption_bird_identities(capture,
        object_ids=protocol['object_ids'] + protocol.get('public_region_ids', []), font_path=font_path)
    bird.save(folder / 'model_bird.png', format='PNG')
    selected = [dict(row) for row in rows]
    selected[0].update(path='model_bird.png', sha256=digest((folder/'model_bird.png').read_bytes()))
    prompt = public_prompt(protocol)
    (folder/'prompt.txt').write_bytes(prompt.encode('utf-8'))
    metadata = dict(schema='family_livingroom_public_input_v3', tick=current['tick'],
        native_time_seconds=current['native_time_seconds'], raw_images=rows, model_images=selected,
        model_image_order=['bird', 'human', 'robot'], identity_captions=labels,
        prompt=dict(path='prompt.txt', sha256=digest((folder/'prompt.txt').read_bytes())),
        protocol_sha256=digest(json.dumps(protocol, ensure_ascii=False, sort_keys=True).encode('utf-8')),
        viewer_progress_in_model_inputs=False, future_human_plan_included=False,
        current_caption_facts=None, model_request_sent=False, camera_provenance=provenance,
        native_capture_truth_verified_by_exporter=False)
    write_new(folder/'metadata.json', metadata)
    return metadata


class LocalLivingroomQwen(_LegacyClient):
    """Same pinned frozen 27B transport, new complete grammar including SUPPLY_BAG."""
    def choose(self, sample_dir, feedback, protocol):
        import base64
        import time
        sample = Path(sample_dir)
        metadata = json.loads((sample/'metadata.json').read_text(encoding='utf-8'))
        expected = digest(json.dumps(protocol, ensure_ascii=False, sort_keys=True).encode('utf-8'))
        if metadata.get('protocol_sha256') != expected or metadata.get('model_image_order') != ['bird', 'human', 'robot']:
            raise ValueError('Pinned public protocol/image order mismatch')
        if metadata.get('viewer_progress_in_model_inputs') is not False or metadata.get('future_human_plan_included') is not False:
            raise ValueError('Private future/GT/viewer payload prohibited')
        rows = metadata['model_images']
        if len(rows) != 3:
            raise ValueError('Exactly three saved images required')
        content = []
        for name, row in zip(('bird', 'human', 'robot'), rows):
            if row['view'] != name or row['path'] != ('model_bird.png' if name == 'bird' else name+'.png'):
                raise ValueError('Unexpected saved image identity/path')
            raw = (sample/row['path']).read_bytes()
            if not raw.startswith(b'\x89PNG\r\n\x1a\n') or digest(raw) != row['sha256']:
                raise ValueError('Saved current image/hash mismatch')
            content.append(dict(type='image_url', image_url=dict(url='data:image/png;base64,'+base64.b64encode(raw).decode('ascii'))))
        raw_prompt = (sample/'prompt.txt').read_bytes()
        if digest(raw_prompt) != metadata['prompt']['sha256']:
            raise ValueError('Saved static prompt changed')
        if raw_prompt != public_prompt(protocol).encode('utf-8'):
            raise ValueError('Saved prompt must equal the frozen static public protocol exactly')
        text = raw_prompt.decode('utf-8') + feedback_prompt(feedback)
        content.append(dict(type='text', text=text))
        payload = dict(model=self.served_model, messages=[dict(role='user', content=content)],
            temperature=0, top_p=1, repetition_penalty=1, max_tokens=192,
            return_token_ids=True, chat_template_kwargs=dict(enable_thinking=False))
        write_new(sample/'inference_request.json', payload)
        started = time.monotonic()
        try:
            response = self.request('/v1/chat/completions', payload)
            write_new(sample/'inference_response.json', response)
            if response.get('model') != self.served_model or len(response.get('choices', [])) != 1:
                raise ValueError('Unexpected served model/completion count')
            choice = response['choices'][0]
            message = choice['message']
            if message.get('reasoning') or message.get('reasoning_content'):
                raise ValueError('Expected the declared non-thinking mode')
            ids = response.get('prompt_token_ids')
            if not isinstance(ids, list) or sum(t == IMAGE_TOKEN and (i == 0 or ids[i-1] != IMAGE_TOKEN) for i, t in enumerate(ids)) != 3:
                raise ValueError('Actual processor input must contain three image groups')
            raw_text = message.get('content')
            try:
                action, error = parse_action(raw_text, protocol), None
            except ValueError as failure:
                action, error = None, str(failure)
            record = dict(model=MODEL_ID, revision=MODEL_REVISION, raw_text=raw_text,
                action=action, parse_error=error, wall_seconds=time.monotonic()-started,
                model_request_sent=True, output_repaired=False, hardmask=False,
                training=False, optimizer_steps=0, prompt_token_count=len(ids),
                request_sha256=digest(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')))
            write_new(sample/'decision.json', record)
            return record
        except BaseException as failure:
            write_new(sample/'inference_error.json', dict(error=repr(failure), retry=False, wall_seconds=time.monotonic()-started))
            raise
