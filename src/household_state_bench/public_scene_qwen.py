"""Thin frozen-Qwen client for the three existing task runtimes.

Only a static public mission, three saved current PNGs, and actual own ACKs
enter the request. No task scheduler, candidate actions or evaluator is read.
"""
import base64
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from .family_qwen_policy import SERVED_MODEL


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def public_request(sample_dir, feedback, protocol, max_tokens=192):
    sample = Path(sample_dir).resolve()
    metadata = json.loads((sample/'metadata.json').read_text(encoding='utf-8'))
    rows = metadata['model_images']
    if len(rows) != 3 or not 1 <= max_tokens <= 256:
        raise ValueError('Exactly three current images and a bounded suffix are required')
    mission = protocol['neutral_prompt']
    grammar = protocol['complete_static_grammar']
    if not isinstance(mission, str) or not mission or not grammar or len(set(grammar)) != len(grammar):
        raise ValueError('A static public mission and complete grammar are required')
    content, images = [], []
    for name, row in zip(('bird', 'human', 'robot'), rows):
        path = (sample/row['path']).resolve()
        if not path.is_relative_to(sample) or digest(path) != row['sha256']:
            raise ValueError('Current image path/hash differs')
        raw = path.read_bytes()
        if not raw.startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError('Only the supplied native PNGs are accepted')
        if row.get('view', name) != name:
            raise ValueError('Image order must be bird, human, robot')
        content.append({'type': 'image_url', 'image_url': {
            'url': 'data:image/png;base64,'+base64.b64encode(raw).decode('ascii')}})
        images.append({'view': name, 'path': str(path), 'sha256': row['sha256']})
    own = []
    for row in list(feedback)[-8:]:
        if not isinstance(row, dict) or not isinstance(row.get('action'), str):
            raise ValueError('Own ACK rows require the actual action string')
        # Unknown evaluator/human-policy fields are never serialized.
        own.append({key: row[key] for key in
                    ('action', 'outcome', 'success', 'start_tick', 'end_tick', 'detail') if key in row})
    text = (mission+'\nImages ordered bird, human, robot.\n'
            'Complete static action grammar:\n'+'\n'.join(grammar)+
            '\nOwn previous actions and execution feedback (last eight):\n'+
            json.dumps(own, ensure_ascii=False, allow_nan=False))
    content.append({'type': 'text', 'text': text})
    payload = dict(model=SERVED_MODEL, messages=[{'role': 'user', 'content': content}],
                   temperature=0, top_p=1, repetition_penalty=1, max_tokens=max_tokens,
                   return_token_ids=True, chat_template_kwargs={'enable_thinking': False})
    return payload, dict(images=images, metadata_sha256=digest(sample/'metadata.json'),
                         own_feedback_count=len(own), private_future_or_GT_supplied=False)


class PublicSceneQwenClient:
    def __init__(self, endpoint, output_root, max_tokens=192, timeout_seconds=1200):
        parsed = urlparse(endpoint)
        if parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', 'localhost'):
            raise ValueError('Only the owned loopback model server is supported')
        base = endpoint.rstrip('/')
        self.url = (base if base.endswith('/v1/chat/completions') else
                    base+'/chat/completions' if base.endswith('/v1') else base+'/v1/chat/completions')
        self.out = Path(output_root)
        self.out.mkdir(parents=True, exist_ok=True)
        self.max_tokens, self.timeout = max_tokens, timeout_seconds
        self.count = 0

    def choose(self, sample_dir, feedback, protocol):
        self.count += 1
        folder = self.out/('model_call_%04d' % self.count)
        folder.mkdir(exist_ok=False)
        payload, receipt = public_request(sample_dir, feedback, protocol, self.max_tokens)
        save(folder/'request.json', payload)
        save(folder/'input_receipt.json', receipt)
        raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
        started = time.monotonic()
        try:
            with urlopen(Request(self.url, data=raw, headers={'Content-Type': 'application/json'}),
                         timeout=self.timeout) as response:
                body = response.read()
            (folder/'response_bytes.json').write_bytes(body)
            response = json.loads(body)
            text = response['choices'][0]['message']['content']
            if not isinstance(text, str):
                raise ValueError('Missing literal model text')
            valid = text.strip() in protocol['complete_static_grammar']
            result = dict(raw_text=text, action=text.strip() if valid else None,
                          valid=valid, parse_error=None if valid else 'NOT_ONE_STATIC_COMMAND',
                          raw_response_path=str(folder/'response_bytes.json'),
                          prompt_token_ids=response.get('prompt_token_ids'),
                          suffix_token_ids=response['choices'][0].get('token_ids'),
                          request_index=self.count, wall_seconds=time.monotonic()-started,
                          output_repaired=False, hardmask=False)
            save(folder/'decision.json', result)
            return result
        except BaseException as error:
            if isinstance(error, HTTPError):
                (folder/'response_error_bytes.json').write_bytes(error.read())
            save(folder/'error.json', dict(error=repr(error), request_index=self.count,
                 wall_seconds=time.monotonic()-started, retry=False, output_repaired=False))
            raise
