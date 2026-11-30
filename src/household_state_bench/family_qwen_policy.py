"""Pinned local Qwen HTTP client for three-view family decisions.

No model, native environment, download or subprocess is started here. Requests
contain the exported public prompt, exactly three actual images and own past
execution feedback. Private human/evaluator records are never accepted.
"""
import base64
import hashlib
import json
from pathlib import Path
import time
import urllib.request
from urllib.error import HTTPError

MODEL_ID = 'Qwen/Qwen3.8-27B'
MODEL_REVISION = '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
SERVED_MODEL = 'qwen3.8-27b'
IMAGE_TOKEN = 248056  # Same pinned tokenizer as preserved household Qwen client.


def digest(value):
    return hashlib.sha256(value).hexdigest()


def write_new(path, data):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def action_catalog(protocol):
    bags = [row['id'] for row in protocol['bag_assignments']]
    items = [key for key in protocol['object_ids'] if key not in bags]
    return (['SUPPLY_ITEM ' + key for key in items]
            + ['RETURN_ITEM ' + key for key in items]
            + ['DELIVER_READY_BAG ' + key for key in bags] + ['WAIT'])


def parse_action(raw, protocol):
    """Trim outer whitespace only; never repair, select a line, or guess IDs."""
    if not isinstance(raw, str) or raw.strip() not in action_catalog(protocol):
        raise ValueError('Response is not exactly one declared action line')
    text = raw.strip()
    fields = text.split(' ')
    return {'text': text, 'verb': fields[0], 'object_id': fields[1] if len(fields) == 2 else None}


def feedback_prompt(rows):
    allowed = {'action', 'outcome', 'success', 'tick_start', 'tick_end', 'detail'}
    selected = []
    for row in rows[-8:]:
        if not isinstance(row, dict) or set(row) != allowed:
            raise ValueError('Only own past action/ACK feedback is accepted')
        if (type(row['success']) is not bool or type(row['tick_start']) is not int
                or type(row['tick_end']) is not int or not 0 <= row['tick_start'] <= row['tick_end']):
            raise ValueError('Invalid completed feedback interval')
        if row['outcome'] not in {'SUCCESS', 'REJECTED_PRECONDITION', 'INVALID_OUTPUT', 'WAIT_COMPLETED'}:
            raise ValueError('Unknown own execution outcome')
        if any(not isinstance(row[k], str) or len(row[k]) > 1000 for k in ('action', 'detail')):
            raise ValueError('Feedback action/detail must be bounded text')
        selected.append(dict(row))
    return '\n\nYOUR ACTUAL PAST ACTIONS AND ACKNOWLEDGEMENTS\n' + json.dumps(selected, ensure_ascii=False)


def build_request(sample_dir, feedback, protocol, served_model=SERVED_MODEL, max_tokens=192):
    sample = Path(sample_dir)
    metadata = json.loads((sample/'metadata.json').read_text(encoding='utf-8'))
    if metadata.get('protocol_sha256_kind')=='packaged_file_bytes':
        from .family_visualization import _inference_protocol_path
        protocol_bytes=_inference_protocol_path(metadata.get('protocol_version','v1')).read_bytes()
        if json.loads(protocol_bytes)!=protocol:raise ValueError('Public protocol changed after loading')
        protocol_sha=digest(protocol_bytes)
    else:
        protocol_sha=digest(json.dumps(protocol,ensure_ascii=False,sort_keys=True).encode('utf-8'))
    if metadata.get('protocol_sha256')!=protocol_sha:raise ValueError('Public protocol/sample mismatch')
    if metadata['model_image_order'] != ['bird', 'human', 'robot'] or len(metadata['model_images']) != 3:
        raise ValueError('Exactly three matched images in bird,human,robot order required')
    if metadata.get('viewer_progress_in_model_inputs') is not False or metadata.get('future_human_plan_included') is not False:
        raise ValueError('Private/viewer data cannot be model input')
    prompt = (sample/'prompt.txt').read_bytes()
    if digest(prompt) != metadata['prompt']['sha256']:
        raise ValueError('Saved public prompt changed')
    content, image_rows = [], []
    for expected, row in zip(('bird', 'human', 'robot'), metadata['model_images']):
        if row['view'] != expected or row['path'] not in {'bird.png', 'model_bird.png', 'human.png', 'robot.png'}:
            raise ValueError('Unexpected image identity/path')
        if expected != 'bird' and row['path'] != expected+'.png':
            raise ValueError('Human/robot images must remain raw')
        raw = (sample/row['path']).read_bytes()
        if not raw.startswith(b'\x89PNG\r\n\x1a\n') or digest(raw) != row['sha256']:
            raise ValueError('Actual PNG input/hash mismatch')
        content.append({'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(raw).decode('ascii')}})
        image_rows.append({'view':expected,'path':row['path'],'sha256':digest(raw)})
    text = prompt.decode('utf-8') + feedback_prompt(feedback)
    text += '\n\nChoose exactly one action line from the same complete static list:\n'+'\n'.join(action_catalog(protocol))
    content.append({'type':'text','text':text})
    payload = {'model':served_model,'messages':[{'role':'user','content':content}],
               'temperature':0,'top_p':1,'repetition_penalty':1,'max_tokens':int(max_tokens),
               'return_token_ids':True,'chat_template_kwargs':{'enable_thinking':False}}
    return payload, {'model_images':image_rows,'public_text_sha256':digest(text.encode('utf-8')),
                     'static_action_count':len(action_catalog(protocol))}


class LocalFamilyQwen:
    """Read-only local endpoint verification followed by explicitly called inference."""
    def __init__(self, port, *, model_root=None, served_model=SERVED_MODEL, timeout=180., transport=None):
        self.base='http://127.0.0.1:'+str(int(port))
        self.model_root, self.served_model = model_root, served_model
        self.timeout, self.transport = float(timeout), transport
        models=self.request('/v1/models')['data']
        matches=[row for row in models if row['id']==served_model]
        if len(matches)!=1:raise ValueError('Pinned served model not found at local endpoint')
        root=Path(model_root or matches[0]['root']).resolve()
        provenance=root/'download_provenance.json'
        source=json.loads(provenance.read_text(encoding='utf-8'))
        if (source.get('repo_id'),source.get('revision'))!=(MODEL_ID,MODEL_REVISION):
            raise ValueError('Model provenance does not match the pinned Qwen27B')
        self.provenance={'path':str(provenance),'sha256':digest(provenance.read_bytes()),
                         'repo_id':MODEL_ID,'revision':MODEL_REVISION,'model_root':str(root),
                         'config_sha256':digest((root/'config.json').read_bytes())}

    def request(self, route, payload=None):
        if self.transport is not None:return self.transport(route,payload)
        raw=None if payload is None else json.dumps(payload,ensure_ascii=False,allow_nan=False).encode('utf-8')
        request=urllib.request.Request(self.base+route,data=raw,headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=self.timeout) as response:return json.load(response)

    def choose(self, sample_dir, feedback, protocol):
        sample=Path(sample_dir)
        payload,inputs=build_request(sample,feedback,protocol,self.served_model)
        raw=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode('utf-8')
        write_new(sample/'inference_request.json',payload)
        started=time.monotonic()
        try:
            response=self.request('/v1/chat/completions',payload)
            write_new(sample/'inference_response.json',response)
            if response.get('model')!=self.served_model or len(response.get('choices',[]))!=1:
                raise ValueError('Unexpected model or completion count')
            choice=response['choices'][0];message=choice['message']
            if message.get('reasoning') or message.get('reasoning_content'):
                raise ValueError('Expected the declared non-thinking decoding mode')
            tokens=response.get('prompt_token_ids')
            if not isinstance(tokens,list):raise ValueError('Server must return auditable prompt token IDs')
            groups=sum(t==IMAGE_TOKEN and (i==0 or tokens[i-1]!=IMAGE_TOKEN)for i,t in enumerate(tokens))
            if groups!=3:raise ValueError('Processor tokenization did not contain exactly three image groups')
            text=message.get('content') or ''
            if not isinstance(text,str):raise ValueError('Expected a text completion from the local server')
            try:action=parse_action(text,protocol);parse_error=None
            except ValueError as error:action=None;parse_error=str(error)
            record={'status':'RESPONSE_RECEIVED','model_request_sent':True,'model':MODEL_ID,
                    'served_model':self.served_model,'revision':MODEL_REVISION,'server':self.base,
                    'model_source':self.provenance,'wall_seconds':time.monotonic()-started,
                    'raw_text':text,'action':action,'parse_error':parse_error,'output_repaired':False,
                    'request_sha256':digest(raw),'input_metadata':inputs,'image_groups':groups,
                    'prompt_token_count':len(tokens),'finish_reason':choice.get('finish_reason')}
            write_new(sample/'decision.json',record)
            return record
        except BaseException as error:
            write_new(sample/'inference_error.json',{'status':'INFERENCE_ERROR','model_request_sent':True,
                'error':repr(error),'wall_seconds':time.monotonic()-started,'request_sha256':digest(raw),
                'http_error_body':error.read(1024**2).decode('utf-8',errors='replace')if isinstance(error,HTTPError)else None})
            raise
