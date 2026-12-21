"""Public HTTP packet transport; model decisions are fresh configured subagents."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
BASE = 'http://127.0.0.1:18778/'
CASES = ('exercise', 'dinner', 'family', 'workspace')

def resource(path, case):
    url = urljoin(BASE + case + '/', path)
    parsed = urlparse(url)
    if parsed.scheme != 'http' or parsed.netloc != '127.0.0.1:18778':
        raise ValueError('Public resources must be served by the authorized local endpoint')
    return url

def get(url):
    with urlopen(url, timeout=15) as response:
        return response.read()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def poll(case):
    raw = get(BASE + case + '/pending.json')
    packet = json.loads(raw)
    result = {'case': case, 'status': packet['status']}
    if packet['status'] == 'WAITING_FOR_ACTION':
        index = int(packet['request_index'])
        step = ROOT / 'actor_observations' / case / f'step_{index:04d}'
        step.mkdir(parents=True, exist_ok=True)
        packet_path = step / 'public_packet.json'
        if packet_path.exists() and packet_path.read_bytes() != raw:
            raise ValueError('Public packet changed for an existing request index')
        packet_path.write_bytes(raw)
        prompt = get(resource(packet['prompt_path'], case))
        (step / 'prompt.txt').write_bytes(prompt)
        saved = []
        if len(packet['images']) != 3:
            raise ValueError('Expected exactly three public images')
        for number, item in enumerate(packet['images']):
            data = get(resource(item['path'], case))
            if digest(data).lower() != item['sha256'].lower():
                raise ValueError('Public image SHA256 mismatch')
            extension = Path(urlparse(item['path']).path).suffix.lower()
            if extension not in ('.png', '.jpg', '.jpeg', '.webp'):
                extension = '.png'
            target = step / f'view_{number}{extension}'
            target.write_bytes(data)
            saved.append({'view': item['view'], 'path': str(target), 'sha256': digest(data)})
        result.update(request_index=index, request_sha256=packet['request_sha256'],
                      packet_sha256=digest(raw), prompt_path=str(step / 'prompt.txt'), images=saved)
        (step / 'saved_public_manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    elif packet['status'] == 'EPISODE_CLOSED':
        target = ROOT / 'actor_observations' / case
        target.mkdir(parents=True, exist_ok=True)
        (target / 'closure_packet.json').write_bytes(raw)
    print(json.dumps(result))

def reply(case, index, decision_path):
    step = ROOT / 'actor_observations' / case / f'step_{index:04d}'
    manifest = json.loads((step / 'saved_public_manifest.json').read_text(encoding='utf-8'))
    decision_file = Path(decision_path).resolve()
    if not decision_file.is_relative_to(ROOT):
        raise ValueError('Decision file must be inside actor directory')
    decision = json.loads(decision_file.read_text(encoding='utf-8'))
    if decision['configured_model'] != 'gpt-6-astra' or decision['fork_turns'] != 'none':
        raise ValueError('Incorrect chooser configuration')
    ledger_path = ROOT / 'action_ledger.jsonl'
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding='utf-8').splitlines():
            previous = json.loads(line)
            if previous['case'] == case and previous['request_index'] == index:
                raise ValueError('Already recorded this request; automatic resubmission prohibited')
    entry = dict(decision, case=case, request_index=index,
                 request_sha256=manifest['request_sha256'], public_packet_sha256=manifest['packet_sha256'],
                 recorded_at=datetime.now(timezone.utc).isoformat())
    with ledger_path.open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + '\n')
        stream.flush()
    body = {key: entry[key] for key in ('request_index', 'request_sha256', 'raw_text')}
    request = Request(BASE + case + '/reply', data=json.dumps(body).encode(),
                      headers={'Content-Type': 'application/json'}, method='POST')
    with urlopen(request, timeout=20) as response:
        output = response.read()
    (step / 'reply_receipt.json').write_bytes(output)
    print(output.decode('utf-8'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('poll', 'reply'))
    parser.add_argument('case', choices=CASES)
    parser.add_argument('--index', type=int)
    parser.add_argument('--decision')
    args = parser.parse_args()
    if args.operation == 'poll':
        poll(args.case)
    else:
        reply(args.case, args.index, args.decision)
