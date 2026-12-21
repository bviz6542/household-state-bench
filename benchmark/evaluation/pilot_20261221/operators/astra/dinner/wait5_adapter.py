"""User-authorized WAIT5 executor. Never invents additional model choices.

The frozen native runtime still executes one-second guarded substeps. A single
real model WAIT initiates five such substeps; the next four are executor-owned.
The next policy input contains current original PNGs and the last eight policy
ACKs, with completed five-substep waits aggregated from actual public ACKs.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import public_actor

ROOT = Path(__file__).resolve().parent
FIRST = 249
ACK_HEADER = 'YOUR ACTUAL PAST ACTIONS AND ACKNOWLEDGEMENTS\n'
CATALOG_HEADER = '\n\nCOMPLETE STATIC ACTION CATALOG'
OLD = 'WAIT: advance one native second with the person/environment active, then observe again. A successful WAIT ACK confirms elapsed time, not household progress.'
NEW = 'WAIT: advance five native seconds with the person/environment active, then observe again (or stop earlier if the joint task terminates). The executor implements this as five one-second native substeps without additional model decisions. The unchanged underlying 1024-exchange guard also counts internal WAIT substeps; those are not additional model decisions. A successful WAIT ACK confirms elapsed time, not household progress. Earlier one-second WAIT records remain identified as such in your actual history.'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def ledger():
    return [json.loads(line) for line in (ROOT / 'action_ledger.jsonl').read_text(encoding='utf-8').splitlines()]


def prepare_boundary():
    step = ROOT / 'actor_observations' / 'dinner' / f'step_{FIRST:04d}'
    marker = step / 'cli_attempt_started.json'
    if marker.exists():
        data = read(marker)
        assert data['kind'] == 'PLANNED_HANDOFF_BOUNDARY_GUARD' and data['no_model_call'] is True
        assert not (step / 'decision.json').exists()
        marker.rename(step / 'planned_handoff_guard.json')


def record_ack(packet):
    text = Path(packet['prompt_path']).read_text(encoding='utf-8')
    raw = text.split(ACK_HEADER, 1)[1].split(CATALOG_HEADER, 1)[0].strip()
    acks = json.loads(raw)
    assert isinstance(acks, list) and len(acks) <= 8
    path = ROOT / 'wait5_public_ACK_cache.json'
    cache = read(path) if path.exists() else {}
    start = packet['request_index'] - len(acks)
    entries = {r['request_index']: r for r in ledger() if r['case'] == 'dinner'}
    for n, ack in enumerate(acks, start):
        assert n in entries and ack['action'] == entries[n]['raw_text'].strip()
        if str(n) in cache:
            assert cache[str(n)] == ack
        cache[str(n)] = ack
    save(path, cache)


def is_model(entry):
    return entry.get('origin') != 'executor_wait_continuation'


def last_model():
    return [r for r in ledger() if r['case'] == 'dinner' and is_model(r)][-1]


def is_continuation(index):
    previous = last_model()
    return (previous['request_index'] >= FIRST and previous['raw_text'].strip() == 'WAIT'
            and 0 < index - previous['request_index'] < 5)


def submit_continuation(packet):
    index = packet['request_index']
    previous = last_model()
    assert is_continuation(index)
    assert not any(r['case'] == 'dinner' and r['request_index'] == index for r in ledger())
    entry = dict(origin='executor_wait_continuation', model_generated=False,
                 configured_model=None, chooser_agent_id=None, fork_turns=None,
                 case='dinner', request_index=index, raw_text='WAIT',
                 initiating_model_request_index=previous['request_index'],
                 substep=index - previous['request_index'] + 1, requested_macro_seconds=5,
                 request_sha256=packet['request_sha256'], public_packet_sha256=packet['packet_sha256'],
                 recorded_at=datetime.now(timezone.utc).isoformat())
    step = ROOT / 'actor_observations' / 'dinner' / f'step_{index:04d}'
    assert not (step / 'decision.json').exists()
    save(step / 'executor_decision.json', entry)
    with (ROOT / 'action_ledger.jsonl').open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + '\n')
        stream.flush()
    body = {key: entry[key] for key in ('request_index', 'request_sha256', 'raw_text')}
    request = Request(public_actor.BASE + 'dinner/reply', data=json.dumps(body).encode(),
                      headers={'Content-Type': 'application/json'}, method='POST')
    with urlopen(request, timeout=20) as response:
        receipt = response.read()
    (step / 'reply_receipt.json').write_bytes(receipt)
    print(json.dumps(dict(status='EXECUTOR_WAIT_SUBSTEP_RECORDED', request_index=index,
                          initiating_model_request_index=previous['request_index'],
                          substep=entry['substep'], model_generated=False)), flush=True)


def policy_prompt(packet):
    original = Path(packet['prompt_path']).read_text(encoding='utf-8')
    assert original.count(OLD) == 1
    cache = read(ROOT / 'wait5_public_ACK_cache.json')
    rows = [r for r in ledger() if r['case'] == 'dinner' and is_model(r)]
    history, sources = [], []
    for row in rows[-8:]:
        index = row['request_index']
        if index >= FIRST and row['raw_text'].strip() == 'WAIT':
            ids = list(range(index, index + 5))
            acks = [cache[str(n)] for n in ids]
            assert all(a['action'] == 'WAIT' and a['success'] and a['outcome'] == 'WAIT_COMPLETED' for a in acks)
            assert all(a['tick_end'] == b['tick_start'] for a, b in zip(acks, acks[1:]))
            ack = dict(acks[0], tick_end=acks[-1]['tick_end'],
                       detail='Five native-second WAIT completed as five actual one-second executor substeps',
                       native_substeps=5)
        else:
            ids = [index]
            ack = cache[str(index)]
        history.append(ack)
        sources.append(dict(model_request_index=index, native_request_indices=ids))
    prefix, tail = original.split(ACK_HEADER, 1)
    _, catalog = tail.split(CATALOG_HEADER, 1)
    adapted = prefix.replace(OLD, NEW) + ACK_HEADER + json.dumps(history, ensure_ascii=False) + CATALOG_HEADER + catalog
    step = Path(packet['prompt_path']).parent
    path = step / 'policy_prompt_wait5.txt'
    path.write_text(adapted, encoding='utf-8')
    save(step / 'policy_prompt_wait5_provenance.json', dict(
        original_prompt_sha256=hashlib.sha256(Path(packet['prompt_path']).read_bytes()).hexdigest(),
        actual_policy_prompt_sha256=hashlib.sha256(adapted.encode()).hexdigest(),
        only_static_WAIT_semantics_and_actual_own_ACK_granularity_changed=True,
        history_sources=sources, private_information_added=False, images_unchanged=True,
        model_generated_output_repaired=False))
    return adapted.encode('utf-8')
