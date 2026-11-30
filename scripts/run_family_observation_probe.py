"""Six frozen selected-frame observation queries; no native action dispatch.

Explicit Pro6000 launcher only. Imports are stdlib/CPU-only; the sole owned
server uses the already verified environment/checkpoint. No retries, repairs,
annotations in requests, training, download, installation or process adoption.
"""
import argparse
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import time
import urllib.request
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
PLAN = 'configs/family_observation_probe_v1.plan.json'
PROTOCOL = 'benchmark/scenarios/family_travel_packing_v2/inference_protocol_v4.json'
VIEWS = ['bird', 'human', 'robot']
STATIC = ['public_mission', 'bag_assignments', 'object_ids', 'public_region_semantics', 'public_mechanics']
QUESTIONS = ['bag_on_pack_station', 'bags_on_ready_station', 'loose_items_on_pack_station', 'human_held_object']
ACK_HEADER = '\n\nYOUR ACTUAL PAST ACTIONS AND ACKNOWLEDGEMENTS\n'
ACK_KEYS = {'action', 'outcome', 'success', 'tick_start', 'tick_end', 'detail'}


def require(ok, message):
    if not ok: raise ValueError(message)


def exact_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''): value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write('\n')


def pinned_file(path, expected):
    path = Path(path).resolve()
    require(isinstance(expected, str) and len(expected) == 64
            and all(c in '0123456789abcdef' for c in expected), 'An actual frozen SHA256 is required')
    require(path.is_file() and sha(path) == expected, 'Frozen file changed: ' + str(path))
    return path


def packet_input(case, folder, plan, protocol):
    """Accept only the resolver's public schema; reconstruct its text boundary."""
    folder = Path(folder)
    packet_path, text_path = folder/'prompt.json', folder/'prompt.txt'
    pinned_file(packet_path, case['prompt_json_sha256']); pinned_file(text_path, case['prompt_text_sha256'])
    packet = read(packet_path)
    require(set(packet) == {'instruction', 'image_order', 'public_context', 'own_prior_robot_feedback', 'questions'},
            'Unexpected/private prompt packet key')
    require(packet['instruction'] == plan['fixed_instruction'] and packet['questions'] == plan['questions']
            and packet['image_order'] == VIEWS, 'Fixed questions/instruction/image order changed')
    require(packet['public_context'] == {key: protocol[key] for key in STATIC}, 'Five-field public context changed')
    history = packet['own_prior_robot_feedback']
    require(isinstance(history, list) and len(history) <= 8, 'Only original last-eight ACKs allowed')
    for row in history:
        require(isinstance(row, dict) and set(row) == ACK_KEYS, 'Unexpected ACK fields')
        require(type(row['success']) is bool and type(row['tick_start']) is int and type(row['tick_end']) is int
                and 0 <= row['tick_start'] <= row['tick_end'] <= case['tick'], 'Future/invalid ACK interval')
        require(row['outcome'] in ('SUCCESS', 'REJECTED_PRECONDITION', 'INVALID_OUTPUT', 'WAIT_COMPLETED')
                and all(isinstance(row[k], str) and len(row[k]) <= 1000 for k in ('action', 'detail')), 'Invalid ACK')
    text = text_path.read_text(encoding='utf-8')
    prefix = packet['instruction'] + '\n\nPUBLIC CONTEXT\n' + json.dumps(packet['public_context'], ensure_ascii=False, sort_keys=True) + ACK_HEADER
    require(text.startswith(prefix), 'Public prompt prefix changed')
    decoded, end = json.JSONDecoder().raw_decode(text[len(prefix):])
    require(decoded == history, 'Prompt ACK block differs from frozen packet')
    require(text[len(prefix)+end:] == '\n\nFOUR CURRENT-STATE QUESTIONS\n' + json.dumps(plan['questions'], ensure_ascii=False, sort_keys=True) + '\n',
            'Extra instructions/action advice after the four questions')
    require(len(case['images']) == 3, 'Exactly three source images required')
    content, images, paths = [], [], [packet_path, text_path]
    for order, (view, row) in enumerate(zip(VIEWS, case['images']), 1):
        require(row['order'] == order and row['view'] == view and row['file'] == 'image%d.png' % order,
                'Anonymous image order/path changed')
        path = pinned_file(folder/row['file'], row['sha256']); raw = path.read_bytes()
        require(raw.startswith(b'\x89PNG\r\n\x1a\n') and len(raw) >= 24 and raw[12:16] == b'IHDR', 'Expected original PNG')
        size = list(struct.unpack('>II', raw[16:24]))
        require(size == [row['width'], row['height']], 'PNG dimensions changed')
        content.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(raw).decode('ascii')}})
        images.append(dict(view=view, sha256=row['sha256'], size=size)); paths.append(path)
    content.append({'type': 'text', 'text': text})
    payload = dict(model='qwen3.8-27b', messages=[dict(role='user', content=content)], temperature=0, top_p=1,
                   repetition_penalty=1, max_tokens=512, return_token_ids=True, chat_template_kwargs={'enable_thinking': False})
    return payload, images, paths


def annotation_gate(path, expected_sha, eligible, resolved_sha):
    path = pinned_file(path, expected_sha); annotation = read(path)
    require(annotation.get('status') == 'FROZEN_BEFORE_QUERY' and annotation.get('model_requests') == 0,
            'Annotations must be completed and frozen before any query')
    require(annotation.get('resolved_manifest_sha256') == resolved_sha, 'Annotation/source manifest binding changed')
    rows = annotation.get('cases', [])
    require(isinstance(rows, list) and {row['anonymous_case'] for row in rows} == set(eligible)
            and len(rows) == len(eligible), 'Annotation cases must match eligible cases exactly')
    for row in rows:
        require(row.get('annotation_status') in ('COMPLETE', 'FROZEN'), 'Incomplete visual annotation')
        require(row.get('image_sha256') == eligible[row['anonymous_case']], 'Annotation is not bound to the exact three model PNGs')
        questions = row.get('questions', {})
        require(isinstance(questions, dict) and set(questions) == set(QUESTIONS)
                and all(isinstance(q, dict) and type(q.get('scorable')) is bool for q in questions.values()),
                'Four explicitly scorable/unscorable annotations required')
    return path


def resolve_inputs(config, root=ROOT):
    root = Path(root).resolve(); plan_path = root/PLAN; plan = read(plan_path); protocol_path = root/PROTOCOL
    protocol = read(protocol_path)
    manifest_path = pinned_file(config['resolved_manifest'], config['resolved_manifest_sha256']); manifest = read(manifest_path)
    require(manifest.get('schema') == 'family_observation_resolved_sources_v1'
            and manifest.get('status') == 'SOURCES_RESOLVED_PENDING_ANNOTATION'
            and manifest.get('model_requests') == 0, 'Resolved sources must be complete and unqueried')
    require(manifest['plan_sha256'] == sha(plan_path) and manifest['static_protocol_sha256'] == sha(protocol_path),
            'Resolved plan/static protocol changed')
    require(plan['selection']['decision_index'] == 63 and plan['selection']['expected_slots'] == 6
            and [q['key'] for q in plan['questions']] == QUESTIONS, 'Only the six declared decision63 cases/four questions')
    rows = manifest['cases']
    require(len(rows) == 6 and [r['anonymous_case'] for r in rows] == ['case%02d' % i for i in range(1, 7)]
            and all(r['status'] in ('ELIGIBLE', 'SKIP') for r in rows), 'Fixed six source slots changed')
    eligible = [r['anonymous_case'] for r in rows if r['status'] == 'ELIGIBLE']
    require(manifest.get('eligible_cases') == len(eligible) and manifest.get('skipped_cases') == 6-len(eligible), 'Source eligibility counts differ')
    annotation_path = annotation_gate(config['annotation_manifest'], config['annotation_manifest_sha256'],
        {r['anonymous_case']: [i['sha256'] for i in r['images']] for r in rows if r['status'] == 'ELIGIBLE'},
        config['resolved_manifest_sha256'])
    frozen = {str(p): sha(p) for p in (manifest_path, annotation_path, plan_path, protocol_path)}
    prepared = []
    for row in rows:
        if row['status'] == 'SKIP': continue
        payload, images, paths = packet_input(row, manifest_path.parent/row['anonymous_case'], plan, protocol)
        for path in paths: frozen[str(path)] = sha(path)
        provenance = manifest_path.parent/'operator'/row['anonymous_case']/'source_provenance.json'
        require(provenance.is_file(), 'Missing resolver operator provenance')
        frozen[str(provenance)] = sha(provenance)
        prepared.append(dict(anonymous_case=row['anonymous_case'], payload=payload, images=images))
    return dict(prepared=prepared, skipped=[dict(anonymous_case=r['anonymous_case'], status='SKIP', reason=r.get('reason'))
                                          for r in rows if r['status'] == 'SKIP'], frozen=frozen,
                manifest_path=manifest_path, annotation_path=annotation_path, protocol=protocol)


def parse_answer(raw, protocol):
    """Strict format/domain validation only, never visibility/GT scoring."""
    def pairs(rows):
        result = {}
        for key, value in rows:
            require(key not in result, 'Duplicate JSON key'); result[key] = value
        return result
    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Non-finite JSON')))
    require(isinstance(value, dict) and set(value) == set(QUESTIONS), 'Exactly the four answer keys required')
    bags = {r['id'] for r in protocol['bag_assignments']}; objects = set(protocol['object_ids']); items = objects-bags
    for key in QUESTIONS:
        row = value[key]; held = key == 'human_held_object'
        require(isinstance(row, dict) and set(row) == ({'id', 'status', 'evidence_views'} if held else {'ids', 'status', 'evidence_views'}), 'Unexpected answer fields')
        statuses = {'identified', 'visibly_empty', 'unknown', 'ambiguous'} if held else {'identified', 'none_visible', 'unknown', 'ambiguous'}
        require(row['status'] in statuses and isinstance(row['evidence_views'], list)
                and all(v in VIEWS for v in row['evidence_views']) and len(set(row['evidence_views'])) == len(row['evidence_views']), 'Invalid status/evidence views')
        if held: require(row['id'] is None or isinstance(row['id'], str) and row['id'] in objects, 'Invalid held-object ID')
        else:
            domain = items if key == 'loose_items_on_pack_station' else bags
            require(isinstance(row['ids'], list) and all(isinstance(i, str) and i in domain for i in row['ids'])
                    and len(set(row['ids'])) == len(row['ids']), 'Invalid answer ID domain')
    return value


def response_text(response, images):
    require(response.get('model') == 'qwen3.8-27b' and len(response.get('choices', [])) == 1, 'Unexpected model/completion count')
    message = response['choices'][0]['message']
    require(not message.get('reasoning') and not message.get('reasoning_content') and isinstance(message.get('content'), str), 'Unexpected thinking/non-text answer')
    tokens = response.get('prompt_token_ids')
    require(isinstance(tokens, list) and all(type(t) is int for t in tokens), 'Missing actual processor token IDs')
    groups = sum(t == 248056 and (i == 0 or tokens[i-1] != 248056) for i, t in enumerate(tokens))
    processor = response.get('processor_metadata', {})
    require(groups == 3 and len(processor.get('image_grid_thw', [])) == 3
            and processor.get('images') == [{'sha256': r['sha256'], 'size': r['size']} for r in images], 'Actual processor image identity/count mismatch')
    return message['content'], dict(image_groups=groups, prompt_token_count=len(tokens), finish_reason=response['choices'][0].get('finish_reason'))


def http_query(port, payload, timeout):
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
    request = urllib.request.Request('http://127.0.0.1:%d/v1/chat/completions' % port, data=raw, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response: return json.load(response)


def run_cases(inputs, out, query, before_query, rows=None):
    if rows is None: rows = list(inputs['skipped'])
    for case in inputs['prepared']:
        before_query(); directory = out/case['anonymous_case']; directory.mkdir(exist_ok=False)
        with (directory/'inference_request.json').open('xb') as stream:
            stream.write(json.dumps(case['payload'], ensure_ascii=False, allow_nan=False).encode('utf-8'))
        row = dict(anonymous_case=case['anonymous_case'], model_requests=1, output_repaired=False, task_success_scored=False,
                   request_sha256=sha(directory/'inference_request.json'), images=case['images'])
        started = time.monotonic()
        try:
            response = query(case['payload']); write_new(directory/'inference_response.json', response)
            raw, metadata = response_text(response, case['images']); row.update(raw_text=raw, **metadata)
            try: row.update(format_status='VALID_JSON_SCHEMA', parsed_answer=parse_answer(raw, inputs['protocol']))
            except (ValueError, TypeError, KeyError) as error: row.update(format_status='FORMAT_ERROR', format_error=str(error))
            row['status'] = 'RESPONSE_RECEIVED'
        except Exception as error:
            row.update(status='INFERENCE_ERROR', error=repr(error))
            if isinstance(error, HTTPError): row['http_error_body'] = error.read(1024**2).decode('utf-8', errors='replace')
        row['wall_seconds'] = time.monotonic()-started
        write_new(directory/'answer_record.json', row); rows.append(row)
    return rows


def health_gate(health, server, config, helper):
    require(health.get('status') == 'MODEL_READY' and health.get('pid') == server.pid
            and health.get('model') == helper.MODEL and health.get('revision') == helper.REVISION
            and health.get('gpu_uuid') == helper.UUID and health.get('physical_gpu') == 0
            and health.get('training') is False and health.get('optimizer_steps') == 0 and health.get('trainable_parameters') == 0
            and health.get('torch_version') == '2.7.1+cu128' and health.get('transformers_version') == '5.5.4'
            and health.get('scope') == 'selected_frame_observation_probe_only' and health.get('max_generated_tokens_ceiling') == 512
            and health.get('max_image_pixels') == 1048576
            and health.get('config_sha256') == sha(Path(config['model_root'])/'config.json')
            and health.get('source_sha256') == sha(ROOT/'scripts/serve_family_observation_probe.py')
            and health.get('baseline_server_sha256') == sha(ROOT/'scripts/serve_family_qwen.py')
            and Path(health.get('model_root', '')).resolve() == Path(config['model_root']).resolve(), 'Probe server health/model/freeze/GPU/scope mismatch')


def run_locked(config, out, inputs, helper, python):
    import fcntl
    records = helper.BASE/'outputs/operator_records'; records.mkdir(parents=True, exist_ok=True)
    owner = records/'gpu0_current_owner.json'; lock = (records/'pro6000_gpu0.lock').open('a+')
    server = identity = None; error = None; rows = list(inputs['skipped']); health = {}; parent = helper.process(os.getpid())
    deadline = time.monotonic()+config['readiness_timeout_seconds']
    while True:
        try: fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            require(time.monotonic() < deadline, 'GPU0 lock wait timed out'); time.sleep(2); continue
        old = helper.read(owner); pids = [old.get(k) for k in ('pid', 'parent_pid', 'server_pid', 'native_pid')]
        pids += [(old.get(k) or {}).get('pid') if isinstance(old.get(k), dict) else old.get(k) for k in ('parent', 'server', 'native')]
        if any(p and p != os.getpid() and helper.process(p) is not None for p in pids):
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN); require(time.monotonic() < deadline, 'Prior GPU0 owner is still live'); time.sleep(2); continue
        break
    write_new(out/'gpu0_owner_before.json', old)
    def publish(status):
        value = dict(status=status, tag=config['tag'], pid=os.getpid(), parent=parent, server=identity,
                     server_pid=server.pid if server is not None else None, native=None, physical_gpu=0, gpu_uuid=helper.UUID,
                     gpu_lock_held=True, output=str(out), updated_at=time.time())
        helper.publish(owner, value); helper.publish(out/'controller_state.json', value)
    try:
        helper.reference_gate(config)
        require(parent is not None, 'Actual controller /proc identity missing')
        admission = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'], text=True)
        uuid, free = [x.strip() for x in admission.strip().split(',')]
        require(uuid == helper.UUID and int(free) >= 60000, 'Pinned GPU0 UUID/free-memory gate failed')
        compute = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
        # Inventory only: unrelated authorized jobs may coexist if the pinned
        # free-memory gate passes. Their processes are never adopted/signalled.
        write_new(out/'gpu0_admission.json', dict(gpu=admission, compute_processes=compute))
        frozen = dict(inputs['frozen'])
        for key in ('reference_audit', 'runtime_verification', 'download_verification'):
            frozen[str(Path(config[key]).resolve())] = sha(config[key])
        frozen[str(out/'controller_config.json')] = sha(out/'controller_config.json')
        for relative in ('scripts/run_family_observation_probe.py', 'scripts/resolve_family_observation_probe.py',
                         'scripts/serve_family_observation_probe.py', 'scripts/serve_family_qwen.py',
                         'scripts/run_family_qwen_pilot.py', 'src/household_state_bench/family_qwen_policy.py'):
            path = helper.BASE/relative; frozen[str(path)] = sha(path)
        snapshot = out/'source_snapshot'; snapshot.mkdir()
        for path in frozen:
            file = Path(path)
            if file.is_relative_to(helper.BASE) and file.suffix in ('.py', '.json') and ('scripts' in file.parts or file == helper.BASE/PLAN or file == helper.BASE/PROTOCOL):
                target = snapshot/file.relative_to(helper.BASE); target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(file.read_bytes())
        (out/'resolved_manifest.original.json').write_bytes(inputs['manifest_path'].read_bytes())
        (out/'annotation_manifest.frozen.original.json').write_bytes(inputs['annotation_path'].read_bytes())
        write_new(out/'launch_freeze.json', dict(source_and_input_sha256=frozen, parent=parent, physical_gpu=0, gpu_uuid=helper.UUID,
            annotation_manifest_sha256=config['annotation_manifest_sha256'], resolved_manifest_sha256=config['resolved_manifest_sha256'],
            reference_audit_sha256=config['reference_audit_sha256'], runtime_receipt_sha256=sha(config['runtime_verification']),
            download_receipt_sha256=sha(config['download_verification']), max_queries=6, output_tokens=512, native_actions=False, annotations_model_input=False))
        def check():
            require(all(sha(path) == expected for path, expected in frozen.items()), 'Frozen source/input/annotation changed; no next query')
            if server is not None: require(server.poll() is None and helper.process(server.pid) == identity, 'Owned server identity lost')
        check(); publish('OWNED_OBSERVATION_PROBE')
        with socket.socket() as port: require(port.connect_ex(('127.0.0.1', 8845)) != 0, 'Port8845 already in use; never adopt a server')
        env = os.environ.copy()
        for key in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'LD_LIBRARY_PATH'): env.pop(key, None)
        env.update(CUDA_VISIBLE_DEVICES='0', PYTHONNOUSERSITE='1', HRI_FAMILY_PILOT_TAG=config['tag'])
        command = [python, str(helper.BASE/'scripts/serve_family_observation_probe.py'), '--repo', str(helper.BASE),
                   '--model-root', config['model_root'], '--port', '8845', '--startup-record', str(out/'server_startup.json'), '--max-image-pixels', '1048576']
        with (out/'server.log').open('xb') as log:
            server = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        identity = helper.wait_child_identity(server, command); write_new(out/'server_process.json', identity); publish('MODEL_LOADING')
        deadline = time.monotonic()+config['server_startup_timeout_seconds']
        while True:
            check()
            try:
                with urllib.request.urlopen('http://127.0.0.1:8845/health', timeout=3) as response: health = json.load(response)
            except OSError: health = {}
            if health.get('status') == 'MODEL_READY': break
            require(time.monotonic() < deadline, 'Owned probe server startup timed out'); time.sleep(2)
        health_gate(health, server, config, helper); write_new(out/'server_health_ready.json', health)
        publish('RUNNING_SELECTED_FRAME_QUERIES')
        run_cases(inputs, out, lambda payload: http_query(8845, payload, config['query_timeout_seconds']), check, rows=rows)
    except BaseException as failure: error = repr(failure)
    finally:
        try:
            try: helper.stop_owned(server, identity)
            except BaseException as failure: error = (error or '')+'; cleanup='+repr(failure)
            closed = server is None or server.poll() is not None
            write_new(out/'owned_cleanup.json', dict(owned_server_closed=closed, server=identity, server_pid=server.pid if server else None))
            if closed: helper.publish(owner, dict(status='RELEASED', tag=config['tag'], pid=None, parent=None, server=None, native=None, last_parent=parent, output=str(out)))
            else: publish('CLEANUP_INCOMPLETE')
        finally: fcntl.flock(lock.fileno(), fcntl.LOCK_UN); lock.close()
        inference_errors = sum(r.get('status') == 'INFERENCE_ERROR' for r in rows)
        terminal_status = ('ERROR' if error is not None else
                           'COMPLETED_WITH_INFERENCE_ERRORS' if inference_errors else 'COMPLETED_SELECTED_FRAME_PROBE')
        write_new(out/'summary.json', dict(status=terminal_status, error=error,
            cases=rows, model_requests=sum(r.get('model_requests', 0) for r in rows),
            completed_model_responses=sum(r.get('status') == 'RESPONSE_RECEIVED' for r in rows),
            inference_errors=inference_errors, format_errors=sum(r.get('format_status') == 'FORMAT_ERROR' for r in rows),
            training=False, optimizer_steps=0,
            task_performance_scored=False, annotations_model_input=False,
            scope='Selected final-frame observation responses and format only; unknown is valid; skips are not wrong answers; no task/causal/RL/generalization result.'))
        helper.publish(out/'controller_state.json', dict(status=terminal_status, error=error, pid=os.getpid(),
            gpu_lock_held=False, owned_server_closed=closed))
    if error: raise RuntimeError(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args(); config = read(args.config)
    helper = exact_module('observation_probe_existing_controller', ROOT/'scripts/run_family_qwen_pilot.py')
    require(os.name == 'posix' and ROOT == helper.BASE and Path(config['repo']).resolve() == helper.BASE, 'Pro6000 BASE checkout only')
    require(config.get('runtime_mode') == 'existing_cpu_verified' and config.get('port') == 8845, 'Reviewed existing venv and dedicated port8845 only')
    for key, maximum in (('readiness_timeout_seconds', 7200), ('server_startup_timeout_seconds', 1800), ('query_timeout_seconds', 600)):
        require(type(config.get(key)) in (int, float) and 0 < config[key] <= maximum, 'Invalid bounded timeout: '+key)
    inputs = resolve_inputs(config, helper.BASE)
    out = Path(config['output']).resolve()
    require(out.is_relative_to(helper.BASE/'outputs') and not out.exists(), 'Fresh output under BASE/outputs required')
    out.mkdir(parents=True, exist_ok=False); write_new(out/'controller_config.json', config)
    helper.reference_gate(config)
    download, runtime = helper.read(config['download_verification']), helper.read(config['runtime_verification'])
    require(download.get('status') == 'DOWNLOAD_VERIFIED', 'Checkpoint download verification incomplete')
    helper.existing_runtime_gate(config, runtime)
    python = helper.bridge_download(config, download, runtime, out)
    require(python == helper.EXISTING_PYTHON, 'Preserve the verified .venv interpreter path')
    if not inputs['prepared']:
        write_new(out/'summary.json', dict(status='COMPLETED_NO_ELIGIBLE_CASES', cases=inputs['skipped'], model_requests=0, task_performance_scored=False)); return
    run_locked(config, out, inputs, helper, python)


if __name__ == '__main__': main()
