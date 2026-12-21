"""One ephemeral Astra-low CLI session per public Dinner observation.

Public actor transport only. This process cannot read simulator/private results.
No automatic inference retries and no replay of a recorded/posted decision.
"""
import contextlib
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import public_actor
import wait5_adapter as wait5

ROOT = Path(__file__).resolve().parent
CLI = Path(os.environ['HSB_CODEX_CLI'])
FIRST = 58


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def public_poll():
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        public_actor.poll('dinner')
    return json.loads(captured.getvalue())


def main():
    # Handoff is a management boundary only: do not touch native execution.
    handoff = json.loads((ROOT / 'cli_transport_handoff.json').read_text(encoding='utf-8'))
    assert handoff['last_submitted_request_index'] == FIRST - 1
    assert handoff['next_pending_request_index'] == FIRST
    assert handoff['active_chooser'] is None
    status_path = ROOT / 'cli_controller_status.json'
    save(status_path, dict(status='RUNNING', pid=os.getpid(), started_at=now(), first_request=FIRST))
    print(json.dumps(dict(status='STARTED', pid=os.getpid(), first_request=FIRST)), flush=True)
    completed = FIRST - 1
    # A controller-only restart may resume AFTER a confirmed POST. It must never
    # retry an inference or an ambiguous/recorded-but-unconfirmed submission.
    ledger = ROOT / 'action_ledger.jsonl'
    if ledger.exists():
        prior = [json.loads(line) for line in ledger.read_text(encoding='utf-8').splitlines()]
        for entry in prior:
            if entry['case'] != 'dinner' or entry['request_index'] < FIRST:
                continue
            assert entry['request_index'] == completed + 1
            receipt_path = ROOT / 'actor_observations' / 'dinner' / f'step_{entry["request_index"]:04d}' / 'reply_receipt.json'
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            assert receipt['status'] == 'REPLY_RECORDED' and receipt['request_index'] == entry['request_index']
            completed = entry['request_index']
    wait5.prepare_boundary()
    while True:
        packet = public_poll()
        if packet['status'] == 'EPISODE_CLOSED':
            save(status_path, dict(status='EPISODE_CLOSED', pid=os.getpid(), ended_at=now(), last_submitted_request=completed))
            print(json.dumps(dict(status='EPISODE_CLOSED', last_submitted_request=completed)), flush=True)
            return
        if packet['status'] != 'WAITING_FOR_ACTION':
            time.sleep(0.4)
            continue
        index = packet['request_index']
        if index == completed:
            # The HTTP endpoint can briefly retain the just-accepted packet
            # until the native thread consumes it. No additional call or POST.
            time.sleep(0.2)
            continue
        assert index == completed + 1, 'No skipping or replaying observations'
        wait5.record_ack(packet)
        if wait5.is_continuation(index):
            wait5.submit_continuation(packet)
            completed = index
            save(status_path, dict(status='RUNNING', pid=os.getpid(), last_submitted_request=completed,
                                   last_raw_text='WAIT', origin='executor_wait_continuation',
                                   wait_macro_seconds=5, updated_at=now()))
            continue
        step = ROOT / 'actor_observations' / 'dinner' / f'step_{index:04d}'
        attempt_marker = step / 'cli_attempt_started.json'
        assert not attempt_marker.exists(), 'Automatic inference retry prohibited'
        assert not (step / 'decision.json').exists(), 'Do not overwrite any chooser output'
        # Independently verify the exact three public files immediately before use.
        for image in packet['images']:
            assert hashlib.sha256(Path(image['path']).read_bytes()).hexdigest() == image['sha256']
        args = [str(CLI), 'exec', '--ephemeral', '--ignore-user-config',
                '--skip-git-repo-check', '--sandbox', 'read-only',
                '--model', 'gpt-6-astra', '-c', 'model_reasoning_effort="low"',
                '--json', '--output-last-message', str(step / 'cli_last_message.txt')]
        for image in packet['images']:
            args.extend(['--image', image['path']])
        save(attempt_marker, dict(started_at=now(), request_index=index, request_sha256=packet['request_sha256'],
                                 model='gpt-6-astra', reasoning_effort='low', previous_session_resumed=False,
                                 public_inputs_only=True, images=packet['images']))
        started = time.monotonic()
        # A new, empty working directory prevents project AGENTS/task files from
        # becoming policy inputs. No previous session is resumed or forked.
        with tempfile.TemporaryDirectory(prefix='astra-public-only-') as isolated:
            args.extend(['--cd', isolated, '-'])
            proc = subprocess.run(args, input=wait5.policy_prompt(packet),
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  cwd=isolated, timeout=240, check=False)
        elapsed = time.monotonic() - started
        (step / 'cli_events.jsonl').write_bytes(proc.stdout)
        (step / 'cli_stderr.txt').write_bytes(proc.stderr)
        assert proc.returncode == 0, f'CLI failed; retained without retry (rc={proc.returncode})'
        events = [json.loads(line) for line in proc.stdout.decode('utf-8').splitlines() if line.strip()]
        sessions = [e['thread_id'] for e in events if e.get('type') == 'thread.started']
        messages = [e['item']['text'] for e in events
                    if e.get('type') == 'item.completed' and e.get('item', {}).get('type') == 'agent_message']
        tools = [e for e in events if e.get('item', {}).get('type') in
                 ('command_execution', 'mcp_tool_call', 'web_search', 'file_change')]
        assert len(sessions) == len(messages) == 1 and not tools, 'Expected one fresh, tool-free policy answer'
        raw_text = messages[0]  # Literal model event text: no stripping, grammar repair, or substitution.
        assert raw_text and (step / 'cli_last_message.txt').read_text(encoding='utf-8').rstrip('\n') == raw_text
        usage = [e.get('usage') for e in events if e.get('type') == 'turn.completed']
        assert len(usage) == 1
        decision = dict(chooser_agent_id='codex-cli:' + sessions[0], chooser_task_name='dinner-only-ephemeral-cli',
                        configured_model='gpt-6-astra', fork_turns='none', reasoning_effort='low',
                        raw_text=raw_text, origin='model', model_generated=True, wait_macro_seconds=5, actual_prompt_file='policy_prompt_wait5.txt', delivery_method='original_prompt_and_three_images_as_initial_attachments',
                        execution_interface='Codex CLI ephemeral session, not API',
                        fresh_session=True, previous_session_resumed=False, tools_used=False,
                        inference_wall_seconds=elapsed, usage=usage[0])
        decision_path = step / 'decision.json'
        save(decision_path, decision)
        # Existing helper records before POST and prohibits any duplicate submission.
        public_actor.reply('dinner', index, decision_path)
        completed = index
        save(status_path, dict(status='RUNNING', pid=os.getpid(), last_submitted_request=completed,
                               last_raw_text=raw_text, last_inference_wall_seconds=elapsed, updated_at=now()))
        print(json.dumps(dict(request_index=index, raw_text=raw_text, inference_wall_seconds=round(elapsed, 3))), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        save(ROOT / 'cli_controller_error.json', dict(error=repr(exc), time=now(), no_automatic_retry=True))
        raise
