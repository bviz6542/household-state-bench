"""ROOT CPU evidence review for this single native reference, no model/SDK."""
import argparse
import hashlib
import json
import math
import subprocess
import zipfile
from pathlib import Path

a = argparse.ArgumentParser()
a.add_argument('--sha256', required=True)
args = a.parse_args()
root = Path(__file__).resolve().parent
archive = root / 'full_reference_r28_v1.zip'
digest = hashlib.sha256(archive.read_bytes()).hexdigest()
assert digest == args.sha256
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    read = lambda n: json.loads(z.read('episode/' + n))
    manifest = json.loads(z.read('manifest.json'))
    assert manifest['owned_pid_absent'] is True
    entries = {row['path']: row for row in manifest['files']}
    for name, row in entries.items():
        data = z.read(name)
        assert len(data) == row['bytes']
        assert hashlib.sha256(data).hexdigest() == row['sha256'], name
    result = read('result.json')
    control = json.loads(z.read('runtime_control/result.json'))
    assert result == control
    assert result['Env'] == 1 and result['environment_closed'] is True
    assert result['full_reference'] is True and result['native_current_terminal_pass'] is True
    assert result['model_calls'] == 0 and result['training'] is False
    terminal = read('terminal_current_state.json')
    assert terminal['pass'] and terminal['workflow_terminal'] and terminal['both_hands_empty']
    assert not terminal['pending_jobs'] and terminal['human_currently_outside_lift_zone']
    assert all(row['verified'] for row in terminal['current_supports'].values())
    assert all(row['verified'] and row['position_error_m'] <= .08
               for row in terminal['current_destination_membership'].values())
    workflow = read('private_workflow_audit.json')
    assert set(workflow['completed']) == {'DeadliftSet', 'BlockStretch', 'TowelWipe'}
    assert workflow['work'] is None and workflow['departed']
    for key, zone in [('barbell', 'equipment_storage'), ('yoga_block', 'equipment_storage'),
                      ('hand_towel', 'used_towel_home')]:
        row = workflow['objects'][key]
        assert row['zone'] == zone and row['held_by'] is None and row['claim'] is None and row['used']
    motion = read('exercise_motion_samples.json')
    assert [row['source_index'] for row in motion] == list(range(0, 505, 3))
    assert all(row['native_pose_verified'] for row in motion)
    events = read('actual_events.json')
    sets = [row for row in events if row['event'] == 'deadlift_complete_after_actual_release']
    assert len(sets) == 1 and sets[0]['applied_motion_samples'] == 169
    assert abs(sets[0]['actual_elapsed_native_seconds'] - 16.8) < .11
    works = [row for row in events if row['event'] == 'human_work_completed']
    assert {row['work'] for row in works} == {'BlockStretch', 'TowelWipe'} and len(works) == 2
    assert all(row['samples'] >= 41 and row['actual_hand_path_length_m'] >= .10 for row in works)
    work_rows = read('next_work_motion_samples.json')
    assert all(row['native_pose_verified'] and row['feet_verified'] for row in work_rows)
    actions = [row for row in events if row['event'] == 'robot_action_completed']
    assert len(actions) == 5 and {(row['action'], row['object_id']) for row in actions} == {
        ('SUPPLY_ITEM', 'yoga_block'), ('SUPPLY_ITEM', 'hand_towel'),
        ('RETURN_ITEM', 'barbell'), ('RETURN_ITEM', 'yoga_block'), ('RETURN_ITEM', 'hand_towel')}
    assert all(row['support']['verified'] and row['actual_object']['held_by'] is None for row in actions)
    assert any(row['event'] == 'native_force_grasp' and row['object_id'] == 'hand_towel' for row in events)
    assert any(row['event'] == 'native_release' and row['actor'] == 'human' and row['object_id'] == 'hand_towel' for row in events)
    sweeps = read('barbell_sampled_sweep.json')
    assert sweeps and all(row['obstruction'] is False and row['retained_shaft_length_m'] == 2.2 for row in sweeps)
    assert not any(row['event'] == 'bar_sweep_blocked' for row in events)
    metadata = [json.loads(line) for line in z.read('episode/frame_metadata.jsonl').splitlines()]
    recording = read('recording_manifest.json')
    assert len(metadata) == recording['frames'] == result['native_tick'] + 1
    assert [row['frame_index'] for row in metadata] == list(range(len(metadata)))
    assert [row['control_tick'] for row in metadata] == list(range(len(metadata)))
    assert all(b['native_time_seconds'] > a['native_time_seconds'] for a, b in zip(metadata, metadata[1:]))
    assert abs(metadata[-1]['native_time_seconds'] - result['native_seconds']) < 1e-8
    assert all(not row['viewer_frame_is_model_input'] for row in metadata)
    for row in metadata:
        assert set(row['raw_views']) == {'bird', 'human', 'robot'}
        assert set(row['cameras']) == {'bird', 'human', 'robot'}
        for image in row['raw_views'].values():
            assert entries['episode/' + image['path']]['sha256'] == image['sha256']
    inputs = [name for name in entries if name.startswith('episode/input_samples/') and name.endswith('/metadata.json')]
    prompt = None
    for name in inputs:
        value = json.loads(z.read(name)); directory = name.rsplit('/', 1)[0] + '/'
        assert value['image_order'] == ['bird', 'human', 'robot'] and len(value['selected_images']) == 3
        assert value['model_request_sent'] is False and value['viewer_progress_in_model_inputs'] is False
        assert value['private_policy_or_future_in_prompt'] is False
        assert value['tick'] < len(metadata)
        assert value['native_time_seconds'] == metadata[value['tick']]['native_time_seconds']
        text = z.read(directory + 'prompt.txt')
        assert hashlib.sha256(text).hexdigest() == value['prompt_sha256']
        if prompt is None: prompt = text
        assert text == prompt
        for image in value['selected_images']:
            assert entries[directory + image['path']]['sha256'] == image['sha256']
    assert len(inputs) >= 7
    # Media/raw integrity was checked above. Extract only reviewable JSON/video;
    # full original PNGs remain intact in the verified archive.
    for name in entries:
        if name.endswith(('.json', '.jsonl', '.mp4', '.txt')):
            target = root / name; target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(name))
video = root / 'episode/exercise_reference.mp4'
assert hashlib.sha256(video.read_bytes()).hexdigest() == recording['video_sha256']
ffmpeg = root.parents[1] / '.media_runtime/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe'
decoded = subprocess.run([str(ffmpeg), '-v', 'error', '-i', str(video), '-progress', 'pipe:1',
                          '-nostats', '-f', 'null', '-'], capture_output=True, text=True)
assert decoded.returncode == 0, decoded.stderr
counts = [int(line.split('=')[1]) for line in decoded.stdout.splitlines() if line.startswith('frame=')]
assert counts[-1] == recording['frames']
receipt = dict(status='ROOT_FULL_REFERENCE_RAW_CONSISTENCY_PASS', independent_peer_review=False,
    archive_sha256=digest, archive_bytes=archive.stat().st_size, manifest_files=len(entries),
    frames=len(metadata), full_CPU_decoded_frames=counts[-1], native_seconds=result['native_seconds'],
    input_examples=len(inputs), human_work=workflow['completed'], robot_completed_actions=len(actions),
    both_hands_free=True, current_destination_supports=True, no_pending_jobs_or_claims=True,
    model_runs=0, source_forward_or_physics_reexecution=False,
    kinematic_sampled_clearance_not_force_or_continuous_collision_proof=True,
    visual_review='PENDING', other_private_variations='NOT_ATTEMPTED')
(root / 'ROOT_full_reference_raw_review_v1.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt))
