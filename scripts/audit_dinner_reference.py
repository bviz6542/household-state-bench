"""Independently inspect a completed v4 reference, including a full video decode."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def audit(directory):
    directory = Path(directory)
    read = lambda name: json.loads((directory / name).read_text(encoding='utf-8'))
    result, freeze = read('result.json'), read('execution_freeze.json')
    terminal, members = read('terminal_native_evidence.json'), read('ingredient_membership.json')
    events = read('events.json')
    frames = [json.loads(line) for line in (directory / 'frame_metadata.jsonl').read_text().splitlines()]
    from household_state_bench.family_visualization import audit_frame_sequence
    continuity = audit_frame_sequence([{k: x[k] for k in ('tick', 'native_time_seconds', 'frame_id', 'final_hold')}
                                       for x in frames])
    source_ok = all(hashlib.sha256((directory / 'source_snapshot' / name).read_bytes()).hexdigest() == sha
                    for name, sha in freeze['source_sha256'].items())
    import imageio.v2 as imageio
    reader = imageio.get_reader(str(directory / 'dinner_reference.mp4'))
    decoded = 0
    try:
        video_metadata = reader.get_meta_data()
        for image in reader:
            if tuple(image.shape[:2]) != (1200, 1600):
                raise RuntimeError('Unexpected encoded dinner frame dimensions')
            decoded += 1
    finally:
        reader.close()
    ingredients = {'tomato_a', 'tomato_b', 'potato'}
    washed = [e['object_id'] for e in events if e['type'] == 'wash_finished']
    chopped = [e['object_id'] for e in events if e['type'] == 'chop_finished']
    ids = terminal['native_object_ids']
    checks = dict(
        result_complete=result.get('success') is True and result.get('status') == 'complete',
        exact_three_prepared=set(washed) == set(chopped) == ingredients and len(washed) == len(chopped) == 3,
        exact_same_id_pot_membership=set(members) == ingredients and all(
            v['native_id'] == ids[k] and v['pot_native_id'] == ids['meal_pot'] and v['actual_release_at_pot'] is True
            for k, v in members.items()),
        final_current_native_state=result['workflow']['success'] is True and len(terminal['dining_support']) == 8
            and all(terminal['dining_support'].values()) and all(terminal['dining_unheld'].values())
            and terminal['hands_free'] == {'robot': True, 'human': True}
            and terminal['containers_closed'] == {'fridge': True, 'storage': True}
            and terminal['same_pot_id_verified'] is True and terminal['pot_carried_by_robot'] is True
            and terminal['native_jobs_empty'] is True and terminal['container_claims_empty'] is True,
        actual_cooking_stove_checks=len(result['cooking_stove_checks']) == 2 and all(
            x['on_stove'] is True and x['native_id'] == ids['meal_pot'] for x in result['cooking_stove_checks']),
        three_same_tick_views=all(set(x['cameras']) == {'bird', 'human', 'robot'} for x in frames),
        metadata_continuity=continuity['status'] == 'METADATA_CONTINUITY_PASS' and continuity['first_tick'] == 0
            and continuity['final_hold_frames'] == 30 and [x['frame_id'] for x in frames] == list(range(len(frames))),
        full_video_decode=decoded == len(frames) == result['frames'] == continuity['last_tick'] + 31
            and abs(float(video_metadata['fps']) - 10.) < .001,
        frozen_sources_preserved=source_ok,
        owned_native_cleanup=read('owned_cleanup.json').get('owned_environment_closed') is True,
    )
    return dict(status='PASS' if all(checks.values()) else 'FAIL', checks=checks, check_count=len(checks),
        decoded_frames=decoded, continuity=continuity, scenario=freeze['scenario'], seed=freeze['seed'],
        native_reference_only=True, model_requests=0, training_steps=0,
        scope='Native final evidence, stored camera/tick continuity, source hashes and full encoded frame count; not per-pixel source-to-codec equivalence or contact physics.')


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--out', required=True)
    args = parser.parse_args(); directory = Path(args.out)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    destination = directory / 'independent_audit.json'
    if destination.exists():
        raise FileExistsError('Preserve the prior audit; use the existing receipt')
    try:
        report = audit(directory)
    except Exception as error:
        report = dict(status='FAIL', error=repr(error), native_reference_only=True)
    destination.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
