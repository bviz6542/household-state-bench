"""Independently audit one saved family reference; no native/project imports.

This checks saved evidence consistency, not physical truth by re-simulation.
Default output is RUN/independent_audit.json. Every receipt uses exclusive
creation, including FAIL receipts. Re-audit with --out NEW_PATH to preserve both.
Use --decode-video to actually decode/count the encoded video with imageio.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys


BAGS = {
    'backpack': ('reading_book', 'crayons', 'handheld_game'),
    'suitcase': ('hat', 'hand_towel', 'sneaker'),
    'lunch_cooler': ('snack_cup', 'chocolate_bar', 'raisin_chocolate'),
    'toiletry_bag': ('conditioner_tube', 'boxed_cleanser', 'boxed_moisturizer'),
}
ITEM_BAG = {item: bag for bag, members in BAGS.items() for item in members}
OBJECTS = set(BAGS) | set(ITEM_BAG)
PRIORITIES = {
    'private_priority_01': ('backpack', 'suitcase', 'toiletry_bag', 'lunch_cooler'),
    'private_priority_02': ('suitcase', 'backpack', 'toiletry_bag', 'lunch_cooler'),
    'private_priority_03': ('toiletry_bag', 'backpack', 'suitcase', 'lunch_cooler'),
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def vector(value, count=3):
    need(isinstance(value, (list, tuple)) and len(value) == count and all(finite(x) for x in value),
         'Expected finite coordinate vector')
    return tuple(float(x) for x in value)


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


class OutputAudit:
    def __init__(self, run, decode_video=False):
        self.run, self.decode_video = Path(run), decode_video
        self.checks, self.sources, self.data = [], {}, {}
        for name in ('result.json', 'events.json', 'private_actual_sequence.json', 'frame_metadata.jsonl',
                     'cleanup.json', 'owned_cleanup.json', 'initial_geometry.json', 'execution_freeze.json', 'human_pose_audit.json'):
            path = self.run / name
            try:
                self.sources[name] = dict(bytes=path.stat().st_size, sha256=digest(path))
                text = path.read_text(encoding='utf-8')
                self.data[name] = ([json.loads(line) for line in text.splitlines() if line.strip()]
                                   if name.endswith('.jsonl') else json.loads(text))
            except (OSError, ValueError) as error:
                self.sources[name] = dict(error=str(error))
                self.data[name] = None
        self.result = self.data['result.json'] if isinstance(self.data['result.json'], dict) else {}
        self.events = self.data['events.json'] if isinstance(self.data['events.json'], list) else []
        self.private = self.data['private_actual_sequence.json'] if isinstance(self.data['private_actual_sequence.json'], dict) else {}
        self.frames = self.data['frame_metadata.jsonl'] if isinstance(self.data['frame_metadata.jsonl'], list) else []
        self.initial = self.data['initial_geometry.json'] if isinstance(self.data['initial_geometry.json'], dict) else {}
        final = self.result.get('final_native')
        self.final = final if isinstance(final, dict) else {}
        initial_objects = self.initial.get('task_objects')
        self.ids = {key: row.get('id') if isinstance(row, dict) else None
                    for key, row in (initial_objects.items() if isinstance(initial_objects, dict) else ())}

    def check(self, name, function):
        try:
            evidence = function()
            self.checks.append(dict(name=name, status='PASS', evidence=evidence))
        except Exception as error:
            self.checks.append(dict(name=name, status='FAIL', error=type(error).__name__ + ': ' + str(error)))

    def required_files(self):
        missing = [name for name, row in self.sources.items() if 'error' in row]
        need(not missing, 'Missing/unreadable required evidence: ' + ', '.join(missing))
        need(all(isinstance(value, list if name in {'events.json', 'frame_metadata.jsonl', 'human_pose_audit.json'} else dict)
                 for name, value in self.data.items()), 'Wrong JSON document types in saved evidence')
        need(not (self.run / 'failure.json').exists(), 'failure.json exists; preserve this failed run')
        return dict(required_files=len(self.sources))

    def completion(self):
        result, progress = self.result, self.result.get('progress', {})
        need(result.get('status') == 'COMPLETE' and result.get('success') is True and result.get('error') is None,
             'Worker did not report a clean COMPLETE success')
        need(result.get('mode') == 'scripted_kinematic_native_reference', 'Wrong execution scope')
        need(type(result.get('model_calls')) is int and result['model_calls'] == 0
             and type(result.get('optimizer_steps')) is int and result['optimizer_steps'] == 0
             and result.get('reward_learning') is False, 'Unexpected model/training activity')
        need(progress.get('complete') is True and progress.get('both_hands_empty') is True,
             'Terminal workflow/empty-hands condition absent')
        need(progress.get('committed_counts') == {bag: 3 for bag in BAGS}, 'Incorrect current committed counts')
        need(set(progress.get('finished_bags', [])) == set(BAGS)
             and set(progress.get('delivered_bags', [])) == set(BAGS), 'Four finished delivered bags required')
        need(result.get('input_slots') == [None, None], 'Input slots not empty at terminal state')
        need(result.get('cloth_or_physical_bag_interior_simulated') is False, 'Semantic packing scope was misrepresented')
        freeze = self.data['execution_freeze.json'] or {}
        need(freeze.get('physical_gpu') == 0 and freeze.get('CUDA_VISIBLE_DEVICES') == '0'
             and freeze.get('setup_only') is False, 'Missing physical-GPU0 full-reference freeze')
        need(freeze.get('private_policy') == self.private.get('selected_private_policy'), 'Selected private policy disagrees')
        return dict(model_calls=0, optimizer_steps=0, progress_complete=True, semantic_packing=True)

    def human_sequence(self):
        sequence = self.private.get('actual_human_sequence')
        need(isinstance(sequence, list), 'Missing actual human sequence')
        counts = Counter(row.get('kind') for row in sequence)
        need(set(counts) <= {'SelectBag', 'PackItem', 'FinishBag', 'Wait'}, 'Unknown human action kind')
        need([counts[k] for k in ('SelectBag', 'PackItem', 'FinishBag')] == [4, 12, 4], 'Need 4 Select, 12 Pack, 4 Finish completions')
        packed, selected, finished, active, wait_seconds = set(), [], [], None, 0.
        for row in sequence:
            kind, bag = row['kind'], row.get('bag_id')
            if kind == 'SelectBag':
                need(active is None and bag in BAGS and bag not in selected, 'Repeated or conflicting SelectBag')
                selected.append(bag)
                active = bag
            elif kind == 'PackItem':
                item = row.get('item_id')
                need(item in ITEM_BAG and item not in packed and bag == active == ITEM_BAG[item], 'Wrong/duplicate item or bag in actual packing')
                packed.add(item)
            elif kind == 'FinishBag':
                need(bag == active and bag not in finished and set(BAGS[bag]) <= packed, 'Premature or repeated FinishBag')
                finished.append(bag)
                active = None
            else:
                need(finite(row.get('seconds')) and row['seconds'] > 0 and type(row.get('native_ticks')) is int
                     and row['native_ticks'] > 0, 'WAIT must contain positive observed time and native ticks')
                need(row.get('reason') in {'bag_unavailable', 'no_appropriate_released_item', 'work_pose_unavailable'},
                     'WAIT must have a conditional blocking reason')
                need(abs(row['seconds'] - row['native_ticks'] * self.result['dt']) < .002, 'WAIT seconds/native ticks disagree')
                wait_seconds += row['seconds']
        policy = self.private.get('selected_private_policy')
        need(policy in PRIORITIES and tuple(selected) == PRIORITIES[policy] and selected == finished,
             'Actual Select/Finish order disagrees with selected bag-priority profile')
        need(packed == set(ITEM_BAG) and active is None, 'Incomplete human packing sequence')
        actual = [{k: v for k, v in event.items() if k != 'event'}
                  for event in self.private.get('events', []) if event.get('event') == 'human_action_acknowledged']
        need(actual == sequence, 'Actual sequence differs from acknowledged private event log')
        need(wait_seconds <= self.result['native_time_seconds'] + .002, 'Human wait exceeds whole native run duration')
        return dict(SelectBag=4, PackItem=12, FinishBag=4, Wait=counts['Wait'], wait_seconds=wait_seconds)

    def conditional_wait_replay(self):
        """Replay current logical availability rather than accepting WAIT labels."""
        zones, claims, held = {key: 'source' for key in OBJECTS}, {}, {'human': None, 'robot': None}
        members, finished, active, work, checked = {bag: set() for bag in BAGS}, set(), None, None, 0
        policy = PRIORITIES[self.private['selected_private_policy']]
        for event in self.private['events']:
            name, obj, actor = event.get('event'), event.get('object_id'), event.get('actor')
            if name == 'transport_claimed':
                need(obj in OBJECTS and actor == 'robot' and obj not in claims, 'Invalid transport claim in replay')
                claims[obj] = actor
            elif name == 'human_work_started':
                kind = event['kind']
                obj = event.get('item_id', event.get('bag_id'))
                need(work is None and obj in OBJECTS and obj not in claims, 'Conflicting human work claim')
                claims[obj], work = 'human', kind
            elif name == 'grasp_acknowledged':
                need(actor in held and held[actor] is None and claims.get(obj) == actor,
                     'Grasp does not match an exclusive claim')
                held[actor], zones[obj] = obj, None
            elif name == 'transport_release_acknowledged':
                need(held.get(actor) == obj, 'Transport release without matching held object')
                held[actor], zones[obj] = None, event['zone']
                claims.pop(obj, None)
            elif name == 'human_action_acknowledged':
                kind, bag, item = event['kind'], event.get('bag_id'), event.get('item_id')
                if kind == 'Wait':
                    need(work is None and held['human'] is None, 'Busy human falsely logged as WAIT')
                    reason = event['reason']
                    if reason == 'no_appropriate_released_item':
                        need(active in BAGS and members[active] != set(BAGS[active]), 'No remaining active-bag work to wait for')
                        available = [i for i in BAGS[active] if i not in members[active]
                                     and zones[i] == 'pack_station' and i not in claims and i not in held.values()]
                        need(not available, 'Human WAIT despite an appropriate released available item')
                    elif reason == 'bag_unavailable':
                        next_bag = next((b for b in policy if b not in finished), None)
                        need(active is None and next_bag is not None
                             and (zones[next_bag] not in {'source', 'pack_station'} or next_bag in claims),
                             'Bag-unavailable WAIT has no current blocker')
                    else:
                        need(event.get('work_pose_unavailable') is True, 'Pose WAIT lacks an explicit observed pose-blockage attestation')
                    checked += 1
                else:
                    obj = item if kind == 'PackItem' else bag
                    need(held['human'] == obj and work == kind, 'Human completion without current acknowledged grasp/work')
                    held['human'], work = None, None
                    claims.pop(obj, None)
                    if kind == 'SelectBag':
                        active, zones[bag] = bag, 'pack_station'
                    elif kind == 'PackItem':
                        need(bag == active and ITEM_BAG[item] == bag, 'Wrong packing membership in replay')
                        members[bag].add(item)
                        zones[item] = 'committed_membership'
                    elif kind == 'FinishBag':
                        need(bag == active and members[bag] == set(BAGS[bag]), 'Premature finish in replay')
                        finished.add(bag)
                        zones[bag], active = 'completed_area', None
        need(not claims and all(value is None for value in held.values()) and work is None, 'Logical ownership remains at end')
        return dict(conditional_wait_intervals_checked=checked, final_claims=0)

    def native_identity_and_events(self):
        need(set(self.ids) == OBJECTS and all(type(value) is int for value in self.ids.values())
             and len(set(self.ids.values())) == 16, 'Initial geometry lacks sixteen unique native IDs')
        need(self.final.get('live_native_object_ids') == self.ids and self.final.get('source_object_ids_preserved') is True,
             'Final live native ID map differs from initial geometry')
        held, grasped, selected, finished, delivered, packed = {'human': None, 'robot': None}, set(), [], [], [], []
        previous_tick, previous_time = -1, -1.
        for event in self.events:
            tick, seconds = event.get('tick'), event.get('native_time_seconds')
            need(type(tick) is int and tick >= previous_tick and finite(seconds) and seconds >= previous_time,
                 'Native event chronology is invalid')
            previous_tick, previous_time = tick, seconds
            name = event.get('event')
            if name not in {'native_force_grasp', 'native_transport_release', 'packing_committed_then_hidden'}:
                continue
            obj = event.get('object_id')
            need(obj in self.ids and event.get('native_id') == self.ids[obj], 'Native grasp/release event ID changed')
            if name == 'native_force_grasp':
                actor = event.get('actor')
                need(actor in held and held[actor] is None and obj not in held.values()
                     and event.get('same_id_verified') is True, 'Invalid native grasp identity/ownership')
                held[actor] = obj
                grasped.add(obj)
            else:
                kind = event.get('kind')
                actor = 'human' if name == 'packing_committed_then_hidden' or kind in {'SelectBag', 'FinishBag'} else 'robot'
                need(held[actor] == obj, 'Native release does not match actual prior grasp')
                held[actor] = None
                if name == 'packing_committed_then_hidden':
                    need(obj in ITEM_BAG and event.get('bag_id') == ITEM_BAG[obj] and obj not in packed,
                         'Wrong/duplicate native packing commit')
                    need(event.get('semantic_membership') is True and event.get('physical_bag_interior_simulated') is False
                         and vector(event.get('hidden_position'))[1] < -20
                         and finite(event.get('hand_error_m')) and event['hand_error_m'] <= .12,
                         'Packing hide/reach evidence invalid')
                    packed.append(obj)
                else:
                    need(kind in {'SelectBag', 'FinishBag', 'SupplyItem', 'ReturnItem', 'DeliverBag'}
                         and event.get('same_id_released') is True and event.get('native_support') is True,
                         'Native release lacks same-ID/support evidence')
                    if kind == 'SelectBag': selected.append(obj)
                    if kind == 'FinishBag': finished.append(obj)
                    if kind == 'DeliverBag': delivered.append(obj)
        need(grasped == OBJECTS and all(value is None for value in held.values()), 'Missing native object handling or final held object')
        sequence = self.private['actual_human_sequence']
        need(packed == [row['item_id'] for row in sequence if row['kind'] == 'PackItem'], 'Native/private packing order disagrees')
        need(selected == [row['bag_id'] for row in sequence if row['kind'] == 'SelectBag']
             and finished == [row['bag_id'] for row in sequence if row['kind'] == 'FinishBag'], 'Native/private bag work disagrees')
        need(len(delivered) == 4 and set(delivered) == set(BAGS), 'Four unique native deliveries required')
        need(previous_tick <= self.result['tick'] and previous_time <= self.result['native_time_seconds'] + .0001,
             'Native event occurred after the recorded terminal time')
        return dict(preserved_native_objects=16, native_pack_releases=12, native_deliveries=4)

    def native_terminal_geometry(self):
        bags = self.final.get('bags', {})
        need(set(bags) == set(BAGS) and self.final.get('native_hands_empty') is True, 'Missing four native final bags/empty hands')
        need(self.final.get('exact_semantic_membership') == {bag: True for bag in BAGS}, 'Current semantic membership incomplete')
        boxes, errors = {}, {}
        for bag, row in bags.items():
            low, high, target = vector(row.get('min_world')), vector(row.get('max_world')), vector(row.get('entrance_target_xz'), 2)
            need(all(a <= b for a, b in zip(low, high)), 'Inverted final native bounds')
            center = [(a+b)/2 for a, b in zip(low, high)]
            error = math.hypot(center[0]-target[0], center[2]-target[1])
            floor, bottom = row.get('floor_y'), row.get('bottom_y')
            need(row.get('object_id') == bag and row.get('native_id') == self.ids[bag], 'Final bag ID mismatch')
            need(row.get('floor_supported') is True and row.get('native_floor_ray_hit') is True
                 and finite(floor) and finite(bottom) and abs(low[1]-floor) <= .04 and abs(bottom-low[1]) <= .0001,
                 'Final bag lacks floor-height/ray evidence')
            need(error <= .04 and finite(row.get('entrance_center_error_m'))
                 and abs(error-row['entrance_center_error_m']) <= .0001, 'Bag is not at its declared entrance target')
            boxes[bag], errors[bag] = (low, high), error
        overlaps = []
        for index, first in enumerate(BAGS):
            for second in list(BAGS)[index+1:]:
                low_a, high_a = boxes[first]
                low_b, high_b = boxes[second]
                extent = [min(a, b)-max(c, d) for a, b, c, d in zip(high_a, high_b, low_a, low_b)]
                if all(value > .003 for value in extent): overlaps.append([first, second])
        need(not overlaps and self.final.get('bag_pair_overlaps') == [], 'Final native bag boxes overlap')
        return dict(entrance_center_errors_m=errors, pair_overlaps=overlaps, native_hands_empty=True)

    def seated_pack_evidence(self):
        rows = self.data['human_pose_audit.json']
        need(isinstance(rows, list), 'Missing actual native pose audit')
        seated = [row for row in rows if row.get('kind') == 'seated_pack_endpoints']
        need(len(seated) == 12 and {row.get('item') for row in seated} == set(ITEM_BAG),
             'Need twelve unique actual seated-pack endpoint audit pairs')
        for row in seated:
            need(row.get('bag') == ITEM_BAG[row['item']], 'Seated pose audit targets the wrong bag')
            for endpoint in ('start', 'end'):
                audit = row.get(endpoint, {})
                need(audit.get('packing_work_pose_fit') is True and audit.get('feet_nonpenetrating') is True
                     and audit.get('lower_body_fit') is True, 'A seated packing endpoint lacks native-FK fit evidence')
                errors = audit.get('hand_target_errors_m', audit.get('hand_target_distances_m'))
                need(isinstance(errors, list) and len(errors) == 2 and all(finite(x) and x <= .12 for x in errors),
                     'Seated packing endpoint hand error is invalid')
        return dict(seated_packing_pairs=12, verified_endpoints=24, contact_or_comfort_validation_claimed=False)

    def recording(self):
        need(self.frames, 'No captured frame metadata')
        actual, holds, held_started = [], [], False
        for index, row in enumerate(self.frames):
            need(type(row.get('frame_id')) is int and row['frame_id'] == index and type(row.get('tick')) is int
                 and finite(row.get('native_time_seconds')) and row['native_time_seconds'] >= 0,
                 'Invalid frame ID/tick/native time')
            need(set(row.get('view_names', [])) == {'bird', 'human', 'robot'}
                 and set(row.get('cameras', {})) == {'bird', 'human', 'robot'}
                 and row.get('same_tick_native_time') is True and row.get('model_input') is False,
                 'Recording lacks three same-tick reference-only camera views')
            if row.get('final_hold') is True:
                need(actual and row['tick'] == actual[-1]['tick']
                     and row['native_time_seconds'] == actual[-1]['native_time_seconds'], 'Hold added native time/work')
                held_started = True
                holds.append(row)
            else:
                need(row.get('final_hold') is False and not held_started, 'New work after hold or unspecified hold flag')
                if actual:
                    need(row['tick'] == actual[-1]['tick']+1 and row['native_time_seconds'] > actual[-1]['native_time_seconds'],
                         'Dropped/duplicate tick or non-increasing native timestamp')
                actual.append(row)
        need(actual[0]['tick'] == 0 and actual[-1]['tick'] == self.result['tick'], 'Recording does not span frame zero through final tick')
        need(len(actual) == self.result['tick']+1 and len(holds) == 20 and len(self.frames) == self.result['frames'],
             'Expected initial+every-tick recording and twenty trailing hold frames')
        need(abs(actual[-1]['native_time_seconds']-self.result['native_time_seconds']) <= .0001, 'Last frame differs from terminal native time')
        return dict(actual_frames=len(actual), final_hold_frames=20, declared_video_fps=10,
                    presentation_hold_seconds=2., native_hold_time_seconds=0., frames=len(self.frames))

    def cleanup(self):
        cleanup, owned = self.data['cleanup.json'] or {}, self.data['owned_cleanup.json'] or {}
        need(cleanup.get('lingering_grasps') == [] and cleanup.get('native_hands_empty_after_cleanup') is True,
             'A nominal success needed forced grasp cleanup')
        need(owned.get('owned_environment_closed') is True and owned.get('physical_gpu') == 0
             and owned.get('signals_to_other_processes') == 0 and type(owned.get('pid')) is int and owned['pid'] > 0,
             'Owned environment cleanup/GPU0 receipt absent')
        return dict(owned_environment_closed=True, other_process_signals=0,
                    external_process_exit_verified=False, note='Environment-close receipt is not external OS process-exit proof.')

    def video(self):
        path = self.run / 'family_reference.mp4'
        need(path.is_file() and path.stat().st_size > 0, 'No encoded source video')
        info = dict(file=path.name, bytes=path.stat().st_size, sha256=digest(path), decoded=False)
        if not self.decode_video:
            info['decode_status'] = 'NOT_REQUESTED; encoded frame count/dimensions not independently verified'
            return info
        import imageio.v2 as imageio
        reader, count, dimensions = imageio.get_reader(str(path)), 0, set()
        try:
            fps = float(reader.get_meta_data()['fps'])
            for frame in reader:
                dimensions.add((int(frame.shape[1]), int(frame.shape[0])))
                count += 1
        finally:
            reader.close()
        need(count == len(self.frames) == self.result['frames'], 'Actual decoded video frame count disagrees with recording')
        need(dimensions == {(1600, 1200)} and abs(fps-10.) < .001, 'Actual video is not 1600x1200 at 10fps')
        info.update(decoded=True, decoded_frames=count, dimensions=[1600, 1200], fps=fps,
                    presentation_hold_seconds=20/fps, decode_status='PASS')
        return info

    def receipt(self):
        for name, function in (
            ('required_saved_evidence', self.required_files), ('clean_complete_reference_scope', self.completion),
            ('actual_twenty_human_work_completions', self.human_sequence), ('conditional_wait_and_ownership_replay', self.conditional_wait_replay),
            ('preserved_native_identity_and_release_events', self.native_identity_and_events),
            ('current_entrance_floor_nonoverlap_and_hands', self.native_terminal_geometry),
            ('twelve_seated_packing_endpoint_pairs', self.seated_pack_evidence),
            ('uncut_three_view_recording_and_two_second_hold', self.recording), ('owned_cleanup', self.cleanup),
            ('source_video_hash_and_optional_actual_decode', self.video)):
            self.check(name, function)
        return dict(schema='independent_family_reference_output_audit_v1',
            status='PASS' if all(check['status'] == 'PASS' for check in self.checks) else 'FAIL',
            reference_scope=self.result.get('mode'), result_status=self.result.get('status'),
            selected_private_policy=self.private.get('selected_private_policy'),
            created_utc=datetime.now(timezone.utc).isoformat(), run_directory=str(self.run.resolve()),
            auditor_sha256=digest(Path(__file__)), decode_video_requested=self.decode_video,
            scope='Independent CPU consistency audit of saved actual-run evidence; no Habitat/model execution or independent remeasurement of physical truth.',
            source_receipts=self.sources, checks=self.checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, help='New receipt path; never overwrite an existing receipt')
    parser.add_argument('--decode-video', action='store_true')
    args = parser.parse_args()
    if not args.run_dir.is_dir():
        parser.error('--run-dir must be an existing actual run folder')
    output = args.out or args.run_dir/'independent_audit.json'
    if output.exists():
        parser.error('Audit receipt already exists; preserve it and choose a new --out')
    receipt = OutputAudit(args.run_dir, args.decode_video).receipt()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open('x', encoding='utf-8') as stream:
            json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
    except FileExistsError:
        parser.error('Audit receipt was created concurrently; choose a new --out')
    print(json.dumps(dict(status=receipt['status'], receipt=str(output.resolve()),
        checks=len(receipt['checks']), failures=[row['name'] for row in receipt['checks'] if row['status'] == 'FAIL']), ensure_ascii=False))
    return 0 if receipt['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
