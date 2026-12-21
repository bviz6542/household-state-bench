"""Frozen task-specific predicates from the December 2026 analysis.

The inputs are offline evaluation records. They must never enter model prompts.
Frame segments keep the first two and last sample of waits of length >=3.
The original filtering threshold, native timestamps and close checks are retained.
"""
import collections
import itertools


tasks = ["dinner", "family", "exercise", "workspace", "hygiene"]


def et(e):
    return e.get("event") or e.get("kind") or e.get("type")


def when(e):
    return round(float(e.get('native_time_seconds', e.get('time_seconds', e.get('world_time', -1)))), 4)

def obj(e):
    return e.get('object_id') or e.get('item')

def who(e):
    return e.get('actor') or {1: 'human', 0: 'robot'}.get(e.get('actor_uid'))

def move(c, e):
    k = et(e)
    x = obj(e)
    if c == 'dinner' and k == 'transport_finished' and e['succeeded']:
        y = e['destination']
        if y in ('input_counter', 'dining_table') or (y == 'sink' and x in ('kitchen_knife', 'cutting_board')):
            return (who(e), x, y)
    if c == 'family' and k == 'native_transport_release' and e['support_verified']:
        return (who(e), x, e['destination'])
    if c == 'exercise' and k in ('human_action_completed', 'robot_action_completed') and (e.get('action') in ('SUPPLY_ITEM', 'RETURN_ITEM')):
        return (k.split('_')[0], x, e['action'])
    if c == 'workspace' and k == 'release_ACK' and e['success']:
        return (who(e), x, e['support'])
    if c == 'hygiene' and k == 'native_transport_ack':
        return (who(e), x, e['target'])

def terminal(c, data):
    name, s, t = [('result.json', 'success', 'world_time_seconds'), ('evaluation_result.json', 'success', 'native_elapsed_seconds'), ('terminal_current_state.json', 'current_native_terminal_pass', 'native_seconds'), ('result.json', 'success', 'native_time_seconds'), ('native_v2_model_terminal.json', 'current_terminal_verified', 'native_time_seconds')][tasks.index(c)]
    a = data.get(name, {})
    if s not in a or a.get('error') or 'INTERRUPTION' in str(a.get('stop_reason')):
        return ('interrupted', None, None)
    ok = bool(a[s])
    return ('complete' if ok else 'deadline' if 'DEADLINE' in str(a.get('stop_reason')) else 'not_complete', int(ok), round(a[t], 3))

def waits(c, m, E, fm, end, key, status, data):
    spans = []

    def add(a, b, s, inc=True):
        if b - a > 0.0001:
            spans.append(dict(**key, from_s=round(a, 3), to_s=round(b, 3), duration_s=round(b - a, 3), basis=s, included=int(inc)))
    if c == 'hygiene':
        q = {}
        for e in E:
            if e.get('uid') != 1:
                continue
            if et(e) == 'v2_spatial_intent_queued_before_item_or_work_claim':
                q[e['ticket']] = e
            if et(e) == 'v2_spatial_physical_zone_granted':
                a = q.pop(e['ticket'])
                add(when(a), when(e), 'shared zone request to grant: ' + str(a.get('work') or obj(a)))
        for a in q.values():
            add(when(a), end, 'open queue to boundary', False)
    if c == 'workspace':
        for e in E:
            if et(e) == 'observed_WAIT' and who(e) == 'human':
                add(when(e) - e['interval_seconds'], when(e), 'check human wait: ' + e['reason'], False)
    if c == 'exercise' and 'private_workflow_audit.json' in data:
        events = data['private_workflow_audit.json']['events']
        commits = [round(e['native_seconds'], 3) for e in events if et(e) in ('exercise_committed', 'recovery_committed')]
        h = [e for e in events if et(e) == 'wait_observed' and who(e) == 'human']
        groups = []
        for e in h:
            b = round(e['native_seconds'], 3)
            a = round(b - e['duration_seconds'], 3)
            if groups and groups[-1][2] == e['reason'] and (abs(groups[-1][1] - a) < 0.001):
                groups[-1][1] = b
            else:
                groups.append([a, b, e['reason']])
        for a, b, reason in groups:
            active = any((t >= b for t in commits))
            add(a, b, ('blocked during unfinished exercise: ' if active else 'check terminal idle: ') + reason, active)
    elif c in ('dinner', 'exercise', 'family'):
        for label, g in itertools.groupby(range(len(fm)), lambda i: str(fm[i][2])):
            ix = list(g)
            if not label.lower().startswith(('wait', 'idle')):
                continue
            a = round(fm[ix[0]][1], 3)
            b = round(fm[ix[-1]][1], 3)
            if len(ix) < 3:
                continue
            if c == 'dinner' and any((et(e) == 'portion_finished' and a <= when(e) <= b + 0.11 for e in E)):
                add(a, b, 'excluded: active soup portioning despite WAIT label', False)
            elif c == 'family' and 'private_actual_sequence.json' in data:
                pr = data['private_actual_sequence.json']
                events = pr['events']
                picks = [e for e in events if et(e) == 'human_work_started' and e.get('kind') == 'PackItem' and (b - 0.11 <= when(e) <= b + 0.21)]
                releases = [e for e in events if et(e) == 'transport_release_acknowledged' and who(e) == 'robot' and (a <= when(e) <= b + 0.11) and picks and (obj(e) == picks[0]['item_id'])]
                placement = {}
                for e in events:
                    if et(e) == 'transport_release_acknowledged' and when(e) <= a:
                        placement[obj(e)] = e['zone']
                if releases:
                    add(a, when(releases[-1]), 'required packing input released: ' + obj(releases[-1]))
                elif b >= end - 0.11 and status == 'deadline' and (pr['selected_private_policy'] == 'private_priority_05') and ('bag_waiting_slot' in placement.values()) and ('active_bag_slot' not in placement.values()):
                    add(a, end, 'waiting bag needs promotion, programmed human cannot select it after decision cap')
                elif end - b < 0.01 and b - a < 1 and (status == 'complete'):
                    add(a, b, 'excluded: terminal settling', False)
                else:
                    add(a, b, 'check packing interval before aggregation: ' + label, False)
            elif end - b < 0.01 and b - a < 1 and (status == 'complete'):
                add(a, b, 'excluded: terminal settling', False)
            else:
                add(a, b, 'check cause before aggregation: ' + label, False)
    pending = any((x['basis'].startswith(('check', 'open queue')) for x in spans))
    return (None if pending else round(sum((x['duration_s'] for x in spans if x['included'])), 3), spans)

def classify(c, t, cmd, detail, M, E, ok):
    words = cmd.split()
    if len(words) < 2:
        return (False, False, False, '')
    verb, x = words[:2]
    before = [a for a in M if a['object'] == x and a['t_s'] <= t + 1e-05]
    prior = before[-1]['to'] if before else ''
    red = early = conflict = False
    note = []
    if c == 'dinner':
        y = {'SUPPLY_INGREDIENT': 'input_counter', 'PLACE_SETTING': 'dining_table', 'DELIVER_FILLED_BOWL': 'dining_table', 'CLEAR_USED_TOOL': 'sink'}.get(verb)
        red = bool(y and y == prior)
        early = verb == 'CLEAR_USED_TOOL' and (not any((et(e) == 'meal_ready' and when(e) <= t for e in E)))
        conflict = detail in ('Object is claimed or held', 'Object or robot gripper is currently owned')
        if conflict:
            a = [e for e in E if obj(e) == x and when(e) <= t and (et(e) in ('transport_requested', 'transport_finished', 'wash_started', 'wash_finished', 'chop_started', 'chop_finished', 'portion_started', 'portion_finished'))]
            if a:
                note.append('latest: ' + str(et(a[-1])) + ' ' + str(who(a[-1])))
    if c == 'family':
        conflict = 'Object held or leased' in detail
        ready = any((et(e) == 'FINISH_IN_PLACE_READY' and e.get('bag') == x and (when(e) <= t) for e in E))
        early = verb == 'DELIVER_READY_BAG' and prior == 'active_bag_slot' and (not ready)
        red = verb == 'SUPPLY_BAG' and prior in ('active_bag_slot', 'entrance') or (verb == 'SUPPLY_ITEM' and prior.startswith('input_slot')) or (verb == 'DELIVER_READY_BAG' and prior == 'entrance')
        if 'slot' in detail.lower() and (not ok):
            note.append('slot constraint')
    if c == 'exercise':
        work = {'barbell': 'DeadliftSet', 'kettlebell': 'GobletSquat', 'dumbbell': 'ArmCurl', 'hand_towel': 'TowelWipe', 'water_bottle': 'DrinkWater'}.get(x)
        done = any((et(e) == 'human_whole_work_completed' and e.get('work') == work and (when(e) <= t) for e in E))
        red = verb == 'SUPPLY_ITEM' and (done or prior == 'SUPPLY_ITEM') or (verb == 'RETURN_ITEM' and prior == 'RETURN_ITEM')
        early = verb == 'RETURN_ITEM' and (not done) and (prior == 'SUPPLY_ITEM')
        conflict = 'reserved or held' in detail.lower() or 'still owns the item' in detail.lower()
        red = red or detail in ('Item already staged', 'Item already at its return support', 'Used towel is not a clean supply')
        if early:
            note.append('before ' + str(work) + ' finished')
    if c == 'workspace':
        red = bool(prior and prior == words[-1])
        conflict = not red and any((et(e) == 'transport_claim' and who(e) == 'human' and (obj(e) == x) and (when(e) <= t) for e in E))
        if conflict:
            note.append('held' if any((et(e) == 'grasp_ACK' and who(e) == 'human' and (obj(e) == x) and (when(e) <= t) for e in E)) else 'reserved only')
    if c == 'hygiene':
        conflict = 'held or claimed' in detail.lower()
        red = 'Worn garment' in detail or 'Resident tools stay' in detail or (verb == 'SUPPLY_ITEM' and prior in ('basin_towel_stage', 'chair_clothes_stage'))
        if 'Resident tools' in detail:
            note.append('resident item, delivery not needed')
        if x == 'face_towel' and verb == 'RETURN_ITEM':
            early = any((et(e) == 'native_use_release' and obj(e) == x and (when(e) > t) for e in E))
            red = bool(prior and prior != 'basin_towel_stage')
    if red:
        note.append('prior delivery: ' + prior if prior else 'supply no longer needed')
    return (bool(red), bool(early), bool(conflict), ' | '.join(note))
