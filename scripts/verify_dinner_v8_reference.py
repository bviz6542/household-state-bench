"""JSON-only V8 scripted-reference checks; no video decode, model or native run."""
import argparse
import json
from pathlib import Path
import runpy

_base = runpy.run_path(str(Path(__file__).with_name('verify_dinner_v7_reference.py')))
num, close, exact, all_true, dist = (_base[k] for k in ('num', 'close', 'exact', 'all_true', 'dist'))
FOODS, SETTINGS = _base['FOODS'], _base['SETTINGS']
BOWLS, TOOLS = ('soup_bowl_1', 'soup_bowl_2'), ('kitchen_knife', 'cutting_board')
MISSION = 'Prepare dinner for two and tidy the work area. Put two bowls of soup and the tableware on the dining table.'

def need(condition, message):
    if not condition: raise ValueError(message)

def qualified_portion_interval(rows, events, key):
    starts, finishes, rests = ([r for r in rows if r['boundary']==kind] for kind in ('started','finished','uncredited_initial_rest'))
    need(len(starts)==len(finishes)==1 and len(rests)<=1, 'One native start/finish and at most one private initial-rest record required')
    start, end = num(starts[0]['native_time_seconds']), num(finishes[0]['native_time_seconds'])
    qualified, excluded = start, 0.
    if rests:
        rest=rests[0]; a=rest['audit']; elapsed=num(rest['native_time_seconds'])-start
        need(0<elapsed<=.25 and close(elapsed,a['motion_sample_dt_seconds']) and num(a['right_hand_delta_m'])==0.
             and a['stage']=='dip' and a['cycle_index']==0 and a['portion_motion_valid'] is False
             and all(a[k] is True for k in ('geometry_and_grasp_valid','dip_geometric','ladle_grasped','native_clock_matches_sample')),
             'Only the first positive-time geometry-valid zero-movement dip may be uncredited')
        need(a['serving_bowl_native_id']==starts[0]['audit']['serving_bowl_native_id']
             and a['ladle_native_id']==starts[0]['audit']['ladle_native_id'] and close(a['native_time_seconds'],rest['native_time_seconds']), 'Initial rest native identity/clock mismatch')
        need(not any(start<num(r['native_time_seconds'])<num(rest['native_time_seconds']) for r in rows), 'Initial rest is not the first positive native observation')
        qualified, excluded = num(rest['native_time_seconds']), elapsed
    need(close(end-qualified,12.), 'Actual qualified native portion interval must remain twelve seconds')
    began, ended = ([e for e in events if e['type']==kind and e.get('object_id')==key] for kind in ('portion_started','portion_finished'))
    need(len(began)==len(ended)==1 and close(began[0]['duration_seconds'],12.), 'Matching workflow portion boundaries required')
    first,last=num(began[0]['time_seconds']),num(ended[0]['time_seconds'])
    blocked=[num(e['time_seconds']) for e in events if e['type']=='portion_blocked' and e.get('object_id')==key]
    need(all(first<=t<=last for t in blocked), 'Portion reset outside workflow stage')
    reset=max([first]+blocked)
    need(close(last-reset,12.) and close(qualified,reset,.008+1e-9) and close(end,last,.008+1e-9), 'Qualified workflow portion time or 8ms clock binding failed')
    need(all(r['audit']['portion_motion_valid'] is True for r in rows if r['boundary'] in ('working','finished') and num(r['native_time_seconds'])>qualified+1e-6), 'Native motion fails inside qualified portion tail')
    return dict(uncredited_initial_rest_seconds=excluded, initial_rest_credited_as_work_seconds=0., qualified_native_seconds=end-qualified, qualified_workflow_seconds=last-reset)

def audit(directory):
    directory = Path(directory)
    report = dict(status='FAIL', validation_scope='V8_SCRIPTED_REFERENCE_JSON_ONLY', checks={}, errors={}, metrics={},
        model_requests=None, training_steps=None, unverified=dict(video_decode='SEPARATE_REQUIRED', pixel_readability='OPERATOR_REVIEW_REQUIRED',
        pixel_text_OCR='NOT_RUN_METADATA_WHITELIST_ONLY', every_frame_motion='NOT_CLAIMED_SPARSE_AUDITS', shared_capabilities='RUNTIME_SOURCE_AND_TESTS_NOT_CERTIFIED_BY_ONE_TRACE', physics='KINEMATIC_NO_FLUID_CONTACT_OR_LEARNED_POLICY_CLAIM'))
    report['clock_contract'] = dict(native_to_nominal_tolerance_seconds=.008, native_frame_dt_bounds_seconds=[.09,.11], phase_duration_tolerance_seconds=1e-6, basis='Fixed 8ms native physics quantum; stored clocks remain unchanged')
    names = ('result.json', 'events.json', 'terminal_native_evidence.json', 'execution_freeze.json', 'ingredient_membership.json',
             'stirring_audit.json', 'portion_motion_audit.json', 'bowl_visual_audit.json', 'owned_cleanup.json', 'frame_metadata.jsonl')
    data = {}
    for name in names:
        try:
            raw = (directory/name).read_text(encoding='utf-8')
            data[name] = [json.loads(s) for s in raw.splitlines()] if name.endswith('jsonl') else json.loads(raw)
        except (OSError, ValueError) as error: report['errors'][name] = str(error)
    report['checks']['required_full_reference_files'] = len(data) == len(names)
    if len(data) != len(names): return report
    result, events, terminal, freeze, members, stir, portion, visuals, cleanup, frames = (data[k] for k in names)
    state, ids, bowl_ids, tool_ids = result['workflow'], terminal['native_object_ids'], terminal['bowl_native_object_ids'], terminal['cleanup_native_object_ids']
    def check(name, operation):
        try: operation(); report['checks'][name] = True
        except (OSError, KeyError, IndexError, TypeError, ValueError, OverflowError) as error:
            report['checks'][name] = False; report['errors'][name] = str(error)
    def transport(key, destination):
        native_id = dict(ids, **bowl_ids, **tool_ids)[key]
        for i, request in enumerate(events):
            if request['type'] != 'transport_requested' or request.get('object_id') != key or request.get('destination') != destination: continue
            end = next((j for j in range(i+1, len(events)) if events[j]['type'] == 'transport_finished' and events[j].get('transport_id') == request['transport_id'] and events[j].get('succeeded') is True), None)
            if end is None: continue
            uid = {'human': 1, 'robot': 0}[request['actor']]
            rows = [e for e in events[i+1:end] if e['type'] in ('native_grasp', 'native_release') and e.get('native_id') == native_id and e.get('actor_uid') == uid]
            if len(rows) == 2 and rows[0]['type'] == 'native_grasp' and rows[1]['type'] == 'native_release' and rows[1]['destination'] == destination: return dict(actor=request['actor'],request_index=i,finish_index=end)
        return None
    def scope_terminal():
        need(result['scenario_id'] == freeze['scenario'] == stir['scenario_id'] == portion['scenario_id'] == 'dinner_preparation_v8', 'V8 identity required')
        need(result['mode'] == 'scripted_kinematic_native_reference_not_VLM_or_RL' and freeze['robot_controller'] == 'scripted_reference' and freeze['setup_only'] is False, 'Full scripted reference required')
        need(all(type(v) is int and v == 0 for v in (freeze['model_requests'], freeze['training_steps'], stir['model_requests'], portion['model_requests'])) and freeze['physical_gpu'] == 0, 'Zero model/training and physical GPU0 required')
        need(set(ids) == set(FOODS+SETTINGS+('meal_pot',)) and set(bowl_ids) == set(BOWLS) and set(tool_ids) == set(TOOLS) and len(set(list(ids.values())+list(bowl_ids.values())+list(tool_ids.values()))) == 17, 'Separate actual 13+2+2 IDs required')
        need(result['success'] is True and result['status'] == 'complete' and state['success'] is True and terminal['observed'] is True, 'Reference incomplete')
        need(all_true(terminal['dining_support'], SETTINGS+BOWLS) and all_true(terminal['dining_unheld'], SETTINGS+BOWLS) and result['final_native_on_dining_table'] == terminal['dining_support'], 'Nine current native dining supports required')
        need(exact(state['filled_bowls'], BOWLS) and exact(terminal['filled_bowl_ids'], BOWLS) and state['bowl_native_object_ids'] == bowl_ids and state['locations']['meal_pot'] == 'pot', 'Filled bowl/current stove state mismatch')
        need(terminal['same_pot_id_verified'] is True and terminal['pot_on_stove_verified'] is True and terminal['pot_native_object_id'] == ids['meal_pot'], 'Same pot not natively on stove')
        need(not any(e.get('object_id') == 'meal_pot' and e['type'] in ('transport_requested', 'transport_finished', 'native_grasp', 'native_release') for e in events), 'Pot was transported')
        need(all_true(terminal['cleanup_support'], TOOLS) and all_true(terminal['cleanup_unheld'], TOOLS) and exact(state['cleanup_done'], TOOLS), 'Native cleanup incomplete')
        for key in BOWLS:
            v = visuals[key]; need(v['bowl_native_id'] == bowl_ids[key] and v['fill_fraction'] == 1. and v['liquid_geometry_inside_visual_bowl'] is True and num(v['liquid_attached_transform_error_m']) <= 1e-5, 'Filled visual not attached inside same bowl')
        report.update(model_requests=0, training_steps=0, seed=freeze['seed'])
    def food_stir():
        for name in ('washed', 'chopped', 'added', 'stirred_after_add'): need(exact(state[name], FOODS), 'Incomplete '+name)
        need(set(members) == set(FOODS) and all(members[k]['native_id'] == ids[k] and members[k]['pot_native_id'] == ids['meal_pot'] and members[k]['actual_release_at_pot'] is True for k in FOODS), 'Native food membership mismatch')
        for kind in ('wash_finished', 'chop_finished', 'stir_started', 'stir_finished'): need(exact([e['object_id'] for e in events if e['type'] == kind], FOODS), 'Five '+kind+' required')
        records = stir['records']
        for stage, key in [('per_add', k) for k in FOODS]+[('final_cook', None)]:
            rows = [r for r in records if (r['stage'], r['object_id']) == (stage, key)]
            need(len(rows) >= 3 and rows[0]['boundary'] == 'started' and rows[-1]['boundary'] == 'finished' and all(r['boundary'] == 'working' for r in rows[1:-1]), 'Missing native stir phase')
            need(close(num(rows[-1]['native_time_seconds'])-num(rows[0]['native_time_seconds']), 4. if key else 25.), 'Actual native stir duration failed')
            for row in rows[1:]:
                a = row['audit']; need(all(a[k] is True for k in ('ladle_grasped', 'stir_motion_valid', 'liquid_contact_valid', 'actual_drawable_frames_match_binding', 'native_clock_matches_sample')) and .98 <= num(a['bowl_submerged_fraction']) <= 1. and .03 <= num(a['center_depth_below_surface_m']) <= .075, 'Actual rendered-liquid stirring evidence failed')
        need(close(state['cook_elapsed_seconds'], 25.) and close(freeze['timings']['cook'], 25.), 'Separate qualified final cook must be 25 seconds')
    def portions_and_shared_actual_transports():
        records, owners, intervals = portion['records'], {}, {}
        need(portion['bowl_native_ids'] == bowl_ids, 'Portion bowl IDs differ')
        for key in BOWLS:
            rows = [r for r in records if r['object_id'] == key]; finishes = [r for r in rows if r['boundary'] == 'finished']; starts = [r for r in rows if r['boundary'] == 'started']
            intervals[key] = qualified_portion_interval(rows,events,key)
            end = finishes[0]; p, a = end['proof'], end['audit']
            need(p['object_id'] == key and p['native_object_id'] == bowl_ids[key] and p['ladle_native_object_id'] == result['ladle_native_id'] and p['pot_native_object_id'] == ids['meal_pot'] and p['actor'] == 'human', 'Portion native identities differ')
            need(all(p[k] is True for k in ('same_id_verified', 'pot_on_stove', 'ingredients_retained', 'bowl_supported', 'bowl_released', 'at_station', 'portion_motion_verified', 'native_fill_observed', 'ladle_released', 'hands_free')) and p['native_dip_count'] == p['native_pour_count'] == 2, 'Actual fill commit/two dips/pours missing')
            need(a['portion_motion_valid'] is True and a['ladle_grasped'] is True and a['human_ee_index'] == 1 and a['grasped_native_id'] == result['ladle_native_id'] and a['native_clock_matches_sample'] is True and 0 <= num(a['right_hand_grip_distance_m']) < .025, 'Final actual native palm/ladle motion failed')
            crosses = a['crossing_events']; need([(e['kind'], e['cycle']) for e in crosses] == [('scoop',0),('pour',0),('scoop',1),('pour',1)], 'Two real geometric cycle crossings required')
            need(all(num(starts[0]['native_time_seconds']) <= num(e['native_time_seconds']) <= num(end['native_time_seconds']) for e in crosses) and all(num(x['native_time_seconds']) <= num(y['native_time_seconds']) for x,y in zip(crosses,crosses[1:])), 'Crossing events out of native stage/order')
            pours = [r for r in rows if r['boundary'] == 'native_pour']; need([r['bowl_visual']['fill_fraction'] for r in pours] == [.5,1.], 'Fill must commit half then full exactly once')
            for cycle, poured in enumerate(pours):
                sample = poured['audit']; event = next(e for e in crosses if e['kind'] == 'pour' and e['cycle'] == cycle)
                need(sample['pour_geometric'] is True and sample['geometry_and_grasp_valid'] is True and num(poured['native_time_seconds']) >= num(event['native_time_seconds']) and num(poured['native_time_seconds']) < num(end['native_time_seconds']), 'Fill precedes actual geometric pour or follows finish')
                need(any(r['audit']['cycle_index'] == cycle and r['audit']['dip_geometric'] is True and r['audit']['liquid_contact_valid'] is True for r in rows), 'No measured native dip geometry for cycle')
            move = transport(key,'dining_table'); completed = [i for i,e in enumerate(events) if e['type']=='portion_finished' and e.get('object_id')==key]
            need(move is not None and len(completed)==1 and move['request_index'] > completed[0], 'Same-ID filled bowl delivery absent or requested before native fill commit')
            owners[key] = move['actor']
        cooked = next(i for i,e in enumerate(events) if e['type']=='meal_ready')
        for key in TOOLS:
            move = transport(key,'sink'); need(move is not None and move['request_index'] > cooked, 'Same-ID postcook cleanup grasp/release absent'); owners[key] = move['actor']
        report['metrics'].update(observed_transport_actors=owners, qualified_portion_intervals=intervals)
    def cleanup_frames():
        need(all_true(terminal['hands_free'], ('human','robot')) and all_true(terminal['containers_closed'], ('fridge','storage')) and terminal['native_jobs_empty'] is True and terminal['container_claims_empty'] is True and state['portioning_bowl'] is None, 'Open containers/held tools/pending jobs')
        need(cleanup['owned_environment_closed'] is True and cleanup['physical_gpu'] == 0 and cleanup['pid'] == freeze['pid'] and cleanup['signals_to_other_processes'] == 0, 'Owned cleanup failed')
        v, n = result['video'], result['video']['simulation_frames']
        need(type(n) is int and n > 0 and v['continuous'] is True and v['cuts'] == 0 and close(v['fps'],10.) and close(v['speed_multiplier'],1.) and v['initial_frames'] == 1 and v['final_hold_frames'] == 30 and len(frames) == result['frames'] == n+31, 'Video metadata/count contract failed')
        need([f['frame_id'] for f in frames] == list(range(len(frames))) and [f['tick'] for f in frames[:n+1]] == list(range(n+1)) and all(f['final_hold'] is False for f in frames[:n+1]) and all(f['final_hold'] is True and f['tick'] == n for f in frames[n+1:]), 'Native frame sequence discontinuous')
        times = [num(f['native_time_seconds']) for f in frames]; need(close(times[0],0.) and close(times[-1],result['world_time_seconds']) and close(times[n],n/10.,.008+1e-9) and all(.09 <= b-a <= .11 for a,b in zip(times[:n],times[1:n+1])) and all(close(t,times[n]) for t in times[n+1:]), 'Native clock exceeds 8 ms physics quantization')
        report['metrics'].update(metadata_frames=len(frames), native_seconds=times[n], encoded_frames='NOT_DECODED')
    def public_whitelist():
        actions = ['SUPPLY_INGREDIENT '+k for k in FOODS]+['PLACE_SETTING '+k for k in SETTINGS]+['DELIVER_FILLED_BOWL '+k for k in BOWLS]+['CLEAR_USED_TOOL '+k for k in TOOLS]+['WAIT']
        allowed = {'schema','tick','native_time_seconds','frame_id','public_goal','action_candidates','selected_image_order','native_policy_source_views','dynamic_text','task_status_text_provided','contains_demo_overlay','model_queries','observation'}
        for name in ('initial','before_portion_1','after_portion_1','before_portion_2','after_portion_2'):
            folder = directory/'public_input_samples'/name; p = json.loads((folder/'metadata.json').read_text(encoding='utf-8')); o = p['observation']; c = o['composite']
            need(set(p) == allowed and p['schema'] == 'dinner_v8_visual_only_input_sample_v1' and p['public_goal'] == MISSION and p['action_candidates'] == actions and p['selected_image_order'] == ['bird','human','robot'] and p['native_policy_source_views'] == 4, 'Unknown public text/action/view contract')
            need(p['dynamic_text'] == [] and p['task_status_text_provided'] is False and p['contains_demo_overlay'] is False and p['model_queries'] == 0 and o['dynamic_state_text'] is False and c['progress_or_readiness_drawn'] is False and c['dynamic_text'] is False, 'Dynamic task GT text supplied')
            need(o['total_proposed_model_images'] == 3 and o['total_policy_source_views'] == 4 and frames[p['frame_id']]['tick'] == p['tick'] and close(frames[p['frame_id']]['native_time_seconds'],p['native_time_seconds']), 'Public sample native instant mismatch')
            for view in ('bird','human','robot','source_global_bird','source_kitchen'):
                with (folder/(view+'.png')).open('rb') as stream: need(stream.read(8) == b'\x89PNG\r\n\x1a\n','Missing PNG source')
        need(all(f['captions'] == [MISSION] and f['human_action'] == f['robot_action'] == '' and f['task_status_text_provided'] is False for f in frames), 'Frame text exceeds static mission whitelist')
        report['metrics'].update(public_samples=5, static_actions=17, proposed_images=3, native_policy_source_views=4)
    for name, operation in (('scope_same_ids_pot_stove_dining9',scope_terminal),('five_foods_and_native_stirs',food_stir),('actual_two_cycle_portions_and_transports',portions_and_shared_actual_transports),('cleanup_continuity',cleanup_frames),('public_static_whitelist',public_whitelist)): check(name,operation)
    report.update(status='PASS' if all(report['checks'].values()) else 'FAIL',check_count=len(report['checks'])); return report

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--out',required=True); parser.add_argument('--receipt-name',default='independent_v8_json_audit.json'); args=parser.parse_args()
    if not args.receipt_name.endswith('.json') or Path(args.receipt_name).name != args.receipt_name or any(c in args.receipt_name for c in ('/','\\',':')): parser.error('New JSON basename required')
    destination=Path(args.out)/args.receipt_name
    if destination.exists(): raise FileExistsError('Preserve prior receipt; choose a new --receipt-name')
    try: report=audit(args.out)
    except (OSError,KeyError,IndexError,TypeError,ValueError,OverflowError) as error: report=dict(status='FAIL',validation_scope='V8_SCRIPTED_REFERENCE_JSON_ONLY',error=repr(error))
    with destination.open('x',encoding='utf-8') as stream: json.dump(report,stream,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2,allow_nan=False))
    if report['status'] != 'PASS': raise SystemExit(1)

if __name__ == '__main__': main()
