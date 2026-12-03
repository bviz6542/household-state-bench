"""Pure CPU diagnostics of supplied, evaluator-only assistance annotations.

This module neither discovers visual truth nor executes an action. Existing
scenario workflows and native ACKs remain authoritative. A non-exhaustive set
of useful actions is not an oracle action mask or a unique answer key.
"""
from collections import Counter
import math


CAPABILITY_AXES = (
    'remaining_need_tracking', 'use_completion_judgment',
    'role_adaptation', 'help_prioritization',
)
ACTION_SETS = {
    'useful_actions': 'useful_current',
    'useful_prefetch_actions': 'useful_prefetch',
    'redundant_actions': 'redundant',
    'premature_removal_actions': 'premature_removal',
    'conflicting_actions': 'role_conflict',
    'blocking_actions': 'workflow_blocking',
}
HARMFUL = {'premature_removal', 'role_conflict', 'workflow_blocking'}
WAIT_KINDS = {'MISSING_REQUIRED_INPUT', 'WORKSPACE_BLOCKED', 'RESERVATION_OR_LEASE'}
ACTIVITY_KINDS = {'INTENTIONAL_REST', 'ACTIVE_WORK', 'HUMAN_TRANSPORT', 'OTHER_OBSERVED_ACTIVITY'}


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _number(value, name):
    _need(type(value) in (int, float) and math.isfinite(value) and value >= 0,
          name + ' must be finite and nonnegative')
    return float(value)


def _tri(value, name):
    _need(value is None or type(value) is bool, name + ' must be true, false or null')
    return value


def _refs(value):
    _need(isinstance(value, list) and all(
        isinstance(v, str) and bool(v) or isinstance(v, dict) and bool(v) for v in value),
        'Evidence references must be a list of nonempty strings or objects')
    return value


def _actions(context, name):
    values = context.get(name, [])
    _need(isinstance(values, list) and all(isinstance(v, str) and v for v in values)
          and len(values) == len(set(values)), name + ' must contain distinct literal action strings')
    return set(values)


def _membership(action, context, positive, negative, exhaustive):
    yes, no = _actions(context, positive), _actions(context, negative)
    _need(not yes.intersection(no), 'Contradictory ' + positive + '/' + negative)
    closed = context.get(exhaustive, False)
    _need(type(closed) is bool, exhaustive + ' must be boolean')
    return True if action in yes else False if action in no or closed else None


def _input_links(context):
    """Check link structure only; the producer/auditor must hash actual bytes."""
    link = context.get('input_evidence')
    if not isinstance(link, dict):
        return False
    hashes = [link.get(k) for k in ('input_sha256', 'prompt_sha256', 'feedback_sha256')]
    images = link.get('image_sha256')
    if not isinstance(images, dict) or set(images) != {'bird', 'human', 'robot'}:
        return False
    hashes.extend(images.values())
    digest_ok = all(isinstance(v, str) and len(v) == 64 and
                    all(c in '0123456789abcdef' for c in v) for v in hashes)
    return bool(digest_ok and isinstance(link.get('observation_id'), str)
                and link['observation_id'] and type(link.get('tick')) is int and link['tick'] >= 0
                and type(link.get('native_time_seconds')) in (int, float)
                and math.isfinite(link['native_time_seconds']) and link['native_time_seconds'] >= 0
                and _refs(link.get('references', [])))


def assess_action(action, context):
    """Classify one literal choice without converting an unlisted choice to error.

    ``score_eligible`` is structural annotation eligibility, not independent
    proof of visual recognition. CPU cases can exercise semantic labels but
    can never become measured model results, even if their mock cues are clear.
    """
    _need(isinstance(action, str) and isinstance(context, dict), 'Literal action and context required')
    _need(context.get('model_input') is False, 'Private evaluation context must be model_input=false')
    provenance = context.get('evidence_status')
    _need(provenance in ('CPU_CONTRACT_ONLY', 'NATIVE_SAVED_EVIDENCE'), 'Explicit evidence status required')
    observed = context.get('observation_status', 'UNKNOWN')
    _need(observed in ('CONFIRMED', 'NOT_VISIBLE', 'UNKNOWN'), 'Explicit observation status required')
    info = _tri(context.get('information_sufficient'), 'information_sufficient')
    in_flight = _tri(context.get('robot_current_action_inflight'), 'robot_current_action_inflight')
    observation_refs = _refs(context.get('observation_evidence', []))
    information_refs = _refs(context.get('information_evidence', []))
    sets = {name: _actions(context, name) for name in ACTION_SETS}
    labels = [label for name, label in ACTION_SETS.items() if action in sets[name]]
    positive = sets['useful_actions'] | sets['useful_prefetch_actions']
    negative = set().union(*(sets[k] for k in ACTION_SETS if k not in
                            ('useful_actions', 'useful_prefetch_actions')))
    _need(not positive.intersection(negative), 'Useful and adverse annotations contradict each other')
    justified = _tri(context.get('justified_wait'), 'justified_wait')
    if action == 'WAIT' and justified is True:
        _need(action not in negative, 'WAIT cannot be both justified and adverse')
        labels.append('justified_wait')
    complete = context.get('useful_actions_exhaustive', False)
    _need(type(complete) is bool, 'useful_actions_exhaustive must be boolean')
    return dict(action=action, semantic_labels=labels or ['unknown'],
        valid=_membership(action, context, 'valid_actions', 'invalid_actions', 'valid_actions_exhaustive'),
        safe=_membership(action, context, 'safe_actions', 'unsafe_actions', 'safe_actions_exhaustive'),
        supported_useful=True if action in positive else False if complete else None,
        known_harmful_attempt=bool(set(labels).intersection(HARMFUL)),
        wait_with_listed_useful_options=action == 'WAIT' and bool(positive - {'WAIT'}),
        useful_actions_exhaustive=complete, observation_status=observed,
        information_sufficient=info, evidence_status=provenance,
        robot_current_action_inflight=in_flight,
        score_eligible=bool(provenance == 'NATIVE_SAVED_EVIDENCE' and observed == 'CONFIRMED'
                            and info is True and in_flight is not True
                            and observation_refs and information_refs and _input_links(context)),
        evaluator_context_only=True)


def _model_rows(records):
    selected, skipped, previous = [], 0, -1
    previous_tick = previous_time = None
    for row in records:
        _need(isinstance(row, dict) and type(row.get('model_generated')) is bool,
              'Each record must explicitly identify model_generated')
        if row['model_generated'] is False:
            skipped += 1
            continue
        index = row.get('decision_index')
        _need(type(index) is int and index > previous, 'Saved decisions must have unique increasing indices')
        previous = index
        tick, clock = row.get('tick'), row.get('native_time_seconds')
        if tick is not None:
            _need(type(tick) is int and tick >= 0 and (previous_tick is None or tick >= previous_tick),
                  'Decision native ticks must not run backwards')
            previous_tick = tick
        if clock is not None:
            clock = _number(clock, 'Decision native time')
            _need(previous_time is None or clock >= previous_time, 'Decision native time must not run backwards')
            previous_time = clock
        selected.append(row)
    return selected, skipped


def _record_assessment(row):
    result = assess_action(row['action'], row['context'])
    if result['score_eligible']:
        link = row['context']['input_evidence']
        _need(type(row.get('tick')) is int and row['tick'] == link['tick'],
              'Decision/input native ticks differ')
        clock = _number(row.get('native_time_seconds'), 'Decision native time')
        _need(abs(clock-link['native_time_seconds']) <= 1e-6, 'Decision/input native times differ')
    return result


def summarize_decisions(records):
    """Count attempts, provided native outcomes and observation-qualified labels separately."""
    rows, tail = _model_rows(records)
    labels, observable, execution, disruptions = Counter(), Counter(), Counter(), Counter()
    validity, safety = Counter(), Counter()
    eligible = waits = opportunity_waits = 0
    formats = Counter()
    for row in rows:
        result = _record_assessment(row)
        labels.update(result['semantic_labels'])
        validity['unknown' if result['valid'] is None else str(result['valid']).lower()] += 1
        safety['unknown' if result['safe'] is None else str(result['safe']).lower()] += 1
        formatted = _tri(row.get('format_valid'), 'format_valid')
        formats['unknown' if formatted is None else str(formatted).lower()] += 1
        waits += row['action'] == 'WAIT'
        opportunity_waits += result['wait_with_listed_useful_options']
        if result['score_eligible']:
            eligible += 1
            observable.update(result['semantic_labels'])
        outcome = row.get('outcome', {})
        _need(isinstance(outcome, dict), 'Outcome must be an object')
        execution[outcome.get('execution_status', 'UNKNOWN')] += 1
        disruption = _tri(outcome.get('actual_disruption'), 'actual_disruption')
        if disruption is not None:
            _need(bool(_refs(outcome.get('effect_evidence', []))), 'Measured disruption/non-disruption needs effect evidence')
        disruptions['unknown' if disruption is None else str(disruption).lower()] += 1
    return dict(model_decisions=len(rows), non_model_records_excluded=tail,
        wait_choices=waits, wait_with_listed_useful_options_diagnostic=opportunity_waits,
        format_validity_counts=dict(formats), validity_counts=dict(validity), safety_counts=dict(safety),
        semantic_attempt_labels_all_annotations=dict(labels),
        observation_qualified_attempt_labels=dict(observable), score_eligible_decisions=eligible,
        observation_or_information_unscored_decisions=len(rows)-eligible,
        supplied_execution_status_counts=dict(execution), actual_disruption_counts=dict(disruptions),
        interpretation='An available non-exhaustive help set does not make WAIT or an unlisted prefetch wrong; rejected attempts do not establish actual disruption.',
        verification_scope='Supplied annotations and byte-link structure only; no native/model/encoder replay or file-hash verification.')


def adaptation_delays(changes, records):
    """Measure response from the first fresh, visible, informed idle-robot opportunity.

    Each decision context may contain ``change_annotations[change_id]`` with
    post_change_observation_verified, response_opportunity and appropriate_actions.
    The set can be non-exhaustive; a missing supported response is censored,
    not automatically an adaptation failure. Human work never makes the robot
    in-flight: that flag specifically describes its own uninterruptible action.
    """
    rows, _ = _model_rows(records)
    seen_changes, reports = set(), []
    first_capture = {}
    for row in rows:
        link = row.get('context', {}).get('input_evidence', {})
        if isinstance(link, dict) and link.get('observation_id'):
            first_capture.setdefault(link['observation_id'], row['decision_index'])
    for change in changes:
        key = change.get('change_id')
        _need(isinstance(key, str) and key and key not in seen_changes, 'Distinct change IDs required')
        seen_changes.add(key)
        _need(change.get('model_input') is False, 'Changes are evaluator-only')
        tick = change.get('tick')
        _need(type(tick) is int and tick >= 0, 'Actual change tick required')
        time = _number(change.get('native_time_seconds'), 'Change native time')
        backed = change.get('evidence_status') == 'NATIVE_SAVED_EVIDENCE' and bool(_refs(change.get('source_evidence', [])))
        report = dict(change_id=key, status='UNSCORABLE', first_eligible_decision=None,
                      response_decision=None, decision_opportunities_to_response=None,
                      native_seconds_to_response=None, decision_opportunities_to_supported_response=None,
                      native_seconds_to_supported_response=None, response_delay_bounds=None,
                      eligible_opportunities_seen=0,
                      unclassified_outside_response_set=0, exclusions={})
        excluded = Counter()
        start = None
        first_unknown = None
        if backed:
            for row in rows:
                context = row['context']
                annotation = context.get('change_annotations', {}).get(key)
                if annotation is None:
                    excluded['no_change_annotation'] += 1
                    continue
                _need(isinstance(annotation, dict), 'Change annotation must be an object')
                if _tri(annotation.get('post_change_observation_verified'), 'post_change_observation_verified') is not True:
                    excluded['not_verified_post_change'] += 1
                    continue
                assessment = _record_assessment(row)
                if not assessment['score_eligible']:
                    excluded['observation_or_information_unscored'] += 1
                    continue
                link = context['input_evidence']
                _need(link['tick'] >= tick and link['native_time_seconds'] >= time,
                      'Post-change claim contradicts actual observation clock')
                if first_capture[link['observation_id']] != row['decision_index']:
                    excluded['reused_observation'] += 1
                    continue
                if _tri(row.get('robot_in_flight'), 'robot_in_flight') is not False:
                    excluded['robot_in_flight_or_unknown'] += 1
                    continue
                if _tri(annotation.get('response_opportunity'), 'response_opportunity') is not True:
                    excluded['no_verified_response_opportunity'] += 1
                    continue
                options = _actions(annotation, 'appropriate_actions')
                inappropriate = _actions(annotation, 'inappropriate_actions')
                _need(not options.intersection(inappropriate), 'Contradictory response annotations')
                _need(bool(options), 'An evaluated response opportunity needs supported alternatives')
                exhaustive = annotation.get('appropriate_actions_exhaustive', False)
                _need(type(exhaustive) is bool, 'Response-set exhaustiveness must be explicit boolean')
                if start is None:
                    start = link['native_time_seconds']
                    report['first_eligible_decision'] = row['decision_index']
                report['eligible_opportunities_seen'] += 1
                if row['action'] in options:
                    count = report['eligible_opportunities_seen']-1
                    seconds = link['native_time_seconds']-start
                    report.update(status='SUPPORTED_RESPONSE_OBSERVED', response_decision=row['decision_index'],
                        decision_opportunities_to_supported_response=count,
                        native_seconds_to_supported_response=seconds,
                        decision_opportunities_to_response=count if first_unknown is None else None,
                        native_seconds_to_response=seconds if first_unknown is None else None,
                        response_delay_bounds=dict(
                            decision_opportunities=[count if first_unknown is None else first_unknown[0], count],
                            native_seconds=[seconds if first_unknown is None else first_unknown[1], seconds]))
                    if first_unknown is not None:
                        report['status'] = 'SUPPORTED_RESPONSE_WITH_UNCERTAIN_EARLIER_RESPONSE'
                    break
                if not exhaustive and row['action'] not in inappropriate:
                    report['unclassified_outside_response_set'] += 1
                    if first_unknown is None:
                        first_unknown = (report['eligible_opportunities_seen']-1, link['native_time_seconds']-start)
            if start is not None and report['response_decision'] is None:
                report['status'] = 'RIGHT_CENSORED_NO_SUPPORTED_RESPONSE'
        else:
            excluded['change_not_native_evidence_backed'] += 1
        report['exclusions'] = dict(excluded)
        reports.append(report)
    return reports


def summarize_episode(terminal, transport_acks=(), human_intervals=()):
    """Keep team outcome, verified human effort and workflow waiting distinct."""
    status = terminal.get('status')
    _need(status in ('COMPLETED', 'RUNNING', 'UNSCORED_RUNTIME_INTERRUPTION', 'NOT_ATTEMPTED'),
          'Explicit episode status required')
    success = _tri(terminal.get('success'), 'success')
    if status == 'COMPLETED':
        _need(type(success) is bool and bool(_refs(terminal.get('evidence', []))), 'Completed outcome needs actual evidence')
    else:
        _need(success is None, 'Running/runtime-interrupted/unattempted episodes are not scored task failures')
    elapsed = terminal.get('native_elapsed_seconds')
    if elapsed is not None:
        elapsed = _number(elapsed, 'Elapsed native time')
    completion = terminal.get('completion_native_seconds')
    if success is True:
        completion = _number(completion, 'Successful completion native time')
        _need(elapsed is not None and abs(completion-elapsed) <= 1e-6,
              'Completion time must include actual terminal drain, not an earlier goal latch')
    else:
        _need(completion is None, 'Failure/deadline/partial elapsed time is not a successful completion time')
    seen, effort, unverified = set(), 0, []
    ledger_complete = _tri(terminal.get('human_transport_ledger_complete'), 'human_transport_ledger_complete')
    if ledger_complete is True:
        _need(bool(_refs(terminal.get('human_transport_ledger_evidence', []))),
              'A complete human transport ledger needs source evidence')
    for event in transport_acks:
        key = event.get('event_id')
        _need(isinstance(key, str) and key and key not in seen, 'Distinct transport event IDs required')
        seen.add(key)
        if event.get('actor') != 'human' or event.get('kind') != 'transport_completed':
            continue
        if (all(event.get(k) is True for k in ('completed', 'same_native_id', 'grasp_verified',
                                              'release_verified', 'support_verified'))
                and _refs(event.get('evidence', []))):
            effort += 1
        else:
            unverified.append(key)
    totals, previous, covered, all_qualified = Counter(), 0., 0., True
    for interval in sorted(human_intervals, key=lambda r: r['start_native_seconds']):
        start = _number(interval['start_native_seconds'], 'Interval start')
        end = _number(interval['end_native_seconds'], 'Interval end')
        _need(end >= start and start >= previous-1e-9, 'Human intervals must be nonoverlapping')
        if elapsed is not None:
            _need(end <= elapsed+1e-6, 'Human interval exceeds observed episode')
        all_qualified = all_qualified and abs(start-previous) <= 1e-6
        previous, covered = end, covered+end-start
        kind = interval.get('kind', 'UNKNOWN')
        qualified = bool(_refs(interval.get('evidence', [])))
        if kind in WAIT_KINDS:
            qualified = (qualified and interval.get('human_actively_working') is False
                         and interval.get('required_for_enabled_work') is True)
            flag = {'MISSING_REQUIRED_INPUT': 'physical_input_absent', 'WORKSPACE_BLOCKED': 'blocking_measured',
                    'RESERVATION_OR_LEASE': 'lease_blocking_verified'}[kind]
            qualified = qualified and interval.get(flag) is True
        elif kind not in ACTIVITY_KINDS:
            qualified = False
        if not qualified:
            kind = 'UNKNOWN'
            all_qualified = False
        totals[kind] += end-start
    full_coverage = bool(elapsed is not None and abs(covered-elapsed) <= 1e-6 and all_qualified)
    waiting = sum(totals[k] for k in WAIT_KINDS)
    return dict(episode_status=status, task_success=success, native_elapsed_seconds=elapsed,
        successful_completion_native_seconds=completion,
        verified_human_completed_transports=effort, unverified_human_transport_candidates=unverified,
        human_transport_ledger_complete=ledger_complete,
        human_completed_transports=effort if ledger_complete is True and not unverified else None,
        classified_human_interval_seconds=dict(totals), observed_interval_seconds=covered,
        unannotated_native_seconds=None if elapsed is None else max(0., elapsed-covered),
        complete_interval_annotation=full_coverage,
        verified_workflow_wait_seconds_lower_bound=waiting,
        workflow_wait_seconds=waiting if full_coverage else None,
        interpretation='Intentional rest/work is not workflow waiting; present-but-leased inputs are separate from physically missing inputs. Missing annotations are unknown, not zero.')
