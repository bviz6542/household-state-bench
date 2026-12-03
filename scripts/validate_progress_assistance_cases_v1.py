"""Validate private CPU case banks and packaging, without loading Habitat or a VLM.

This checks authored contracts. It does not establish visual observability,
matched native states, physical safety, task completion or model performance.
"""
import argparse
import hashlib
import json
from pathlib import Path

from household_state_bench.assistance_evaluation import ACTION_SETS, CAPABILITY_AXES, assess_action


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def strings(value, name):
    require(isinstance(value, list) and all(isinstance(v, str) and v for v in value),
            name + ' must be a list of nonempty strings')
    return value


def declared_information(case):
    """Lossless metadata aliases only; never invent sufficient public evidence."""
    for canonical, alias in (('required_history', 'required_public_history'),
                             ('required_visible_cues', 'required_observable_cues')):
        require(canonical not in case or alias not in case or case[canonical] == case[alias],
                'Contradictory information aliases: ' + canonical)
    history = case.get('required_history', case.get('required_public_history', []))
    cues = case.get('required_visible_cues', case.get('required_observable_cues', []))
    goal = case.get('required_public_goal', [])
    combined = case.get('required_public_information', [])
    result = {'public_goal': strings(goal, 'goal'), 'history': strings(history, 'history'),
              'visible_cues': strings(cues, 'cues'), 'combined_notes': strings(combined, 'combined notes')}
    require(any(result.values()), 'A case must declare public information requirements')
    return result


def unmeasured_metadata(row):
    """Refuse native/result claims in this specifically CPU-only inventory."""
    require(row.get('evidence_status', 'CPU_CONTRACT_ONLY') == 'CPU_CONTRACT_ONLY',
            'Inventory metadata claims non-CPU evidence')
    for key in ('native_ready', 'matched_native_observations'):
        if key in row:
            require(row[key] is False, key + ' must be false in a conceptual bank')
    for key in ('new_native_runs', 'model_runs', 'native_pairs_completed', 'model_evaluations_completed'):
        if key in row:
            require(type(row[key]) is int and row[key] == 0, key + ' must be zero')
    for key in ('native_evidence', 'actual_same_tick_public_input_pairs'):
        if key in row:
            require(row[key] == [], key + ' must be empty')
    if 'measured_results' in row:
        require(row['measured_results'] is None, 'Conceptual results must be null')
    for key in ('native_reference_for_this_profile', 'matched_native_pair_capture',
                'matched_native_pair_status', 'native_capture_status', 'actual_matched_images_status'):
        if key in row:
            require(isinstance(row[key], str) and row[key].startswith('PENDING'), key + ' must be pending')
    if 'actual_model_execution_status' in row:
        require(row['actual_model_execution_status'] == 'NOT_RUN', 'Actual model execution must be NOT_RUN')


def validate_banks(repo):
    repo = Path(repo).resolve()
    index_path = repo / 'benchmark/evaluation/progress_case_index_v1.json'
    index = read(index_path)
    packaged_index = repo / 'src/household_state_bench/data/progress_case_index_v1.json'
    require(index_path.read_bytes() == packaged_index.read_bytes(), 'Packaged index differs')
    require(index.get('model_input') is False and index.get('evidence_status') == 'CPU_CONTRACT_ONLY',
            'Index must stay private and CPU-only')
    require(index.get('new_native_matched_pairs') == 0 and index.get('measured_model_results') is None,
            'This conceptual index cannot claim measured results')
    seen, banks, states, classifications = set(), [], 0, 0
    task_ids = set()
    for entry in index['banks']:
        task_id = entry['task_id']
        require(task_id not in task_ids, 'Duplicate task bank')
        task_ids.add(task_id)
        relative = Path(entry['path'])
        require(not relative.is_absolute() and '..' not in relative.parts, 'Bank path must be relative')
        source = repo / 'benchmark/scenarios' / relative
        packaged = repo / 'src/household_state_bench/data/scenarios' / relative
        require(source.read_bytes() == packaged.read_bytes(), 'Packaged bank differs: ' + task_id)
        bank = read(source)
        require(bank.get('model_input') is False, 'Bank is not evaluator-only')
        unmeasured_metadata(bank)
        require(bank.get('task_id', bank.get('scenario_id', task_id)) == task_id, 'Task ID mismatch')
        cases = bank['cases']
        require(len(cases) == entry['conceptual_pairs'], 'Declared pair count mismatch')
        for case in cases:
            case_id = case['case_id']
            require(isinstance(case_id, str) and case_id and case_id not in seen, 'Duplicate/missing case ID')
            seen.add(case_id)
            unmeasured_metadata(case)
            require(case.get('schema') == 'progress_assistance_case_v1', 'Unknown case schema')
            require(case.get('task_id', task_id) == task_id, 'Case task mismatch')
            require(case.get('model_input') is False and case.get('evidence_status') == 'CPU_CONTRACT_ONLY',
                    'Case must stay private and CPU-only')
            require(case.get('native_evidence') == [] and case.get('measured_results') is None,
                    'Conceptual case contains a native or measured result')
            axes = strings(case.get('capability_axes'), 'capability axes')
            require(axes and set(axes).issubset(CAPABILITY_AXES), 'Unknown capability axis')
            declared_information(case)
            for side in ('before', 'after'):
                state = case[side]
                require(isinstance(state.get('state'), dict), 'Missing semantic state')
                context = state['context']
                require(context.get('evidence_status') == 'CPU_CONTRACT_ONLY' and context.get('model_input') is False,
                        'Context must stay private and CPU-only')
                require(context.get('observation_status') == 'UNKNOWN' and
                        context.get('information_sufficient') is not True,
                        'Conceptual cases have not established information sufficiency')
                require(context.get('observation_evidence', []) == [] and
                        context.get('information_evidence', []) == [] and
                        context.get('input_evidence') is None, 'Synthetic context contains actual evidence')
                actions = {'WAIT'}
                for key in ACTION_SETS:
                    actions.update(strings(context.get(key, []), key))
                for action in sorted(actions):
                    result = assess_action(action, context)
                    require(result['score_eligible'] is False, 'CPU context became model-score eligible')
                    classifications += 1
                states += 1
        banks.append({'task_id': task_id, 'conceptual_pairs': len(cases),
                      'casebank_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                      'packaged_bytes_equal': True})
    require(len(seen) == index['conceptual_pairs'] and states == index['synthetic_states'],
            'Index total mismatch')
    return {'status': 'CPU_CONTRACT_AND_PACKAGING_PASS', 'model_input': False,
            'banks': banks, 'conceptual_pairs': len(seen), 'synthetic_states': states,
            'literal_contract_checks': classifications, 'new_native_matched_pairs': 0,
            'measured_model_results': None,
            'actual_public_information_qualification': 'PENDING_NATIVE_CAPTURE_AND_REVIEW'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out', type=Path, help='Optional fresh CPU receipt; existing files are not overwritten')
    args = parser.parse_args()
    result = validate_banks(args.repo)
    text = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.out:
        with args.out.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(text)
    print(text, end='')


if __name__ == '__main__':
    main()
