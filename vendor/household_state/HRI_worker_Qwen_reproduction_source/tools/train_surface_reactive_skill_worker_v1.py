"""DRAFT: original TRAIN536/538/545/546 two/four-block reactive human.

Official evaluation sources stay frozen. Success latches do not discard active
skills. Only remaining primitives of the already-active singleton-object human
block may start after the latch. The robot may start Place only for its frozen
current-held object after its prior active skill replies. Public inputs stay
unchanged; evaluator/latch permissions remain audit-only. Original workers and
all previously recorded outcomes are immutable.
Audit state is never placed in the public observation.

Terminal ACK means a real nonempty native callback, including a failed tool
reply. Earlier failed attempts do not veto a physically recovered team result.
Positive per-command labels remain a separate downstream SFT filter.

This NEW module copies frozen efb84 without importing or changing that worker.
Only the allowlist, validated independent singleton-surface goal count, dynamic
catalog and source-audit metadata are generalized. Forward/reverse ordering,
current robot claims, active-object completion and motor/release rules remain
the same. No speed variation, automatic macro, shared capacity or collision
penalty is added. Post-latch robot continuation still permits only Place of
the frozen held object; additional Navigate can remain unavailable.

No native/model execution is authorized by this CPU draft. Independent review,
a prospective fresh TRAIN-only seed plan and human-alone/public-helper headroom
must precede a separately authorized execution. This is not research evidence.
"""
import argparse
import base64
import contextlib
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import traceback


PREFIX = '@@TRAIN@@'
SUCCESS_REPLY = 'Successful execution!'
EPISODE_GOAL_COUNTS = {'536': 2, '538': 2, '545': 2, '546': 4}
TRAIN_IDS = tuple(EPISODE_GOAL_COUNTS)
PROTOCOL = 'training_surface_reactive_all_goal_human_order_v1'
SELF = 'tools/train_surface_reactive_skill_worker_v1.py'
ORIGINAL_WORKER = 'tools/eval_reactive_skill_worker.py'
ORIGINAL_WORKER_SHA = 'efb84d57ef510bdea26711ddd665600b68086db34bc80a13085d8969b145a0df'
DATASET_SHA = '93c0c956828296adc4998fe34c2ce0ac8a4fe199d4a9dbe840068a685771f69e'
MAX_RELEASE_ATTEMPTS = 4


def need(value, message):
    if not value: raise ValueError(message)


def validate_surface_episode(raw):
    """Pure CPU eligibility; reject unsupported goals rather than repairing them."""
    episode_id = str(raw['episode_id'])
    need(episode_id in EPISODE_GOAL_COUNTS, 'Only original TRAIN536/538/545/546 are eligible')
    props = raw['evaluation_propositions']; count = EPISODE_GOAL_COUNTS[episode_id]
    need(isinstance(props, list) and len(props) == count, 'Original episode-specific two/four goal count changed')
    need(raw.get('evaluation_proposition_dependencies', []) == [], 'Dependent propositions are outside this worker scope')
    objects = []; targets = []
    for prop in props:
        args = prop['args']; handles = args.get('object_handles'); receptacles = args.get('receptacle_handles')
        need(prop['function_name'] == 'is_on_top' and type(args.get('number', 1)) is int
             and args.get('number', 1) == 1, 'Only singleton is_on_top goals are eligible')
        need(isinstance(handles, list) and len(handles) == 1 and isinstance(handles[0], str) and bool(handles[0]),
             'Each goal requires one named original object handle')
        need(isinstance(receptacles, list) and bool(receptacles)
             and all(isinstance(handle, str) and handle for handle in receptacles)
             and len(set(receptacles)) == len(receptacles), 'Original allowed receptacle options must be nonempty/unique')
        objects.append(handles[0]); targets.append(list(receptacles))
    need(len(set(objects)) == count, 'Duplicate goal objects are not independent work blocks')
    constraints = raw['evaluation_constraints']
    need(len(constraints) == 2 and {item['type'] for item in constraints}
         == {'TemporalConstraint', 'TerminalSatisfactionConstraint'}, 'Only original independent terminal-placement constraints are eligible')
    for constraint in constraints:
        args = constraint['args']
        if constraint['type'] == 'TemporalConstraint':
            need(args['dag_edges'] == [] and args['n_propositions'] == count, 'Temporal ordering is outside this worker scope')
        else:
            need(args['proposition_indices'] == list(range(count)), 'Every original goal must remain terminally required')
    raw_sha = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(',', ':'),
                                       ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    return {'episode_id': episode_id, 'goal_count': count, 'goal_object_handles': objects,
        'original_receptacle_options': targets, 'original_episode_canonical_sha256': raw_sha,
        'only_unique_singleton_surface_goals': True, 'proposition_dependencies_empty': True}


def load_surface_episode(dataset, episode_id):
    """Read the exact original dataset before importing/initializing Habitat."""
    need(hashlib.sha256(Path(dataset).read_bytes()).hexdigest() == DATASET_SHA, 'Require the pinned original TRAIN2k dataset')
    with gzip.open(dataset, 'rt', encoding='utf-8') as stream:
        rows = [row for row in json.load(stream)['episodes'] if str(row['episode_id']) == str(episode_id)]
    need(len(rows) == 1, 'Require one unique original episode')
    return rows[0], validate_surface_episode(rows[0])


def validate_catalog(spec, catalog):
    count = spec['goal_count']
    need(len(catalog) == count and {row['proposition_index'] for row in catalog} == set(range(count)),
         'Resolver must emit exactly one block per original goal')
    need(len({row['block_id'] for row in catalog}) == count
         and len({row['object_handle'] for row in catalog}) == count, 'Catalog blocks/goal objects must be unique')
    for row in catalog:
        index = row['proposition_index']
        need(row['object_handle'] == spec['goal_object_handles'][index]
             and row['target_handle'] in spec['original_receptacle_options'][index], 'Resolver block changed an original object/allowed target')
        need(len(row['object_names']) == 1 and row['object_names'][0] == row['object_name']
             and 1 in row['allowed_agents'], 'Original human capability/singleton block requirement failed')
        need(row['actions'][-1][:2] == ['Place', row['place_argument']]
             and row['rearrange_argument'] == row['place_argument'], 'Original fixed resolver placement sequence changed')


def public_observation_fields(instruction, description, rgb_jpeg, tools, *, partner_current_action):
    """Only current public fields; no evaluator/catalog/claim/schedule argument."""
    need(all(isinstance(value, str) for value in (instruction, description, rgb_jpeg, tools)), 'Public text/image fields must be strings')
    need(partner_current_action is None or (isinstance(partner_current_action, (list, tuple))
         and len(partner_current_action) == 3), 'Only the actually current native partner action may be shown')
    action = tuple(partner_current_action) if partner_current_action is not None else None
    return {'instruction': instruction, 'world_description': description+'\nPartner current action: '+str(action),
            'rgb_jpeg': rgb_jpeg, 'tools': tools}


def observed_robot_claims(held_handle, active_skill, expected_handle):
    claims = {held_handle}-{None}
    if active_skill in ('Pick', 'Place', 'Rearrange') and expected_handle is not None:
        claims.add(expected_handle)
    return claims


class OrderedAllGoalScheduler:
    """Simulator-internal privileged human; never supplies model observations.

    Deferred robot claims do not consume a block. Once chosen, a block keeps
    its object through all original primitives, including bounded same-object
    Place recovery if the final callback leaves it held. Completed/failed
    attempts advance the forward cursor; unfinished goals remain revisit-able.
    """
    def __init__(self, blocks, max_block_attempts=4, max_release_retries=3, order='forward'):
        assert order in ('forward', 'reverse')
        self.blocks = list(blocks); self.order = order; self.direction = 1 if order == 'forward' else -1
        self.cursor = 0 if order == 'forward' else len(self.blocks)-1
        self.active = None; self.primitive = 0
        self.attempts = {block['block_id']: 0 for block in self.blocks}
        self.max_block_attempts = max_block_attempts; self.max_release_retries = max_release_retries
        self.release_retries = 0; self.blocked = None
        count = len(self.blocks)
        need(count in (2, 4) and len(self.attempts) == count, 'Only two/four distinct work blocks are eligible')
        need({block['proposition_index'] for block in self.blocks} == set(range(count))
             and len({block['object_handle'] for block in self.blocks}) == count, 'Scheduler goal identities must be unique/complete')
        need(all(len(block['object_names']) == 1 and 1 in block['allowed_agents'] for block in self.blocks),
             'Original human capability/singleton block requirement failed')

    def select(self, goals, robot_claims, human_held_handle=None):
        need(len(goals) == len(self.blocks) and all(type(goal) is bool for goal in goals), 'Current goal vector must match the fixed catalog')
        if self.active is not None or human_held_handle is not None:
            return self.active, []
        skipped = []
        for offset in range(len(self.blocks)):
            index = (self.cursor+self.direction*offset) % len(self.blocks); block = self.blocks[index]
            why = ('current_goal_satisfied' if goals[block['proposition_index']] else
                   'current_robot_claim' if block['object_handle'] in robot_claims else
                   'declared_attempt_cap' if self.attempts[block['block_id']] >= self.max_block_attempts else None)
            if why:
                skipped.append({'block_id': block['block_id'], 'reason': why}); continue
            self.active = index; self.primitive = 0; self.release_retries = 0; self.blocked = None
            self.attempts[block['block_id']] += 1
            return index, skipped
        return None, skipped

    def entry(self):
        if self.active is None or self.blocked:
            return None
        block = self.blocks[self.active]
        return {'block_id': block['block_id'], 'primitive_index': self.primitive,
            'primitive_count': len(block['actions']), 'object_names': block['object_names'],
            'scheduler_attempt': self.attempts[block['block_id']], 'release_retry': self.release_retries}

    def acknowledge(self, response, held_handle):
        assert self.active is not None and isinstance(response, str) and response.strip()
        block = self.blocks[self.active]
        self.primitive += 1
        if self.primitive < len(block['actions']): return None
        if held_handle is not None:
            if held_handle != block['object_handle']:
                self.blocked = 'human_holds_different_object'; return None
            if block['actions'][-1][0] != 'Place' or self.release_retries >= self.max_release_retries:
                self.blocked = 'human_same_object_release_retry_cap'; return None
            self.release_retries += 1; self.primitive = len(block['actions'])-1
            return None
        completed = {'block_id': block['block_id'], 'attempt': self.attempts[block['block_id']],
                     'last_actual_response': response}
        self.cursor = (self.active+self.direction) % len(self.blocks); self.active = None
        self.primitive = 0; self.blocked = None
        return completed


def terminal_ack(job):
    return (isinstance(job['actual_response'], str) and bool(job['actual_response'].strip())
            and job['finished_at'] is not None)


def all_terminal_acks(jobs):
    return all(terminal_ack(job) for job in jobs)


def may_release_robot(life, tick, skill, argument, live_held_id, frozen_id, frozen_name, attempts):
    """Place is the actual native release API; held Rearrange would Pick again."""
    return (life.first_success_tick is not None and tick < life.deadline
        and tick-life.first_success_tick < life.drain_budget and attempts < MAX_RELEASE_ATTEMPTS
        and skill == 'Place' and isinstance(argument, str) and frozen_name is not None
        and argument.split(',')[0].strip() == frozen_name
        and live_held_id is not None and live_held_id == frozen_id)


def current_goal_status(flags):
    available = all(type(row['raw_satisfied']) is bool and row['raw_evaluation_error'] is None for row in flags)
    return {'tracked_all_true': all(row['satisfied'] for row in flags), 'raw_available': available,
            'raw_all_true': all(row['raw_satisfied'] for row in flags) if available else None}


class DrainState:
    """CPU-testable time/assignment rules; no simulator/model side effects."""
    def __init__(self, deadline, motor_budget=1500, drain_budget=1500):
        self.deadline = int(deadline); self.motor_budget = int(motor_budget)
        self.drain_budget = int(drain_budget); self.first_success_tick = None

    def observe(self, tick, official_success):
        if official_success and self.first_success_tick is None:
            self.first_success_tick = int(tick)

    def may_assign(self, tick):
        return self.first_success_tick is None and tick < self.deadline

    def stop(self, tick, pending_started, released, official_success, all_issued_jobs_acknowledged, native_terminated):
        if self.first_success_tick is not None and not pending_started:
            if not released:
                return 'release_failure_after_active_skills_completed'
            if not all_issued_jobs_acknowledged:
                return 'missing_terminal_native_ACK'
            if not official_success:
                return 'official_success_lost_during_drain'
            return 'drained_success'
        if native_terminated:
            return 'native_termination_before_drain_complete'
        if tick >= self.deadline:
            return 'deadline_during_drain' if self.first_success_tick is not None else 'deadline'
        if any(tick-started >= self.motor_budget for started in pending_started.values()):
            return 'real_motor_budget_exhausted_during_drain' if self.first_success_tick is not None else 'real_motor_budget_exhausted'
        if self.first_success_tick is not None and tick-self.first_success_tick >= self.drain_budget:
            return 'drain_budget_exhausted'
        return None


def may_continue_human_block(life, tick, block_id, frozen_block_id, block_objects):
    return (life.first_success_tick is not None and frozen_block_id is not None and block_id == frozen_block_id
            and len(block_objects) == 1 and tick < life.deadline
            and tick-life.first_success_tick < life.drain_budget)


def emit(value):
    print(PREFIX+json.dumps(value, allow_nan=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True); p.add_argument('--assets', required=True)
    p.add_argument('--episode-id', choices=TRAIN_IDS, required=True); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--human-order', choices=('forward', 'reverse'), required=True)
    p.add_argument('--out', required=True); p.add_argument('--deadline', type=int, default=6000)
    args = p.parse_args(); root = Path(__file__).resolve().parents[1]
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0' and os.environ.get('HRI_EXECUTION_HOST') == 'nhncloud_1'
    env = None
    try:
        need(hashlib.sha256((root/ORIGINAL_WORKER).read_bytes()).hexdigest() == ORIGINAL_WORKER_SHA,
             'Frozen original efb84 worker changed; this draft never patches it')
        raw_episode, surface_spec = load_surface_episode(Path(args.dataset), args.episode_id)
        goal_count = surface_spec['goal_count']
        with contextlib.redirect_stdout(sys.stderr):
            import numpy as np
            from PIL import Image
            from tools.run_official_hard_case_v2 import initialize
            from partnr_bridge.runtime import camera_images
            env, executor, episode = initialize(root, Path(args.dataset), args.episode_id,
                                                Path(args.out), args.seed, False, args.assets)
            from habitat_llm.planner.scripted_centralized_planner import ScriptedCentralizedPlanner
            from habitat_llm.llm.instruct.utils import get_world_descr, actions_parser
            from habitat.sims.habitat_simulator.sim_utilities import get_obj_from_handle
            from habitat_llm.agent.env.evaluation.predicate_wrappers import SimBasedPredicates
            scripted = ScriptedCentralizedPlanner(executor.planner_config, env)
            scripted.seed = args.seed; scripted.agents = executor.agents; scripted.reset()
            barriers, assignment_audit = [], []
            queue_metadata = {0: [], 1: []}; block_metadata = {}

            def balanced(groups, prop_indices, allowed_agents, num_agents=2):
                result = {uid: [] for uid in range(num_agents)}; block = 0
                for group_index, group in enumerate(groups):
                    barriers.append(list(dict.fromkeys(prop_indices[group_index])))
                    for index, action in enumerate(group):
                        prop = prop_indices[group_index][index]; allowed = list(allowed_agents[prop])
                        uid = block % num_agents if block % num_agents in allowed else allowed[0]; block += 1
                        actions = action if isinstance(action, list) else [action]
                        result[uid].extend(actions)
                        block_id = f'g{group_index}_p{prop}_b{block-1}_a{uid}'
                        objects = sorted({item[1].split(',')[0].strip() for item in actions
                            if item[0] in ('Pick', 'Place', 'Rearrange') and isinstance(item[1], str)})
                        block_metadata[block_id] = {'block_id': block_id, 'group': group_index,
                            'proposition': prop, 'agent': uid, 'object_names': objects,
                            'allowed_agents': allowed, 'primitive_count': len(actions)}
                        for primitive_index, item in enumerate(actions):
                            queue_metadata[uid].append({'kind': 'primitive', 'block_id': block_id,
                                'primitive_index': primitive_index, 'primitive_count': len(actions), 'object_names': objects})
                        assignment_audit.append({'group': group_index, 'proposition': prop, 'agent': uid,
                                                'actions': actions, 'block_id': block_id, 'allowed_agents': allowed})
                    for uid in result:
                        result[uid].append('Wait '+str(group_index))
                        queue_metadata[uid].append({'kind': 'barrier', 'group': group_index})
                return result

            scripted.prop_res.assign_dag = balanced; scripted.get_plan_dag(env.full_world_graph)
            queues = scripted.actions_per_agent
            assert all(len(queues[uid]) == len(queue_metadata[uid]) for uid in (0, 1))
            handles = list(episode.name_to_receptacle)
            names = {env.full_world_graph.get_node_from_sim_handle(h).name: h for h in handles}
            need(str(episode.episode_id) == surface_spec['episode_id']
                 and episode.instruction == raw_episode['instruction']
                 and len(episode.evaluation_propositions) == goal_count, 'Initialized original task/goal count changed')
            assert not episode.evaluation_proposition_dependencies
            assert all(prop.function_name == 'is_on_top' and len(prop.args['object_handles']) == 1
                       and prop.args.get('number', 1) == 1 for prop in episode.evaluation_propositions)
            need([list(prop.args['object_handles']) for prop in episode.evaluation_propositions]
                 == [[handle] for handle in surface_spec['goal_object_handles']]
                 and [list(prop.args['receptacle_handles']) for prop in episode.evaluation_propositions]
                 == surface_spec['original_receptacle_options'], 'Initialized native object/allowed target goals changed')
            catalog = []
            for record in sorted(assignment_audit, key=lambda value: (value['proposition'], value['block_id'])):
                assert 1 in record['allowed_agents'], 'Original goal is not executable by native human agent1'
                meta = block_metadata[record['block_id']]; prop = episode.evaluation_propositions[record['proposition']]
                assert len(meta['object_names']) == 1
                object_name = meta['object_names'][0]; handle = names[object_name]
                assert handle == prop.args['object_handles'][0]
                place = record['actions'][-1]; assert place[0] == 'Place'
                parts = [part.strip() for part in place[1].split(',')]
                assert len(parts) == 5 and parts[0] == object_name and parts[1] == 'on'
                targets = [h for h in prop.args['receptacle_handles']
                           if env.full_world_graph.get_node_from_sim_handle(h).name == parts[2]]
                assert len(targets) == 1
                catalog.append({'block_id': record['block_id'], 'proposition_index': record['proposition'],
                    'original_agent': record['agent'], 'allowed_agents': record['allowed_agents'],
                    'object_name': object_name, 'object_names': [object_name], 'object_handle': handle,
                    'native_object_id': int(get_obj_from_handle(env.sim, handle).object_id),
                    'target_name': parts[2], 'target_handle': targets[0],
                    'place_argument': place[1], 'rearrange_argument': place[1],
                    'actions': [list(item) for item in record['actions']]})
            validate_catalog(surface_spec, catalog)
        ticks = 0; pending = {}; pointer = 0; next_job = 0; done = False; native_terminated = False
        life = DrainState(args.deadline); jobs = {}; latch_jobs = []; robot_events = []; human_events = []
        control_events = []; tick_trace = []; response_snapshots = []; frames = []; robot_done = False
        stop_reason = None; collection_success = False; first_success_snapshot = None
        human_block_active = None; latched_human_block = None; completed_human_blocks = []
        frozen_robot_release_id = None; frozen_robot_release_handle = None; frozen_robot_release_name = None
        robot_release_attempts = 0; robot_release_job_ids = []; awaiting_robot_release = False
        scheduler = OrderedAllGoalScheduler(catalog, order=args.human_order)
        scheduler_events = []
        last_scheduler_decision_signature = None

        def metrics():
            return env.env.habitat_env.get_metrics()

        def scalars():
            return {k: v.item() if hasattr(v, 'item') else v for k, v in metrics().items()
                    if isinstance(v, (int, float, bool, np.number))}

        def snapshot():
            native_metrics = metrics(); tracker = native_metrics['auto_eval_proposition_tracker']
            agents = []
            for uid in (0, 1):
                data = env.sim.agents_mgr[uid]; grasp = data.grasp_mgr; snap = grasp.snap_idx
                agents.append({'uid': uid, 'base_position': [float(x) for x in data.articulated_agent.base_pos],
                    'is_grasped': bool(grasp.is_grasped), 'held_object_id': None if snap is None else int(snap),
                    'held_object_handle': None if snap is None else env.sim.get_rigid_object_manager().get_object_handle_by_id(int(snap))})
            objects = []
            for handle in handles:
                obj = get_obj_from_handle(env.sim, handle)
                objects.append({'handle': handle, 'native_object_id': int(obj.object_id),
                                'position': [float(x) for x in obj.translation],
                                'transformation': np.asarray(obj.transformation, dtype=float).tolist()})
            current = [bool(p.is_satisfied) for p in tracker['state_sequence'][-1]] if tracker['state_sequence'] else []
            assert len(current) == len(episode.evaluation_propositions)
            flags = []
            for index, prop in enumerate(episode.evaluation_propositions):
                row = {'function_name': prop.function_name, 'satisfied': current[index],
                       'raw_satisfied': None, 'raw_evaluation_error': None}
                try:
                    row['raw_satisfied'] = bool(getattr(SimBasedPredicates, prop.function_name)(env.sim, **prop.args).is_satisfied)
                except Exception as exc:
                    row['raw_evaluation_error'] = type(exc).__name__+': '+str(exc)
                flags.append(row)
            robot_claims = observed_robot_claims(agents[0]['held_object_handle'],
                jobs[pending[0]]['skill_tuple'][0] if 0 in pending else None,
                jobs[pending[0]]['expected_object_handle'] if 0 in pending else None)
            human_claims = {agents[1]['held_object_handle']}-{None}
            if scheduler.active is not None: human_claims.add(catalog[scheduler.active]['object_handle'])
            return {'t': ticks, 'agents': agents, 'objects': objects, 'native_goal_flags': flags,
                    'current_claim_handles_for_audit_only': {'robot': sorted(robot_claims), 'human': sorted(human_claims)},
                    'human_active_block_for_audit_only': None if scheduler.active is None else catalog[scheduler.active]['block_id'],
                    'official_metrics': scalars(), 'pending_job_ids': {str(uid): job for uid, job in pending.items()},
                    'proposition_first_satisfied_at': [int(value) for value in tracker['proposition_satisfied_at']],
                    'current_proposition_satisfied': [bool(p.is_satisfied) for p in tracker['state_sequence'][-1]]
                        if tracker['state_sequence'] else [],
                    'constraint_validity': np.asarray(native_metrics['task_constraint_validation'], dtype=bool).tolist()}

        def public_observation():
            image = Image.fromarray(camera_images(env.get_observations())['agent_0_third_rgb']).resize((256, 256))
            buffer = io.BytesIO(); image.save(buffer, format='JPEG', quality=85)
            description = get_world_descr(env.full_world_graph, agent_uid=0, include_room_name=True,
                                         add_state_info=True, centralized=False)
            human = jobs[pending[1]]['skill_tuple'] if 1 in pending else None
            return public_observation_fields(episode.instruction, description,
                base64.b64encode(buffer.getvalue()).decode(), executor.agents[0].tool_descriptions,
                partner_current_action=human)

        def held_handle(uid):
            value = env.sim.agents_mgr[uid].grasp_mgr.snap_idx
            return None if value is None else env.sim.get_rigid_object_manager().get_object_handle_by_id(int(value))

        def current_robot_claims():
            return observed_robot_claims(held_handle(0),
                jobs[pending[0]]['skill_tuple'][0] if 0 in pending else None,
                jobs[pending[0]]['expected_object_handle'] if 0 in pending else None)

        def planner_view():
            state = snapshot(); flags = state['native_goal_flags']; blocks = []
            for block in catalog:
                row = dict(block); goal = flags[block['proposition_index']]
                row.update(satisfied=goal['satisfied'], raw_satisfied=goal['raw_satisfied'],
                    object_position=[float(x) for x in get_obj_from_handle(env.sim, block['object_handle']).translation],
                    target_position=[float(x) for x in get_obj_from_handle(env.sim, block['target_handle']).translation])
                blocks.append(row)
            human_claims = {held_handle(1)}-{None}
            if scheduler.active is not None: human_claims.add(catalog[scheduler.active]['object_handle'])
            return {'t': ticks, 'blocks': blocks,
                'claims': {'robot_object_handles': sorted(current_robot_claims()), 'human_object_handles': sorted(human_claims)},
                'agents': [{'uid': row['uid'], 'position': row['base_position'], 'held_object_id': row['held_object_id']}
                           for row in state['agents']],
                'human_active_block_id': None if scheduler.active is None else catalog[scheduler.active]['block_id']}

        def latch():
            nonlocal first_success_snapshot, latch_jobs, latched_human_block
            nonlocal frozen_robot_release_id, frozen_robot_release_handle, frozen_robot_release_name
            previous = life.first_success_tick
            life.observe(ticks, bool(metrics()['task_state_success']))
            if previous is None and life.first_success_tick is not None:
                latch_jobs = list(pending.values()); first_success_snapshot = snapshot()
                latched_human_block = human_block_active
                robot = first_success_snapshot['agents'][0]
                frozen_robot_release_id, frozen_robot_release_handle = robot['held_object_id'], robot['held_object_handle']
                if frozen_robot_release_id is None and 0 in pending:
                    active = jobs[pending[0]]
                    if active['skill_tuple'][0] in ('Pick', 'Place', 'Rearrange'):
                        frozen_robot_release_id, frozen_robot_release_handle = active['expected_object_id'], active['expected_object_handle']
                frozen_robot_release_name = next((name for name, handle in names.items() if handle == frozen_robot_release_handle), None)
                control_events.append({'kind': 'first_official_success', 't': ticks, 'active_job_ids': list(latch_jobs),
                    'frozen_human_block_id': latched_human_block, 'frozen_robot_release_id': frozen_robot_release_id,
                    'frozen_robot_release_handle': frozen_robot_release_handle, 'frozen_robot_release_name': frozen_robot_release_name})

        def live_robot_held_id():
            value = env.sim.agents_mgr[0].grasp_mgr.snap_idx
            return None if value is None else int(value)

        def permitted_robot_release(skill, argument):
            return may_release_robot(life, ticks, skill, argument, live_robot_held_id(), frozen_robot_release_id,
                                     frozen_robot_release_name, robot_release_attempts)

        def assign(uid, skill, argument, block=None):
            nonlocal next_job, human_block_active, robot_release_attempts, awaiting_robot_release
            continuation = bool(uid == 1 and block and may_continue_human_block(
                life, ticks, block['block_id'], latched_human_block, block['object_names']))
            robot_release = bool(uid == 0 and permitted_robot_release(skill, argument))
            assert (life.may_assign(ticks) or continuation or robot_release) and uid not in pending
            identifier = next_job; next_job += 1
            object_name = argument.split(',')[0].strip() if isinstance(argument, str) else None
            handle = names.get(object_name)
            job = {'job_id': identifier, 'uid': uid, 'skill_tuple': [skill, argument, ''], 'started_at': ticks,
                   'expected_object_handle': handle,
                   'expected_object_id': int(get_obj_from_handle(env.sim, handle).object_id) if handle else None,
                   'actual_response': None, 'finished_at': None}
            job.update(block_id=block['block_id'] if block else None,
                       primitive_index=block['primitive_index'] if block else None,
                       primitive_count=block['primitive_count'] if block else None,
                       block_object_names=block['object_names'] if block else [],
                       post_latch_block_continuation=continuation)
            job['post_latch_robot_release_continuation'] = robot_release
            if uid == 1:
                job['human_scheduler_attempt'] = block['scheduler_attempt']
                job['human_release_retry'] = block['release_retry']
            if robot_release:
                robot_release_attempts += 1; robot_release_job_ids.append(identifier); awaiting_robot_release = False
            if uid == 1:
                human_block_active = block['block_id']
            jobs[identifier] = job; pending[uid] = identifier
            control_events.append({'kind': 'dispatch', 't': ticks, **job})
            if uid == 1:
                human_events.append({'t': ticks, 'skill': skill, 'argument': argument, 'job_id': identifier})
            return identifier

        def next_human():
            nonlocal human_block_active, last_scheduler_decision_signature
            if 1 in pending:
                return
            if life.first_success_tick is not None:
                if scheduler.active is None: return
                entry = scheduler.entry()
                if entry is None or not may_continue_human_block(life, ticks, entry['block_id'], latched_human_block, entry['object_names']): return
            elif life.may_assign(ticks):
                if scheduler.active is None:
                    flags = snapshot()['native_goal_flags']
                    complete = [row['satisfied'] and row['raw_satisfied'] is True for row in flags]
                    claims = current_robot_claims(); selected, skipped = scheduler.select(complete, claims, held_handle(1))
                    signature = (tuple(complete), tuple(sorted(claims)), selected,
                                 tuple(sorted(scheduler.attempts.items())), held_handle(1))
                    if selected is not None:
                        block = catalog[selected]; human_block_active = block['block_id']
                        scheduler_events.append({'kind': 'human_block_selected', 't': ticks,
                            'block_id': block['block_id'], 'attempt': scheduler.attempts[block['block_id']],
                            'current_goal_complete': complete, 'current_robot_claim_handles': sorted(claims),
                            'skipped_current_candidates': skipped})
                        control_events.append(dict(scheduler_events[-1]))
                    elif signature != last_scheduler_decision_signature:
                        scheduler_events.append({'kind': 'human_no_available_block', 't': ticks,
                            'current_goal_complete': complete, 'current_robot_claim_handles': sorted(claims),
                            'skipped_current_candidates': skipped, 'held_handle': held_handle(1)})
                    last_scheduler_decision_signature = signature
                entry = scheduler.entry()
                if entry is None: return
            else: return
            action = catalog[scheduler.active]['actions'][entry['primitive_index']]
            assign(1, action[0], action[1], entry)

        def strict_stop():
            nonlocal done, stop_reason, collection_success, awaiting_robot_release
            state = snapshot(); released = all(not a['is_grasped'] and a['held_object_id'] is None for a in state['agents'])
            acknowledged = all_terminal_acks(jobs.values())
            robot = state['agents'][0]
            # Hand control back after a real active-tool reply instead of
            # terminating a valid Pick -> Navigate -> Place transaction.
            if (life.first_success_tick is not None and 0 not in pending and robot['is_grasped']
                    and robot['held_object_id'] == frozen_robot_release_id and frozen_robot_release_name is not None):
                reason = ('native_termination_before_release' if native_terminated else
                    'deadline_during_release' if ticks >= life.deadline else
                    'drain_budget_exhausted_during_release' if ticks-life.first_success_tick >= life.drain_budget else
                    'real_motor_budget_exhausted_during_release' if any(ticks-jobs[j]['started_at'] >= life.motor_budget for j in pending.values()) else
                    'robot_release_attempt_budget_exhausted' if robot_release_attempts >= MAX_RELEASE_ATTEMPTS else None)
                if reason is None:
                    if not awaiting_robot_release:
                        control_events.append({'kind': 'robot_release_handoff', 't': ticks,
                            'held_object_id': robot['held_object_id'], 'frozen_object_id': frozen_robot_release_id})
                    awaiting_robot_release = True
                    return None
                done = True; stop_reason = reason; collection_success = False; return reason
            awaiting_robot_release = False
            reason = life.stop(ticks, {uid: jobs[j]['started_at'] for uid, j in pending.items()}, released,
                               bool(metrics()['task_state_success']), acknowledged, native_terminated)
            if reason:
                goals = current_goal_status(state['native_goal_flags'])
                if reason == 'drained_success' and not goals['raw_available']:
                    reason = 'current_raw_predicate_unavailable_after_release'
                elif reason == 'drained_success' and not (goals['tracked_all_true'] and goals['raw_all_true']):
                    reason = 'current_goals_not_satisfied_after_release'
                done = True; stop_reason = reason
                collection_success = reason == 'drained_success'
            return reason

        with contextlib.redirect_stdout(sys.stderr):
            initial = snapshot(); assert initial['official_metrics']['num_steps'] == 0
            initial_obs = public_observation()
            latch()
        emit({'ready': True, 'obs': initial_obs, 'initial_metrics': initial['official_metrics'],
              'initial_native_audit': initial, 'human_plan_for_audit_only': queues[1],
              'resolver_barrier_propositions_for_audit_only': barriers,
              'balanced_assignment_for_audit_only': assignment_audit,
              'human_queue_metadata_for_audit_only': queue_metadata[1],
              'block_metadata_for_audit_only': block_metadata,
              'native_source_sha256': {name: hashlib.sha256((root/name).read_bytes()).hexdigest()
                  for name in (SELF, ORIGINAL_WORKER, 'tools/run_official_hard_case_v2.py')},
              'training_release_protocol_for_audit_only': PROTOCOL,
              'surface_task_protocol_for_audit_only': PROTOCOL,
              'surface_task_spec_for_audit_only': surface_spec,
              'dataset_sha256_for_audit_only': DATASET_SHA,
              'derived_from_frozen_worker_for_audit_only': {'path': ORIGINAL_WORKER, 'sha256': ORIGINAL_WORKER_SHA},
              'observation_scope_for_audit_only': 'full_world_graph',
              'block_catalog_for_audit_only': catalog,
              'original_robot0_block_ids_for_audit_only': [row['block_id'] for row in catalog if row['original_agent'] == 0],
              'human_order_for_audit_only': args.human_order,
              'human_scheduler_spec_for_audit_only': {'policy': 'ordered_round_robin_current_goal_and_robot_claim',
                  'order': args.human_order, 'direction': scheduler.direction,
                  'initial_cursor': 0 if args.human_order == 'forward' else len(catalog)-1,
                  'all_original_singleton_blocks': goal_count, 'max_block_attempts': scheduler.max_block_attempts,
                  'max_same_object_release_retries': scheduler.max_release_retries,
                  'internal_privileged_goal_truth_not_model_input': True, 'no_abandonment_of_active_object': True},
              'planner_view_for_audit_only': planner_view()})
        for line in sys.stdin:
            msg = json.loads(line)
            if msg['cmd'] == 'close':
                break
            with contextlib.redirect_stdout(sys.stderr):
                if msg['cmd'] == 'finish':
                    final = snapshot(); native_success = bool(metrics()['task_state_success'])
                    result = {'episode_id': args.episode_id, 'seed': args.seed, 'steps': ticks, 'final_tick': ticks,
                        'protocol': PROTOCOL, 'official_ever_success': life.first_success_tick is not None,
                        'current_goal_status': current_goal_status(final['native_goal_flags']),
                        'first_success_tick': life.first_success_tick, 'drain_ticks': 0 if life.first_success_tick is None else ticks-life.first_success_tick,
                        'official_success': native_success, 'success': collection_success,
                        'collection_success': collection_success, 'admissible_collection': collection_success,
                        'drained_all_acknowledged': all_terminal_acks(jobs.values()),
                        'acknowledgement_semantics': 'Every issued job has an actual terminal nonempty native callback; failed attempts remain failed but do not veto recovered physical team success',
                        'failed_acknowledged_job_ids': [job['job_id'] for job in jobs.values()
                            if terminal_ack(job) and job['actual_response'] != SUCCESS_REPLY],
                        'all_released': all(not a['is_grasped'] and a['held_object_id'] is None for a in final['agents']),
                        'stop_reason': stop_reason or msg.get('reason', 'collector_stopped'), 'official_metrics': scalars(),
                        'native_terminated': native_terminated, 'robot_events': robot_events, 'human_events': human_events,
                        'jobs': list(jobs.values()), 'pending_job_ids': {str(uid): job for uid, job in pending.items()},
                        'latched_active_job_ids': latch_jobs, 'control_events': control_events,
                        'frozen_human_block_id': latched_human_block, 'completed_human_blocks': completed_human_blocks,
                        'human_queue_metadata': queue_metadata[1], 'block_metadata': block_metadata,
                        'initial_native_audit': initial, 'first_success_native_audit': first_success_snapshot,
                        'final_native_audit': final, 'native_tick_trace': tick_trace, 'response_snapshots': response_snapshots,
                        'budgets': {'deadline_includes_drain': args.deadline, 'each_motor_assignment': 1500, 'drain_after_latch': 1500},
                        'new_blocks_or_objects_after_latch_allowed': False,
                        'only_original_remaining_frozen_human_block_primitives_after_latch_allowed': True}
                    result.update(frozen_robot_release_id=frozen_robot_release_id,
                        frozen_robot_release_handle=frozen_robot_release_handle, frozen_robot_release_name=frozen_robot_release_name,
                        robot_release_attempts=robot_release_attempts, robot_release_job_ids=robot_release_job_ids,
                        max_robot_release_attempts=MAX_RELEASE_ATTEMPTS,
                        same_current_held_robot_Place_after_latch_allowed=True,
                        strict_released_success=collection_success)
                    result.update(block_catalog_for_audit_only=catalog, human_scheduler_events=scheduler_events,
                        surface_task_protocol_for_audit_only=PROTOCOL,
                        surface_task_spec_for_audit_only=surface_spec,
                        dataset_sha256_for_audit_only=DATASET_SHA,
                        human_order_for_audit_only=args.human_order,
                        human_scheduler_direction=scheduler.direction,
                        human_scheduler_attempt_counts=scheduler.attempts,
                        human_scheduler_active_block=None if scheduler.active is None else catalog[scheduler.active]['block_id'],
                        human_scheduler_blocked_reason=scheduler.blocked,
                        original_agent_queues_for_audit_only=queues, full_current_planner_view_for_audit_only=planner_view(),
                        old_human_queue_metadata_is_original_reference_only=True,
                        observation_scope_for_audit_only='full_world_graph')
                    if frames:
                        import imageio
                        imageio.mimsave(Path(args.out)/'replay.mp4', frames, fps=20)
                    response = {'result': result, 'frames': len(frames)}
                else:
                    assert msg['cmd'] == 'step' and set(msg) == {'cmd', 'text'} and not done
                    start = ticks; parse_error = None; robot_job = None; reply_text = ''; robot_reply_at = None
                    try:
                        parsed = actions_parser([executor.agents[0]], msg['text'], None)
                        assert set(parsed) == {0}
                        skill, argument, error = parsed[0]
                        assert not error and skill in set(executor.agents[0].tools)|{'Wait', 'Done'}
                        assert skill not in {'Clean', 'Fill', 'Pour', 'PowerOn', 'PowerOff'}
                        assert life.may_assign(ticks) or permitted_robot_release(skill, argument) or (
                            life.first_success_tick is not None and live_robot_held_id() == frozen_robot_release_id
                            and skill in ('Wait', 'Done'))
                    except Exception as exc:
                        skill, argument = 'Wait', None; parse_error = type(exc).__name__+': '+str(exc)
                    if skill == 'Done':
                        robot_done = True
                    if skill not in ('Wait', 'Done'):
                        robot_job = assign(0, skill, argument)
                    normal_budget = 12 if parse_error else 120 if skill in ('Wait', 'Done') else 1500
                    while not done:
                        latch(); next_human()
                        actions = {uid: tuple(jobs[j]['skill_tuple']) for uid, j in pending.items()}
                        executor.last_high_level_actions = dict(actions)
                        low, replies = executor.process_high_level_actions(actions, env.get_observations()) if actions else ({}, {})
                        for uid, text in replies.items():
                            if not text or uid not in pending:
                                continue
                            identifier = pending.pop(uid); job = jobs[identifier]
                            job.update(actual_response=text, finished_at=ticks)
                            control_events.append({'kind': 'actual_skill_response', 't': ticks, 'uid': uid,
                                                   'job_id': identifier, 'response': text})
                            response_snapshots.append({'job_id': identifier, 'state': snapshot()})
                            if uid == 0:
                                reply_text = text; robot_reply_at = ticks
                            else:
                                human_events[-1].update(response=text, finished_at=ticks)
                                completed = scheduler.acknowledge(text, held_handle(1))
                                scheduler_events.append({'kind': 'human_primitive_ack', 't': ticks, 'job_id': identifier,
                                    'block_id': job['block_id'], 'actual_response': text,
                                    'active_block_retained': scheduler.active is not None, 'blocked_reason': scheduler.blocked})
                                if completed is not None:
                                    completed_human_blocks.append(job['block_id']); human_block_active = None
                                    control_events.append({'kind': 'human_block_finished', 't': ticks, **completed})
                        latch()
                        if life.first_success_tick is not None:
                            next_human()
                        # A callback-only poll can acknowledge the final release
                        # without inventing an extra physics step.
                        if strict_stop():
                            break
                        if awaiting_robot_release and robot_job is not None and 0 not in pending:
                            break
                        if awaiting_robot_release and robot_job is None and ticks-start >= normal_budget:
                            break
                        if life.first_success_tick is None and robot_job is not None and 0 not in pending:
                            break
                        if life.first_success_tick is None and ticks-start >= normal_budget:
                            break
                        if not low:
                            low = {0: np.zeros(env.action_space.shape, dtype=np.float32)}
                        obs, _, native_done, _ = env.step(low); env.batch = env.parse_observations(obs)
                        ticks += 1; native_terminated = bool(np.asarray(native_done).any())
                        assert int(metrics()['num_steps']) == ticks
                        tick_trace.append(snapshot())
                        if ticks % 8 == 0:
                            images = camera_images(env.batch)
                            frames.append(np.concatenate([np.asarray(Image.fromarray(images[f'agent_{uid}_third_rgb']).resize((384,384))) for uid in (0,1)], axis=1))
                        latch()
                        if native_terminated:
                            strict_stop(); break
                        if ticks >= life.deadline or any(ticks-jobs[j]['started_at'] >= life.motor_budget for j in pending.values()):
                            # Permit one callback-only poll at the real boundary,
                            # but no additional physical tick beyond either cap.
                            continue
                        if life.first_success_tick is None and robot_job is not None and 0 not in pending:
                            break
                        if life.first_success_tick is None and skill in ('Wait', 'Done') and ticks-start >= normal_budget:
                            break
                    if robot_job is not None and not reply_text:
                        reply_text = 'Incomplete native skill: '+str(stop_reason or 'normal macro budget exhausted')
                    if parse_error:
                        reply_text = 'Invalid action; bounded Wait executed: '+parse_error
                    elif skill == 'Wait':
                        reply_text = 'Waited for native simulation steps'
                    elif skill == 'Done':
                        reply_text = 'Robot declared done'
                    event = {'t': start, 'skill': skill, 'argument': argument, 'response': reply_text,
                        'duration': ticks-start, 'parse_error': parse_error, 'actual_robot_reply_at': robot_reply_at,
                        'robot_job_id': robot_job, 'official_metrics_after': scalars(),
                        'collection_success_after': collection_success, 'stop_reason': stop_reason,
                        'awaiting_same_held_robot_release_for_audit_only': awaiting_robot_release}
                    robot_events.append(event)
                    response = {'obs': public_observation(), 'event': event, 'done': done,
                                'robot_done': robot_done, 'native_terminated': native_terminated,
                                'collection_success': collection_success, 'stop_reason': stop_reason,
                                'planner_view_for_audit_only': planner_view()}
            emit(response)
    except Exception:
        emit({'error': traceback.format_exc()})
        raise
    finally:
        if env is not None:
            with contextlib.redirect_stdout(sys.stderr):
                env.env.close()


if __name__ == '__main__':
    main()
