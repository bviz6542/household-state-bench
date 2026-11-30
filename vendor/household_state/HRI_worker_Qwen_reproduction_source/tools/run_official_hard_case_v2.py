"""Real original PARTNR tasks with a scripted partner and a free-form VLM.

This new evaluation interface does not load the five-glass action adapters.
The partner and upper-bound control use the official proposition resolver;
the VLM sees only the task instruction, observed graph, RGB and past feedback.
"""
import argparse
import base64
import contextlib
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

PREFIX = '@@HARD@@'


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def emit(value):
    print(PREFIX + json.dumps(value, default=str), flush=True)


def initialize(root, dataset, episode_id, output, seed, partial, assets=None):
    repo = (root / 'third_party/partnr-planner').resolve()
    os.chdir(repo); sys.path.insert(0, str(repo))
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict
    from habitat_llm.utils import setup_config
    from habitat_llm.agent.env import EnvironmentInterface, register_actions, register_measures, register_sensors
    from habitat_llm.agent.env.dataset import CollaborationDatasetV0
    from habitat_llm.planner.planner import Planner
    from habitat_llm.utils.sim import init_agents
    torch.set_num_threads(2)
    overrides = ['device=cpu', 'habitat.dataset.data_path=' + str(dataset),
        'habitat.dataset.scenes_dir=data/hssd-partnr-ci',
        '+habitat.dataset.metadata.metadata_folder=data/hssd-partnr-ci/metadata',
        'habitat.simulator.agents.agent_1.articulated_agent_urdf=data/humanoids/humanoid_data/female_0/female_0.urdf',
        'habitat.simulator.agents.agent_1.motion_data_path=data/humanoids/humanoid_data/female_0/female_0_motion_data_smplx.pkl',
        'habitat.environment.iterator_options.shuffle=False',
        'habitat.simulator.habitat_sim_v0.gpu_device_id=0', 'habitat_baselines.torch_gpu_id=0',
        'agent@evaluation.agents.agent_0.config=oracle_rearrange_agent_motortoolsonly',
        'agent@evaluation.agents.agent_1.config=oracle_rearrange_object_states_agent_motortoolsonly',
        'world_model.partial_obs=' + str(bool(partial))]
    with initialize_config_dir(version_base=None, config_dir=str(repo / 'habitat_llm/conf')):
        config = compose(config_name='examples/planner_multi_agent_demo_config.yaml', overrides=overrides)
    asset_paths = None
    if assets:
        manifest = json.loads((Path(assets)/'manifest.json').read_text())
        asset_paths = sorted({str((Path(assets)/'files'/name).parent) for name in manifest['template_config_paths'].values()})
    with open_dict(config):
        config.hydra = {'runtime': {'output_dir': str(output)}}
        config.paths.results_dir = str(output)
        config.evaluation.save_video = False
        config.trajectory.save = False
        config.habitat.environment.max_episode_steps = 20000
        if assets:
            config.habitat.simulator.additional_object_paths = asset_paths
    config = setup_config(config, seed)
    register_sensors(config); register_actions(config); register_measures(config)
    data = CollaborationDatasetV0(config.habitat.dataset)
    matches = [e for e in data.episodes if e.episode_id == str(episode_id)]
    assert len(matches) == 1, 'Exact original episode ID required'
    data.episodes = matches
    if assets:
        # Relocate exact, hash-verified asset files; task goals and poses stay original.
        matches[0].additional_obj_config_paths = asset_paths
    env = EnvironmentInterface(config, dataset=data)
    executor = Planner(config.evaluation.planner.plan_config, env)
    executor.agents = init_agents(config.evaluation.agents, env)
    for agent in executor.agents:
        agent.reset()
    return env, executor, matches[0]


def native_main(args):
    root = Path(__file__).resolve().parents[1]
    out = Path(args.out).resolve()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    env = None
    try:
        with contextlib.redirect_stdout(sys.stderr):
            env, executor, episode = initialize(root, Path(args.dataset), args.episode_id, out, args.seed, args.partial, args.assets)
            from habitat_llm.planner.scripted_centralized_planner import ScriptedCentralizedPlanner, get_proposition_groups_from_episode
            from habitat_llm.agent.env.evaluation.evaluation_functions import TemporalConstraint
            from habitat_llm.llm.instruct.utils import get_world_descr, actions_parser
            from partnr_bridge.runtime import camera_images
            from PIL import Image
            import numpy as np
            scripted = ScriptedCentralizedPlanner(executor.planner_config, env)
            scripted.seed = args.seed; scripted.agents = executor.agents; scripted.reset()
            barrier_propositions = []
            assignment_audit = []
            def assign_balanced(prop_groups, prop_indices, allowed_agents, num_agents=2):
                # Capture the resolver's derived dependency groups. These differ
                # from the original task DAG when next-to goals add ordering.
                result = {uid: [] for uid in range(num_agents)}
                block_index = 0
                for group_index, group in enumerate(prop_groups):
                    barrier_propositions.append(list(dict.fromkeys(prop_indices[group_index])))
                    for index, action in enumerate(group):
                        prop = prop_indices[group_index][index]
                        allowed = list(allowed_agents[prop])
                        preferred = block_index % num_agents
                        uid = preferred if preferred in allowed else allowed[0]
                        block_index += 1
                        block = action if isinstance(action, list) else [action]
                        result[uid].extend(block)
                        assignment_audit.append({'group': group_index, 'proposition': prop,
                                                 'agent': uid, 'actions': block})
                    for uid in result:
                        result[uid].append('Wait ' + str(group_index))
                return result
            scripted.prop_res.assign_dag = assign_balanced
            scripted.get_plan_dag(env.full_world_graph)
            queues = scripted.actions_per_agent
            groups = get_proposition_groups_from_episode(
                [c for c in episode.evaluation_constraints if isinstance(c, TemporalConstraint)],
                len(episode.evaluation_propositions))
        pointers = {0: 0, 1: 0}; human_pending = None
        ticks = 0; frames = []; events = []; human_events = []
        robot_done = False; native_terminated = False

        def metrics():
            return env.env.habitat_env.get_metrics()

        def scalar_metrics():
            return {k: v.item() if hasattr(v, 'item') else v for k, v in metrics().items()
                    if isinstance(v, (int, float, bool, np.number))}

        def oracle_next(uid):
            queue = queues[uid]
            while pointers[uid] < len(queue):
                item = queue[pointers[uid]]
                if isinstance(item, str) and item.startswith('Wait'):
                    group = int(item.split()[-1])
                    first = metrics()['auto_eval_proposition_tracker']['proposition_satisfied_at']
                    required = [p for part in barrier_propositions[:group+1] for p in part]
                    if not all(first[p] >= 0 for p in required):
                        return None
                    pointers[uid] += 1
                    continue
                return item
            return None

        def observe():
            image = Image.fromarray(camera_images(env.get_observations())['agent_0_third_rgb']).resize((256, 256))
            buffer = io.BytesIO(); image.save(buffer, format='JPEG', quality=85)
            description = get_world_descr(env.world_graph[0], agent_uid=0, include_room_name=True,
                                          add_state_info=True, centralized=False)
            description += '\nPartner current action: ' + str(human_pending)
            return {'instruction': episode.instruction, 'world_description': description,
                    'rgb_jpeg': base64.b64encode(buffer.getvalue()).decode(),
                    'tools': executor.agents[0].tool_descriptions}

        def terminal(reason):
            m = metrics(); tracker = m['auto_eval_proposition_tracker']
            return {'episode_id': str(episode.episode_id), 'scene_id': episode.scene_id,
                    'instruction': episode.instruction, 'success': bool(m['task_state_success']),
                    'steps': ticks, 'official_metrics': scalar_metrics(), 'stop_reason': reason,
                    'proposition_first_satisfied_at': tracker['proposition_satisfied_at'],
                    'last_proposition_satisfied': [bool(p.is_satisfied) for p in tracker['state_sequence'][-1]],
                    'constraint_validity': np.asarray(m['task_constraint_validation'], dtype=bool).tolist(),
                    'robot_events': events, 'human_events': human_events,
                    'partner': 'official scripted resolver, privileged task plan, current execution only exposed to robot',
                    'partial_observation': bool(args.partial)}

        with contextlib.redirect_stdout(sys.stderr):
            initial = observe()
        emit({'ready': True, 'obs': initial, 'initial_metrics': scalar_metrics(),
              'oracle_plan_for_audit_only': queues, 'temporal_groups_for_audit_only': groups,
              'resolver_barrier_propositions_for_audit_only': barrier_propositions,
              'balanced_assignment_for_audit_only': assignment_audit})
        for line in sys.stdin:
            msg = json.loads(line)
            if msg['cmd'] == 'close':
                break
            if msg['cmd'] == 'finish':
                with contextlib.redirect_stdout(sys.stderr):
                    result = terminal(msg['reason'])
                    if frames:
                        import imageio
                        imageio.mimsave(out / 'replay.mp4', frames, fps=20)
                emit({'result': result, 'frames': len(frames)})
                continue
            assert msg['cmd'] == 'step'
            with contextlib.redirect_stdout(sys.stderr):
                parse_error = None
                oracle_robot = msg.get('oracle', False)
                if oracle_robot:
                    action = oracle_next(0)
                    skill, argument = (action[0], action[1]) if action is not None else ('Wait', None)
                    robot_done = pointers[0] >= len(queues[0])
                elif msg.get('robot_idle'):
                    assert robot_done
                    skill, argument = 'Wait', None
                else:
                    try:
                        parsed = actions_parser([executor.agents[0]], msg['text'], None)
                        assert set(parsed) == {0}
                        skill, argument, error = parsed[0]
                        assert not error
                        assert skill in set(executor.agents[0].tools) | {'Wait', 'Done'}
                        assert skill not in {'Clean', 'Fill', 'Pour', 'PowerOn', 'PowerOff'}
                    except Exception as exc:
                        skill, argument = 'Wait', None
                        parse_error = type(exc).__name__ + ': ' + str(exc)
                start = ticks; response_text = ''; robot_pending = None
                if skill == 'Done':
                    robot_done = True
                if skill not in ('Wait', 'Done'):
                    robot_pending = (skill, argument, '')
                budget = (12 if parse_error else 120) if skill in ('Wait', 'Done') else 1500
                for _ in range(min(budget, max(0, args.deadline-ticks))):
                    if human_pending is None:
                        human_pending = oracle_next(1)
                        if human_pending is not None:
                            human_events.append({'t': ticks, 'skill': human_pending[0], 'argument': human_pending[1]})
                    actions = {}
                    if robot_pending is not None:
                        actions[0] = robot_pending
                    if human_pending is not None:
                        actions[1] = human_pending
                    executor.last_high_level_actions = dict(actions)
                    low, responses = executor.process_high_level_actions(actions, env.get_observations()) if actions else ({}, {})
                    if responses.get(0):
                        response_text = responses[0]; robot_pending = None
                        if oracle_robot:
                            pointers[0] += 1
                    if responses.get(1):
                        human_events[-1].update(response=responses[1], finished_at=ticks)
                        human_pending = None; pointers[1] += 1
                    if not low:
                        low = {0: np.zeros(env.action_space.shape, dtype=np.float32)}
                    obs, _, native_done, _ = env.step(low); env.batch = env.parse_observations(obs)
                    native_terminated = bool(np.asarray(native_done).any())
                    ticks += 1
                    if ticks % 8 == 0:
                        images = camera_images(env.batch)
                        frames.append(np.concatenate([np.asarray(Image.fromarray(images[f'agent_{uid}_third_rgb']).resize((384,384))) for uid in (0,1)], axis=1))
                    if bool(metrics()['task_state_success']) or native_terminated or (skill not in ('Wait', 'Done') and robot_pending is None):
                        break
                if robot_pending is not None:
                    response_text = 'Unsuccessful execution: skill exceeded declared macro budget'
                if parse_error:
                    response_text = 'Invalid action; bounded Wait executed: ' + parse_error
                elif skill == 'Wait':
                    response_text = 'Waited for native simulation steps'
                elif skill == 'Done':
                    response_text = 'Robot declared done'
                event = {'t': start, 'skill': skill, 'argument': argument,
                         'response': response_text, 'duration': ticks-start, 'parse_error': parse_error,
                         'official_metrics_after': scalar_metrics()}
                events.append(event)
                following = observe()
                human_finished = human_pending is None and pointers[1] >= len(queues[1])
                done = bool(metrics()['task_state_success']) or ticks >= args.deadline or native_terminated or (robot_done and human_finished)
            emit({'obs': following, 'event': event, 'done': done, 'robot_done': robot_done, 'native_terminated': native_terminated})
    except Exception:
        emit({'error': traceback.format_exc()})
        raise
    finally:
        if env is not None:
            with contextlib.redirect_stdout(sys.stderr):
                env.env.close()


def parent_main(args):
    root = Path(__file__).resolve().parents[1]; out = Path(args.out).resolve()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    assert not out.exists(), 'Keep every earlier case and do not silently retry'
    out.mkdir(parents=True)
    dataset = Path(args.dataset).resolve()
    with gzip.open(dataset, 'rt') as fp:
        original = [e for e in json.load(fp)['episodes'] if str(e['episode_id']) == args.episode_id]
    assert len(original) == 1
    episode = original[0]
    sources = ['tools/run_official_hard_case_v2.py', 'partnr_bridge/generic_candidate_vlm.py']
    plan = {'declared_at': datetime.now(timezone.utc).isoformat(), 'episode_id': args.episode_id,
            'original_episode_sha256': hashlib.sha256(json.dumps(episode, sort_keys=True).encode()).hexdigest(),
            'dataset_sha256': sha(dataset), 'seed': args.seed, 'policy': args.policy, 'deadline': args.deadline,
            'max_decisions': args.max_decisions, 'partial_observation': bool(args.partial),
            'physical_gpu': 0, 'source_sha256': {n: sha(root/n) for n in sources},
            'new_learning_updates': 0, 'development_only': True,
            'limits': 'Original task, privileged scripted human partner. Resolver action blocks assigned alternately across agents, respecting human-only skills. Partner barriers use resolver-derived predecessor propositions; current partner action shared, future plan hidden. Not real-human or published-baseline reproduction. Partial graph uses simulator segmentation, not learned perception. Generic BASE only; five-glass-trained adapters are not transferable action interfaces.'}
    if args.assets:
        manifest_path = Path(args.assets) / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        assert manifest['stage'] == 'complete'
        for name, entry in manifest['files'].items():
            assert sha(Path(args.assets)/'files'/name) == entry['sha256']
        plan['asset_manifest_sha256'] = sha(manifest_path)
    write(out/'plan.json', plan); write(out/'original_episode.json', episode)
    for name in sources:
        p=out/'source_snapshot'/name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes((root/name).read_bytes())
    state = {'stage': 'loading_policy', 'steps': 0, 'decisions': [], 'policy': args.policy, 'episode_id': args.episode_id}
    write(out/'progress.json', state)
    p = None; started = time.time()
    try:
        policy = None
        if args.policy == 'qwen_base':
            from partnr_bridge.generic_candidate_vlm import GenericCandidateVLM
            setup = json.loads((root/'artifacts/qwen3_vl_download/progress.json').read_text())
            assert setup['stage'] == 'complete'
            policy = GenericCandidateVLM(root/setup['snapshot'], setup['revision'])
            state['model_metadata'] = policy.metadata()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONHASHSEED='0', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
        env['LD_LIBRARY_PATH'] = str(root/'.habitat/lib') + ':' + env.get('LD_LIBRARY_PATH','')
        command = [str(root/'.habitat/bin/python'), '-u', '-m', 'tools.run_official_hard_case_v2', '--native-worker',
                   '--dataset', str(dataset), '--episode-id', args.episode_id, '--seed', str(args.seed), '--out', str(out), '--deadline', str(args.deadline)]
        if args.partial:
            command.append('--partial')
        if args.assets:
            command += ['--assets', str(Path(args.assets).resolve())]
        fp = (out/'worker_stderr.log').open('w')
        p = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=fp, text=True, bufsize=1)
        state.update(stage='initializing_native', native_pid=p.pid)
        write(out/'progress.json', state)

        def read():
            while True:
                line = p.stdout.readline()
                if not line:
                    raise RuntimeError('Native worker stopped; inspect worker_stderr.log')
                if line.startswith(PREFIX):
                    value = json.loads(line[len(PREFIX):])
                    if 'error' in value:
                        raise RuntimeError(value['error'])
                    return value

        def request(value):
            p.stdin.write(json.dumps(value)+'\n'); p.stdin.flush(); return read()

        ready = read(); write(out/'native_ready_audit.json', ready)
        obs = ready['obs']; feedback = []; reason = 'decision_budget'
        state.update(stage='running', native_pid=p.pid, initial_observation_sha256=hashlib.sha256(json.dumps(obs,sort_keys=True).encode()).hexdigest())
        write(out/'progress.json', state)
        robot_finished = False; model_calls = 0
        for index in range(args.max_decisions + args.deadline//120 + 2):
            state.update(stage='generating', decision_index=index); write(out/'progress.json', state)
            generation = None
            if policy is None:
                response = request({'cmd': 'step', 'oracle': True})
            elif robot_finished:
                response = request({'cmd': 'step', 'robot_idle': True})
            else:
                if model_calls >= args.max_decisions:
                    break
                inputs = {**obs, 'feedback': feedback[-8:]}
                generation = policy.generate_action(inputs)
                model_calls += 1
                record_path=out/'generations'/f'{index:03d}.json'; write(record_path, generation)
                jpeg = base64.b64decode(obs['rgb_jpeg']); ip=out/'rgb'/f'{index:03d}.jpg'; ip.parent.mkdir(exist_ok=True); ip.write_bytes(jpeg)
                response = request({'cmd': 'step', 'text': generation['text']})
            event = response['event']; feedback.append({k:event[k] for k in ['skill','argument','response','duration']})
            state['decisions'].append(event); state.update(stage='running', steps=event['t']+event['duration'])
            write(out/'progress.json', state)
            print('OFFICIAL_HARD_ACTION',args.policy,args.episode_id,index,event['skill'],state['steps'],flush=True)
            obs = response['obs']
            robot_finished = response['robot_done']
            if response['done']:
                reason = 'native_success' if event['official_metrics_after']['task_state_success'] else 'native_termination' if response['native_terminated'] else 'deadline' if state['steps'] >= args.deadline else 'both_agents_done'
                break
        result = request({'cmd':'finish','reason':reason})
        write(out/'result.json',result)
        assert sum(x['duration'] for x in state['decisions']) == result['result']['steps']
        p.stdin.write(json.dumps({'cmd':'close'})+'\n'); p.stdin.flush(); assert p.wait(timeout=60)==0
        state.update(stage='complete',result=result['result'],frames=result['frames'],wall_seconds=time.time()-started,
                     source_unchanged=all(sha(root/name)==expected for name,expected in plan['source_sha256'].items()),
                     result_sha256=sha(out/'result.json'), video_sha256=sha(out/'replay.mp4') if result['frames'] else None)
        assert state['source_unchanged']; write(out/'progress.json',state)
    except Exception:
        state.update(stage='failed',error=traceback.format_exc(),wall_seconds=time.time()-started);write(out/'progress.json',state)
        raise
    finally:
        if p is not None and p.poll() is None:
            p.terminate()


def main():
    p=argparse.ArgumentParser();p.add_argument('--native-worker',action='store_true');p.add_argument('--dataset',required=True)
    p.add_argument('--episode-id',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',required=True)
    p.add_argument('--policy',choices=['qwen_base','oracle'],default='qwen_base');p.add_argument('--partial',action='store_true')
    p.add_argument('--assets')
    p.add_argument('--deadline',type=int,default=20000);p.add_argument('--max-decisions',type=int,default=100)
    a=p.parse_args();native_main(a) if a.native_worker else parent_main(a)


if __name__=='__main__':
    main()
