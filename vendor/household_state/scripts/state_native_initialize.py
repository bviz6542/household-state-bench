"""Native PARTNR initialization with a separate authored-object metadata tree.

The initialization mirrors tools.run_official_hard_case_v2.initialize.  The
frozen source and old experiments are untouched.  Metadata is the only new
configuration input; navigation, grasping and furniture placement remain the
installed native oracle skills.
"""
import json
import os
from pathlib import Path
import sys


def initialize(root, dataset, episode_id, output, seed, assets, metadata):
    repo = (root / "third_party/partnr-planner").resolve()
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
    overrides = ["device=cpu", "habitat.dataset.data_path=" + str(dataset),
        "habitat.dataset.scenes_dir=data/hssd-partnr-ci",
        "+habitat.dataset.metadata.metadata_folder=" + str(metadata),
        "habitat.simulator.agents.agent_1.articulated_agent_urdf=data/humanoids/humanoid_data/female_0/female_0.urdf",
        "habitat.simulator.agents.agent_1.motion_data_path=data/humanoids/humanoid_data/female_0/female_0_motion_data_smplx.pkl",
        "habitat.environment.iterator_options.shuffle=False", "habitat.simulator.habitat_sim_v0.gpu_device_id=0",
        "habitat_baselines.torch_gpu_id=0",
        "agent@evaluation.agents.agent_0.config=oracle_rearrange_agent_motortoolsonly",
        "agent@evaluation.agents.agent_1.config=oracle_rearrange_object_states_agent_motortoolsonly",
        "world_model.partial_obs=False"]
    with initialize_config_dir(version_base=None, config_dir=str(repo / "habitat_llm/conf")):
        config = compose(config_name="examples/planner_multi_agent_demo_config.yaml", overrides=overrides)
    manifest = json.loads((Path(assets) / "manifest.json").read_text())
    paths = sorted({str((Path(assets) / "files" / name).parent) for name in manifest["template_config_paths"].values()})
    with open_dict(config):
        config.hydra = {"runtime": {"output_dir": str(output)}}
        config.paths.results_dir = str(output)
        config.evaluation.save_video = False
        config.trajectory.save = False
        config.habitat.environment.max_episode_steps = 20000
        config.habitat.simulator.additional_object_paths = paths
    config = setup_config(config, seed)
    register_sensors(config); register_actions(config); register_measures(config)
    data = CollaborationDatasetV0(config.habitat.dataset)
    matches = [e for e in data.episodes if str(e.episode_id) == str(episode_id)]
    assert len(matches) == 1, "Expected exactly one authored episode"
    matches[0].additional_obj_config_paths = paths
    data.episodes = matches
    env = EnvironmentInterface(config, dataset=data)
    executor = Planner(config.evaluation.planner.plan_config, env)
    executor.agents = init_agents(config.evaluation.agents, env)
    for agent in executor.agents:
        agent.reset()
    return env, executor, matches[0]
