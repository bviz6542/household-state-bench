"""Native PARTNR bootstrap for the custom dinner demonstration (not a benchmark).

Only Bread_5 is instantiated by the bootstrap dataset. The dinner adapter adds
its independently prepared food/table objects and judges DinnerWorkflow later.
Native dependencies are imported only inside initialize_dinner.
"""
from __future__ import annotations

import copy
import gzip
import json
import os
from pathlib import Path
import sys


DINING_TABLE_HANDLE = "0239c03b6896e4e4fad328885cf078995c913046_:0000"
BREAD_HANDLE = "Bread_5_:0000"


def _asset_config_directories(assets):
    assets = Path(assets).resolve()
    manifest = json.loads((assets / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("stage") != "complete":
        raise ValueError("Dinner asset manifest is not complete")
    configs = []
    for value in manifest["objects"].values():
        config = (assets / value["config"]).resolve()
        if assets not in config.parents or not config.is_file():
            raise ValueError(f"Missing or out-of-root dinner object config: {config}")
        configs.append(config)
    bread = manifest["objects"]["bread"]
    if bread["template"] != "Bread_5":
        raise ValueError("Bootstrap expects the prepared Bread_5 template")
    return sorted({str(path.parent) for path in configs})


def build_bootstrap_dataset(root, assets, out):
    """Write a NEW one-object dataset; do not alter the official episode file.

    Bread borrows episode536's tray transform and initial bench receptacle.
    Its sole bootstrap goal is the known household table_10. These synthetic
    goals initialize evaluation internals; they do not encode dinner success.
    """
    root, out = Path(root).resolve(), Path(out).resolve()
    paths = _asset_config_directories(assets)
    source = root / "partnr_data/v0_0/train_2k.json.gz"
    document = json.loads(gzip.decompress(source.read_bytes()))
    matches = [e for e in document["episodes"] if str(e["episode_id"]) == "536"]
    if len(matches) != 1:
        raise ValueError("Expected exactly one source episode536")
    original = matches[0]
    if str(original["scene_id"]) != "102817140":
        raise ValueError("Unexpected dinner source scene")
    tray_template = "cb84dcea9f11b0699855eed316a11f1cae277490.object_config.json"
    trays = [entry for entry in original["rigid_objs"] if Path(entry[0]).name == tray_template]
    if len(trays) != 1:
        raise ValueError("Expected the original episode536 tray transform")
    tray_handle = "cb84dcea9f11b0699855eed316a11f1cae277490_:0000"
    episode = copy.deepcopy(original)
    episode["episode_id"] = "dinner_bootstrap_536"
    episode["additional_obj_config_paths"] = paths
    episode["rigid_objs"] = [["Bread_5.object_config.json", copy.deepcopy(trays[0][1])]]
    episode["name_to_receptacle"] = {BREAD_HANDLE: original["name_to_receptacle"][tray_handle]}
    episode["object_states"] = {}
    episode["targets"] = {}
    episode["markers"] = []
    episode["target_receptacles"] = []
    episode["goal_receptacles"] = []
    episode["evaluation_propositions"] = [{
        "function_name": "is_on_top",
        "args": {"object_handles": [BREAD_HANDLE],
                 "receptacle_handles": [DINING_TABLE_HANDLE],
                 "number": 1, "is_same_receptacle": False}}]
    episode["evaluation_proposition_dependencies"] = []
    episode["evaluation_constraints"] = [
        {"type": "TemporalConstraint", "args": {"dag_edges": [], "n_propositions": 1}},
        {"type": "TerminalSatisfactionConstraint",
         "args": {"proposition_indices": [0], "n_propositions": None}}]
    episode["instruction"] = "Dinner bootstrap only: put the bread on the main dining table."
    episode["info"] = {"object_labels": {}, "task_gen": "custom_dinner_bootstrap",
                       "source_episode_id": "536", "bootstrap_only": True,
                       "initial_state": [{"number": 1, "object_classes": ["bread"],
                                          "furniture_names": ["bench_0"],
                                          "allowed_regions": ["bedroom_1"]}]}
    result = {key: copy.deepcopy(value) for key, value in document.items() if key != "episodes"}
    result["episodes"] = [episode]
    out.mkdir(parents=True, exist_ok=True)
    dataset = out / "dinner_bootstrap_dataset.json.gz"
    dataset.write_bytes(gzip.compress(json.dumps(result).encode("utf-8"), mtime=0))
    return dataset, episode, paths


def initialize_dinner(root, assets, out, seed):
    """Return (env, planner, cfg, episode) with Spot + kinematic humanoid.

    Mirrors the established official-case Hydra setup, replacing both object
    search-path lists with prepared dinner config directories. Rendering remains
    on device0. The caller owns stepping, rendering, and closing env.env.
    """
    root, assets, out = Path(root).resolve(), Path(assets).resolve(), Path(out).resolve()
    dataset, _, asset_paths = build_bootstrap_dataset(root, assets, out)
    repo = (root / "third_party/partnr-planner").resolve()
    os.chdir(repo)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict
    from habitat_llm.utils import setup_config
    from habitat_llm.agent.env import (
        EnvironmentInterface, register_actions, register_measures, register_sensors,
    )
    from habitat_llm.agent.env.dataset import CollaborationDatasetV0
    from habitat_llm.planner.planner import Planner
    from habitat_llm.utils.sim import init_agents

    torch.set_num_threads(2)
    overrides = [
        "device=cpu", "habitat.dataset.data_path=" + str(dataset),
        "habitat.dataset.scenes_dir=data/hssd-partnr-ci",
        "+habitat.dataset.metadata.metadata_folder=data/hssd-partnr-ci/metadata",
        "habitat.simulator.agents.agent_1.articulated_agent_urdf=data/humanoids/humanoid_data/female_0/female_0.urdf",
        "habitat.simulator.agents.agent_1.motion_data_path=data/humanoids/humanoid_data/female_0/female_0_motion_data_smplx.pkl",
        "habitat.environment.iterator_options.shuffle=False",
        "habitat.simulator.habitat_sim_v0.gpu_device_id=0",
        "habitat_baselines.torch_gpu_id=0",
        "agent@evaluation.agents.agent_0.config=oracle_rearrange_agent_motortoolsonly",
        "agent@evaluation.agents.agent_1.config=oracle_rearrange_object_states_agent_motortoolsonly",
        "world_model.partial_obs=False",
    ]
    with initialize_config_dir(version_base=None, config_dir=str(repo / "habitat_llm/conf")):
        cfg = compose(config_name="examples/planner_multi_agent_demo_config.yaml", overrides=overrides)
    with open_dict(cfg):
        cfg.hydra = {"runtime": {"output_dir": str(out)}}
        cfg.paths.results_dir = str(out)
        cfg.evaluation.save_video = False
        cfg.trajectory.save = False
        cfg.habitat.environment.max_episode_steps = 100000
        cfg.habitat.simulator.additional_object_paths = asset_paths
    cfg = setup_config(cfg, int(seed))
    register_sensors(cfg)
    register_actions(cfg)
    register_measures(cfg)
    data = CollaborationDatasetV0(cfg.habitat.dataset)
    if len(data.episodes) != 1:
        raise ValueError("Dinner bootstrap must contain exactly one episode")
    episode = data.episodes[0]
    episode.additional_obj_config_paths = asset_paths
    env = EnvironmentInterface(cfg, dataset=data)
    try:
        planner = Planner(cfg.evaluation.planner.plan_config, env)
        planner.agents = init_agents(cfg.evaluation.agents, env)
        for agent in planner.agents:
            agent.reset()
    except BaseException:
        env.env.close()
        raise
    return env, planner, cfg, episode


def get_all_furnitures(env):
    """Expose full native station aliases and handles for station binding."""
    graph = env.full_world_graph
    return [{"name": node.name, "handle": node.sim_handle,
             "properties": dict(node.properties)} for node in graph.get_all_furnitures()]
