"""Initialize the official PARTNR environment and execute concurrent oracle skills."""
import os
import sys
from pathlib import Path
import numpy as np

def initialize(repo, dataset="ci", seed=47668090, output=None, episode_index=0, minimal_sensors=False):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("This project must run with CUDA_VISIBLE_DEVICES=0")
    repo=Path(repo).resolve()
    os.chdir(repo)
    sys.path.insert(0,str(repo))
    from hydra import initialize_config_dir,compose
    from omegaconf import open_dict,OmegaConf
    from habitat_llm.utils import setup_config
    from habitat_llm.agent.env import EnvironmentInterface,register_actions,register_measures,register_sensors
    from habitat_llm.agent.env.dataset import CollaborationDatasetV0
    from habitat_llm.planner.planner import Planner
    from habitat_llm.utils.sim import init_agents
    import torch
    torch.set_num_threads(2)
    overrides=["device=cpu",
        "habitat.dataset.data_path="+("data/datasets/partnr_episodes/v0_0/ci.json.gz" if dataset=="ci" else str(dataset)),
        "habitat.dataset.scenes_dir=data/hssd-partnr-ci",
        "+habitat.dataset.metadata.metadata_folder=data/hssd-partnr-ci/metadata",
        "habitat.simulator.agents.agent_1.articulated_agent_urdf=data/humanoids/humanoid_data/female_0/female_0.urdf",
        "habitat.simulator.agents.agent_1.motion_data_path=data/humanoids/humanoid_data/female_0/female_0_motion_data_smplx.pkl",
        "habitat.environment.iterator_options.shuffle=False",
        "habitat.simulator.habitat_sim_v0.gpu_device_id=0",
        "habitat_baselines.torch_gpu_id=0",
        "agent@evaluation.agents.agent_0.config=oracle_rearrange_agent_motortoolsonly",
        "agent@evaluation.agents.agent_1.config=oracle_rearrange_object_states_agent_motortoolsonly"]
    with initialize_config_dir(version_base=None,config_dir=str(repo/"habitat_llm/conf")):
        config=compose(config_name="examples/planner_multi_agent_demo_config.yaml",overrides=overrides)
    with open_dict(config):
        config.hydra={"runtime":{"output_dir":str(output or repo/"outputs/hri_poc")}}
        config.paths.results_dir=str(output or repo/"outputs/hri_poc")
        config.evaluation.save_video=True
        config.trajectory.save=False
        if minimal_sensors:
            # Oracle motor skills and the GT graph do not consume RGB-D; retain
            # the actual RGB view used by the VLM and the two replay cameras.
            for agent in config.habitat.simulator.agents.values():
                sensors=agent.sim_sensors
                for key in list(sensors):
                    if key!='third_rgb_sensor':del sensors[key]
                sensors.third_rgb_sensor.height=256
                sensors.third_rgb_sensor.width=256
            config.habitat.gym.obs_keys=[k for k in config.habitat.gym.obs_keys if
                (not any(word in k for word in ['rgb','depth','panoptic','humanoid_detector'])) or k.endswith('third_rgb')]
            for key in list(config.habitat.task.lab_sensors):
                if 'humanoid_detector' in key:del config.habitat.task.lab_sensors[key]
    config=setup_config(config,seed)
    register_sensors(config);register_actions(config);register_measures(config)
    dataset_obj=CollaborationDatasetV0(config.habitat.dataset)
    if episode_index is not None:dataset_obj.episodes=[dataset_obj.episodes[episode_index]]
    env=EnvironmentInterface(config,dataset=dataset_obj)
    planner=Planner(config.evaluation.planner.plan_config,env)
    planner.agents=init_agents(config.evaluation.agents,env)
    for agent in planner.agents:agent.reset()
    return env,planner,config

def camera_images(observations):
    result={}
    for key,value in observations.items():
        if "rgb" in key and "depth" not in key:
            arr=value.detach().cpu().numpy() if hasattr(value,"detach") else np.asarray(value)
            if arr.ndim==4:arr=arr[0]
            if arr.ndim==3 and arr.shape[-1] in (3,4):result[key]=arr[:,:,:3].astype(np.uint8)
    return result

def execute_concurrent(env,planner,actions,limit=1500,capture=None):
    pending=dict(actions);responses={};steps={};observations=env.get_observations()
    elapsed=0
    while pending and elapsed<limit:
        low,reply=planner.process_high_level_actions(pending,observations)
        for uid,message in reply.items():
            if message:
                responses[uid]=message;steps[uid]=elapsed+1;pending.pop(uid,None)
        if not low:
            if pending:raise RuntimeError("No low-level actions for pending skills: "+str(reply))
            break
        obs,reward,done,info=env.step(low)
        observations=env.parse_observations(obs)
        env.batch=observations
        elapsed+=1
        if capture and (elapsed%4==0 or not pending):capture(observations,elapsed)
    for uid in pending:responses[uid]="Timeout";steps[uid]=elapsed
    return {"responses":responses,"steps_per_agent":steps,"elapsed_steps":elapsed}
