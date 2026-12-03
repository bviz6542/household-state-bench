"""Explicit native-path adapter and nonnative scene-survey dataset construction.

Importing this module uses only the standard library. Native imports occur only
inside initialize_native_scene(), called by a separately reviewed one-shot
worker after the root freezes a plan. No model or old four-GPU runner is used.
The survey has no task objects or goals; it cannot be a benchmark success run.
"""
from __future__ import annotations

from copy import deepcopy
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys


SCENE_ID = "102817140"
RUNTIME_KEYS = {"partnr_root", "scenes_dir", "humanoid_urdf", "humanoid_motion",
                "dataset", "metadata_root", "upstream_handoff_root", "native_python", "output"}
OPTIONAL_RUNTIME_KEYS = {"object_template_dirs"}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def build_scene_survey_dataset(source_payload, source_episode_id, survey_episode_id):
    """Keep the declared source house/agent scaffold, remove every old task object.

    This is a NEW geometry survey episode, not a copy of a prior task rollout.
    The actual native reset/agent positions depend on a separately frozen seed.
    No source pose is assigned to a refined object. There is no goal state,
    human action dispatch, task score or physical feasibility claim here.
    """
    if not isinstance(source_payload, dict) or not isinstance(source_payload.get("episodes"), list):
        raise ValueError("Expected the source dataset JSON object with episodes")
    source_id, survey_id = str(source_episode_id), str(survey_episode_id)
    if not re.fullmatch(r"survey_[A-Za-z0-9_]+", survey_id) or survey_id == source_id:
        raise ValueError("A distinct survey_* episode identity is required")
    candidates = [e for e in source_payload["episodes"] if str(e.get("episode_id")) == source_id]
    if len(candidates) != 1 or str(candidates[0].get("scene_id")) != SCENE_ID:
        raise ValueError("Exactly one declared source episode from house 102817140 is required")
    episode = deepcopy(candidates[0])
    episode["episode_id"] = survey_id
    episode["rigid_objs"] = []
    episode["targets"] = {}
    episode["markers"] = []
    episode["target_receptacles"] = []
    episode["goal_receptacles"] = []
    episode["name_to_receptacle"] = {}
    episode["evaluation_propositions"] = []
    episode["evaluation_proposition_dependencies"] = []
    episode["evaluation_constraints"] = []
    episode["object_states"] = {}
    episode["additional_obj_config_paths"] = []
    episode["info"] = {"task_gen": "household_state_bench_scene_geometry_survey",
                       "object_labels": {}, "initial_state": []}
    episode["instruction"] = (
        "Geometry survey only. Do not execute a household task, human plan, motor action or model inference."
    )
    return {"config": deepcopy(source_payload.get("config")), "episodes": [episode]}


def write_survey_dataset(path, payload):
    """Exclusive deterministic serialization; cannot overwrite earlier evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    data = gzip.compress(raw, mtime=0)
    with path.open("xb") as stream:
        stream.write(data)
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
            "episodes": 1, "task_objects": 0, "task_goals": 0,
            "scope": "Scene survey scaffold only, never a revised task episode"}


def validate_runtime_paths(runtime, require_exists=False):
    """Validate an explicit binding. Never guess a Python/data/scene root."""
    if not isinstance(runtime, dict) or not RUNTIME_KEYS <= set(runtime) <= RUNTIME_KEYS | OPTIONAL_RUNTIME_KEYS:
        raise ValueError("Runtime bindings require exactly the declared explicit paths")
    for key in RUNTIME_KEYS:
        if not isinstance(runtime[key], str) or not runtime[key].strip():
            raise ValueError("Runtime path is missing: " + key)
        if require_exists and key != "output" and not Path(runtime[key]).exists():
            raise ValueError("Runtime input does not exist: " + key + "=" + runtime[key])
    directories = runtime.get("object_template_dirs", [])
    if not isinstance(directories, list) or not all(isinstance(p, str) and p.strip() for p in directories):
        raise ValueError("object_template_dirs must be explicit directory strings")
    if require_exists:
        for directory in directories:
            if not Path(directory).is_dir():
                raise ValueError("Missing object template directory: " + directory)
    return deepcopy(runtime)


def resolve_asset_reference(reference, repository_root, upstream_handoff_root):
    """Resolve only a pinned repository or upstream-handoff file, never arbitrary paths."""
    if not isinstance(reference, dict) or not {"root_namespace", "path", "sha256"} <= set(reference):
        raise ValueError("Asset reference needs namespace, path and SHA256")
    roots = {"repository": Path(repository_root), "upstream_handoff": Path(upstream_handoff_root)}
    namespace = reference["root_namespace"]
    if namespace not in roots:
        raise ValueError("Unknown asset root namespace")
    text = reference["path"]
    if not isinstance(text, str) or not text or "\\" in text or ":" in text:
        raise ValueError("Unsafe relative asset path")
    relative = PurePosixPath(text)
    if relative.is_absolute() or any(p in ("", ".", "..") for p in text.split("/")):
        raise ValueError("Unsafe relative asset path")
    root = roots[namespace].resolve()
    path = root.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Missing asset file or asset symlink escapes its declared root: " + text)
    if digest(path) != reference["sha256"]:
        raise ValueError("Asset source bytes differ: " + text)
    return path


def initialize_native_scene(runtime, survey_dataset, episode_id, seed, output, create_executor=False,
                            initialization_audit=None):
    """Initialize ONE scene: default GPU0 or separately qualified explicit GPU2.

    This function imports Habitat/Torch, so callers must pass the launch gate
    before invoking it. It never launches a subprocess, samples a policy, steps
    an environment or creates StateEngine (which would dispatch human work).
    Native EnvironmentInterface.reset() still performs its own initialization;
    callers must report that initialization rather than claiming no simulation.
    """
    runtime = validate_runtime_paths(runtime, require_exists=True)
    if type(seed) is not int or seed < 0 or type(create_executor) is not bool:
        raise ValueError("Native seed and executor setting must be explicit")
    if os.environ.get("PYTHONPATH") or os.environ.get("PYTHONHOME"):
        raise ValueError("Native PYTHONPATH/PYTHONHOME must remain clear of system overlays")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu2_execution = None
    if os.environ.get('HSB_PRO6000_GPU_PROFILE') is not None:
        from .pro6000_gpu_profile_v1 import (profile_from_environment, verified_mapping_proof,
                                            MAPPING_PATH_ENV, MAPPING_SHA_ENV)
        route = profile_from_environment()
        proof = verified_mapping_proof(os.environ[MAPPING_PATH_ENV], os.environ[MAPPING_SHA_ENV])
        gpu2_execution = dict(profile=route['name'], physical_gpu=2, gpu_uuid=route['gpu_uuid'],
            actual_process_cuda_visible_devices=visible, mapping_proof=proof,
            torch_computation_device='cpu', native_Torch_CUDA_context_requested=False,
            identity_scope='Exact UUID visibility plus separately qualified driver EGL/CUDA mapping; not guessed from ordinal')
    if visible != "0" and not (isinstance(visible, str) and re.fullmatch(r"GPU-[0-9a-fA-F-]+", visible)):
        raise ValueError("Exactly physical GPU0 (or its reviewed single UUID) must be visible")
    if not Path(sys.executable).resolve().samefile(Path(runtime["native_python"]).resolve()):
        raise ValueError("The running interpreter differs from the frozen native interpreter")
    dataset = Path(survey_dataset).resolve()
    if not dataset.is_file():
        raise ValueError("Authored survey dataset does not exist")
    with gzip.open(dataset, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    survey_matches = [e for e in payload["episodes"] if str(e.get("episode_id")) == str(episode_id)]
    if len(survey_matches) != 1 or survey_matches[0].get("rigid_objs") != []:
        raise ValueError("The scene survey must contain exactly one declared empty-movable episode")
    # CollaborationDatasetV0.apply_scene_dir_prefix rewrites the legacy source
    # field to scenes_dir/basename. Verify that exact final path before imports
    # rather than relying on a coincidental data/ symlink under PARTNR cwd.
    source_scene = survey_matches[0]["scene_dataset_config"]
    scene_file = (Path(runtime["scenes_dir"]) / Path(source_scene).name).resolve()
    if not scene_file.is_file():
        raise ValueError("Explicit scene dataset configuration is missing: " + str(scene_file))
    repository = Path(runtime["partnr_root"]).resolve()
    os.chdir(repository)
    if str(repository) not in sys.path:
        sys.path.insert(0, str(repository))
    # Keep every third-party/native import inside the explicit native operation.
    audit = initialization_audit if initialization_audit is not None else {}
    audit["scene_config_binding"] = {"source_episode_field": source_scene,
        "actual_resolved_path": str(scene_file), "sha256": digest(scene_file)}
    if gpu2_execution is not None:
        audit["gpu2_execution"] = gpu2_execution
    audit["native_imports_started"] = True
    import torch
    import habitat
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict
    from habitat_llm.utils import setup_config
    from habitat_llm.agent.env import EnvironmentInterface, register_actions, register_measures, register_sensors
    from habitat_llm.agent.env.dataset import CollaborationDatasetV0

    torch.set_num_threads(2)
    overrides = [
        "device=cpu", "habitat.dataset.data_path=" + str(dataset),
        "habitat.dataset.scenes_dir=" + str(Path(runtime["scenes_dir"]).resolve()),
        "+habitat.dataset.metadata.metadata_folder=" + str(Path(runtime["metadata_root"]).resolve()),
        "habitat.simulator.agents.agent_1.articulated_agent_urdf=" + str(Path(runtime["humanoid_urdf"]).resolve()),
        "habitat.simulator.agents.agent_1.motion_data_path=" + str(Path(runtime["humanoid_motion"]).resolve()),
        "habitat.environment.iterator_options.shuffle=False",
        "habitat.simulator.habitat_sim_v0.gpu_device_id=0", "habitat_baselines.torch_gpu_id=0",
        "agent@evaluation.agents.agent_0.config=oracle_rearrange_agent_motortoolsonly",
        "agent@evaluation.agents.agent_1.config=oracle_rearrange_object_states_agent_motortoolsonly",
        "world_model.partial_obs=False",
    ]
    with initialize_config_dir(version_base=None, config_dir=str(repository / "habitat_llm/conf")):
        config = compose(config_name="examples/planner_multi_agent_demo_config.yaml", overrides=overrides)
    with open_dict(config):
        config.hydra = {"runtime": {"output_dir": str(Path(output).resolve())}}
        config.paths.results_dir = str(Path(output).resolve())
        config.evaluation.save_video = False
        config.trajectory.save = False
        config.habitat.environment.max_episode_steps = 20000
        config.habitat.simulator.additional_object_paths = [str(Path(p).resolve()) for p in runtime.get("object_template_dirs", [])]
    config = setup_config(config, seed)
    if gpu2_execution is not None:
        actual_gpu_id = int(config.habitat.simulator.habitat_sim_v0.gpu_device_id)
        if actual_gpu_id != 0:
            raise ValueError('GPU2 UUID-visible EGL route must retain qualified CUDA logical zero')
        gpu2_execution['actual_habitat_config_gpu_device_id'] = actual_gpu_id
    register_sensors(config)
    register_actions(config)
    register_measures(config)
    data = CollaborationDatasetV0(config.habitat.dataset)
    matches = [e for e in data.episodes if str(e.episode_id) == str(episode_id)]
    if len(matches) != 1:
        raise ValueError("Expected exactly one authored survey episode")
    if Path(matches[0].scene_dataset_config).resolve() != scene_file:
        raise ValueError("Loaded native dataset changed the explicit scene configuration binding")
    data.episodes = matches
    environment = gym_environment = None
    try:
        # Own the Gym wrapper before EnvironmentInterface.reset() so an interface
        # initialization error can still close a successfully created simulator.
        audit["environment_constructor_calls"] = 1
        gym_environment = habitat.registry.get_env("GymHabitatEnv")(config=config, dataset=data)
        audit["environment_constructor_returned"] = True
        audit["interface_constructor_calls"] = 1
        environment = EnvironmentInterface(config, dataset=data, init_env=False,
                                           gym_habitat_env=gym_environment)
        audit["interface_reset_completed"] = True
        executor = None
        if create_executor:
            from habitat_llm.planner.planner import Planner
            from habitat_llm.utils.sim import init_agents
            executor = Planner(config.evaluation.planner.plan_config, environment)
            executor.agents = init_agents(config.evaluation.agents, environment)
            for agent in executor.agents:
                agent.reset()
        return environment, executor, matches[0]
    except BaseException:
        owner = environment.env if environment is not None else gym_environment
        if owner is not None:
            try:
                owner.close()
                audit["exception_cleanup_closed_environment"] = True
            except BaseException as cleanup_error:
                audit["exception_cleanup_error"] = repr(cleanup_error)
        else:
            audit["exception_cleanup_scope"] = "Constructor did not return an owned wrapper; process exit must release partial native resources"
        raise
