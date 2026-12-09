"""Save full training state and load the EMA or live leader policy."""

from dataclasses import asdict
from pathlib import Path
import random

import numpy as np
import torch

from ..tasks.mdp import OBS_DIM
from ..tasks.state import ACTION_DIM
from .config import SuperSapgCfg
from .networks import AnchoredSapgActor

CHECKPOINT_VERSION = 5


def read_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if state["version"] == 3:
        # Version 3 used the same MLP weights and stored its reset mask separately.
        state["cfg"].update(actor_network="mlp", actor_rnn_units=768)
        if "obs_history" in state:
            initialized = ~(state["done"] | state.pop("history_reset"))
            state["actor_state"] = state.pop("obs_history"), initialized
        state["version"] = 4
    if state["version"] == 4:
        state["cfg"].update(actor_layer_norm=False, critic_layer_norm=False)
        state["cfg"].pop("lr_decay_iters", None)
        if "optimizers" in state:
            state["optimizers"] = {key: {"adam": value} for key, value in state["optimizers"].items()}
        state["version"] = CHECKPOINT_VERSION
    if state["version"] != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported Super SAPG checkpoint version {state['version']}")
    state["cfg"].pop("hidden_weight_decay", None)
    return state


def load_actor(path, device, ema=True):
    state = read_checkpoint(path)
    cfg = SuperSapgCfg(**state["cfg"])
    weights = state["ema"]["actor"] if ema else state["modules"]["actor"]
    return restore_actor(cfg, weights, device)


def restore_actor(cfg, weights, device):
    # Fork CPU RNG because initialization is immediately replaced by checkpoint weights.
    with torch.random.fork_rng(devices=[]):
        actor = AnchoredSapgActor(OBS_DIM, ACTION_DIM, cfg)
    actor.load_state_dict(weights)
    return actor.to(device).requires_grad_(False).eval()


def save_training(runner, path, *, include_replay=False):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    state = {
        "version": CHECKPOINT_VERSION, "cfg": asdict(runner.cfg),
        "modules": {key: model.state_dict() for key, model in runner.modules.items()},
        "optimizers": {
            key: {name: optimizer.state_dict() for name, optimizer in optimizers.items()}
            for key, optimizers in runner.optimizers.items()
        },
        "ema": runner.policy_ema.state_dict(),
        "iteration": runner.iteration, "sim_steps": runner.sim_steps, "collect_credit": runner.collect_credit,
        "nonfinite": runner.nonfinite, "episode_return": runner.episode_return, "episode_length": runner.episode_length,
        "completed_episodes": runner.completed_episodes,
        "group_totals": runner.group_totals, "group_sample_steps": runner.group_sample_steps,
        "env": runner.env.get_env_state(), "obs": runner.obs, "done": runner.done,
        "actor_state": runner.actor_state,
        "env_obs": runner.env.obs_buf, "env_control_steps": runner.env.control_steps,
        "rng": {
            "python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
        },
    }
    if include_replay:
        state["replay"] = runner.buffer.state_dict()
    torch.save(state, tmp)
    tmp.replace(path)


def _restore_optimizer(optimizer, state):
    # Keep the current schedule, decay and CUDA acceleration settings.
    groups = optimizer.param_groups
    optimizer.load_state_dict(state)
    for options, restored in zip(groups, optimizer.param_groups):
        for name in ("lr", "capturable", "fused", "weight_decay"):
            restored[name] = options[name]
        for parameter in restored["params"]:
            if parameter in optimizer.state:
                step_device = parameter.device if restored["fused"] or restored["capturable"] else "cpu"
                steps = optimizer.state[parameter]
                steps["step"] = steps["step"].to(step_device)


def restore_training(runner, path):
    state = read_checkpoint(path)
    matching = ("num_envs", "seed", "failure_head", "holdout_fraction",
                "actor_network", "actor_history_len", "actor_mlp_hidden", "actor_layer_norm", "critic_layer_norm")
    if runner.cfg.actor_network == "lstm":
        matching += ("actor_rnn_units",)
    if "replay" in state:
        matching += ("buffer_steps",)
    for name in matching:
        expected = state["cfg"][name]
        if expected != getattr(runner.cfg, name):
            raise ValueError(f"Training checkpoint requires matching {name} (checkpoint has {expected})")
    for key, optimizers in runner.optimizers.items():
        if optimizers.keys() != state["optimizers"][key].keys():
            raise ValueError(f"Training checkpoint requires matching {key} optimizers "
                             f"(checkpoint has {sorted(state['optimizers'][key])})")
    for key, model in runner.modules.items():
        model.load_state_dict(state["modules"][key])
    for key, optimizers in runner.optimizers.items():
        for name, optimizer in optimizers.items():
            _restore_optimizer(optimizer, state["optimizers"][key][name])
        runner.nonfinite[key].copy_(state["nonfinite"][key])
    runner.policy_ema.load_state_dict(state["ema"])
    runner.buffer.load_state_dict(state.get("replay", {"size": 0, "ptr": 0, "data": {}}))
    # Use the task's own state restoration API, preserving its reset handling.
    runner.env.set_env_state(state["env"])
    runner.env.obs_buf.copy_(state["env_obs"])
    runner.env.control_steps = state["env_control_steps"]
    runner.obs = state["obs"].to(runner.device)
    runner.done = state["done"].to(runner.device)
    runner.actor_state = tuple(part.to(runner.device) for part in state["actor_state"])
    runner.episode_return.copy_(state["episode_return"])
    runner.episode_length.copy_(state["episode_length"])
    completed_episodes = state.get("completed_episodes")
    if completed_episodes is not None and completed_episodes.shape == runner.completed_episodes.shape:
        runner.completed_episodes.copy_(completed_episodes)
    else:
        # Legacy episode totals include followers and cannot be converted to leader-only totals.
        runner.completed_episodes.zero_()
    if "group_totals" in state:
        runner.group_totals.copy_(state["group_totals"])
    else:
        runner.group_totals.zero_()
    runner.group_sample_steps = state.get("group_sample_steps", 0)
    runner.iteration, runner.sim_steps = state["iteration"], state["sim_steps"]
    runner.collect_credit = state["collect_credit"]
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
