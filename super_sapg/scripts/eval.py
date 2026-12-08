"""Play a Super SAPG checkpoint through the repository's original SAPG player."""

from bisect import bisect_left
from copy import deepcopy
import csv
import fcntl
import math
from pathlib import Path
import re

import hydra
from omegaconf import DictConfig

from ..algorithm.config import SuperSapgCfg
from ..tasks.env import prepare_isaacgym


def checkpoint_training_hours(checkpoint: Path):
    from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader

    match = re.fullmatch(r"model_(\d+)\.pt", checkpoint.name)
    if match is None:
        raise ValueError(f"CSV export expects a numbered checkpoint: {checkpoint.name}")
    iteration = int(match.group(1))

    times = {}
    for event_file in sorted(checkpoint.parent.glob("events.out.tfevents.*")):
        for event in LegacyEventFileLoader(str(event_file)).Load():
            if event.summary.value:
                # Training writes TensorBoard steps before incrementing the iteration count.
                times[event.step + 1] = event.wall_time
    if not times:
        raise ValueError(f"No TensorBoard training summaries found in {checkpoint.parent}")

    iterations = sorted(times)
    index = bisect_left(iterations, iteration)
    if iteration in times:
        checkpoint_time = times[iteration]
    elif 0 < index < len(iterations):
        left, right = iterations[index - 1:index + 1]
        fraction = (iteration - left) / (right - left)
        checkpoint_time = times[left] + fraction * (times[right] - times[left])
    else:
        checkpoint_time = checkpoint.stat().st_mtime
    return (checkpoint_time - min(times.values())) / 3600


def append_eval_csv(path: Path, checkpoint: Path, hours, metrics):
    if metrics is None:
        raise ValueError("No episodes completed; no evaluation result to save")
    row = {
        "checkpoint": checkpoint.name,
        "train_wallclock_hours_from_first_log": hours,
        **metrics,
    }
    if "mean_successes" not in metrics or not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("Evaluation did not produce finite episode metrics")

    with path.open("a+", encoding="utf-8", newline="") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        file.seek(0)
        header = next(csv.reader(file), None)
        if header is not None and header != list(row):
            raise ValueError(f"Unexpected CSV columns in {path}")
        file.seek(0, 2)
        writer = csv.DictWriter(file, fieldnames=list(row))
        if header is None:
            writer.writeheader()
        writer.writerow(row)


class PlaybackEnv:
    """Forward native evaluation calls and handle unsupported visualization links."""

    def __init__(self, env):
        self.env = env
        self.record_poses = True

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, actions):
        obs, rewards, done, info = self.env.step(actions)
        # The task updates prev_episode_successes on the following reset.
        return obs, rewards, done, {**info, "successes": self.env.successes}

    def update_rigid_body_state_dict(self, tracker):
        if self.record_poses:
            try:
                self.env.update_rigid_body_state_dict(tracker)
            except KeyError as error:
                if error.args[0] in self.env.rigid_body_name_to_idx:
                    raise
                # The original Blender exporter expects joints that PhysX collapses.
                self.record_poses = False
                tracker.clear()
                print(f"Native rigid body export unavailable for this asset (missing {error}).", flush=True)


@hydra.main(version_base="1.1", config_path="pkg://super_sapg.cfg", config_name="config")
def main(cfg: DictConfig):
    if not cfg.checkpoint or cfg.eval.episodes <= 0:
        raise ValueError("Evaluation requires a checkpoint and a positive episode count")
    if cfg.eval.num_envs <= 0:
        raise ValueError("eval.num_envs must be positive")
    if cfg.eval.max_steps is not None and cfg.eval.max_steps <= 0:
        raise ValueError("eval.max_steps must be positive when set")
    if cfg.task.name != "AllegroKuka" or cfg.task.env.subtask != "reorientation":
        raise ValueError("Expected the native AllegroKuka reorientation task")

    prepare_isaacgym()
    import isaacgymenvs
    import torch
    from isaacgymenvs.utils.utils import set_seed
    from rl_games.common.env_configurations import get_env_info
    from rl_games.common.player import BasePlayer

    from ..algorithm.checkpoint import load_actor
    from ..tasks.sim import SimReader

    checkpoint = Path(cfg.checkpoint)
    csv_path = Path(cfg.eval.csv_path) if cfg.eval.csv_path else None
    hours = checkpoint_training_hours(checkpoint) if csv_path is not None else None

    algo = SuperSapgCfg.from_hydra_cfg(cfg)
    set_seed(algo.seed)
    # isaacgymenvs.make reads numEnvs from the passed task config and ignores the
    # num_envs argument, so the evaluation count must be written into the config.
    eval_cfg = deepcopy(cfg)
    eval_cfg.task.env.numEnvs = cfg.eval.num_envs
    env = isaacgymenvs.make(
        seed=algo.seed, task=cfg.task.name, num_envs=cfg.eval.num_envs,
        sim_device=cfg.sim_device, rl_device=cfg.rl_device,
        graphics_device_id=cfg.graphics_device_id, headless=cfg.headless,
        force_render=not cfg.headless, cfg=eval_cfg,
    )
    reader = SimReader(env, algo) if cfg.eval.obs_noise else None
    print(f"checkpoint={cfg.checkpoint} num_envs={env.num_envs} episodes={cfg.eval.episodes}", flush=True)

    class SuperSapgPlayer(BasePlayer):
        """Adapt the checkpoint and actor input to the native rollout loop."""

        is_rnn = False

        def load_networks(self, params):
            """The Super SAPG actor is constructed from its checkpoint."""

        def restore(self, path):
            self.model = load_actor(path, self.device, ema=cfg.eval.ema)
            self.actor_state = self.model.init_state(self.env.num_envs)
            self.loaded_checkpoint = path

        def env_reset(self, env):
            obs = super().env_reset(env)
            self.actor_state = self.model.init_state(env.num_envs, obs.device, obs.dtype)
            self.prev_done = env.reset_buf.to(device=obs.device, dtype=torch.bool, copy=True)
            return obs

        def env_step(self, env, actions):
            obs, rewards, done, info = super().env_step(env, actions)
            next_done = done.to(device=obs.device, dtype=torch.bool)
            self.actor_state = self.model.reset_state(self.actor_state, self.prev_done | next_done)
            self.prev_done = next_done
            return obs, rewards, done, info

        @torch.no_grad()
        def get_action(self, obs, is_deterministic=False):
            obs = SimReader.canonical_obs(obs)
            if reader is not None:
                obs = reader.mdp.noisy_observation(obs)
            action, self.actor_state = self.model(obs, self.actor_state)
            return action.to(self.env.device)

    player = SuperSapgPlayer({"config": {
        "env_name": "rlgpu", "env_info": get_env_info(env), "vec_env": PlaybackEnv(env), "device_name": algo.device,
        "player": {
            "deterministic": True, "games_num": cfg.eval.episodes,
            "print_stats": cfg.eval.print_stats, "save_obs": cfg.eval.save_obs,
        },
    }})
    if cfg.eval.max_steps is not None:
        player.max_steps = cfg.eval.max_steps
    player.restore(cfg.checkpoint)
    metrics = player.run()
    if csv_path is not None:
        append_eval_csv(csv_path, checkpoint, hours, metrics)


if __name__ == "__main__":
    main()
