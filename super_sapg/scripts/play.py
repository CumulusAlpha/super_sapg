"""Interactive Viser playback & World Model debugger for Super SAPG."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import hydra
from omegaconf import DictConfig

from ..algorithm.config import SuperSapgCfg
from ..tasks.env import prepare_isaacgym


@hydra.main(version_base="1.1", config_path="pkg://super_sapg.cfg", config_name="config")
def main(cfg: DictConfig) -> None:
    if not cfg.checkpoint:
        raise ValueError("Playback requires checkpoint=/path/to/model_XXXX.pt")
    if cfg.play.num_envs <= 0:
        raise ValueError("play.num_envs must be positive")
    if cfg.play.max_steps is not None and cfg.play.max_steps <= 0:
        raise ValueError("play.max_steps must be positive when set")
    if cfg.play.wm_horizon < 1 or not 0 < cfg.play.wm_opacity <= 1:
        raise ValueError("Require play.wm_horizon >= 1 and 0 < play.wm_opacity <= 1")
    if not 0 < cfg.play.goal_opacity <= 1:
        raise ValueError("Require 0 < play.goal_opacity <= 1")
    if cfg.task.name != "AllegroKuka" or cfg.task.env.subtask != "reorientation":
        raise ValueError("Expected the native AllegroKuka reorientation task")

    # Isaac Gym bindings must load before torch.
    prepare_isaacgym()
    import isaacgymenvs
    from isaacgymenvs.utils.utils import set_seed

    from ..viewer import SapgViserViewer

    algo = SuperSapgCfg.from_hydra_cfg(cfg)
    set_seed(algo.seed)

    # isaacgymenvs.make reads numEnvs from the passed task config and ignores num_envs.
    play_cfg = deepcopy(cfg)
    play_cfg.num_envs = int(cfg.play.num_envs)
    play_cfg.task.env.numEnvs = int(cfg.play.num_envs)

    env = isaacgymenvs.make(
        seed=algo.seed,
        task=cfg.task.name,
        num_envs=int(cfg.play.num_envs),
        sim_device=cfg.sim_device,
        rl_device=cfg.rl_device,
        graphics_device_id=cfg.graphics_device_id,
        headless=True,
        force_render=False,
        cfg=play_cfg,
    )

    ckpt_path = Path(cfg.checkpoint).expanduser().resolve()
    print(
        f"Starting Viser viewer at http://{cfg.play.host}:{cfg.play.port} "
        f"(checkpoint={ckpt_path}, num_envs={env.num_envs})",
        flush=True,
    )
    viewer = SapgViserViewer(env, ckpt_path, cfg.play)
    viewer.run(max_steps=cfg.play.max_steps)


if __name__ == "__main__":
    main()
