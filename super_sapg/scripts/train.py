"""Hydra entry point for native IsaacGym training."""

from datetime import datetime
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from ..algorithm.config import SuperSapgCfg
from ..tasks.env import make_env, prepare_isaacgym
from .code_state import store_code_state


@hydra.main(version_base="1.1", config_path="pkg://super_sapg.cfg", config_name="config")
def main(cfg: DictConfig):
    prepare_isaacgym()
    import torch
    from isaacgymenvs.utils.utils import set_seed

    from ..algorithm.runner import WorldModelRunner

    algo = SuperSapgCfg.from_hydra_cfg(cfg)
    torch.set_float32_matmul_precision("high")
    set_seed(algo.seed)
    if not cfg.run_name:
        cfg.run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    env = make_env(cfg, algo.curriculum_step_ratio)
    log_dir = Path(cfg.log_dir) / cfg.run_name
    store_code_state(log_dir)
    runner = WorldModelRunner(env, algo, log_dir)
    try:
        if cfg.checkpoint:
            runner.load(cfg.checkpoint)
        OmegaConf.save(cfg, log_dir / "config.yaml", resolve=True)
        runner.learn()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
