"""Hydra entry point for native IsaacGym training."""

from datetime import datetime
import os
from pathlib import Path
import shutil
import sys

import hydra
from omegaconf import DictConfig, OmegaConf

from .code_state import store_code_state
from .config import SuperSapgCfg


def prepare_isaacgym():
    import isaacgym  # IsaacGym's bindings must load before PyTorch.
    # A direct .venv/bin/python invocation does not activate the environment's PATH.
    venv_bin = Path(sys.executable).parent
    if shutil.which("ninja") is None and (venv_bin / "ninja").is_file():
        os.environ["PATH"] = str(venv_bin) + os.pathsep + os.environ.get("PATH", "")


def make_env(cfg: DictConfig, curriculum_step_ratio: float = 1.0):
    prepare_isaacgym()
    from isaacgymenvs.tasks import isaacgym_task_map

    task = OmegaConf.to_container(cfg.task, resolve=True, throw_on_missing=True)
    env_cfg = task["env"]
    if (task["name"] != "AllegroKuka" or env_cfg["subtask"] != "reorientation"
            or task["physics_engine"] != "physx"):
        raise ValueError("Expected the native AllegroKuka reorientation task with PhysX")
    if env_cfg["numEnvs"] != cfg.num_envs:
        raise ValueError("Set num_envs to override the number of environments")
    if (env_cfg["useRelativeControl"] or env_cfg["privilegedActions"]
            or env_cfg["goodResetBoundary"] or env_cfg["loadInitialStates"] or task["task"]["randomize"]):
        raise ValueError("Expected native absolute finger control, standard resets and task.randomize=false")
    if env_cfg["asset"]["kukaAllegro"] != "urdf/kuka_allegro_description/kuka_allegro_touch_sensor.urdf":
        raise ValueError("Expected the AllegroKuka touch sensor URDF")
    env_cfg["toleranceCurriculumInterval"] = max(1, round(
        env_cfg["toleranceCurriculumInterval"] * curriculum_step_ratio
    ))
    return isaacgym_task_map["AllegroKuka"](
        task, rl_device=cfg.rl_device, sim_device=cfg.sim_device,
        graphics_device_id=cfg.graphics_device_id, headless=cfg.headless,
        virtual_screen_capture=False, force_render=not cfg.headless,
    )


@hydra.main(version_base="1.1", config_path="./cfg", config_name="config")
def main(cfg: DictConfig):
    prepare_isaacgym()
    import torch
    from isaacgymenvs.utils.utils import set_seed

    from .runner import WorldModelRunner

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
