"""Validated training configuration. Defaults are owned by Hydra."""

from dataclasses import dataclass, fields
import math
from typing import Tuple

from omegaconf import DictConfig, OmegaConf


@dataclass
class SuperSapgCfg:
    num_envs: int
    seed: int
    device: str
    max_iterations: int
    buffer_steps: int
    utd: float
    wm_window: int
    wm_batches: int
    wm_batch: int
    wm_hidden: Tuple[int, ...]
    wm_failure_frac: float
    wm_failure_horizon: int
    holdout_fraction: float
    horizon: int
    pi_batch: int
    actor_network: str
    actor_history_len: int
    actor_rnn_units: int
    actor_mlp_hidden: Tuple[int, ...]
    critic_epochs: int
    critic_minibatches: int
    gamma: float
    lam: float
    v_max: float
    lr: float
    lr_final_ratio: float
    pi_ema: float
    failure_head: bool
    failure_warmup_iters: int
    failure_clip: float
    sapg_num_groups: int
    sapg_group_embedding_dim: int
    sapg_bounds_loss_coef: float
    sapg_follower_emb_scale: float
    sapg_follower_emb_scale_low: float
    sapg_leader_std_init: float
    sapg_leader_std_final: float
    sapg_follower_std_high: float
    sapg_follower_std_low: float
    sapg_follower_std_final_ratio: float
    imagination_obs_noise: bool
    joint_noise: float
    object_pos_noise: float
    object_quat_noise: float
    object_rotation_outlier_prob: float
    curriculum_step_ratio: float
    amp: bool
    compile: bool
    cuda_graph: str
    profile: bool
    save_interval: int
    log_interval: int
    save_replay: bool = False
    actor_layer_norm: bool = True
    critic_layer_norm: bool = True
    hidden_weight_decay: float = 0.01

    @classmethod
    def from_hydra_cfg(cls, cfg: DictConfig) -> "SuperSapgCfg":
        values = OmegaConf.to_container(cfg.algo, resolve=True, throw_on_missing=True)
        values.update(num_envs=cfg.num_envs, seed=cfg.seed, device=cfg.rl_device)
        for field in fields(cls):
            value = values.get(field.name, field.default)
            if field.type is float and isinstance(value, (int, float, str)) and not isinstance(value, bool):
                value = float(value)
            elif field.type == Tuple[int, ...]:
                value = tuple(value)
            elif type(value) is not field.type:
                raise ValueError(f"{field.name} must be a {field.type.__name__}")
            values[field.name] = value
        return cls(**values)

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type is float and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{field.name} must be finite and nonnegative")
            if field.type is int and field.name not in ("seed", "failure_warmup_iters") and value <= 0:
                raise ValueError(f"{field.name} must be positive")
            if field.type == Tuple[int, ...] and (not value or any(type(width) is not int or width <= 0 for width in value)):
                raise ValueError(f"{field.name} must contain positive integers")
        if self.seed < 0 or self.failure_warmup_iters < 0:
            raise ValueError("seed and failure_warmup_iters must be nonnegative")
        if self.sapg_num_groups != 4 or self.num_envs < 4 or self.sapg_group_embedding_dim < 3:
            raise ValueError("SAPG requires four groups, at least four environments and three embedding dimensions")
        if self.pi_batch % 2 or self.horizon * self.pi_batch % self.critic_minibatches:
            raise ValueError("pi_batch must be even and the trajectory must divide into critic minibatches")
        if self.actor_network not in ("mlp", "lstm"):
            raise ValueError("actor_network must be mlp or lstm")
        if self.buffer_steps < max(self.wm_window, self.actor_history_len):
            raise ValueError("buffer_steps must be >= max(wm_window, actor_history_len)")
        if self.v_max == 0:
            raise ValueError("v_max must be positive")
        for name in ("gamma", "lam", "wm_failure_frac", "failure_clip", "object_rotation_outlier_prob"):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.wm_failure_frac == 1:
            raise ValueError("wm_failure_frac must leave a uniform sampling component")
        if self.holdout_fraction >= 1 or self.pi_ema >= 1:
            raise ValueError("holdout_fraction and pi_ema must be in [0, 1)")
        if not 0 < self.curriculum_step_ratio <= 1 or self.utd == 0 or self.lr == 0:
            raise ValueError("curriculum_step_ratio must be in (0, 1] and utd/lr must be positive")
        if self.lr_final_ratio > 1 or self.sapg_follower_std_final_ratio > 1:
            raise ValueError("Final LR and follower std ratios must be in [0, 1]")
        if (self.sapg_leader_std_init < self.sapg_leader_std_final
                or self.sapg_follower_std_high < self.sapg_follower_std_low
                or not 0 < self.sapg_follower_emb_scale_low <= self.sapg_follower_emb_scale):
            raise ValueError("Exploration and follower offset ranges must be ordered")
        if self.cuda_graph not in ("off", "wm-critic", "wm-actor-critic"):
            raise ValueError("cuda_graph must be off, wm-critic, or wm-actor-critic")
        if self.cuda_graph == "wm-actor-critic" and self.device.startswith("cuda") and not self.compile:
            raise ValueError("cuda_graph=wm-actor-critic requires compile=true for the actor's checkpointed rollout")
