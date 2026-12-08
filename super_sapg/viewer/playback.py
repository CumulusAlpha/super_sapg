"""Native task operations executed exclusively on the playback thread."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from ..tasks.mdp import REWARD_SCALE
from ..tasks.rotations import mat_to_quat
from ..tasks.sim import SimReader
from ..tasks.state import unpack
from .geometry import TABLE_SIZE
from .policy import EMA, LIVE, PlaybackPolicy, WorldModelTracker
from .scene import SceneFrame

REWARDS = (
    "total_reward", "fingertip_delta_rew", "lifting_rew", "lift_bonus_rew", "keypoint_rew",
    "kuka_actions_penalty", "allegro_actions_penalty", "bonus_rew", "hand_delta_penalty",
)
TASK_METRICS = (
    "keypoints_max_dist", "closest_keypoint_max_dist", "object_height", "lifted_object",
    "near_goal_steps", "successes", "success_tolerance", "episode_return",
)
WM_METRICS = ("wm_obj_pos_err", "wm_obj_rot_err_deg", "wm_joint_pos_err")
METRICS = TASK_METRICS + WM_METRICS + ("failure_prob",)


class Playback:
    @torch.no_grad()
    def __init__(self, env, checkpoint: Path, play_cfg):
        self.env = env
        self.obs_noise = play_cfg.obs_noise
        self.actor_only = play_cfg.actor_only
        self.horizon = play_cfg.wm_horizon
        self.steps = 0
        self.checkpoint = checkpoint
        self.device = torch.device(env.rl_device)
        self.episode_return = torch.zeros(env.num_envs, device=self.device)
        actor = env.gym.find_actor_handle(env.envs[0], "allegro")
        self.joints = tuple(env.gym.get_actor_dof_names(env.envs[0], actor))
        # As in training, the first native step initializes reset buffers and observations.
        obs, _, done, _ = env.step(env.zero_actions())
        self.obs = SimReader.canonical_obs(obs["obs"].to(self.device))
        self.prev_done = done.to(self.device, dtype=torch.bool, copy=True)
        self.load(checkpoint, EMA if play_cfg.ema else LIVE)

    @torch.no_grad()
    def load(self, checkpoint: Path, preferred: str) -> None:
        policy = PlaybackPolicy.load(checkpoint, str(self.device), self.actor_only)
        reader = SimReader(self.env, policy.cfg)
        tracker = None if policy.wm is None else WorldModelTracker(reader, policy.wm, self.horizon)
        # Keep the current model usable if reading or constructing the new one fails.
        self.policy, self.reader, self.tracker = policy, reader, tracker
        self.select_actor(preferred if preferred in policy.actors else next(iter(policy.actors)))
        self.checkpoint = checkpoint

    def select_actor(self, name: str) -> None:
        self.actor_state = self.policy.actors[name].init_state(self.env.num_envs, self.device, self.obs.dtype)
        self.actor = name

    @staticmethod
    def _finite(label: str, *tensors: torch.Tensor) -> None:
        if not torch.stack([tensor.isfinite().all() for tensor in tensors]).all():
            raise FloatingPointError(f"Non-finite {label}. Playback paused.")

    @torch.no_grad()
    def step(self, selected: int) -> Tuple[Dict[str, float], Dict[str, float]]:
        env = self.env
        actor = self.policy.actors[self.actor]
        obs = self.reader.mdp.noisy_observation(self.obs) if self.obs_noise else self.obs
        action, next_actor_state = actor(obs, self.actor_state)
        self._finite("observation or actor output", obs, action, *next_actor_state)
        if self.tracker is not None:
            self.tracker.before_step()
        memory = self.reader.memory() if self.policy.failure is not None else None
        obs, _, done, extras = env.step(action.to(env.device))
        self.steps += 1
        self.obs = self.reader.canonical_obs(obs["obs"].to(self.device))
        prev_done = self.prev_done
        self.prev_done = done.to(self.device, dtype=torch.bool, copy=True)
        self.actor_state = actor.reset_state(next_actor_state, prev_done | self.prev_done)
        reward = env.rew_buf.to(self.device) * REWARD_SCALE
        self.episode_return.masked_fill_(prev_done, 0)
        self.episode_return.add_(reward)

        real = self.reader.state()
        target = env.cur_targets.to(self.device)
        self._finite("simulation state", self.obs, real, target, env.goal_states.to(self.device), reward)
        if self.tracker is not None:
            self.tracker.after_step(target, prev_done, real)
            self._finite("World Model prediction", self.tracker.prediction)
        terms = {"total_reward": reward[selected]}
        terms.update({key: extras["episode_cumulative"][key][selected].to(self.device) * REWARD_SCALE
                      for key in REWARDS[1:]})
        metrics = self.metric_tensors(selected)
        if self.tracker is not None:
            metrics.update({key: error[selected] for key, error in self.tracker.errors(real).items()})
        if self.policy.failure is not None:
            # Training evaluates the failure head on the next state and the
            # transition's target, conditioned on pre-step controller memory.
            state = self.tracker.prediction if self.tracker is not None else real
            failure = self.policy.failure(self.policy.failure.features(state, memory, target)).sigmoid()
            metrics["failure_prob"] = failure[selected]

        names = tuple(terms) + tuple(metrics)
        values = torch.stack(tuple(terms.values()) + tuple(metrics.values()))
        self._finite("reward or metric", values)
        samples = dict(zip(names, values.tolist()))
        return ({key: samples[key] for key in terms}, {key: samples[key] for key in metrics})

    def metric_tensors(self, selected: int) -> Dict[str, torch.Tensor]:
        env = self.env
        obj_z = env.root_state_tensor[env.object_indices[selected], 2]
        table_z = env.root_state_tensor[env.table_indices[selected], 2]
        return {
            "keypoints_max_dist": env.keypoints_max_dist[selected].to(self.device),
            "closest_keypoint_max_dist": env.closest_keypoint_max_dist[selected].to(self.device),
            "object_height": (obj_z - table_z - TABLE_SIZE[2] / 2).to(self.device),
            "lifted_object": env.lifted_object[selected].to(self.device),
            "near_goal_steps": env.near_goal_steps[selected].to(self.device),
            "successes": env.successes[selected].to(self.device),
            "success_tolerance": self.episode_return.new_tensor(env.success_tolerance),
            "episode_return": self.episode_return[selected],
        }

    @torch.no_grad()
    def reset(self, selected: Optional[int] = None, goal_only: bool = False) -> None:
        env = self.env
        ids = (torch.arange(env.num_envs, device=env.device) if selected is None else
               torch.tensor([selected], device=env.device))
        model_ids = ids.to(self.device)
        if goal_only:
            env.reset_target_pose(ids)
        else:
            env.reset_idx(ids)
            self.episode_return[model_ids] = 0
            self.prev_done[model_ids] = False
            done = torch.zeros_like(self.prev_done)
            done[model_ids] = True
            self.actor_state = self.policy.actors[self.actor].reset_state(self.actor_state, done)
        env.set_actor_root_state_tensor_indexed()

        # Gym doesn't refresh rigid-body link poses after a teleport until it
        # simulates again. Build the changed rows from the native tensors + FK
        # so reset and goal resampling work while paused, without a hidden step.
        state = self.reader.state()[model_ids]
        memory = {key: value[model_ids] for key, value in self.reader.memory().items()}
        info = self.reader.mdp.geometry(state, memory)
        memory["best_keypoint"] = info["kp_dist"]
        env.keypoints_max_dist[ids] = info["kp_dist"].squeeze(-1).to(env.device)
        env.closest_keypoint_max_dist[ids] = env.keypoints_max_dist[ids]
        if not goal_only:
            memory["best_tip"] = info["tip_dist"]
        reward = env.rew_buf[ids].to(self.device) * REWARD_SCALE if goal_only else state.new_zeros(len(ids))
        self.obs[model_ids] = self.reader.mdp.observation(state, memory, info, reward)
        if self.tracker is not None:
            self.tracker.reseed(model_ids)

    @torch.no_grad()
    def frame(self) -> SceneFrame:
        env = self.env
        wm_q = wm_object = None
        if self.tracker is not None:
            q, _, pos, rotation, _, _ = unpack(self.tracker.prediction)
            wm_q = q.to("cpu", copy=True).numpy()
            quat = mat_to_quat(rotation)[..., [3, 0, 1, 2]]
            wm_object = torch.cat((pos, quat), -1).cpu().numpy()
        return SceneFrame(
            q=env.arm_hand_dof_pos.to("cpu", copy=True).numpy(),
            obj=env.root_state_tensor[env.object_indices, :7].cpu().numpy(),
            goal=env.goal_states[:, :7].to("cpu", copy=True).numpy(),
            table=env.root_state_tensor[env.table_indices, :7].cpu().numpy(),
            lift_z=(env.object_init_state[:, 2] + env.lifting_bonus_threshold - 0.05).cpu().numpy(),
            wm_q=wm_q,
            wm_object=wm_object,
        )
