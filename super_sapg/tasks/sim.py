"""Read native, unmodified IsaacGym task tensors from the rollout device."""

import torch

from .kinematics import AllegroKukaFK
from .mdp import AllegroKukaMDP, OBJECT_QUAT, OBS_DIM, PALM_QUAT, reset_flags
from .rotations import canonicalize, quat_to_mat, rand_quat
from .state import ACTION_DIM, ActionBounds, pack


class SimReader:
    def __init__(self, env, cfg):
        if env.num_obs != OBS_DIM or env.num_actions != ACTION_DIM:
            raise ValueError(f"Expected {OBS_DIM} observations and {ACTION_DIM} actions")
        self.env = env
        self.device = torch.device(cfg.device)
        handle = env.gym.find_actor_handle(env.envs[0], "allegro")
        dofs = env.gym.get_actor_dof_names(env.envs[0], handle)
        com = env.gym.get_actor_rigid_body_properties(env.envs[0], handle)[env.allegro_palm_handle].com
        fk = AllegroKukaFK(dofs, (com.x, com.y, com.z), self.device)
        self.bounds = ActionBounds(
            env.arm_hand_dof_lower_limits.to(self.device), env.arm_hand_dof_upper_limits.to(self.device),
            env.hand_dof_speed_scale * env.dt, env.act_moving_average,
        )
        self.mdp = AllegroKukaMDP(env, fk, self.bounds, cfg, self.device)
        self.goal_min = (env.target_volume_origin + env.target_volume_extent[:, 0]).to(self.device)
        self.goal_span = (env.target_volume_extent[:, 1] - env.target_volume_extent[:, 0]).to(self.device)

    def state(self):
        env = self.env
        obj = env.root_state_tensor[env.object_indices].to(self.device)
        return pack(env.arm_hand_dof_pos.to(self.device), env.arm_hand_dof_vel.to(self.device),
                    obj[:, :3], quat_to_mat(obj[:, 3:7]), obj[:, 7:10], obj[:, 10:13])

    def memory(self):
        env = self.env
        return {
            "target": env.prev_targets.to(self.device).clone(),
            "best_tip": env.closest_fingertip_dist.to(self.device).clone(),
            "best_keypoint": self._column(env.closest_keypoint_max_dist),
            "lifted": self._column(env.lifted_object),
            "near_goal_steps": self._column(env.near_goal_steps),
            "goal_paid": torch.zeros((env.num_envs, 1), device=self.device, dtype=torch.float32),
            "successes": self._column(env.successes),
            "progress": self._column(env.progress_buf),
            "goal_reset": self._column(env.reset_goal_buf),
            "goal_pos": env.goal_states[:, :3].to(self.device).clone(),
            "goal_quat": canonicalize(env.goal_states[:, 3:7].to(self.device)),
            "object_init_z": env.object_init_state[:, 2:3].to(self.device).clone(),
            "scales": env.object_scales.to(self.device),
            "tolerance": torch.full((env.num_envs, 1), env.success_tolerance, device=self.device),
        }

    def _column(self, tensor):
        return tensor[:, None].to(self.device, dtype=torch.float32, copy=True)

    def palm_velocity(self):
        env = self.env
        return env.rigid_body_states[:, env.allegro_palm_handle, 7:13].to(self.device)

    def terminations(self):
        env = self.env
        terminated, truncated = reset_flags(
            env.object_pos[:, 2], env.curr_fingertip_distances.amax(-1), env.progress_buf,
            env.successes, env.max_episode_length - 1, env.max_consecutive_successes,
        )
        return terminated.to(self.device), truncated.to(self.device)

    def sample_goals(self, horizon, batch):
        coords = self.goal_min + self.goal_span * torch.rand(horizon, batch, 3, device=self.device)
        return coords, rand_quat((horizon, batch), device=self.device)

    @staticmethod
    def canonical_obs(obs):
        return torch.cat((obs[:, :PALM_QUAT.start], canonicalize(obs[:, PALM_QUAT]),
                          obs[:, PALM_QUAT.stop:OBJECT_QUAT.start], canonicalize(obs[:, OBJECT_QUAT]),
                          obs[:, OBJECT_QUAT.stop:]), -1)
