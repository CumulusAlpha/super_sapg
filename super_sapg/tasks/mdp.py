"""Analytic reward, goal tracking, and observations for native reorientation."""

import torch
from torch.nn import functional as F

from .rotations import canonicalize, mat_to_quat, quat_to_mat, rand_quat, rotate
from .state import unpack

OBS_DIM = 117
PRIV_DIM = 10
DOF_POS = slice(0, 23)
PALM_QUAT = slice(49, 53)
OBJECT_QUAT = slice(59, 63)
KEYPOINTS_PALM = slice(81, 93)
KEYPOINTS_GOAL = slice(93, 105)
REWARD_SCALE = 0.01


class AllegroKukaMDP:
    def __init__(self, env, fk, bounds, cfg, device):
        self.fk = fk
        self.bounds = bounds
        self.cfg = cfg
        self.keypoint_scale = env.keypoint_scale
        self.keypoint_offsets = torch.tensor(env.keypoints_offsets, device=device, dtype=torch.float32)
        self.keypoint_offsets *= env.cfg["env"]["objectBaseSize"] * self.keypoint_scale / 2
        self.lift_threshold = env.lifting_bonus_threshold
        self.lift_bonus = env.lifting_bonus
        self.lift_scale = env.lifting_rew_scale
        self.tip_scale = env.distance_delta_rew_scale
        self.keypoint_reward_scale = env.keypoint_rew_scale
        self.arm_penalty = env.kuka_actions_penalty_scale
        self.finger_penalty = env.allegro_actions_penalty_scale
        self.goal_bonus = env.reach_goal_bonus
        self.success_steps = env.success_steps
        self.max_successes = env.max_consecutive_successes
        self.max_progress = env.max_episode_length - 1
        self.obs_limit = env.clamp_abs_observations

    def geometry(self, x, memory):
        q, qd, p, r, _, _ = unpack(x)
        palm, palm_rot, palm_v, palm_w, tips = self.fk.forward(q, qd)
        offsets = self.keypoint_offsets * memory["scales"][:, None, :]
        kp = p[:, None] + (r[:, None] * offsets[..., None, :]).sum(-1)
        goal_kp = memory["goal_pos"][:, None] + rotate(memory["goal_quat"][:, None], offsets)
        kp_goal = kp - goal_kp
        return {
            "palm": palm, "palm_rot": palm_rot, "palm_v": palm_v, "palm_w": palm_w,
            "tips_palm": tips - palm[:, None], "kp_palm": kp - palm[:, None], "kp_goal": kp_goal,
            "tip_dist": (tips - p[:, None]).norm(dim=-1),
            "kp_dist": kp_goal.norm(dim=-1).amax(-1, keepdim=True),
        }

    def tracker_step(self, x, memory, soft=False, palm_velocity=None):
        """Advance native trackers and keep the snapshot used by compute_full_state."""
        geometry = self.geometry(x, memory)
        if palm_velocity is not None:
            # Live PhysX exports solver-integrated link velocities separately from q and qd.
            geometry["palm_v"], geometry["palm_w"] = palm_velocity.split(3, dim=-1)
        tip, kp = geometry["tip_dist"], geometry["kp_dist"]
        best_tip = torch.where(memory["best_tip"] < 0, tip, memory["best_tip"])
        best_kp = torch.where(memory["best_keypoint"] < 0, kp, memory["best_keypoint"])
        prior_lift = memory["lifted"]
        _, _, p, _, _, _ = unpack(x)
        height = 0.05 + p[:, 2:3] - memory["object_init_z"]
        goal_margin = memory["tolerance"] * self.keypoint_scale - kp
        hard_near = (goal_margin >= 0).to(x.dtype)
        if soft:
            new_lift = torch.sigmoid((height - self.lift_threshold) / 0.01)
        else:
            new_lift = (height > self.lift_threshold).to(x.dtype)
        lift_bonus = (1 - prior_lift) * new_lift
        lifted = prior_lift + lift_bonus
        near_steps = memory["near_goal_steps"] + hard_near
        success = (near_steps >= self.success_steps).to(x.dtype)
        if soft:
            soft_near = torch.sigmoid(goal_margin / 0.008)
            prior_paid = memory["goal_paid"]
            goal_pay = (1 - prior_paid) * soft_near
            goal_paid = prior_paid + goal_pay
            goal_reward = self.goal_bonus * goal_pay
        else:
            goal_paid = memory["goal_paid"]
            goal_reward = (self.goal_bonus / self.success_steps) * hard_near
        before_reward = {**memory, "best_tip": best_tip, "best_keypoint": best_kp, "progress": memory["progress"] + 1}
        after_reward = {
            **before_reward, "best_tip": torch.minimum(best_tip, tip), "best_keypoint": torch.minimum(best_kp, kp),
            "lifted": lifted, "near_goal_steps": near_steps, "successes": memory["successes"] + success,
            "goal_reset": success, "goal_paid": goal_paid,
        }
        if self.max_successes > 0:
            after_reward["progress"] = before_reward["progress"] * (1 - success)
        info = {
            **geometry, "height": height, "lift_bonus": lift_bonus, "lifted": lifted,
            "near_goal": hard_near, "goal_reward": goal_reward,
            "tip_improvement": (best_tip - tip).clamp(0, 10), "kp_improvement": (best_kp - kp).clamp(0, 100),
        }
        return before_reward, after_reward, info

    def rewards(self, x, info):
        _, qd, _, _, _, _ = unpack(x)
        before_lift = 1 - info["lifted"]
        reward = (
            self.tip_scale * info["tip_improvement"].sum(-1, keepdim=True) * before_lift
            + self.lift_scale * info["height"].clamp(0, 0.5) * before_lift
            + self.lift_bonus * info["lift_bonus"]
            + self.keypoint_reward_scale * info["kp_improvement"] * info["lifted"]
            - self.arm_penalty * qd[:, :7].abs().sum(-1, keepdim=True)
            - self.finger_penalty * qd[:, 7:].abs().sum(-1, keepdim=True)
            + info["goal_reward"]
        )
        return reward.squeeze(-1) * REWARD_SCALE

    def terminations(self, x, memory, info, soft=False):
        _, _, p, _, _, _ = unpack(x)
        height = p[:, 2]
        far = info["tip_dist"].amax(-1)
        terminated, truncated = reset_flags(height, far, memory["progress"].squeeze(-1),
                                            memory["successes"].squeeze(-1), self.max_progress, self.max_successes)
        if soft:
            fall = torch.sigmoid((0.1 - height) / 0.01)
            far = torch.sigmoid((far - 1.5) / 0.05)
            terminated = 1 - (1 - fall) * (1 - far)
        return terminated, truncated

    @staticmethod
    def command_step(memory, next_goal_pos, next_goal_quat):
        """Apply a pending goal change before physics, as native pre_physics_step does."""
        switch = memory["goal_reset"].bool()
        return {
            **memory, "goal_pos": torch.where(switch, next_goal_pos, memory["goal_pos"]),
            "goal_quat": torch.where(switch, next_goal_quat, memory["goal_quat"]),
            "best_keypoint": torch.where(switch, -1.0, memory["best_keypoint"]),
            "near_goal_steps": torch.where(switch, 0.0, memory["near_goal_steps"]),
            "goal_paid": torch.where(switch, 0.0, memory["goal_paid"]),
            "goal_reset": torch.zeros_like(memory["goal_reset"]),
        }

    def observation(self, x, memory, info, reward):
        q, qd, _, r, v, w = unpack(x)
        lo, hi = self.bounds.lo, self.bounds.hi
        obs = torch.cat((
            (2 * q - hi - lo) / (hi - lo), qd,
            info["palm"], mat_to_quat(info["palm_rot"]), info["palm_v"], info["palm_w"],
            mat_to_quat(r), v, w, info["tips_palm"].flatten(1), info["kp_palm"].flatten(1),
            info["kp_goal"].flatten(1), memory["scales"], memory["best_keypoint"], memory["best_tip"],
            memory["lifted"], torch.log1p(memory["progress"] / 10), torch.log1p(memory["successes"]),
            reward[:, None],
        ), -1)
        return obs.clamp(-self.obs_limit, self.obs_limit) if self.obs_limit > 0 else obs

    @staticmethod
    def privileged(x, memory, info):
        _, _, p, _, _, _ = unpack(x)
        return torch.cat((info["tip_dist"], info["kp_dist"], p, memory["object_init_z"], memory["tolerance"]), -1)

    def noisy_observation(self, obs):
        cfg = self.cfg
        joints = obs[:, DOF_POS]
        joints = joints + (2 * torch.rand_like(joints) - 1) * cfg.joint_noise
        original = obs[:, OBJECT_QUAT]
        noisy = original
        if cfg.object_quat_noise:
            noisy = canonicalize(F.normalize(original + cfg.object_quat_noise * torch.randn_like(original), dim=-1))
        if cfg.object_rotation_outlier_prob:
            outliers = rand_quat((len(obs),), device=obs.device, dtype=obs.dtype)
            inject = torch.rand_like(noisy[:, :1]) < cfg.object_rotation_outlier_prob
            noisy = torch.where(inject, outliers, noisy)
        palm_kp = obs[:, KEYPOINTS_PALM].reshape(-1, 4, 3)
        # Opposite corners sum to zero. Rotate about their centroid and share one
        # position/rotation perturbation between the palm and goal feature blocks.
        relative = palm_kp - palm_kp.mean(dim=1, keepdim=True)
        delta = (2 * torch.rand_like(relative[:, :1]) - 1) * cfg.object_pos_noise
        if cfg.object_quat_noise or cfg.object_rotation_outlier_prob:
            local = rotate(torch.cat((-original[:, :3], original[:, 3:]), -1)[:, None], relative)
            delta = delta + rotate(noisy[:, None], local) - relative
        delta = delta.expand_as(relative).flatten(1)
        return torch.cat((joints, obs[:, DOF_POS.stop:OBJECT_QUAT.start], noisy,
                          obs[:, OBJECT_QUAT.stop:KEYPOINTS_PALM.start],
                          obs[:, KEYPOINTS_PALM] + delta, obs[:, KEYPOINTS_GOAL] + delta,
                          obs[:, KEYPOINTS_GOAL.stop:]), -1)


def reset_flags(height, far, progress, successes, max_progress, max_successes):
    terminated = (height < 0.1) | (far > 1.5)
    limit = (progress >= max_progress) | ((max_successes > 0) & (successes >= max_successes))
    return terminated, limit & ~terminated
