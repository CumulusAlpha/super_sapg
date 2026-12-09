"""Collect native transitions, fit the world model, then optimize leader imagination."""

import math
import shutil
import time
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..tasks.mdp import OBS_DIM, REWARD_SCALE
from ..tasks.sim import SimReader
from ..tasks.state import ACTION_DIM, apply_action, difference, dynamics_state, flatten_memory, unflatten_memory
from .acceleration import CudaUpdateGraph, PhaseTimings
from .buffer import ReplayBuffer
from .checkpoint import restore_training, save_training
from .common import PolicyEMA, freeze_parameters
from .networks import AnchoredSapgActor, Critic, FailureHead, WorldModel
from .optimizers import build_optimizers
from .sapg import SapgGroups


def learning_rate(cfg, iteration):
    progress = min(iteration / max(cfg.max_iterations - 1, 1), 1.0)
    return cfg.lr * (cfg.lr_final_ratio + (1 - cfg.lr_final_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def lambda_returns(values, rewards, continues, truncated, gamma, lam):
    """Bootstrap at truncation and stop the lambda trace at that boundary."""
    ret = values[-1]
    targets = []
    for t in reversed(range(len(rewards))):
        next_value = values[t + 1]
        mix = torch.where(truncated[t], next_value, (1 - lam) * next_value + lam * ret)
        continuation = continues[t]
        mix = torch.where(continuation != 0, mix, 0.0)
        ret = rewards[t] + gamma * continuation * mix
        targets.append(ret)
    return torch.stack(targets[::-1])


def rollout_tolerance(env):
    """Match AllegroKuka's tolerance objective without importing IsaacGym tasks."""
    tolerance = getattr(env, "success_tolerance", None)
    initial = getattr(env, "initial_tolerance", None)
    target = getattr(env, "target_tolerance", None)
    if tolerance is None or initial is None or target is None:
        return tolerance, 0.0, 1.0
    progress = (initial - tolerance) / (initial - target) if initial > target else 1.0
    return tolerance, min(1.0, max(0.0, progress)), 0.01 if tolerance > target else 1.0


def format_training_log(iteration, max_iterations, elapsed, stats, *, estimated_end, peak_alloc_gib=None):
    hours, remainder = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(remainder, 60)
    end_time = time.strftime("%Y-%m-%d %H:%M:%S %z", time.localtime(estimated_end))
    border = "=" * 72
    lines = [
        "",
        border,
        f"Iteration {iteration:,} / {max_iterations:,}"
        f"  |  Time {hours:02d}:{minutes:02d}:{seconds:02d}"
        f"  |  Steps {stats['sim_steps']:,}",
        f"Estimated finish {end_time}",
        "-" * 72,
        "Rollout",
        f"  episodes={int(stats.get('done_count', 0)):,}",
    ]
    if "done_count" in stats:
        lines[-1] += f"  |  successes/episode={float(stats['successes']):.5g}"
        lines.append(f"  mean return={float(stats['ep_return']):.5g}"
                     f"  |  mean length={float(stats['ep_len']):.5g}")
    rollout_metrics = [f"{key}={float(stats[key]):.5g}" for key in ("true_objective", "tolerance") if key in stats]
    if rollout_metrics:
        lines.append("  " + "  |  ".join(rollout_metrics))

    lines.extend([
        "Policy",
        f"  imag_reward={float(stats['imag_reward']):.5g}"
        f"  |  survival={float(stats['survival']):.5g}",
        f"  actor_loss={float(stats['actor_loss']):.5g}"
        f"  |  critic_loss={float(stats['critic_loss']):.5g}",
        "World model",
        f"  {'Metric':<20} {'Train':>16} {'Holdout':>16}",
    ])
    for key in ("wm_loss", "failure_loss"):
        if key in stats:
            holdout_key = f"holdout_{key}"
            holdout = f"{float(stats[holdout_key]):.5g}" if holdout_key in stats else "--"
            lines.append(f"  {key:<20} {float(stats[key]):>16.5g} {holdout:>16}")

    numerics = f"  nonfinite={int(stats['nonfinite']):,}"
    if peak_alloc_gib is not None:
        numerics += f"  |  peak GPU={peak_alloc_gib:.3f} GiB"
    lines.extend(["Numerics", numerics, border])
    return "\n".join(lines)


class WorldModelRunner:
    def __init__(self, env, cfg, log_dir):
        self.env = env
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.reader = SimReader(env, cfg)
        self.mdp = self.reader.mdp
        self.groups = SapgGroups(cfg, self.device)
        self.buffer = ReplayBuffer(cfg.buffer_steps, cfg.num_envs, self.device, cfg.holdout_fraction)
        self.actor = AnchoredSapgActor(OBS_DIM, ACTION_DIM, cfg).to(self.device)
        self.critic = Critic(OBS_DIM, cfg.amp, layer_norm=cfg.critic_layer_norm).to(self.device)
        self.wm = WorldModel(cfg.wm_hidden, cfg.amp).to(self.device)
        self.fail_head = FailureHead(amp=cfg.amp).to(self.device)
        self.policy_ema = PolicyEMA(self.actor, cfg.pi_ema)
        self.modules = {"wm": self.wm, "actor": self.actor, "critic": self.critic, "failure": self.fail_head}
        self.capture = self.device.type == "cuda" and cfg.cuda_graph != "off"
        self.capture_actor = self.capture and cfg.cuda_graph == "wm-actor-critic"
        self.optimizers = {}
        for name, model in self.modules.items():
            if name == "failure" and not cfg.failure_head:
                continue
            capturable = self.capture_actor if name == "actor" else self.capture
            betas = (0.9, 0.95) if name == "actor" else (0.9, 0.999)
            self.optimizers[name] = build_optimizers(
                model, cfg.lr, capturable=capturable, betas=betas,
            )
        self.nonfinite = {key: torch.zeros((), device=self.device, dtype=torch.long) for key in self.optimizers}
        self.iteration = self.sim_steps = 0
        self.collect_credit = 0.0
        self.episode_return = torch.zeros(cfg.num_envs, device=self.device)
        self.episode_length = torch.zeros_like(self.episode_return)
        self.completed_episodes = torch.zeros(5, device=self.device)
        self.group_totals = torch.zeros(2, cfg.sapg_num_groups, device=self.device)
        self.group_sample_steps = 0
        # The first native step initializes reset state and delivers a real observation.
        obs, _, done, _ = self.env.step(self.env.zero_actions().to(self.env.device))
        self.obs = self.reader.canonical_obs(obs["obs"].to(self.device))
        self.done = done.to(self.device).bool()
        self.actor_state = self.actor.init_state(cfg.num_envs, self.device, self.obs.dtype)
        self._wm_forward = self.world_model_forward
        self._fail_loss = self.failure_loss
        self._critic_minibatch_loss = self.critic_minibatch_loss
        self._rollout_step = self.imagination_step
        if cfg.compile and self.device.type == "cuda":
            self._wm_forward = torch.compile(self._wm_forward, dynamic=False)
            self._fail_loss = torch.compile(self._fail_loss, dynamic=False)
            self._critic_minibatch_loss = torch.compile(self._critic_minibatch_loss, dynamic=False)
            self._rollout_step = torch.compile(self._rollout_step, dynamic=False, fullgraph=True)
        self._make_graphs()
        from torch.utils.tensorboard import SummaryWriter

        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(self.log_dir))

    def _make_graphs(self):
        self._wm_update = CudaUpdateGraph(self.world_model_update, self.device) if self.capture else self.world_model_update
        self._critic_update = CudaUpdateGraph(self.critic_update, self.device) if self.capture else self.critic_update
        self._actor_graph = None
        self._actor_failure_enabled = None

    @torch.no_grad()
    def collect(self, steps):
        stats = torch.zeros(3, device=self.device)
        stds = self.groups.exploration_stds(self.iteration)
        leader_envs = self.groups.env_groups == self.groups.leader
        for _ in range(steps):
            x, memory = self.reader.state(), self.reader.memory()
            noisy_obs = self.mdp.noisy_observation(self.obs)
            self.actor.norm.update(noisy_obs[:self.buffer.train_end], ~self.done[:self.buffer.train_end])
            raw_actions, next_actor_state = self.groups.collect_raw_actions(
                self.actor, noisy_obs, stds, state=self.actor_state, done=self.done,
            )
            obs, reward, done, _ = self.env.step(raw_actions.tanh().to(self.env.device))
            reward = reward.to(self.device) * REWARD_SCALE
            x1 = self.reader.state()
            next_obs = self.reader.canonical_obs(obs["obs"].to(self.device))
            terminated, truncated = self.reader.terminations()
            done = done.to(self.device).bool()
            memory_flat = flatten_memory(memory)
            target = self.env.cur_targets.to(self.device)
            tensors = (x, x1, memory_flat, target, self.obs, next_obs, reward[:, None])
            finite = torch.stack([torch.isfinite(tensor).all(-1) for tensor in tensors]).all(0)
            valid = finite & ~self.done
            self.buffer.add(x=x, x1=x1, memory=memory_flat, target=target, obs=self.obs,
                            done=done, terminated=terminated, valid=valid)
            # PhysX resets at the start of this step for lanes with a pending done.
            # The action on those lanes used the old episode's terminal observation.
            self.actor_state = self.actor.reset_state(next_actor_state, ~valid | done)
            group_values = torch.stack(((raw_actions.abs() > 1).float().mean(-1),
                                        self.env.lifted_object.to(self.device, dtype=torch.float32)))
            self.group_totals.index_add_(1, self.groups.env_groups, group_values)
            self.episode_return.add_(reward)
            self.episode_length.add_(1)
            successes = self.env.successes.to(self.device)
            stats += torch.stack((reward.sum(), terminated.sum(), truncated.sum()))
            leader_done = done & leader_envs
            _, tolerance_progress, success_scale = rollout_tolerance(self.env)
            true_objective = successes * success_scale + tolerance_progress
            self.completed_episodes.add_(torch.stack((
                torch.where(leader_done, self.episode_return, 0.0).sum(),
                torch.where(leader_done, self.episode_length, 0.0).sum(),
                torch.where(leader_done, successes, 0.0).sum(),
                leader_done.sum(),
                torch.where(leader_done, true_objective, 0.0).sum(),
            )))
            self.episode_return.masked_fill_(done, 0)
            self.episode_length.masked_fill_(done, 0)
            self.obs, self.done = next_obs, done
        self.sim_steps += steps * self.cfg.num_envs
        self.group_sample_steps += steps
        reward, terminated, truncated = stats / (steps * self.cfg.num_envs)
        return dict(reward=reward, drop=terminated, timeout=truncated)

    def collection_log_stats(self):
        tolerance, tolerance_progress, _ = rollout_tolerance(self.env)
        stats = dict(tolerance_progress=tolerance_progress)
        if tolerance is not None:
            stats["tolerance"] = tolerance
        ep_return, ep_len, successes, done_count, true_objective = self.completed_episodes.unbind()
        if done_count.item() > 0:
            stats.update(ep_return=ep_return / done_count, ep_len=ep_len / done_count,
                         successes=successes / done_count, done_count=done_count.clone(),
                         true_objective=true_objective / done_count)
        stds = self.groups.exploration_stds(self.iteration)
        stats.update({f"sapg/std_group_{group}": value for group, value in enumerate(stds)})
        if self.group_sample_steps:
            pre_tanh, lifted = self.group_totals / (self.group_sample_steps * self.groups.env_counts)
            for group in range(self.cfg.sapg_num_groups):
                stats[f"sapg/pre_tanh_abs_gt_one_group_{group}"] = pre_tanh[group]
                stats[f"sapg/lifted_rate_group_{group}"] = lifted[group]
        return stats

    @torch.no_grad()
    def update_normalizers(self):
        w = self.buffer.sample(self.cfg.wm_batch, 1)
        x, x1, target = w["x"][:, 0], w["x1"][:, 0], w["target"][:, 0]
        memory = unflatten_memory(w["memory"][:, 0])
        valid = w["valid"][:, 0]
        self.wm.norm.update(torch.cat((dynamics_state(x, memory), target), -1), valid)
        self.wm.delta_norm.update(difference(x, x1), valid)
        if self.cfg.failure_head:
            self.fail_head.norm.update(self.fail_head.features(x1, memory, target), valid)

    def world_model_forward(self, w):
        x = w["x"][:, 0]
        scale = self.wm.delta_norm.std().maximum(self.wm.error_floor)
        predictions, errors = [], []
        for j in range(self.cfg.wm_window):
            memory = unflatten_memory(w["memory"][:, j])
            x = self.wm(x, w["target"][:, j], dynamics_state(x, memory))
            errors.append((difference(x, w["x1"][:, j]) / scale).square().mean(-1))
            predictions.append(x.detach())
        loss = (torch.stack(errors, 1) * w["mask"]).sum() / w["mask"].shape[0]
        return loss, torch.stack(predictions, 1)

    def failure_loss(self, w, prediction):
        memory = unflatten_memory(w["memory"])
        real = self.fail_head.features(w["x1"], memory, w["target"])
        imagined = self.fail_head.features(prediction, memory, w["target"])
        label = w["terminated"].float()
        bce = F.binary_cross_entropy_with_logits
        loss = (bce(self.fail_head(real), label, reduction="none")
                + bce(self.fail_head(imagined), label, reduction="none"))
        return (loss * w["mask"] * w["importance"]).sum() / (2 * w["mask"].sum().clamp_min(1))

    def world_model_update(self, w, holdout=False):
        loss, prediction = self._wm_forward(w)
        if not holdout:
            self.optimize("wm", loss)
        stats = {"wm_loss": loss.detach()}
        if self.cfg.failure_head:
            fail_loss = getattr(self, "_fail_loss", self.failure_loss)
            loss = fail_loss(w, prediction)
            if not holdout:
                self.optimize("failure", loss)
            stats["failure_loss"] = loss.detach()
        return stats

    def imagination_step(self, x, memory, actor_obs, actor_state, goal_pos, goal_quat, failure_enabled):
        mean, next_actor_state = self.actor.action_mean(actor_obs, state=actor_state)
        bounds = (mean.abs() - 1.1).clamp_min(0).square().sum(-1)
        step = self.imagination_transition(x, memory, mean.tanh(), goal_pos, goal_quat, failure_enabled)
        obs = step[2]
        next_actor_obs = self.mdp.noisy_observation(obs) if self.cfg.imagination_obs_noise else obs
        return (*step, bounds, next_actor_state, next_actor_obs)

    def checkpoint_imagination_step(self, x, memory, actor_obs, actor_state, goal_pos, goal_quat, failure_enabled):
        return checkpoint(
            self.imagination_step, x, memory, actor_obs, actor_state, goal_pos, goal_quat, failure_enabled,
            use_reentrant=False, preserve_rng_state=True,
        )

    def imagination_transition(self, x, memory, action, goal_pos, goal_quat, failure_enabled):
        target = apply_action(memory, action, self.reader.bounds)
        x1 = self.wm(x, target, dynamics_state(x, memory))
        memory = self.mdp.command_step(memory, goal_pos, goal_quat)
        before, after, info = self.mdp.tracker_step(x1, memory, soft=True)
        reward = self.mdp.rewards(x1, info)
        terminated, truncated = self.mdp.terminations(x1, after, info, soft=True)
        if failure_enabled:
            logits = self.fail_head(self.fail_head.features(x1, memory, target))
            p_fail = logits.sigmoid().clamp(max=self.cfg.failure_clip)
            terminated = 1 - (1 - terminated) * (1 - p_fail)
        obs = self.mdp.observation(x1, before, info, reward)
        return x1, {**after, "target": target}, obs, reward, 1 - terminated, truncated

    def policy_update(self, timings=None):
        cfg = self.cfg
        # Start sampling uses data-dependent indexing outside the captured update.
        starts = self.groups.imagination_starts(self.buffer)
        initial_features = starts["obs"]
        positions, rotations = self.reader.sample_goals(cfg.horizon, cfg.pi_batch)
        failure_enabled = cfg.failure_head and self.iteration >= cfg.failure_warmup_iters
        update = partial(self.actor_update, failure_enabled=failure_enabled)
        if self.capture_actor:
            if failure_enabled != self._actor_failure_enabled:
                # The failure head changes the recorded operations after its warmup.
                self._actor_graph = CudaUpdateGraph(update, self.device)
                self._actor_failure_enabled = failure_enabled
            update = self._actor_graph
        stats, trajectory = update(starts, initial_features, positions, rotations)
        if timings is not None:
            timings.mark("actor")
        stats.update(self._critic_update(*trajectory))
        return stats

    def actor_update(self, starts, initial_features, positions, rotations, *, failure_enabled):
        cfg = self.cfg
        x = starts["x"]
        memory = unflatten_memory(starts["memory"])
        initial_obs_history = starts["obs_history"].detach()
        if cfg.imagination_obs_noise:
            frames = initial_obs_history.flatten(0, 1)
            initial_obs_history = self.mdp.noisy_observation(frames).reshape_as(initial_obs_history)
        initial_actor_obs = initial_obs_history[:, -1].contiguous()
        initial_state = self.actor.prepare_imagination_state(initial_obs_history)
        actor_obs, actor_state = initial_actor_obs, initial_state
        inputs = [initial_features]
        rewards, continues, truncations, active_rows = [], [], [], []
        active = torch.ones_like(x[:, 0], dtype=torch.bool)
        survival = torch.ones_like(x[:, 0])
        objective = torch.zeros_like(survival)
        bounds_loss = x.new_zeros(())
        with freeze_parameters(self.wm, self.fail_head, self.critic):
            for t in range(cfg.horizon):
                if t:
                    # Park completed lanes at their finite start state before nonlinear
                    # rollout operations, whose backward can otherwise see NaN inputs.
                    live = active[:, None]
                    x = torch.where(live, x, starts["x"])
                    memory = unflatten_memory(torch.where(live, flatten_memory(memory), starts["memory"]))
                    actor_obs = torch.where(live, actor_obs, initial_actor_obs)
                    actor_state = tuple(
                        torch.where(active.view(-1, *([1] * (part.ndim - 1))), part, initial)
                        for part, initial in zip(actor_state, initial_state)
                    )
                x, memory, obs, reward, cont, trunc, bounds, actor_state, actor_obs = self._rollout_step(
                    x, memory, actor_obs, actor_state, positions[t], rotations[t], failure_enabled,
                )
                inputs.append(torch.where(active[:, None], obs, 0.0))
                contributes = active & (survival != 0)
                objective = objective + cfg.gamma ** t * survival * torch.where(contributes, reward, 0.0)
                survival = survival * torch.where(contributes, cont, 1.0)
                reward = torch.where(active, reward, 0.0)
                trunc = active & trunc
                bounds_loss = bounds_loss + torch.where(active, bounds, 0.0).mean()
                active_rows.append(active)
                active = active & ~trunc
                rewards.append(reward.detach())
                continues.append(cont.detach())
                truncations.append(trunc)
            inputs = torch.stack(inputs)
            active_rows = torch.stack(active_rows)
            # Each lane bootstraps once, at its first truncation or the horizon.
            end_steps = active_rows.sum(0)
            end_inputs = inputs[end_steps, torch.arange(len(end_steps), device=x.device)]
            bootstrap = survival != 0
            end_inputs = torch.where(bootstrap[:, None], end_inputs, 0.0)
            end_value = torch.where(bootstrap, self.critic(end_inputs).clamp_max(cfg.v_max), 0.0)
            objective = objective + cfg.gamma ** end_steps * survival * end_value
            actor_loss = -objective.mean() + cfg.sapg_bounds_loss_coef * bounds_loss / cfg.horizon
            grad_norm = self.optimize("actor", actor_loss)
        rewards = torch.stack(rewards)
        stats = dict(actor_loss=actor_loss.detach(), actor_grad_norm=grad_norm,
                     imag_reward=rewards.sum() / active_rows.sum().clamp_min(1),
                     survival=survival.detach().mean(), leader_imag_return=objective.detach().mean())
        trajectory = inputs.detach(), rewards, torch.stack(continues), torch.stack(truncations), active_rows
        return stats, trajectory

    def critic_update(self, inputs, rewards, continues, truncated, active):
        c = self.cfg
        with torch.no_grad():
            valid_inputs = torch.cat((active[:1], active), 0)
            inputs = torch.where(valid_inputs[..., None], inputs, 0.0)
            self.critic.norm.update(inputs, valid_inputs)
            rewards = torch.where(active, rewards, 0.0)
            continues = torch.where(active, continues, 0.0)
            values = self.critic(inputs).clamp_max(c.v_max)
            targets = lambda_returns(values, rewards, continues, truncated, c.gamma, c.lam).clamp_max(c.v_max).flatten()
            valid = active.flatten()
            targets = torch.where(valid, targets, 0.0)
            self.critic.value_norm.update(targets[:, None], valid)
            norm_targets = self.critic.value_norm(targets[:, None]).squeeze(-1)
        features = torch.where(active[..., None], inputs[:-1], 0.0).flatten(0, 1)
        use_prenorm = hasattr(self.critic, "forward_normalized")
        norm_features = self.critic.norm(features) if use_prenorm else features
        for _ in range(c.critic_epochs):
            indices = torch.randperm(len(norm_features), device=self.device).chunk(c.critic_minibatches)
            for ids in indices:
                if use_prenorm:
                    critic_loss_fn = getattr(self, "_critic_minibatch_loss", self.critic_minibatch_loss)
                    loss = critic_loss_fn(norm_features[ids], norm_targets[ids], valid[ids])
                else:
                    mask = valid[ids]
                    pred = self.critic.value_norm(self.critic(norm_features[ids])[:, None]).squeeze(-1)
                    residual = torch.where(mask, pred - norm_targets[ids], 0.0)
                    loss = residual.square().sum() / mask.sum().clamp_min(1)
                self.optimize("critic", loss)
        return {"critic_loss": loss.detach()}

    def critic_minibatch_loss(self, norm_features, norm_targets, mask):
        pred = self.critic.value_norm(self.critic.forward_normalized(norm_features)[:, None]).squeeze(-1)
        residual = torch.where(mask, pred - norm_targets, 0.0)
        return residual.square().sum() / mask.sum().clamp_min(1)

    def optimize(self, name, loss):
        optimizers = self.optimizers[name].values()
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        loss.backward()
        params = list(self.modules[name].parameters())
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if name == "actor":
            torch.nn.utils.clip_grad_value_(params, 0.1)
        finite = torch.isfinite(norm) & torch.isfinite(loss)
        if self.device.type == "cuda":
            found_inf = (~finite).float()
            for optimizer in optimizers:
                optimizer.found_inf = found_inf
                try:
                    optimizer.step()
                finally:
                    del optimizer.found_inf
        elif finite:
            for optimizer in optimizers:
                optimizer.step()
        self.nonfinite[name].add_(~finite)
        if name == "actor":
            self.policy_ema.update(self.actor, finite)
        return norm.detach()

    def update_learning_rates(self, lr):
        for optimizers in self.optimizers.values():
            for optimizer in optimizers.values():
                for group in optimizer.param_groups:
                    if group["capturable"]:
                        group["lr"].fill_(lr)
                    else:
                        group["lr"] = lr

    def train_iteration(self):
        cfg = self.cfg
        logging = self.iteration % cfg.log_interval == 0 or self.iteration + 1 == cfg.max_iterations
        timings = PhaseTimings(self.device) if cfg.profile and logging else None
        self.collect_credit += 1.0 / cfg.utd
        steps = int(self.collect_credit)
        self.collect_credit -= steps
        steps = max(steps, max(cfg.wm_window, cfg.actor_history_len) - self.buffer.size)
        stats = self.collect(steps) if steps else {}
        if timings is not None:
            timings.mark("collect")
        self.update_normalizers()
        lr = learning_rate(cfg, self.iteration)
        self.update_learning_rates(lr)
        for _ in range(cfg.wm_batches):
            w = self.buffer.sample(cfg.wm_batch, cfg.wm_window, failure_frac=cfg.wm_failure_frac,
                                   failure_horizon=cfg.wm_failure_horizon)
            stats.update(self._wm_update(w))
        if timings is not None:
            timings.mark("wm")
        stats.update(self.policy_update(timings))
        if timings is not None:
            timings.mark("critic")
            stats.update(timings.stats())
        if logging:
            if self.buffer.train_end < cfg.num_envs:
                with torch.no_grad():
                    w = self.buffer.sample(cfg.wm_batch, cfg.wm_window, holdout=True)
                    stats.update({f"holdout_{key}": value for key, value in self.world_model_update(w, True).items()})
            stats.update(self.groups.embedding_stats(self.actor))
            stats.update(self.collection_log_stats())
            stats.update(lr=lr, sim_steps=self.sim_steps, nonfinite=sum(self.nonfinite.values()))
        return stats

    def learn(self):
        started_at = time.perf_counter()
        start_iteration = self.iteration
        max_iterations = self.cfg.max_iterations
        for it in range(start_iteration, max_iterations):
            stats = self.train_iteration()
            self.iteration = it + 1
            if "sim_steps" in stats:
                for key, value in stats.items():
                    self.writer.add_scalar(key, value, it)
                if "done_count" in stats:
                    self.completed_episodes.zero_()
                self.group_totals.zero_()
                self.group_sample_steps = 0
                peak_alloc_gib = (torch.cuda.max_memory_allocated(self.device) / (1024**3)
                                  if self.device.type == "cuda" else None)
                elapsed = time.perf_counter() - started_at
                seconds_per_iteration = elapsed / (self.iteration - start_iteration)
                estimated_end = time.time() + seconds_per_iteration * (max_iterations - self.iteration)
                print(format_training_log(self.iteration, max_iterations, elapsed, stats,
                                          estimated_end=estimated_end, peak_alloc_gib=peak_alloc_gib), flush=True)
            if self.iteration % self.cfg.save_interval == 0:
                self.save(self.log_dir / f"model_{self.iteration}.pt")
        self.save(self.log_dir / "model_final.pt")

    def save(self, path):
        save_training(self, path, include_replay=self.cfg.save_replay)
        print(f"checkpoint={path}", flush=True)

    def load(self, path):
        restore_training(self, path)
        self._make_graphs()
        self._resume_logs(Path(path).resolve().parent)

    def _resume_logs(self, source_dir):
        """Copy prior TensorBoard events into log_dir and reopen the writer at the resumed step."""
        from torch.utils.tensorboard import SummaryWriter

        self.writer.close()
        if source_dir != self.log_dir.resolve():
            for event_file in sorted(source_dir.glob("events.out.tfevents.*")):
                dest = self.log_dir / event_file.name
                if not dest.exists():
                    shutil.copy2(event_file, dest)
        self.writer = SummaryWriter(str(self.log_dir), purge_step=self.iteration)

    def close(self):
        self.writer.close()
